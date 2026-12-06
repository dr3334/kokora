#include "pcm_pipe.h"
#include "lab_options.h"
#include <csignal>
#include <cstring>

struct Options {
    std::string input, stem, onnx;
    const char* mmap_ort{};
    bool stream{};
};

Options options(int argc,char** argv) {
    if(argc<4) throw std::invalid_argument(
        "usage: p12-synth INPUT_DIR OUTPUT_STEM OFFLINE_ONNX [--ort-mmap FILE.ort] [--stream-pcm]");
    Options out{argv[1],argv[2],argv[3]};
    for(int i=4;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--stream-pcm" && !out.stream) out.stream=true;
        else if(arg=="--ort-mmap" && !out.mmap_ort && i+1<argc) out.mmap_ort=argv[++i];
        else throw std::invalid_argument("Unknown, duplicate or incomplete option: "+arg);
    }
    return out;
}

int main(int argc,char** argv) {
    const auto start=Clock::now();
    std::signal(SIGPIPE,SIG_IGN);
    try {
        const auto cfg=options(argc,argv);
        const char* voice=std::getenv("KOKORA_VOICE");
        if(!voice) throw std::invalid_argument("KOKORA_VOICE required");
        auto ids=read_all<int64_t>(cfg.input+"/input_ids.bin");
        auto marks=read_all<uint8_t>(cfg.input+"/cuts.bin");
        auto speed=read_all<float>(cfg.input+"/speed.bin");
        auto bank=read_all<float>(voice);
        if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 || !std::isfinite(speed[0]) ||
           speed[0]<=0 || bank.size()<512 || bank.size()%256)
            throw std::invalid_argument("Invalid smart input");
        const auto env_start=Clock::now();
        RunStats stats;
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"kokora");
        auto models=std::make_shared<NeuronModels>();
        NeuronOp op(stats,1,false,models), op2(stats,2,false,models), op3(stats,3,false,models),
                 op4(stats,4,false,models), half4(stats,4,true,models),
                 packed32(stats,3,false,models,true), packed16(stats,3,true,models,true);
        Ort::CustomOpDomain domain("org.kokora.neuron");
        domain.Add(&op); domain.Add(&op2); domain.Add(&op3); domain.Add(&op4); domain.Add(&half4);
        domain.Add(&packed32); domain.Add(&packed16);
        kokora_cpu::StftOp stft(env);
        Ort::CustomOpDomain cpu_domain("org.kokora.cpu");
        cpu_domain.Add(&stft);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        opts.Add(domain);
        opts.Add(cpu_domain);
        const auto load_start=Clock::now();
        std::unique_ptr<MappedFile> mapped; // Must outlive the session using its initializer data.
        std::unique_ptr<Ort::Session> session;
        const char* backend="onnx";
        bool fallback=false;
        double map_ms=0;
        if(cfg.mmap_ort) {
            try {
                const auto t=Clock::now();
                mapped=std::make_unique<MappedFile>(cfg.mmap_ort);
                if(mapped->size<8 || std::memcmp(static_cast<const char*>(mapped->data)+4,"ORTM",4))
                    throw std::runtime_error("Not an ORT flatbuffer");
                map_ms=milliseconds(t);
                auto ort=opts.Clone();
                ort.AddConfigEntry("session.load_model_format","ORT");
                ort.AddConfigEntry("session.use_ort_model_bytes_directly","1");
                ort.AddConfigEntry("session.use_ort_model_bytes_for_initializers","1");
                session=std::make_unique<Ort::Session>(env,mapped->data,mapped->size,ort);
                backend="ort_mmap";
            } catch(const std::exception& e) {
                mapped.reset();
                fallback=true;
                std::cerr<<"ORT mmap unavailable; using offline ONNX: "<<e.what()<<"\n";
            }
        }
        if(!session) session=std::make_unique<Ort::Session>(env,cfg.onnx.c_str(),opts);
        const auto loaded=Clock::now();
        Pipe pipe;
        const auto request=Clock::now();
        pipe.start(request);
        smart::Synthesis synth{*session,ids,marks,bank,speed};
        Clock::time_point first_segment{};
        synth.on_part=[&](const smart::Part& part) {
            if(first_segment==Clock::time_point{}) first_segment=Clock::now();
            if(cfg.stream) pipe.send(part.wave);
        };
        synth.render(0,ids.size());
        const auto rendered=Clock::now();
        if(!cfg.stream) for(const auto& part:synth.parts) pipe.send(part.wave);
        pipe.finish();

        size_t count=0,symbols=0;
        if(synth.parts.empty() || stats.calls!=synth.parts.size())
            throw std::runtime_error("Incomplete segmentation");
        for(const auto& part:synth.parts) {
            if(part.begin!=symbols || part.end<=part.begin || part.frames<1 || part.frames>200 ||
               part.wave.size()!=size_t(600*part.frames))
                throw std::runtime_error("Invalid segment");
            symbols=part.end; count+=part.wave.size();
        }
        if(symbols!=ids.size() || pipe.bytes.size()!=count*sizeof(int16_t) ||
           pipe.first_read==Clock::time_point{})
            throw std::runtime_error("Incomplete PCM");
        // Retain output evidence; file writes are outside the latency endpoints.
        const auto hwm=status_kb("/proc/self/status","VmHWM");
        const auto pss=status_kb("/proc/self/smaps_rollup","Pss");
        auto elapsed=[](Clock::time_point a,Clock::time_point b) {
            return std::chrono::duration<double,std::milli>(b-a).count();
        };
        std::vector<float> wave;
        wave.reserve(count);
        for(const auto& part:synth.parts) wave.insert(wave.end(),part.wave.begin(),part.wave.end());
        write_binary(cfg.stem+".f32",wave);
        write_binary(cfg.stem+".pcm16",pipe.bytes);
        std::cout<<std::fixed<<std::setprecision(3)
                 <<"{\"backend\":"<<std::quoted(backend)
                 <<",\"mmap_requested\":"<<(cfg.mmap_ort?"true":"false")
                 <<",\"stream\":"<<(cfg.stream?"true":"false")
                 <<",\"fallback\":"<<(fallback?"true":"false")
                 <<",\"input_ms\":"<<elapsed(start,env_start)
                 <<",\"ort_setup_ms\":"<<elapsed(env_start,load_start)
                 <<",\"map_ms\":"<<map_ms
                 <<",\"session_ms\":"<<elapsed(load_start,loaded)
                 <<",\"cold_to_ready_ms\":"<<elapsed(start,request)
                 <<",\"cold_first_pcm_ms\":"<<elapsed(start,pipe.first_read)
                 <<",\"cold_last_pcm_ms\":"<<elapsed(start,pipe.last_read)
                 <<",\"request_first_pcm_ms\":"<<pipe.since(pipe.first_read)
                 <<",\"request_last_pcm_ms\":"<<pipe.since(pipe.last_read)
                 <<",\"request_first_segment_ms\":"<<elapsed(request,first_segment)
                 <<",\"request_render_done_ms\":"<<elapsed(request,rendered)
                 <<",\"peak_rss_kib\":"<<hwm<<",\"pss_kib\":"<<pss
                 <<",\"npu_ms\":"<<stats.ms<<",\"samples\":"<<count
                 <<",\"duration_s\":"<<count/24000.0<<",\"symbols\":"<<symbols
                 <<",\"npu_runs\":"<<stats.calls<<",\"duration_only_runs\":"<<synth.probes
                 <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out
                 <<",\"parts\":[";
        for(size_t i=0;i<synth.parts.size();++i) {
            const auto& p=synth.parts[i];
            std::cout<<(i?",":"")<<"{\"begin\":"<<p.begin<<",\"end\":"<<p.end<<",\"frames\":"<<p.frames
                     <<",\"archive\":"<<std::quoted(stats.archives[i])<<"}";
        }
        std::cout<<"]}\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
