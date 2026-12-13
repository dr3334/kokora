#include "pcm_pipe.h"
#include "lab_options.h"
#include <csignal>
#include <cstdlib>
#include <cstring>
#include "prime.h"
#include "turbo/dispatch.h"
#ifdef ZH11_LOOKAHEAD
#include "turbo/lookahead.h"
#endif
#include "turbo/onset.h"
#include "turbo/fft20.h"
#include "turbo/overlap.h"
#include "turbo/weights.h"
#include "turbo/talk.h"
#ifdef ZH11_LINEAR
#include "turbo/linear/linear.h"
#endif

static double between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}

int main(int argc, char** argv) try {
    const auto start=Clock::now();
    std::signal(SIGPIPE,SIG_IGN);
    if(argc!=5) throw std::invalid_argument(
        "usage: stream MODEL.ort|MODEL.onnx|export|export-prefix|export-pipe|pipe|live|talk INPUT_DIR OUTPUT_STEM REQUESTS");
    const std::string model=argv[1], dir=argv[2], stem=argv[3];
    const int count=std::stoi(argv[4]);
    const bool live=model=="live", talk=model=="talk";
    const char* quick_option=std::getenv("KOKORO_QUICK_START");
    const bool quick=(live || talk) && quick_option && std::string(quick_option)=="1";
    if(count<1 || ((live || talk) && (count!=1 || stem!="-")))
        throw std::invalid_argument("Use live INPUT_DIR - 1 or talk VOICES_DIR - 1");
    zh11::Input input;
    if(!talk && model!="export-prefix") input.from_files(dir);

    RunStats stats;
    stats.timing=true;
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"zh11");
    zh11::Weights weights;
    kokora::LoadTiming library;
    std::future<void> load_weights;
    std::future<void> runtime_init;
    auto cache=std::make_shared<NeuronModels>();
    Prime prime;
    PrimeOp prime_op(prime);
    NeuronOp four(stats,4,false,cache), half(stats,4,true,cache),
             packed(stats,3,false,cache,true), packed_half(stats,3,true,cache,true),
             masks(stats,3,false,cache,NeuronLayout::Masks), masks_half(stats,3,true,cache,NeuronLayout::Masks),
             decoder(stats,3,false,cache,NeuronLayout::Decoder), decoder_half(stats,3,true,cache,NeuronLayout::Decoder);
    decoder.constants=decoder_half.constants=&weights.data;
    zh11::DispatchOp dispatch(prime.plans,stats,*cache,weights.data);
    Ort::CustomOpDomain domain("org.kokora.neuron");
    domain.Add(&four); domain.Add(&half); domain.Add(&packed); domain.Add(&packed_half);
    domain.Add(&masks); domain.Add(&masks_half);
    domain.Add(&decoder); domain.Add(&decoder_half);
    domain.Add(&dispatch);
    domain.Add(&prime_op);
    kokora_cpu::StftOp stft(env);
    zh11::FftOp fft;
    zh11::OverlapOp<float> overlap;
    zh11::OverlapOp<Ort::Float16_t> overlap16;
    Ort::CustomOpDomain cpu("org.kokora.cpu");
    cpu.Add(&stft);
    cpu.Add(&fft);
    cpu.Add(&overlap);
    cpu.Add(&overlap16);
#ifdef ZH11_LINEAR
    zh11::LinearOp linear;
    cpu.Add(&linear);
#endif
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    opts.SetInterOpNumThreads(1);
    opts.Add(domain);
    opts.Add(cpu);
    opts.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    const auto load=Clock::now();
    std::unique_ptr<MappedFile> mapped;
    std::unique_ptr<Ort::Session> session, tail;
    const bool split=model=="export-pipe" || model=="pipe" || live || talk;
    const char* narrative=std::getenv("KOKORO_NARRATE");
    const bool narrate=narrative && std::string(narrative)=="1";
    if(narrate && !(model=="pipe" || live || talk))
        throw std::invalid_argument("Reading mode needs the split six-second model");
    bool early_cut=false;
    const bool trace_tail=std::getenv("KOKORO_PROFILE_TAIL")!=nullptr;
    if(split) {
        auto local=opts.Clone();
        local.SetIntraOpNumThreads(1);
        if(trace_tail) local.EnableProfiling("trace_tail");
        tail=std::make_unique<Ort::Session>(env,"tail.onnx",local);
        prime.configure(*tail);
        if(narrate && prime.plans.limit()!=240)
            throw std::runtime_error("The active decoder has no six-second plans");
        auto shape=tail->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if(shape.size()!=3 || (shape[1]!=512 && shape[1]!=514))
            throw std::runtime_error("Unexpected acoustic cut");
        early_cut=shape[1]==514;
        Ort::AllocatorWithDefaultOptions alloc;
        auto bytes=tail->GetModelMetadata().LookupCustomMetadataMapAllocated("zh11.shared_bytes",alloc);
        if(bytes) {
            if(!early_cut) throw std::runtime_error("Shared constants require the decoder ABI");
            load_weights=std::async(std::launch::async,[&weights,n=std::string(bytes.get())]{ weights.load(n); });
            runtime_init=std::async(std::launch::async,[&library]{
                kokora::NeuronSession::preload(&library);
                (void)zh11::Polar::lut();
            });
        }
    }
    const bool profile=std::getenv("KOKORO_PROFILE")!=nullptr;
    if(profile) opts.EnableProfiling("profile");
    if(model=="export" || model=="export-pipe" || model=="export-prefix") {
        if(access("packed.onnx",F_OK)==0 || access("packed.data",F_OK)==0)
            throw std::runtime_error("Export to a fresh directory");
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        opts.SetOptimizedModelFilePath("packed.onnx");
        opts.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersFileName,"packed.data");
        opts.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersMinSizeInBytes,"4096");
        opts.AddConfigEntry(kOrtSessionOptionsSavePrePackedConstantInitializers,"1");
        session=std::make_unique<Ort::Session>(env,(split || model=="export-prefix")?"prefix.onnx":"smart.onnx",opts);
        if(model=="export-prefix") return 0;
    } else if(model.size()>4 && model.substr(model.size()-4)==".ort") {
        mapped=std::make_unique<MappedFile>(model.c_str());
        if(mapped->size<8 || std::memcmp(static_cast<const char*>(mapped->data)+4,"ORTM",4))
            throw std::runtime_error("Not ORT");
        opts.AddConfigEntry("session.load_model_format","ORT");
        opts.AddConfigEntry("session.use_ort_model_bytes_directly","1");
        opts.AddConfigEntry("session.use_ort_model_bytes_for_initializers","1");
        session=std::make_unique<Ort::Session>(env,mapped->data,mapped->size,opts);
    } else {
        const char* file=narrate?"narrate.onnx":split?"ready.onnx":model.c_str();
        session=std::make_unique<Ort::Session>(env,file,opts);
        if(narrate) {
            Ort::AllocatorWithDefaultOptions alloc;
            auto cap=session->GetModelMetadata().LookupCustomMetadataMapAllocated("zh11.frame_limit",alloc);
            if(!cap || std::string(cap.get())!="240")
                throw std::runtime_error("Expected the six-second duration gate");
        }
    }
    if(load_weights.valid()) load_weights.get();
    if(runtime_init.valid()) runtime_init.get();
    const auto loaded=Clock::now();
    std::vector<float> reference;
    std::vector<char> pcm;
    if(talk) std::cout<<"{\"ready_ms\":"<<between(start,loaded)<<"}"<<std::endl;
    // Only for temperature-controlled repeats on the lab bench. The model
    // stays alive. Never insert a pause in an utterance, live PCM or talk.
    const bool paced=!talk && !live && std::getenv("KOKORO_BENCH_STEP");
    for(int i=0;talk || i<count;++i) {
        if(i && paced) {
            std::cout<<"#next"<<std::endl;
            std::string reply;
            if(!std::getline(std::cin,reply) || reply!="go")
                throw std::runtime_error("Benchmark admission closed");
        }
        if(talk && !input.next(dir)) break;
        auto& ids=input.ids;
        stats.reset();
        Pipe pipe(live?zh11::binary:talk?zh11::framed:nullptr);
        const auto request=Clock::now();
        double first_features_ms=0;
        pipe.start(request);
        smart::Synthesis synth{*session,ids,input.marks,input.bank,input.speed};
        if(const char* lead=std::getenv("KOKORO_FIRST_CLAUSE")) synth.first_clause=std::string(lead)=="1";
        if(early_cut) synth.acoustic_per_frame=514;
        synth.on_part=[&](const smart::Part& part) { pipe.send(part.wave); };
        // The tail owns the cut tensors until synchronous DLA and iSTFT finish.
        // One Neuron call at a time in both scheduling modes.
        struct Chunk { size_t begin,end; int frames; smart::Synthesis::Features x; };
        size_t skipped=0;
        auto decode=[&](Chunk task) {
            auto& [begin,end,frames,x]=task;
            const char* in[]={"acoustic","excitation","vocoder_style"}, *out[]={"waveform"};
            Ort::Value values[]={std::move(x[0]),std::move(x[2]),std::move(x[3])};
            auto y=tail->Run(Ort::RunOptions{nullptr},in,values,3,out,1);
            const auto n=y[0].GetTensorTypeAndShapeInfo().GetElementCount();
            if(n!=size_t(600*frames)) throw std::runtime_error("Incomplete vocoder output");
            auto p=y[0].GetTensorData<float>();
            smart::Part part{begin,end,frames,std::vector<float>(p,p+n)};
            if(quick && !begin) skipped=zh11::quiet_prefix(part.wave);
            if(!begin && skipped)
                pipe.send(std::vector<float>(part.wave.begin()+skipped,part.wave.end()));
            else pipe.send(part.wave);
            return part;
        };
#ifdef ZH11_LOOKAHEAD
        std::vector<smart::Part> completed;
        std::unique_ptr<zh11::Lookahead<Chunk>> ahead;
        if(split && ids.size()>510 && std::getenv("KOKORO_AHEAD")) {
            const int depth=std::stoi(std::getenv("KOKORO_AHEAD"));
            if(depth<1 || depth>8) throw std::invalid_argument("Lookahead must be in 1..8");
            ahead=std::make_unique<zh11::Lookahead<Chunk>>(depth,[&](Chunk task){
                completed.push_back(decode(std::move(task)));
            });
        }
#endif
        std::future<smart::Part> pending;
        auto drain=[&] {
            if(pending.valid()) synth.parts.push_back(pending.get());
        };
        if(split) synth.on_features=[&](size_t begin,size_t end,int frames,smart::Synthesis::Features x) {
            if(!begin) first_features_ms=milliseconds(request);
#ifdef ZH11_CAPTURE
            if(!live && !i && !begin) for(int index:{0,2,3}) {
                auto p=x[index].GetTensorData<float>();
                auto n=x[index].GetTensorTypeAndShapeInfo().GetElementCount();
                write_binary(stem+"."+std::to_string(index)+".f32",std::vector<float>(p,p+n));
            }
#endif
            if(!begin) prime.finish(*cache);
            Chunk task{begin,end,frames,std::move(x)};
#ifdef ZH11_LOOKAHEAD
            if(ahead) {
                ahead->submit(std::move(task));
                return;
            }
#endif
            drain();
            pending=std::async(std::launch::async,decode,std::move(task));
        };
        synth.render_text(narrate);
#ifdef ZH11_LOOKAHEAD
        if(ahead) {
            ahead->finish();
            synth.parts=std::move(completed);
        }
#endif
        drain();
        pipe.finish();
        size_t symbols=0;
        std::vector<float> wave;
        if(synth.parts.empty() || stats.calls!=synth.parts.size())
            throw std::runtime_error("Missing NPU output");
        if(!i && !prime.archive.empty()) {
            if(stats.archives.front()!=prime.archive || stats.events.front().model_created)
                throw std::runtime_error("Prefetch and actual first archive disagree");
            stats.events.front().load=prime.timing;
        }
        for(const auto& p:synth.parts) {
            if(p.begin!=symbols || p.end<=p.begin || p.frames<1 || p.frames>synth.frame_limit ||
               p.wave.size()!=size_t(600*p.frames)) throw std::runtime_error("Segment contract");
            symbols=p.end;
            wave.insert(wave.end(),p.wave.begin(),p.wave.end());
        }
        if(symbols!=ids.size() || pipe.bytes.size()+2*skipped!=2*wave.size() || pipe.first_read==Clock::time_point{})
            throw std::runtime_error("Incomplete PCM");
        const size_t samples=wave.size();
        if(!talk && !i) {
            reference=std::move(wave);
            pcm=std::move(pipe.bytes);
        } else if(!talk && (reference.size()!=wave.size() || std::memcmp(reference.data(),wave.data(),wave.size()*4)
                  || pcm!=pipe.bytes)) {
            write_binary(stem+".first.f32",reference);
            write_binary(stem+".drift.f32",wave);
            throw std::runtime_error("Non-repeatable output at request "+std::to_string(i));
        }
        std::ostringstream report;
        report<<std::fixed<<std::setprecision(3)
            <<"{\"i\":"<<i<<",\"session_ms\":"<<between(load,loaded)
            <<",\"ready_ms\":"<<between(start,loaded)
            <<",\"preload_ms\":"<<library.library_ms
            <<",\"first_features_ms\":"<<first_features_ms
            <<",\"main_first_ms\":"<<between(start,pipe.first_read)
            <<",\"main_last_ms\":"<<between(start,pipe.last_read)
            <<",\"first_ms\":"<<pipe.since(pipe.first_read)<<",\"last_ms\":"<<pipe.since(pipe.last_read)
            <<",\"rss_kib\":"<<status_kb("/proc/self/status","VmHWM");
        if(quick) report<<",\"skipped_samples\":"<<skipped;
        report<<",\"samples\":"<<samples<<",\"probes\":"<<synth.probes
            <<",\"npu_ms\":"<<stats.ms<<",\"parts\":[";
        for(size_t j=0;j<synth.parts.size();++j) {
            const auto& p=synth.parts[j];
            const auto& e=stats.events.at(j);
            report<<(j?",":"")<<"{\"begin\":"<<p.begin<<",\"end\":"<<p.end<<",\"frames\":"<<p.frames
                <<",\"archive\":"<<std::quoted(stats.archives[j])<<",\"load_ms\":"
                <<e.load.library_ms+e.load.create_ms+e.load.ports_ms<<",\"run_ms\":"<<e.sync_ms<<"}";
        }
        (live?std::cerr:std::cout)<<report.str()<<"]}"<<std::endl;
    }
    if(trace_tail && tail) {
        Ort::AllocatorWithDefaultOptions allocator;
        std::cerr<<"tail="<<tail->EndProfilingAllocated(allocator).get()<<"\n";
    }
    if(profile) {
        Ort::AllocatorWithDefaultOptions allocator;
        std::cerr<<"profile="<<session->EndProfilingAllocated(allocator).get()<<"\n";
    }
    if(!live && !talk) {
        write_binary(stem+".f32",reference);
        write_binary(stem+".pcm16",pcm);
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
