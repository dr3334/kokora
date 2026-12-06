#include "neuron_op.h"
#include "lab_options.h"
#include "../segmentation/smart.h"
#include "../cpuopt/parallel_stft.h"
#include <array>
#include <cstdlib>
#include <cerrno>
#include <sys/stat.h>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>

template<class T> std::vector<T> read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary|std::ios::ate);
    auto n=f.tellg();
    if(!f || n<=0 || static_cast<size_t>(n)%sizeof(T)) throw std::runtime_error("Invalid input: "+path);
    std::vector<T> data(static_cast<size_t>(n)/sizeof(T));
    f.seekg(0); f.read(reinterpret_cast<char*>(data.data()),n);
    if(!f) throw std::runtime_error("Read failed: "+path);
    return data;
}
template<class T> Ort::Value tensor(Ort::MemoryInfo& mem,std::vector<T>& data,std::vector<int64_t> shape) {
    return Ort::Value::CreateTensor<T>(mem,data.data(),data.size(),shape.data(),shape.size());
}
void print_timing(const RunStats& stats, double input_read_ms, double voice_read_ms,
                  double ready_ms, double main_ready_ms, double write_ms) {
    if(!stats.timing) return;
    std::cout<<",\"input_read_ms\":"<<input_read_ms<<",\"voice_read_ms\":"<<voice_read_ms
             <<",\"pcm_ready_ms\":"<<ready_ms<<",\"main_to_pcm_ms\":"<<main_ready_ms
             <<",\"write_ms\":"<<write_ms<<",\"neuron\":[";
    for(size_t i=0;i<stats.events.size();++i) {
        const auto& e=stats.events[i];
        std::cout<<(i?",":"")<<"{\"archive\":"<<std::quoted(*e.archive)
                 <<",\"model_created\":"<<(e.model_created?"true":"false")
                 <<",\"library_opened\":"<<(e.load.library_opened?"true":"false")
                 <<",\"library_ms\":"<<e.load.library_ms<<",\"create_ms\":"<<e.load.create_ms
                 <<",\"ports_ms\":"<<e.load.ports_ms<<",\"input_bind_ms\":"<<e.input_bind_ms
                 <<",\"transfer_prep_ms\":"<<e.transfer_prep_ms<<",\"sync_ms\":"<<e.sync_ms
                 <<",\"out_alloc_ms\":"<<e.output_alloc_ms<<",\"output_conversion_ms\":0"
                 <<",\"runtime_in_bind_ms\":"<<e.stages.bind_input_ms
                 <<",\"runtime_out_bind_ms\":"<<e.stages.bind_output_ms
                 <<",\"blocking_runtime_ms\":"<<e.stages.call_ms
                 <<",\"enqueue_ms\":"<<e.stages.enqueue_ms<<",\"callback_wait_ms\":"<<e.stages.wait_ms
                 <<",\"async\":"<<(e.stages.async?"true":"false")<<",\"input_shapes\":[";
        for(size_t j=0;j<e.actual_inputs.size();++j) {
            if(j) std::cout<<",";
            print_array(e.actual_inputs[j]);
        }
        std::cout<<"],\"input_port_bytes\":"; print_array(e.port_bytes);
        std::cout<<",\"output_shape\":"; print_array(e.actual_output);
        std::cout<<"}";
    }
    std::cout<<"]";
}

void smart_job(Ort::Session& session, RunStats& stats, const std::string& input, const std::string& output,
               int reps, int warm, size_t job, Clock::time_point main_start,
               const char* shared_voice, std::vector<float>& shared_bank) {
    const auto request_start=stats.timing ? Clock::now() : Clock::time_point{};
    auto ids=read_all<int64_t>(input+"/input_ids.bin");
    auto speed=read_all<float>(input+"/speed.bin");
    auto marks=read_all<uint8_t>(input+"/cuts.bin");
    const double input_read_ms=stats.timing ? milliseconds(request_start) : 0;
    const auto voice_start=stats.timing ? Clock::now() : Clock::time_point{};
    std::vector<float> local_bank;
    const bool read_voice=!shared_voice || shared_bank.empty();
    if(!shared_voice) local_bank=read_all<float>(input+"/voice.bin");
    else if(read_voice) shared_bank=read_all<float>(shared_voice);
    auto& bank=shared_voice?shared_bank:local_bank;
    const double voice_read_ms=stats.timing && read_voice ? milliseconds(voice_start) : 0;
    if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 || !std::isfinite(speed[0]) || speed[0]<=0 ||
       bank.size()<512 || bank.size()%256)
        throw std::runtime_error("Invalid smart input, voice or speed");
    for(int i=-warm;i<reps;++i) {
        stats.reset();const auto start=Clock::now();
        smart::Synthesis planner{session,ids,marks,bank,speed};
        planner.render(0,ids.size());
        size_t total=0;
        for(const auto& p:planner.parts) total+=p.wave.size();
        const double elapsed=milliseconds(start), ready=stats.timing ? milliseconds(i==-warm?request_start:start) : 0;
        const double main_ready=stats.timing ? milliseconds(main_start) : 0;
        double write_ms=0;
        if(i+1==reps) {
            const auto write_start=stats.timing ? Clock::now() : Clock::time_point{};
            std::ofstream out(output,std::ios::binary);
            for(size_t j=0;j<planner.parts.size();++j) {
                const auto& p=planner.parts[j];
                out.write(reinterpret_cast<const char*>(p.wave.data()),p.wave.size()*sizeof(float));
                if(std::getenv("KOKORA_EXPORT_PARTS")) {
                    std::ofstream part(output+"."+std::to_string(j)+".f32",std::ios::binary);
                    part.write(reinterpret_cast<const char*>(p.wave.data()),p.wave.size()*sizeof(float));
                    part.close();
                    if(!part)throw std::runtime_error("Could not write segment");
                }
            }
            out.close();
            if(!out)throw std::runtime_error("Could not write joined audio");
            if(stats.timing) write_ms=milliseconds(write_start);
        }
        std::cout<<"{\"job\":"<<job<<",\"iteration\":"<<i<<",\"ms\":"<<elapsed
                 <<",\"samples\":"<<total<<",\"npu_runs\":"<<stats.calls
                 <<",\"duration_only_runs\":"<<planner.probes<<",\"npu_ms\":"<<stats.ms
                 <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out<<",\"segments\":[";
        for(size_t j=0;j<planner.parts.size();++j) {
            const auto& p=planner.parts[j];
            std::cout<<(j?",":"")<<"{\"begin\":"<<p.begin<<",\"end\":"<<p.end<<",\"frames\":"<<p.frames
                     <<",\"head_trim\":0,\"tail_trim\":0}";
        }
        std::cout<<"]";
        print_timing(stats,i==-warm?input_read_ms:0,i==-warm?voice_read_ms:0,ready,main_ready,write_ms);
        std::cout<<"}"<<std::endl;
    }
}

int main(int argc, char** argv) {
    const auto main_start=Clock::now();
    try {
        if(argc < 5 || argc > 7) throw std::runtime_error(
            "usage: kokora cpu|encoder|late|vocoder|both|bucket|smart INPUT_DIR OUTPUT.f32 MEASURED_RUNS [WARMUP=2] [CPU_THREADS=4]");
        const std::string mode=argv[1], dir=argv[2];
        const int reps=std::stoi(argv[4]), warm=argc>5?std::stoi(argv[5]):2, threads=argc>6?std::stoi(argv[6]):4;
        if(reps<1 || warm<0 || threads<1 || (mode!="cpu" && mode!="smart" && mode!="bucket" && mode!="late" && mode!="encoder" && mode!="vocoder" && mode!="both"))
            throw std::invalid_argument("Invalid mode or measurement settings");
        std::vector<std::pair<std::string,std::string>> jobs;
        const bool ipc=dir=="@-" && mode=="smart";
        if(ipc) { } else if(!dir.empty() && dir.front()=='@') {
            std::ifstream manifest(dir.substr(1));
            for(std::string line;std::getline(manifest,line);) {
                auto tab=line.find('\t');
                if(tab==std::string::npos) throw std::invalid_argument("Each manifest row: INPUT_DIR<TAB>OUTPUT.f32");
                jobs.emplace_back(line.substr(0,tab),line.substr(tab+1));
            }
            if(jobs.empty()) throw std::invalid_argument("Empty or unreadable manifest");
        } else jobs.emplace_back(dir,argv[3]);
        RunStats stats;
        stats.timing=std::getenv("KOKORA_TIMING")!=nullptr;
        stats.async=std::getenv("KLAB_ASYNC")!=nullptr;
        const auto env_start=stats.timing ? Clock::now() : Clock::time_point{};
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"kokora");
        const double env_ms=stats.timing ? milliseconds(env_start) : 0;
        auto models=std::make_shared<NeuronModels>();
        NeuronOp op(stats,1,false,models), op2(stats,2,false,models), op3(stats,3,false,models),
                 op4(stats,4,false,models), half4(stats,4,true,models),
                 packed32(stats,3,false,models,true), packed16(stats,3,true,models,true);
        Ort::CustomOpDomain domain("org.kokora.neuron"); domain.Add(&op); domain.Add(&op2); domain.Add(&op3); domain.Add(&op4); domain.Add(&half4); domain.Add(&packed32); domain.Add(&packed16);
        kokora_cpu::StftOp stft(env);
        Ort::CustomOpDomain cpu_domain("org.kokora.cpu"); cpu_domain.Add(&stft);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads); opts.SetInterOpNumThreads(1);
        const char* export_path=std::getenv("KOKORA_EXPORT_ORT");
        const char* optimized=std::getenv("KOKORA_USE_ORT");
        if((export_path && optimized) || ((export_path || optimized) && mode!="smart"))
            throw std::invalid_argument("Choose one offline ORT option and use smart mode");
        if(export_path) {
            struct stat existing;
            if(!*export_path || lstat(export_path,&existing)==0 || errno!=ENOENT)
                throw std::invalid_argument("KOKORA_EXPORT_ORT requires a new output path");
        }
        if(optimized && !*optimized)
            throw std::invalid_argument("KOKORA_USE_ORT requires an optimized smart model path");
        opts.SetGraphOptimizationLevel(optimized ? GraphOptimizationLevel::ORT_DISABLE_ALL
                                                 : GraphOptimizationLevel::ORT_ENABLE_ALL);
        if(export_path) opts.SetOptimizedModelFilePath(export_path);
        lab_options(opts);
        std::unique_ptr<MappedFile> mapped;
        opts.Add(domain); opts.Add(cpu_domain);
        if(std::getenv("KOKORO_PROFILE")) opts.EnableProfiling("profile");
        std::unique_ptr<Ort::Session> session;
        std::string loaded;
        const char* shared_voice=std::getenv("KOKORA_VOICE");
        std::vector<float> shared_bank;
        for(size_t job=0; ipc || job<jobs.size(); ++job) {
            std::pair<std::string,std::string> request;
            if(ipc) {
                std::string line;
                if(!std::getline(std::cin,line)) break;
                auto tab=line.find('\t');
                if(tab==std::string::npos) throw std::invalid_argument("IPC request must be INPUT<TAB>OUTPUT");
                request={line.substr(0,tab),line.substr(tab+1)};
            } else request=jobs[job];
            const auto& [input,output]=request;
            std::vector<int64_t> ids;
            auto read_start=stats.timing ? Clock::now() : Clock::time_point{};
            if(mode!="smart")ids=read_all<int64_t>(input+"/input_ids.bin");
            const double ids_ms=stats.timing ? milliseconds(read_start) : 0;
            const bool encoder=(mode=="encoder" || mode=="both") && ids.size()==16;
            const bool vocoder=mode=="vocoder" || mode=="both";
            const char* file=mode=="smart"?"smart.onnx":mode=="bucket"?"bucket.onnx":mode=="late"?"late.onnx":encoder?(vocoder?"both.onnx":"encoder-hybrid.onnx"):(vocoder?"vocoder.onnx":"cpu.onnx");
            auto start=Clock::now();
            if (loaded!=file) {
                session.reset();
                const char* model_path=optimized ? optimized : file;
                double map_ms=0;
                if(std::getenv("KLAB_MMAP_ORT")) {
                    if(!optimized) throw std::invalid_argument("KLAB_MMAP_ORT needs optimized ORT input");
                    const auto map_start=Clock::now();
                    mapped=std::make_unique<MappedFile>(model_path);
                    map_ms=milliseconds(map_start);
                    opts.AddConfigEntry("session.load_model_format","ORT");
                    opts.AddConfigEntry("session.use_ort_model_bytes_directly","1");
                    opts.AddConfigEntry("session.use_ort_model_bytes_for_initializers","1");
                    session=std::make_unique<Ort::Session>(env,mapped->data,mapped->size,opts);
                } else {
                    session=std::make_unique<Ort::Session>(env,model_path,opts);
                }
                loaded=file;
                std::cout<<std::fixed<<std::setprecision(3)
                         <<"{\"model\":\""<<file<<"\",\"init_ms\":"<<milliseconds(start);
                if(optimized) std::cout<<",\"offline_ort\":true";
                if(stats.timing) std::cout<<",\"env_ms\":"<<env_ms<<",\"main_to_session_ms\":"<<milliseconds(main_start)<<",\"map_ms\":"<<map_ms;
                std::cout<<"}"<<std::endl;
            }
            if(mode=="smart") {
                smart_job(*session,stats,input,output,reps,warm,job,main_start,shared_voice,shared_bank);
                continue;
            }
            read_start=stats.timing ? Clock::now() : Clock::time_point{};
            auto style=read_all<float>(input+"/style.bin"), speed=read_all<float>(input+"/speed.bin");
            if(ids.size()<2 || style.size()!=256 || speed.size()!=1 || (!std::isfinite(speed[0]) || speed[0]<=0.f))
                throw std::invalid_argument("Expected [1,L], [1,256] and positive speed[1]");
            auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
            std::array<Ort::Value,3> x={tensor(mem,ids,{1,int64_t(ids.size())}),
                tensor(mem,style,{1,256}),tensor(mem,speed,{1})};
            const char* names[]={"input_ids","style","speed"}, *outputs[]={"waveform"};
            const double input_ms=stats.timing ? ids_ms+milliseconds(read_start) : 0;
            for(int i=-warm; i<reps;++i) {
                stats.reset(); start=Clock::now();
                auto y=session->Run(Ort::RunOptions{nullptr},names,x.data(),x.size(),outputs,1);
                const double elapsed=milliseconds(start), main_ready=stats.timing ? milliseconds(main_start) : 0;
                const size_t n=y[0].GetTensorTypeAndShapeInfo().GetElementCount();
                double write_ms=0;
                if(i+1==reps) {
                    const auto write_start=stats.timing ? Clock::now() : Clock::time_point{};
                    std::ofstream out(output,std::ios::binary);
                    out.write(reinterpret_cast<const char*>(y[0].GetTensorData<float>()),n*sizeof(float));
                    out.close();
                    if(!out) throw std::runtime_error("Output write failed");
                    if(stats.timing) write_ms=milliseconds(write_start);
                }
                std::cout<<"{\"job\":"<<job<<",\"tokens\":"<<ids.size()<<",\"iteration\":"<<i<<",\"ms\":"<<elapsed<<",\"samples\":"<<n
                    <<",\"last_archive\":\""<<(stats.archives.empty()?"":stats.archives.back())<<"\""
                    <<",\"npu_runs\":"<<stats.calls<<",\"npu_ms\":"<<stats.ms
                    <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out;
                print_timing(stats,i==-warm?input_ms:0,0,elapsed+(i==-warm?input_ms:0),main_ready,write_ms);
                std::cout<<"}"<<std::endl;
            }
        }
        if(std::getenv("KOKORO_PROFILE")) {
            Ort::AllocatorWithDefaultOptions a;
            std::cout<<"{\"profile\":\""<<session->EndProfilingAllocated(a).get()<<"\"}"<<std::endl;
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
