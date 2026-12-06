#include "neuron_op.h"
#include "../segmentation/smart.h"
#include <array>
#include <cstdlib>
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
void smart_job(Ort::Session& session, RunStats& stats, const std::string& input, const std::string& output,
               int reps, int warm, size_t job) {
    auto ids=read_all<int64_t>(input+"/input_ids.bin");
    auto speed=read_all<float>(input+"/speed.bin");
    auto marks=read_all<uint8_t>(input+"/cuts.bin");
    const char* shared=std::getenv("KOKORA_VOICE");
    auto bank=read_all<float>(shared?std::string(shared):input+"/voice.bin");
    if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 || !std::isfinite(speed[0]) || speed[0]<=0 ||
       bank.size()<512 || bank.size()%256)
        throw std::runtime_error("Invalid smart input, voice or speed");
    for(int i=-warm;i<reps;++i) {
        stats={};auto start=Clock::now();
        smart::Synthesis planner{session,ids,marks,bank,speed};
        planner.render(0,ids.size());
        smart::joins(planner.parts,marks);
        size_t total=0;
        for(const auto& p:planner.parts) total+=p.wave.size()-p.head-p.tail;
        double elapsed=milliseconds(start);
        std::cout<<"{\"job\":"<<job<<",\"iteration\":"<<i<<",\"ms\":"<<elapsed
                 <<",\"samples\":"<<total<<",\"npu_runs\":"<<stats.calls
                 <<",\"duration_only_runs\":"<<planner.probes<<",\"npu_ms\":"<<stats.ms
                 <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out<<",\"segments\":[";
        std::ofstream out;
        if(i+1==reps)out.open(output,std::ios::binary);
        for(size_t j=0;j<planner.parts.size();++j) {
            const auto& p=planner.parts[j];
            std::cout<<(j?",":"")<<"{\"begin\":"<<p.begin<<",\"end\":"<<p.end<<",\"frames\":"<<p.frames
                     <<",\"head_trim\":"<<p.head<<",\"tail_trim\":"<<p.tail<<"}";
            if(i+1==reps) {
                out.write(reinterpret_cast<const char*>(p.wave.data()+p.head),
                          (p.wave.size()-p.head-p.tail)*sizeof(float));
                if(!out)throw std::runtime_error("Could not write joined audio");
                if(std::getenv("KOKORA_EXPORT_PARTS")) {
                    std::ofstream part(output+"."+std::to_string(j)+".f32",std::ios::binary);
                    part.write(reinterpret_cast<const char*>(p.wave.data()),p.wave.size()*sizeof(float));
                    if(!part)throw std::runtime_error("Could not write segment");
                }
            }
        }
        std::cout<<"]}"<<std::endl;
    }
}

int main(int argc, char** argv) {
    try {
        if(argc < 5 || argc > 7) throw std::runtime_error(
            "usage: kokora cpu|encoder|late|vocoder|both|bucket|smart INPUT_DIR OUTPUT.f32 MEASURED_RUNS [WARMUP=2] [CPU_THREADS=4]");
        const std::string mode=argv[1], dir=argv[2];
        const int reps=std::stoi(argv[4]), warm=argc>5?std::stoi(argv[5]):2, threads=argc>6?std::stoi(argv[6]):4;
        if(reps<1 || warm<0 || threads<1 || (mode!="cpu" && mode!="smart" && mode!="bucket" && mode!="late" && mode!="encoder" && mode!="vocoder" && mode!="both"))
            throw std::invalid_argument("Invalid mode or measurement settings");
        std::vector<std::pair<std::string,std::string>> jobs;
        if(!dir.empty() && dir.front()=='@') {
            std::ifstream manifest(dir.substr(1));
            for(std::string line;std::getline(manifest,line);) {
                auto tab=line.find('\t');
                if(tab==std::string::npos) throw std::invalid_argument("Each manifest row: INPUT_DIR<TAB>OUTPUT.f32");
                jobs.emplace_back(line.substr(0,tab),line.substr(tab+1));
            }
            if(jobs.empty()) throw std::invalid_argument("Empty or unreadable manifest");
        } else jobs.emplace_back(dir,argv[3]);
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"kokora");
        RunStats stats;
        NeuronOp op(stats,1), op2(stats,2), op3(stats,3), op4(stats,4), half4(stats,4,true);
        Ort::CustomOpDomain domain("org.kokora.neuron"); domain.Add(&op); domain.Add(&op2); domain.Add(&op3); domain.Add(&op4); domain.Add(&half4); NeuronOp integer4(stats,4); integer4.name="NeuronRun4Int8"; integer4.type=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8; domain.Add(&integer4);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads); opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.Add(domain);
        if(std::getenv("KOKORO_PROFILE")) opts.EnableProfiling("profile");
        std::unique_ptr<Ort::Session> session;
        std::string loaded;
        for(size_t job=0; job<jobs.size(); ++job) {
            const auto& [input,output]=jobs[job];
            std::vector<int64_t> ids;
            if(mode!="smart")ids=read_all<int64_t>(input+"/input_ids.bin");
            const bool encoder=(mode=="encoder" || mode=="both") && ids.size()==16;
            const bool vocoder=mode=="vocoder" || mode=="both";
            const char* file=mode=="smart"?"smart.onnx":mode=="bucket"?"bucket.onnx":mode=="late"?"late.onnx":encoder?(vocoder?"both.onnx":"encoder-hybrid.onnx"):(vocoder?"vocoder.onnx":"cpu.onnx");
            auto start=Clock::now();
            if (loaded!=file) {
                session.reset();
                session=std::make_unique<Ort::Session>(env,file,opts);
                loaded=file;
                std::cout<<std::fixed<<std::setprecision(3)
                         <<"{\"model\":\""<<file<<"\",\"init_ms\":"<<milliseconds(start)<<"}"<<std::endl;
            }
            if(mode=="smart") {smart_job(*session,stats,input,output,reps,warm,job); continue;}
            auto style=read_all<float>(input+"/style.bin"), speed=read_all<float>(input+"/speed.bin");
            if(ids.size()<2 || style.size()!=256 || speed.size()!=1 || (!std::isfinite(speed[0]) || speed[0]<=0.f))
                throw std::invalid_argument("Expected [1,L], [1,256] and positive speed[1]");
            auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
            std::array<Ort::Value,3> x={tensor(mem,ids,{1,int64_t(ids.size())}),
                tensor(mem,style,{1,256}),tensor(mem,speed,{1})};
            const char* names[]={"input_ids","style","speed"}, *outputs[]={"waveform"};
            for(int i=-warm; i<reps;++i) {
                stats={}; start=Clock::now();
                auto y=session->Run(Ort::RunOptions{nullptr},names,x.data(),x.size(),outputs,1);
                auto elapsed=milliseconds(start);
                const size_t n=y[0].GetTensorTypeAndShapeInfo().GetElementCount();
                std::cout<<"{\"job\":"<<job<<",\"tokens\":"<<ids.size()<<",\"iteration\":"<<i<<",\"ms\":"<<elapsed<<",\"samples\":"<<n
                    <<",\"last_archive\":\""<<(stats.archives.empty()?"":stats.archives.back())<<"\""
                    <<",\"npu_runs\":"<<stats.calls<<",\"npu_ms\":"<<stats.ms
                    <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out<<"}"<<std::endl;
                if(i+1==reps) {
                    std::ofstream out(output,std::ios::binary);
                    out.write(reinterpret_cast<const char*>(y[0].GetTensorData<float>()),n*sizeof(float));
                    if(!out) throw std::runtime_error("Output write failed");
                }
            }
        }
        if(std::getenv("KOKORO_PROFILE")) {
            Ort::AllocatorWithDefaultOptions a;
            std::cout<<"{\"profile\":\""<<session->EndProfilingAllocated(a).get()<<"\"}"<<std::endl;
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}

