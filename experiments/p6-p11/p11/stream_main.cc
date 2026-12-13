#include "neuron_op.h"
#include "parallel_stft.h"
#include "smart_stream.h"
#include <unistd.h>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>

template<class T> std::vector<T> read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary|std::ios::ate);
    const auto n=f.tellg();
    if (!f || n<=0 || static_cast<size_t>(n)%sizeof(T)) throw std::runtime_error("Invalid input: "+path);
    std::vector<T> v(static_cast<size_t>(n)/sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),n);
    if(!f) throw std::runtime_error("Read failed: "+path);
    return v;
}
template<class T> void write_binary(const std::string& path,const std::vector<T>& v) {
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    f.close();
    if(!f) throw std::runtime_error("Write failed: "+path);
}

struct Pipe {
    int rd=-1,wr=-1;
    std::thread reader;
    std::exception_ptr reader_err;
    Clock::time_point request, first_read{}, last_read{};
    double encode_ms=0, write_ms=0;
    std::vector<char> bytes;

    static void write_all(int fd,const char* p,size_t remain) {
        while(remain) {
            const ssize_t n=write(fd,p,remain);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw std::runtime_error("PCM write failed");
            p+=n; remain-=n;
        }
    }
    // Optional downstream PCM16 sink, owned by the caller. The default
    // remains the in-process consumer used by the P11/P12 benchmarks.
    using Sink=void(*)(const char*,size_t);
    explicit Pipe(Sink relay=nullptr) {
        int d[2];
        if(pipe(d)) throw std::runtime_error("pipe failed");
        rd=d[0]; wr=d[1];
        try {
            reader=std::thread([this,relay]{
                try {
                    std::array<char,4096> chunk{};
                    for(;;) {
                        const ssize_t n=read(rd,chunk.data(),chunk.size());
                        if(n<0 && errno==EINTR) continue;
                        if(n<0) throw std::runtime_error("PCM read failed");
                        if(n==0) break;
                        last_read=Clock::now();
                        if(bytes.size()<2 && bytes.size()+size_t(n)>=2) first_read=last_read;
                        if(relay) relay(chunk.data(),size_t(n));
                        bytes.insert(bytes.end(),chunk.data(),chunk.data()+n);
                    }
                } catch(...) { reader_err=std::current_exception(); close(rd); rd=-1; }
            });
        } catch(...) { close(wr); close(rd); throw; }
    }
    ~Pipe() {
        if(wr>=0) close(wr);
        if(reader.joinable()) reader.join();
        if(rd>=0) close(rd);
    }
    void start(Clock::time_point t) { request=t; }
    void send(const std::vector<float>& y) {
        auto t=Clock::now();
        std::vector<int16_t> pcm;
        pcm.reserve(y.size());
        for(float v:y) {
            if(!std::isfinite(v)) throw std::runtime_error("nonfinite PCM");
            pcm.push_back(static_cast<int16_t>(std::nearbyintf(std::clamp(v,-1.0f,1.0f)*32767.0f)));
        }
        encode_ms+=milliseconds(t);
        t=Clock::now();
        write_all(wr,reinterpret_cast<const char*>(pcm.data()),pcm.size()*sizeof(int16_t));
        write_ms+=milliseconds(t);
    }
    double since(Clock::time_point time) const {
        return std::chrono::duration<double,std::milli>(time-request).count();
    }
    void finish() {
        close(wr); wr=-1;
        reader.join();
        if(reader_err) std::rethrow_exception(reader_err);
    }
};
long status_kb(const char* file,const std::string& name) {
    std::ifstream f(file);
    for(std::string t;std::getline(f,t);) if(t.rfind(name+":",0)==0)
        return std::stol(t.substr(name.size()+1));
    return -1;
}
struct Mark {double ready, sent;};
int main(int argc, char** argv) {
    try {
        if(argc!=6) throw std::invalid_argument("p11-stream batch|stream|short INPUT DEST_STEM RUNS WARMUPS");
        const std::string mode=argv[1], input=argv[2], stem=argv[3];
        if(mode!="batch" && mode!="stream" && mode!="short") throw std::invalid_argument("Unknown delivery mode");
        const int runs=std::stoi(argv[4]), warmups=std::stoi(argv[5]);
        if(runs<1 || warmups<0) throw std::invalid_argument("Invalid run count");
        // Preserve the offline comparator's same CPU EP, opts and custom domains.
        const char* model=std::getenv("KOKORA_USE_ORT");
        const char* voice=std::getenv("KOKORA_VOICE");
        if(!model || !voice) throw std::invalid_argument("KOKORA_USE_ORT and KOKORA_VOICE required");
        auto ids=read_all<int64_t>(input+"/input_ids.bin");
        auto marks=read_all<uint8_t>(input+"/cuts.bin");
        auto speed=read_all<float>(input+"/speed.bin");
        auto bank=read_all<float>(voice);
        if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 || !std::isfinite(speed[0]) || speed[0]<=0 ||
            bank.size()<512 || bank.size()%256) throw std::invalid_argument("Invalid Smart input");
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
        Ort::CustomOpDomain cpu_domain("org.kokora.cpu"); cpu_domain.Add(&stft);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4); opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        opts.Add(domain); opts.Add(cpu_domain);
        const auto t_init=Clock::now();
        Ort::Session session(env,model,opts);
        std::cout<<std::fixed<<std::setprecision(3)<<"{\"init_ms\":"<<milliseconds(t_init)<<"}"<<std::endl;
        for(int i=-warmups;i<runs;++i) {
            stats.reset();
            Pipe pipe;
            const auto start=Clock::now(); pipe.start(start);
            std::vector<Mark> times;
            smart::Synthesis synth{session,ids,marks,bank,speed};
            synth.short_first=mode=="short";
            synth.on_part=[&](const smart::Part& part){
                const double ready=milliseconds(start);
                times.push_back({ready, -1});
                if(mode!="batch") {
                    pipe.send(part.wave);
                    times.back().sent=milliseconds(start);
                }
            };
            synth.render(0,ids.size());
            const double producer_done=milliseconds(start);
            if(mode=="batch") for(size_t j=0;j<synth.parts.size();++j) {
                pipe.send(synth.parts[j].wave);
                times[j].sent=milliseconds(start);
            }
            pipe.finish();
            size_t count=0, symbols=0;
            for(const auto& part:synth.parts) {
                if(part.begin!=symbols || part.end<=part.begin || part.frames<1 || part.frames>200 ||
                   part.wave.size()!=size_t(600*part.frames)) throw std::runtime_error("Invalid accounting");
                symbols=part.end; count+=part.wave.size();
            }
            if(symbols!=ids.size() || synth.parts.size()!=times.size() || stats.calls!=times.size() ||
               pipe.bytes.size()!=sizeof(int16_t)*count) throw std::runtime_error("Incomplete stream");
            const auto hwm=status_kb("/proc/self/status","VmHWM");
            const auto pss=status_kb("/proc/self/smaps_rollup","Pss");
            std::cout<<"{\"mode\":"<<std::quoted(mode)<<",\"iteration\":"<<i
                     <<",\"symbols\":"<<symbols<<",\"samples\":"<<count<<",\"d_s\":"<<(count/24000.0)
                     <<",\"first_model_segment_ms\":"<<times.front().ready
                     <<",\"producer_render_done_ms\":"<<producer_done
                     <<",\"first_pcm16_read_ms\":"<<pipe.since(pipe.first_read)
                     <<",\"last_pcm16_read_ms\":"<<pipe.since(pipe.last_read)
                     <<",\"encode_ms\":"<<pipe.encode_ms<<",\"pipe_write_ms\":"<<pipe.write_ms
                     <<",\"peak_rss_kb\":"<<hwm<<",\"pss_kb\":"<<pss
                     <<",\"duration_only_runs\":"<<synth.probes<<",\"npu_runs\":"<<stats.calls
                     <<",\"npu_ms\":"<<stats.ms<<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out
                     <<",\"parts\":[";
            for(size_t j=0;j<synth.parts.size();++j) {
                const auto& p=synth.parts[j];
                std::cout<<(j?",":"")<<"{\"begin\":"<<p.begin<<",\"end\":"<<p.end<<",\"frames\":"<<p.frames
                         <<",\"archive\":"<<std::quoted(stats.archives[j])
                         <<",\"ready_ms\":"<<times[j].ready<<",\"sent_ms\":"<<times[j].sent<<"}";
            }
            std::cout<<"]}"<<std::endl;
            if(i==runs-1) {
                std::vector<float> y; y.reserve(count);
                for(const auto& part:synth.parts) y.insert(y.end(),part.wave.begin(),part.wave.end());
                write_binary(stem+".f32",y);
                write_binary(stem+".pcm16",pipe.bytes);
            }
        }
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
