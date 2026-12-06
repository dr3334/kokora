#include "wire.h"
#include "pcm_pipe.h"  // P12 exports the stock planner hook and read/status helpers.
#include "lab_options.h"
#include <charconv>
#include <cstring>
#include <sstream>

struct Options {
    unsigned port, requests;
    const char* token;
    const char* onnx;
    const char* ort;
    const char* voice;
    const char* short_input;
    const char* long_input;
};

static unsigned parse_uint(std::string_view value) {
    unsigned result=0;
    const auto r=std::from_chars(value.data(),value.data()+value.size(),result);
    if(r.ec!=std::errc{} || r.ptr!=value.data()+value.size())throw std::invalid_argument("Invalid integer argument");
    return result;
}

static Options options(int argc,char** argv) {
    if(argc!=8 && argc!=9)throw std::invalid_argument(
        "usage: p13-worker PORT TOKEN OFFLINE_ONNX FORMAT_ORT VOICE_BIN SHORT_DIR LONG_DIR [REQUEST_LIMIT]");
    const auto port=parse_uint(argv[1]);
    if(port>65535 || !p13::valid_token(argv[2]))throw std::invalid_argument("Invalid port or ASCII token");
    return {port,argc==9?parse_uint(argv[8]):0,argv[2],argv[3],argv[4],argv[5],argv[6],argv[7]};
}

class Engine {
    RunStats stats;
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"kokora"};
    std::shared_ptr<NeuronModels> models=std::make_shared<NeuronModels>();
    NeuronOp op{stats,1,false,models}, op2{stats,2,false,models}, op3{stats,3,false,models},
             op4{stats,4,false,models}, half4{stats,4,true,models},
             packed32{stats,3,false,models,true}, packed16{stats,3,true,models,true};
    Ort::CustomOpDomain domain{"org.kokora.neuron"};
    kokora_cpu::StftOp stft{env};
    Ort::CustomOpDomain cpu_domain{"org.kokora.cpu"};
    std::vector<float> bank;
    const char* backend="onnx";
    bool fallback=false;
    double session_ms=0;
    std::unique_ptr<MappedFile> mapped; // Mapping must live until after session destruction.
    std::unique_ptr<Ort::Session> session;

    static void frame_list(std::ostream& out,const std::vector<int>& frames) {
        out<<'[';
        for(size_t i=0;i<frames.size();++i)out<<(i?",":"")<<frames[i];
        out<<']';
    }
public:
    explicit Engine(const Options& cfg):bank(read_all<float>(cfg.voice)) {
        if(bank.size()<512 || bank.size()%256)throw std::invalid_argument("Invalid voice bank");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        domain.Add(&op); domain.Add(&op2); domain.Add(&op3); domain.Add(&op4); domain.Add(&half4);
        domain.Add(&packed32); domain.Add(&packed16);
        cpu_domain.Add(&stft);
        opts.Add(domain); opts.Add(cpu_domain);
        const auto t=Clock::now();
        // '-' explicitly requests the offline ONNX comparison route, not fallback.
        if(std::string_view(cfg.ort)!="-") {
            try {
                mapped=std::make_unique<MappedFile>(cfg.ort);
                if(mapped->size<8 || std::memcmp(static_cast<const char*>(mapped->data)+4,"ORTM",4))
                    throw std::runtime_error("Not an ORT flatbuffer");
                auto ort=opts.Clone();
                ort.AddConfigEntry("session.load_model_format","ORT");
                ort.AddConfigEntry("session.use_ort_model_bytes_directly","1");
                ort.AddConfigEntry("session.use_ort_model_bytes_for_initializers","1");
                session=std::make_unique<Ort::Session>(env,mapped->data,mapped->size,ort);
                backend="ort_mmap";
            } catch(const std::exception& e) {
                mapped.reset();
                fallback=true;
                std::cerr<<"P13 ORT mmap unavailable; using offline ONNX: "<<e.what()<<'\n';
            }
        }
        if(!session)session=std::make_unique<Ort::Session>(env,cfg.onnx,opts);
        session_ms=milliseconds(t);
    }

    void run(const std::string& input,p13::Reply& reply,Clock::time_point request,
             bool created,unsigned request_no) {
        auto ids=read_all<int64_t>(input+"/input_ids.bin");
        auto marks=read_all<uint8_t>(input+"/cuts.bin");
        auto speed=read_all<float>(input+"/speed.bin");
        if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 ||
           !std::isfinite(speed[0]) || speed[0]<=0)throw std::invalid_argument("Invalid smart input");
        stats.reset();
        smart::Synthesis synth{*session,ids,marks,bank,speed};
        size_t total=0,next=0;
        std::vector<int> frames;
        std::vector<int> segments_end;
        const auto begin_gen=Clock::now();
        double native_first_segment_ms=0;
        synth.on_part=[&](const smart::Part& part){
            if(part.begin!=next || part.end<=part.begin || part.frames<1 || part.frames>200 ||
               part.wave.size()!=size_t(600*part.frames))
                throw std::runtime_error("Invalid segment");
            if(frames.empty())native_first_segment_ms=milliseconds(request);
            reply.pcm(part.wave);
            frames.push_back(part.frames);
            segments_end.push_back(static_cast<int>(part.end));
            next=part.end;
            total+=part.wave.size();
        };
        synth.render(0,ids.size());
        const double generation_ms=milliseconds(begin_gen);
        if(frames.empty() || next!=ids.size() || frames.size()!=stats.calls)
            throw std::runtime_error("Incomplete segmentation");
        const auto rss=status_kb("/proc/self/status","VmHWM");
        const auto pss=status_kb("/proc/self/smaps_rollup","Pss");
        std::ostringstream out;
        out<<std::fixed<<std::setprecision(3)
           <<"{\"ok\":true,\"backend\":"<<std::quoted(backend)
           <<",\"fallback\":"<<(fallback?"true":"false")
           <<",\"session_created\":"<<(created?"true":"false")
           <<",\"session_load_count\":1,\"request_no\":"<<request_no
           <<",\"session_ms\":"<<(created?session_ms:0.0)
           <<",\"generation_ms\":"<<generation_ms
           <<",\"native_first_segment_ms\":"<<native_first_segment_ms
           <<",\"request_ms\":"<<milliseconds(request)
           <<",\"samples\":"<<total<<",\"npu_runs\":"<<stats.calls
           <<",\"npu_ms\":"<<stats.ms
           <<",\"duration_only_runs\":"<<synth.probes
           <<",\"input_bytes\":"<<stats.bytes_in<<",\"output_bytes\":"<<stats.bytes_out
           <<",\"peak_rss_kib\":"<<rss<<",\"pss_kib\":"<<pss<<",\"frames\":";
        frame_list(out,frames);
        out<<",\"segments_end\":";
        frame_list(out,segments_end);
        out<<'}';
        reply.trailer(out.str());
    }
};

int main(int argc,char** argv) {
    try {
        const auto cfg=options(argc,argv);
        p13::Fd listener(socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0));
        sockaddr_in addr{};
        addr.sin_family=AF_INET;
        addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        addr.sin_port=htons(static_cast<uint16_t>(cfg.port));
        if(bind(listener.get(),reinterpret_cast<sockaddr*>(&addr),sizeof(addr)) || listen(listener.get(),1))
            throw std::runtime_error("Cannot bind loopback listener");
        socklen_t n=sizeof(addr);
        if(getsockname(listener.get(),reinterpret_cast<sockaddr*>(&addr),&n))
            throw std::runtime_error("Cannot determine bound port");
        // Print exactly one control line; all diagnostics go to stderr.
        std::cout<<"READY "<<ntohs(addr.sin_port)<<std::endl;
        std::unique_ptr<Engine> engine;
        unsigned requests=0;
        while(!cfg.requests || requests<cfg.requests) {
            int accepted;
            do { accepted=accept4(listener.get(),nullptr,nullptr,SOCK_CLOEXEC); } while(accepted<0 && errno==EINTR);
            p13::Fd client(accepted);
            const timeval timeout{5,0};
            if(setsockopt(client.get(),SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout)))
                throw std::runtime_error("Cannot set reply timeout");
            p13::Reply reply(client.get());
            bool valid=false;
            try {
                const auto which=p13::fixture(p13::read_line(client.get()),cfg.token);
                if(which==p13::Fixture::Invalid)throw std::invalid_argument("Rejected request");
                valid=true;
                ++requests;
                const auto t=Clock::now();
                const bool created=!engine;
                if(created)engine=std::make_unique<Engine>(cfg);
                engine->run(which==p13::Fixture::Short?cfg.short_input:cfg.long_input,reply,t,created,requests);
            } catch(const std::exception& e) {
                if(valid)std::cerr<<"P13 request failed: "<<e.what()<<'\n';
                if(reply.can_trailer()) {
                    try {reply.trailer(valid?"{\"ok\":false,\"error\":\"inference_failed\"}":
                                              "{\"ok\":false,\"error\":\"bad_request\"}");}
                    catch(const std::exception&) {} // Peer may already have closed its socket.
                }
            }
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
