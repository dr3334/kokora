// CPU-only, one-stream runner for the local Zipformer 2023-02-16 small model.
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include "kaldi-native-fbank/csrc/online-feature.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace {
using MNN::Express::Executor;
using MNN::Express::Module;
using MNN::Express::NCHW;
using MNN::Express::VARP;
using MNN::Express::_Input;
using Clock=std::chrono::steady_clock;
#include "ports.hpp"

constexpr int rate=16000, feed=1600, tail=4800, n_fbank=80, window=39, advance=32;
constexpr int blank=0, unk=2, context=2, vocab_size=6254, hidden=512, n_out_frames=8;

double ms(Clock::duration dt) { return std::chrono::duration<double,std::milli>(dt).count(); }
size_t element_count(const Port& p) {
    return std::accumulate(p.dims.begin(),p.dims.end(),size_t{1},std::multiplies<>());
}
uint32_t little(const uint8_t* p,int bytes) {
    uint32_t value=0;
    for (int i=0;i<bytes;++i) value|=uint32_t(p[i])<<(8*i);
    return value;
}
std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto len=f.tellg();
    if (!f || len<=0) throw std::runtime_error("Could not open: "+path);
    std::vector<uint8_t> blob(static_cast<size_t>(len));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(blob.data()),len))
        throw std::runtime_error("Could not read: "+path);
    return blob;
}
struct Wave { std::string name; std::vector<float> samples; };
Wave read_wave(const std::string& path) {
    const auto blob=read_file(path);
    if (blob.size()<12 || std::memcmp(blob.data(),"RIFF",4) || std::memcmp(blob.data()+8,"WAVE",4))
        throw std::runtime_error("Invalid RIFF WAV: "+path);
    const uint8_t *data=nullptr;
    uint32_t bytes=0;
    bool valid_format=false;
    for (size_t offset=12;offset+8<=blob.size();) {
        const auto* chunk=blob.data()+offset;
        uint32_t length=little(chunk+4,4);
        if (length>blob.size()-offset-8) throw std::runtime_error("Truncated WAV: "+path);
        const auto* body=chunk+8;
        if (!std::memcmp(chunk,"fmt ",4) && length>=16)
            valid_format=little(body,2)==1 && little(body+2,2)==1 &&
                         little(body+4,4)==rate && little(body+14,2)==16;
        if (!std::memcmp(chunk,"data",4)) {
            data=body;
            bytes=length;
        }
        offset+=8+length+(length&1u);
    }
    if (!valid_format || !data || bytes==0 || bytes%2 || bytes/2>std::numeric_limits<int>::max())
        throw std::runtime_error("Expected 16kHz mono PCM16 WAV: "+path);
    Wave res{path,std::vector<float>(bytes/2)};
    for (uint32_t i=0;i<bytes/2;++i) res.samples[i]=int16_t(little(data+2*i,2))/32768.0f;
    return res;
}

std::vector<std::string> token_table(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> table(vocab_size);
    std::vector<bool> seen(vocab_size);
    for (std::string line;std::getline(f,line);) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        const auto split=line.find_last_of(" \t");
        if (split==std::string::npos) continue;
        const int id=std::stoi(line.substr(split+1));
        if (id < 0 || id>=vocab_size) continue; // The trailing #0/#1/#2 are outside the logit dimension.
        if (seen[id]) throw std::runtime_error("Duplicated token ID");
        auto piece=line.substr(0,split);
        if (piece.empty()) piece=" ";
        if (piece.compare(0,3,"\xe2\x96\x81")==0) piece.replace(0,3," ");
        table[id]=std::move(piece);
        seen[id]=true;
    }
    if (std::count(seen.begin(),seen.end(),true)!=vocab_size || table[blank]!="<blk>" || table[unk]!="<unk>")
        throw std::runtime_error("Wrong 6254-label Zipformer vocabulary");
    return table;
}
std::string compose(const std::vector<int>& tokens,const std::vector<std::string>& table) {
    std::string raw;
    for (int id:tokens) raw+=table.at(id);
    if (const auto first=raw.find_first_not_of(' '); first!=std::string::npos) raw.erase(0,first);
    else return {};
    // Model's vocabulary uses Latin and Han text, not byte-fallback tokens.
    // Recognizer removes a space between Han characters, but not at a
    // Chinese/Latin transition. Decode codepoint boundaries for that test.
    struct Cp { uint32_t id; size_t begin; size_t length; };
    std::vector<Cp> points;
    for (size_t i=0; i<raw.size();) {
        const uint8_t first=raw[i];
        const unsigned len=first<128 ? 1 : (first>>5)==6 ? 2 : (first>>4)==14 ? 3 : 4;
        if (i+len>raw.size()) throw std::runtime_error("Invalid UTF-8 token string");
        uint32_t id=first&(0xFFu>>(len==1?1:len+1));
        for(unsigned j=1;j<len;++j) id=(id<<6)|(static_cast<uint8_t>(raw[i+j])&0x3f);
        points.push_back({id,i,len}); i+=len;
    }
    auto han=[](uint32_t id) { return (id>=0x3400 && id<=0x9fff) || (id>=0xf900 && id<=0xfaff) ||
                                     (id>=0x20000 && id<=0x323af); };
    auto punct=[](uint32_t id) { return (id>=0x3000 && id<=0x303f) || id==0xff01 || id==0xff0c || id==0xff1a ||
                                    id==0xff1b || id==0xff1f || id=='.' || id==',' || id=='?' || id=='!'; };
    std::string text;
    for (size_t i=0;i<points.size();++i) {
        const auto p=points[i];
        if (i>0 && i+1<points.size() && p.id==' ' &&
            ((han(points[i-1].id)&&han(points[i+1].id))||punct(points[i+1].id))) continue;
        text.append(raw,p.begin,p.length);
    }
    return text;
}

class Network {
public:
    Network(const std::vector<Port>& ins,const std::vector<Port>& outs,const std::string& path,
            const std::shared_ptr<Executor::RuntimeManager>& runtime): ins_(ins), outs_(outs) {
        std::vector<std::string> input_names,output_names;
        for (const auto& p:ins) {
            input_names.emplace_back(p.name);
            args_.push_back(_Input(p.dims,NCHW,p.integer?halide_type_of<int32_t>():halide_type_of<float>()));
        }
        for (const auto& p:outs) output_names.emplace_back(p.name);
        model_.reset(Module::load(input_names,output_names,path.c_str(),runtime));
        if (!model_) throw std::runtime_error("MNN load failed: "+path);
    }
    template<class T>
    T* input(size_t i) {
        const auto& p=ins_.at(i);
        if (p.integer!=std::is_same_v<T,int32_t>) throw std::logic_error("Wrong input type");
        auto* data=args_.at(i)->writeMap<T>();
        if (!data) throw std::runtime_error(std::string("Could not map MNN input: ")+p.name);
        return data;
    }

    std::vector<VARP> execute() {
        auto ys=model_->onForward(args_);
        if (ys.size()!=outs_.size()) throw std::runtime_error("Invalid output count");
        return ys;
    }
    template<class T>
    const T* output(const std::vector<VARP>& ys,size_t i) const {
        const auto& p=outs_.at(i);
        if (p.integer!=std::is_same_v<T,int32_t>) throw std::logic_error("Wrong output type");
        const auto& y=ys.at(i);
        const auto* info=y->getInfo();
        if (!info || info->dim!=p.dims || info->type!=halide_type_of<T>())
            throw std::runtime_error(std::string("Unexpected MNN output shape/type: ")+p.name);
        const auto* data=y->readMap<T>();
        if (!data) throw std::runtime_error(std::string("Could not map MNN output: ")+p.name);
        return data;
    }
    void clear_input(size_t i) {
        const auto& p=ins_.at(i);
        if(p.integer) std::fill_n(input<int32_t>(i),element_count(p),0);
        else std::fill_n(input<float>(i),element_count(p),0.0f);
    }
private:
    const std::vector<Port>& ins_;
    const std::vector<Port>& outs_;
    std::unique_ptr<Module> model_;
    std::vector<VARP> args_;
};

class Recognizer {
public:
    Recognizer(const std::string& dir,int threads): runtime_(create_runtime(threads)),
        encoder_(encoder_input,encoder_output,dir+"/encoder.mnn",runtime_),
        decoder_(decoder_input,decoder_output,dir+"/decoder.mnn",runtime_),
        joiner_(joiner_input,joiner_output,dir+"/joiner.mnn",runtime_),
        table_(token_table(dir+"/tokens.txt")) {
        if (encoder_input.size()!=36 || encoder_output.size()!=36 ||
            encoder_input[0].dims!=std::vector<int>{1,window,n_fbank} ||
            encoder_output[0].dims!=std::vector<int>{1,n_out_frames,hidden})
            throw std::runtime_error("Incorrect encoder ABI");
        for(size_t j=1;j<encoder_input.size();++j)
            if (std::string(encoder_output[j].name)!="new_"+std::string(encoder_input[j].name) ||
                encoder_input[j].dims!=encoder_output[j].dims ||
                encoder_input[j].integer!=encoder_output[j].integer)
                throw std::runtime_error("Incorrect streaming state mapping");
    }
    struct Result { std::string text; double decode_ms; int steps; };
    Result run(const Wave& w) {
        knf::FbankOptions c;
        c.frame_opts.samp_freq=rate;
        c.frame_opts.frame_length_ms=25;
        c.frame_opts.frame_shift_ms=10;
        c.frame_opts.dither=0;
        c.frame_opts.snip_edges=false;
        c.frame_opts.remove_dc_offset=true;
        c.frame_opts.preemph_coeff=0.97f;
        c.frame_opts.window_type="povey";
        c.frame_opts.round_to_power_of_two=true;
        c.mel_opts.num_bins=n_fbank;
        c.mel_opts.low_freq=20;
        c.mel_opts.high_freq=-400;
        c.mel_opts.is_librosa=false;
        knf::OnlineFbank fbank(c);
        for (size_t j=1;j<encoder_input.size();++j) encoder_.clear_input(j);
        std::array<int32_t,context> token_history{-1,blank};
        std::vector<int> emitted;
        int steps=0,processed=0;
        Clock::duration decode_dt{};
        auto drain=[&]() {
            while (processed+window<fbank.NumFramesReady()) {
                const auto start=Clock::now();
                auto* feats=encoder_.input<float>(0);
                for(int j=0;j<window;++j) std::copy_n(fbank.GetFrame(processed+j),n_fbank,feats+j*n_fbank);
                auto ys=encoder_.execute();
                const float* frames=encoder_.output<float>(ys,0);
                // Copy the acoustic result before mapping next state/input buffers.
                std::array<float,n_out_frames*hidden> acoustic{};
                std::copy_n(frames,acoustic.size(),acoustic.begin());
                for(size_t j=1;j<ys.size();++j) {
                    if (encoder_input[j].integer) {
                        const int32_t* data=encoder_.output<int32_t>(ys,j);
                        // Inputs and outputs are different MNN tensors; the model does
                        // not reuse a state tensor as another state's output.
                        std::copy_n(data,element_count(encoder_output[j]),encoder_.input<int32_t>(j));
                    } else {
                        const float* data=encoder_.output<float>(ys,j);
                        std::copy_n(data,element_count(encoder_output[j]),encoder_.input<float>(j));
                    }
                }
                if (!steps) predict(token_history);
                for(int t=0;t<n_out_frames;++t) {
                    std::copy_n(acoustic.data()+t*hidden,hidden,joiner_.input<float>(0));
                    auto logits=joiner_.execute();
                    const auto* data=joiner_.output<float>(logits,0);
                    const int id=std::max_element(data,data+vocab_size)-data;
                    if (id!=blank && id!=unk) {
                        emitted.push_back(id);
                        token_history={token_history.back(),id};
                        predict(token_history);
                    }
                }
                ++steps;
                processed+=advance;
                decode_dt+=Clock::now()-start;
            }
        };
        for(size_t offset=0;offset<w.samples.size();) {
            const int n=std::min<size_t>(feed,w.samples.size()-offset);
            fbank.AcceptWaveform(rate,w.samples.data()+offset,n);
            offset+=n;
            drain();
        }
        const std::array<float,tail> zeros{};
        fbank.AcceptWaveform(rate,zeros.data(),tail);
        fbank.InputFinished();
        drain();
        if (!steps) throw std::runtime_error("WAV yielded no encoder steps");
        return {compose(emitted,table_),ms(decode_dt),steps};
    }
private:
    static auto create_runtime(int threads) -> std::shared_ptr<Executor::RuntimeManager> {
        MNN::ScheduleConfig cfg;
        cfg.type=MNN_FORWARD_CPU;
        cfg.numThread=threads;
        MNN::BackendConfig bac;
        bac.precision=MNN::BackendConfig::Precision_High;
        cfg.backendConfig=&bac;
        std::shared_ptr<Executor::RuntimeManager> rt(Executor::RuntimeManager::createRuntimeManager(cfg),
                                                    Executor::RuntimeManager::destroy);
        if (!rt) throw std::runtime_error("Could not initialize MNN CPU runtime");
        return rt;
    }
    void predict(const std::array<int32_t,context>& token_history) {
        std::copy(token_history.begin(),token_history.end(),decoder_.input<int32_t>(0));
        const auto ys=decoder_.execute();
        std::copy_n(decoder_.output<float>(ys,0),hidden,joiner_.input<float>(1));
    }
    std::shared_ptr<Executor::RuntimeManager> runtime_;
    Network encoder_,decoder_,joiner_;
    std::vector<std::string> table_;
};
std::string json_string(const std::string& s) {
    std::string x="\"";
    for (const unsigned char c:s) {
        if(c=='"'||c=='\\') { x+='\\'; x+=c; }
        else if(c<32){char buf[7];std::snprintf(buf,sizeof(buf),"\\u%04x",unsigned(c));x+=buf;}
        else x+=c;
    }
    return x+'"';
}
long pss() {
    std::ifstream f("/proc/self/smaps_rollup");
    for(std::string line;std::getline(f,line);) {
        long n=0;
        if(std::sscanf(line.c_str(),"Pss: %ld kB",&n)==1) return n;
    }
    return -1;
}
}
int main(int argc,char** argv) try {
    if(argc!=6) throw std::runtime_error("usage: recognize MODELDIR WAV_LIST THREADS REPEATS WARMUPS");
    const int threads=std::stoi(argv[3]),repeats=std::stoi(argv[4]),warmups=std::stoi(argv[5]);
    if(threads<1||repeats<1||warmups<0) throw std::runtime_error("Invalid run settings");
    std::ifstream f(argv[2]);
    std::vector<Wave> waves;
    for(std::string s;std::getline(f,s);) {
        if(!s.empty()&&s.back()=='\r') s.pop_back();
        waves.push_back(read_wave(s));
    }
    if(waves.empty()) throw std::runtime_error("Empty WAV list");
    // Keep results in a JSONL-only stream even if a backend emits diagnostics.
    const int fd=dup(STDOUT_FILENO);
    if(fd<0 || dup2(STDERR_FILENO,STDOUT_FILENO)<0) throw std::runtime_error("Could not redirect stdout");
    std::unique_ptr<FILE,decltype(&fclose)> out(fdopen(fd,"w"),fclose);
    if(!out) { close(fd); throw std::runtime_error("Could not open JSONL output"); }
    const auto begin=Clock::now();
    Recognizer r(argv[1],threads);
    const double load=ms(Clock::now()-begin);
    std::fprintf(out.get(),"{\"kind\":\"load\",\"ms\":%.6f,\"threads\":%d,\"provider\":\"cpu\",\"mode\":\"fast\",\"version\":\"mnn-3.6.2\"}\n",load,threads);
    std::fflush(out.get());
    auto run=[&](const char* kind,int i,const Wave& w) {
        const auto start=Clock::now();
        const auto result=r.run(w);
        const double elapsed=ms(Clock::now()-start);
        std::fprintf(out.get(),"{\"kind\":\"%s\",\"round\":%d,\"wav\":%s,\"samples\":%zu,\"ms\":%.6f,\"decode_ms\":%.6f,\"steps\":%d,\"text\":%s}\n",
            kind,i,json_string(w.name).c_str(),w.samples.size(),elapsed,result.decode_ms,result.steps,json_string(result.text).c_str());
        std::fflush(out.get());
    };
    for(int i=0;i<warmups;++i) run("warmup",i,waves[i%waves.size()]);
    for(int i=0;i<repeats;++i) for(const auto& w:waves) run("wav",i,w);
    rusage mem{};
    const long peak=getrusage(RUSAGE_SELF,&mem)==0?mem.ru_maxrss:-1;
    std::fprintf(out.get(),"{\"kind\":\"memory\",\"peak_rss_kib\":%ld,\"end_pss_kib\":%ld}\n",peak,pss());
    return std::fflush(out.get())!=0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
