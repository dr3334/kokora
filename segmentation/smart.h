#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>


namespace smart {
struct Part {
    size_t begin,end;
    int frames;
    std::vector<float> wave;
};
// Limit to a legal boundary. Prefer punctuation/word breaks over a phonetic cut;
// for the same kind choose the closest cut to an evenly sized segment.
inline size_t choose(size_t lo,size_t hi,const std::vector<uint8_t>& marks,
                     const std::vector<double>& prefix,double target,double limit) {
    size_t winner=0; double best=std::numeric_limits<double>::infinity();
    for(size_t k=lo+1;k<hi;++k) {
        if(!marks[k-1]) continue;
        const double used=prefix[k-lo];
        if(used>limit && winner) break;
        const double gap=std::abs(used-target)/std::max(1.,target);
        const double penalty=marks[k-1]==4?0.:marks[k-1]==3?.18:marks[k-1]==2?.36:1.6;
        const double score=gap+penalty+(used>limit?10.:0.);
        if(score<best) {best=score;winner=k;}
    }
    if(!winner)throw std::runtime_error("No legal phoneme break fits; increase speed or separate the phoneme sequence.");
    return winner;
}
struct Synthesis {
    Ort::Session& session;
    const std::vector<int64_t>& ids; // Original content only; insert BOS/EOS per candidate.
    const std::vector<uint8_t>& marks;
    std::vector<float>& voices;
    std::vector<float>& speed;
    size_t probes=0;
    std::vector<Part> parts;

    void render(size_t lo,size_t hi) {
        const size_t len=hi-lo;
        if(!len)throw std::runtime_error("Empty segment");
        const size_t max_tokens=std::min(size_t(510),voices.size()/256-1);
        if(len>max_tokens) {
            // Never send >512 model tokens. Break near the tokenizer limit, in order.
            while(hi-lo>max_tokens) {
                std::vector<double> unit(max_tokens+1);
                std::iota(unit.begin(),unit.end(),0.);
                size_t cut=choose(lo,lo+max_tokens+1,marks,unit,max_tokens,max_tokens);
                render(lo,cut);lo=cut;
            }
            render(lo,hi);return;
        }
        // Separators still belong to the recorded input span, but a synthetic
        // sentence boundary needs no leading/trailing space phoneme (vocab ID 16).
        size_t first=lo,last=hi;
        if(lo)while(first<last && ids[first]==16)++first;
        if(hi<ids.size())while(last>first && ids[last-1]==16)--last;
        if(first==last){first=lo;last=hi;}
        const size_t spoken=last-first;
        std::vector<int64_t> tokens(spoken+2,0);
        std::copy(ids.begin()+first,ids.begin()+last,tokens.begin()+1);
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        int64_t id_shape[]={1,static_cast<int64_t>(spoken+2)},st_shape[]={1,256},sp_shape[]={1};
        Ort::Value x[]={Ort::Value::CreateTensor<int64_t>(mem,tokens.data(),tokens.size(),id_shape,2),
            Ort::Value::CreateTensor<float>(mem,voices.data()+256*spoken,256,st_shape,2),
            Ort::Value::CreateTensor<float>(mem,speed.data(),1,sp_shape,1)};
        const char* in[]={"input_ids","style","speed"}, *out[]={"waveform","token_durations"};
        auto y=session.Run(Ort::RunOptions{nullptr},in,x,3,out,2);
        const size_t samples=y[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if(y[1].GetTensorTypeAndShapeInfo().GetElementCount()!=spoken+2)
            throw std::runtime_error("Unexpected token-duration shape");
        const auto* raw=y[1].GetTensorData<int64_t>();
        for(size_t i=0;i<spoken+2;++i) if(raw[i]<=0)throw std::runtime_error("Invalid model duration; check speed");
        std::vector<int64_t> d(len+2,0);
        d.front()=raw[0];d.back()=raw[spoken+1];
        std::copy(raw+1,raw+1+spoken,d.begin()+1+(first-lo));
        if(samples) {
            if(samples>120000 || samples!=600.*std::accumulate(d.begin(),d.end(),0.))
                throw std::runtime_error("Waveform violates duration contract");
            auto p=y[0].GetTensorData<float>();
            parts.push_back({lo,hi,int(samples/600),std::vector<float>(p,p+samples)});
            return;
        }
        ++probes;
        if(len==1)throw std::runtime_error("One phoneme with BOS/EOS exceeds 5 seconds at this speed");
        // Plan all children from the actual rejected parent's token durations. Re-check
        // each child with its own style row and fresh BOS/EOS before committing audio.
        const double budget=std::max(1.,200.-double(d[0])-double(d[len+1])-2.);
        size_t start=lo;
        while(start<hi) {
            std::vector<double> sum(hi-start+1,0.);
            for(size_t k=start;k<hi;++k)sum[k-start+1]=sum[k-start]+double(d[k-lo+1]);
            if(start!=lo && sum.back()<=budget){render(start,hi);break;}
            if(hi-start==1){render(start,hi);break;}
            const double groups=std::max(2.,std::ceil(sum.back()/budget));
            const size_t cut=choose(start,hi,marks,sum,sum.back()/groups,budget);
            render(start,cut);start=cut;
        }
    }
};
} // namespace smart

