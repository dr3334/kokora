#include "parallel_stft.h"
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

int main(int argc,char** argv) try {
    bool bench=argc==2 && std::string(argv[1])=="--time";
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"check");
    kokora_cpu::StftOp stft(env); Ort::CustomOpDomain domain("org.kokora.cpu"); domain.Add(&stft);
    Ort::SessionOptions opts;opts.SetIntraOpNumThreads(4);opts.SetInterOpNumThreads(1);opts.Add(domain);
    Ort::Session orig(env,"cut.onnx",opts), fast(env,"cut_neon.onnx",opts);
    Ort::AllocatorWithDefaultOptions alloc;
    auto in=orig.GetInputNameAllocated(0,alloc), re=orig.GetOutputNameAllocated(0,alloc), im=orig.GetOutputNameAllocated(1,alloc);
    const char* ins[]={in.get()};const char* outs[]={re.get(),im.get()};
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    for(int frames: {1,2,3,4,7,255,256,257,1025,3121,7801,24001}) {
        if(bench && frames!=7801)continue;
        // Also test unused trailing samples in non-multiples of the hop.
        int64_t shape[]={1,static_cast<int64_t>((frames-1)*5+20+frames%5)};
        std::vector<float> x(shape[1]); for(size_t i=0;i<x.size();++i)
            x[i]=std::sin(0.009113*double(i))+0.007f*int((i*19+7)%23);
        auto t=Ort::Value::CreateTensor<float>(mem,x.data(),x.size(),shape,2);
        auto run=[&](Ort::Session& s){return s.Run(Ort::RunOptions{nullptr},ins,&t,1,outs,2);};
        auto a=run(orig), b=run(fast);
        for(size_t i=0;i<2;i++){
            if(a[i].GetTensorTypeAndShapeInfo().GetShape()!=b[i].GetTensorTypeAndShapeInfo().GetShape() ||
               a[i].GetTensorSizeInBytes()!=size_t(11*frames)*sizeof(float) ||
               std::memcmp(a[i].GetTensorRawData(),b[i].GetTensorRawData(),a[i].GetTensorSizeInBytes()))
                 throw std::runtime_error("mismatch at frame count "+std::to_string(frames));
        }
        std::printf("{\"frames\":%d,\"bitwise_equal\":true,\"elements\":%d}\n",frames,22*frames);
        if(bench) for(int mode: {0,1,1,0}){
            auto& s=mode?fast:orig;
            for(int i=-2;i<5;++i) {
                auto start=std::chrono::steady_clock::now(); auto out=run(s);
                double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                if(i>=0) std::printf("{\"mode\":\"%s\",\"ms\":%.4f}\n",mode?"neon":"original",ms);
            }
        }
    }
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
