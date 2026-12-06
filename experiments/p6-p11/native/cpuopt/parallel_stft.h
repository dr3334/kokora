#pragma once
#include <onnxruntime_cxx_api.h>
#include <arm_neon.h>
#include <algorithm>
#include <exception>
#include <cstdlib>
#include <vector>

namespace kokora_cpu {
inline void store4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d,
                   float* dst, size_t stride) {
    auto ab=vtrnq_f32(a,b), cd=vtrnq_f32(c,d);
    vst1q_f32(dst, vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(cd.val[0])));
    vst1q_f32(dst+stride, vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(cd.val[1])));
    vst1q_f32(dst+2*stride,vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(cd.val[0])));
    vst1q_f32(dst+3*stride,vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(cd.val[1])));
}

// Source: [frames,11,2]. Store directly into the two [11,all_frames] ORT outputs.
inline void unpack(const float* src,size_t frames,float* re,float* im,size_t stride) {
    size_t f=0;
    for(;f+4<=frames;f+=4) {
        for (size_t k : {0U,4U,7U}) { // bin 7 is stored twice with identical values
            const float* s=src+22*f+2*k;
            auto a=vld2q_f32(s),b=vld2q_f32(s+22),c=vld2q_f32(s+44),d=vld2q_f32(s+66);
            store4(a.val[0],b.val[0],c.val[0],d.val[0],re+k*stride+f,stride);
            store4(a.val[1],b.val[1],c.val[1],d.val[1],im+k*stride+f,stride);
        }
    }
    for(;f<frames;++f) for(size_t k=0;k<11;++k) {
        re[k*stride+f]=src[22*f+2*k]; im[k*stride+f]=src[22*f+2*k+1];
    }
}

class StftKernel {
    static Ort::SessionOptions options() {
        Ort::SessionOptions o; o.SetIntraOpNumThreads(1); o.SetInterOpNumThreads(1);
        return o;
    }
    Ort::Session session_;
    struct Stripe {
        Ort::Session& session; float* x; size_t frames, chunks;
        float* re; float* im;
        std::vector<std::exception_ptr> errors;
        void run(size_t i) {
            size_t first=frames*i/chunks, stop=frames*(i+1)/chunks, count=stop-first;
            int64_t shape[]{1,static_cast<int64_t>((count-1)*5+20)};
            auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
            auto input=Ort::Value::CreateTensor<float>(mem,x+5*first,shape[1],shape,2);
            const char* in[]={"x"}, *out[]={"y"};
            auto y=session.Run(Ort::RunOptions{nullptr},in,&input,1,out,1);
            unpack(y.front().GetTensorData<float>(),count,re+first,im+first,frames);
        }
        static void call(void* ptr,size_t i) noexcept {
            auto& s=*static_cast<Stripe*>(ptr);
            try {s.run(i);} catch (...) {s.errors[i]=std::current_exception();}
        }
    };
public:
    StftKernel(Ort::Env& env,const std::string& model):session_(env,model.data(),model.size(),options()) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto v=ctx.GetInput(0);
            auto s=v.GetTensorTypeAndShapeInfo().GetShape();
            if(s.size()!=2 || s[0]!=1 || s[1]<20) throw std::invalid_argument("STFT20 expects [1,N>=20]");
            size_t frames=1+(s[1]-20)/5;
            const int64_t shape[]{1,11,static_cast<int64_t>(frames)};
            auto real=ctx.GetOutput(0,shape,3), imag=ctx.GetOutput(1,shape,3);
            const char* override_count=std::getenv("KLAB_STFT_CHUNKS");
            const size_t max_chunks=override_count?std::stoul(override_count):4;
            if(!max_chunks || max_chunks>8) throw std::invalid_argument("KLAB_STFT_CHUNKS must be 1..8");
            const size_t chunks=std::min(max_chunks,1+(frames-1)/256);
            Stripe task{session_,const_cast<float*>(v.GetTensorData<float>()),frames,chunks,
                        real.GetTensorMutableData<float>(),imag.GetTensorMutableData<float>(),
                        std::vector<std::exception_ptr>(chunks)};
            ctx.ParallelFor(Stripe::call,chunks,chunks,&task);
            for (auto& error:task.errors) if(error) std::rethrow_exception(error);
            return nullptr;
        } catch(const std::exception& e) {return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};
struct StftOp : Ort::CustomOpBase<StftOp, StftKernel, true> {
    Ort::Env& env;
    explicit StftOp(Ort::Env& e):env(e){}
    const char* GetName() const {return "ParallelStft20";}
    size_t GetInputTypeCount() const {return 1;}
    size_t GetOutputTypeCount() const {return 2;}
    ONNXTensorElementDataType GetInputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out) const noexcept {
        try {*out=new StftKernel(env,Ort::ConstKernelInfo(info).GetAttribute<std::string>("model_proto")); return nullptr;}
        catch(const std::exception& e){return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};
} // namespace kokora_cpu
