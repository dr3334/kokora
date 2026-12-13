#pragma once
#include <arm_neon.h>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace zh11 {

// Table indexed by the entire FP16 bit pattern, not by a quantized phase.
// These are the output phase and magnitude, not the generator's Snake.
struct Polar {
    struct Unit { float c,s; };
    float magnitude[65536];
    Unit phase[65536];
    Polar() {
        for(unsigned j=0;j<65536;++j) {
            float x=Ort::Float16_t::FromBits(static_cast<uint16_t>(j)).ToFloat();
            if(!std::isfinite(x)) {
                magnitude[j]=NAN;
                phase[j]={NAN,NAN};
                continue;
            }
            magnitude[j]=std::exp(x);
            float theta=std::sin(x);
            phase[j]={std::cos(theta),std::sin(theta)};
        }
    }
    static const Polar& lut() {
        static const Polar values;
        return values;
    }
};

template<class T>
class Overlap {
    std::vector<float> basis, window, work;
public:
    explicit Overlap(const OrtKernelInfo* raw)
        : basis(Ort::ConstKernelInfo(raw).GetAttributes<float>("basis")),
          window(Ort::ConstKernelInfo(raw).GetAttributes<float>("envelope")) {
        if(basis.size()!=22*20 || window.size()!=20)
            throw std::invalid_argument("Invalid iSTFT coefficients");
        for(size_t i=10;i<20;++i)
            if(!(window[i]>0)) throw std::invalid_argument("Invalid iSTFT envelope");
    }
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto v=ctx.GetInput(0), n=ctx.GetInput(1);
            auto shape=v.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3 || shape[0]!=1 || shape[1]!=22 || shape[2]<121 ||
               shape[2]>120*240+1 || (shape[2]-1)%120 || n.GetTensorTypeAndShapeInfo().GetElementCount()!=1)
                throw std::invalid_argument("Expected [1,22,120D+1] and valid frame count");
            const int64_t valid=*n.GetTensorData<int64_t>();
            if(valid<121 || valid>shape[2] || (valid-1)%120)
                throw std::invalid_argument("Invalid spectrum frame count");
            const int64_t samples=(valid-1)*5;
            work.assign(samples+20,0.f);
            auto x=v.GetTensorData<T>();
            const size_t stride=shape[2];
            const Polar* table=nullptr;
            if constexpr (std::is_same_v<T,Ort::Float16_t>) table=&Polar::lut();
            for(int64_t f=0;f<valid;++f) {
                auto frame=work.data()+f*5;
                float32x4_t row[5];
                for(unsigned j=0;j<5;++j) row[j]=vld1q_f32(frame+4*j);
                for(unsigned k=0;k<11;++k) {
                    const auto m=x[k*stride+f], p=x[(11+k)*stride+f];
                    float re,im;
                    if constexpr (std::is_same_v<T,Ort::Float16_t>) {
                        auto u=table->phase[p.val];
                        const float a=table->magnitude[m.val];
                        re=a*u.c; im=a*u.s;
                    } else {
                        float theta=std::sin(p), a=std::exp(m);
                        re=a*std::cos(theta); im=a*std::sin(theta);
                    }
                    const float* b=basis.data()+20*k;
                    for(unsigned j=0;j<5;++j) {
                        row[j]=vfmaq_n_f32(row[j],vld1q_f32(b+4*j),re);
                        row[j]=vfmaq_n_f32(row[j],vld1q_f32(b+220+4*j),im);
                    }
                }
                for(unsigned j=0;j<5;++j) vst1q_f32(frame+4*j,row[j]);
            }
            // The exported graph divides only at the 20 stored window_sum
            // positions, multiplies by 4, and crops ten samples at each end.
            // The common outer graph retains the official 2/3 gain.
            for(unsigned j=10;j<20;++j) work[j]/=window[j];
            auto out=ctx.GetOutput(0,std::vector<int64_t>{1,samples});
            float* dst=out.GetTensorMutableData<float>();
            for(int64_t j=0;j<samples;++j) dst[j]=4.f*work[j+10];
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};

template<class T>
struct OverlapOp : Ort::CustomOpBase<OverlapOp<T>,Overlap<T>,true> {
    static constexpr bool half=std::is_same_v<T,Ort::Float16_t>;
    const char* GetName() const { return half?"Overlap20Fp16":"Overlap20"; }
    size_t GetInputTypeCount() const { return 2; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        if(i) return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        return half?ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out) const noexcept {
        try { *out=new Overlap<T>(info); return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};
} // namespace zh11
