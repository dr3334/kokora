#pragma once
#include <arm_neon.h>
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

// Four independent windows per register. Use the same Bluestein convention as
// ORT 1.24.3 (cpu/signal/dft.cc), including both independently rounded roots.
// Conventional even +/- odd butterflies are not bitwise compatible here.
namespace zh11 {

class Fft20 {
    using Vec = float32x4_t;
    struct Quad {
        Vec r, i;
        Quad operator+(Quad z) const { return {r+z.r, i+z.i}; }
        Quad operator*(Quad z) const {
#pragma clang fp contract(off)
            return {r*z.r-i*z.i, r*z.i+i*z.r};
        }
    };
    using Work = std::array<Quad,64>;
    Work roots, kernel{};
    std::array<Quad,20> chirp;
    std::array<float,20> window;

    static Quad unit(float theta) {
        return {vdupq_n_f32(std::cos(theta)), vdupq_n_f32(std::sin(theta))};
    }
    static unsigned slot(unsigned j) { return __builtin_bitreverse32(j)>>26; }

    void transform(Work& a) const {
        for(unsigned span=1;span<=32;span*=2) {
            for(unsigned base=0;base<64;base+=2*span) {
                for(unsigned j=0;j<span;++j) {
                    unsigned k=j*(32/span);
                    auto x=a[base+j], y=a[base+j+span];
                    a[base+j]=x+roots[k]*y;
                    a[base+j+span]=x+roots[k+32]*y;
                }
            }
        }
    }

    void four(const float* x, float* re, float* im, size_t stride, size_t n) const {
        Work a{}, b;
        // Repeat the final input window only in lanes that will not be stored.
        const float* p1=x+5*(n>1);
        const float* p2=x+5*std::min<size_t>(2,n-1);
        const float* p3=x+5*(n-1);
        for(unsigned j=0;j<20;++j) {
            Vec v=Vec{x[j],p1[j],p2[j],p3[j]}*window[j];
            a[slot(j)]={v*chirp[j].r,v*chirp[j].i};
        }
        transform(a);
        for(unsigned j=0;j<64;++j) b[slot(j)]=a[j]*kernel[j];
        transform(b);
        for(unsigned j=0;j<11;++j) {
            // Forward transform reused for inverse by reversing the output.
            auto y=b[(64-j)&63]*chirp[j];
            y.r*=1.f/64; y.i*=1.f/64;
            if(n==4) {
                vst1q_f32(re+j*stride,y.r); vst1q_f32(im+j*stride,y.i);
            } else for(size_t f=0;f<n;++f) {
                re[j*stride+f]=y.r[f]; im[j*stride+f]=y.i[f];
            }
        }
    }

    struct Task {
        const Fft20& plan;
        const float* x;
        float* re;
        float* im;
        size_t frames, blocks, stripes;
        static void call(void* p, size_t stripe) noexcept {
            const auto& t=*static_cast<Task*>(p);
            for(size_t b=t.blocks*stripe/t.stripes;b<t.blocks*(stripe+1)/t.stripes;++b) {
                size_t f=4*b;
                t.plan.four(t.x+5*f,t.re+f,t.im+f,t.frames,std::min<size_t>(4,t.frames-f));
            }
        }
    };

public:
    explicit Fft20(const std::vector<float>& w) {
        if(w.size()!=20) throw std::invalid_argument("Expected the original STFT20 window");
        std::copy(w.begin(),w.end(),window.begin());
        constexpr float pi=3.14159265358979323846f;
        for(unsigned j=0;j<64;++j) roots[j]=unit((-2*pi/64)*j);
        for(unsigned j=0;j<20;++j) {
            chirp[j]=unit(-pi*j*j/20);
            Quad c{chirp[j].r,-chirp[j].i};
            kernel[slot(j)]=c;
            if(j) kernel[slot(64-j)]=c;
        }
        transform(kernel);
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto in=ctx.GetInput(0);
            auto shape=in.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=2 || shape[0]!=1 || shape[1]<20)
                throw std::invalid_argument("Expected one real signal of at least 20 samples");
            size_t frames=1+(shape[1]-20)/5;
            const int64_t dims[]{1,11,static_cast<int64_t>(frames)};
            auto re=ctx.GetOutput(0,dims,3), im=ctx.GetOutput(1,dims,3);
            Task t{*this,in.GetTensorData<float>(),re.GetTensorMutableData<float>(),
                   im.GetTensorMutableData<float>(),frames,(frames+3)/4,
                   std::min<size_t>(4,(frames+255)/256)};
            ctx.ParallelFor(Task::call,t.stripes,t.stripes,&t);
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};

struct FftOp : Ort::CustomOpBase<FftOp,Fft20,true> {
    const char* GetName() const { return "Bluestein20"; }
    size_t GetInputTypeCount() const { return 1; }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out) const noexcept {
        try {
            *out=new Fft20(Ort::ConstKernelInfo(info).GetAttributes<float>("window"));
            return nullptr;
        } catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};
} // namespace zh11
