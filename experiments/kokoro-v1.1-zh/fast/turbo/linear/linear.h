#pragma once
#include <arm_neon.h>
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace zh11 {

// A [1,M,K], B [N/16,K,16] pre-interleaved by output channel. Keep K in
// increasing order, with the same 256-element partial sums as packed SGEMM.
struct Linear {
    static constexpr int block=256;
    struct Work {
        const float* a;
        const float* b;
        float* y;
        int m,k,n;
        template<int R>
        static inline void dot(const float* x,const float* w,float* y,int k,int n,bool add) {
            float32x4_t acc[R][4]{};
            for(int d=0;d<block;d+=4) {
                float32x4_t v[R];
                #pragma unroll
                for(int r=0;r<R;r++) v[r]=vld1q_f32(x+r*k+d);
                #pragma unroll
                for(int t=0;t<4;t++) {
                    #pragma unroll
                    for(int j=0;j<4;j++) {
                        const auto wt=vld1q_f32(w+(d+t)*16+4*j);
                        #pragma unroll
                        for(int r=0;r<R;r++)
                            acc[r][j]=vfmaq_n_f32(acc[r][j],wt,v[r][t]);
                    }
                }
            }
            #pragma unroll
            for(int r=0;r<R;r++) {
                #pragma unroll
                for(int j=0;j<4;j++) {
                    auto dest=y+r*n+4*j;
                    vst1q_f32(dest,add?vaddq_f32(vld1q_f32(dest),acc[r][j]):acc[r][j]);
                }
            }
        }
        void column(int col) const {
            for(int i=0;i<k;i+=block) {
                auto x=a+i;
                auto w=b+col*k+16*i;
                auto dest=y+col;
                int r=0;
                for(;r+6<=m;r+=6) dot<6>(x+r*k,w,dest+r*n,k,n,i!=0);
                x+=r*k;
                dest+=r*n;
                switch(m-r) {
                    case 5: dot<5>(x,w,dest,k,n,i!=0); break;
                    case 4: dot<4>(x,w,dest,k,n,i!=0); break;
                    case 3: dot<3>(x,w,dest,k,n,i!=0); break;
                    case 2: dot<2>(x,w,dest,k,n,i!=0); break;
                    case 1: dot<1>(x,w,dest,k,n,i!=0); break;
                }
            }
        }
        static void call(void* context,size_t task) {
            static_cast<const Work*>(context)->column(int(16*task));
        }
    };

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto a=ctx.GetInput(0),b=ctx.GetInput(1);
            auto x=a.GetTensorTypeAndShapeInfo().GetShape();
            auto w=b.GetTensorTypeAndShapeInfo().GetShape();
            if(x.size()!=3 || x[0]!=1 || x[1]<1 || x[1]>512 || w.size()!=3 || w[2]!=16 ||
               x[2]!=w[1] || (x[2]!=768 && x[2]!=2048) || (w[0]!=48 && w[0]!=128))
                throw std::invalid_argument("Unexpected v1.1 ALBERT projection");
            auto c=ctx.GetOutput(0,{1,x[1],w[0]*16});
            Work task{a.GetTensorData<float>(),b.GetTensorData<float>(),c.GetTensorMutableData<float>(),
                      int(x[1]),int(x[2]),int(w[0]*16)};
            ctx.ParallelFor(Work::call,task.n/16,0,&task);
            return nullptr;
        } catch(const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());
        }
    }
};

struct LinearOp : Ort::CustomOpBase<LinearOp,Linear,true> {
    const char* GetName() const {return "Linear16";}
    size_t GetInputTypeCount() const {return 2;}
    size_t GetOutputTypeCount() const {return 1;}
    ONNXTensorElementDataType GetInputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo*,void** out) const noexcept {
        try { *out=new Linear; return nullptr; }
        catch(const std::exception& e) {return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};

} // namespace zh11
