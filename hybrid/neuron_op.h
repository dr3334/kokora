#pragma once
#include <onnxruntime_cxx_api.h>
#include "bucket_buffers.h"
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <cstring>

// Only for the decoder's float->binary16 transfer. NEON FCVTN/FCVTN2
// use the process's default round-to-nearest, including subnormal inputs.
template<>
inline void kokora::pack_row(const float* src, size_t count, Ort::Float16_t* dst) {
    static_assert(sizeof(Ort::Float16_t)==2 && std::is_trivially_copyable_v<Ort::Float16_t>);
    size_t i=0;
    for(;i+8<=count;i+=8) {
        const auto lo=vcvt_f16_f32(vld1q_f32(src+i));
        const auto row=vcvt_high_f16_f32(lo,vld1q_f32(src+i+4));
        std::memcpy(dst+i,&row,sizeof(row));
    }
    for(;i<count;++i) dst[i]=Ort::Float16_t(src[i]);
}
#endif

using Clock = std::chrono::steady_clock;
inline double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
// The CLI is sequential. Archives are lazy and shared by its ORT model instances.
using NeuronModels = std::unordered_map<std::string, std::unique_ptr<kokora::NeuronSession>>;
struct NeuronEvent {
    const std::string* archive{};
    bool model_created{};
    kokora::LoadTiming load;
    double input_bind_ms{}, transfer_prep_ms{}, sync_ms{};
};
struct RunStats {
    size_t calls{}, bytes_in{}, bytes_out{};
    double ms{};
    std::vector<std::string> archives;
    bool timing{};
    std::vector<NeuronEvent> events;
    void reset() {
        calls=bytes_in=bytes_out=0;
        ms=0;
        archives.clear();
        events.clear();
    }
};
enum class NeuronLayout { Static, Bucket, Masks, Decoder };

struct NeuronKernel {
    std::string archive;
    kokora::NeuronSession* session{};
    NeuronModels& models;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int64_t> output_shape;
    std::vector<kokora::Buffer> in, out;
    RunStats& stats;
    const bool decoder;
    const bool exact=false;
    const int max_frames=200;
    const kokora::Buffer* constants;
    std::unique_ptr<kokora::BucketInputs<float>> packed_fp32;
    std::unique_ptr<kokora::BucketInputs<Ort::Float16_t>> packed_fp16;

    // One lazily constructed FP16 kernel per plan in a streaming decoder bank.
    NeuronKernel(std::string file, int cap, bool full, RunStats& s, NeuronModels& m,
                 const kokora::Buffer& weights)
        : archive(std::move(file)), models(m), output_shape{1,22,120*int64_t(cap)+1},
          in(full?4:8), out(1), stats(s), decoder(true), exact(full), max_frames(cap), constants(&weights) {
        if(cap<1 || cap>240 || !weights.bytes)
            throw std::invalid_argument("Invalid shared decoder plan");
        packed_fp16=std::make_unique<kokora::BucketInputs<Ort::Float16_t>>(cap,true);
        in.back()=weights;
    }

    NeuronKernel(const OrtKernelInfo* raw, RunStats& s, NeuronModels& m, NeuronLayout layout, bool half,
                 const kokora::Buffer* weights)
        : archive(Ort::ConstKernelInfo(raw).GetAttribute<std::string>("archive")), models(m),
          output_shape(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>("out_shape")),
          in(layout==NeuronLayout::Static ? Ort::ConstKernelInfo(raw).GetInputCount() :
             layout==NeuronLayout::Bucket ? 4 : 7), out(1), stats(s), decoder(layout==NeuronLayout::Decoder),
          constants(weights) {
        if(layout!=NeuronLayout::Static) {
            const auto cap=Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("capacity");
            if(cap<=0 || cap>200) throw std::invalid_argument("Invalid Kokoro bucket capacity");
            if(half) packed_fp16=std::make_unique<kokora::BucketInputs<Ort::Float16_t>>(cap,decoder);
            else packed_fp32=std::make_unique<kokora::BucketInputs<float>>(cap,decoder);
            return;
        }
        for(size_t i=0; i<in.size(); ++i)
            input_shapes.push_back(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>(
                ("in_shape_"+std::to_string(i)).c_str()));
    }
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            const bool packed=packed_fp32 || packed_fp16;
            if(ctx.GetInputCount()!=(packed?3:in.size())) throw std::runtime_error("Neuron input count changed");
            const auto prep=stats.timing ? Clock::now() : Clock::time_point{};
            NeuronEvent event;
            event.archive=&archive;
            if(packed) {
                auto a=ctx.GetInput(0), b=ctx.GetInput(1), style=ctx.GetInput(2);
                const auto as=a.GetTensorTypeAndShapeInfo().GetShape(), bs=b.GetTensorTypeAndShapeInfo().GetShape();
                const int64_t factor=decoder?1:2;
                if(as.size()!=3 || as[0]!=1 || as[1]!=(decoder?514:512) ||
                   as[2]<factor || as[2]>max_frames*factor || as[2]%factor ||
                   bs.size()!=3 || bs[0]!=1 || bs[1]!=22 || bs[2]!=120*(as[2]/factor)+1 ||
                   style.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{1,128})
                    throw std::runtime_error("Invalid inputs for packed Neuron bucket");
                size_t d=as[2]/factor;
                auto x0=a.GetTensorData<float>(), x1=b.GetTensorData<float>(), s=style.GetTensorData<float>();
                const auto pack_start=stats.timing ? Clock::now() : Clock::time_point{};
                auto bind=[&](const auto& ports) { std::copy(ports.begin(),ports.end(),in.begin()); };
                if(exact) {
                    bind(packed_fp16->prepare_full(d,x0,x1,s));
                } else if(in.size()>=7) {
                    bind(packed_fp32 ? packed_fp32->prepare_separate(d,x0,x1,s)
                                     : packed_fp16->prepare_separate(d,x0,x1,s));
                    // extract-shared appends a static port. Its backing memory
                    // is loaded once and must outlive the entire session cache.
                    if(in.size()==7 && constants && constants->bytes) in.push_back(*constants);
                } else bind(packed_fp32 ? packed_fp32->prepare(d,x0,x1,s) : packed_fp16->prepare(d,x0,x1,s));
                if(stats.timing) event.transfer_prep_ms=milliseconds(pack_start);
            } else for(size_t i=0; i<in.size(); ++i) {
                auto x=ctx.GetInput(i);
                if(x.GetTensorTypeAndShapeInfo().GetShape()!=input_shapes[i])
                    throw std::runtime_error("Neuron input does not match the compiled shape");
                in[i]={const_cast<void*>(x.GetTensorRawData()),x.GetTensorSizeInBytes()};
            }
            auto y=ctx.GetOutput(0,output_shape);
            out[0]={y.GetTensorMutableRawData(),y.GetTensorSizeInBytes()};
            if(stats.timing) event.input_bind_ms=milliseconds(prep);
            if(!session) {
                auto found=models.find(archive);
                if(found==models.end()) {
                    auto loaded=std::make_unique<kokora::NeuronSession>(archive.c_str(), stats.timing ? &event.load : nullptr);
                    found=models.emplace(archive,std::move(loaded)).first;
                    event.model_created=true;
                }
                session=found->second.get();
            }
            const auto start=Clock::now();
            session->run(in,out);
            event.sync_ms=milliseconds(start);
            stats.ms+=event.sync_ms; ++stats.calls; stats.archives.push_back(archive);
            for(auto b:in) stats.bytes_in+=b.bytes;
            stats.bytes_out+=out[0].bytes;
            if(stats.timing) stats.events.push_back(event);
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};
struct NeuronOp : Ort::CustomOpBase<NeuronOp, NeuronKernel, true> {
    RunStats& stats;
    size_t arity;
    std::shared_ptr<NeuronModels> models;
    std::string name;
    ONNXTensorElementDataType type;
    NeuronLayout layout;
    const kokora::Buffer* constants=nullptr;
    // Older callers use the bool form: true is the four-port packed ABI.
    NeuronOp(RunStats& s, size_t n, bool half=false, std::shared_ptr<NeuronModels> cache={}, bool pack=false)
        : NeuronOp(s,n,half,std::move(cache),pack?NeuronLayout::Bucket:NeuronLayout::Static) {}
    NeuronOp(RunStats& s, size_t n, bool half, std::shared_ptr<NeuronModels> cache, NeuronLayout kind)
        : stats(s), arity(n), models(cache ? std::move(cache) : std::make_shared<NeuronModels>()),
        name((kind==NeuronLayout::Decoder?"NeuronDecoder":kind==NeuronLayout::Masks?"NeuronRunMasks":
              kind==NeuronLayout::Bucket?"NeuronRunBucket":n==1?"NeuronRun":"NeuronRun"+std::to_string(n))+(half?"Fp16":"")),
        type(half?ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT), layout(kind) {}
    const char* GetName() const { return name.c_str(); }
    size_t GetInputTypeCount() const { return arity; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const {return layout==NeuronLayout::Static?type:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return type;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out) const noexcept {
        try { *out=new NeuronKernel(info,stats,*models,layout,type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,constants); return nullptr; }
        catch(const std::exception& e){return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};
