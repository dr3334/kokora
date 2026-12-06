#pragma once
#include <onnxruntime_cxx_api.h>
#include "bucket_buffers.h"
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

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
    double input_bind_ms{}, transfer_prep_ms{}, sync_ms{}, output_alloc_ms{};
    kokora::RunTiming stages;
    std::vector<std::vector<int64_t>> actual_inputs;
    std::vector<size_t> port_bytes;
    std::vector<int64_t> actual_output;
};
struct RunStats {
    size_t calls{}, bytes_in{}, bytes_out{};
    double ms{};
    std::vector<std::string> archives;
    bool timing{}, async{};
    std::vector<NeuronEvent> events;
    void reset() {
        calls=bytes_in=bytes_out=0;
        ms=0;
        archives.clear();
        events.clear();
    }
};
struct NeuronKernel {
    std::string archive;
    kokora::NeuronSession* session{};
    NeuronModels& models;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int64_t> output_shape;
    std::vector<kokora::Buffer> in, out;
    RunStats& stats;
    std::unique_ptr<kokora::BucketInputs<float>> packed_fp32;
    std::unique_ptr<kokora::BucketInputs<Ort::Float16_t>> packed_fp16;

    NeuronKernel(const OrtKernelInfo* raw, RunStats& s, NeuronModels& m, bool packed, bool half)
        : archive(Ort::ConstKernelInfo(raw).GetAttribute<std::string>("archive")), models(m),
          output_shape(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>("out_shape")),
          in(packed ? 4 : Ort::ConstKernelInfo(raw).GetInputCount()), out(1), stats(s) {
        if(packed) {
            const auto cap=Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("capacity");
            if(cap<=0 || cap>200) throw std::invalid_argument("Invalid Kokoro bucket capacity");
            if(half) packed_fp16=std::make_unique<kokora::BucketInputs<Ort::Float16_t>>(cap);
            else packed_fp32=std::make_unique<kokora::BucketInputs<float>>(cap);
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
                if(as.size()!=3 || as[0]!=1 || as[1]!=512 || as[2]<2 || as[2]>400 || as[2]%2 ||
                   bs.size()!=3 || bs[0]!=1 || bs[1]!=22 || bs[2]!=60*as[2]+1 ||
                   style.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{1,128})
                    throw std::runtime_error("Invalid inputs for packed Neuron bucket");
                size_t d=as[2]/2;
                auto x0=a.GetTensorData<float>(), x1=b.GetTensorData<float>(), s=style.GetTensorData<float>();
                const auto pack_start=stats.timing ? Clock::now() : Clock::time_point{};
                const auto ports=packed_fp32 ? packed_fp32->prepare(d,x0,x1,s) : packed_fp16->prepare(d,x0,x1,s);
                std::copy(ports.begin(),ports.end(),in.begin());
                if(stats.timing) event.transfer_prep_ms=milliseconds(pack_start);
            } else for(size_t i=0; i<in.size(); ++i) {
                auto x=ctx.GetInput(i);
                if(x.GetTensorTypeAndShapeInfo().GetShape()!=input_shapes[i])
                    throw std::runtime_error("Neuron input does not match the compiled shape");
                in[i]={const_cast<void*>(x.GetTensorRawData()),x.GetTensorSizeInBytes()};
            }
            if(stats.timing) event.input_bind_ms=milliseconds(prep);
            const auto alloc=stats.timing?Clock::now():Clock::time_point{};
            auto y=ctx.GetOutput(0,output_shape);
            out[0]={y.GetTensorMutableRawData(),y.GetTensorSizeInBytes()};
            if(stats.timing) {
                event.output_alloc_ms=milliseconds(alloc);
                for(size_t i=0;i<ctx.GetInputCount();++i)
                    event.actual_inputs.push_back(ctx.GetInput(i).GetTensorTypeAndShapeInfo().GetShape());
                for(auto b:in) event.port_bytes.push_back(b.bytes);
                event.actual_output=output_shape;
            }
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
            session->run(in,out,stats.timing?&event.stages:nullptr,stats.async);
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
    bool packed;
    NeuronOp(RunStats& s, size_t n, bool half=false, std::shared_ptr<NeuronModels> cache={}, bool pack=false)
        : stats(s), arity(n), models(cache ? std::move(cache) : std::make_shared<NeuronModels>()),
        name((pack?"NeuronRunBucket":n==1?"NeuronRun":"NeuronRun"+std::to_string(n))+(half?"Fp16":"")),
        type(half?ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT), packed(pack) {}
    const char* GetName() const { return name.c_str(); }
    size_t GetInputTypeCount() const { return arity; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const {return packed?ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return type;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out) const noexcept {
        try { *out=new NeuronKernel(info,stats,*models,packed,type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16); return nullptr; }
        catch(const std::exception& e){return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};
