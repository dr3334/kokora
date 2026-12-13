#pragma once

#include "neuron_op.h"
#include "turbo/plans.h"
#include <future>

// Identity on the duration gate. Start loading exactly the first required DLA
// as soon as the true length is known; oversized parents never trigger a load.
struct Prime {
    zh11::Plans plans;
    std::string archive;
    std::future<std::unique_ptr<kokora::NeuronSession>> pending;
    kokora::LoadTiming timing{};
    void configure(const Ort::Session& tail) {
        Ort::AllocatorWithDefaultOptions alloc;
        auto meta=tail.GetModelMetadata();
        auto list=meta.LookupCustomMetadataMapAllocated("zh11.capacities",alloc);
        auto exact=meta.LookupCustomMetadataMapAllocated("zh11.exact",alloc);
        plans.configure(list.get(),exact.get());
    }
    void start(int64_t d) {
        if(!archive.empty()) return;
        archive=plans.choose(d).file();
        pending=std::async(std::launch::async,[this] {
            return std::make_unique<kokora::NeuronSession>(archive.c_str(), &timing);
        });
    }
    void finish(NeuronModels& cache) {
        if(pending.valid()) cache.emplace(archive,pending.get());
    }
    ~Prime() { if(pending.valid()) pending.wait(); }
};

struct PrimeKernel {
    Prime& loader;
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            const auto valid=ctx.GetInput(0), frames=ctx.GetInput(1);
            if(!valid.GetTensorTypeAndShapeInfo().GetShape().empty() ||
               !frames.GetTensorTypeAndShapeInfo().GetShape().empty())
                throw std::runtime_error("Expected scalar duration gate");
            const bool fits=*valid.GetTensorData<bool>();
            if(fits) loader.start(*frames.GetTensorData<int64_t>());
            *ctx.GetOutput(0,std::vector<int64_t>{}).GetTensorMutableData<bool>()=fits;
            return nullptr;
        } catch(const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());
        }
    }
};

struct PrimeOp : Ort::CustomOpBase<PrimeOp,PrimeKernel,true> {
    Prime& loader;
    explicit PrimeOp(Prime& p):loader(p) {}
    const char* GetName() const { return "PrimeFirst"; }
    size_t GetInputTypeCount() const { return 2; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo*,void** out) const noexcept {
        try { *out=new PrimeKernel{loader}; return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};
