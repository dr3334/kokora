#pragma once
#include "neuron_op.h"
#include "plans.h"

namespace zh11 {

// Avoid constructing a nested ORT subgraph for every possible duration. Only
// the tail worker touches this cache; its owning session lives across requests.
struct DispatchKernel {
    const Plans& plans;
    RunStats& stats;
    NeuronModels& models;
    const kokora::Buffer& weights;
    std::unordered_map<std::string,std::unique_ptr<NeuronKernel>> kernels;

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            const auto shape=ctx.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3) throw std::invalid_argument("Expected a 3-D decoder input");
            const auto plan=plans.choose(shape[2]);
            const auto file=plan.file();
            auto& kernel=kernels[file];
            if(!kernel) kernel=std::make_unique<NeuronKernel>(file,plan.cap,plan.full,stats,models,weights);
            // The selected kernel checks all three shapes, including the
            // 120*d+1 spectral axis, before it prepares any input buffer.
            return kernel->ComputeV2(raw);
        } catch(const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());
        }
    }
};

struct DispatchOp : Ort::CustomOpBase<DispatchOp,DispatchKernel,true> {
    const Plans& plans;
    RunStats& stats;
    NeuronModels& models;
    const kokora::Buffer& weights;
    DispatchOp(const Plans& p,RunStats& s,NeuronModels& m,const kokora::Buffer& w)
        : plans(p),stats(s),models(m),weights(w) {}
    const char* GetName() const { return "NeuronDecoderBankFp16"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo*,void** out) const noexcept {
        try {
            *out=new DispatchKernel{plans,stats,models,weights,{}};
            return nullptr;
        } catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
};

} // namespace zh11
