#pragma once
#include <MNN/expr/ExecutorScope.hpp>
#include <asm/hwcap.h>
#include <sys/auxv.h>

inline bool encoder_audit_requested() {
    const char* value=std::getenv("MNN_ENCODER_FP16_AUDIT");
    return value && std::strcmp(value,"1")==0;
}

// Arm82Backend::onAcquire in MNN 3.6.2 marks the physical half buffer with
// device=1 but preserves its logical API type FLOAT32. Read it only inside a
// CPU-only session's executed-op callback, not from the external VARP info.
class EncoderFp16Audit {
public:
    explicit EncoderFp16Audit(bool enabled) {
        if (!enabled) return;
        executor_=MNN::Express::ExecutorScope::Current();
        executor_->setCallBack(
            [](const std::vector<MNN::Tensor*>&, const MNN::OperatorInfo*) { return true; },
            [this](const std::vector<MNN::Tensor*>& out,const MNN::OperatorInfo* info) {
                ++ops_;
                bool arm82=false;
                for (const auto* t:out)
                    if (t->getType().code==halide_type_float && t->buffer().device==1)
                        arm82=true;
                if (arm82) ++arm82_ops_;
                if (arm82 && info->name().find("/feed_forward")!=std::string::npos &&
                    info->type().find("Convolution")!=std::string::npos) ++arm82_ffn_;
                std::fprintf(stderr,"mnn_fp16_op\t%s\t%s\t%s\n",
                    arm82?"arm82-output":"unmarked-output",info->type().c_str(),info->name().c_str());
                return true;
            });
    }
    ~EncoderFp16Audit() {
        if (executor_) executor_->setCallBack({},{});
    }
    void require_evidence() const {
        if (!executor_) return;
        std::fprintf(stderr,"mnn_fp16_audit: encoder_first_chunk executed_ops=%zu arm82_output_ops=%zu arm82_ffn_convolutions=%zu\n",
                     ops_,arm82_ops_,arm82_ffn_);
        if (!arm82_ffn_) throw std::runtime_error("No Arm82 FFN convolution output found by audit");
    }
private:
    std::shared_ptr<MNN::Express::Executor> executor_;
    size_t ops_=0,arm82_ops_=0,arm82_ffn_=0;
};
