#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "cpu.h"
#include "sherpa-ncnn/csrc/features.h"
#include "sherpa-ncnn/csrc/model.h"

inline void ConfigureMixedEncoder(ncnn::Option& opt) {
#if !NCNN_ARM82
#error This candidate requires the NCNN ARM82 half-precision kernels
#endif
    // The explicit Cast nodes require genuinely half-valued inputs.
    if (!ncnn::cpu_support_arm_asimdhp()) {
        throw std::runtime_error("ncnn mixed candidate requires AArch64 ASIMDHP; no silent fallback");
    }
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
}

inline void AuditMixedEncoder(const sherpa_ncnn::Model* model, const sherpa_ncnn::FeatureExtractorConfig& config,
                              const std::vector<float>& pcm) {
    const char* audit = std::getenv("ZIPFORMER_FP16_AUDIT");
    if (!audit || std::string_view(audit) != "1") return;
    sherpa_ncnn::FeatureExtractor frontend(config);
    frontend.AcceptWaveform(16000, pcm.data(), static_cast<int>(std::min<std::size_t>(pcm.size(), 8000)));
    if (frontend.NumFramesReady() < 39) throw std::runtime_error("Audit WAV needs 39 ready frames");
    ncnn::Mat features = frontend.GetFrames(0, 39);
    // The getter isn't const in the pinned release. Only create a read-only extractor.
    const ncnn::Net& encoder = const_cast<sherpa_ncnn::Model*>(model)->GetEncoder();
    auto extractor = encoder.create_extractor();
    extractor.set_light_mode(false);
    if (extractor.input("in0", features) != 0) throw std::runtime_error("Audit could not bind input");
#ifdef ZIPFORMER_ONLY_CONV130
    constexpr const char* half_names[] = {"mix_half_conv_130"};
    constexpr const char* float_names[] = {"139"};
#else
    constexpr const char* half_names[] = {"mix_half_conv_128", "mix_half_conv_129", "mix_half_conv_130"};
    constexpr const char* float_names[] = {"127", "133", "139"};
#endif
    for (std::size_t i = 0; i < sizeof(half_names) / sizeof(half_names[0]); ++i) {
        ncnn::Mat half, floating;
        if (extractor.extract(half_names[i], half, 1) != 0 || half.empty() || half.elembits() != 16 ||
            extractor.extract(float_names[i], floating, 1) != 0 || floating.empty() || floating.elembits() != 32) {
            throw std::runtime_error("Audit did not see FP16 tensor followed by FP32 cast");
        }
        for (int channel = 0; channel < floating.c; ++channel) {
            const float* v = floating.channel(channel);
            const int count = floating.w * floating.h * floating.d * floating.elempack;
            if (!std::all_of(v, v + count, [](float f) { return std::isfinite(f); })) {
                throw std::runtime_error("Nonfinite feature at FP16 boundary");
            }
        }
        std::cerr << "precision " << half_names[i] << "=" << half.elembits() << "-bit -> " << float_names[i]
                  << "=" << floating.elembits() << "-bit (finite, ASIMDHP)\n";
    }
}
