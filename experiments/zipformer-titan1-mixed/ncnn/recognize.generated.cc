#include "precision_probe.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "sherpa-ncnn/csrc/recognizer.h"
#include "sherpa-ncnn/csrc/version.h"
#include "sherpa-ncnn/csrc/wave-reader.h"

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr int kSampleRate = 16000;
constexpr int kFeed = 1600;
constexpr int kTail = 4800;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::string json_string(const std::string& value) {
    std::string result = "\"";
    for (const unsigned char ch : value) {
        if (ch == '"' || ch == '\\') {
            result += '\\';
            result += ch;
        } else if (ch < 32) {
            char escape[7];
            std::snprintf(escape, sizeof(escape), "\\u%04x", unsigned(ch));
            result += escape;
        } else {
            result += ch;
        }
    }
    return result + '"';
}

struct Input {
    std::string name;
    std::vector<float> pcm;
};

void decode(const sherpa_ncnn::Recognizer& recognizer, const Input& input, const char* kind, int round) {
    const auto start = Clock::now();
    auto stream = recognizer.CreateStream();
    Clock::duration decode_time{};
    int steps = 0;
    auto drain = [&]() {
        while (recognizer.IsReady(stream.get())) {
            const auto begin = Clock::now();
            recognizer.DecodeStream(stream.get());
            decode_time += Clock::now() - begin;
            ++steps;
        }
    };
    const int samples = static_cast<int>(input.pcm.size());
    for (int offset = 0; offset < samples;) {
        const int n = std::min(kFeed, samples - offset);
        stream->AcceptWaveform(kSampleRate, input.pcm.data() + offset, n);
        offset += n;
        drain();
    }
    const std::array<float, kTail> silence{};
    stream->AcceptWaveform(kSampleRate, silence.data(), kTail);
    stream->InputFinished();
    drain();
    const auto result = recognizer.GetResult(stream.get());
    const auto end = Clock::now();
    if (!steps) throw std::runtime_error("No encoder steps for " + input.name);
    std::cout << "{\"kind\":" << json_string(kind) << ",\"round\":" << round
              << ",\"wav\":" << json_string(input.name) << ",\"samples\":" << samples
              << ",\"ms\":" << milliseconds(end - start) << ",\"decode_ms\":" << milliseconds(decode_time)
              << ",\"steps\":" << steps << ",\"text\":" << json_string(result.text) << "}\n";
}

long pss_kib() {
    std::ifstream f("/proc/self/smaps_rollup");
    for (std::string line; std::getline(f, line);) {
        long kib;
        if (std::sscanf(line.c_str(), "Pss: %ld kB", &kib) == 1) return kib;
    }
    return -1;
}

int main(int argc, char** argv) try {
    if (argc != 6) throw std::runtime_error("usage: recognize MODELDIR WAV_LIST THREADS REPEATS WARMUPS");
    const int threads = std::stoi(argv[3]), repeats = std::stoi(argv[4]), warmups = std::stoi(argv[5]);
    if (threads < 1 || repeats < 1 || warmups < 0) throw std::runtime_error("Invalid threads, repeats or warmups");
    const fs::path models(argv[1]);

    std::vector<Input> inputs;
    std::ifstream list(argv[2]);
    for (std::string name; std::getline(list, name);) {
        if (!name.empty() && name.back() == '\r') name.pop_back();
        bool ok = false;
        auto pcm = sherpa_ncnn::ReadWave(name, kSampleRate, &ok);
        if (!ok || pcm.empty()) throw std::runtime_error("Expected nonempty 16 kHz WAV: " + name);
        inputs.push_back({name, std::move(pcm)});
    }
    if (inputs.empty()) throw std::runtime_error("Could not load nonempty WAV list");

    auto model_file = [&](const char* name) {
        const auto path = models / name;
        if (!fs::is_regular_file(path) || !fs::file_size(path)) {
            throw std::runtime_error("Missing model file: " + path.string());
        }
        return path.string();
    };
    sherpa_ncnn::RecognizerConfig cfg;
    cfg.feat_config.sampling_rate = kSampleRate;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.encoder_param = model_file("encoder_jit_trace-pnnx.ncnn.param");
    cfg.model_config.encoder_bin = model_file("encoder_jit_trace-pnnx.ncnn.bin");
    cfg.model_config.decoder_param = model_file("decoder_jit_trace-pnnx.ncnn.param");
    cfg.model_config.decoder_bin = model_file("decoder_jit_trace-pnnx.ncnn.bin");
    cfg.model_config.joiner_param = model_file("joiner_jit_trace-pnnx.ncnn.param");
    cfg.model_config.joiner_bin = model_file("joiner_jit_trace-pnnx.ncnn.bin");
    cfg.model_config.tokens = model_file("tokens.txt");
    cfg.model_config.use_vulkan_compute = false;
    auto& m = cfg.model_config;
    for (auto* opt : {&m.encoder_opt, &m.decoder_opt, &m.joiner_opt}) {
        opt->num_threads = threads;
        opt->use_vulkan_compute = false;
        opt->use_fp16_packed = false;
        opt->use_fp16_storage = false;
        opt->use_fp16_arithmetic = false;
        opt->use_bf16_storage = false;
        opt->use_int8_inference = false;
    }
    ConfigureMixedEncoder(m.encoder_opt);
    cfg.decoder_config.method = "greedy_search";
    cfg.enable_endpoint = false;

    std::cout << std::fixed << std::setprecision(6) << std::unitbuf;
    const auto begin_load = Clock::now();
    sherpa_ncnn::Recognizer recognizer(cfg);
    const double load_ms = milliseconds(Clock::now() - begin_load);
    AuditMixedEncoder(recognizer.GetModel(), cfg.feat_config, inputs.front().pcm);
    if (recognizer.GetModel()->Offset() != 32 || recognizer.GetModel()->Segment() != 39) {
        throw std::runtime_error("Expected Zipformer 32-frame step / 39-frame window");
    }
    std::cout << "{\"kind\":\"load\",\"ms\":" << load_ms << ",\"threads\":" << threads
              << ",\"provider\":\"cpu\",\"mode\":\"fast\",\"version\":"
              << json_string(sherpa_ncnn::GetVersionStr()) << "}\n";
    for (int i = 0; i < warmups; ++i) decode(recognizer, inputs[i % inputs.size()], "warmup", i);
    for (int i = 0; i < repeats; ++i) {
        for (const auto& input : inputs) decode(recognizer, input, "wav", i);
    }
    rusage usage{};
    const long peak_rss = getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
    std::cout << "{\"kind\":\"memory\",\"peak_rss_kib\":" << peak_rss << ",\"end_pss_kib\":" << pss_kib() << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
