#include "c-api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct ModelFile {
    int fd{memfd_create("kokoro.onnx", MFD_CLOEXEC)};
    ~ModelFile() { if (fd >= 0) close(fd); }
};

struct Job { float speed; int32_t sid; std::string phonemes, output; };

int main(int argc, char** argv) {
    try {
        const bool dialogue = argc == 7 && std::string(argv[6]) == "--dialogue";
        if (argc != 6 && !dialogue)
            throw std::runtime_error("usage: sherpa_kokoro MODEL_BYTES JOBS.tsv VOICE.bin TOKENS.txt THREADS [--dialogue]");
        size_t left = std::stoull(argv[1]);
        if (!left) throw std::runtime_error("Empty model");
        ModelFile model;
        if (model.fd < 0) throw std::runtime_error("memfd_create failed");
        std::array<char, 64 * 1024> buffer;
        while (left) {
            const auto n = std::fread(buffer.data(), 1, std::min(left, buffer.size()), stdin);
            if (!n) throw std::runtime_error("Incomplete model stream");
            for (size_t written = 0; written < n;) {
                const auto count = write(model.fd, buffer.data() + written, n - written);
                if (count <= 0) throw std::runtime_error("Could not write in-memory model");
                written += count;
            }
            left -= n;
        }
        const std::string path = "/proc/self/fd/" + std::to_string(model.fd);
        std::ifstream file(argv[2]);
        std::vector<Job> jobs;
        for (std::string line; std::getline(file, line);) {
            const auto a = line.find('\t');
            const auto b = a == std::string::npos ? a : line.find('\t', a + 1);
            if (b == std::string::npos) throw std::runtime_error("Invalid job manifest");
            const float speed = std::stof(line.substr(0, a));
            if (dialogue) {
                const auto c = line.find('\t', b + 1);
                if (c == std::string::npos) throw std::runtime_error("Dialogue job is missing a field");
                jobs.push_back({speed, std::stoi(line.substr(a + 1, b - a - 1)),
                                line.substr(b + 1, c - b - 1), line.substr(c + 1)});
            } else {
                jobs.push_back({speed, 0, line.substr(a + 1, b - a - 1), line.substr(b + 1)});
            }
        }
        if (jobs.empty()) throw std::runtime_error("Empty or unreadable job manifest");
        SherpaOnnxOfflineTtsConfig config{};
        config.model.kokoro.model = path.c_str();
        config.model.kokoro.voices = argv[3];
        config.model.kokoro.tokens = argv[4];
        config.model.kokoro.length_scale = 1.f;
        config.model.num_threads = std::stoi(argv[5]);
        config.model.provider = "cpu";
        config.max_num_sentences = 1;
        config.silence_scale = 1.f;

        using Tts = std::unique_ptr<const SherpaOnnxOfflineTts, decltype(&SherpaOnnxDestroyOfflineTts)>;
        auto load = [&]() {
            Tts tts(SherpaOnnxCreateOfflineTts(&config), SherpaOnnxDestroyOfflineTts);
            if (!tts) throw std::runtime_error("Could not load sherpa-onnx Kokoro");
            return tts;
        };
        auto synth = [&](const Tts& tts, size_t index, int iteration, bool cold, Clock::time_point start) {
            const auto& job = jobs[index];
            SherpaOnnxGenerationConfig generation{};
            generation.silence_scale = 1.f;
            generation.speed = job.speed;
            generation.sid = job.sid;
            const char* token = job.phonemes.c_str();
            const int32_t one = 1;
            // One token string prevents sentence splits, while Sherpa maps each IPA codepoint.
            generation.tokens = &token;
            generation.tokens_lens = &one;
            generation.tokens_num_sentences = 1;
            const auto infer_start = Clock::now();
            std::unique_ptr<const SherpaOnnxGeneratedAudio, decltype(&SherpaOnnxDestroyOfflineTtsGeneratedAudio)>
                audio(SherpaOnnxOfflineTtsGenerateWithConfig(tts.get(), "", &generation, nullptr, nullptr),
                      SherpaOnnxDestroyOfflineTtsGeneratedAudio);
            const double infer_ms = ms_since(infer_start);
            if (!audio || audio->sample_rate != 24000 || audio->n <= 0)
                throw std::runtime_error("sherpa-onnx did not return valid audio");
            if (cold || iteration == 5) {
                std::ofstream output(job.output, std::ios::binary);
                output.write(reinterpret_cast<const char*>(audio->samples), size_t(audio->n) * sizeof(float));
                output.close();
                if (!output) throw std::runtime_error("Audio write failed");
            }
            std::cout << "{\"job\":" << index << ",\"iteration\":" << iteration
                      << ",\"ms\":" << infer_ms << ",\"samples\":" << audio->n;
            if (cold) std::cout << ",\"wall_ms\":" << ms_since(start);
            std::cout << "}" << std::endl;
        };
        if (dialogue) {
            const auto start = Clock::now();
            const auto tts = load();
            std::cout << "{\"init_ms\":" << ms_since(start) << "}" << std::endl;
            for (size_t j = 0; j < jobs.size(); ++j)
                synth(tts, j, 0, true, start);
            return 0;
        }
        for (size_t j = 0; j < jobs.size(); ++j)
            for (int i = 0; i < 3; ++i) {
                const auto start = Clock::now();
                const auto tts = load();
                synth(tts, j, i, true, start);
            }
        const auto tts = load();
        for (size_t j = 0; j < jobs.size(); ++j)
            for (int i = -2; i < 6; ++i)
                synth(tts, j, i, false, Clock::now());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
