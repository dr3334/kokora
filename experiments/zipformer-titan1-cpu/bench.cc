#include "c-api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using Wave = std::unique_ptr<const SherpaOnnxWave, decltype(&SherpaOnnxFreeWave)>;
using Stream = std::unique_ptr<const SherpaOnnxOnlineStream, decltype(&SherpaOnnxDestroyOnlineStream)>;
using Result = std::unique_ptr<const SherpaOnnxOnlineRecognizerResult, decltype(&SherpaOnnxDestroyOnlineRecognizerResult)>;
using Recognizer = std::unique_ptr<const SherpaOnnxOnlineRecognizer, decltype(&SherpaOnnxDestroyOnlineRecognizer)>;
constexpr int kSampleRate = 16000;
constexpr int kFeed = 1600;
constexpr int kTail = 4800;

double milliseconds(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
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
    std::string file;
    Wave wave;
};

void decode(const Recognizer& recognizer, const Input& input, const char* kind, int round, bool paced) {
    const auto start = Clock::now();
    Stream stream(SherpaOnnxCreateOnlineStream(recognizer.get()), SherpaOnnxDestroyOnlineStream);
    if (!stream) throw std::runtime_error("Could not create stream");
    Clock::duration decode_time{};
    int steps = 0;
    auto drain = [&]() {
        while (SherpaOnnxIsOnlineStreamReady(recognizer.get(), stream.get())) {
            const auto begin = Clock::now();
            SherpaOnnxDecodeOnlineStream(recognizer.get(), stream.get());
            decode_time += Clock::now() - begin;
            ++steps;
        }
    };
    auto get_result = [&]() {
        return Result(SherpaOnnxGetOnlineStreamResult(recognizer.get(), stream.get()),
                      SherpaOnnxDestroyOnlineRecognizerResult);
    };
    const int samples = input.wave->num_samples;
    double first_partial = -1;
    for (int offset = 0; offset < samples;) {
        const int n = std::min(kFeed, samples - offset);
        if (paced) {
            std::this_thread::sleep_until(start + std::chrono::microseconds((offset + n) * 1000000LL / kSampleRate));
        }
        SherpaOnnxOnlineStreamAcceptWaveform(stream.get(), kSampleRate, input.wave->samples + offset, n);
        offset += n;
        const int previous = steps;
        drain();
        if (paced && steps != previous && first_partial < 0) {
            const auto partial = get_result();
            if (partial && partial->text && partial->text[0] != '\0')
                first_partial = milliseconds(Clock::now() - start);
        }
    }
    const auto eof = Clock::now();
    // Match the upstream streaming-transducer file example. Tail bytes are not input audio duration.
    const std::array<float, kTail> silence{};
    SherpaOnnxOnlineStreamAcceptWaveform(stream.get(), kSampleRate, silence.data(), kTail);
    SherpaOnnxOnlineStreamInputFinished(stream.get());
    drain();
    const auto result = get_result();
    const auto end = Clock::now();
    if (!result || !result->text || !steps) throw std::runtime_error("No result returned for " + input.file);

    std::cout << "{\"kind\":" << json_string(kind) << ",\"round\":" << round
              << ",\"wav\":" << json_string(input.file) << ",\"samples\":" << samples
              << ",\"ms\":" << milliseconds(end - start) << ",\"decode_ms\":" << milliseconds(decode_time)
              << ",\"steps\":" << steps << ",\"text\":" << json_string(result->text);
    if (paced) {
        std::cout << ",\"eof_to_final_ms\":" << milliseconds(end - eof) << ",\"first_partial_ms\":";
        if (first_partial >= 0) std::cout << first_partial; else std::cout << "null";
    }
    std::cout << "}\n";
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
    if (argc != 10) {
        throw std::runtime_error(
            "usage: zipformer_bench ENCODER DECODER JOINER TOKENS THREADS WAV_LIST REPEATS WARMUPS fast|paced");
    }
    const int threads = std::stoi(argv[5]), repeats = std::stoi(argv[7]), warmups = std::stoi(argv[8]);
    const std::string mode = argv[9];
    if (threads < 1 || repeats < 1 || warmups < 0 || (mode != "fast" && mode != "paced"))
        throw std::runtime_error("Invalid threads, repeats, warmup or mode");
    const bool paced = mode == "paced";
    std::vector<Input> inputs;
    std::ifstream list(argv[6]);
    for (std::string name; std::getline(list, name);) {
        if (!name.empty() && name.back() == '\r') name.pop_back();
        Wave wave(SherpaOnnxReadWave(name.c_str()), SherpaOnnxFreeWave);
        if (!wave || wave->sample_rate != kSampleRate || wave->num_samples <= 0)
            throw std::runtime_error("Expected nonempty mono PCM16/16k WAV: " + name);
        inputs.push_back({name, std::move(wave)});
    }
    if (inputs.empty()) throw std::runtime_error("Could not load WAV list");

    SherpaOnnxOnlineRecognizerConfig c{};
    c.feat_config = {kSampleRate, 80};
    c.model_config.transducer = {argv[1], argv[2], argv[3]};
    c.model_config.tokens = argv[4];
    c.model_config.num_threads = threads;
    c.model_config.provider = "cpu";
    c.decoding_method = "greedy_search";
    // One known utterance per WAV. No endpoint-triggered reset; finish at the file's EOF.
    c.enable_endpoint = 0;
    std::cout << std::fixed << std::setprecision(6) << std::unitbuf;
    const auto begin_load = Clock::now();
    Recognizer recognizer(SherpaOnnxCreateOnlineRecognizer(&c), SherpaOnnxDestroyOnlineRecognizer);
    const double load_ms = milliseconds(Clock::now() - begin_load);
    if (!recognizer) throw std::runtime_error("Could not initialize CPU recognizer");
    std::cout << "{\"kind\":\"load\",\"ms\":" << load_ms << ",\"threads\":" << threads
              << ",\"provider\":\"cpu\",\"mode\":" << json_string(mode)
              << ",\"version\":" << json_string(SherpaOnnxGetVersionStr()) << "}\n";
    for (int i = 0; i < warmups; ++i) decode(recognizer, inputs[i % inputs.size()], "warmup", i, false);
    for (int i = 0; i < repeats; ++i) {
        for (const auto& input : inputs) decode(recognizer, input, "wav", i, paced);
    }
    rusage usage{};
    const long peak_rss = getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
    std::cout << "{\"kind\":\"memory\",\"peak_rss_kib\":" << peak_rss << ",\"end_pss_kib\":" << pss_kib() << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
