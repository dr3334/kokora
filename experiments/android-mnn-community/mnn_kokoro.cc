#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace MNN::Express;
using Clock = std::chrono::steady_clock;

template<class T> std::vector<T> read_binary(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (!input || size <= 0 || static_cast<size_t>(size) % sizeof(T))
        throw std::runtime_error("Invalid input: " + path);
    std::vector<T> data(static_cast<size_t>(size) / sizeof(T));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(data.data()), size))
        throw std::runtime_error("Could not read: " + path);
    return data;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::runtime_error("usage: mnn_kokoro MODEL_BYTES JOBS.tsv VOICE.bin RUNS WARMUP THREADS < model.mnn");
        const auto bytes = std::stoull(argv[1]);
        const int runs = std::stoi(argv[4]), warmup = std::stoi(argv[5]), threads = std::stoi(argv[6]);
        if (!bytes || runs < 1 || warmup < 0 || threads < 1)
            throw std::runtime_error("Invalid measurement settings");

        std::vector<uint8_t> model_data(bytes);
        if (std::fread(model_data.data(), 1, model_data.size(), stdin) != model_data.size())
            throw std::runtime_error("Incomplete model on stdin");
        const bool per_turn_voice = std::string(argv[3]) == "-";
        const auto dialogue_start = Clock::now();
        auto dialogue_end = dialogue_start;
        const auto shared_bank = per_turn_voice ? std::vector<float>{} : read_binary<float>(argv[3]);
        std::ifstream jobs(argv[2]);
        if (!jobs) throw std::runtime_error("Could not open jobs manifest");
        size_t job = 0;
        for (std::string line; std::getline(jobs, line); ++job) {
            const auto tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("Invalid jobs manifest row");
            const auto dir = line.substr(0, tab), output = line.substr(tab + 1);
            const auto turn_bank = per_turn_voice ? read_binary<float>(dir + "/voice.bin") : std::vector<float>{};
            const auto& bank = per_turn_voice ? turn_bank : shared_bank;
            const auto source_ids = read_binary<int64_t>(dir + "/input_ids.bin");
            const auto speed = read_binary<float>(dir + "/speed.bin");
            if (source_ids.size() >= bank.size() / 256 || speed.size() != 1 ||
                !std::isfinite(speed.front()) || speed.front() <= 0)
                throw std::runtime_error("Invalid tokens, voice style row, or speed");
            std::vector<int32_t> ids{0};
            for (int64_t id : source_ids) {
                if (id <= 0 || id > INT32_MAX) throw std::runtime_error("Invalid token ID");
                ids.push_back(static_cast<int32_t>(id));
            }
            ids.push_back(0);
            // Version 3.6.2 crashed once on this model when changing a live module's
            // token length. Measure steady state using a fresh runtime for each job.
            MNN::ScheduleConfig config;
            config.type = MNN_FORWARD_CPU;
            config.numThread = threads;
            const auto model_start = Clock::now();
            std::shared_ptr<Executor::RuntimeManager> runtime(
                Executor::RuntimeManager::createRuntimeManager(config), Executor::RuntimeManager::destroy);
            if (!runtime) throw std::runtime_error("MNN CPU runtime initialization failed");
            // Load all outputs as in the publisher's example, with audio as output 0.
            std::unique_ptr<Module> model(Module::load({}, {}, model_data.data(), model_data.size(), runtime));
            if (!model || model->getInfo()->inputNames != std::vector<std::string>{"tokens", "style", "speed"} ||
                model->getInfo()->outputNames.empty() || model->getInfo()->outputNames.front() != "audio" ||
                model->getInfo()->metaData.at("sample_rate") != "24000")
                throw std::runtime_error("Unexpected MNN model interface");
            std::cout << "{\"init_job\":" << job << ",\"init_ms\":" << elapsed_ms(model_start) << "}" << std::endl;
            const std::vector<VARP> inputs{
                _Const(ids.data(), {1, static_cast<int>(ids.size())}, NCHW, halide_type_of<int32_t>()),
                _Const(bank.data() + source_ids.size() * 256, {1, 256}, NCHW),
                _Const(speed.data(), {1}, NCHW),
            };
            for (int i = -warmup; i < runs; ++i) {
                const auto start = Clock::now();
                const auto outputs = model->onForward(inputs);
                if (outputs.empty() || !outputs[0]->getInfo())
                    throw std::runtime_error("MNN did not return an audio tensor");
                const int samples = outputs[0]->getInfo()->size;
                const auto* audio = outputs[0]->readMap<float>();
                const double ms = elapsed_ms(start);
                if (!audio || samples <= 0) throw std::runtime_error("MNN did not return samples");
                if (i + 1 == runs) {
                    std::ofstream file(output, std::ios::binary);
                    file.write(reinterpret_cast<const char*>(audio), size_t(samples) * sizeof(float));
                    file.close();
                    if (!file) throw std::runtime_error("Could not write audio");
                    dialogue_end = Clock::now();
                }
                std::cout << "{\"job\":" << job << ",\"iteration\":" << i << ",\"ms\":" << ms
                          << ",\"samples\":" << samples;
                if (warmup == 0 && runs == 1) std::cout << ",\"wall_ms\":" << elapsed_ms(model_start);
                std::cout << "}" << std::endl;
            }
        }
        if (!job) throw std::runtime_error("Empty jobs manifest");
        if (per_turn_voice)
            std::cout << "{\"dialogue_wall_ms\":"
                      << std::chrono::duration<double, std::milli>(dialogue_end - dialogue_start).count()
                      << "}" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
