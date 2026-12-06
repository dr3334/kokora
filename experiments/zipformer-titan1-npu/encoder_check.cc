#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Port {
    std::string name;
    std::vector<int64_t> dims;
    ONNXTensorElementDataType type{};
    size_t bytes{};
};

std::vector<Port> inputs(const Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Port> result;
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        const auto info = session.GetInputTypeInfo(i);
        const auto tensor = info.GetTensorTypeAndShapeInfo();
        auto dims = tensor.GetShape();
        const auto type = tensor.GetElementType();
        const size_t element = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? sizeof(float) :
                               type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? sizeof(int64_t) : 0;
        if (!element) throw std::runtime_error("Unsupported encoder input dtype");
        size_t bytes = element;
        for (auto& d : dims) {
            if (d == -1) d = 1;
            if (d <= 0) throw std::runtime_error("Invalid input dimensions");
            bytes *= d;
        }
        result.push_back({session.GetInputNameAllocated(i, allocator).get(), std::move(dims), type, bytes});
    }
    return result;
}

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 5) throw std::invalid_argument("usage: encoder_check MODEL INPUTDIR OUTPUTDIR [CHUNKS]");
    const size_t chunks = argc == 5 ? std::stoul(argv[4]) : 0;
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "encoder-check");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, argv[1], options);
    const auto ports = inputs(session);
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<const char*> in_names, out_names;
    std::vector<Ort::AllocatedStringPtr> allocated;
    for (const auto& p : ports) in_names.push_back(p.name.c_str());
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        allocated.push_back(session.GetOutputNameAllocated(i, allocator));
        out_names.push_back(allocated.back().get());
    }
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::vector<unsigned char>> data(ports.size());
    std::vector<Ort::Value> previous;
    for (size_t chunk = 0; chunk < (chunks ? chunks : 1); ++chunk) {
        const auto in = chunks ? fs::path(argv[2]) / std::to_string(chunk) : fs::path(argv[2]);
        const auto out = chunks ? fs::path(argv[3]) / std::to_string(chunk) : fs::path(argv[3]);
        const bool capture = !chunks || chunk == 0 || chunk == 7 || chunk + 1 == chunks;
        if (capture) fs::create_directories(out);
        std::vector<Ort::Value> values;
        std::vector<const OrtValue*> raw;
        for (size_t i = 0; i < ports.size(); ++i) {
            if (chunk && i) {
                // Zipformer v1 returns the next states in the same position as their inputs.
                if (std::string(out_names.at(i)) != "new_" + ports[i].name)
                    throw std::runtime_error("Unexpected state output mapping");
                raw.push_back(previous.at(i));
                continue;
            }
            const auto path = in / ("in-" + std::to_string(i) + ".bin");
            const auto& p = ports[i];
            std::ifstream file(path, std::ios::binary);
            data[i].resize(p.bytes);
            if (!file.read(reinterpret_cast<char*>(data[i].data()), p.bytes) || file.peek() != EOF)
                throw std::runtime_error("Wrong input size: " + path.string());
            values.push_back(Ort::Value::CreateTensor(mem, data[i].data(), data[i].size(), p.dims.data(),
                                                       p.dims.size(), p.type));
            raw.push_back(values.back());
        }
        std::vector<OrtValue*> result(out_names.size(), nullptr);
        Ort::ThrowOnError(Ort::GetApi().Run(session, nullptr, in_names.data(), raw.data(), raw.size(),
                                           out_names.data(), out_names.size(), result.data()));
        previous.clear();
        for (size_t i = 0; i < result.size(); ++i) {
            previous.emplace_back(result[i]);
            if (!capture) continue;
            const auto& value = previous.back();
            std::ofstream file(out / ("out-" + std::to_string(i) + ".bin"), std::ios::binary);
            file.write(reinterpret_cast<const char*>(value.GetTensorRawData()), value.GetTensorSizeInBytes());
            if (!file) throw std::runtime_error("Failed to write encoder output");
        }
    }
    std::cout << "encoder_check completed " << (chunks ? chunks : 1) << " chunk(s)\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
