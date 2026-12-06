#include <onnxruntime_c_api.h>
#include "neuron_session.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Only used inside this isolated adb executable, with the pinned sherpa Android .so.
const OrtApiBase* base() {
    using GetBase = decltype(&OrtGetApiBase);
    static const auto f = reinterpret_cast<GetBase>(dlsym(RTLD_NEXT, "OrtGetApiBase"));
    if (!f) {
        std::fputs("Cannot resolve the upstream ORT library\n", stderr);
        std::abort();
    }
    return f();
}
const OrtApi& real() {
    static const auto a = base()->GetApi(ORT_API_VERSION);
    if (!a) std::abort();
    return *a;
}
void check(OrtStatusPtr s) {
    if (!s) return;
    const std::string m = real().GetErrorMessage(s);
    real().ReleaseStatus(s);
    throw std::runtime_error(m);
}
OrtStatusPtr error(const std::exception& e) {
    return real().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
}

struct Stage {
    const OrtSession* session{};
    size_t calls{};
    double ms{};
};
struct Partition {
    size_t calls{}, bytes_in{}, bytes_out{};
    double load_ms{}, ms{};
};
struct Trace {
    std::array<Stage, 3> stage{};
    std::map<std::string, Partition> partitions;
    OrtCustomOpDomain* domain{};
    ~Trace() {
        static constexpr const char* names[] = {"encoder", "decoder", "joiner"};
        for (size_t i = 0; i < stage.size(); ++i) {
            const auto& s = stage[i];
            if (s.session) std::fprintf(stderr, "ZIP_TRACE {\"stage\":\"%s\",\"calls\":%zu,\"ms\":%.6f}\n",
                                        names[i], s.calls, s.ms);
        }
        for (const auto& [name, p] : partitions)
            std::fprintf(stderr, "ZIP_TRACE {\"archive\":\"%s\",\"calls\":%zu,\"bytes_in\":%zu,"
                        "\"bytes_out\":%zu,\"dla_load_ms\":%.6f,\"ms\":%.6f}\n",
                        name.c_str(), p.calls, p.bytes_in, p.bytes_out, p.load_ms, p.ms);
        if (domain) real().ReleaseCustomOpDomain(domain);
    }
};
Trace& trace() {
    static Trace t;
    return t;
}

std::string attr(const OrtKernelInfo* info, const char* key) {
    size_t n = 0;
    check(real().KernelInfoGetAttribute_string(info, key, nullptr, &n));
    if (!n) throw std::runtime_error(std::string("empty attribute ") + key);
    std::string result(n, '\0');
    check(real().KernelInfoGetAttribute_string(info, key, result.data(), &n));
    result.resize(n - 1);
    return result;
}

std::vector<std::vector<int64_t>> parse_shapes(const std::string& text) {
    std::vector<std::vector<int64_t>> all(1);
    if (text.empty()) throw std::invalid_argument("missing DLA output_shapes");
    for (size_t i = 0; i < text.size();) {
        const auto end = text.find_first_of(",;", i);
        const auto dim = text.substr(i, end - i);
        if (dim.empty() || dim.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("invalid output_shapes dimension");
        const auto value = std::stoll(dim);
        if (value <= 0) throw std::invalid_argument("nonpositive output_shapes dimension");
        all.back().push_back(value);
        if (end == std::string::npos) break;
        if (text[end] == ';') all.emplace_back();
        i = end + 1;
        if (i == text.size()) throw std::invalid_argument("trailing output_shapes delimiter");
    }
    return all;
}

struct Kernel {
    std::vector<std::vector<int64_t>> outputs;
    std::string file;
    Partition* stats{};
    std::unique_ptr<kokora::NeuronSession> session;
};
OrtStatusPtr init(const OrtCustomOp*, const OrtApi*, const OrtKernelInfo* info, void** result) {
    try {
        auto k = std::make_unique<Kernel>();
        k->outputs = parse_shapes(attr(info, "output_shapes"));
        const auto archive = attr(info, "archive");
        if (archive.size() < 5 || archive.compare(archive.size() - 4, 4, ".dla") ||
            archive.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") != std::string::npos)
            throw std::invalid_argument("invalid archive basename");
        const char* dir = std::getenv("ZIP_DLA_DIR");
        if (!dir || !*dir) throw std::invalid_argument("ZIP_DLA_DIR must name the archive directory");
        k->file = std::string(dir) + "/" + archive;
        k->stats = &trace().partitions[archive];
        *result = k.release();
        return nullptr;
    } catch (const std::exception& e) { return error(e); }
}

OrtStatusPtr compute(void* ptr, OrtKernelContext* ctx) {
    auto& k = *static_cast<Kernel*>(ptr);
    try {
        const auto& a = real();
        size_t input_count = 0, output_count = 0;
        check(a.KernelContext_GetInputCount(ctx, &input_count));
        check(a.KernelContext_GetOutputCount(ctx, &output_count));
        if (output_count != k.outputs.size()) throw std::invalid_argument("DLA output arity mismatch");
        std::vector<kokora::Buffer> in(input_count), out(output_count);
        for (size_t i = 0; i < input_count; ++i) {
            const OrtValue* value = nullptr;
            const void* raw = nullptr;
            check(a.KernelContext_GetInput(ctx, i, &value));
            check(a.GetTensorData(value, &raw));
            check(a.GetTensorSizeInBytes(value, &in[i].bytes));
            in[i].data = const_cast<void*>(raw);
        }
        for (size_t i = 0; i < output_count; ++i) {
            OrtValue* value = nullptr;
            check(a.KernelContext_GetOutput(ctx, i, k.outputs[i].data(), k.outputs[i].size(), &value));
            check(a.GetTensorMutableData(value, &out[i].data));
            check(a.GetTensorSizeInBytes(value, &out[i].bytes));
        }
        if (!k.session) {
            const auto t = Clock::now();
            k.session = std::make_unique<kokora::NeuronSession>(k.file.c_str());
            k.stats->load_ms += elapsed(t);
        }
        const auto t = Clock::now();
        k.session->run(in, out);
        k.stats->ms += elapsed(t);
        ++k.stats->calls;
        for (const auto b : in) k.stats->bytes_in += b.bytes;
        for (const auto b : out) k.stats->bytes_out += b.bytes;
        return nullptr;
    } catch (const std::exception& e) { return error(e); }
}

const OrtCustomOp& op(bool fp16) {
    static const auto make = [](bool use_half) {
        OrtCustomOp result{};
        result.version = ORT_API_VERSION;
        result.GetName = use_half ?
            +[](const OrtCustomOp*) -> const char* { return "NeuronPartitionFp16"; } :
            +[](const OrtCustomOp*) -> const char* { return "NeuronPartition"; };
        result.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* { return nullptr; };
        result.GetInputTypeCount = result.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
        result.GetInputType = result.GetOutputType = use_half ?
            +[](const OrtCustomOp*, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; } :
            +[](const OrtCustomOp*, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
        result.GetInputCharacteristic = result.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) {
            return INPUT_OUTPUT_VARIADIC;
        };
        result.GetInputMemoryType = [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
        result.GetVariadicInputMinArity = result.GetVariadicOutputMinArity =
            result.GetVariadicInputHomogeneity = result.GetVariadicOutputHomogeneity =
                [](const OrtCustomOp*) { return 1; };
        result.CreateKernelV2 = init;
        result.KernelComputeV2 = compute;
        result.KernelDestroy = [](void* k) { delete static_cast<Kernel*>(k); };
        return result;
    };
    static const auto fp32_table = make(false);
    static const auto fp16_table = make(true);
    return fp16 ? fp16_table : fp32_table;
}

OrtStatusPtr create(const OrtEnv* env, const char* path, const OrtSessionOptions* opts, OrtSession** out) noexcept {
    try {
        const auto& a = real();
        const char* encoder = std::getenv("ZIP_ORT_ENCODER");
        const bool target = encoder && path && !std::strcmp(encoder, path);
        std::unique_ptr<OrtSessionOptions, decltype(a.ReleaseSessionOptions)> copy(nullptr, a.ReleaseSessionOptions);
        if (target && std::getenv("ZIP_DLA_DIR")) {
            auto& domain = trace().domain;
            if (!domain) {
                check(a.CreateCustomOpDomain("kokora", &domain));
                check(a.CustomOpDomain_Add(domain, &op(false)));
                check(a.CustomOpDomain_Add(domain, &op(true)));
            }
            OrtSessionOptions* raw = nullptr;
            check(a.CloneSessionOptions(opts, &raw));
            copy.reset(raw);
            check(a.AddCustomOpDomain(copy.get(), domain));
        }
        if (auto s = a.CreateSession(env, path, copy ? copy.get() : opts, out)) return s;
        if (target) trace().stage[0].session = *out;
        else if (path && std::strstr(path, "decoder-epoch-")) trace().stage[1].session = *out;
        else if (path && std::strstr(path, "joiner-epoch-")) trace().stage[2].session = *out;
        return nullptr;
    } catch (const std::exception& e) { return error(e); }
}

OrtStatusPtr run(OrtSession* session, const OrtRunOptions* opts, const char* const* names,
                 const OrtValue* const* values, size_t inputs, const char* const* outputs, size_t count,
                 OrtValue** result) noexcept {
    const auto t = Clock::now();
    auto status = real().Run(session, opts, names, values, inputs, outputs, count, result);
    if (!status) for (auto& stage : trace().stage) {
        if (session != stage.session) continue;
        stage.ms += elapsed(t);
        ++stage.calls;
        break;
    }
    return status;
}
const OrtApi* get(uint32_t version) noexcept {
    if (!base()->GetApi(version)) return nullptr;
    static const OrtApi hooks = [] {
        OrtApi a = real();
        a.CreateSession = create;
        a.Run = run;
        return a;
    }();
    return &hooks;
}
const char* version() noexcept { return base()->GetVersionString(); }
}  // namespace

extern "C" __attribute__((visibility("default"))) const OrtApiBase* OrtGetApiBase() noexcept {
    static const OrtApiBase hooks{get, version};
    return &hooks;
}
