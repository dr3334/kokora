#include "neuron_session.h"

#include <chrono>
#include <mutex>
#include <condition_variable>
#include <dlfcn.h>
#include <neuron/api/RuntimeV2.h>
#include <stdexcept>
#include <string>

namespace kokora {
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

class Library {
public:
    Library() : handle_(dlopen("/vendor/lib64/libneuron_runtime.7.so", RTLD_NOW | RTLD_LOCAL)) {
        if (!handle_) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle_); }
    template <typename T> T get(const char* name) const {
        auto ptr = dlsym(handle_, name);
        if (!ptr) throw std::runtime_error(std::string(name) + ": " + dlerror());
        return reinterpret_cast<T>(ptr);
    }
private:
    void* handle_;
};

void check(int rc, const char* action) {
    if (rc != 0) throw std::runtime_error(std::string(action) + ": Neuron status " + std::to_string(rc));
}

struct Api {
    Library lib;
    decltype(&NeuronRuntimeV2_release) release = lib.get<decltype(release)>("NeuronRuntimeV2_release");
    decltype(&NeuronRuntimeV2_run) run = lib.get<decltype(run)>("NeuronRuntimeV2_run");
    decltype(&NeuronRuntimeV2_create) create = lib.get<decltype(create)>("NeuronRuntimeV2_create");
    decltype(&NeuronRuntimeV2_getInputNumber) input_count = lib.get<decltype(input_count)>("NeuronRuntimeV2_getInputNumber");
    decltype(&NeuronRuntimeV2_getInputSize) input_size = lib.get<decltype(input_size)>("NeuronRuntimeV2_getInputSize");
    decltype(&NeuronRuntimeV2_getOutputNumber) output_count = lib.get<decltype(output_count)>("NeuronRuntimeV2_getOutputNumber");
    decltype(&NeuronRuntimeV2_getOutputSize) output_size = lib.get<decltype(output_size)>("NeuronRuntimeV2_getOutputSize");
};

const Api& get_api(LoadTiming* timing) {
    static const auto api = [timing] {
        const auto start = timing ? Clock::now() : Clock::time_point{};
        auto result = std::make_unique<const Api>();
        if (timing) {
            timing->library_opened = true;
            timing->library_ms = ms(start);
        }
        return result;
    }();
    return *api;
}

struct Ports {
    std::vector<size_t> sizes;
    std::vector<IOBuffer> io;
    void bind(const std::vector<Buffer>& buffers, const char* kind) {
        if (buffers.size() != io.size())
            throw std::invalid_argument(std::string(kind) + ": buffer count mismatch");
        for (size_t i = 0; i < io.size(); ++i) {
            if (!buffers[i].data || buffers[i].bytes != sizes[i])
                throw std::invalid_argument(std::string(kind) + "[" + std::to_string(i) + "]: expected " +
                                            std::to_string(sizes[i]) + " bytes");
            io[i].buffer = buffers[i].data;
        }
    }
};
}  // namespace

struct NeuronSession::Impl {
    const Api& api;
    void* runtime = nullptr;
    Ports in, out;
    explicit Impl(const Api& api) : api(api) {}
    ~Impl() { if (runtime) api.release(runtime); }

    template <class Count, class Size>
    void ports(Ports& p, Count count, Size size, const char* count_name, const char* size_name) {
        size_t n = 0;
        check(count(runtime, &n), count_name);
        p.sizes.reserve(n);
        p.io.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            size_t bytes = 0;
            check(size(runtime, i, &bytes), size_name);
            p.sizes.push_back(bytes);
            p.io.emplace_back(nullptr, bytes, -1);
        }
    }
};

NeuronSession::NeuronSession(const char* dla, LoadTiming* timing) : p_(std::make_unique<Impl>(get_api(timing))) {
    auto start = timing ? Clock::now() : Clock::time_point{};
    check(p_->api.create(dla, 1, &p_->runtime, 1), "load DLA");
    if (timing) {
        timing->create_ms = ms(start);
        start = Clock::now();
    }
    p_->ports(p_->in, p_->api.input_count, p_->api.input_size, "NeuronRuntimeV2_getInputNumber", "NeuronRuntimeV2_getInputSize");
    p_->ports(p_->out, p_->api.output_count, p_->api.output_size, "NeuronRuntimeV2_getOutputNumber", "NeuronRuntimeV2_getOutputSize");
    if (timing) timing->ports_ms = ms(start);
}

NeuronSession::~NeuronSession() = default;
const std::vector<size_t>& NeuronSession::inputs() const { return p_->in.sizes; }
const std::vector<size_t>& NeuronSession::outputs() const { return p_->out.sizes; }

void NeuronSession::run(const std::vector<Buffer>& in, const std::vector<Buffer>& out,
                        RunTiming* timing, bool async) {
    auto t=timing?Clock::now():Clock::time_point{};
    p_->in.bind(in, "input");
    if(timing) { timing->bind_input_ms=ms(t); t=Clock::now(); }
    p_->out.bind(out, "output");
    if(timing) { timing->bind_output_ms=ms(t); t=Clock::now(); }
    if(!async) {
        check(p_->api.run(p_->runtime, {p_->in.io.data(), p_->out.io.data()}), "run DLA");
        if(timing) timing->call_ms=ms(t);
        return;
    }
    using Enqueue=decltype(&NeuronRuntimeV2_enqueue);
    static const auto enqueue=p_->api.lib.get<Enqueue>("NeuronRuntimeV2_enqueue");
    struct Completion { std::mutex mutex; std::condition_variable cv; bool done{}; int status{}; } c;
    uint64_t job=0;
    auto finish=[](uint64_t, void* opaque, int status) {
        auto& c=*static_cast<Completion*>(opaque);
        std::lock_guard lock(c.mutex);
        c.status=status; c.done=true; c.cv.notify_one();
    };
    if(timing) t=Clock::now();
    check(enqueue(p_->runtime,{p_->in.io.data(),p_->out.io.data(),finish,&c},&job), "enqueue DLA");
    if(timing) { timing->async=true; timing->enqueue_ms=ms(t); t=Clock::now(); }
    std::unique_lock lock(c.mutex);
    c.cv.wait(lock,[&]{return c.done;});
    if(timing) timing->wait_ms=ms(t);
    check(c.status,"complete DLA");
}
}  // namespace kokora
