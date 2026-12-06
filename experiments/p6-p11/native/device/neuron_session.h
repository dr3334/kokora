#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace kokora {

struct Buffer {
    void* data;
    std::size_t bytes;
};

// Times for opening the process-wide API and building one archive instance.
struct LoadTiming {
    bool library_opened{};
    double library_ms{}, create_ms{}, ports_ms{};
};

struct RunTiming {
    double bind_input_ms{}, bind_output_ms{}, call_ms{}, enqueue_ms{}, wait_ms{};
    bool async{};
};

// Static-shape DLA. Buffers follow the compiler's frontend index order.
// A session is reused sequentially by one caller; run returns after output is ready.
class NeuronSession {
public:
    explicit NeuronSession(const char* dla, LoadTiming* timing = nullptr);
    ~NeuronSession();
    const std::vector<std::size_t>& inputs() const;
    const std::vector<std::size_t>& outputs() const;
    void run(const std::vector<Buffer>& in, const std::vector<Buffer>& out, RunTiming* timing=nullptr, bool async=false);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace kokora
