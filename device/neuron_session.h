#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace kokora {

struct Buffer {
    void* data;
    std::size_t bytes;
    // Optional DMA-BUF, mapped at offset zero and owned by the caller.
    int fd = -1;
};

// Times for opening the process-wide API and building one archive instance.
struct LoadTiming {
    bool library_opened{};
    double library_ms{}, create_ms{}, ports_ms{};
};

// Static-shape DLA. Buffers follow the compiler's frontend index order.
// A session is reused sequentially by one caller; run returns after output is ready.
class NeuronSession {
public:
    // Open the vendor library without allocating a model or selecting a DLA.
    static void preload(LoadTiming* timing = nullptr);
    explicit NeuronSession(const char* dla, LoadTiming* timing = nullptr);
    ~NeuronSession();
    const std::vector<std::size_t>& inputs() const;
    const std::vector<std::size_t>& outputs() const;
    void run(const std::vector<Buffer>& in, const std::vector<Buffer>& out);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace kokora
