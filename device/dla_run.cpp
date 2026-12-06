#include "neuron_session.h"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
using Clock = std::chrono::steady_clock;

int count(const std::string& s, int min) {
    int n;
    auto result = std::from_chars(s.data(), s.data()+s.size(), n);
    if (result.ec != std::errc{} || result.ptr != s.data()+s.size() || n < min)
        throw std::invalid_argument("invalid repeat count: "+s);
    return n;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

int main(int argc, char** argv) try {
    if (argc < 4)
        throw std::invalid_argument("usage: dla_run MODEL.dla WARMUP RUNS in0.bin [...] out0.bin [...]");
    const int warmup=count(argv[2],0), runs=count(argv[3],1);
    const auto load=Clock::now();
    kokora::NeuronSession session(argv[1]);
    std::printf("session_load_ms=%.4f\n",elapsed_ms(load));
    if (static_cast<size_t>(argc-4) != session.inputs().size()+session.outputs().size())
        throw std::invalid_argument("expected "+std::to_string(session.inputs().size())+" input file(s) and "+
                                    std::to_string(session.outputs().size())+" output file(s)");
    int index=4;
    std::vector<Bytes> data_in, data_out;
    std::vector<kokora::Buffer> in, out;
    for (auto n : session.inputs()) {
        const char* name=argv[index++];
        auto& x=data_in.emplace_back(n);
        std::ifstream f(name,std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(x.data()),n) || f.peek()!=EOF || f.bad())
            throw std::runtime_error(std::string(name)+": expected "+std::to_string(n)+" bytes");
        in.push_back({x.data(),n});
    }
    for (auto n : session.outputs()) {
        auto& y=data_out.emplace_back(n);
        out.push_back({y.data(),n});
    }
    for (int i=0;i<warmup;++i) session.run(in,out);
    for (int i=0;i<runs;++i) {
        auto start=Clock::now();
        session.run(in,out);
        std::printf("sample=%d run_ms=%.4f\n",i,elapsed_ms(start));
    }
    for (auto& y:data_out) {
        const char* name=argv[index++];
        std::ofstream f(name,std::ios::binary);
        f.write(reinterpret_cast<char*>(y.data()),y.size()); f.close();
        if (!f) throw std::runtime_error(std::string("could not write ")+name);
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
