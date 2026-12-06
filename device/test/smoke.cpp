#include "../neuron_session.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: smoke fc64.dla");
    kokora::NeuronSession s(argv[1]);
    if (s.inputs() != std::vector<size_t>{64} || s.outputs() != std::vector<size_t>{64})
        throw std::runtime_error("unexpected fc64 sizes");
    std::array<signed char,64> x{}, y{};
    for (int trial=0;trial<3;++trial) {
        for (int i=0;i<64;++i) x[i] = (i*i + (5+trial)*i + 3)%17 - 8;
        y.fill(100);
        s.run({{x.data(),x.size()}}, {{y.data(),y.size()}});
        for (int i=0;i<64;++i) {
            const int expected = x[i]-x[(i+7)%64]+x[(i+23)%64]+(i%5)-2;
            if (y[i] != expected) {
                std::fprintf(stderr,"trial=%d i=%d got=%d expected=%d\n",trial,i,y[i],expected);
                return 1;
            }
        }
    }
    bool rejected = false;
    try { s.run({{x.data(),63}}, {{y.data(),64}}); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("short input accepted");
    std::puts("one_session=1 distinct_inputs=3 matched_int8=192/192 short_input=rejected");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
