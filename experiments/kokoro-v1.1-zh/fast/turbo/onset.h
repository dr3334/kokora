#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace zh11 {

// Optional playback trim, once per request. Work on the same quantized samples
// used by Pipe::send. The 5 ms grid keeps the original analysis windows aligned.
inline size_t quiet_prefix(const std::vector<float>& wave) {
    constexpr size_t step=120, guard=80*24, maximum=650*24;
    auto level=[](float x) {
        if(!std::isfinite(x)) throw std::runtime_error("Nonfinite PCM prefix");
        return std::fabs(std::nearbyintf(std::clamp(x,-1.f,1.f)*32767.f));
    };
    size_t first=0;
    while(first<wave.size() && level(wave[first])<=32) ++first;
    if(first==wave.size() || first<=guard) return 0;
    size_t skip=std::min({first-guard,maximum,wave.size()/3});
    skip-=skip%step;
    while(skip && level(wave[skip])>2) skip-=step;
    return skip;
}

} // namespace zh11
