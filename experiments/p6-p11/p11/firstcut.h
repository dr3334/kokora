#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace p11 {
// A first-chunk hint, not a shape guard: use only natural clause/sentence
// boundaries, then let smart synthesize and re-check the actual duration.
inline size_t first_cut(size_t lo, size_t hi, const std::vector<uint8_t>& marks,
                        const std::vector<double>& prefix, double boundary_frames) {
    size_t best = 0;
    double score = std::numeric_limits<double>::infinity();
    for (size_t k=lo+1; k<hi; ++k) {
        const double frames = prefix[k-lo] + boundary_frames;
        if (frames > 80) break;
        if (frames < 32 || marks[k-1] < 3) continue;
        const double cost = std::abs(frames-60) + (marks[k-1]==4 ? 0 : 8);
        if (cost < score) {best=k; score=cost;}
    }
    return best;
}
} // namespace p11
