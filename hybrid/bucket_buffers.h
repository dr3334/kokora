#pragma once

#include "neuron_session.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace kokora {

template<class T>
inline void pack_row(const float* src, size_t n, T* dst) {
    std::transform(src,src+n,dst,[](float x){return T(x);});
}

// Static physical ABI. Scratch belongs to a single sequential kernel; full-size
// FP32 inputs/style are borrowed directly for the synchronous submission.
template <class T>
class BucketInputs {
public:
    explicit BucketInputs(size_t capacity, bool decoder=false) : capacity_(capacity), decoder_(decoder) {
        if(!capacity_) throw std::invalid_argument("Invalid Neuron bucket capacity");
    }

    std::array<Buffer,3> prepare_full(size_t d, const float* acoustic, const float* stft,
                                      const float* style) {
        if(!decoder_ || d!=capacity_) throw std::invalid_argument("Exact decoder requires a full bucket");
        const size_t low=514*d, high=22*(120*d+1);
        return {pack(acoustic,1,low,low,acoustic_),pack(stft,1,high,high,stft_),
                pack(style,1,128,128,style_)};
    }

    std::array<Buffer,4> prepare(size_t d, const float* acoustic, const float* stft, const float* style) {
        if(!d || d>capacity_) throw std::invalid_argument("Invalid duration for Neuron bucket");
        const size_t valid=120*d+1, spec=120*capacity_+1, small=20*capacity_;
        auto a=decoder_ ? pack(acoustic,514,d,capacity_,acoustic_)
                        : pack(acoustic,512,2*d,2*capacity_,acoustic_);
        auto b=pack(stft,22,valid,spec,stft_);
        auto s=pack(style,1,128,128,style_);
        meta_.resize(2+small+spec);
        meta_[0]=T(float(small)/float(20*d));
        meta_[1]=T(float(spec)/float(valid));
        auto fill_mask=[](auto first, size_t n, size_t total) {
            std::fill(first,first+n,T(1.f));
            std::fill(first+n,first+total,T(0.f));
        };
        fill_mask(meta_.begin()+2,20*d,small);
        fill_mask(meta_.begin()+2+small,valid,spec);
        return {a,b,s,Buffer{meta_.data(),meta_.size()*sizeof(T)}};
    }

    // Seven-port NP7 graph: same bytes, but no device-side slicing of
    // the two masks from an odd-sized, packed input.
    std::array<Buffer,7> prepare_separate(size_t d, const float* acoustic, const float* stft,
                                          const float* style) {
        auto p=prepare(d,acoustic,stft,style);
        const size_t mid=20*capacity_, high=120*capacity_+1;
        T* m=meta_.data();
        return {p[0],p[1],p[2],Buffer{m,sizeof(T)},Buffer{m+1,sizeof(T)},
                Buffer{m+2,mid*sizeof(T)},Buffer{m+2+mid,high*sizeof(T)}};
    }

private:
    Buffer pack(const float* src, size_t rows, size_t valid, size_t full, std::vector<T>& dst) const {
        if constexpr (std::is_same_v<T,float>)
            if(valid==full) return {const_cast<float*>(src),rows*full*sizeof(T)};
        dst.resize(rows*full);
        for(size_t row=0;row<rows;++row) {
            auto begin=dst.data()+row*full;
            if constexpr (std::is_same_v<T,float>) std::copy_n(src,valid,begin);
            else if(decoder_) pack_row(src,valid,begin);
            else std::transform(src,src+valid,begin,[](float x){return T(x);});
            std::fill(begin+valid,begin+full,T(0.f));
            src+=valid;
        }
        return {dst.data(),dst.size()*sizeof(T)};
    }
    size_t capacity_;
    bool decoder_;
    std::vector<T> acoustic_,stft_,style_,meta_;
};

} // namespace kokora
