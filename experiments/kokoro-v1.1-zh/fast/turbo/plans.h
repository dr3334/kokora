#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace zh11 {

// One selector for asynchronous first-load and for actual submissions.
// A full plan has no masking ports, so it can never accept shorter inputs.
struct Plan {
    int cap;
    bool full;
    std::string file() const {
        return (full ? "full_" : "generator_")+std::to_string(cap)+".dla";
    }
};

class Plans {
    // Unannotated second-round selectors retain their original buckets.
    std::vector<int> padded{32,65,128,160,200}, exact;

    static std::vector<int> parse(const char* value) {
        std::istringstream input(value);
        std::vector<int> out;
        std::string token;
        while(input>>token) {
            int cap=0;
            const auto end=token.data()+token.size();
            const auto parsed=std::from_chars(token.data(),end,cap);
            if(parsed.ec!=std::errc{} || parsed.ptr!=end || cap<1 || cap>240 ||
               (!out.empty() && out.back()>=cap))
                throw std::runtime_error("Invalid archive selector");
            out.push_back(cap);
        }
        if(!input.eof() || out.empty()) throw std::runtime_error("Incomplete archive selector");
        return out;
    }
public:
    void configure(const char* caps,const char* full) {
        if(caps) padded=parse(caps);
        if(padded.back()!=200 &&
           !(padded.size()>=3 && padded[padded.size()-3]==200 && padded[padded.size()-2]==216 && padded.back()==240))
            throw std::runtime_error("Incomplete archive selector");
        if(full) {
            if(!caps) throw std::runtime_error("Exact plans require a fallback selector");
            exact=parse(full);
            if(exact.back()>200) throw std::runtime_error("Invalid exact duration");
        } else exact.clear();
    }

    int limit() const { return padded.back(); }
    Plan choose(int64_t frames) const {
        if(frames<1 || frames>limit()) throw std::runtime_error("Invalid segment duration");
        auto d=static_cast<int>(frames);
        if(std::binary_search(exact.begin(),exact.end(),d)) return {d,true};
        return {*std::lower_bound(padded.begin(),padded.end(),d),false};
    }
};

} // namespace zh11
