#pragma once
#include "pcm_pipe.h"
#include <sstream>

namespace zh11 {

// One text line per request over a private adb shell -T. A Windows adb
// may translate line feeds or stop at 0x1a: only the transport is ASCII.
// The local pipe and the host user's stream are raw 24 kHz mono s16le.
inline void binary(const char* data,size_t n) {
    Pipe::write_all(STDOUT_FILENO,data,n);
}
inline void framed(const char* data,size_t n) {
    constexpr char digits[]="0123456789abcdef";
    std::string line(2*n+2,'\n');
    line[0]=':';
    for(size_t i=0;i<n;++i) {
        auto byte=static_cast<unsigned char>(data[i]);
        line[2*i+1]=digits[byte>>4];
        line[2*i+2]=digits[byte&15];
    }
    binary(line.data(),line.size());
}

struct Input {
    std::vector<int64_t> ids;
    std::vector<uint8_t> marks;
    std::vector<float> speed,bank;
    std::string voice;

    void check() const {
        if(ids.empty() || marks.size()!=ids.size() || speed.size()!=1 ||
           !std::isfinite(speed[0]) || speed[0]<=0 || bank.size()!=511*256)
            throw std::invalid_argument("Invalid v1.1 Smart input");
    }
    void from_files(const std::string& dir) {
        ids=read_all<int64_t>(dir+"/input_ids.bin");
        marks=read_all<uint8_t>(dir+"/cuts.bin");
        speed=read_all<float>(dir+"/speed.bin");
        bank=read_all<float>(dir+"/voice.bin");
        check();
    }
    // Frontend sends a voice, speed and a list of (vocab id * 8 + cut mark).
    bool next(const std::string& dir) {
        std::string line;
        if(!std::getline(std::cin,line)) return false;
        std::istringstream in(line);
        std::string name;
        speed.resize(1);
        // The installer controls the inventory. A request can only address
        // one of its files; never interpret the supplied name as a path.
        if(!(in>>name>>speed[0]) || name.size()!=6 ||
           (name.compare(0,3,"zm_") && name.compare(0,3,"zf_")) ||
           name.find_first_not_of("0123456789",3)!=std::string::npos)
            throw std::invalid_argument("Invalid voice or speed");
        if(name!=voice) {
            bank=read_all<float>(dir+"/"+name+".bin");
            voice=name;
        }
        ids.clear(); marks.clear();
        while(in>>std::ws && !in.eof()) {
            unsigned int code;
            if(!(in>>code) || code<8 || code>=178*8 || (code&7)>4)
                throw std::invalid_argument("Invalid v1.1 phoneme or boundary");
            ids.push_back(code>>3);
            marks.push_back(code&7);
        }
        check();
        return true;
    }
};

} // namespace zh11
