#pragma once
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace p13 {
class Fd {
    int value_;
public:
    explicit Fd(int value):value_(value) {
        if(value_<0) throw std::runtime_error("Socket operation failed");
    }
    Fd(const Fd&)=delete;
    Fd& operator=(const Fd&)=delete;
    ~Fd(){ close(value_); }
    int get() const { return value_; }
};

enum class Fixture {Invalid, Short, Long};

inline bool valid_token(std::string_view text) {
    return !text.empty() && text.size()<=128 && std::all_of(text.begin(),text.end(),[](char c){
        return ('a'<=c && c<='z') || ('A'<=c && c<='Z') || ('0'<=c && c<='9') || c=='-' || c=='_';
    });
}

inline Fixture fixture(std::string_view line,std::string_view token) {
    const auto sep=line.find(' ');
    if(sep==std::string_view::npos || line.substr(0,sep)!=token) return Fixture::Invalid;
    const auto name=line.substr(sep+1);
    if(name=="short")return Fixture::Short;
    if(name=="long")return Fixture::Long;
    return Fixture::Invalid;
}

inline std::string read_line(int fd) {
    using C=std::chrono::steady_clock;
    const auto end=C::now()+std::chrono::seconds(5);
    std::string line;
    while(line.size()<256) {
        const auto left=std::chrono::duration_cast<std::chrono::milliseconds>(end-C::now()).count();
        if(left<=0)throw std::invalid_argument("Timed out waiting for request");
        pollfd p{fd,POLLIN,0};
        const int r=poll(&p,1,static_cast<int>(left));
        if(r<0 && errno==EINTR)continue;
        if(r<=0 || !(p.revents&POLLIN))throw std::invalid_argument("Missing request");
        char c{};
        const auto n=recv(fd,&c,1,MSG_DONTWAIT);
        if(n<0 && (errno==EINTR || errno==EAGAIN || errno==EWOULDBLOCK))continue;
        if(n!=1)throw std::invalid_argument("Incomplete request");
        if(c=='\n')return line;
        line.push_back(c);
    }
    throw std::invalid_argument("Request too long");
}

class Reply {
    int fd_;
    bool clean_=true;
    void send_all(const void* src,size_t size) const {
        const auto* p=static_cast<const uint8_t*>(src);
        while(size) {
            const auto n=::send(fd_,p,size,MSG_NOSIGNAL);
            if(n<0 && errno==EINTR)continue;
            if(n<=0)throw std::runtime_error("PCM consumer disconnected or timed out");
            p+=n; size-=static_cast<size_t>(n);
        }
    }
    void u32(uint32_t value) const {
        const uint32_t be=htonl(value);
        send_all(&be,sizeof(be));
    }
public:
    explicit Reply(int fd):fd_(fd){}
    bool can_trailer() const {return clean_;}
    void pcm(const std::vector<float>& y) {
        if(!clean_ || y.empty() || y.size()>120000)throw std::runtime_error("Invalid PCM segment frame");
        std::vector<uint8_t> data;
        data.reserve(y.size()*2);
        for(const float v:y) {
            if(!std::isfinite(v))throw std::runtime_error("Non-finite model sample");
            const auto s=static_cast<uint16_t>(static_cast<int16_t>(
                std::nearbyintf(std::clamp(v,-1.0f,1.0f)*32767.0f)));
            data.push_back(static_cast<uint8_t>(s&0xffu));
            data.push_back(static_cast<uint8_t>(s>>8));
        }
        // Once transmission starts, a failure might have left a partial frame.
        // Only close in that case; appending a trailer would corrupt framing.
        clean_=false;
        u32(static_cast<uint32_t>(data.size()));
        send_all(data.data(),data.size());
        clean_=true;
    }
    void trailer(std::string_view json) {
        if(!clean_ || json.empty() || json.size()>16384)throw std::runtime_error("Invalid result trailer");
        clean_=false;
        u32(0);
        u32(static_cast<uint32_t>(json.size()));
        send_all(json.data(),json.size());
    }
};
} // namespace p13
