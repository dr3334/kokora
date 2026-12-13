#pragma once

#include "neuron_session.h"
#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace zh11 {

// One read-only constant input shared by all extracted DLAs in a stage.
// Never pass a regular file descriptor as an imported DMA buffer.
class Weights {
    struct Fd {
        int value;
        ~Fd() { if(value>=0) close(value); }
    };
    static void sync(int fd, uint64_t flags) {
        dma_buf_sync request{flags};
        while(ioctl(fd,DMA_BUF_IOCTL_SYNC,&request)<0) {
            if(errno!=EINTR && errno!=EAGAIN)
                throw std::system_error(errno,std::generic_category(),"weights sync");
        }
    }
public:
    kokora::Buffer data{};
    Weights()=default;
    Weights(const Weights&)=delete;
    Weights& operator=(const Weights&)=delete;
    ~Weights() {
        if(data.data) munmap(data.data,data.bytes);
        if(data.fd>=0) close(data.fd);
    }
    void load(const std::string& length) {
        size_t n=0;
        const char* end=length.data()+length.size();
        auto result=std::from_chars(length.data(),end,n);
        if(result.ec!=std::errc{} || result.ptr!=end || !n || data.data)
            throw std::runtime_error("Invalid shared weight metadata");
        Fd file{open("weights.bin",O_RDONLY|O_CLOEXEC)};
        struct stat s{};
        if(file.value<0 || fstat(file.value,&s)!=0 || !S_ISREG(s.st_mode) || s.st_size!=off_t(n))
            throw std::runtime_error("Missing or truncated weights.bin");
        Fd heap{open("/dev/dma_heap/system",O_RDONLY|O_CLOEXEC)};
        if(heap.value<0) throw std::system_error(errno,std::generic_category(),"open system DMA heap");
        dma_heap_allocation_data req{};
        req.len=n;
        req.fd_flags=O_RDWR|O_CLOEXEC;
        if(ioctl(heap.value,DMA_HEAP_IOCTL_ALLOC,&req)<0)
            throw std::system_error(errno,std::generic_category(),"allocate shared weights");
        data.fd=static_cast<int>(req.fd);
        void* p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,data.fd,0);
        if(p==MAP_FAILED) throw std::system_error(errno,std::generic_category(),"map shared weights");
        data.data=p;
        data.bytes=n;
        sync(data.fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        size_t used=0;
        while(used<n) {
            ssize_t r=read(file.value,static_cast<char*>(p)+used,n-used);
            if(r<0 && errno==EINTR) continue;
            if(r<=0) break;
            used+=size_t(r);
        }
        sync(data.fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
        if(used!=n) throw std::runtime_error("Incomplete weights.bin read");
    }
};

} // namespace zh11
