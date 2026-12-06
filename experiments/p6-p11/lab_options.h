#pragma once
#include <onnxruntime_session_options_config_keys.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

template<class Vec> void print_array(const Vec& values) {
    std::cout<<"[";
    for(size_t i=0;i<values.size();++i) std::cout<<(i?",":"")<<values[i];
    std::cout<<"]";
}

inline void lab_options(Ort::SessionOptions& opts) {
    if(const char* n=std::getenv("KLAB_INTER")) opts.SetInterOpNumThreads(std::stoi(n));
    if(std::getenv("KLAB_PARALLEL")) opts.SetExecutionMode(ORT_PARALLEL);
    if(std::getenv("KLAB_NO_ARENA")) opts.DisableCpuMemArena();
    if(std::getenv("KLAB_NO_PATTERN")) opts.DisableMemPattern();
    if(const char* spin=std::getenv("KLAB_SPIN")) {
        opts.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning,spin);
        opts.AddConfigEntry(kOrtSessionOptionsConfigAllowInterOpSpinning,spin);
    }
    if(const char* pin=std::getenv("KLAB_AFFINITY"))
        opts.AddConfigEntry(kOrtSessionOptionsConfigIntraOpThreadAffinities,pin);
    if(std::getenv("KLAB_ORT_EXPORT")) opts.AddConfigEntry(kOrtSessionOptionsConfigSaveModelFormat,"ORT");
    if(std::getenv("KLAB_NO_PREPACK")) opts.AddConfigEntry(kOrtSessionOptionsConfigDisablePrepacking,"1");
}

struct MappedFile {
    void* data{};
    size_t size{};
    explicit MappedFile(const char* path) {
        int fd=open(path,O_RDONLY|O_CLOEXEC);
        if(fd<0) throw std::runtime_error("open ORT mapping failed");
        struct stat s{};
        if(fstat(fd,&s) || s.st_size<=0) {
            close(fd);
            throw std::runtime_error("invalid ORT mapping size");
        }
        size=static_cast<size_t>(s.st_size);
        data=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(data==MAP_FAILED) throw std::runtime_error("mmap ORT failed");
    }
    MappedFile(const MappedFile&)=delete;
    MappedFile& operator=(const MappedFile&)=delete;
    ~MappedFile(){ munmap(data,size); }
};
