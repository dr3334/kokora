// Read-only MediaTek QoS telemetry probe. No frequency/QoS configuration changes.
#include "neuron_session.h"
#include <neuron/api/RuntimeV2.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <memory>
#include <string>

template<class T> T sym(void* handle,const char* n) {
    auto p=reinterpret_cast<T>(dlsym(handle,n));
    if(!p) throw std::runtime_error(n);
    return p;
}
template<class T> void check(T x) { if(x) throw std::runtime_error("Neuron status "+std::to_string(x)); }
int main(int argc,char** argv) {
    if(argc!=6) return 2;
    try {
        auto lib=dlopen("/vendor/lib64/libneuron_runtime.7.so",RTLD_NOW|RTLD_LOCAL);
        if(!lib) throw std::runtime_error(dlerror());
        const auto create=sym<decltype(&NeuronRuntimeV2_create)>(lib,"NeuronRuntimeV2_create");
        const auto release=sym<decltype(&NeuronRuntimeV2_release)>(lib,"NeuronRuntimeV2_release");
        const auto insize=sym<decltype(&NeuronRuntimeV2_getInputSize)>(lib,"NeuronRuntimeV2_getInputSize");
        const auto outsize=sym<decltype(&NeuronRuntimeV2_getOutputSize)>(lib,"NeuronRuntimeV2_getOutputSize");
        const auto run=sym<decltype(&NeuronRuntimeV2_run)>(lib,"NeuronRuntimeV2_run");
        using Profile=decltype(&NeuronRuntimeV2_getProfiledQoSData);
        const auto get=reinterpret_cast<Profile>(dlsym(lib,"NeuronRuntimeV2_getProfiledQoSData"));
        if(!get) {
            std::cout<<"{\"status\":\"symbol_not_exported\"}\n";
            return 0;
        }
        void* raw=nullptr;
        check(create(argv[1],1,&raw,1));
        std::unique_ptr<void,decltype(release)> runtime(raw,release);
        std::vector<std::vector<char>> input(4);
        std::vector<IOBuffer> ports;
        for(size_t i=0;i<input.size();++i) {
            size_t bytes=0;
            check(insize(raw,i,&bytes));
            input[i].resize(bytes);
            std::ifstream f(argv[i+2],std::ios::binary|std::ios::ate);
            if(f.tellg()!=std::streamoff(bytes)) throw std::runtime_error("fixture doesn't match ABI");
            f.seekg(0);
            if(!f.read(input[i].data(),bytes)) throw std::runtime_error("fixture read failed");
            ports.emplace_back(input[i].data(),bytes,-1);
        }
        size_t outbytes=0;
        check(outsize(raw,0,&outbytes));
        std::vector<char> out(outbytes);
        IOBuffer result(out.data(),outbytes,-1);
        check(run(raw,{ports.data(),&result}));
        ProfiledQoSData* profile=nullptr;
        uint8_t boost=0;
        int rc=get(raw,&profile,&boost);
        std::cout<<"{\"status\":"<<rc<<",\"profile_available\":"<<(profile?"true":"false")
                 <<",\"records\":[";
        bool comma=false;
        if(!rc && profile && profile->numSubgraph<=32 && profile->qosData && profile->numSubCmd) {
            for(size_t i=0;i<profile->numSubgraph;++i)
                if(profile->qosData[i] && profile->numSubCmd[i]<=128)
                    for(size_t j=0;j<profile->numSubCmd[i];++j) {
                        const auto& q=profile->qosData[i][j];
                        std::cout<<(comma?",":"")<<"{\"subgraph\":"<<i<<",\"cmd\":"<<j
                                 <<",\"profile_exec_us\":"<<q.execTime<<",\"bandwidth_mbps\":"
                                 <<q.bandwidth<<"}";
                        comma=true;
                    }
        }
        std::cout<<"],\"boost\":"<<unsigned(boost)<<"}\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
