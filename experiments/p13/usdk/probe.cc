// Implements the documented Adapter cache API and the DLA-extension procedure
// published by Google LiteRT (links in README), using this device SDK's signatures.
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <neuron/api/NeuronAdapter.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T> T bind(void* handle, const char* name) {
    auto f = reinterpret_cast<T>(dlsym(handle,name));
    if (!f) throw std::runtime_error(std::string("symbol missing: ")+name);
    return f;
}
void ck(int status,const char* step) {
    if (status!=NEURON_NO_ERROR) throw std::runtime_error(std::string(step)+" rc="+std::to_string(status));
}
struct Lib {
    void* handle;
    explicit Lib(const char* name):handle(dlopen(name,RTLD_NOW|RTLD_LOCAL)) {
        if(!handle) throw std::runtime_error(dlerror());
    }
    ~Lib(){dlclose(handle);}
};
struct Api {
    Lib lib;
#define SYM(x) decltype(&x) x = bind<decltype(&::x)>(lib.handle,#x)
    SYM(Neuron_getVersion);
    SYM(NeuronModel_restoreFromCompiledNetwork);
    SYM(NeuronModel_create);
    SYM(NeuronModel_free);
    SYM(NeuronModel_addOperand);
    SYM(NeuronModel_setOperandValue);
    SYM(NeuronModel_getExtensionOperationType);
    SYM(NeuronModel_getExtensionOperandType);
    SYM(NeuronModel_addOperation);
    SYM(NeuronModel_identifyInputsAndOutputs);
    SYM(NeuronModel_finish);
    SYM(NeuronCompilation_create);
    SYM(NeuronCompilation_free);
    SYM(NeuronCompilation_setPreference);
    SYM(NeuronCompilation_setPriority);
    SYM(NeuronCompilation_setOptimizationString);
    SYM(NeuronCompilation_finish);
    SYM(NeuronCompilation_getCompiledNetworkSize);
    SYM(NeuronCompilation_storeCompiledNetwork);
    SYM(NeuronExecution_create);
    SYM(NeuronExecution_free);
    SYM(NeuronExecution_setInput);
    SYM(NeuronExecution_setOutput);
    SYM(NeuronExecution_compute);
#undef SYM
    explicit Api(const char* name):lib(name){}
};

using Model = std::unique_ptr<NeuronModel,void(*)(NeuronModel*)>;
using Compilation = std::unique_ptr<NeuronCompilation,void(*)(NeuronCompilation*)>;
using Execution = std::unique_ptr<NeuronExecution,void(*)(NeuronExecution*)>;

Model model(Api& a) {
    NeuronModel* m=nullptr;
    ck(a.NeuronModel_create(&m),"model_create");
    return Model(m,a.NeuronModel_free);
}
Compilation compile(Api& a,NeuronModel* m,bool already_compiled) {
    ck(a.NeuronModel_finish(m),"model_finish");
    NeuronCompilation* c=nullptr;
    ck(a.NeuronCompilation_create(m,&c),"compilation_create");
    Compilation result(c,a.NeuronCompilation_free);
    if(already_compiled) {
        ck(a.NeuronCompilation_setPriority(c,NEURON_PRIORITY_HIGH),"set_priority");
        ck(a.NeuronCompilation_setPreference(c,NEURON_PREFER_SUSTAINED_SPEED),"set_preference");
        // LiteRT NeuronAdapterApi::kDefaultAotCompilationOptions.
        ck(a.NeuronCompilation_setOptimizationString(c,"--opt-accuracy --opt 3"),"set_aot_options");
    }
    ck(a.NeuronCompilation_finish(c),"compilation_finish");
    return result;
}
Execution executor(Api& a,NeuronCompilation* c){
    NeuronExecution* e=nullptr;
    ck(a.NeuronExecution_create(c,&e),"execution_create");
    return Execution(e,a.NeuronExecution_free);
}

std::string major_version(void* handle) {
    auto fn=bind<decltype(&Neuron_getVersion)>(handle,"Neuron_getVersion");
    NeuronRuntimeVersion v{};
    ck(fn(&v),"get_version");
    return std::to_string(v.major)+"."+std::to_string(v.minor)+"."+std::to_string(v.patch);
}

std::string cache_control(Api& a) {
    std::vector<uint8_t> cache;
    {
        auto m=model(a);
        const uint32_t dims[]={1,4};
        NeuronOperandType tensor{};
        tensor.type=NEURON_TENSOR_FLOAT32;
        tensor.dimensionCount=2; tensor.dimensions=dims;
        NeuronOperandType activation{};
        activation.type=NEURON_INT32;
        for(auto* t:{&tensor,&tensor,&activation,&tensor})
            ck(a.NeuronModel_addOperand(m.get(),t),"control add_operand");
        const float rhs[]={1,2,3,4};
        const int32_t none=NEURON_FUSED_NONE;
        ck(a.NeuronModel_setOperandValue(m.get(),1,rhs,sizeof(rhs)),"control set_const");
        ck(a.NeuronModel_setOperandValue(m.get(),2,&none,sizeof(none)),"control set_activation");
        const uint32_t in[]={0,1,2}, out[]={3};
        ck(a.NeuronModel_addOperation(m.get(),NEURON_ADD,3,in,1,out),"control add_operation");
        ck(a.NeuronModel_identifyInputsAndOutputs(m.get(),1,in,1,out),"control identify");
        auto c=compile(a,m.get(),false);
        size_t n=0;
        ck(a.NeuronCompilation_getCompiledNetworkSize(c.get(),&n),"control cache_size");
        if(n==0 || n>64*1024*1024)throw std::runtime_error("control cache size out of bounds");
        cache.resize(n);
        ck(a.NeuronCompilation_storeCompiledNetwork(c.get(),cache.data(),cache.size()),"control cache_store");
    }
    NeuronModel* m=nullptr;
    NeuronCompilation* c=nullptr;
    ck(a.NeuronModel_restoreFromCompiledNetwork(&m,&c,cache.data(),cache.size()),"control cache_restore");
    Model keep_m(m,a.NeuronModel_free);
    Compilation keep_c(c,a.NeuronCompilation_free);
    const float x[]={4,3,2,1};
    float y[]={0,0,0,0};
    auto e=executor(a,c);
    ck(a.NeuronExecution_setInput(e.get(),0,nullptr,x,sizeof(x)),"control set_input");
    ck(a.NeuronExecution_setOutput(e.get(),0,nullptr,y,sizeof(y)),"control set_output");
    ck(a.NeuronExecution_compute(e.get()),"control compute");
    if(!std::all_of(y,y+4,[](float v){return v==5;}))
        throw std::runtime_error("control numerical mismatch");
    return "restored own Adapter cache, bytes="+std::to_string(cache.size())+", y=[5,5,5,5]";
}

std::vector<uint8_t> asset(AAssetManager* manager,const char* name,size_t expected) {
    std::unique_ptr<AAsset,decltype(&AAsset_close)> f(AAssetManager_open(manager,name,AASSET_MODE_STREAMING),AAsset_close);
    if(!f || AAsset_getLength64(f.get())!=static_cast<off64_t>(expected))
        throw std::runtime_error(std::string("asset length mismatch: ")+name);
    std::vector<uint8_t> bytes(expected);
    size_t offset=0;
    while(offset<expected) {
        const auto n=AAsset_read(f.get(),bytes.data()+offset,expected-offset);
        if(n<=0)throw std::runtime_error(std::string("asset read failed: ")+name);
        offset+=static_cast<size_t>(n);
    }
    return bytes;
}

std::string d65(Api& a, int major, AAssetManager* manager,const std::string& dir) {
    const auto archive=asset(manager,"generator_65.dla",41000087);
    const std::array<std::vector<uint8_t>,4> inputs{
        asset(manager,"input0.f32",266240),asset(manager,"input1.f32",686488),
        asset(manager,"input2.f32",512),asset(manager,"input3.f32",36412)};
    std::vector<float> y(39000);
    auto m=model(a);
    NeuronOperandType placeholder{};
    placeholder.type=NEURON_TENSOR_FLOAT32;
    for(int i=0;i<4;++i)ck(a.NeuronModel_addOperand(m.get(),&placeholder),"D65 add input");
    const char* extension="com.mediatek.compiled_network";
    int32_t data_type=0,op_type=0;
    const uint16_t data_id=major>=8 ? 0x0200 : 0x0100; // Published LiteRT MTK dispatch rule.
    ck(a.NeuronModel_getExtensionOperandType(m.get(),extension,data_id,&data_type),"D65 lookup data_type");
    ck(a.NeuronModel_getExtensionOperationType(m.get(),extension,0,&op_type),"D65 lookup operation_type");
    __android_log_print(ANDROID_LOG_INFO,"KokoroUSDK","D65 extension operand=%d operation=%d id=0x%x",data_type,op_type,data_id);
    NeuronOperandType payload{};
    payload.type=data_type;
    ck(a.NeuronModel_addOperand(m.get(),&payload),"D65 add payload");
    ck(a.NeuronModel_setOperandValue(m.get(),4,archive.data(),archive.size()),"D65 set DLA payload");
    ck(a.NeuronModel_addOperand(m.get(),&placeholder),"D65 add output");
    const uint32_t all_in[]={0,1,2,3,4}, out[]={5};
    ck(a.NeuronModel_addOperation(m.get(),static_cast<NeuronOperationType>(op_type),5,all_in,1,out),
       "D65 add restore extension operation");
    ck(a.NeuronModel_identifyInputsAndOutputs(m.get(),4,all_in,1,out),"D65 identify I/O");
    auto c=compile(a,m.get(),true);
    auto e=executor(a,c.get());
    for(size_t i=0;i<inputs.size();++i)
        ck(a.NeuronExecution_setInput(e.get(),static_cast<int32_t>(i),nullptr,inputs[i].data(),inputs[i].size()),"D65 bind input");
    ck(a.NeuronExecution_setOutput(e.get(),0,nullptr,y.data(),y.size()*4),"D65 bind output");
    ck(a.NeuronExecution_compute(e.get()),"D65 compute");
    if(!std::all_of(y.begin(),y.end(),[](float x){return std::isfinite(x);}) ||
        std::all_of(y.begin(),y.end(),[](float x){return x==0;}))
        throw std::runtime_error("D65 nonfinite or silent output");
    std::ofstream file(dir+"/d65-output.f32",std::ios::binary);
    file.write(reinterpret_cast<const char*>(y.data()),y.size()*4);
    file.close();
    if(!file)throw std::runtime_error("Could not retain measured output");
    return "known D65 extension ran: 39000 finite nonzero-wave samples, 156000 bytes";
}
}

extern "C" JNIEXPORT jstring JNICALL Java_org_kokora_usdkprobe_Main_probe(
    JNIEnv* env,jclass,jobject j_assets,jstring j_dir) {
    std::ostringstream report;
    const char* path=env->GetStringUTFChars(j_dir,nullptr);
    if(!path) return nullptr;
    const std::string dir(path);
    env->ReleaseStringUTFChars(j_dir,path);
    AAssetManager* assets=AAssetManager_fromJava(env,j_assets);
    const char* names[]={"libneuronusdk_adapter.mtk.so","libneuronusdk_adapter.9.mtk.so"};
    const char* compatible=nullptr;
    int runtime_major=0;
    for(auto name:names) {
        try {
            Lib lib(name);
            const auto v=major_version(lib.handle);
            Dl_info where{};
            dladdr(dlsym(lib.handle,"Neuron_getVersion"),&where);
            const bool restore=dlsym(lib.handle,"NeuronModel_restoreFromCompiledNetwork")!=nullptr;
            const bool compute=dlsym(lib.handle,"NeuronExecution_compute")!=nullptr;
            report<<name<<" version="<<v<<" path="<<(where.dli_fname?where.dli_fname:"?")
                  <<" restore="<<restore<<" compute="<<compute<<'\n';
            const int major=std::stoi(v);
            if(!compatible || (runtime_major!=7 && major==7)) {compatible=name; runtime_major=major;}
        } catch(const std::exception& e) {report<<name<<" failed: "<<e.what()<<'\n';}
    }
    if(compatible) {
        report<<"selected="<<compatible<<'\n';
        try {
            Api a(compatible);
            try {report<<"cache_control "<<cache_control(a)<<'\n';}
            catch(const std::exception& e){report<<"failed "<<e.what()<<'\n';}
            // No cross-major blob trial: the fixture was built with NP7 7.3.15.
            if(runtime_major==7 && assets) {
                try {report<<"D65 "<<d65(a,runtime_major,assets,dir)<<'\n';}
                catch(const std::exception& e){report<<"failed "<<e.what()<<'\n';}
            } else report<<"D65 not attempted: no matching NP7 API major\n";
        } catch(const std::exception& e) {report<<"required API "<<e.what()<<'\n';}
    } else report<<"No public USDK adapter loaded\n";
    return env->NewStringUTF(report.str().c_str());
}
