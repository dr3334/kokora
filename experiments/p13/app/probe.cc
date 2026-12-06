#include <jni.h>
#include <dlfcn.h>

extern "C" JNIEXPORT jstring JNICALL
Java_kokoro_p13_Bench_probeVendor(JNIEnv* env,jclass) {
    void* so=dlopen("/vendor/lib64/libneuron_runtime.7.so",RTLD_NOW|RTLD_LOCAL);
    if(!so) {
        const char* error=dlerror();
        return env->NewStringUTF(error?error:"vendor dlopen failed");
    }
    dlclose(so);
    return env->NewStringUTF("vendor library accessible from this application namespace");
}
