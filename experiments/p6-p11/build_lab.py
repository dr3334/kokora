"""Build an isolated Titan 1 probe from the project CLI. Never writes production sources."""
from pathlib import Path
import json
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "native"
BUILD = HERE / "build"

def change(file, old, new):
    p = SRC / file
    s = p.read_text()
    if s.count(old) != 1:
        raise ValueError(f"{file}: expected one source match: {old!r}")
    p.write_text(s.replace(old, new), encoding="utf-8")

def main():
    BUILD.mkdir(exist_ok=True)
    for name in ("hybrid/kokora.cc", "hybrid/neuron_op.h", "hybrid/bucket_buffers.h",
                 "device/neuron_session.cpp", "device/neuron_session.h", "cpuopt/parallel_stft.h",
                 "segmentation/smart.h"):
        p = SRC / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, p)
    change("device/neuron_session.h", "// Static-shape DLA.", """struct RunTiming {
    double bind_input_ms{}, bind_output_ms{}, call_ms{}, enqueue_ms{}, wait_ms{};
    bool async{};
};

// Static-shape DLA.""")
    change("device/neuron_session.h", "const std::vector<Buffer>& out);",
           "const std::vector<Buffer>& out, RunTiming* timing=nullptr, bool async=false);")
    change("device/neuron_session.cpp", "#include <chrono>", """#include <chrono>
#include <mutex>
#include <condition_variable>""")
    change("device/neuron_session.cpp", """void NeuronSession::run(const std::vector<Buffer>& in, const std::vector<Buffer>& out) {
    p_->in.bind(in, "input");
    p_->out.bind(out, "output");
    check(p_->api.run(p_->runtime, {p_->in.io.data(), p_->out.io.data()}), "run DLA");
}""", """void NeuronSession::run(const std::vector<Buffer>& in, const std::vector<Buffer>& out,
                        RunTiming* timing, bool async) {
    auto t=timing?Clock::now():Clock::time_point{};
    p_->in.bind(in, "input");
    if(timing) { timing->bind_input_ms=ms(t); t=Clock::now(); }
    p_->out.bind(out, "output");
    if(timing) { timing->bind_output_ms=ms(t); t=Clock::now(); }
    if(!async) {
        check(p_->api.run(p_->runtime, {p_->in.io.data(), p_->out.io.data()}), "run DLA");
        if(timing) timing->call_ms=ms(t);
        return;
    }
    using Enqueue=decltype(&NeuronRuntimeV2_enqueue);
    static const auto enqueue=p_->api.lib.get<Enqueue>("NeuronRuntimeV2_enqueue");
    struct Completion { std::mutex mutex; std::condition_variable cv; bool done{}; int status{}; } c;
    uint64_t job=0;
    auto finish=[](uint64_t, void* opaque, int status) {
        auto& c=*static_cast<Completion*>(opaque);
        std::lock_guard lock(c.mutex);
        c.status=status; c.done=true; c.cv.notify_one();
    };
    if(timing) t=Clock::now();
    check(enqueue(p_->runtime,{p_->in.io.data(),p_->out.io.data(),finish,&c},&job), "enqueue DLA");
    if(timing) { timing->async=true; timing->enqueue_ms=ms(t); t=Clock::now(); }
    std::unique_lock lock(c.mutex);
    c.cv.wait(lock,[&]{return c.done;});
    if(timing) timing->wait_ms=ms(t);
    check(c.status,"complete DLA");
}""")
    change("hybrid/neuron_op.h", "double input_bind_ms{}, transfer_prep_ms{}, sync_ms{};",
           """double input_bind_ms{}, transfer_prep_ms{}, sync_ms{}, output_alloc_ms{};
    kokora::RunTiming stages;
    std::vector<std::vector<int64_t>> actual_inputs;
    std::vector<size_t> port_bytes;
    std::vector<int64_t> actual_output;""")
    change("hybrid/neuron_op.h", "bool timing{};", "bool timing{}, async{};")
    change("hybrid/neuron_op.h", """            auto y=ctx.GetOutput(0,output_shape);
            out[0]={y.GetTensorMutableRawData(),y.GetTensorSizeInBytes()};
            if(stats.timing) event.input_bind_ms=milliseconds(prep);""", """            if(stats.timing) event.input_bind_ms=milliseconds(prep);
            const auto alloc=stats.timing?Clock::now():Clock::time_point{};
            auto y=ctx.GetOutput(0,output_shape);
            out[0]={y.GetTensorMutableRawData(),y.GetTensorSizeInBytes()};
            if(stats.timing) {
                event.output_alloc_ms=milliseconds(alloc);
                for(size_t i=0;i<ctx.GetInputCount();++i)
                    event.actual_inputs.push_back(ctx.GetInput(i).GetTensorTypeAndShapeInfo().GetShape());
                for(auto b:in) event.port_bytes.push_back(b.bytes);
                event.actual_output=output_shape;
            }""")
    change("hybrid/neuron_op.h", "session->run(in,out);",
           "session->run(in,out,stats.timing?&event.stages:nullptr,stats.async);")
    change("cpuopt/parallel_stft.h", "#include <exception>", "#include <exception>\n#include <cstdlib>")
    change("cpuopt/parallel_stft.h", "const size_t chunks=std::min<size_t>(4,1+(frames-1)/256);",
           """const char* override_count=std::getenv("KLAB_STFT_CHUNKS");
            const size_t max_chunks=override_count?std::stoul(override_count):4;
            if(!max_chunks || max_chunks>8) throw std::invalid_argument("KLAB_STFT_CHUNKS must be 1..8");
            const size_t chunks=std::min(max_chunks,1+(frames-1)/256);""")
    change("hybrid/kokora.cc", '#include "neuron_op.h"', '#include "neuron_op.h"\n#include "lab_options.h"')
    change("hybrid/kokora.cc", """<<",\\"transfer_prep_ms\\":"<<e.transfer_prep_ms<<",\\"sync_ms\\":"<<e.sync_ms<<"}";""",
           r'''<<",\"transfer_prep_ms\":"<<e.transfer_prep_ms<<",\"sync_ms\":"<<e.sync_ms
                 <<",\"out_alloc_ms\":"<<e.output_alloc_ms<<",\"output_conversion_ms\":0"
                 <<",\"runtime_in_bind_ms\":"<<e.stages.bind_input_ms
                 <<",\"runtime_out_bind_ms\":"<<e.stages.bind_output_ms
                 <<",\"blocking_runtime_ms\":"<<e.stages.call_ms
                 <<",\"enqueue_ms\":"<<e.stages.enqueue_ms<<",\"callback_wait_ms\":"<<e.stages.wait_ms
                 <<",\"async\":"<<(e.stages.async?"true":"false")<<",\"input_shapes\":[";
        for(size_t j=0;j<e.actual_inputs.size();++j) {
            if(j) std::cout<<",";
            print_array(e.actual_inputs[j]);
        }
        std::cout<<"],\"input_port_bytes\":"; print_array(e.port_bytes);
        std::cout<<",\"output_shape\":"; print_array(e.actual_output);
        std::cout<<"}";''')
    change("hybrid/kokora.cc", """        if(!dir.empty() && dir.front()=='@') {""",
           """        const bool ipc=dir=="@-" && mode=="smart";
        if(ipc) { } else if(!dir.empty() && dir.front()=='@') {""")
    change("hybrid/kokora.cc", 'stats.timing=std::getenv("KOKORA_TIMING")!=nullptr;',
           'stats.timing=std::getenv("KOKORA_TIMING")!=nullptr;\n        stats.async=std::getenv("KLAB_ASYNC")!=nullptr;')
    change("hybrid/kokora.cc", 'if(export_path) opts.SetOptimizedModelFilePath(export_path);',
           """if(export_path) opts.SetOptimizedModelFilePath(export_path);
        lab_options(opts);
        std::unique_ptr<MappedFile> mapped;""")
    change("hybrid/kokora.cc", """        for(size_t job=0; job<jobs.size(); ++job) {
            const auto& [input,output]=jobs[job];""",
           """        for(size_t job=0; ipc || job<jobs.size(); ++job) {
            std::pair<std::string,std::string> request;
            if(ipc) {
                std::string line;
                if(!std::getline(std::cin,line)) break;
                auto tab=line.find('\\t');
                if(tab==std::string::npos) throw std::invalid_argument("IPC request must be INPUT<TAB>OUTPUT");
                request={line.substr(0,tab),line.substr(tab+1)};
            } else request=jobs[job];
            const auto& [input,output]=request;""")
    change("hybrid/kokora.cc", "session=std::make_unique<Ort::Session>(env,model_path,opts);",
           r'''double map_ms=0;
                if(std::getenv("KLAB_MMAP_ORT")) {
                    if(!optimized) throw std::invalid_argument("KLAB_MMAP_ORT needs optimized ORT input");
                    const auto map_start=Clock::now();
                    mapped=std::make_unique<MappedFile>(model_path);
                    map_ms=milliseconds(map_start);
                    opts.AddConfigEntry("session.load_model_format","ORT");
                    opts.AddConfigEntry("session.use_ort_model_bytes_directly","1");
                    opts.AddConfigEntry("session.use_ort_model_bytes_for_initializers","1");
                    session=std::make_unique<Ort::Session>(env,mapped->data,mapped->size,opts);
                } else {
                    session=std::make_unique<Ort::Session>(env,model_path,opts);
                }''')
    change("hybrid/kokora.cc", r'''<<",\"main_to_session_ms\":"<<milliseconds(main_start);''',
           r'''<<",\"main_to_session_ms\":"<<milliseconds(main_start)<<",\"map_ms\":"<<map_ms;''')
    clang=Path(os.environ["LOCALAPPDATA"])/"Android/Sdk/ndk/28.1.13356709/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
    sdk=Path("D:/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/mt6897/include")
    ort=ROOT / "hybrid/build"
    cmd=[str(clang),"--target=aarch64-linux-android29","-O2","-std=c++17","-static-libstdc++",
         f"-I{HERE}",f"-I{ort/'headers'}",f"-I{SRC/'device'}",f"-I{sdk}",
         str(SRC/"hybrid/kokora.cc"),str(SRC/"device/neuron_session.cpp"),
         f"-L{ort/'jni/arm64-v8a'}","-lonnxruntime","-ldl","-o",str(BUILD/"lab")]
    (BUILD/"compile-command.json").write_text(json.dumps(cmd,indent=2)+"\n")
    result=subprocess.run(cmd,capture_output=True,text=True)
    (BUILD/"compile.log").write_text(result.stdout+result.stderr)
    if result.returncode: raise SystemExit(result.stdout+result.stderr)

if __name__ == "__main__":
    main()
