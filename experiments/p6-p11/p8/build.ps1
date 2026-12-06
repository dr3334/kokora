$ErrorActionPreference="Stop"
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$stage=Join-Path $PSScriptRoot 'stage'
New-Item -ItemType Directory -Force $stage | Out-Null
$src=Get-Content -Raw "$root/hybrid/kokora.cc"
$needle="domain.Add(&half4);"
$declaration=' NeuronOp integer4(stats,4,false,models); integer4.name="NeuronRun4Int8"; integer4.type=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8; domain.Add(&integer4);'
$end='        return 0;'
$cpp=@"
        auto kb=[](const char* path, const std::string& key) -> long {
            std::ifstream f(path);
            for(std::string line;std::getline(f,line);) {
                if(line.rfind(key,0)==0) return std::stol(line.substr(key.size()));
            }
            return -1;
        };
        auto to_json=[](long v){return v >= 0 ? std::to_string(v) : "null";};
        std::cout<<"{\"memory\":{\"pss_kib\":"<<to_json(kb("/proc/self/smaps_rollup","Pss:"))
                 <<",\"vmhwm_kib\":"<<to_json(kb("/proc/self/status","VmHWM:"))
                 <<",\"rss_kib\":"<<to_json(kb("/proc/self/status","VmRSS:"))<<"}}"<<std::endl;
        return 0;
"@
if (!$src.Contains($needle) -or ([regex]::Matches($src,[regex]::Escape($end))).Count -ne 1) {throw 'Source anchor changed'}
$src.Replace($needle,$needle+$declaration).Replace($end,$cpp) | Set-Content -LiteralPath "$stage/p8_runner.cc" -Encoding utf8
$ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709"
$sdk="D:/np7/neuropilot-sdk-basic-7.0.8-build20240807"
& "$ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" --target=aarch64-linux-android29 -O2 -std=c++17 -static-libstdc++ "-I$root/hybrid/build/headers" "-I$root/hybrid" "-I$root/device" "$stage/p8_runner.cc" "$root/device/neuron_session.cpp" "-I$sdk/neuron_sdk/mt6897/include" "-L$root/hybrid/build/jni/arm64-v8a" -lonnxruntime -ldl -o "$stage/p8_runner"
if ($LASTEXITCODE){throw "NDK build returned $LASTEXITCODE"}
