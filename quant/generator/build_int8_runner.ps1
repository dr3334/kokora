$ErrorActionPreference="Stop"
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$src=Get-Content -Raw "$root/hybrid/kokora.cc"
$needle="domain.Add(&half4);"
if (-not $src.Contains($needle)) {throw "No supported ORT registration point"}
$src=$src.Replace($needle,$needle+' NeuronOp integer4(stats,4); integer4.name="NeuronRun4Int8"; integer4.type=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8; domain.Add(&integer4);')
$out="$PSScriptRoot/phone";Set-Content -Encoding utf8 "$out/kokora_i8.cc" $src
$ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709"
$sdk="D:/np7/neuropilot-sdk-basic-7.0.8-build20240807"
& "$ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" --target=aarch64-linux-android29 -O2 -std=c++17 -static-libstdc++ "-I$root/hybrid/build/headers" "-I$root/hybrid" "-I$root/device" "-I$sdk/neuron_sdk/mt6897/include" "$out/kokora_i8.cc" "$root/device/neuron_session.cpp" "-L$root/hybrid/build/jni/arm64-v8a" -lonnxruntime -ldl -o "$out/kokora_i8"
if($LASTEXITCODE){throw "NDK build failed"}
