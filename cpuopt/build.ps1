param([string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
      [string]$Sdk='D:/np7/neuropilot-sdk-basic-7.0.8-build20240807')
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/..").Path
$out="$PSScriptRoot/build"
New-Item -Type Directory -Force "$out/parallel" | Out-Null
$cc="$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
& $cc --target=aarch64-linux-android29 -O2 -std=c++17 -static-libstdc++ "-I$out" "-I$PSScriptRoot" "-I$root/hybrid/build/headers" "-I$root/hybrid" "-I$root/device" "-I$Sdk/neuron_sdk/mt6897/include" "$root/hybrid/kokora.cc" "$root/device/neuron_session.cpp" "-L$root/hybrid/build/jni/arm64-v8a" -lonnxruntime -ldl -o "$out/parallel/kokora"
if ($LASTEXITCODE) { throw "build failed" }

& $cc --target=aarch64-linux-android29 -O2 -std=c++17 -static-libstdc++ "-I$root/hybrid/build/headers" "$PSScriptRoot/check_cut.cc" "-L$root/hybrid/build/jni/arm64-v8a" -lonnxruntime -o "$out/check_cut"
if ($LASTEXITCODE) { throw "cut test build failed" }
