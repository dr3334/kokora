param(
    [string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
    [string]$Sdk="D:/np7/neuropilot-sdk-basic-7.0.8-build20240807",
    [string]$OutDir="$PSScriptRoot/build",
    [string]$Python="$PSScriptRoot/../../../.venv/Scripts/python.exe",
    [switch]$Capture,
    [switch]$Linear,
    [switch]$Lookahead
)
$ErrorActionPreference="Stop"
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$p12="$root/experiments/p12"
& $Python -B "$p12/prepare.py"
if ($LASTEXITCODE) { throw "P12 headers" }
$out=$OutDir
$flags=@()
if ($Capture) { $flags += "-DZH11_CAPTURE" }
if ($Linear) { $flags += "-DZH11_LINEAR" }
if ($Lookahead) { $flags += "-DZH11_LOOKAHEAD" }
New-Item -ItemType Directory -Force "$out" | Out-Null
& "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" `
    --target=aarch64-linux-android29 -O2 -std=c++17 -fno-fast-math -static-libstdc++ @flags `
    "-I$p12/build" "-I$root/hybrid/build/headers" "-I$root/device" "-I$root/hybrid" "-I$root/cpuopt" `
    "-I$root/experiments/p6-p11" "-I$Sdk/neuron_sdk/mt6897/include" `
    "$PSScriptRoot/stream.cc" "$root/device/neuron_session.cpp" `
    "-L$root/hybrid/build/jni/arm64-v8a" -lonnxruntime -ldl -pthread -o "$out/stream"
if ($LASTEXITCODE) { throw "cross compilation failed" }
