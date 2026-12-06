param(
  [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
  [string]$Sdk = "D:/np7/neuropilot-sdk-basic-7.0.8-build20240807"
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$headers = "$root/hybrid/build/headers"
$lib = "$root/hybrid/build/jni/arm64-v8a"
$compiler = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
$py = "$root/.venv/Scripts/python.exe"
& $py -B "$PSScriptRoot/prepare.py"
if($LASTEXITCODE) { throw "prepare.py failed" }
$out = "$PSScriptRoot/build"
$flags = @("--target=aarch64-linux-android29","-O2","-std=c++17","-fno-fast-math","-static-libstdc++",
   "-I$PSScriptRoot","-I$out","-I$headers","-I$root/device","-I$root/hybrid","-I$root/cpuopt",
   "-I$Sdk/neuron_sdk/mt6897/include","$PSScriptRoot/stream_main.cc","$root/device/neuron_session.cpp",
   "-L$lib","-lonnxruntime","-ldl","-pthread","-o","$out/p11-stream")
@{command=$compiler; args=$flags} | ConvertTo-Json | Set-Content -Encoding utf8 "$out/build-command.json"
& $compiler @flags
if($LASTEXITCODE) { throw "P11 cross compile failed" }
