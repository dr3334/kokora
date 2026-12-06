param(
  [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
  [string]$Sdk = "D:/np7/neuropilot-sdk-basic-7.0.8-build20240807"
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$compiler = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
$out = "$PSScriptRoot/build"
New-Item -ItemType Directory -Path $out -Force | Out-Null
$flags = @("--target=aarch64-linux-android29","-O2","-std=c++17","-fno-fast-math","-static-libstdc++",
   "-I$root/experiments/p12/build","-I$root/hybrid/build/headers","-I$root/device","-I$root/hybrid",
   "-I$root/cpuopt","-I$root/experiments/p6-p11","-I$Sdk/neuron_sdk/mt6897/include",
   "$PSScriptRoot/p13_worker.cc","$root/device/neuron_session.cpp",
   "-L$root/hybrid/build/jni/arm64-v8a","-lonnxruntime","-ldl","-pthread","-o","$out/p13-worker")
@{command=$compiler; args=$flags} | ConvertTo-Json | Set-Content -Encoding utf8 "$out/build-command.json"
& $compiler @flags 2>&1 | Tee-Object -FilePath "$out/compile.log"
if ($LASTEXITCODE) { throw "P13 native worker cross compile failed" }
