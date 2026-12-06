param(
    [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
    [string]$Sdk = 'D:/np7/neuropilot-sdk-basic-7.0.8-build20240807'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$out = "$PSScriptRoot/runtime"
$previous = "$repo/experiments/zipformer-titan1-cpu/runtime/jniLibs/arm64-v8a"
New-Item -ItemType Directory -Force $out | Out-Null
$archive = "$out/onnxruntime-android-1.28.2.zip"
if (!(Test-Path -LiteralPath "$out/headers/onnxruntime_cxx_api.h")) {
    if (!(Test-Path -LiteralPath $archive)) {
        curl.exe -fsSL --retry 2 'https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.28.2/onnxruntime-android-1.28.2.zip' -o "$archive.part"
        if ($LASTEXITCODE) { throw 'Could not download the pinned ORT headers' }
        Move-Item -LiteralPath "$archive.part" -Destination $archive
    }
    tar.exe -xf $archive -C $out headers
    if ($LASTEXITCODE) { throw 'Could not extract ORT headers' }
}
$cc = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
$common = @('--target=aarch64-linux-android29', '-std=c++17', '-O2', '-g0', '-static-libstdc++', "-I$out/headers", '-Wall', '-Wextra', '-Werror')
& $cc @common "$PSScriptRoot/encoder_check.cc" "-L$previous" -lonnxruntime -o "$out/encoder_check"
if ($LASTEXITCODE) { throw 'Could not build encoder_check' }
& $cc @common -shared -fPIC -fvisibility=hidden "-Wl,--version-script=$PSScriptRoot/ort_bridge.map" "-I$repo/device" "-I$Sdk/neuron_sdk/mt6897/include" "$PSScriptRoot/ort_bridge.cc" "$repo/device/neuron_session.cpp" -ldl -o "$out/libzipneuron.so"
if ($LASTEXITCODE) { throw 'Could not build experimental ORT bridge' }
