param([string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709")
$ErrorActionPreference = 'Stop'
$out = Join-Path $PSScriptRoot 'runtime'
$tag = 'v2.0.3'
$archive = Join-Path $out "sherpa-onnx-$tag-android.tar.bz2"
$assets = "https://github.com/k2-fsa/sherpa-onnx/releases/download/$tag"
New-Item -ItemType Directory -Force $out | Out-Null

function Get-ReleaseFile([string]$Url, [string]$Path) {
    if (Test-Path -LiteralPath $Path) { return }
    curl.exe -fsSL --retry 2 -o "$Path.part" $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    Move-Item -LiteralPath "$Path.part" -Destination $Path
}
Get-ReleaseFile "$assets/sherpa-onnx-$tag-android.tar.bz2" $archive
Get-ReleaseFile "https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/$tag/sherpa-onnx/c-api/c-api.h" (Join-Path $out 'c-api.h')
$lib = Join-Path $out 'jniLibs/arm64-v8a'
if (!(Test-Path "$lib/libsherpa-onnx-c-api.so") -or !(Test-Path "$lib/libonnxruntime.so")) {
    tar.exe -xf $archive -C $out jniLibs/arm64-v8a/libsherpa-onnx-c-api.so jniLibs/arm64-v8a/libonnxruntime.so
    if ($LASTEXITCODE -ne 0) { throw 'Android library extraction failed' }
}
$bin = Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/bin'
& "$bin/clang++.exe" --target=aarch64-linux-android29 -std=c++17 -O2 -g0 -static-libstdc++ -Wall -Wextra -Werror "-I$out" "$PSScriptRoot/bench.cc" "-L$lib" -lsherpa-onnx-c-api -lonnxruntime -o "$out/zipformer_bench"
if ($LASTEXITCODE -ne 0) { throw 'Android bench build failed' }
