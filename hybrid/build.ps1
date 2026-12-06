param(
  [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
  [string]$Sdk = "D:/np7/neuropilot-sdk-basic-7.0.8-build20240807",
  [string]$OrtAar,
  [string]$Out = "$PSScriptRoot/build"
)
$ErrorActionPreference="Stop"
$repo=(Resolve-Path "$PSScriptRoot/..").Path
if (!$OrtAar) {
  $OrtAar=(Get-ChildItem -Recurse "$HOME/.gradle/caches/modules-2/files-2.1/com.microsoft.onnxruntime/onnxruntime-android/1.24.3" -Filter "*.aar" | Select-Object -First 1).FullName
}
if (!$OrtAar) {throw "Pass -OrtAar for the official onnxruntime-android-1.24.3.aar"}
New-Item -ItemType Directory -Force $out | Out-Null
tar xf $OrtAar -C $out headers jni/arm64-v8a/libonnxruntime.so
if($LASTEXITCODE){throw "AAR extraction failed"}
& "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" --target=aarch64-linux-android29 -O2 -std=c++17 -static-libstdc++ "-I$out/headers" "-I$repo/device" "-I$Sdk/neuron_sdk/mt6897/include" "$PSScriptRoot/kokora.cc" "$repo/device/neuron_session.cpp" "-L$out/jni/arm64-v8a" -lonnxruntime -ldl -o "$out/kokora"
if($LASTEXITCODE){throw "Android build failed"}
