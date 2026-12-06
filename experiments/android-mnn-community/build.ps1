param(
    [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709"
)
$ErrorActionPreference = 'Stop'
$out = Join-Path $PSScriptRoot 'build'
$tag = '3.6.2'
$archive = "mnn_${tag}_android_armv7_armv8_cpu_opencl_vulkan"
$zip = Join-Path $out "$archive.zip"
$sdk = Join-Path $out 'sdk'
$include = Join-Path $out 'include'
$lib = Join-Path $sdk "$archive/arm64-v8a"
New-Item -ItemType Directory -Force $out | Out-Null
if (!(Test-Path -LiteralPath $zip)) {
    curl.exe --fail --location --silent --show-error --retry 1 -o "$zip.part" "https://github.com/alibaba/MNN/releases/download/$tag/$archive.zip"
    if ($LASTEXITCODE) { throw 'Android MNN download failed' }
    Move-Item -LiteralPath "$zip.part" -Destination $zip
}
if (!(Test-Path -LiteralPath "$lib/libMNN.so")) {
    Expand-Archive -LiteralPath $zip -DestinationPath $sdk -Force
}
if (!(Test-Path -LiteralPath "$include/MNN/expr/Module.hpp")) {
    $tree = Invoke-RestMethod "https://api.github.com/repos/alibaba/MNN/git/trees/${tag}?recursive=1"
    $headers = $tree.tree | Where-Object { $_.type -eq 'blob' -and $_.path.StartsWith('include/MNN/') }
    foreach ($header in $headers) {
        $dst = Join-Path $out $header.path
        New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force | Out-Null
        Invoke-WebRequest -Uri "https://raw.githubusercontent.com/alibaba/MNN/$tag/$($header.path)" -OutFile $dst
    }
}
$cc = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
& $cc --target=aarch64-linux-android29 -O2 -std=c++17 "-I$include" "$PSScriptRoot/mnn_kokoro.cc" `
    "-L$lib" -lMNN_Express -lMNN -o "$out/mnn_kokoro"
if ($LASTEXITCODE) { throw 'MNN Android runner build failed' }
