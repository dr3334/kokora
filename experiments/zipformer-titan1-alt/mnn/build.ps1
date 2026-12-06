param([string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709")
$ErrorActionPreference = 'Stop'
$out = Join-Path $PSScriptRoot 'build'
$pack = Join-Path $PSScriptRoot 'package'
$mnn = Join-Path $PSScriptRoot '../../android-mnn-community/build'
$lib = Join-Path $mnn 'sdk/mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a'
$include = Join-Path $mnn 'include'
New-Item -ItemType Directory -Force "$pack/lib","$out" | Out-Null
if (!(Test-Path -LiteralPath "$include/MNN/expr/Module.hpp") -or !(Test-Path -LiteralPath "$lib/libMNN.so")) {
    throw "Build existing android-mnn-community pinned MNN 3.6.2 SDK first"
}

function Use-Source([string]$DirName,[string]$Url) {
    $arc="$out/$DirName.tar.gz"
    if (!(Test-Path -LiteralPath $arc)) {
        curl.exe -fsSL --retry 1 $Url -o "$arc.part"
        if ($LASTEXITCODE) { throw "Could not download $Url" }
        Move-Item -LiteralPath "$arc.part" -Destination $arc
    }
    if (!(Test-Path -LiteralPath "$out/$DirName")) {
        tar.exe -xf $arc -C $out
        if ($LASTEXITCODE) { throw "Could not extract $arc" }
    }
    return "$out/$DirName"
}
$kf = Use-Source 'kaldi-native-fbank-1.23.1' 'https://codeload.github.com/csukuangfj/kaldi-native-fbank/tar.gz/refs/tags/v1.23.1'
$rev = 'febd4caeed32e33ad8b2e0bb5ea77542c40f18ec'
$fft = Use-Source "kissfft-$rev" "https://codeload.github.com/mborgerding/kissfft/tar.gz/$rev"
$root = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
& "$root/.venv/Scripts/python.exe" -X utf8 "$PSScriptRoot/gen_ports.py"
if ($LASTEXITCODE) { throw 'Could not bind stable port ABI' }
$llvm = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin"
$target = '--target=aarch64-linux-android29'
$objects = @()
foreach ($s in 'kiss_fft','kiss_fftr') {
    $obj="$out/$s.o"
    & "$llvm/clang.exe" $target -O3 -ffunction-sections -fdata-sections -c "$fft/$s.c" -o $obj
    if ($LASTEXITCODE) { throw "$s build failed" }
    $objects += $obj
}
$sources = @('feature-fbank','feature-functions','feature-mfcc','feature-raw-audio-samples','feature-window','kaldi-math','mel-computations','online-feature','rfft','whisper-feature') |
    ForEach-Object { "$kf/kaldi-native-fbank/csrc/$_.cc" }
& "$llvm/clang++.exe" $target -O3 -std=c++17 -ffunction-sections -fdata-sections '-Wl,--gc-sections' '-Wl,-s' "-I$include" "-I$out" "-I$kf" "-I$fft" "$PSScriptRoot/recognize.cc" @sources @objects "-L$lib" -lMNN_Express -lMNN -llog -o "$pack/recognize"
if ($LASTEXITCODE) { throw 'Android recognize build failed' }
foreach ($so in 'libMNN.so','libMNN_Express.so','libc++_shared.so') {
    Copy-Item -LiteralPath "$lib/$so" -Destination "$pack/lib/$so"
}
& "$llvm/llvm-readelf.exe" -d "$pack/recognize" | Select-String NEEDED
