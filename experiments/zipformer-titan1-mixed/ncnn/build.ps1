param([string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709", [switch]$Conv130)
$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$experiments = Split-Path (Split-Path $d)
$baseline = "$experiments/zipformer-titan1-alt/ncnn/runtime"
$build = "$baseline/build-android"
$python = "$(Split-Path $experiments)/.venv/Scripts/python.exe"
$llvm = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin"
$libs = "$build/lib"
$variant = @()
$defines = @()
$suffix = ''
if ($Conv130) {
    $variant = @('--conv130')
    $defines = @('-DZIPFORMER_ONLY_CONV130=1')
    $suffix = '-conv130'
}
$package = "$d/package$suffix"
& $python -B -X utf8 "$d/prepare.py" @variant
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare model and runner' }
& $python -B -X utf8 "$d/test_candidate.py" @variant
if ($LASTEXITCODE -ne 0) { throw 'Model precision/ABI check failed' }

$paths = @("$baseline/sherpa-ncnn-2.1.15", "$build/_deps/ncnn-src/src", "$build/_deps/ncnn-build/src")
$includes = $paths | ForEach-Object { "-I$_" }
$archives = 'libsherpa-ncnn-core.a', 'libkaldi-native-fbank-core.a', 'libkissfft-float.a',
    'libsherpa-ncnn-kaldifst-core.a', 'libncnn.a', 'libsherpa-ncnn-fstfar.a', 'libsherpa-ncnn-fst.a'
$archives = $archives | ForEach-Object { "$libs/$_" }
& "$llvm/clang++.exe" --target=aarch64-linux-android29 -std=c++17 -O3 -DNDEBUG -fPIE -fno-rtti `
    -fdata-sections -ffunction-sections -static-libstdc++ -fopenmp -static-openmp '-Wl,--gc-sections' `
    @includes @defines "$d/recognize.generated.cc" @archives -landroid -llog -ljnigraphics -latomic -lm -pthread `
    -o "$d/recognize$suffix.unstripped"
if ($LASTEXITCODE -ne 0) { throw 'Android compilation failed' }
& "$llvm/llvm-strip.exe" --strip-unneeded -o "$package/recognize" "$d/recognize$suffix.unstripped"
if ($LASTEXITCODE -ne 0) { throw 'Android strip failed' }
& "$llvm/llvm-readelf.exe" -h -d "$package/recognize" | Set-Content -Encoding UTF8 "$d/recognize$suffix-elf.txt"
if ($LASTEXITCODE -ne 0) { throw 'ELF inspection failed' }
$total = (Get-ChildItem -LiteralPath $package -File -Recurse | Measure-Object Length -Sum).Sum
Write-Output "Ready: $package ($total bytes)"
