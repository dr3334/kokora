param(
    [string]$Sdk = "$env:LOCALAPPDATA/Android/Sdk",
    [string]$NdkVersion = '28.1.13356709',
    [string]$CmakeVersion = '3.31.6',
    [int]$Jobs = 10
)

$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot.Replace('\','/')
$runtime = "$d/runtime"
$package = "$d/package"
$src = "$runtime/sherpa-ncnn-2.1.15"
$out = "$runtime/build-android"
$bin = "$Sdk/cmake/$CmakeVersion/bin"
$ndk = "$Sdk/ndk/$NdkVersion"
$llvm = "$ndk/toolchains/llvm/prebuilt/windows-x86_64/bin"
$env:Path = "$bin;C:\Program Files\Git\usr\bin;" + $env:Path
New-Item -ItemType Directory -Force $runtime,"$package/model" | Out-Null

function Get-SourceFile([string]$Url,[string]$Dest) {
    if (Test-Path -LiteralPath $Dest) { return }
    curl.exe -fLsS --retry 2 -o "$Dest.part" $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    Move-Item -LiteralPath "$Dest.part" -Destination $Dest
}

$modelId = 'csukuangfj/sherpa-ncnn-streaming-zipformer-small-bilingual-zh-en-2023-02-16'
$revision = '5fb2fb06fe78a776dbda78226c42d435359064f7'
$source = "https://huggingface.co/$modelId/resolve/$revision"
$files = @('tokens.txt')
foreach ($part in 'encoder','decoder','joiner') {
    foreach ($ext in 'param','bin') { $files += "${part}_jit_trace-pnnx.ncnn.$ext" }
}
foreach ($file in $files) { Get-SourceFile "$source/$file" "$package/model/$file" }
Get-SourceFile "$source/export-for-ncnn-bilingual-small.sh" "$runtime/export-for-ncnn-bilingual-small.sh"
$archive = "$runtime/sherpa-ncnn-v2.1.15-source.tar.gz"
Get-SourceFile 'https://github.com/k2-fsa/sherpa-ncnn/archive/refs/tags/v2.1.15.tar.gz' $archive
if (!(Test-Path "$src/sherpa-ncnn/csrc/recognizer.h")) {
    $top = 'sherpa-ncnn-2.1.15'
    tar.exe -xf $archive -C $runtime "$top/CMakeLists.txt" "$top/LICENSE" "$top/cmake" "$top/sherpa-ncnn"
    if ($LASTEXITCODE -ne 0) { throw 'Source extraction failed' }
}

$configure = @('-S',$src,'-B',$out,'-G','Ninja',"-DCMAKE_MAKE_PROGRAM=$bin/ninja.exe",
    "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake",
    '-DANDROID_ABI=arm64-v8a','-DANDROID_PLATFORM=android-29','-DANDROID_STL=c++_static',
    '-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=OFF',
    '-DSHERPA_NCNN_ENABLE_BINARY=OFF','-DSHERPA_NCNN_ENABLE_C_API=ON',
    '-DSHERPA_NCNN_ENABLE_PORTAUDIO=OFF','-DSHERPA_NCNN_ENABLE_PYTHON=OFF',
    '-DSHERPA_NCNN_ENABLE_JNI=OFF','-DSHERPA_NCNN_ENABLE_GENERATE_INT8_SCALE_TABLE=OFF',
    '-DNCNN_VULKAN=OFF','-DNCNN_OPENMP=ON',
    "-DCMAKE_PROJECT_sherpa-ncnn_INCLUDE=$d/recognize.cmake","-DNCNN_BENCH_SOURCE=$d/recognize.cc")
& "$bin/cmake.exe" @configure *> "$runtime/configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$runtime/configure.log" -Tail 50; throw 'Configure failed' }
Write-Output 'Configure passed. Building the standalone arm64-v8a runner.'
& "$bin/cmake.exe" --build $out --target recognize --parallel $Jobs *> "$runtime/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$runtime/build.log" -Tail 50; throw 'Build failed' }

& "$llvm/llvm-strip.exe" --strip-unneeded -o "$package/recognize" "$out/bin/recognize"
if ($LASTEXITCODE -ne 0) { throw 'Strip failed' }
& "$llvm/llvm-readelf.exe" -h -d "$package/recognize" | Set-Content -Encoding UTF8 "$runtime/recognize-elf.txt"
if ($LASTEXITCODE -ne 0) { throw 'ELF inspection failed' }
$total = (Get-ChildItem -LiteralPath $package -File -Recurse | Measure-Object Length -Sum).Sum
Write-Output "Ready: $package ($total bytes)"
