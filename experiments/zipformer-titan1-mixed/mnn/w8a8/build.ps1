param([string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
      [string]$MnnConvert='/home/local/kokoro-backends/.venv/bin/mnnconvert',
      [switch]$ReuseEncoder)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../../..").Path
$prior="$root/experiments/zipformer-titan1-alt/mnn"
$sdkroot="$root/experiments/android-mnn-community/build"
$sdk="$sdkroot/sdk/mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a"
$out="$PSScriptRoot/build"
$pkg="$PSScriptRoot/package"
New-Item -ItemType Directory -Force "$out","$pkg/model","$pkg/lib" | Out-Null

# Serialize native W8 weights without changing the graph's public ports.
function WslPath([string]$p) {
    $result=(wsl -d Ubuntu-22.04 -- wslpath -u $p.Replace('\','/')).Trim()
    if ($LASTEXITCODE -ne 0 -or !$result.StartsWith('/mnt/')) { throw "Cannot map $p to WSL." }
    return $result
}
$onnx="$root/models/zipformer-small-bilingual-zh-en-2023-02-16/encoder-epoch-99-avg-1.onnx"
$target="$pkg/model/encoder.mnn"
if (!$ReuseEncoder) {
    wsl -d Ubuntu-22.04 -- $MnnConvert -f ONNX --modelFile (WslPath $onnx) --MNNModel (WslPath $target) --bizCode mnn --batch 1 --optimizeLevel 1 --weightQuantBits 8 --weightQuantBlock 64 *> "$out/convert.log"
    if ($LASTEXITCODE -ne 0) { throw "Encoder conversion failed: $out/convert.log" }
}
if (!(Test-Path -LiteralPath $target)) { throw "Missing W8 encoder: $target" }

# Reuse the original feature, decoder, and state ABI checks.
$script:source=(Get-Content "$prior/recognize.cc" -Raw).Replace([string][char]13,"")
function Swap([string]$old,[string]$replacement) {
    if ([regex]::Matches($script:source,[regex]::Escape($old)).Count -ne 1) {
        throw "Baseline runner anchor missing or ambiguous: $old"
    }
    $script:source=$script:source.Replace($old,$replacement)
}
Swap '#include <vector>' (@('#include <vector>','#include <cstdlib>','#include <string_view>') -join [char]10)
Swap 'runtime_(create_runtime(threads)),' (@('runtime_(create_runtime(threads,false)),','        encoder_runtime_(create_runtime(threads,true)),') -join [char]10)
Swap 'dir+"/encoder.mnn",runtime_),' 'dir+"/encoder.mnn",encoder_runtime_),'
Swap 'create_runtime(int threads) -> std::shared_ptr<Executor::RuntimeManager>' 'create_runtime(int threads,bool encoder) -> std::shared_ptr<Executor::RuntimeManager>'
Swap 'bac.precision=MNN::BackendConfig::Precision_High;' @'
bac.precision=MNN::BackendConfig::Precision_High;
        if (encoder) {
            const char* value=std::getenv("KOKORA_ENCODER_MEMORY");
            const std::string_view mode=value?value:"normal";
            if (mode=="low") bac.memory=MNN::BackendConfig::Memory_Low;
            else if (mode=="normal") bac.memory=MNN::BackendConfig::Memory_Normal;
            else throw std::runtime_error("KOKORA_ENCODER_MEMORY must be normal or low");
            std::fprintf(stderr,"encoder_memory=%s precision=high; decoder/joiner memory=normal precision=high\n",
                         mode=="low"?"low":"normal");
        }
'@
Swap 'std::shared_ptr<Executor::RuntimeManager> runtime_;' 'std::shared_ptr<Executor::RuntimeManager> runtime_,encoder_runtime_;'
$cc="$out/recognize.cc"
[IO.File]::WriteAllText($cc,$script:source)

$kf="$prior/build/kaldi-native-fbank-1.23.1"
$fft="$prior/build/kissfft-febd4caeed32e33ad8b2e0bb5ea77542c40f18ec"
$fbank=@('feature-fbank','feature-functions','feature-mfcc','feature-raw-audio-samples','feature-window','kaldi-math','mel-computations','online-feature','rfft','whisper-feature') | ForEach-Object {"$kf/kaldi-native-fbank/csrc/$_.cc"}
$llvm="$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin"
& "$llvm/clang++.exe" --target=aarch64-linux-android29 -O3 -std=c++17 -ffunction-sections -fdata-sections '-Wl,--gc-sections' '-Wl,-s' "-I$sdkroot/include" "-I$prior/build" "-I$kf" "-I$fft" $cc @fbank "$prior/build/kiss_fft.o" "$prior/build/kiss_fftr.o" "-L$sdk" -lMNN_Express -lMNN -llog -o "$pkg/recognize" *> "$out/android-build.log"
if ($LASTEXITCODE -ne 0) { throw "Android link failed: $out/android-build.log" }
Copy-Item -LiteralPath "$prior/package/model/decoder.mnn","$prior/package/model/joiner.mnn","$prior/package/model/tokens.txt" -Destination "$pkg/model"
Copy-Item "$prior/package/lib/*" "$pkg/lib"
& "$llvm/llvm-readelf.exe" -d "$pkg/recognize" | Select-String NEEDED | Tee-Object -Append "$out/android-build.log"
