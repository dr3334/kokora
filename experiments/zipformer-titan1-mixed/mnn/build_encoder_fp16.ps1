param([string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709")
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$prior="$root/experiments/zipformer-titan1-alt/mnn"
$mnn="$root/experiments/android-mnn-community/build"
$source="$PSScriptRoot/build/recognize_encoder_fp16.cc"
$package="$PSScriptRoot/encoder-fp16/package"
$log="$PSScriptRoot/encoder-fp16/logs/build.log"
New-Item -ItemType Directory -Force "$package/model","$package/lib","$PSScriptRoot/encoder-fp16/logs","$PSScriptRoot/build"|Out-Null

# Generate a narrowly scoped runner from the original so PCM, chunking, greedy
# and the C++ validation of each state dtype can't diverge between variants.
$script:text=(Get-Content -Raw "$prior/recognize.cc").Replace("`r`n","`n")
function Swap([string]$old,[string]$new) {
    if ([regex]::Matches($script:text,[regex]::Escape($old)).Count -ne 1) {
        throw "Expected one baseline runner anchor: $old"
    }
    $script:text=$script:text.Replace($old,$new)
}
Swap '#include <vector>' "#include <vector>`n#include `"fp16_audit.hpp`""
Swap 'runtime_(create_runtime(threads)),' "runtime_(create_runtime(threads,false)),`n        encoder_runtime_(create_runtime(threads,true)),"
Swap 'dir+"/encoder.mnn",runtime_),' 'dir+"/encoder.mnn",encoder_runtime_),'
Swap 'create_runtime(int threads) -> std::shared_ptr<Executor::RuntimeManager>' 'create_runtime(int threads,bool low) -> std::shared_ptr<Executor::RuntimeManager>'
Swap 'bac.precision=MNN::BackendConfig::Precision_High;' @'
if (low && !(getauxval(AT_HWCAP)&HWCAP_ASIMDHP))
            throw std::runtime_error("Android AArch64 ASIMDHP unavailable; encoder Precision_Low refused");
        bac.precision=low?MNN::BackendConfig::Precision_Low:MNN::BackendConfig::Precision_High;
'@
Swap 'return rt;' @'
if (low) {
            std::fprintf(stderr,"mnn_encoder_precision: low; Android HWCAP_ASIMDHP=1; decoder/joiner high\n");
            if (encoder_audit_requested()) rt->setMode(MNN::Interpreter::Session_Debug);
        }
        return rt;
'@
Swap 'std::shared_ptr<Executor::RuntimeManager> runtime_;' @'
std::shared_ptr<Executor::RuntimeManager> runtime_,encoder_runtime_;
    bool audit_pending_=encoder_audit_requested();
    std::vector<VARP> run_encoder() {
        EncoderFp16Audit audit(audit_pending_);
        audit_pending_=false;
        auto out=encoder_.execute();
        audit.require_evidence();
        return out;
    }
'@
Swap 'auto ys=encoder_.execute();' 'auto ys=run_encoder();'
[System.IO.File]::WriteAllText($source,$script:text)

$kf="$prior/build/kaldi-native-fbank-1.23.1"
$fft="$prior/build/kissfft-febd4caeed32e33ad8b2e0bb5ea77542c40f18ec"
$objects=@("$prior/build/kiss_fft.o","$prior/build/kiss_fftr.o")
$fbank=@('feature-fbank','feature-functions','feature-mfcc','feature-raw-audio-samples','feature-window','kaldi-math','mel-computations','online-feature','rfft','whisper-feature') | ForEach-Object {"$kf/kaldi-native-fbank/csrc/$_.cc"}
$sdk="$mnn/sdk/mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a"
$llvm="$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin"
& "$llvm/clang++.exe" --target=aarch64-linux-android29 -O3 -std=c++17 -ffunction-sections -fdata-sections '-Wl,--gc-sections' '-Wl,-s' "-I$mnn/include" "-I$prior/build" "-I$PSScriptRoot" "-I$kf" "-I$fft" $source @fbank @objects "-L$sdk" -lMNN_Express -lMNN -llog -o "$package/recognize" *> $log
if ($LASTEXITCODE -ne 0) { Get-Content $log; throw 'Android encoder-FP16 runner build failed' }
Copy-Item "$PSScriptRoot/half-weights/package/model/*" "$package/model"
Copy-Item "$prior/package/lib/*" "$package/lib"
& "$llvm/llvm-readelf.exe" -d "$package/recognize" | Select-String NEEDED | Tee-Object -Append $log
