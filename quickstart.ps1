#requires -Version 7.0
param(
    [ValidateSet('Demo', 'Speak', 'Download')]
    [string]$Mode = 'Demo',
    [string]$NeuronSdk,
    [string]$Ndk,
    [string]$OrtAar,
    [string]$WslDistro = 'Ubuntu-22.04',
    [string]$Serial,
    [string]$Text = '请坐，我给你倒杯水。',
    [ValidateSet('zf_094', 'zm_010')]
    [string]$Voice = 'zf_094'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = $PSScriptRoot
$exp = Join-Path $repo 'experiments/kokoro-v1.1-zh'
$work = Join-Path $exp '.quickstart'
$latest = Join-Path $work 'latest-build.txt'
$exportEnv = Join-Path $work 'export/.venv'
$frontEnv = Join-Path $work 'frontend/.venv'
$exportPy = Join-Path $exportEnv 'Scripts/python.exe'
$frontPy = Join-Path $frontEnv 'Scripts/python.exe'

function Need([string]$Command) {
    if (-not (Get-Command $Command -ErrorAction SilentlyContinue)) {
        throw "未找到 $Command。先按 README 安装对应工具，并重新打开 PowerShell。"
    }
}

function Native([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program 失败（退出码 $LASTEXITCODE）。请查看上面的错误或最近一步的构建日志。"
    }
}

function WslPath([string]$PathToConvert) {
    $lines = @(Native 'wsl' @('-d', $WslDistro, '--exec', 'wslpath', '-a', '-u', $PathToConvert))
    $linux = ($lines | Where-Object { $_ -match '^/' } | Select-Object -Last 1)
    if (-not $linux) { throw "WSL 无法读取路径：$PathToConvert" }
    return $linux.Trim()
}

function DownloadModels {
    Need 'uv'
    Need 'curl.exe'
    if (-not (Test-Path -LiteralPath $exportPy -PathType Leaf)) {
        Native 'uv' @('venv', '--python', '3.11', $exportEnv)
    }
    Write-Host '[1/4] 从 ModelScope 下载固定版本的模型和音色（含转换所需的 v1.0 ONNX 图）'
    Native $exportPy @('-X', 'utf8', '-B', "$exp/source/fetch.py")
    Native $exportPy @('-X', 'utf8', '-B', "$exp/fixtures/fetch_voices.py")
    Native $exportPy @('-X', 'utf8', '-B', "$repo/tools/model_fetch.py")
}

Push-Location -LiteralPath $repo
try {
    if ($Mode -eq 'Download') {
        DownloadModels
        Write-Host "下载完成：$exp/source 和 $exp/fixtures/voices"
        return
    }

    Need 'adb'
    $adbArgs = if ($Serial) { @('-s', $Serial) } else { @() }
    $deviceState = [string](Native 'adb' ($adbArgs + @('get-state')))
    if ($deviceState.Trim() -ne 'device') { throw '请插上手机、开启 USB 调试，并确认手机已允许电脑连接。' }
    $identity = @(Native 'adb' ($adbArgs + @('shell', (
        'getprop ro.product.model; getprop ro.board.platform; getprop ro.product.cpu.abi; ' +
        'test -r /vendor/lib64/libneuron_runtime.7.so && echo NP7'
    ))))
    if (($identity -join ',') -ne 'Titan 1,mt6897,arm64-v8a,NP7') {
        throw "本入口只验证过 Titan 1／mt6897／arm64-v8a 且有 NP7 Runtime 的设备。实际：$($identity -join ', ')"
    }

    if ($Mode -eq 'Speak') {
        if (-not (Test-Path -LiteralPath $latest -PathType Leaf)) {
            throw '没找到已经编好的模型。先按 README 运行一次完整命令。'
        }
        $key = (Get-Content -LiteralPath $latest -Raw).Trim()
        if ($key -notmatch '^build-\d{8}-\d{6}-\d+$') {
            throw '最近一次构建记录无效，请重新运行完整命令。'
        }
        $build = Join-Path $work $key
    } else {
        Need 'wsl'
        Need 'tar.exe'
        if (-not $NeuronSdk) { throw '请用 -NeuronSdk 填已获授权的 NP7 SDK 解压根目录，里面应有 neuron_sdk 文件夹。' }
        $sdk = (Resolve-Path -LiteralPath $NeuronSdk).Path
        $hostDir = Join-Path $sdk 'neuron_sdk/host'
        if (-not (Test-Path -LiteralPath "$hostDir/bin/ncc-tflite" -PathType Leaf) -or
            -not (Test-Path -LiteralPath "$sdk/neuron_sdk/mt6897/include" -PathType Container)) {
            throw "-NeuronSdk 不是匹配 MT6897 的 NP7 SDK 根目录：$sdk"
        }
        if (-not $Ndk) {
            $androidSdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME }
                elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT }
                else { "$env:LOCALAPPDATA/Android/Sdk" }
            $Ndk = Join-Path $androidSdk 'ndk/28.1.13356709'
        }
        if (-not (Test-Path -LiteralPath "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" -PathType Leaf)) {
            throw "未找到 Android NDK 28.1.13356709：$Ndk。安装后重试，或用 -Ndk 指向实际目录。"
        }

        $wslRoot = WslPath $repo
        $wslHost = WslPath $hostDir
        Native 'wsl' @('-d', $WslDistro, '--exec', 'test', '-x', "$wslHost/bin/ncc-tflite")
        DownloadModels
        if (-not $OrtAar) {
            $OrtAar = Join-Path $work 'onnxruntime-android-1.24.3.aar'
            if (-not (Test-Path -LiteralPath $OrtAar -PathType Leaf)) {
                $maven = 'https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.24.3'
                Native 'curl.exe' @('-fL', '--retry', '2', '-o', "$OrtAar.part", "$maven/onnxruntime-android-1.24.3.aar")
                Move-Item -LiteralPath "$OrtAar.part" -Destination $OrtAar
            }
        } else {
            $OrtAar = (Resolve-Path -LiteralPath $OrtAar).Path
        }
        Write-Host '[2/4] 安装 Python 依赖，生成中文输入与动态 ONNX'
        if (-not (Test-Path -LiteralPath $frontPy -PathType Leaf)) {
            Native 'uv' @('venv', '--python', '3.11', $frontEnv)
        }
        Native 'uv' @('pip', 'install', '--python', $exportPy, '-r', "$repo/encoder/requirements.txt")
        Native 'uv' @('pip', 'install', '--python', $frontPy, 'misaki[zh]==0.9.4', 'numpy==2.2.6',
                      'cn2an==0.5.24', 'jieba==0.42.1', 'pypinyin==0.55.0', 'pypinyin-dict==0.9.0')
        $key = 'build-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + "-$PID"
        $build = Join-Path $work $key
        Native $exportPy @('-X', 'utf8', '-B', "$exp/export/transplant.py", '--out-dir', "$build/export")
        Native $frontPy @('-X', 'utf8', '-B', "$exp/fixtures/prepare.py",
                         '--zh-only', '--out-dir', "$build/fixtures")
        Native $exportPy @('-X', 'utf8', '-B', "$exp/fixtures/select_buckets.py",
                          '--model', "$build/export/model.onnx", '--fixture-dir', "$build/fixtures",
                          '--manifest', "$build/fixtures/manifest-zh.json")

        Write-Host "[3/4] 编译四档 DLA 与 Android CLI，日志保存在 $build"
        Native $exportPy @('-X', 'utf8', '-B', "$exp/build_np7.py",
            '--model', "$build/export/model.onnx", '--abi', "$exp/release-abi.json",
            '--fixture', "$build/fixtures/buckets/d32/onnx", '--out', "$build/raw",
            '--wsl-distro', $WslDistro, '--wsl-root', $wslRoot, '--sdk-host', $wslHost)
        Native $exportPy @('-X', 'utf8', '-B', "$exp/match_istft_gain.py", "$build/raw", "$build/np7")
        & "$repo/hybrid/build.ps1" -Ndk $Ndk -Sdk $sdk -OrtAar $OrtAar -Out "$build/android"
        Set-Content -LiteralPath $latest -Value $key -NoNewline -Encoding utf8
    }

    $out = Join-Path $work ('speech-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + "-$PID")
    $synth = @('-X', 'utf8', '-B', "$exp/run_np7.py", '--build', "$build/np7",
        '--cli', "$build/android/kokora", '--ort-lib', "$build/android/jni/arm64-v8a/libonnxruntime.so",
        '--out', $out, '--text', $Text, '--voice', $Voice)
    if ($Serial) { $synth += @('--serial', $Serial) }
    Write-Host "[4/4] 在 Titan 1 上合成并拉回 WAV；本次日志：$out"
    Native $frontPy $synth
    Write-Host ("完成。试听文件：" + (Join-Path $out "speech.wav"))
    Write-Host ("实际 NPU 档位：" + (Join-Path $out "result.json"))
} finally {
    Pop-Location
}
