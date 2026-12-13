#requires -Version 7.0
[CmdletBinding()]
param(
    [ValidateSet('Build','Prepare','Compile','Finish','Install','Verify','Speak')]
    [string]$Mode = 'Build',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$')]
    [string]$Run = 'lab',
    [string]$NeuronSdk = $env:NEURON_SDK,
    [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
    [string]$OrtAar,
    [string]$WslDistro = 'Ubuntu-22.04',
    [string]$Serial,
    [string]$Onnx,
    [switch]$Six,
    [switch]$Narrate,
    [string]$Voice = 'zm_010',
    [string]$Text = '请坐，我给你倒杯水。',
    [string]$Output
)
$ErrorActionPreference = 'Stop'
function Invoke-Tool($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE) { throw "$exe exited with status $LASTEXITCODE" }
}

$base = "$PSScriptRoot/.repro/.tools"
$py = "$base/export/Scripts/python.exe"
$front = "$base/frontend/Scripts/python.exe"
$opts = @("$PSScriptRoot/tutorial/reproduce.py", $Mode, '--run', $Run, '--front', $front)
if ($Onnx -or $Six) {
    if ($Mode -notin 'Build','Prepare') { throw 'Choose -Onnx or -Six during Prepare or Build' }
    if ($Onnx) { $opts += @('--onnx', (Resolve-Path -LiteralPath $Onnx).Path) }
    if ($Six) { $opts += '--six' }
}
if ($Mode -in 'Build','Compile','Finish') {
    if (-not $NeuronSdk -or !(Test-Path -LiteralPath "$NeuronSdk/neuron_sdk/host/bin/ncc-tflite")) {
        throw 'Use -NeuronSdk <folder containing neuron_sdk>'
    }
    $opts += @('--sdk', (Resolve-Path -LiteralPath $NeuronSdk).Path, '--ndk', (Resolve-Path -LiteralPath $Ndk).Path)
}
if ($Mode -in 'Build','Prepare') {
    if (Test-Path -LiteralPath "$PSScriptRoot/.repro/$Run") { throw 'Choose a fresh -Run or continue with the next phase' }
    foreach ($envName in 'export','frontend') {
        if (!(Test-Path -LiteralPath "$base/$envName/Scripts/python.exe")) {
            Invoke-Tool uv @('venv','--python','3.11',"$base/$envName")
        }
    }
    Invoke-Tool uv @('pip','install','--python',$py,'-r',"$PSScriptRoot/encoder/requirements.txt")
    Invoke-Tool uv @('pip','install','--python',$front,'misaki[zh]==0.9.4','numpy==2.2.6',
        'cn2an==0.5.24','jieba==0.42.1','pypinyin==0.55.0','pypinyin-dict==0.9.0')
}
if (!(Test-Path -LiteralPath $py)) { throw 'Run Prepare first' }
if ($Mode -in 'Build','Finish') {
    if (!$OrtAar) {
        $OrtAar = "$base/onnxruntime-android-1.24.3.aar"
        if (!(Test-Path -LiteralPath $OrtAar)) {
            $maven = 'https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.24.3'
            Invoke-Tool curl.exe @('-fL','--retry','3','-o',"$OrtAar.part","$maven/onnxruntime-android-1.24.3.aar")
            Move-Item -LiteralPath "$OrtAar.part" -Destination $OrtAar
        }
    }
    $opts += @('--aar', (Resolve-Path -LiteralPath $OrtAar).Path)
}
if ($Mode -in 'Build','Speak') {
    $opts += @('--voice', $Voice, '--text', $Text)
    if ($Narrate) { $opts += '--narrate' }
    if ($Output) { $opts += @('--output', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)) }
}

$previous = $env:ANDROID_SERIAL, $env:KOKORA_WSL
try {
    if ($Serial) { $env:ANDROID_SERIAL = $Serial }
    $env:KOKORA_WSL = $WslDistro
    Invoke-Tool $py (@('-B','-X','utf8') + $opts)
} finally {
    $env:ANDROID_SERIAL, $env:KOKORA_WSL = $previous
}
