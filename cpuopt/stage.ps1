[CmdletBinding()]
param(
    [string]$Deployment="$PSScriptRoot/../hybrid/build/deployment.json"
)
$ErrorActionPreference='Stop'
$d=Get-Content -LiteralPath $Deployment -Raw | ConvertFrom-Json
$serial=$d.serial; $source=$d.remote
if (!$serial -or $source -notmatch '^/data/local/tmp/[A-Za-z0-9_.-]+$') { throw 'Invalid deployment' }
function Run-Adb([string[]]$A) { & adb -s $serial @A; if($LASTEXITCODE){throw "adb $($A[0]) failed"} }
$r=(Run-Adb @('shell','mktemp -d /data/local/tmp/kokora-cpuopt.XXXXXX')).Trim()
if($r -notmatch '^/data/local/tmp/kokora-cpuopt\.[A-Za-z0-9]+$') { throw "Unexpected workspace: $r" }
$b="$PSScriptRoot/build"
Run-Adb @('shell',"cd $r && mkdir parallel && test -r $source/generator_65.dla && test -r $source/libonnxruntime.so && ln -s $source/generator_65.dla $source/libonnxruntime.so . && cd parallel && ln -s ../generator_65.dla ../libonnxruntime.so .")
Run-Adb @('push',"$PSScriptRoot/../hybrid/build/fixture","$r/")
Run-Adb @('push',"$PSScriptRoot/../hybrid/build/bucket.onnx","$b/check_cut","$b/cut.onnx","$b/cut_neon.onnx","$r/")
Run-Adb @('push',"$b/parallel/kokora","$b/parallel/bucket.onnx","$r/parallel/")
Run-Adb @('shell',"cd $r && chmod 755 check_cut parallel/kokora")
$r | Set-Content "$b/remote.txt"
Write-Output "Serial: $serial; benchmark workspace: $r"
