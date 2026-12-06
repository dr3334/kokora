param([string]$MnnConvert='/home/local/kokoro-backends/.venv/bin/mnnconvert')
$ErrorActionPreference='Stop'
$env:WSL_UTF8='1'
$root=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$out=Join-Path $PSScriptRoot 'package/model'
$logs=Join-Path $PSScriptRoot 'logs'
$src=Join-Path $root 'models/zipformer-small-bilingual-zh-en-2023-02-16'
New-Item -ItemType Directory -Force $out,$logs | Out-Null
function To-Wsl([string]$Path) {
    $name=(wsl -d Ubuntu-22.04 -- wslpath -u ($Path.Replace('\','/'))).Trim()
    if (!$name.StartsWith('/mnt/')) { throw "Cannot map path: $Path" }
    return $name
}
$source=To-Wsl $src
$target=To-Wsl $out
foreach ($name in 'encoder','decoder','joiner') {
    wsl -d Ubuntu-22.04 -- $MnnConvert -f ONNX --modelFile "$source/$name-epoch-99-avg-1.onnx" --MNNModel "$target/$name.mnn" --bizCode mnn --batch 1 --optimizeLevel 1 *> "$logs/convert-$name.log"
    if ($LASTEXITCODE) { throw "Conversion failed $name" }
}
Copy-Item -LiteralPath "$src/tokens.txt" -Destination "$out/tokens.txt"
