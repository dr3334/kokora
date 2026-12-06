param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('w8-encoder','half-weights','w8-ffn','w8-mid-ffn')]
    [string]$Variant,
    [string]$MnnConvert='/home/local/kokoro-backends/.venv/bin/mnnconvert'
)
$ErrorActionPreference='Stop'
$env:WSL_UTF8='1'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$baseline="$root/experiments/zipformer-titan1-alt/mnn/package"
$output="$PSScriptRoot/$Variant"
$source="$root/models/zipformer-small-bilingual-zh-en-2023-02-16/encoder-epoch-99-avg-1.onnx"
New-Item -ItemType Directory -Force "$output/package/model","$output/package/lib","$output/logs","$PSScriptRoot/build"|Out-Null

function To-Wsl([string]$Path) {
    # wslpath needs an existing parent, not necessarily the output file.
    $absolute=[System.IO.Path]::GetFullPath($Path).Replace('\','/')
    $result=(wsl -d Ubuntu-22.04 -- wslpath -u $absolute).Trim()
    if (!$result.StartsWith('/mnt/')) { throw "Cannot map path: $Path" }
    return $result
}
function Convert-Encoder([string]$Model,[string]$Log,[string[]]$Flags) {
    wsl -d Ubuntu-22.04 -- $MnnConvert -f ONNX --modelFile (To-Wsl $source) --MNNModel (To-Wsl $Model) --bizCode mnn --batch 1 --optimizeLevel 1 @Flags *> $Log
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $Model)) {
        throw "Conversion failed; see $Log"
    }
}

$options=@()
switch ($Variant) {
    'w8-encoder' { $options=@('--weightQuantBits','8','--weightQuantBlock','64') }
    'half-weights' { $options=@('--fp16') }
    default {
        $guide="$PSScriptRoot/build/layers.json"
        if (!(Test-Path -LiteralPath $guide)) {
            Convert-Encoder "$PSScriptRoot/build/w8-template.mnn" "$PSScriptRoot/build/guide.log" @('--compressionParamsFile',(To-Wsl $guide))
        }
        $params=Get-Content -LiteralPath $guide -Raw|ConvertFrom-Json
        $params.forGuide=$false
        $layers=$params.algo[0].quantParams.layer
        $positions=if ($Variant -eq 'w8-ffn') {'(_\d+)?'} else {'_[45]'}
        $expected=if ($Variant -eq 'w8-ffn') {30} else {6}
        $selected=@($layers|Where-Object opName -Match "^/feed_forward[123]/in_proj$positions/")
        if ($layers.Count -ne 185 -or $selected.Count -ne $expected) {
            throw 'Unexpected MNN layer inventory for the exact 2023-02-16 encoder'
        }
        foreach ($layer in $selected) {
            if ($layer.conv.inputChannel -ne 256 -or $layer.conv.outputChannel -ne 768) {
                throw "Unexpected weight dimensions: $($layer.opName)"
            }
            $layer.weight[0].bits=8
            $layer.weight[0].blockSize=64
        }
        $params|ConvertTo-Json -Depth 20|Set-Content -Encoding utf8 "$output/layers.json"
        $options=@('--compressionParamsFile',(To-Wsl "$output/layers.json"))
    }
}

Convert-Encoder "$output/package/model/encoder.mnn" "$output/logs/convert-encoder.log" $options
Copy-Item -LiteralPath "$baseline/recognize" -Destination "$output/package/recognize"
Copy-Item "$baseline/lib/*" -Destination "$output/package/lib"
Copy-Item -LiteralPath "$baseline/model/decoder.mnn","$baseline/model/joiner.mnn","$baseline/model/tokens.txt" -Destination "$output/package/model"
Get-ChildItem "$output/package" -File -Recurse|Measure-Object Length -Sum
