$ErrorActionPreference='Stop'
$source="$PSScriptRoot/../w8-mid-ffn/package"
$runner="$PSScriptRoot/package/recognize"
$out="$PSScriptRoot/selected-six/package"
if (!(Test-Path -LiteralPath $runner) -or !(Test-Path -LiteralPath "$source/model/encoder.mnn")) {
    throw 'Build the W8A8 runner and the six-projection W8 model before packaging.'
}
New-Item -ItemType Directory -Force "$out/model","$out/lib" | Out-Null
Copy-Item -LiteralPath $runner -Destination "$out/recognize"
Copy-Item "$source/model/*" "$out/model"
Copy-Item "$PSScriptRoot/package/lib/*" "$out/lib"
