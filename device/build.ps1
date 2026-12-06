[CmdletBinding()]
param(
    [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709",
    [string]$Neuron = 'D:/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/mt6897',
    [string]$Out = "$PSScriptRoot/bin"
)
$ErrorActionPreference = 'Stop'
$cc = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($program in 'dla_run', 'test/smoke') {
    $name = Split-Path -Leaf $program
    & $cc --target=aarch64-linux-android29 -std=c++17 -O2 -g0 '-Wl,-s' -Wall -Wextra -Werror -static-libstdc++ `
        -I "$Neuron/include" "$PSScriptRoot/neuron_session.cpp" "$PSScriptRoot/$program.cpp" -ldl -o "$Out/$name"
    if ($LASTEXITCODE) { throw "could not build $name" }
}
