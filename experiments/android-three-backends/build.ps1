param(
    [string]$Ndk = "$env:LOCALAPPDATA/Android/Sdk/ndk/28.1.13356709"
)
$ErrorActionPreference = 'Stop'
$out = Join-Path $PSScriptRoot 'build'
$release = 'sherpa-onnx-v2.0.3-android-aarch64-termux-shared'
$archive = Join-Path $out "$release.tar.bz2"
$sdk = Join-Path $out $release
New-Item -ItemType Directory -Path $out -Force | Out-Null
if (!(Test-Path -LiteralPath $archive)) {
    curl.exe --fail --location --silent --show-error --retry 1 -o "$archive.part" "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$release.tar.bz2"
    if ($LASTEXITCODE) { throw 'sherpa-onnx Android download failed' }
    Move-Item -LiteralPath "$archive.part" -Destination $archive
}
if (!(Test-Path -LiteralPath "$sdk/lib/libsherpa-onnx-c-api.so")) {
    tar -xjf $archive -C $out
    if ($LASTEXITCODE) { throw 'sherpa-onnx archive extraction failed' }
}
$llvm = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64"
& "$llvm/bin/clang++.exe" --target=aarch64-linux-android30 -O2 -std=c++17 "-I$sdk/include/sherpa-onnx/c-api" "$PSScriptRoot/sherpa_kokoro.cc" "-L$sdk/lib" -lsherpa-onnx-c-api -lonnxruntime -o "$out/sherpa_kokoro"
if ($LASTEXITCODE) { throw 'sherpa-onnx Android runner build failed' }
# The Termux release needs the newer libc++ ABI (including __hash_memory).
$runtime = Join-Path $out 'libc++_shared.so'
if (!(Test-Path -LiteralPath $runtime)) {
    $deb = Join-Path $out 'libc++_30_aarch64.deb'
    if (!(Test-Path -LiteralPath $deb)) {
        curl.exe --fail --location --silent --show-error -o "$deb.part" 'https://packages-cf.termux.dev/apt/termux-main/pool/main/libc/libc++/libc++_30_aarch64.deb'
        if ($LASTEXITCODE) { throw 'Termux libc++ download failed' }
        Move-Item -LiteralPath "$deb.part" -Destination $deb
    }
    $extract = Join-Path $out 'libcxx-extract'
    New-Item -ItemType Directory -Path $extract -Force | Out-Null
    Push-Location $extract
    try {
        & "$llvm/bin/llvm-ar.exe" x $deb
        if ($LASTEXITCODE) { throw 'Could not extract Termux libc++ package' }
    } finally { Pop-Location }
    $py = (Resolve-Path "$PSScriptRoot/../../.venv/Scripts/python.exe").Path
    & $py -c 'import pathlib,sys,tarfile; root=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); t=tarfile.open(next(root.glob("data.tar.*"))); member=next(m for m in t if m.isfile() and m.name.endswith("/lib/libc++_shared.so")); out.write_bytes(t.extractfile(member).read())' $extract $runtime
    if ($LASTEXITCODE) { throw 'Could not install Sherpa private libc++' }
}
