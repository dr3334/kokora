param([string]$Java="$env:ProgramFiles/Android/Android Studio/jbr",
      [string]$BuildTools="$env:LOCALAPPDATA/Android/Sdk/build-tools/35.0.0")
$ErrorActionPreference='Stop'
$out="$PSScriptRoot/build"
$pkg="$PSScriptRoot/package"
$root=(Resolve-Path "$PSScriptRoot/../..").Path
New-Item -ItemType Directory -Force "$out/classes","$pkg/lib","$pkg/model/small-fp32","$pkg/model/small-w8" | Out-Null
$env:JAVA_HOME=$Java
& "$Java/bin/javac.exe" --release 8 -d "$out/classes" "$PSScriptRoot/Bench.java"
if ($LASTEXITCODE -ne 0) { throw 'Bench.java compilation failed' }
$classFiles=@(Get-ChildItem "$out/classes" -Filter '*.class' | ForEach-Object {$_.FullName})
& "$BuildTools/d8.bat" --min-api 26 --output "$out/bench.jar" @classFiles
if ($LASTEXITCODE -ne 0) { throw 'DEX compilation failed' }
Copy-Item -LiteralPath "$out/bench.jar","$PSScriptRoot/input/libMNN.so","$PSScriptRoot/input/libsherpa-mnn-jni.so" -Destination "$pkg/lib"
$launcher=(Get-Content "$PSScriptRoot/launch.sh" -Raw).Replace([string][char]13,'')
[IO.File]::WriteAllText("$pkg/recognize",$launcher)
Copy-Item "$root/experiments/zipformer-titan1-alt/mnn/package/model/*" "$pkg/model/small-fp32"
Copy-Item "$root/experiments/zipformer-titan1-mixed/mnn/w8a8/package/model/*" "$pkg/model/small-w8"
