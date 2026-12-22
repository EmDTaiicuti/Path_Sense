param(
    [Parameter(Mandatory = $true)]
    [string]$OnnxSdk,
    [string]$MingwRoot = 'C:\msys64\mingw64'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$sdk = (Resolve-Path -LiteralPath $OnnxSdk).Path
$compiler = Join-Path $MingwRoot 'bin/g++.exe'
$arguments = @(
    '-std=c++17', '-O2', '-DNDEBUG',
    "-I$(Join-Path $sdk 'include')",
    "-I$(Join-Path $MingwRoot 'include/opencv4')",
    'src/main.cpp', 'src/detector.cpp', 'src/spatial_logic.cpp', 'src/audio_alert.cpp',
    (Join-Path $sdk 'lib/onnxruntime.lib'),
    "-L$(Join-Path $MingwRoot 'lib')",
    '-lopencv_dnn', '-lopencv_videoio', '-lopencv_highgui',
    '-lopencv_imgproc', '-lopencv_core', '-lwinmm', '-o', 'pathsense.exe'
)
Push-Location $root
try {
    & $compiler @arguments
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $LASTEXITCODE" }
} finally {
    Pop-Location
}
