# Run from the VS developer shell after tools/build-blender.ps1 and cargo fetch --locked.
param(
    [string]$BlenderDir = $env:BLENDER_DIR,
    [string]$BuildDir = $env:BLENDER_BUILD_DIR,
    [string]$LibDir = $env:BLENDER_LIBDIR,
    [string]$InstallDir = $env:BAKU_LIB_DIR,
    [string]$Out = $env:BA_CYCLES_WORKER_OUT,
    [int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$root = $env:BLENDER_SRC_ROOT
if (!$root) { $root = Join-Path $HOME "src" }
if (!$BlenderDir) { $BlenderDir = Join-Path $root "blender" }
if (!$BuildDir) { $BuildDir = Join-Path $root "build-baku" }
if (!$InstallDir) { $InstallDir = Join-Path $HOME "opt\baku\lib" }
if (!$Out) { $Out = Join-Path $repo 'build\ba-cycles-worker' }
if (!$LibDir) { $LibDir = Join-Path $BlenderDir 'lib\windows_x64' }
cmake -S "$repo\native\ba-cycles-worker" -B $Out -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DBLENDER_DIR=$BlenderDir" "-DBLENDER_BUILD_DIR=$BuildDir" `
    "-DBLENDER_LIBDIR=$LibDir" "-DBAKU_LIB_DIR=$InstallDir"
if ($LASTEXITCODE) { throw 'Cycles worker configuration failed' }
cmake --build $Out --parallel $Jobs
if ($LASTEXITCODE) { throw 'Cycles worker build failed' }
$exe = Join-Path $Out 'package\ba-cycles-worker.exe'
$deps = dumpbin /DEPENDENTS $exe
if ($LASTEXITCODE -or ($deps -match '(baku|python.*|bf_.*)\.dll')) { throw 'Invalid worker dependencies' }
& $exe --dump-node-registry | Set-Content -Encoding utf8 "$Out\registry.json"
if ($LASTEXITCODE) { throw 'Cycles worker registry failed' }
Write-Output $exe
