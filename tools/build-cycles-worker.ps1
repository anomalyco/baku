# Run from the VS developer shell after tools/build-cycles-sdk.ps1 and cargo fetch --locked.
param(
    [string]$BlenderDir = $env:BLENDER_DIR,
    [string]$BuildDir = $env:BLENDER_BUILD_DIR,
    [string]$LibDir = $env:BLENDER_LIBDIR,
    [string]$PortableDir = $env:PORTABLE_BLENDER_DIR,
    [string]$Out = $env:BA_CYCLES_WORKER_OUT,
    [int]$Jobs = 4,
    [switch]$Slim
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($Jobs -lt 1) { throw 'Jobs must be positive' }
$repo = Split-Path $PSScriptRoot -Parent
$root = $env:BLENDER_SRC_ROOT
if (!$root) { $root = Join-Path $HOME 'src\cycles-sdk' }
if (!$BlenderDir) { $BlenderDir = Join-Path $root 'blender' }
if (!$BuildDir) { $BuildDir = Join-Path $root 'build-cycles' }
if (!$PortableDir) { $PortableDir = Join-Path $root 'blender-official' }
if (!$Out) { $Out = Join-Path $repo 'build\ba-cycles-worker' }
if (!$LibDir) { $LibDir = Join-Path $BlenderDir 'lib\windows_x64' }

. "$PSScriptRoot\msvc.ps1"

$slimValue = 'OFF'
if ($Slim) { $slimValue = 'ON' }
$package = Join-Path $Out 'package'
$registry = Join-Path $Out 'registry.json'
if (Test-Path -LiteralPath $package) { Remove-Item -LiteralPath $package -Recurse -Force }
if (Test-Path -LiteralPath $registry) { Remove-Item -LiteralPath $registry -Force }

cmake -S "$repo\native\ba-cycles-worker" -B $Out -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DBLENDER_DIR=$BlenderDir" "-DBLENDER_BUILD_DIR=$BuildDir" `
    "-DBLENDER_LIBDIR=$LibDir" "-DPORTABLE_BLENDER_DIR=$PortableDir" `
    "-DBA_CYCLES_SLIM=$slimValue"
if ($LASTEXITCODE) { throw 'Cycles worker configuration failed' }
cmake --build $Out --parallel $Jobs
if ($LASTEXITCODE) { throw 'Cycles worker build failed' }

$exe = Join-Path $package 'ba-cycles-worker.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Cycles worker was not staged: $exe" }
# stage.cmake checks the full dumpbin closure, including the OIDN plugin.
# Now prove the staged executable loads with only system directories on PATH.
$oldPath = $env:PATH
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $registryOutput = @(& $exe --dump-node-registry)
    $registryExit = $LASTEXITCODE
} finally {
    $env:PATH = $oldPath
}
if ($registryExit) { throw 'Cycles worker registry failed' }
$registryOutput | Set-Content -Encoding utf8 $registry
if ((Get-Item -LiteralPath $registry).Length -eq 0) { throw 'Cycles worker registry is empty' }
Write-Output $exe
