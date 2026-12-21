#Requires -Version 5.1
# Stage before Azure signing; verify and pack on a fresh, unprivileged runner.
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)] [string] $Out,
    [string] $Version = $env:RELEASE_VERSION,
    [switch] $StageOnly,
    [switch] $Pack
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($StageOnly -and $Pack) { throw 'Use -StageOnly or -Pack, not both' }
if ($Version -notmatch '^[0-9A-Za-z][0-9A-Za-z.-]*$') { throw 'Set RELEASE_VERSION' }
# vcvars64 sets Platform=x64 when the CLI build runs first (env names ignore case).
if ($env:PLATFORM -and $env:PLATFORM -notin 'windows-x64', 'x64') { throw 'Expected windows-x64' }
. "$PSScriptRoot\msvc.ps1"

$root = Split-Path -Parent $PSScriptRoot
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$name = "baku-lib-$Version-windows-x64"
$temp = Join-Path ([IO.Path]::GetTempPath()) "baku-lib-$([guid]::NewGuid())"
$stage = if ($StageOnly -or $Pack) { Join-Path $Out "stage\$name" } else { Join-Path $temp $name }
$bindings = 'baku.blood', 'package.blood', 'smoke.blood'
$files = @('bin\ba_ffi.dll', 'lib\ba_ffi.dll.lib', 'lib\pkgconfig\baku.pc', 'include\baku.h', 'LICENSE')
$files += $bindings | ForEach-Object { "bindings\blood\$_" }

function Test-Sdk([string] $Sdk) {
    $entries = Get-ChildItem -LiteralPath $Sdk -Recurse -Force
    if ($entries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }) {
        throw 'Links are not allowed in the SDK'
    }
    $actual = $entries | Where-Object { !$_.PSIsContainer } | ForEach-Object { $_.FullName.Substring($Sdk.Length + 1) }
    if (Compare-Object $files $actual -CaseSensitive) { throw 'Unexpected or missing SDK files' }
    $dll = Join-Path $Sdk 'bin\ba_ffi.dll'
    $headers = & dumpbin.exe /nologo /headers /imports /exports $dll
    if ($LASTEXITCODE -or !($headers -match '8664 machine \(x64\)')) { throw 'Expected an x64 DLL' }
    if ($headers -cmatch '\b_?(Py[A-Z_]|BPY_|boost.*python)' -or $headers -match 'python.*\.dll') {
        throw 'Python symbols or dependencies'
    }
    foreach ($symbol in 'ba_last_error', 'ba_scene_new', 'ba_fluid_step_ns', 'ba_render_bsg1_with_options') {
        # With a local PDB, dumpbin appends " = name" to the export.
        if (!($headers -cmatch "^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+$symbol(\s+=\s+$symbol)?\s*$")) {
            throw "Missing export $symbol"
        }
    }
    $importLib = 'ba_ffi.dll.lib'
    if (Get-Command pkg-config.exe -ErrorAction SilentlyContinue) {
        $pc = "$Sdk\lib\pkgconfig\baku.pc"
        & pkg-config.exe --validate $pc
        if ($LASTEXITCODE) { throw 'Invalid baku.pc' }
        $importLib = & pkg-config.exe --msvc-syntax --libs-only-l $pc
        if ($LASTEXITCODE -or $importLib.Trim() -ne 'ba_ffi.dll.lib') { throw "Wrong import library: $importLib" }
        $importLib = $importLib.Trim()
    }
    # Run away from the build tree, with only the packaged DLL and the OS on PATH.
    Push-Location $temp
    $savedPath = $env:Path
    try {
        # A scene round trip, as on Unix: build runners need no GPU.
        @'
#include <baku.h>
int main(void) {
  BaScene scene;
  return ba_scene_new(&scene) || ba_scene_save_blend(scene, "sdk.blend") ||
         ba_scene_free(scene) || ba_scene_open_blend("sdk.blend", &scene) ||
         ba_scene_free(scene);
}
'@ | Set-Content -Encoding Ascii smoke.c
        & cl.exe /nologo /std:c11 "/I$Sdk\include" smoke.c /Fe:smoke.exe /link "/LIBPATH:$Sdk\lib" $importLib
        if ($LASTEXITCODE) { throw 'C11 SDK smoke compile failed' }
        $env:Path = "$Sdk\bin;$env:SystemRoot\System32;$env:SystemRoot"
        & .\smoke.exe
        if ($LASTEXITCODE) { throw "SDK smoke failed ($LASTEXITCODE)" }
    } finally {
        $env:Path = $savedPath
        Pop-Location
    }
}

New-Item -ItemType Directory -Force -Path $Out, $temp | Out-Null
Push-Location $root
try {
    if (!$Pack) {
        $env:CARGO_PROFILE_RELEASE_OPT_LEVEL = 's'
        $env:CARGO_PROFILE_RELEASE_LTO = 'thin'
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '1'
        $env:CARGO_PROFILE_RELEASE_STRIP = 'symbols'
        & cargo build --locked --release -p ba-ffi
        if ($LASTEXITCODE) { throw 'ba-ffi build failed' }
        $target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'target' }
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        foreach ($dir in 'bin', 'lib\pkgconfig', 'include', 'bindings\blood') {
            New-Item -ItemType Directory -Force -Path "$stage\$dir" | Out-Null
        }
        Copy-Item "$target\release\ba_ffi.dll" "$stage\bin\"
        Copy-Item "$target\release\ba_ffi.dll.lib" "$stage\lib\"
        Copy-Item 'crates\ba-ffi\include\baku.h' "$stage\include\"
        foreach ($file in $bindings) { Copy-Item "crates\ba-ffi\bindings\blood\$file" "$stage\bindings\blood\" }
        Copy-Item LICENSE "$stage\"
        @"
prefix=`${pcfiledir}/../..
libdir=`${prefix}/lib
includedir=`${prefix}/include

Name: baku
Description: Baku standalone C ABI
Version: $Version
Libs: -L`${libdir} -lba_ffi.dll
Cflags: -I`${includedir}
"@ | Set-Content -Encoding Ascii -LiteralPath "$stage\lib\pkgconfig\baku.pc"
    }
    if ($StageOnly) {
        Test-Sdk $stage
        return
    }
    # Flat zip, like release-build.ps1. Only ship the SDK allowlist.
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = Join-Path $temp "$name.zip"
    $zip = [IO.Compression.ZipFile]::Open($archive, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in $files) {
            [void] [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$stage\$file", $file.Replace('\', '/'))
        }
    } finally {
        $zip.Dispose()
    }
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, "$temp\check")
    Test-Sdk "$temp\check"
    Move-Item -LiteralPath $archive -Destination "$Out\$name.zip" -Force
    Get-Item -LiteralPath "$Out\$name.zip"
} finally {
    Pop-Location
    Remove-Item -LiteralPath $temp -Recurse -Force
}
