# Cache <prefix> (bin and lib). -VerifyGates checks a relocated bundle without the SDK.
param(
    [Parameter(Mandatory)][string]$Prefix,
    [int]$Jobs = 4,
    [switch]$VerifyGates
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\msvc.ps1"
. "$PSScriptRoot\build-edit-codecs.ps1"
$Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)

function Test-Native([string]$Bundle) {
    Test-EditCodecs $Bundle
    $Lib = "$Bundle\lib"
    $worker = "$Lib\cycles\ba-cycles-worker.exe"
    foreach ($file in @($worker, "$Lib\cycles\colormanagement\config.ocio",
        "$Lib\cycles\lib\kernel_optix.ptx.zst", "$Lib\cycles\OpenImageDenoise_device_cpu.dll")) {
        if (!(Get-Item -LiteralPath $file).Length) { throw "Empty $file" }
    }
    foreach ($item in Get-ChildItem -LiteralPath $Bundle -Recurse -Force) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked entry: $item" }
        if ($item.Extension -notin '.exe', '.dll') { continue }
        $imports = & dumpbin.exe /nologo /dependents $item.FullName
        if ($LASTEXITCODE) { throw "Could not inspect $item" }
        foreach ($line in $imports) {
            if ($line -notmatch '^\s+(\S+\.dll)\s*$') { continue }
            $dep = $Matches[1]
            if ($dep -match '^(lib)?(baku|bf_|python|blender|usd_)|[/\\]') { throw "Forbidden $dep in $item" }
            if ($item.Name -match 'OpenImageDenoise_device_(cuda|hip|sycl)' -and $dep -match '^(nvcuda|amdhip64.*|ze_loader)\.dll$') { continue }
            if ($dep -match '^(api|ext)-ms-' -or (Test-Path -LiteralPath "$($item.DirectoryName)\$dep")) { continue }
            if ($dep -match '^(msvcp|vcruntime|concrt)' -or !(Test-Path -LiteralPath "$env:SystemRoot\System32\$dep")) {
                throw "Missing $dep for $item"
            }
        }
    }
    $savedPath = $env:PATH
    try {
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        & $worker --version --features
        if ($LASTEXITCODE) { throw 'Worker startup failed' }
    } finally {
        $env:PATH = $savedPath
    }
}

if ($VerifyGates) { Test-Native $Prefix; return }
if ((Test-Path -LiteralPath "$Prefix\lib") -or (Test-Path -LiteralPath "$Prefix\bin")) {
    throw "Expected a fresh native prefix: $Prefix"
}
$root = $env:BLENDER_SRC_ROOT
if (!$root) { $root = "$HOME\src\cycles-sdk" }
if ($env:BA_CI_SRC) {
    $root = $env:BA_CI_SRC
    if (Test-Path -LiteralPath $root) { [IO.Directory]::Delete($root) }
    $env:BLENDER_SRC_ROOT = $root
    $env:BLENDER_DIR = $env:BLENDER_BUILD_DIR = $env:BLENDER_LIBDIR = $null
    $env:PORTABLE_BLENDER_DIR = $env:OPTIX_ROOT_DIR = $null
}
$src = $env:BLENDER_DIR
if (!$src) { $src = "$root\blender" }
$libs = $env:BLENDER_LIBDIR
if (!$libs) { $libs = "$src\lib\windows_x64" }

& cargo fetch --locked --manifest-path "$PSScriptRoot\..\Cargo.toml" --target x86_64-pc-windows-msvc
if ($LASTEXITCODE) { throw 'Could not fetch locked worker dependencies' }
& "$PSScriptRoot\build-cycles-sdk.ps1" -Jobs $Jobs
& "$PSScriptRoot\build-cycles-worker.ps1" -Jobs $Jobs -Out "$root\worker"
$stage = Join-Path $Prefix ('.native-' + [guid]::NewGuid())
try {
    New-Item -Type Directory -Path "$stage\bin", "$stage\lib" -Force | Out-Null
    Copy-Item -LiteralPath "$root\worker\package" -Destination "$stage\lib\cycles" -Recurse

    # Forwarded exports resolve in the host executable's directory (bin),
    # not in the directory of the forwarding DLL (lib/edit).
    foreach ($name in 'avcodec-62', 'avformat-62', 'avutil-60', 'swresample-6', 'swscale-9') {
        Copy-Item -LiteralPath "$libs\ffmpeg\lib\$name.dll" -Destination "$stage\bin"
    }
    Copy-Item -LiteralPath "$libs\aom\bin\aom.dll" -Destination "$stage\bin"
    Copy-Item "$env:VCToolsRedistDir\x64\Microsoft.VC143.CRT\vcruntime140*.dll" -Destination "$stage\bin"
    New-EditCodecs $stage
    Test-Native $stage
    Move-Item -LiteralPath "$stage\bin" -Destination "$Prefix\bin"
    Move-Item -LiteralPath "$stage\lib" -Destination "$Prefix\lib"
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
