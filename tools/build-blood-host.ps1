#Requires -Version 5.1
<#
.SYNOPSIS
Build the unified shared engine library `ba_ffi.dll` (from crates/ba-host-bridge),
its `ba_ffi.dll.lib` import library, and the pure-Blood `ba.exe` and `ba-daemon.exe`
binaries on Windows x64, staging a self-contained layout under `dist/blood-host/`.

.DESCRIPTION
Cargo outputs `ba_host_ffi.dll` and `ba_host_ffi.dll.lib` whose import descriptors
embed the DLL name `ba_host_ffi.dll`. This script copies the DLL to `bin\ba_ffi.dll`
and regenerates `lib\ba_ffi.dll.lib` with `LIBRARY ba_ffi.dll` via `dumpbin.exe` and
`lib.exe` so `ba.exe`, `ba-daemon.exe`, and direct-linked `ba run` plugins all import
`ba_ffi.dll` directly.

Environment overrides:
  BLOOD / BA_BLOOD_BIN  Path to blood.exe
  CARGO_BUILD_JOBS      Parallel Rust build jobs (default: 8)
  CARGO_TARGET_DIR      Cargo target directory (default: <repo>\target)
  CARGO_LOCKED=true     Pass --locked to cargo
#>
[CmdletBinding()]
param(
    [string] $Out,
    [string] $Blood,
    [switch] $SkipRust,
    [switch] $SkipBlood,
    [switch] $Dev
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Stop-HostBuild([string] $Message) {
    [Console]::Error.WriteLine("build-blood-host: $Message")
    exit 1
}

trap {
    Stop-HostBuild $_.Exception.Message
}

if ([Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    Stop-HostBuild 'build-blood-host.ps1 must run on Windows'
}
if (-not ([Environment]::Is64BitOperatingSystem -and [Environment]::Is64BitProcess)) {
    Stop-HostBuild 'run 64-bit PowerShell on 64-bit Windows'
}

. "$PSScriptRoot\msvc.ps1"

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = [IO.Path]::Combine($repoRoot, 'dist', 'blood-host')
}
$outDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$binDir = [IO.Path]::Combine($outDir, 'bin')
$libDir = [IO.Path]::Combine($outDir, 'lib')
$bindingsDir = [IO.Path]::Combine($outDir, 'bindings', 'blood')
New-Item -ItemType Directory -Force -Path $binDir, $libDir, $bindingsDir | Out-Null

$targetDir = if (-not [string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR)) {
    $env:CARGO_TARGET_DIR
} else {
    [IO.Path]::Combine($repoRoot, 'target')
}
if (-not [IO.Path]::IsPathRooted($targetDir)) {
    $targetDir = [IO.Path]::Combine($repoRoot, $targetDir)
}
if ([string]::IsNullOrWhiteSpace($env:CARGO_BUILD_JOBS)) {
    $env:CARGO_BUILD_JOBS = '8'
}

if (-not $SkipRust) {
    Write-Output "[build-blood-host] building ba-host-bridge (release, jobs=$($env:CARGO_BUILD_JOBS))"
    $cargoArgs = @('build', '--manifest-path', ([IO.Path]::Combine($repoRoot, 'Cargo.toml')), '--release')
    if ($env:CARGO_LOCKED -eq 'true') {
        $cargoArgs += '--locked'
    }
    $cargoArgs += @('-p', 'ba-host-bridge')
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        Stop-HostBuild "cargo build -p ba-host-bridge failed (exit $LASTEXITCODE)"
    }

    Write-Output "[build-blood-host] building ba-iroh-transport (release, jobs=$($env:CARGO_BUILD_JOBS))"
    $irohArgs = @('build', '--manifest-path', ([IO.Path]::Combine($repoRoot, 'Cargo.toml')), '--release')
    if ($env:CARGO_LOCKED -eq 'true') {
        $irohArgs += '--locked'
    }
    $irohArgs += @('-p', 'ba-iroh-transport')
    & cargo @irohArgs
    if ($LASTEXITCODE -ne 0) {
        Stop-HostBuild "cargo build -p ba-iroh-transport failed (exit $LASTEXITCODE)"
    }
}

$irohLib = [IO.Path]::Combine($targetDir, 'release', 'ba_iroh.lib')
if (-not $SkipBlood -and -not (Test-Path -LiteralPath $irohLib -PathType Leaf)) {
    Stop-HostBuild "missing built static library: $irohLib"
}

$srcDll = [IO.Path]::Combine($targetDir, 'release', 'ba_host_ffi.dll')
$dstDll = [IO.Path]::Combine($binDir, 'ba_ffi.dll')
if (-not (Test-Path -LiteralPath $srcDll -PathType Leaf)) {
    Stop-HostBuild "missing built library: $srcDll"
}
Copy-Item -LiteralPath $srcDll -Destination $dstDll -Force

# Regenerate ba_ffi.dll.lib with LIBRARY ba_ffi.dll so PE imports name ba_ffi.dll,
# not ba_host_ffi.dll (renaming ba_host_ffi.dll.lib alone keeps the old DLL name).
$exportsOut = & dumpbin.exe /nologo /exports $dstDll 2>&1
if ($LASTEXITCODE -ne 0) {
    Stop-HostBuild "dumpbin /exports failed on $dstDll (exit $LASTEXITCODE)"
}
$exportNames = New-Object System.Collections.Generic.List[string]
foreach ($line in $exportsOut) {
    $text = [string] $line
    if ($text -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)(?:\s|$)') {
        $sym = $Matches[1]
        if ($sym -ne '[NONAME]') {
            $exportNames.Add($sym)
        }
    }
}
if ($exportNames.Count -eq 0) {
    Stop-HostBuild "no exported symbols found in $dstDll"
}

$defPath = [IO.Path]::Combine($libDir, 'ba_ffi.def')
$dstLib = [IO.Path]::Combine($libDir, 'ba_ffi.dll.lib')
$expPath = [IO.Path]::Combine($libDir, 'ba_ffi.dll.exp')
$defLines = New-Object System.Collections.Generic.List[string]
$defLines.Add('LIBRARY ba_ffi.dll')
$defLines.Add('EXPORTS')
foreach ($sym in $exportNames) {
    $defLines.Add("    $sym")
}
[IO.File]::WriteAllLines($defPath, $defLines, [Text.UTF8Encoding]::new($false))
try {
    & lib.exe /nologo /machine:x64 "/def:$defPath" "/out:$dstLib"
    if ($LASTEXITCODE -ne 0) {
        Stop-HostBuild "lib.exe failed generating $dstLib (exit $LASTEXITCODE)"
    }
} finally {
    Remove-Item -LiteralPath $defPath, $expPath -Force -ErrorAction SilentlyContinue
}

# Copy bindings/blood next to bin/ and lib/ (no symlinks/reparse points on Windows).
$sdkSrc = [IO.Path]::Combine($repoRoot, 'bindings', 'blood')
Get-ChildItem -LiteralPath $sdkSrc -File -Filter '*.blood' | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $bindingsDir -Force
}
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'SKILL.md')) -Destination $bindingsDir -Force
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'references')) -Destination $bindingsDir -Recurse -Force
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'examples')) -Destination $bindingsDir -Recurse -Force

if (-not $SkipBlood) {
    $bloodBin = $Blood
    if ([string]::IsNullOrWhiteSpace($bloodBin)) {
        $bloodBin = if ($env:BLOOD) { $env:BLOOD } else { $env:BA_BLOOD_BIN }
    }
    if ([string]::IsNullOrWhiteSpace($bloodBin)) {
        $localDefault = if ($env:LOCALAPPDATA) {
            [IO.Path]::Combine($env:LOCALAPPDATA, 'Programs', 'Blood', 'bin', 'blood.exe')
        } else { '' }
        if ($localDefault -and (Test-Path -LiteralPath $localDefault -PathType Leaf)) {
            $bloodBin = $localDefault
        } else {
            $cmd = Get-Command 'blood.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $cmd) {
                Stop-HostBuild 'blood.exe not found (set BLOOD or pass -Blood PATH)'
            }
            $bloodBin = $cmd.Source
        }
    } else {
        $bloodBin = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($bloodBin)
    }
    if (-not (Test-Path -LiteralPath $bloodBin -PathType Leaf)) {
        Stop-HostBuild "blood compiler not found: $bloodBin"
    }

    $bloodMode = if ($Dev) { '--dev' } else { '--release' }
    $releaseDir = [IO.Path]::Combine($targetDir, 'release')
    $savedLib = $env:LIB
    $savedLibraryPath = $env:LIBRARY_PATH
    try {
        $env:LIB = if ($savedLib) { "$libDir;$releaseDir;$savedLib" } else { "$libDir;$releaseDir" }
        $env:LIBRARY_PATH = if ($savedLibraryPath) { "$libDir;$releaseDir;$savedLibraryPath" } else { "$libDir;$releaseDir" }

        Push-Location -LiteralPath $repoRoot
        try {
            $lockPath = [IO.Path]::Combine($repoRoot, 'package.lock')
            if ((Test-Path -LiteralPath $lockPath -PathType Leaf) -and $env:BLOOD_OFFLINE -ne '1' -and $env:BLOOD_OFFLINE -ne 'true') {
                Write-Output '[build-blood-host] fetching locked Blood packages'
                & $bloodBin --no-color pkg fetch
                if ($LASTEXITCODE -ne 0) {
                    Stop-HostBuild "blood pkg fetch failed (exit $LASTEXITCODE)"
                }
            }

            $baOut = [IO.Path]::Combine($binDir, 'ba.exe')
            Write-Output "[build-blood-host] building blood/ba -> $baOut"
            & $bloodBin --no-color build ba_cli.main $bloodMode -o $baOut
            if ($LASTEXITCODE -ne 0) {
                Stop-HostBuild "blood build ba_cli.main failed (exit $LASTEXITCODE)"
            }

            $daemonOut = [IO.Path]::Combine($binDir, 'ba-daemon.exe')
            Write-Output "[build-blood-host] building blood/ba-daemon -> $daemonOut"
            & $bloodBin --no-color build ba_daemon.main $bloodMode -o $daemonOut
            if ($LASTEXITCODE -ne 0) {
                Stop-HostBuild "blood build ba_daemon.main failed (exit $LASTEXITCODE)"
            }
        } finally {
            Pop-Location
        }
    } finally {
        $env:LIB = $savedLib
        $env:LIBRARY_PATH = $savedLibraryPath
    }
}

Write-Output "[build-blood-host] staged in $outDir"
foreach ($p in @($dstDll, $dstLib, ([IO.Path]::Combine($binDir, 'ba.exe')), ([IO.Path]::Combine($binDir, 'ba-daemon.exe')))) {
    if (Test-Path -LiteralPath $p -PathType Leaf) {
        $item = Get-Item -LiteralPath $p
        Write-Output ("  {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)
    }
}
