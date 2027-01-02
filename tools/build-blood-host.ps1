#Requires -Version 5.1
<#
.SYNOPSIS
Build the unified pure-Blood ba.exe binary (including `ba daemon serve`) and,
unless -NoLib is passed, the standalone shared engine library ba_ffi.dll (from
blood/ba-ffi) with its ba_ffi.dll.lib import library on Windows x64, staging a
self-contained layout under dist/blood-host/.

.DESCRIPTION
ba.exe links blood/ba-daemon and blood/ba-ffi statically. By default this script
also builds bin\ba_ffi.dll and generates lib\ba_ffi.dll.lib (LIBRARY ba_ffi.dll)
via dumpbin.exe and lib.exe for local C11/SDK consumers and direct-linked
plugins; pass -NoLib to build only the self-contained ba.exe binary.

Environment overrides:
  BLOOD / BA_BLOOD_BIN  Path to blood.exe
  BLOOD_OFFLINE=1       Skip pkg fetch and pass --frozen to blood build
  BLOOD_FROZEN=1        Pass --frozen to blood build
  BAKU_NO_STAMP=1       Do not temporarily stamp blood\ba-spec\build_meta.blood
  BAKU_VERSION          Version string embedded in the build identity
#>
[CmdletBinding()]
param(
    [string] $Out,
    [string] $Blood,
    [switch] $CloudMock,
    [switch] $Dev,
    [switch] $SkipLib,
    [switch] $NoLib,
    [switch] $SkipBlood
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Stop-HostBuild([string] $Message) {
    [Console]::Error.WriteLine("build-blood-host: $Message")
    exit 1
}

function ConvertTo-BloodString([string] $Value) {
    if ($null -eq $Value) { return '' }
    return $Value.Replace('\', '\\').Replace('"', '\"')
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
if (-not (Get-Command 'clang.exe' -CommandType Application -ErrorAction SilentlyContinue)) {
    $llvmBin = 'C:\Program Files\LLVM\bin'
    if (Test-Path -LiteralPath (Join-Path $llvmBin 'clang.exe') -PathType Leaf) {
        $env:PATH = "$llvmBin;$env:PATH"
    }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = [IO.Path]::Combine($repoRoot, 'dist', 'blood-host')
}
$outDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$binDir = [IO.Path]::Combine($outDir, 'bin')
$libDir = [IO.Path]::Combine($outDir, 'lib')
$includeDir = [IO.Path]::Combine($outDir, 'include')
$bindingsDir = [IO.Path]::Combine($outDir, 'bindings', 'blood')

function Get-PinnedBloodVersion {
    $toolchain = [IO.Path]::Combine($repoRoot, 'tools', 'blood-toolchain.toml')
    if (Test-Path -LiteralPath $toolchain -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $toolchain) {
            if ($line -match '^\s*version\s*=\s*"([^"]*)"') { return $Matches[1] }
        }
    }
    return '0.0.30'
}

function Get-PackageVersion {
    $pkg = [IO.Path]::Combine($repoRoot, 'blood', 'ba', 'package.blood')
    if (Test-Path -LiteralPath $pkg -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $pkg) {
            if ($line -match '^\s*version\s*[:=]\s*"([^"]*)"') { return $Matches[1] }
        }
    }
    return '0.7.5'
}

function Resolve-Blood([string] $Explicit, [string] $Pinned) {
    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) { $candidates.Add($Explicit) }
    if (-not [string]::IsNullOrWhiteSpace($env:BLOOD)) { $candidates.Add($env:BLOOD) }
    if (-not [string]::IsNullOrWhiteSpace($env:BA_BLOOD_BIN)) { $candidates.Add($env:BA_BLOOD_BIN) }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates.Add([IO.Path]::Combine($env:USERPROFILE, '.local', 'share', "blood-$Pinned", 'bin', 'blood.exe'))
        $candidates.Add([IO.Path]::Combine($env:USERPROFILE, '.local', 'share', "blood-$Pinned", 'blood.exe'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates.Add([IO.Path]::Combine($env:LOCALAPPDATA, 'Programs', 'Blood', 'bin', 'blood.exe'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates.Add([IO.Path]::Combine($env:USERPROFILE, '.blood', 'toolchains', "v$Pinned", 'blood.exe'))
    }
    $candidates.Add('/opt/blood/blood')
    $candidates.Add('/opt/blood/blood.exe')
    if (-not [string]::IsNullOrWhiteSpace($env:RUNNER_TEMP)) {
        $candidates.Add([IO.Path]::Combine($env:RUNNER_TEMP, 'blood', 'bin', 'blood.exe'))
        $candidates.Add([IO.Path]::Combine($env:RUNNER_TEMP, 'blood', 'blood.exe'))
    }
    foreach ($cand in $candidates) {
        $path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($cand)
        if (Test-Path -LiteralPath $path -PathType Leaf) { return $path }
    }
    $cmd = Get-Command 'blood.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    Stop-HostBuild 'blood.exe not found (set BLOOD or pass -Blood PATH)'
}

function Update-BuildMetaText([string] $Text, [string] $Name, [string] $Value) {
    $escaped = (ConvertTo-BloodString $Value).Replace('$', '$$')
    $pattern = '(?m)^(pub const ' + [regex]::Escape($Name) + ': str = ")[^"\r\n]*(")'
    return [regex]::Replace($Text, $pattern, '${1}' + $escaped + '${2}')
}

function Test-FileContainsText([string] $Path, [string] $Needle) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    $text = [Text.Encoding]::GetEncoding(28591).GetString($bytes)
    return $text.Contains($Needle)
}

function Get-BuildLockPath {
    $repoGit = [IO.Path]::Combine($repoRoot, '.git')
    if (Test-Path -LiteralPath $repoGit -PathType Container) {
        return [IO.Path]::Combine($repoGit, 'baku-blood-host-build.lock')
    }
    try {
        $gitOut = (& git -C $repoRoot rev-parse --absolute-git-dir 2>$null | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitOut)) {
            if (Test-Path -LiteralPath $gitOut -PathType Container) {
                return [IO.Path]::Combine($gitOut, 'baku-blood-host-build.lock')
            }
        }
    } catch {
    }
    return [IO.Path]::Combine([IO.Path]::GetTempPath(), 'baku-blood-host-build.lock')
}

function Enter-BuildLock([string] $Path) {
    $waitedMs = 0
    while ($true) {
        $stream = $null
        try {
            $stream = [IO.FileStream]::new($Path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::Delete, 4096, [IO.FileOptions]::DeleteOnClose)
        } catch [System.IO.IOException] {
            if (($waitedMs % 30000) -eq 0) {
                [Console]::Error.WriteLine("[build-blood-host] waiting for build lock: $Path")
            }
            Start-Sleep -Milliseconds 500
            $waitedMs += 500
            continue
        }
        try {
            $bytes = [Text.Encoding]::ASCII.GetBytes([string] $PID)
            $stream.SetLength(0)
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush()
        } catch {
            $stream.Dispose()
            throw
        }
        return $stream
    }
}

function Assert-HostArtifacts([string] $Dll, [string] $Ba, [bool] $IsCloudMock, [bool] $BloodSkipped, [bool] $OmitLib, [string] $Marker) {
    if ($IsCloudMock) {
        $targets = @()
        if (-not $BloodSkipped) {
            $targets += $Ba
        } elseif (Test-Path -LiteralPath $Ba -PathType Leaf) {
            $targets += $Ba
        }
        foreach ($target in $targets) {
            if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
                throw "missing cloud-mock artifact: $target"
            }
            if (-not (Test-FileContainsText $target $Marker)) {
                throw "cloud-mock artifact is missing $Marker : $target"
            }
        }
    } else {
        $targets = @()
        if (-not $OmitLib) {
            $targets += $Dll
        }
        if (-not $BloodSkipped) {
            $targets += $Ba
        } elseif (Test-Path -LiteralPath $Ba -PathType Leaf) {
            $targets += $Ba
        }
        foreach ($target in $targets) {
            if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
                throw "missing staged artifact for self-check: $target"
            }
            if (Test-FileContainsText $target $Marker) {
                throw "stock build artifact contains $Marker : $target"
            }
        }
    }
}

function New-FfiImportLibrary([string] $DllPath, [string] $LibDir) {
    $exportsOut = & dumpbin.exe /nologo /exports $DllPath 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /exports failed on $DllPath (exit $LASTEXITCODE)"
    }
    $exportNames = New-Object System.Collections.Generic.List[string]
    foreach ($line in $exportsOut) {
        $text = [string] $line
        if ($text -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)(?:\s|$)') {
            $sym = $Matches[1]
            if ($sym -ne '[NONAME]') { $exportNames.Add($sym) }
        }
    }
    if ($exportNames.Count -eq 0) {
        throw "no exported symbols found in $DllPath"
    }
    $defPath = [IO.Path]::Combine($LibDir, 'ba_ffi.def')
    $dstLib = [IO.Path]::Combine($LibDir, 'ba_ffi.dll.lib')
    $expPath = [IO.Path]::Combine($LibDir, 'ba_ffi.dll.exp')
    $defLines = New-Object System.Collections.Generic.List[string]
    $defLines.Add('LIBRARY ba_ffi.dll')
    $defLines.Add('EXPORTS')
    foreach ($sym in $exportNames) {
        $defLines.Add("    $sym")
    }
    [IO.File]::WriteAllLines($defPath, $defLines, [Text.UTF8Encoding]::new($false))
    try {
        & lib.exe /nologo /machine:x64 "/def:$defPath" "/out:$dstLib" | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "lib.exe failed generating $dstLib (exit $LASTEXITCODE)"
        }
    } finally {
        Remove-Item -LiteralPath $defPath, $expPath -Force -ErrorAction SilentlyContinue
    }
    return $dstLib
}

# Build identity is computed before any file is touched, so the git dirty check
# sees the working tree as the caller left it (never our temporary stamp).
$buildVersion = if (-not [string]::IsNullOrWhiteSpace($env:BAKU_VERSION)) { $env:BAKU_VERSION.Trim() } else { '' }
if ([string]::IsNullOrWhiteSpace($buildVersion)) {
    $buildVersion = Get-PackageVersion
}
$buildCommit = 'unknown'
$buildCommitTime = ''
try {
    $gitShort = (& git -C $repoRoot rev-parse --short=7 HEAD 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { $gitShort = '' }
} catch {
    $gitShort = ''
}
if (-not [string]::IsNullOrWhiteSpace($gitShort)) {
    try {
        $gitStatus = (& git -C $repoRoot --no-optional-locks status --porcelain --untracked-files=no 2>$null | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitStatus)) {
            $buildCommit = "$gitShort-dirty"
        } else {
            $buildCommit = $gitShort
        }
    } catch {
        $buildCommit = $gitShort
    }
    try {
        $gitTime = (& git -C $repoRoot show -s --format=%ct HEAD 2>$null | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { $buildCommitTime = $gitTime }
    } catch {
        $buildCommitTime = ''
    }
}
$buildDate = [DateTime]::UtcNow.ToString('yyyy-MM-dd')
$farmCommit = ''
try {
    $farmCommit = (& git -C $repoRoot rev-parse HEAD 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { $farmCommit = '' }
} catch {
    $farmCommit = ''
}
if ([string]::IsNullOrWhiteSpace($farmCommit)) { $farmCommit = 'unknown' }

New-Item -ItemType Directory -Force -Path $binDir, $libDir, $includeDir, $bindingsDir | Out-Null

# Stage bindings/blood next to bin/ and lib/ (no symlinks/reparse points on Windows).
$sdkSrc = [IO.Path]::Combine($repoRoot, 'bindings', 'blood')
Get-ChildItem -LiteralPath $sdkSrc -File -Filter '*.blood' | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $bindingsDir -Force
}
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'SKILL.md')) -Destination $bindingsDir -Force
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'references')) -Destination $bindingsDir -Recurse -Force
Copy-Item -LiteralPath ([IO.Path]::Combine($sdkSrc, 'examples')) -Destination $bindingsDir -Recurse -Force
$hotloadSrc = [IO.Path]::Combine($sdkSrc, 'hotload')
if (Test-Path -LiteralPath $hotloadSrc -PathType Container) {
    Copy-Item -LiteralPath $hotloadSrc -Destination ([IO.Path]::Combine($bindingsDir, 'hotload')) -Recurse -Force
}
Copy-Item -LiteralPath ([IO.Path]::Combine($repoRoot, 'blood', 'ba-ffi', 'include', 'baku.h')) -Destination ([IO.Path]::Combine($includeDir, 'baku.h')) -Force

$dstDll = [IO.Path]::Combine($binDir, 'ba_ffi.dll')
$dstLib = [IO.Path]::Combine($libDir, 'ba_ffi.dll.lib')
$baOut = [IO.Path]::Combine($binDir, 'ba.exe')
$staleDaemon = [IO.Path]::Combine($binDir, 'ba-daemon.exe')
$mockMarker = 'BAKU_FARM_MOCK_HTTP'

$skipLibEffective = $SkipLib.IsPresent -or $NoLib.IsPresent
if (-not $SkipBlood -or -not $skipLibEffective) {
    $pinnedBlood = Get-PinnedBloodVersion
    $bloodBin = Resolve-Blood $Blood $pinnedBlood
    $bloodMode = if ($Dev) { '--dev' } else { '--release' }
    $offline = ($env:BLOOD_OFFLINE -eq '1' -or $env:BLOOD_OFFLINE -eq 'true')
    $frozen = $offline -or ($env:BLOOD_FROZEN -eq '1')
    $bloodArgs = @('--no-color')
    if ($frozen) { $bloodArgs += '--frozen' }

    $buildMetaPath = [IO.Path]::Combine($repoRoot, 'blood', 'ba-spec', 'build_meta.blood')
    $buildMetaBackup = $null
    $cloudMockPath = [IO.Path]::Combine($repoRoot, 'blood', 'ba-farm', 'cloud_mock.blood')
    $cloudMockBackup = $null
    $savedLib = $env:LIB
    $savedLibraryPath = $env:LIBRARY_PATH
    $stageDir = [IO.Path]::Combine($outDir, ".stage-$PID")
    $stageBinDir = [IO.Path]::Combine($stageDir, 'bin')
    $stageLibDir = [IO.Path]::Combine($stageDir, 'lib')
    $workDll = $dstDll
    $workBa = $baOut
    $stageImportLib = $null
    $lockPath = $null
    $lockStream = $null
    try {
        $env:LIB = if ($savedLib) { "$stageLibDir;$libDir;$savedLib" } else { "$stageLibDir;$libDir" }
        $env:LIBRARY_PATH = if ($savedLibraryPath) { "$stageLibDir;$libDir;$savedLibraryPath" } else { "$stageLibDir;$libDir" }

        Push-Location -LiteralPath $repoRoot
        try {
            $lockFile = [IO.Path]::Combine($repoRoot, 'package.lock')
            if ((Test-Path -LiteralPath $lockFile -PathType Leaf) -and -not $offline) {
                Write-Output '[build-blood-host] fetching locked Blood packages'
                & $bloodBin --no-color pkg fetch
                if ($LASTEXITCODE -ne 0) {
                    throw "blood pkg fetch failed (exit $LASTEXITCODE)"
                }
            }

            $lockPath = Get-BuildLockPath
            $lockStream = Enter-BuildLock $lockPath

            if ((Test-Path -LiteralPath $cloudMockPath -PathType Leaf) -and (Test-FileContainsText $cloudMockPath $mockMarker)) {
                throw "$cloudMockPath already contains $mockMarker (left behind by an interrupted --cloud-mock build); restore blood/ba-farm/cloud_mock.blood before building"
            }

            if ($env:BAKU_NO_STAMP -ne '1') {
                if (-not (Test-Path -LiteralPath $buildMetaPath -PathType Leaf)) {
                    throw "missing $buildMetaPath"
                }
                $metaText = [IO.File]::ReadAllText($buildMetaPath)
                $metaText = Update-BuildMetaText $metaText 'BUILD_VERSION' $buildVersion
                $metaText = Update-BuildMetaText $metaText 'BUILD_COMMIT' $buildCommit
                $metaText = Update-BuildMetaText $metaText 'BUILD_DATE' $buildDate
                $metaText = Update-BuildMetaText $metaText 'BUILD_COMMIT_TIME' $buildCommitTime
                $metaText = Update-BuildMetaText $metaText 'FARM_COMMIT' $farmCommit
                $buildMetaBackup = [IO.Path]::GetTempFileName()
                Copy-Item -LiteralPath $buildMetaPath -Destination $buildMetaBackup -Force
                [IO.File]::WriteAllText($buildMetaPath, $metaText, [Text.UTF8Encoding]::new($false))
            }

            if (Test-Path -LiteralPath $stageDir) {
                Remove-Item -LiteralPath $stageDir -Recurse -Force
            }
            New-Item -ItemType Directory -Force -Path $stageBinDir, $stageLibDir | Out-Null

            if (-not $NoLib) {
                if (-not $SkipLib) {
                    $workDll = [IO.Path]::Combine($stageBinDir, 'ba_ffi.dll')
                    Write-Output "[build-blood-host] building blood/ba-ffi -> $dstDll"
                    & $bloodBin @bloodArgs build blood/ba-ffi --emit cdylib $bloodMode -o $workDll
                    if ($LASTEXITCODE -ne 0) {
                        throw "blood build blood/ba-ffi failed (exit $LASTEXITCODE)"
                    }
                }
                if (-not (Test-Path -LiteralPath $workDll -PathType Leaf)) {
                    throw "missing built library: $dstDll"
                }
                $stageImportLib = New-FfiImportLibrary $workDll $stageLibDir
            }

            if (-not $SkipBlood) {
                $workBa = [IO.Path]::Combine($stageBinDir, 'ba.exe')
                $baEntry = 'ba_cli.main'
                if ($CloudMock) {
                    if (-not (Test-Path -LiteralPath $cloudMockPath -PathType Leaf)) {
                        throw "missing $cloudMockPath"
                    }
                    $cloudMockBackup = [IO.Path]::GetTempFileName()
                    Copy-Item -LiteralPath $cloudMockPath -Destination $cloudMockBackup -Force
                    $cmBody = @(
                        '// SPDX-License-Identifier: MIT',
                        'namespace ba_farm',
                        'pub fn cloud_mock_env_read() -> Option<(str, str)> needs { std.sys.Env, CloudMock } {',
                        '    let name = "BAKU_FARM_MOCK_HTTP"',
                        '    match std.sys.Env.var(name) {',
                        '        .Some(v) => .Some((name.clone(), v)),',
                        '        .None => CloudMock.env(),',
                        '    }',
                        '}'
                    ) -join "`n"
                    [IO.File]::WriteAllText($cloudMockPath, $cmBody + "`n", [Text.UTF8Encoding]::new($false))
                }
                Write-Output "[build-blood-host] building $baEntry -> $baOut"
                & $bloodBin @bloodArgs build $baEntry $bloodMode -o $workBa
                if ($LASTEXITCODE -ne 0) {
                    throw "blood build $baEntry failed (exit $LASTEXITCODE)"
                }
            }
        } finally {
            Pop-Location
        }

        # Fail closed marker checks run on staged artifacts before they are installed.
        Assert-HostArtifacts $workDll $workBa $CloudMock.IsPresent $SkipBlood.IsPresent $NoLib.IsPresent $mockMarker

        if ($NoLib) {
            foreach ($stale in @($dstDll, $dstLib)) {
                if (Test-Path -LiteralPath $stale) {
                    Remove-Item -LiteralPath $stale -Force -ErrorAction Stop
                }
            }
        } else {
            if (-not $SkipLib) {
                Move-Item -LiteralPath $workDll -Destination $dstDll -Force
            }
            if ($null -eq $stageImportLib -or -not (Test-Path -LiteralPath $stageImportLib -PathType Leaf)) {
                throw "missing generated import library for $dstDll"
            }
            Move-Item -LiteralPath $stageImportLib -Destination $dstLib -Force
        }
        if (-not $SkipBlood) {
            Move-Item -LiteralPath $workBa -Destination $baOut -Force
            if (Test-Path -LiteralPath $staleDaemon) {
                Remove-Item -LiteralPath $staleDaemon -Force -ErrorAction Stop
            }
        }
    } finally {
        try {
            if ($buildMetaBackup -and (Test-Path -LiteralPath $buildMetaBackup -PathType Leaf)) {
                Copy-Item -LiteralPath $buildMetaBackup -Destination $buildMetaPath -Force
                Remove-Item -LiteralPath $buildMetaBackup -Force -ErrorAction SilentlyContinue
            }
            $env:LIB = $savedLib
            if ($null -ne $cloudMockBackup -and (Test-Path -LiteralPath $cloudMockBackup -PathType Leaf)) {
                Copy-Item -LiteralPath $cloudMockBackup -Destination $cloudMockPath -Force
                Remove-Item -LiteralPath $cloudMockBackup -Force -ErrorAction SilentlyContinue
            }
            $env:LIBRARY_PATH = $savedLibraryPath
        } finally {
            if (Test-Path -LiteralPath $stageDir) {
                Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            if ($null -ne $lockStream) {
                $lockStream.Dispose()
                $lockStream = $null
            }
        }
    }
} elseif ($SkipBlood -and $skipLibEffective) {
    # Nothing is rebuilt, but still fail closed on the existing staged artifacts.
    Assert-HostArtifacts $dstDll $baOut $CloudMock.IsPresent $SkipBlood.IsPresent $NoLib.IsPresent $mockMarker
    if ($NoLib) {
        foreach ($stale in @($dstDll, $dstLib)) {
            if (Test-Path -LiteralPath $stale) {
                Remove-Item -LiteralPath $stale -Force -ErrorAction Stop
            }
        }
    }
}

Write-Output "[build-blood-host] staged in $outDir"
foreach ($p in @($dstDll, $dstLib, $baOut)) {
    if (Test-Path -LiteralPath $p -PathType Leaf) {
        $item = Get-Item -LiteralPath $p
        Write-Output ("  {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)
    }
}
