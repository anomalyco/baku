#Requires -Version 5.1
<#
.SYNOPSIS
Builds the unified ba.exe for Windows x64, stamped with RELEASE_VERSION (BAKU_VERSION), and packs
it with the native bundle from BAKU_NATIVE_DIR (<prefix> from tools/ci-build-native.ps1) as one
relocatable prefix:

  bin/ba.exe                      single executable (includes `ba daemon serve`, static ba-ffi)
  bin/*.dll                       FFmpeg 8 and MSVC CRT runtime DLLs beside the executables
  lib/cycles/                     the standalone ba-cycles-worker.exe with its own DLLs, kernels
                                  and colour management
  lib/edit/ba_media.dll           private FFmpeg 8 export-forwarder DLL loaded by ba edit
  lib/license/                    third-party attribution, including the vendored ufbx license
  skills/baku/                    the Blood SDK agent skill (bindings/blood/SKILL.md + references/)
  bindings/blood/                 the bundled Blood 0.0.30 SDK (*.blood, references/, examples/)

into <out>/baku-<version>-windows-x64.zip.

It refuses the package when a required file, the skill or the vendored ufbx license is missing,
when a PE file in bin/ is not x64, when an executable's or DLL's imports name an absolute path or
a DLL that is neither in bin/ nor on Windows, when lib/edit/ba_media.dll does not forward the
entire edit API to the bundled FFmpeg DLLs, when lib/cycles lacks ba-cycles-worker.exe, its
colour management, denoiser plugin or GPU kernels, holds a Blender shared library, has a link, or
contains non-x64 PE files or unresolved imports, and when the package carries CPython at all: no
.dll or .exe anywhere in the package may import python3*.dll or export a CPython/boost::python
symbol, and no .py, .pyc, .pyo, python directory or __pycache__ may exist (only the SPDX
Python-2.0.txt license text is exempt). Nothing inspected never passes: fewer than five PE files is
a failure. It runs the staged ba (including `ba daemon serve --help`) and ba-cycles-worker with
PATH reduced to the system directories, so only the package's own copies resolve, and checks the
version ba and `ba daemon serve` report.

Every dumpbin call captures its output first and checks the producer's exit status on its own: a
failed dump is a failed gate, never "no symbols". -VerifyGates [known-python-dll] runs the gate's
own positive and negative controls (PE header check, 0-byte binary rejection, 0-byte
lib/cycles/ba-cycles-worker.exe and missing-resource rejection, tree-scan Python payload detection
and symbol/dependency matchers, plus an optional known-Python DLL when passed or set via
BA_PYTHON_CONTROL).

CI signs between building and packing: -StageOnly leaves <out>/stage/<name>/ unsigned and
prints it; sign the staged files that need it (bin/ba.exe, lib/edit/ba_media.dll, lib/cycles/ba-cycles-worker.exe), then -Pack
re-verifies and zips the tree. A plain run does both, staging in a temp dir. Works in Windows
PowerShell 5.1 and pwsh 7.

.PARAMETER Out
Output directory (created if missing).

.PARAMETER Version
Release version; defaults to RELEASE_VERSION.

.PARAMETER NativeDir
The native bundle directory (<prefix> or <prefix>\lib from tools/ci-build-native.ps1); defaults
to BAKU_NATIVE_DIR, else $HOME\opt\baku-native.

.PARAMETER Platform
windows-x64 (default); any other value is refused.

.PARAMETER StageOnly
Build, stage into <out>/stage/<name>, verify, and stop.

.PARAMETER Pack
Verify and zip an already staged <out>/stage/<name> (after signing).

.PARAMETER VerifyGates
Run the gate's positive and negative controls instead of building. With a value (or
BA_PYTHON_CONTROL), that DLL is checked as a binary-level positive control.

.EXAMPLE
tools/release-build.ps1 C:\dist

.EXAMPLE
tools/release-build.ps1 C:\dist -StageOnly
# sign C:\dist\stage\baku-0.4.30-windows-x64\bin\ba.exe (plus ba_media.dll and ba-cycles-worker.exe)
tools/release-build.ps1 C:\dist -Pack

.EXAMPLE
tools/release-build.ps1 -VerifyGates
#>
[CmdletBinding()]
param(
    [string] $Out,

    [string] $Version = $env:RELEASE_VERSION,

    [string] $NativeDir = $env:BAKU_NATIVE_DIR,

    [string] $Platform = 'windows-x64',

    [switch] $StageOnly,

    [switch] $Pack,

    [switch] $BloodHost,

    [switch] $VerifyGates
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

trap {
    [Console]::Error.WriteLine("release-build: $($_.Exception.Message)")
    exit 1
}

function Stop-Build([string] $Message) {
    [Console]::Error.WriteLine("release-build: $Message")
    exit 1
}

. "$PSScriptRoot\build-edit-codecs.ps1"

# A DLL the loader finds without the package: System32, its downlevel folder, or an API set
# (a virtual DLL name the loader maps through the schema, with no file of its own).
function Test-SystemDll([string] $Name) {
    if ($Name -match '^(api|ext)-ms-') { return $true }
    $system32 = [IO.Path]::Combine($env:SystemRoot, 'System32')
    if (Test-Path -LiteralPath ([IO.Path]::Combine($system32, $Name)) -PathType Leaf) { return $true }
    if (Test-Path -LiteralPath ([IO.Path]::Combine($system32, 'downlevel', $Name)) -PathType Leaf) {
        return $true
    }
    return $false
}

# ---- The Python-free gate ----------------------------------------------------------------------

# MSVC mangles a boost::python symbol as ?arg_to_python_base@...@python@pxr_boost@... (hence
# @python@), and the CPython C API keeps its C linkage and is exported undecorated. Neither a bare
# `python` substring nor a bare `py_` is used: they flag lookalike identifiers such as
# GARCH_GL_ARB_copy_buffer or copy_buffer_get.
$PyExportPattern = '(?i)^(Py_|_Py[A-Z_]|PyObject|PyInit_|PyType_|PyLong_|PyErr_|PyGIL|BPY_)|@python@|boost.*python'
$PyDependentPattern = '(?i)^python[0-9]*\.dll$'

function Test-PeImage([string] $Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $length = (Get-Item -LiteralPath $Path).Length
    if ($length -lt 0x40) { return $false }
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try {
        $reader = [System.IO.BinaryReader]::new($stream)
        if ($reader.ReadByte() -ne 0x4D -or $reader.ReadByte() -ne 0x5A) { return $false }
        $stream.Position = 0x3C
        $offset = $reader.ReadInt32()
        if ($offset -lt 0x40 -or $offset -gt ($length - 4)) { return $false }
        $stream.Position = $offset
        $signature = $reader.ReadBytes(4)
        return ($signature.Length -eq 4 -and $signature[0] -eq 0x50 -and $signature[1] -eq 0x45 -and
            $signature[2] -eq 0 -and $signature[3] -eq 0)
    } finally {
        $stream.Dispose()
    }
}

function Invoke-Dumpbin([string] $Argument, [string] $Path) {
    # dumpbin takes /dependents and /exports with the slash; a bare word is read as an input file.
    $output = & dumpbin.exe /nologo "/$Argument" $Path 2>&1
    if ($LASTEXITCODE -ne 0) { throw "dumpbin /$Argument failed on $Path (exit $LASTEXITCODE)" }
    return $output
}

function Get-PeDependents([string] $Path) {
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($line in (Invoke-Dumpbin 'dependents' $Path)) {
        $text = ([string] $line).Trim()
        if ($text -match '^Dump of file') { continue }
        if ($text -match '^(.+\.dll)$') {
            $name = $Matches[1]
            if ($name -match '[\\/]') { $name = $name.Substring($name.LastIndexOfAny([char[]] @('\', '/')) + 1) }
            $names.Add($name)
        }
    }
    return , $names
}

function Get-PeExports([string] $Path) {
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($line in (Invoke-Dumpbin 'exports' $Path)) {
        if (([string] $line) -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$') {
            $names.Add($Matches[1])
        }
    }
    return , $names
}

function Get-PythonEvidence([string] $Path) {
    $evidence = New-Object System.Collections.Generic.List[string]
    $leaf = Split-Path -Leaf $Path
    foreach ($dependent in (Get-PeDependents $Path)) {
        if ($dependent -match $PyDependentPattern) { $evidence.Add("$leaf imports $dependent") }
    }
    $hits = @((Get-PeExports $Path) | Where-Object { $_ -match $PyExportPattern })
    if ($hits.Count -gt 0) {
        $evidence.Add(("{0} exports {1} CPython/boost::python symbol(s), e.g. {2}" -f $leaf, $hits.Count, $hits[0]))
    }
    return , $evidence
}

# Every .dll/.exe in the package, wherever it is: valid PE image, no python3*.dll import, no
# CPython/boost::python export. Returns how many PE files were inspected so that "nothing
# inspected" can never pass.
function Get-BinaryFindings([string] $Package, [System.Collections.Generic.List[string]] $Findings) {
    $checked = 0
    $binaries = @(Get-ChildItem -LiteralPath $Package -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -eq '.dll' -or $_.Extension -eq '.exe' })
    foreach ($file in $binaries) {
        $relative = $file.FullName.Substring($Package.Length + 1)
        $checked++
        if (-not (Test-PeImage $file.FullName)) { $Findings.Add("$relative is not a PE image"); continue }
        foreach ($dependent in (Get-PeDependents $file.FullName)) {
            if ($dependent -match $PyDependentPattern) { $Findings.Add("$relative imports $dependent") }
        }
        $hits = @((Get-PeExports $file.FullName) | Where-Object { $_ -match $PyExportPattern })
        if ($hits.Count -gt 0) {
            $Findings.Add(("{0} exports {1} CPython/boost::python symbol(s), e.g. {2}" -f $relative, $hits.Count, $hits[0]))
        }
    }
    return $checked
}

# The CLI bundle ships one unified ba.exe (with blood/ba-daemon and blood/ba-ffi linked statically).
# Neither a separate ba-daemon binary nor ba_ffi.dll / ba_ffi.dll.lib may appear in it.
function Get-FfiFindings([string] $Package, [System.Collections.Generic.List[string]] $Findings) {
    $stray = @(Get-ChildItem -LiteralPath $Package -Recurse -Force -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -like 'ba_ffi.*' -or $_.Name -like 'libba_ffi*'
        })
    foreach ($item in $stray) {
        $Findings.Add("unexpected SDK library in CLI package: $($item.FullName.Substring($Package.Length + 1))")
    }
    $strayDaemon = @(Get-ChildItem -LiteralPath $Package -Recurse -Force -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -eq 'ba-daemon' -or $_.Name -like 'ba-daemon.*'
        })
    foreach ($item in $strayDaemon) {
        $Findings.Add("unexpected separate daemon binary in CLI package: $($item.FullName.Substring($Package.Length + 1))")
    }
}

# No Python payload anywhere: no interpreter directory, no Python source or caches. The single
# exemption is the SPDX license text.
function Get-PayloadFindings([string] $Package, [System.Collections.Generic.List[string]] $Findings) {
    $payload = @(Get-ChildItem -LiteralPath $Package -Recurse -Force -ErrorAction SilentlyContinue | Where-Object {
            $relative = $_.FullName.Substring($Package.Length + 1)
            if ($relative -eq 'lib\license\spdx\Python-2.0.txt' -or $relative -eq 'license\spdx\Python-2.0.txt') {
                return $false
            }
            if ($_.PSIsContainer -and $_.Name -eq 'python') {
                return $true
            }
            return ($_.Extension -eq '.py' -or $_.Extension -eq '.pyc' -or $_.Extension -eq '.pyo' -or
                $_.Name -eq '__pycache__' -or $_.Name -like 'python3*' -or $_.Name -like 'libpython*')
        })
    foreach ($item in $payload) {
        $Findings.Add("Python payload in the package: $($item.FullName.Substring($Package.Length + 1))")
    }
}

# The standalone Cycles worker in lib\cycles: the executable and what it loads at runtime, no
# Blender shared libraries, no link, and a closure of its own. Each PE file is x64 and imports
# only what sits beside it or in Windows. The package scan covers Python for these files like any
# other.
function Get-CyclesFindings([string] $Dir, [System.Collections.Generic.List[string]] $Findings) {
    foreach ($relative in @('ba-cycles-worker.exe', 'colormanagement\config.ocio',
            'lib\kernel_optix.ptx.zst', 'OpenImageDenoise_device_cpu.dll')) {
        $item = Get-Item -LiteralPath ([IO.Path]::Combine($Dir, $relative)) -ErrorAction SilentlyContinue
        if (-not $item -or $item.PSIsContainer -or $item.Length -eq 0) { $Findings.Add("no lib\cycles\$relative") }
    }
    $bloodItem = Get-Item -LiteralPath ([IO.Path]::Combine($Dir, 'ba-blood-cycles-worker.exe')) -ErrorAction SilentlyContinue
    if ($bloodItem -and ($bloodItem.PSIsContainer -or $bloodItem.Length -eq 0)) {
        $Findings.Add('lib\cycles\ba-blood-cycles-worker.exe is empty or not a file')
    }
    $kernels = [IO.Path]::Combine($Dir, 'lib')
    $hasKernelsDir = Test-Path -LiteralPath $kernels -PathType Container
    foreach ($pattern in @('kernel_sm_*.cubin.zst', 'kernel_compute_*.ptx.zst', 'kernel_optix*.ptx.zst')) {
        $found = @(if ($hasKernelsDir) {
                Get-ChildItem -LiteralPath $kernels -Filter $pattern -File -ErrorAction SilentlyContinue
            })
        if ($found.Count -eq 0) {
            $Findings.Add("no Cycles kernels $pattern in lib\cycles\lib")
        }
    }
    foreach ($item in @(Get-ChildItem -LiteralPath $Dir -Recurse -Force -ErrorAction SilentlyContinue)) {
        $relative = 'lib\cycles\' + $item.FullName.Substring($Dir.Length + 1)
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            $Findings.Add("$relative is a link")
            continue
        }
        if ($item.Name -match '^(lib)?(baku|bf_|blender|usd_)') {
            $Findings.Add("$relative is a Blender shared library")
        }
        if ($item.PSIsContainer -or $item.Extension -notin '.exe', '.dll') { continue }
        if (-not (Test-PeImage $item.FullName)) {
            $Findings.Add("$relative is not a PE image")
            continue
        }
        $headers = & dumpbin.exe /nologo /headers /dependents $item.FullName
        if ($LASTEXITCODE -or !($headers -match '^\s*8664 machine ')) {
            $Findings.Add("$relative is not a readable x64 PE file")
            continue
        }
        foreach ($line in $headers) {
            if ($line -notmatch '^\s+(\S+\.dll)\s*$') { continue }
            $import = $Matches[1]
            if ($import -match '^(lib)?(baku|bf_|blender|python|usd_)|[\\/:]') {
                $Findings.Add("$relative imports $import")
            } elseif ($item.Name -match 'OpenImageDenoise_device_(cuda|hip|sycl)' -and $import -match '^(nvcuda|amdhip64.*|ze_loader)\.dll$') {
                continue
            } elseif (-not (Test-Path -LiteralPath ([IO.Path]::Combine($item.DirectoryName, $import)) -PathType Leaf) -and
                    ($import -match '^(vcruntime|msvcp|concrt|vccorlib|vcomp)\d' -or -not (Test-SystemDll $import))) {
                $Findings.Add("$relative needs $import beside it")
            }
        }
    }
}

# ---- Verification -----------------------------------------------------------------------------

# The gates: required files and the skill, the vendored ufbx license, lib\edit\ba_media.dll,
# lib\cycles (worker, OCIO, OIDN CPU plugin, GPU kernels and self-contained PE closure), the
# imports of every binary in bin/ (present in bin/ or on Windows, never a path, and the MSVC
# runtime app-local), the Python-free gate over the whole package, and the version ba, `ba daemon
# serve` and ba-cycles-worker report when only the system directories are on PATH.
function Test-Package([string] $Package, [string] $Version) {
    $bin = [IO.Path]::Combine($Package, 'bin')
    $bad = New-Object System.Collections.Generic.List[string]
    # Both -StageOnly and -Pack must reject an absent, stale or invalid edit DLL.
    Test-EditCodecs $Package

    foreach ($relative in @('LICENSE', 'THIRD_PARTY_NOTICES.md', 'bin/ba.exe',
            'lib/edit/ba_media.dll', 'lib/license/ufbx-write-LICENSE.txt',
            'lib/license/LICENSE-DejaVu.txt', 'lib/license/THIRD_PARTY_NOTICES.md',
            'skills/baku/SKILL.md', 'bindings/blood/film.blood')) {
        $item = Get-Item -LiteralPath ([IO.Path]::Combine($Package, $relative)) -ErrorAction SilentlyContinue
        if (-not $item -or $item.PSIsContainer -or $item.Length -eq 0) {
            $bad.Add("no $relative")
        }
    }
    Get-FfiFindings $Package $bad
    foreach ($relative in @('lib/cycles', 'lib/edit')) {
        if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($Package, $relative)) -PathType Container)) {
            $bad.Add("no $relative")
        }
    }

    foreach ($item in @(Get-ChildItem -LiteralPath $Package -Recurse -Force -ErrorAction SilentlyContinue)) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            $bad.Add("$($item.FullName.Substring($Package.Length + 1)) is a link")
        }
    }

    # MSVC reports both regular and delay-load imports. Check every shipped binary in bin/.
    $binaries = @(Get-ChildItem -LiteralPath $bin -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in '.exe', '.dll' })
    $checked = 0
    foreach ($file in $binaries) {
        if ($file.Name -match '^(lib)?(baku|bf_|blender|usd_)') {
            $bad.Add("bin/$($file.Name) is a Blender shared library")
        }
        $headers = & dumpbin.exe /nologo /headers /dependents $file.FullName
        if ($LASTEXITCODE -or !($headers -match '^\s*8664 machine ')) {
            $bad.Add("$($file.Name) is not a readable x64 PE file")
            continue
        }
        $checked++
        foreach ($line in $headers) {
            $import = $line.Trim()
            if ($import -match '^Dump of file ' -or $import -notmatch '\.dll$') { continue }
            if ($import -match '^(lib)?(ba_ffi|baku|bf_|blender|python|usd_)|[\\/:]') {
                $bad.Add("$($file.Name) imports $import")
            } elseif (!(Test-Path -LiteralPath "$bin\$import" -PathType Leaf) -and
                    ($import -match '^(vcruntime|msvcp|concrt|vccorlib|vcomp)\d' -or !(Test-SystemDll $import))) {
                $bad.Add("$($file.Name) needs $import in bin/")
            }
        }
    }

    $cycles = [IO.Path]::Combine($Package, 'lib', 'cycles')
    $worker = [IO.Path]::Combine($cycles, 'ba-cycles-worker.exe')
    Get-CyclesFindings $cycles $bad
    $cyclesLib = [IO.Path]::Combine($cycles, 'lib')
    $kernelCount = @(if (Test-Path -LiteralPath $cyclesLib -PathType Container) {
            Get-ChildItem -LiteralPath $cyclesLib -Filter 'kernel_*' -File -ErrorAction SilentlyContinue
        }).Count

    # The Python-free gate: every PE file in the package and the whole tree.
    $peChecked = Get-BinaryFindings $Package $bad
    Get-PayloadFindings $Package $bad
    if ($peChecked -lt 5) {
        $bad.Add("only $peChecked PE file(s) inspected in the package (at least 5 required, including ba_media.dll and ba-cycles-worker.exe)")
    }

    $problems = $bad.ToArray()
    if ($problems.Count -gt 0) {
        $first = $problems | Select-Object -Unique | Select-Object -First 40
        Stop-Build ("the package is not complete, relocatable or portable:`n  " + ($first -join "`n  "))
    }

    Write-Output ("Checked {0} PE files in bin/: x64, imports resolve to bin/ or Windows, none absolute." -f $checked)
    Write-Output ("Cycles kernels: {0} files in lib/cycles/lib." -f $kernelCount)
    Write-Output ("No CPython: {0} PE files inspected in the package; lib/cycles and lib/edit/ba_media.dll verified; no python3*.dll import, no CPython/boost::python export, no .py/.pyc/.pyo/python/__pycache__." -f $peChecked)
    Write-Output "Vendored licenses: lib/license/ufbx-write-LICENSE.txt, lib/license/LICENSE-DejaVu.txt, lib/license/THIRD_PARTY_NOTICES.md."

    # The packed binaries, with only the system directories on PATH: ba (CLI and `ba daemon serve`)
    # and ba-cycles-worker must resolve all runtime DLLs from the package itself.
    $savedPath = $env:PATH
    try {
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        $reported = (& ([IO.Path]::Combine($bin, 'ba.exe')) --version | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) { Stop-Build "packed ba --version exited $LASTEXITCODE" }
        $daemon = (& ([IO.Path]::Combine($bin, 'ba.exe')) daemon serve --help | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) { Stop-Build "packed 'ba daemon serve --help' exited $LASTEXITCODE" }
        $workerReport = (& $worker --version --features | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) { Stop-Build "packed ba-cycles-worker --version exited $LASTEXITCODE" }
        Write-Output $workerReport
        $bloodWorker = [IO.Path]::Combine($cycles, 'ba-blood-cycles-worker.exe')
        if (Test-Path -LiteralPath $bloodWorker -PathType Leaf) {
            $bloodReport = (& $bloodWorker --version --features | Out-String).Trim()
            if ($LASTEXITCODE -ne 0) { Stop-Build "packed ba-blood-cycles-worker --version exited $LASTEXITCODE" }
            Write-Output $bloodReport
        }
    } finally {
        $env:PATH = $savedPath
    }
    if ($reported -match '-dirty') {
        Stop-Build "ba --version says '$reported': the packed binary is a dirty build, not this release"
    }
    if ($reported -ne "ba $Version" -and -not $reported.StartsWith("ba $Version ")) {
        Stop-Build "ba --version says '$reported', not ba $Version"
    }
    $daemonFirst = ($daemon -split "`r?`n")[0]
    if ($daemonFirst -ne "ba-daemon $Version") {
        Stop-Build "'ba daemon serve --help' says '$daemonFirst', not ba-daemon $Version"
    }
    Write-Output $reported
}

# ---- Positive and negative controls for the gate itself ---------------------------------------

function Invoke-VerifyGates([string] $Control) {
    $failures = 0
    Write-Output "release-build -VerifyGates: controls for the Python-free gate (windows-x64)"

    # The PE check itself, against a text file: the binary controls below must fail because
    # the files are empty images, never because the check cannot read anything at all.
    $peOk = Test-PeImage ([IO.Path]::Combine($PSScriptRoot, 'msvc.ps1'))
    if (-not $peOk) {
        Write-Output '  ok: the PE check rejects a text file with a .ps1 name'
    } else {
        Write-Output '  FAILED: the PE check accepted a text file'
        $failures++
    }

    # Negative control: 0-byte fake executables and edit library in a package tree.
    $fake = [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-gate-$([guid]::NewGuid().ToString('N'))")
    $fakeBin = [IO.Path]::Combine($fake, 'bin')
    $fakeEdit = [IO.Path]::Combine($fake, 'lib', 'edit')
    New-Item -ItemType Directory -Force -Path $fakeBin, $fakeEdit | Out-Null
    try {
        foreach ($path in @(
                ([IO.Path]::Combine($fakeBin, 'ba.exe')),
                ([IO.Path]::Combine($fakeBin, 'ba-daemon.exe')),
                ([IO.Path]::Combine($fakeEdit, 'ba_media.dll'))
            )) {
            [IO.File]::WriteAllBytes($path, [byte[]] @())
        }
        $findings = New-Object System.Collections.Generic.List[string]
        $inspected = Get-BinaryFindings $fake $findings
        if ($inspected -ne 3 -or $findings.Count -lt 3) {
            Write-Output ("  FAILED: three 0-byte fake binaries produced only {0}/3 PE finding(s)" -f $findings.Count)
            $failures++
        } else {
            Write-Output ("  ok: 0-byte fake ba.exe, ba-daemon.exe and lib\edit\ba_media.dll rejected ({0} PE finding(s))" -f $findings.Count)
        }
        [IO.File]::WriteAllBytes([IO.Path]::Combine($fakeBin, 'ba_ffi.dll'), [byte[]] @())
        [IO.File]::WriteAllBytes([IO.Path]::Combine($fake, 'lib', 'ba_ffi.dll.lib'), [byte[]] @())
        $ffiFindings = New-Object System.Collections.Generic.List[string]
        Get-FfiFindings $fake $ffiFindings
        if ($ffiFindings.Count -ne 3) {
            Write-Output ("  FAILED: stray ba_ffi.dll/ba_ffi.dll.lib/ba-daemon.exe produced {0}/3 finding(s)" -f $ffiFindings.Count)
            $failures++
        } else {
            Write-Output '  ok: stray ba_ffi.dll, ba_ffi.dll.lib and ba-daemon.exe rejected from CLI package'
        }
    } finally {
        Remove-Item -LiteralPath $fake -Recurse -Force -ErrorAction SilentlyContinue
    }

    # Negative control: a lib\cycles whose worker is a 0-byte file, that lacks its resources, and
    # that holds a decoy Blender shared library.
    $fake = [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-cycles-$([guid]::NewGuid().ToString('N'))")
    New-Item -ItemType Directory -Force -Path $fake | Out-Null
    try {
        [IO.File]::WriteAllBytes([IO.Path]::Combine($fake, 'ba-cycles-worker.exe'), [byte[]] @())
        [IO.File]::WriteAllBytes([IO.Path]::Combine($fake, 'bf_blenkernel.dll'), [byte[]] @())
        $findings = New-Object System.Collections.Generic.List[string]
        Get-CyclesFindings $fake $findings
        $blenderFlagged = @($findings | Where-Object { $_ -match 'Blender shared library' }).Count
        if ($findings.Count -lt 6 -or $blenderFlagged -lt 1) {
            Write-Output ("  FAILED: an invalid lib\cycles produced {0}/6 finding(s) ({1}/1 Blender library finding)" -f $findings.Count, $blenderFlagged)
            $failures++
        } else {
            Write-Output ("  ok: lib\cycles with a 0-byte worker, missing resources and a Blender shared library rejected ({0} finding(s))" -f $findings.Count)
        }
    } finally {
        Remove-Item -LiteralPath $fake -Recurse -Force -ErrorAction SilentlyContinue
    }

    # Tree-scan control: a Python payload must be flagged, and the SPDX license text exempt.
    $tree = [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-tree-$([guid]::NewGuid().ToString('N'))")
    try {
        foreach ($dir in @('lib\python', 'lib\__pycache__', 'lib\license\spdx')) {
            New-Item -ItemType Directory -Force -Path ([IO.Path]::Combine($tree, $dir)) | Out-Null
        }
        $fixture = @{
            'lib\mod.py' = ''
            'lib\__pycache__\mod.cpython-313.pyc' = ''
            'lib\python\python3.dll' = ''
            'lib\license\spdx\Python-2.0.txt' = ''
        }
        foreach ($relative in $fixture.Keys) {
            [IO.File]::WriteAllText([IO.Path]::Combine($tree, $relative), $fixture[$relative])
        }
        $findings = New-Object System.Collections.Generic.List[string]
        Get-PayloadFindings $tree $findings
        if ($findings.Count -lt 5) {
            Write-Output ("  FAILED: the tree scan found {0}/5 expected Python payload findings" -f $findings.Count)
            $failures++
        } else {
            Write-Output ("  ok: the tree scan flags {0} Python payloads (interpreter tree, .py, .pyc, __pycache__, python3.dll)" -f $findings.Count)
        }
        if (@($findings | Where-Object { $_ -match 'Python-2\.0\.txt' }).Count -gt 0) {
            Write-Output '  FAILED: the tree scan flagged the exempt SPDX license text'
            $failures++
        } else {
            Write-Output '  ok: the tree scan exempts lib/license/spdx/Python-2.0.txt'
        }
    } finally {
        Remove-Item -LiteralPath $tree -Recurse -Force -ErrorAction SilentlyContinue
    }

    # Symbol and dependency matcher controls: known Python names must be caught, lookalikes must not.
    $pythonNames = @('Py_Initialize', '_PyImport_ImportModule', 'PyInit__foo', 'BPY_app_agent',
        'boost_python_module_init', '?arg_to_python_base@detail@converter@python@pxr_boost@@QEAA@XZ')
    $caught = @($pythonNames | Where-Object { $_ -match $PyExportPattern })
    if ($caught.Count -lt $pythonNames.Count) {
        Write-Output ("  FAILED: the symbol matcher caught {0}/{1} known Python/boost::python names" -f $caught.Count, $pythonNames.Count)
        $failures++
    } else {
        Write-Output ("  ok: the symbol matcher flags all {0} known CPython/boost::python names" -f $pythonNames.Count)
    }
    $lookalikes = @('GARCH_GL_ARB_copy_buffer', 'copy_buffer_get', 'numpy_init', 'avcodec_version')
    $flagged = @($lookalikes | Where-Object { $_ -match $PyExportPattern })
    if ($flagged.Count -gt 0) {
        Write-Output ("  FAILED: the symbol matcher flagged {0} non-Python name(s): {1}" -f $flagged.Count, ($flagged -join ', '))
        $failures++
    } else {
        Write-Output '  ok: the symbol matcher leaves non-Python names alone (copy_buffer, numpy_init, avcodec_version)'
    }
    if (('python313.dll' -match $PyDependentPattern) -and ('python3.dll' -match $PyDependentPattern) -and
        -not ('avcodec-62.dll' -match $PyDependentPattern)) {
        Write-Output '  ok: the dependency matcher flags python3*.dll and ignores non-Python DLLs'
    } else {
        Write-Output '  FAILED: the dependency matcher did not classify python3*.dll vs avcodec-62.dll'
        $failures++
    }

    # Optional binary-level positive control when passed on the command line or via BA_PYTHON_CONTROL.
    if ([string]::IsNullOrWhiteSpace($Control) -and $env:BA_PYTHON_CONTROL) {
        $Control = $env:BA_PYTHON_CONTROL
    }
    if (-not [string]::IsNullOrWhiteSpace($Control)) {
        if (-not (Test-Path -LiteralPath $Control -PathType Leaf)) {
            Write-Output "  FAILED: the positive control $Control does not exist"
            $failures++
        } elseif (-not (Test-PeImage $Control)) {
            Write-Output "  FAILED: the positive control $Control is not a PE image"
            $failures++
        } else {
            . "$PSScriptRoot\msvc.ps1"
            $evidence = Get-PythonEvidence $Control
            $deps = @($evidence | Where-Object { $_ -match ' imports python' })
            $syms = @($evidence | Where-Object { $_ -match 'exports' })
            if ($evidence.Count -eq 0) {
                Write-Output "  FAILED: the gate passed the known-Python control $Control (it must fail closed)"
                $failures++
            } else {
                Write-Output ("  ok: positive control {0} caught ({1} Python dependenc(ies), {2} symbol finding(s))" -f $Control, $deps.Count, $syms.Count)
                Write-Output ("      {0}" -f ($evidence -join '; '))
            }
        }
    } else {
        Write-Output '  note: pass a known-Python DLL (or set BA_PYTHON_CONTROL) to run the binary-level positive control'
    }

    if ($failures -ne 0) {
        Stop-Build "-VerifyGates: $failures control(s) FAILED"
    }
    Write-Output 'release-build -VerifyGates: all controls passed; the gate fails closed'
}

# ---- Archive ----------------------------------------------------------------------------------

function New-Archive([string] $Package, [string] $Out) {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    $name = Split-Path -Leaf $Package
    $archive = [IO.Path]::Combine($Out, "$name.zip")
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }

    $files = @(Get-ChildItem -LiteralPath $Package -Recurse -File -Force |
        Sort-Object -Property FullName)
    $zip = [IO.Compression.ZipFile]::Open($archive, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in $files) {
            $relative = $file.FullName.Substring($Package.Length + 1).Replace('\', '/')
            [void] [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, $file.FullName, $relative, [IO.Compression.CompressionLevel]::Optimal)
        }
    } finally {
        $zip.Dispose()
    }
    return $archive
}

# ---- Main -------------------------------------------------------------------------------------

if ($StageOnly -and $Pack) {
    [Console]::Error.WriteLine('usage: use -StageOnly or -Pack, not both')
    exit 2
}
if ($Platform -ne 'windows-x64') {
    Stop-Build "unknown platform $Platform (only windows-x64)"
}

if ($VerifyGates) {
    # The value of -VerifyGates lands in the first positional parameter, so `-VerifyGates <dll>`
    # and a bare `-VerifyGates` both work.
    $control = $Out
    if ($control -and $control -notmatch '\.dll$') { $control = '' }
    Invoke-VerifyGates $control
    exit 0
}

if ([Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    Stop-Build "build $Platform on Windows"
}
if (-not ([Environment]::Is64BitOperatingSystem -and [Environment]::Is64BitProcess)) {
    Stop-Build 'run 64-bit PowerShell on 64-bit Windows'
}
if ([string]::IsNullOrWhiteSpace($env:SystemRoot)) {
    Stop-Build 'SystemRoot is not set'
}

. "$PSScriptRoot\msvc.ps1"

if ([string]::IsNullOrWhiteSpace($Out)) {
    [Console]::Error.WriteLine('usage: tools/release-build.ps1 <out> [-StageOnly | -Pack]')
    [Console]::Error.WriteLine('       tools/release-build.ps1 -VerifyGates [known-python-dll]')
    exit 2
}
if ([string]::IsNullOrWhiteSpace($Version)) {
    Stop-Build 'set RELEASE_VERSION'
}
if ($Version -notmatch '^[0-9A-Za-z][0-9A-Za-z.-]*$') {
    Stop-Build "version '$Version' has characters a file name cannot hold"
}

$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$root = Split-Path -Parent $PSScriptRoot
$name = "baku-$Version-$Platform"
$stage = [IO.Path]::Combine($Out, 'stage', $name)
$temporary = $null

try {
    if (-not $Pack) {
        # Only staging needs the native bundle; -Pack works on a runner that has just the staged tree.
        if ([string]::IsNullOrWhiteSpace($NativeDir)) {
            if ([string]::IsNullOrWhiteSpace($HOME)) {
                Stop-Build 'set BAKU_NATIVE_DIR (no HOME for the default)'
            }
            $NativeDir = [IO.Path]::Combine($HOME, 'opt', 'baku-native')
        }
        $NativeDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($NativeDir)
        if (Test-Path -LiteralPath ([IO.Path]::Combine($NativeDir, 'lib', 'cycles')) -PathType Container) {
            $nativePrefix = $NativeDir
            $nativeLib = [IO.Path]::Combine($NativeDir, 'lib')
        } elseif (Test-Path -LiteralPath ([IO.Path]::Combine($NativeDir, 'cycles')) -PathType Container) {
            $nativeLib = $NativeDir
            $nativePrefix = Split-Path -Parent $NativeDir
        } else {
            Stop-Build "no lib/cycles in $NativeDir (set BAKU_NATIVE_DIR to the ci-build-native.ps1 prefix)"
        }
        $nativeBin = [IO.Path]::Combine($nativePrefix, 'bin')
        if (-not (Test-Path -LiteralPath $nativeBin -PathType Container)) {
            Stop-Build "no bin/ in $nativePrefix (set BAKU_NATIVE_DIR to the ci-build-native.ps1 prefix)"
        }
        foreach ($dll in @('avcodec-62.dll', 'avformat-62.dll', 'avutil-60.dll', 'swresample-6.dll', 'swscale-9.dll', 'aom.dll')) {
            if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($nativeBin, $dll)) -PathType Leaf)) {
                Stop-Build "no $dll in $nativeBin (set BAKU_NATIVE_DIR to the ci-build-native.ps1 prefix)"
            }
        }

        $bloodSdk = [IO.Path]::Combine($root, 'bindings', 'blood')
        if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($bloodSdk, 'SKILL.md')) -PathType Leaf)) {
            Stop-Build "no bindings/blood/SKILL.md in $root"
        }
        if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($bloodSdk, 'film.blood')) -PathType Leaf)) {
            Stop-Build "no bindings/blood/film.blood in $root"
        }
        # Vendored third-party attribution ships with every archive.
        $ufbxLicense = [IO.Path]::Combine($root, 'blood', 'ufbx-write', 'LICENSE-ufbx.txt')
        if (-not (Test-Path -LiteralPath $ufbxLicense -PathType Leaf)) {
            Stop-Build 'vendored ufbx license missing: blood/ufbx-write/LICENSE-ufbx.txt'
        }
        $dejaVuLicense = [IO.Path]::Combine($root, 'blood', 'ba-blend', 'LICENSE-DejaVu.txt')
        if (-not (Test-Path -LiteralPath $dejaVuLicense -PathType Leaf)) {
            Stop-Build 'vendored DejaVu license missing: blood/ba-blend/LICENSE-DejaVu.txt'
        }
        $noticesFile = [IO.Path]::Combine($root, 'THIRD_PARTY_NOTICES.md')
        if (-not (Test-Path -LiteralPath $noticesFile -PathType Leaf)) {
            Stop-Build 'third-party notices missing: THIRD_PARTY_NOTICES.md'
        }

        $stageParent = if ($StageOnly) { [IO.Path]::Combine($Out, 'stage') } else {
            [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-release-$([guid]::NewGuid().ToString('N'))")
        }
        if (-not $StageOnly) { $temporary = $stageParent }
        New-Item -ItemType Directory -Force -Path $stageParent | Out-Null

        $package = [IO.Path]::Combine($stageParent, $name)
        if (Test-Path -LiteralPath $package) { Remove-Item -LiteralPath $package -Recurse -Force }
        foreach ($dir in @('bin', 'lib', 'skills')) {
            New-Item -ItemType Directory -Force -Path ([IO.Path]::Combine($package, $dir)) | Out-Null
        }

        $bloodBin = if ($env:BLOOD) { $env:BLOOD } else { $env:BA_BLOOD_BIN }
        $env:BAKU_VERSION = $Version
        # Releases always build the pure-Blood binaries. -BloodHost stays accepted as a no-op
        # flag for older callers of this script.
        $bloodTmp = [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-blood-host-$([guid]::NewGuid().ToString('N'))")
        try {
            if ([string]::IsNullOrWhiteSpace($bloodBin)) {
                $bloodInstall = [IO.Path]::Combine($bloodTmp, 'toolchain')
                $bloodBin = (& ([IO.Path]::Combine($PSScriptRoot, 'ci-install-blood.ps1')) $bloodInstall | Out-String).Trim()
                if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($bloodBin)) {
                    Stop-Build "ci-install-blood.ps1 failed (exit $LASTEXITCODE)"
                }
            }
            $hostOut = [IO.Path]::Combine($bloodTmp, 'host')
            $savedFrozen = $env:BLOOD_FROZEN
            try {
                $env:BLOOD_FROZEN = '1'
                & ([IO.Path]::Combine($PSScriptRoot, 'build-blood-host.ps1')) -Out $hostOut -Blood $bloodBin -NoLib
                if ($LASTEXITCODE -ne 0) {
                    Stop-Build "build-blood-host.ps1 failed (exit $LASTEXITCODE)"
                }
            } finally {
                $env:BLOOD_FROZEN = $savedFrozen
            }
            $srcBa = [IO.Path]::Combine($hostOut, 'bin', 'ba.exe')
            if (-not (Test-Path -LiteralPath $srcBa -PathType Leaf)) {
                Stop-Build 'build-blood-host.ps1 produced no bin\ba.exe'
            }
            Copy-Item -LiteralPath $srcBa -Destination ([IO.Path]::Combine($package, 'bin')) -Force
        } finally {
            if (Test-Path -LiteralPath $bloodTmp) {
                Remove-Item -LiteralPath $bloodTmp -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        # FFmpeg 8 and MSVC CRT runtime DLLs beside the executables.
        Get-ChildItem -LiteralPath $nativeBin -File -Filter '*.dll' | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination ([IO.Path]::Combine($package, 'bin')) -Force
        }
        if ($env:VCToolsRedistDir -and -not (Test-Path -LiteralPath ([IO.Path]::Combine($package, 'bin', 'vcruntime140.dll')) -PathType Leaf)) {
            Copy-Item "$env:VCToolsRedistDir\x64\Microsoft.VC143.CRT\vcruntime140*.dll" -Destination ([IO.Path]::Combine($package, 'bin')) -Force
        }
        # The standalone Cycles worker and its runtime closure.
        $cycles = [IO.Path]::Combine($nativeLib, 'cycles')
        Copy-Item -LiteralPath $cycles -Destination ([IO.Path]::Combine($package, 'lib', 'cycles')) -Recurse -Force
        if (-not [string]::IsNullOrWhiteSpace($env:BAKU_BLOOD_CYCLES_WORKER)) {
            $bloodSrc = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:BAKU_BLOOD_CYCLES_WORKER)
            if (-not (Test-Path -LiteralPath $bloodSrc -PathType Leaf)) {
                Stop-Build "BAKU_BLOOD_CYCLES_WORKER not found: $bloodSrc"
            }
            Copy-Item -LiteralPath $bloodSrc -Destination ([IO.Path]::Combine($package, 'lib', 'cycles', 'ba-blood-cycles-worker.exe')) -Force
        }
        # Build or refresh lib\edit\ba_media.dll against the staged FFmpeg DLLs in bin\.
        New-EditCodecs $package
        Copy-Item -LiteralPath ([IO.Path]::Combine($root, 'LICENSE')) -Destination $package -Force
        $skillDst = [IO.Path]::Combine($package, 'skills', 'baku')
        New-Item -ItemType Directory -Force -Path $skillDst | Out-Null
        Copy-Item -LiteralPath ([IO.Path]::Combine($bloodSdk, 'SKILL.md')) -Destination $skillDst -Force
        Copy-Item -LiteralPath ([IO.Path]::Combine($bloodSdk, 'references')) -Destination $skillDst -Recurse -Force
        $bloodDst = [IO.Path]::Combine($package, 'bindings', 'blood')
        New-Item -ItemType Directory -Force -Path $bloodDst | Out-Null
        Get-ChildItem -LiteralPath $bloodSdk -File -Filter '*.blood' | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $bloodDst -Force
        }
        Copy-Item -LiteralPath ([IO.Path]::Combine($bloodSdk, 'SKILL.md')) -Destination $bloodDst -Force
        Copy-Item -LiteralPath ([IO.Path]::Combine($bloodSdk, 'references')) -Destination $bloodDst -Recurse -Force
        Copy-Item -LiteralPath ([IO.Path]::Combine($bloodSdk, 'examples')) -Destination $bloodDst -Recurse -Force
        # Vendored third-party attribution.
        $licenseDir = [IO.Path]::Combine($package, 'lib', 'license')
        New-Item -ItemType Directory -Force -Path $licenseDir | Out-Null
        Copy-Item -LiteralPath $ufbxLicense -Destination ([IO.Path]::Combine($licenseDir, 'ufbx-write-LICENSE.txt')) -Force
        Copy-Item -LiteralPath $dejaVuLicense -Destination ([IO.Path]::Combine($licenseDir, 'LICENSE-DejaVu.txt')) -Force
        Copy-Item -LiteralPath $noticesFile -Destination ([IO.Path]::Combine($licenseDir, 'THIRD_PARTY_NOTICES.md')) -Force
        Copy-Item -LiteralPath $noticesFile -Destination ([IO.Path]::Combine($package, 'THIRD_PARTY_NOTICES.md')) -Force

        Test-Package $package $Version
        if ($StageOnly) {
            Write-Output "Staged $package"
            return
        }
    } else {
        $package = $stage
        if (-not (Test-Path -LiteralPath $package -PathType Container)) {
            Stop-Build "no staged package at $package (run -StageOnly first)"
        }
        if ((Split-Path -Leaf $package) -ne $name) {
            Stop-Build "staged package is $(Split-Path -Leaf $package), not $name"
        }
        Test-Package $package $Version
    }

    $archive = New-Archive $package $Out
    $zipLength = (Get-Item -LiteralPath $archive).Length
    $unpacked = (Get-ChildItem -LiteralPath $package -Recurse -File -Force |
        Measure-Object -Property Length -Sum).Sum
    Write-Output ("{0}: {1:N1} MB ({2:N1} MB unpacked)" -f $archive, ($zipLength / 1MB), ($unpacked / 1MB))
} finally {
    if ($temporary -and (Test-Path -LiteralPath $temporary)) {
        Remove-Item -LiteralPath $temporary -Recurse -Force
    }
}