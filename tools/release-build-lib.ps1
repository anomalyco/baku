#Requires -Version 5.1
# Stage before Azure signing; verify and pack on a fresh, unprivileged runner.
#
# When BAKU_NATIVE_DIR holds lib\cycles\ or cycles\ (<prefix> or <prefix>\lib from
# tools/ci-build-native.ps1), the SDK ships it as lib\cycles\: the standalone
# ba-cycles-worker.exe with its DLLs, kernels and colour management, which bin\ba_ffi.dll finds
# beside its own directory. BAKU_BUNDLE_CYCLES=1 makes an SDK without it an error. Every PE file
# in it must be x64, free of Python and import only what sits beside it or in Windows, and the
# smoke program renders with the bundled worker.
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
if (-not (Get-Command 'clang.exe' -CommandType Application -ErrorAction SilentlyContinue)) {
    $llvmBin = 'C:\Program Files\LLVM\bin'
    if (Test-Path -LiteralPath (Join-Path $llvmBin 'clang.exe') -PathType Leaf) {
        $env:PATH = "$llvmBin;$env:PATH"
    }
}

$root = Split-Path -Parent $PSScriptRoot

function Get-PinnedBloodVersion {
    $toolchain = [IO.Path]::Combine($root, 'tools', 'blood-toolchain.toml')
    if (Test-Path -LiteralPath $toolchain -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $toolchain) {
            if ($line -match '^\s*version\s*=\s*"([^"]*)"') { return $Matches[1] }
        }
    }
    return '0.0.30'
}

function Resolve-Blood([string] $Pinned, [string] $TempDir) {
    $candidates = New-Object System.Collections.Generic.List[string]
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
        $candidatePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($cand)
        if (Test-Path -LiteralPath $candidatePath -PathType Leaf) { return $candidatePath }
    }
    $cmd = Get-Command 'blood.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $installDir = [IO.Path]::Combine($TempDir, 'blood-toolchain')
    $installed = (& ([IO.Path]::Combine($PSScriptRoot, 'ci-install-blood.ps1')) $installDir | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($installed)) {
        throw "blood.exe not found and ci-install-blood.ps1 failed (exit $LASTEXITCODE)"
    }
    return $installed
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
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$name = "baku-lib-$Version-windows-x64"
$temp = Join-Path ([IO.Path]::GetTempPath()) "baku-lib-$([guid]::NewGuid())"
$stage = if ($StageOnly -or $Pack) { Join-Path $Out "stage\$name" } else { Join-Path $temp $name }
$bindings = 'baku.blood', 'package.blood', 'smoke.blood'
$files = @('bin\ba_ffi.dll', 'lib\ba_ffi.dll.lib', 'lib\pkgconfig\baku.pc', 'include\baku.h', 'LICENSE',
    'THIRD_PARTY_NOTICES.md', 'LICENSE-DejaVu.txt')
$files += $bindings | ForEach-Object { "bindings\blood\$_" }
# As tools/release-build.ps1: the CPython C API is exported undecorated, boost::python mangled.
$PyExportPattern = '(?i)^(Py_|_Py[A-Z_]|PyObject|PyInit_|PyType_|PyLong_|PyErr_|PyGIL|BPY_)|@python@|boost.*python'

# The files of lib\cycles, relative to the SDK: the one part of it that is not a fixed list.
function Get-CyclesFiles([string] $Sdk) {
    $dir = Join-Path $Sdk 'lib\cycles'
    if (!(Test-Path -LiteralPath $dir -PathType Container)) { return @() }
    $found = Get-ChildItem -LiteralPath $dir -Recurse -Force -File | ForEach-Object { $_.FullName.Substring($Sdk.Length + 1) }
    return @($found | Sort-Object)
}

# The standalone Cycles worker: the executable and what it loads at runtime, no Blender shared
# libraries or Python, and imports that resolve beside each file or in Windows.
function Test-Cycles([string] $Dir) {
    $bad = New-Object System.Collections.Generic.List[string]
    foreach ($relative in 'ba-cycles-worker.exe', 'colormanagement\config.ocio', 'lib\kernel_optix.ptx.zst',
        'OpenImageDenoise_device_cpu.dll') {
        $item = Get-Item -LiteralPath (Join-Path $Dir $relative) -ErrorAction SilentlyContinue
        if (!$item -or $item.PSIsContainer -or !$item.Length) { $bad.Add("no lib\cycles\$relative") }
    }
    $bloodItem = Get-Item -LiteralPath (Join-Path $Dir 'ba-blood-cycles-worker.exe') -ErrorAction SilentlyContinue
    if ($bloodItem -and ($bloodItem.PSIsContainer -or !$bloodItem.Length)) {
        $bad.Add('lib\cycles\ba-blood-cycles-worker.exe is empty or not a file')
    }
    $checked = 0
    foreach ($item in Get-ChildItem -LiteralPath $Dir -Recurse -Force) {
        $relative = 'lib\cycles\' + $item.FullName.Substring($Dir.Length + 1)
        if ($item.Name -match '^(lib)?(baku|bf_|blender|usd_)') { $bad.Add("$relative is a Blender shared library") }
        if ($item.PSIsContainer -or $item.Extension -notin '.exe', '.dll') { continue }
        $dump = & dumpbin.exe /nologo /headers /dependents /exports $item.FullName
        if ($LASTEXITCODE -or !($dump -match '^\s*8664 machine ')) {
            $bad.Add("$relative is not a readable x64 PE file")
            continue
        }
        $checked++
        foreach ($line in $dump) {
            if ($line -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)' -and $Matches[1] -match $PyExportPattern) {
                $bad.Add("$relative exports $($Matches[1])")
            }
            if ($line -notmatch '^\s+(\S+\.dll)\s*$') { continue }
            $import = $Matches[1]
            if ($import -match '^(lib)?(baku|bf_|blender|python|usd_)|[\\/:]') {
                $bad.Add("$relative imports $import")
            } elseif ($item.Name -match 'OpenImageDenoise_device_(cuda|hip|sycl)' -and $import -match '^(nvcuda|amdhip64.*|ze_loader)\.dll$') {
                continue
            } elseif ($import -notmatch '^(api|ext)-ms-' -and
                !(Test-Path -LiteralPath (Join-Path $item.DirectoryName $import) -PathType Leaf) -and
                ($import -match '^(msvcp|vcruntime|concrt|vccorlib|vcomp)' -or
                    !(Test-Path -LiteralPath "$env:SystemRoot\System32\$import" -PathType Leaf))) {
                $bad.Add("$relative needs $import beside it")
            }
        }
    }
    if ($checked -lt 2) { $bad.Add("only $checked PE file(s) inspected in lib\cycles") }
    if ($bad.Count) {
        throw ("lib\cycles is not complete, portable or Python-free:`n  " + (($bad | Select-Object -First 40) -join "`n  "))
    }
    Write-Output "lib\cycles: $checked PE files x64, Python-free, imports beside them or in Windows."
}

function Test-Sdk([string] $Sdk) {
    $entries = Get-ChildItem -LiteralPath $Sdk -Recurse -Force
    if ($entries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }) {
        throw 'Links are not allowed in the SDK'
    }
    if ($entries | Where-Object { $_.Name -match '\.py|python' }) { throw 'Python payload' }
    $actual = $entries | Where-Object { !$_.PSIsContainer } | ForEach-Object { $_.FullName.Substring($Sdk.Length + 1) }
    # Everything outside lib\cycles is the fixed allowlist; lib\cycles has its own gate.
    $worker = @(Get-CyclesFiles $Sdk)
    $fixed = @($actual | Where-Object { $_ -notin $worker })
    if (Compare-Object $files $fixed -CaseSensitive) { throw 'Unexpected or missing SDK files' }
    if ($worker.Count) {
        Test-Cycles (Join-Path $Sdk 'lib\cycles')
    } elseif ($env:BAKU_BUNDLE_CYCLES -eq '1') {
        throw 'BAKU_BUNDLE_CYCLES=1 needs lib\cycles in the SDK'
    }
    $dll = Join-Path $Sdk 'bin\ba_ffi.dll'
    $headers = & dumpbin.exe /nologo /headers /imports /exports $dll
    if ($LASTEXITCODE -or !($headers -match '8664 machine \(x64\)')) { throw 'Expected an x64 DLL' }
    if ($headers -cmatch '\b_?(Py[A-Z_]|BPY_|boost.*python)' -or $headers -match 'python.*\.dll') {
        throw 'Python symbols or dependencies'
    }
    foreach ($symbol in 'ba_last_error', 'ba_bytes_free', 'ba_scene_new', 'ba_host_api', 'ba_host_lookup', 'ba_fluid_step_ns', 'ba_render_bsg1_with_options') {
        # With a local PDB, dumpbin appends " = name" to the export.
        if (!($headers -cmatch "^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+$symbol(\s+=\s+$symbol)?\s*$")) {
            throw "Missing export $symbol"
        }
    }
    $dllText = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($dll))
    if ($dllText.Contains('BAKU_FARM_MOCK_HTTP')) {
        throw "SDK library contains BAKU_FARM_MOCK_HTTP: $dll"
    }
    foreach ($doc in 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'LICENSE-DejaVu.txt', 'include\baku.h') {
        $docItem = Get-Item -LiteralPath (Join-Path $Sdk $doc) -ErrorAction SilentlyContinue
        if (!$docItem -or $docItem.PSIsContainer -or !$docItem.Length) { throw "Missing or empty $doc in SDK" }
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
    # Run away from the build tree, with only the packaged DLL and the OS on PATH, and nothing in
    # the environment that names a worker.
    $smoke = Join-Path $temp "smoke-$([guid]::NewGuid())"
    New-Item -ItemType Directory -Path $smoke | Out-Null
    Push-Location $smoke
    $saved = @{}
    foreach ($variable in 'Path', 'BA_CORE_CYCLES_WORKER', 'BA_CYCLES_WORKER', 'BA_CCL_WORKER') {
        $saved[$variable] = [Environment]::GetEnvironmentVariable($variable)
    }
    try {
        # A scene round trip, as on Unix: build runners need no GPU. With the worker in the SDK,
        # also a CPU render: nothing names the worker, so the DLL has to find the one beside its
        # directory, and the program checks every pixel it gets back.
        & cl.exe /nologo /std:c11 "/I$Sdk\include" "$root\blood\ba-ffi\tests\sdk_smoke.c" /Fe:smoke.exe /link "/LIBPATH:$Sdk\lib" $importLib
        if ($LASTEXITCODE) { throw 'C11 SDK smoke compile failed' }
        foreach ($variable in 'BA_CORE_CYCLES_WORKER', 'BA_CYCLES_WORKER', 'BA_CCL_WORKER') {
            [Environment]::SetEnvironmentVariable($variable, $null)
        }
        $env:Path = "$Sdk\bin;$env:SystemRoot\System32;$env:SystemRoot"
        if ($worker.Count) { & .\smoke.exe render } else { & .\smoke.exe }
        if ($LASTEXITCODE) { throw "SDK smoke failed ($LASTEXITCODE)" }
        $bloodWorker = Join-Path $Sdk 'lib\cycles\ba-blood-cycles-worker.exe'
        if (Test-Path -LiteralPath $bloodWorker -PathType Leaf) {
            $bloodReport = (& $bloodWorker --version --features | Out-String).Trim()
            if ($LASTEXITCODE) { throw "SDK ba-blood-cycles-worker --version failed ($LASTEXITCODE)" }
            Write-Output $bloodReport
        }
    } finally {
        foreach ($variable in $saved.Keys) { [Environment]::SetEnvironmentVariable($variable, $saved[$variable]) }
        Pop-Location
    }
}

New-Item -ItemType Directory -Force -Path $Out, $temp | Out-Null
Push-Location $root
try {
    if (!$Pack) {
        $cycles = $null
        if ($env:BAKU_NATIVE_DIR) {
            foreach ($candidate in (Join-Path $env:BAKU_NATIVE_DIR 'lib\cycles'), (Join-Path $env:BAKU_NATIVE_DIR 'cycles')) {
                if (Test-Path -LiteralPath $candidate -PathType Container) { $cycles = $candidate; break }
            }
        }
        if (!$cycles -and $env:BAKU_BUNDLE_CYCLES -eq '1') {
            throw 'BAKU_BUNDLE_CYCLES=1 needs lib\cycles\ or cycles\ in BAKU_NATIVE_DIR'
        }
        $pinnedBlood = Get-PinnedBloodVersion
        $bloodBin = Resolve-Blood $pinnedBlood $temp
        $cloudMockPath = [IO.Path]::Combine($root, 'blood', 'ba-farm', 'cloud_mock.blood')
        if (Test-Path -LiteralPath $cloudMockPath -PathType Leaf) {
            $cmText = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($cloudMockPath))
            if ($cmText.Contains('BAKU_FARM_MOCK_HTTP')) {
                throw 'blood\ba-farm\cloud_mock.blood contains BAKU_FARM_MOCK_HTTP; restore it before building a release SDK'
            }
        }
        $bloodArgs = @('--no-color')
        $offline = ($env:BLOOD_OFFLINE -eq '1' -or $env:BLOOD_OFFLINE -eq 'true')
        $hasLock = Test-Path -LiteralPath ([IO.Path]::Combine($root, 'package.lock')) -PathType Leaf
        if ($offline -or ($hasLock -and $env:BLOOD_FROZEN -ne '0')) { $bloodArgs += '--frozen' }
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        foreach ($dir in 'bin', 'lib\pkgconfig', 'include', 'bindings\blood') {
            New-Item -ItemType Directory -Force -Path "$stage\$dir" | Out-Null
        }
        Push-Location -LiteralPath $root
        try {
            $lockPath = [IO.Path]::Combine($root, 'package.lock')
            if ((Test-Path -LiteralPath $lockPath -PathType Leaf) -and -not $offline) {
                Write-Output '[release-build-lib] fetching locked Blood packages'
                & $bloodBin --no-color pkg fetch
                if ($LASTEXITCODE) { throw "blood pkg fetch failed ($LASTEXITCODE)" }
            }
            Write-Output "[release-build-lib] building blood/ba-ffi -> $stage\bin\ba_ffi.dll"
            & $bloodBin @bloodArgs build blood/ba-ffi --emit cdylib --release -o "$stage\bin\ba_ffi.dll"
            if ($LASTEXITCODE) { throw "blood build blood/ba-ffi failed ($LASTEXITCODE)" }
        } finally {
            Pop-Location
        }
        if (-not (Test-Path -LiteralPath "$stage\bin\ba_ffi.dll" -PathType Leaf)) {
            throw 'blood build produced no bin\ba_ffi.dll'
        }
        Get-ChildItem -LiteralPath "$stage\bin" -File | Where-Object { $_.Name -ne 'ba_ffi.dll' } |
            Remove-Item -Force -ErrorAction SilentlyContinue
        $null = New-FfiImportLibrary "$stage\bin\ba_ffi.dll" "$stage\lib"
        Copy-Item 'blood\ba-ffi\include\baku.h' "$stage\include\"
        foreach ($file in $bindings) { Copy-Item "bindings\blood\$file" "$stage\bindings\blood\" }
        Copy-Item LICENSE "$stage\"
        Copy-Item 'THIRD_PARTY_NOTICES.md' "$stage\"
        Copy-Item 'blood\ba-blend\LICENSE-DejaVu.txt' "$stage\"
        if ($cycles) {
            Copy-Item -LiteralPath $cycles -Destination "$stage\lib\cycles" -Recurse
            if (![string]::IsNullOrWhiteSpace($env:BAKU_BLOOD_CYCLES_WORKER)) {
                $bloodSrc = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:BAKU_BLOOD_CYCLES_WORKER)
                if (!(Test-Path -LiteralPath $bloodSrc -PathType Leaf)) {
                    throw "BAKU_BLOOD_CYCLES_WORKER not found: $bloodSrc"
                }
                Copy-Item -LiteralPath $bloodSrc -Destination "$stage\lib\cycles\ba-blood-cycles-worker.exe" -Force
            }
        } elseif (![string]::IsNullOrWhiteSpace($env:BAKU_BLOOD_CYCLES_WORKER)) {
            throw 'BAKU_BLOOD_CYCLES_WORKER requires lib\cycles\ or cycles\ in BAKU_NATIVE_DIR'
        }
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
    # Flat zip, like release-build.ps1. Only ship the SDK allowlist and lib\cycles. A link in the
    # stage would be zipped as the file it points at and pass the check of the extracted copy.
    if (Get-ChildItem -LiteralPath $stage -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }) {
        throw 'Links are not allowed in the SDK'
    }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = Join-Path $temp "$name.zip"
    $zip = [IO.Compression.ZipFile]::Open($archive, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in $files + @(Get-CyclesFiles $stage)) {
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