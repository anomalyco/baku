#Requires -Version 5.1
# Build the side-by-side Blood Cycles worker (`ba-blood-cycles-worker.exe`) on
# Windows x64 using pure Blood (0.0.19+, zero Python) and stage it into the
# requested output path (for example `<prefix>\lib\cycles\ba-blood-cycles-worker.exe`).
[CmdletBinding()]
param(
    [string] $Out = $env:BA_BLOOD_CYCLES_WORKER_OUT,
    [string] $GPU = $env:BLOOD_CYCLES_GPU,
    [string] $Blood = $env:BLOOD,
    [string] $SourceDir = $env:BLOOD_CYCLES_DIR,
    [string] $Repo = $env:BLOOD_CYCLES_REPO,
    [string] $Ref = $env:BLOOD_CYCLES_REF
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    throw 'build-blood-cycles-worker.ps1 must run on Windows'
}
if (-not ([Environment]::Is64BitOperatingSystem -and [Environment]::Is64BitProcess)) {
    throw 'run 64-bit PowerShell on 64-bit Windows'
}

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = [IO.Path]::Combine($repoRoot, 'build', 'ba-blood-cycles-worker', 'ba-blood-cycles-worker.exe')
} elseif ((Test-Path -LiteralPath $Out -PathType Container) -or $Out.EndsWith('\') -or $Out.EndsWith('/')) {
    $Out = [IO.Path]::Combine($Out.TrimEnd('\', '/'), 'ba-blood-cycles-worker.exe')
}
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)

# Resolve Blood compiler executable.
if ([string]::IsNullOrWhiteSpace($Blood)) {
    $defaultLocal = if ($env:LOCALAPPDATA) {
        [IO.Path]::Combine($env:LOCALAPPDATA, 'Programs', 'Blood', 'bin', 'blood.exe')
    } else {
        ''
    }
    if ($defaultLocal -and (Test-Path -LiteralPath $defaultLocal -PathType Leaf)) {
        $Blood = $defaultLocal
    } else {
        $cmd = Get-Command 'blood.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $cmd) {
            throw 'blood.exe not found; install Blood 0.0.19+ or set BLOOD=/path/to/blood.exe'
        }
        $Blood = $cmd.Source
    }
} else {
    $cmd = Get-Command $Blood -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) {
        $Blood = $cmd.Source
    } else {
        $Blood = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Blood)
    }
}
if (-not (Test-Path -LiteralPath $Blood -PathType Leaf)) {
    throw "Blood compiler not found: $Blood"
}
$bloodVersion = (& $Blood --version | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "Failed to run $Blood --version (exit $LASTEXITCODE)" }
Write-Host "build-blood-cycles-worker: using $Blood ($bloodVersion)"

# Normalize GPU backend.
if ([string]::IsNullOrWhiteSpace($GPU)) {
    if (-not [string]::IsNullOrWhiteSpace($env:NVRTC_LIB) -and (Test-Path -LiteralPath $env:NVRTC_LIB -PathType Leaf)) {
        $GPU = 'cuda'
    } else {
        $GPU = 'cpu'
    }
}
switch ($GPU.Trim().ToLowerInvariant()) {
    'cpu'   { $GPU = 'cpu' }
    'cuda'  { $GPU = 'cuda' }
    'optix' { $GPU = 'cuda' }
    default { throw "Unsupported GPU backend '$GPU' on Windows (expected cpu, cuda, or optix)" }
}

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = 'https://github.com/anomalyco/blood-cycles.git'
}
if ([string]::IsNullOrWhiteSpace($Ref)) {
    $Ref = 'main'
}

$tempClone = $null
try {
    if (-not [string]::IsNullOrWhiteSpace($SourceDir)) {
        $src = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SourceDir)
        if (-not (Test-Path -LiteralPath $src -PathType Container)) {
            throw "BLOOD_CYCLES_DIR does not exist: $src"
        }
    } else {
        $tempClone = [IO.Path]::Combine([IO.Path]::GetTempPath(), "blood-cycles-src-$([guid]::NewGuid().ToString('N'))")
        $src = [IO.Path]::Combine($tempClone, 'blood-cycles')
        New-Item -ItemType Directory -Force -Path $src | Out-Null
        & git -C $src init -q
        if ($LASTEXITCODE -ne 0) { throw "git init failed ($LASTEXITCODE)" }
        & git -C $src remote add origin $Repo
        if ($LASTEXITCODE -ne 0) { throw "git remote add failed ($LASTEXITCODE)" }
        $gitArgs = @('-C', $src)
        if (-not [string]::IsNullOrWhiteSpace($env:BLOOD_CYCLES_TOKEN) -and $Repo.StartsWith('https://github.com/')) {
            $rawAuth = [Text.Encoding]::UTF8.GetBytes("x-access-token:$($env:BLOOD_CYCLES_TOKEN)")
            $b64Auth = [Convert]::ToBase64String($rawAuth)
            $gitArgs += @('-c', "http.https://github.com/.extraheader=AUTHORIZATION: basic $b64Auth")
        }
        $gitArgs += @('fetch', '--depth', '1', 'origin', $Ref)
        Write-Host "build-blood-cycles-worker: fetching $Repo @ $Ref"
        & git @gitArgs
        if ($LASTEXITCODE -ne 0) { throw "git fetch failed ($LASTEXITCODE)" }
        & git -C $src checkout --quiet --detach FETCH_HEAD
        if ($LASTEXITCODE -ne 0) { throw "git checkout failed ($LASTEXITCODE)" }
    }

    if ($GPU -eq 'cuda') {
        if ([string]::IsNullOrWhiteSpace($env:CUDA_PORTABLE)) { $env:CUDA_PORTABLE = '1' }
        if ([string]::IsNullOrWhiteSpace($env:CUDA_PTX_ARCH)) { $env:CUDA_PTX_ARCH = 'compute_75' }
        if ([string]::IsNullOrWhiteSpace($env:CUDA_CUBIN_ARCH)) { $env:CUDA_CUBIN_ARCH = 'sm_89' }
    }

    Write-Host "build-blood-cycles-worker: building target worker (GPU=$GPU)"
    $winScript = [IO.Path]::Combine($src, 'scripts', 'windows.ps1')
    if (Test-Path -LiteralPath $winScript -PathType Leaf) {
        # Pure-Blood build: scripts/windows.ps1 only touches Python when -Tear is passed.
        & $winScript -GPU $GPU -Blood $Blood -Worker
        if ($LASTEXITCODE -ne 0) { throw "blood-cycles Windows build failed ($LASTEXITCODE)" }
    } else {
        Push-Location -LiteralPath $src
        try {
            New-Item -ItemType Directory -Force -Path 'target' | Out-Null
            $embedBin = [IO.Path]::Combine($src, 'target', 'embed.exe')
            Push-Location -LiteralPath ([IO.Path]::Combine($src, 'tools', 'embed'))
            try {
                & $Blood build embed.main --release -o $embedBin
                if ($LASTEXITCODE -ne 0) { throw "Embed tool build failed ($LASTEXITCODE)" }
            } finally {
                Pop-Location
            }
            & $embedBin $GPU
            if ($LASTEXITCODE -ne 0) { throw "Adapter configuration failed ($LASTEXITCODE)" }
            & $Blood build cycles.main --release -o ([IO.Path]::Combine($src, 'target', 'blood-cycles.exe'))
            if ($LASTEXITCODE -ne 0) { throw "Blood Cycles worker build failed ($LASTEXITCODE)" }
        } finally {
            Pop-Location
        }
    }

    $built = [IO.Path]::Combine($src, 'target', 'ba-cycles-worker.exe')
    if (-not (Test-Path -LiteralPath $built -PathType Leaf)) {
        $built = [IO.Path]::Combine($src, 'target', 'blood-cycles.exe')
    }
    if (-not (Test-Path -LiteralPath $built -PathType Leaf)) {
        throw "Build succeeded but worker binary was not produced under $src\target"
    }

    $outDir = Split-Path -Parent $Out
    if (-not [string]::IsNullOrWhiteSpace($outDir)) {
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    }
    $stagedTmp = "$Out.tmp.$([guid]::NewGuid().ToString('N'))"
    Copy-Item -LiteralPath $built -Destination $stagedTmp -Force
    Move-Item -LiteralPath $stagedTmp -Destination $Out -Force

    # Clean-PATH smoke test proving the staged executable runs standalone.
    $savedPath = $env:PATH
    try {
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        $versionOut = (& $Out --version --features | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) {
            throw "Staged ba-blood-cycles-worker.exe failed --version --features (exit $LASTEXITCODE): $versionOut"
        }
    } finally {
        $env:PATH = $savedPath
    }
    Write-Host "build-blood-cycles-worker: verified $Out ($versionOut)"
    Write-Output $Out
} finally {
    if ($tempClone -and (Test-Path -LiteralPath $tempClone)) {
        Remove-Item -LiteralPath $tempClone -Recurse -Force -ErrorAction SilentlyContinue
    }
}
