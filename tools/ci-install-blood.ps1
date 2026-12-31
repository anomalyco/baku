#Requires -Version 5.1
<#
.SYNOPSIS
Download, SHA-256-verify, and extract the pinned Windows x86_64 Blood compiler
from tools/blood-toolchain.toml into <DestDir>. Never caches across runs.
Zero Python, zero JSON.

.EXAMPLE
.\tools\ci-install-blood.ps1 "$env:RUNNER_TEMP\blood" -GitHubEnv
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string] $DestDir,

    [switch] $GitHubEnv
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Stop-Install([string] $Message) {
    [Console]::Error.WriteLine("ci-install-blood: $Message")
    exit 1
}

trap {
    Stop-Install $_.Exception.Message
}

if ([string]::IsNullOrWhiteSpace($DestDir)) {
    Stop-Install 'usage: tools/ci-install-blood.ps1 <dest-dir> [-GitHubEnv]'
}
if ($GitHubEnv -and [string]::IsNullOrWhiteSpace($env:GITHUB_ENV)) {
    Stop-Install '-GitHubEnv requires GITHUB_ENV to be set'
}

$toolchainFile = [IO.Path]::Combine($PSScriptRoot, 'blood-toolchain.toml')
if (-not (Test-Path -LiteralPath $toolchainFile -PathType Leaf)) {
    Stop-Install "missing toolchain file: $toolchainFile"
}

$version = ''
$linuxSha = ''
$linuxArm64Sha = ''
$macosSha = ''
$windowsSha = ''

foreach ($rawLine in [IO.File]::ReadAllLines($toolchainFile)) {
    $line = $rawLine.TrimEnd("`r")
    if ($line -match '^\s*(#.*)?$') {
        continue
    }
    if ($line -notmatch '^\s*([a-z0-9_]+)\s*=\s*"([^"]*)"\s*(#.*)?$') {
        Stop-Install "malformed line in ${toolchainFile}: $line"
    }
    $key = $Matches[1]
    $val = $Matches[2]
    switch ($key) {
        'version' {
            if ($version) { Stop-Install "duplicate key 'version' in $toolchainFile" }
            $version = $val
        }
        'linux_x86_64_sha256' {
            if ($linuxSha) { Stop-Install "duplicate key 'linux_x86_64_sha256' in $toolchainFile" }
            $linuxSha = $val
        }
        'linux_arm64_sha256' {
            if ($linuxArm64Sha) { Stop-Install "duplicate key 'linux_arm64_sha256' in $toolchainFile" }
            $linuxArm64Sha = $val
        }
        'macos_arm64_sha256' {
            if ($macosSha) { Stop-Install "duplicate key 'macos_arm64_sha256' in $toolchainFile" }
            $macosSha = $val
        }
        'windows_x86_64_sha256' {
            if ($windowsSha) { Stop-Install "duplicate key 'windows_x86_64_sha256' in $toolchainFile" }
            $windowsSha = $val
        }
        default {
            Stop-Install "unexpected key '$key' in $toolchainFile"
        }
    }
}

$reSemver = '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'
$reSha256 = '^[0-9a-f]{64}$'
if ($version -cnotmatch $reSemver) { Stop-Install "invalid or missing version in ${toolchainFile}: '$version'" }
if ($linuxSha -cnotmatch $reSha256) { Stop-Install "invalid or missing linux_x86_64_sha256 in $toolchainFile" }
if ($linuxArm64Sha -cnotmatch $reSha256) { Stop-Install "invalid or missing linux_arm64_sha256 in $toolchainFile" }
if ($macosSha -cnotmatch $reSha256) { Stop-Install "invalid or missing macos_arm64_sha256 in $toolchainFile" }
if ($windowsSha -cnotmatch $reSha256) { Stop-Install "invalid or missing windows_x86_64_sha256 in $toolchainFile" }

$archive = "blood-$version-windows-x86_64.zip"
$url = "https://github.com/anomalyco/blood/releases/download/v$version/$archive"

$tmp = [IO.Path]::Combine([IO.Path]::GetTempPath(), "baku-blood-$([guid]::NewGuid().ToString('N'))")
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    $zipPath = [IO.Path]::Combine($tmp, $archive)
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $curl = Get-Command 'curl.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($curl) {
        & $curl.Source --proto '=https' --tlsv1.2 -fsSL --retry 3 -o $zipPath $url
        if ($LASTEXITCODE -ne 0) {
            Stop-Install "curl.exe failed downloading $url (exit $LASTEXITCODE)"
        }
    } else {
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
    }

    $actualSha = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha -cne $windowsSha) {
        Stop-Install "SHA-256 mismatch for ${archive}: expected $windowsSha, got $actualSha"
    }
    [Console]::Error.WriteLine("${archive}: OK ($actualSha)")

    $dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DestDir)
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Expand-Archive -LiteralPath $zipPath -DestinationPath $dest -Force

    $bloodBin = [IO.Path]::Combine($dest, 'bin', 'blood.exe')
    if (-not (Test-Path -LiteralPath $bloodBin -PathType Leaf)) {
        $bloodBin = [IO.Path]::Combine($dest, 'blood.exe')
    }
    if (-not (Test-Path -LiteralPath $bloodBin -PathType Leaf)) {
        Stop-Install "extracted archive did not contain binlood.exe or blood.exe under $dest"
    }

    $gotVersion = (& $bloodBin --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        Stop-Install "$bloodBin --version failed (exit $LASTEXITCODE)"
    }
    $firstLine = ($gotVersion -split "`r?`n")[0]
    $expectedPrefix = "blood $version"
    if ($firstLine -cne $expectedPrefix -and
        -not $firstLine.StartsWith("$expectedPrefix ", [StringComparison]::Ordinal) -and
        -not $firstLine.StartsWith("$expectedPrefix`t", [StringComparison]::Ordinal)) {
        Stop-Install "expected '$bloodBin --version' to report '$expectedPrefix', got '$gotVersion'"
    }
    [Console]::Error.WriteLine($firstLine)

    if ($GitHubEnv) {
        if ($bloodBin.IndexOfAny([char[]] @("`r", "`n")) -ge 0) {
            Stop-Install 'destination path must not contain newlines'
        }
        [IO.File]::AppendAllText($env:GITHUB_ENV, "BLOOD=$bloodBin`n", [Text.UTF8Encoding]::new($false))
    }

    Write-Output $bloodBin
} finally {
    if (Test-Path -LiteralPath $tmp) {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
