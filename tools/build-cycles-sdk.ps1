# Build the standalone Cycles 5.3 Release SDK for build-cycles-worker.ps1.
# Use a dedicated BLENDER_SRC_ROOT. Pinned git checkouts work offline too.
param([int]$Jobs = 4, [switch]$ConfigureOnly)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($Jobs -lt 1) { throw 'Jobs must be positive' }
. "$PSScriptRoot\msvc.ps1"

function Invoke-Checked($Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE) { throw "$Program failed ($LASTEXITCODE)" }
}
function Location-Or($Override, $Default) {
    if ($Override) { return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Override) }
    return $Default
}
$root = Location-Or $env:BLENDER_SRC_ROOT "$HOME\src\cycles-sdk"
$src = Location-Or $env:BLENDER_DIR "$root\blender"
$libs = Location-Or $env:BLENDER_LIBDIR "$src\lib\windows_x64"
$build = Location-Or $env:BLENDER_BUILD_DIR "$root\build-cycles"
$optix = Location-Or $env:OPTIX_ROOT_DIR "$root\optix-dev"
$portable = Location-Or $env:PORTABLE_BLENDER_DIR "$root\blender-official"
$patch = "$PSScriptRoot\..\patches\cycles-5.3-worker.patch"

$mirror = if ($env:BAKU_MIRROR_BASE) { $env:BAKU_MIRROR_BASE.TrimEnd('/') } else {
    'https://github.com/anomalyco/baku-upstream-mirror/releases/download/v5.3.0-usd26.08'
}
function Get-Archive($Path, $Digest, $Url) {
    Invoke-Checked curl.exe @('-fsSL', '--retry', '3', '-o', $Path, $Url)
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Digest) {
        throw "SHA-256 mismatch for $Path (expected $Digest)"
    }
}

# Keep prepared worktrees usable offline. Stage new trees beside their final
# path so an interrupted extraction cannot pass as a prepared dependency.
function Install-Tree($Dir, $Commit, $Digest, $Url) {
    if ((Test-Path -LiteralPath "$Dir\.git") -and !(Test-Path -LiteralPath "$Dir\.baku-sha256")) {
        if ((Invoke-Checked git @('-C', $Dir, 'rev-parse', 'HEAD')) -ne $Commit) {
            throw "Expected $Commit in $Dir"
        }
        return
    }
    if (Test-Path -LiteralPath "$Dir\.baku-sha256") {
        if ((Get-Content -LiteralPath "$Dir\.baku-sha256" -Raw).Trim() -ne $Digest) {
            throw "Wrong archive in $Dir; select a clean tree"
        }
        return
    }
    if (Test-Path -LiteralPath $Dir) { [IO.Directory]::Delete($Dir) }
    $tmp = "$Dir.tmp.$([guid]::NewGuid())"
    New-Item -ItemType Directory -Path "$tmp\tree" -Force | Out-Null
    try {
        Write-Host "Fetching $Dir at $Commit"
        Get-Archive "$tmp\archive" $Digest $Url
        if ($Url.EndsWith('.tar.gz')) {
            Invoke-Checked tar.exe @('-xf', "$tmp\archive", '-C', "$tmp\tree", '--strip-components', '1')
        } else {
            # Windows tar.exe skips Unicode paths in Blender's test data.
            Invoke-Checked cmake.exe @('-E', 'chdir', "$tmp\tree", 'cmake.exe', '-E', 'tar', 'xf', "$tmp\archive")
        }
        Set-Content -LiteralPath "$tmp\tree\.baku-sha256" -Value $Digest -Encoding ascii
        [IO.Directory]::Move("$tmp\tree", $Dir)
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force
    }
}

# Blender v5.3.0 and the exact lib/windows_x64 gitlink, including its LFS payloads.
Install-Tree $src '02f0899d78e374b63e7181d9061e1f7ab03419cc' 'e6720e6c339b37b04746272176aaa5a73dfb3f70368705e817704ae402f3f195' `
    "$mirror/blender.tar.zst"
Install-Tree $libs '4d0478217fd7f53e785cdbac95de8f726f35cd55' '7d18e6c86d71ba023374fc90c9e665ce5be2b30844190b66bc93bc51e351f155' `
    "$mirror/windows_x64.tar.zst"
# platform_win32.cmake checks for a populated submodule even for archives.
if (!(Test-Path -LiteralPath "$libs\.git")) {
    New-Item -ItemType Directory -Path "$libs\.git" | Out-Null
}
# OptiX v8.1.0 headers come directly from NVIDIA, outside the Blender mirror.
$optixCommit = '50021ea0af6d41609a97777ceebbdf1e1d34efe7'
Install-Tree $optix $optixCommit '4edf6be8cef40b4f41c181ff181a033b996daf1d8c4206695e4da746137e6af1' `
    "https://github.com/NVIDIA/optix-dev/archive/$optixCommit.tar.gz"
if (Test-Path -LiteralPath "$src\intern\cycles\device\ba_external.h") {
    Invoke-Checked git @('-C', $src, 'apply', '--reverse', '--check', $patch)
} else {
    Invoke-Checked git @('-C', $src, 'apply', '--check', $patch)
    Invoke-Checked git @('-C', $src, 'apply', $patch)
}
$configure = @(
    '-S', $src, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DLIBDIR:PATH=$libs",
    "-DCMAKE_PROJECT_Blender_INCLUDE:FILEPATH=$PSScriptRoot\..\native\ba-cycles-worker\CMakeLists.txt",
    '-DWITH_BLENDER=OFF', '-DWITH_CYCLES=ON', '-DWITH_CYCLES_STANDALONE=ON',
    '-DWITH_CYCLES_STANDALONE_GUI=OFF', '-DWITH_CYCLES_HYDRA_RENDER_DELEGATE=OFF',
    '-DWITH_HEADLESS=ON', '-DWITH_USD=OFF', '-DWITH_PYTHON=OFF', '-DWITH_CYCLES_OSL=ON',
    '-DWITH_CYCLES_DEVICE_ONEAPI=OFF', '-DWITH_CYCLES_DEVICE_HIP=OFF', '-DWITH_CPU_CHECK=OFF',
    '-DWITH_CYCLES_DEVICE_CUDA=ON', '-DWITH_CYCLES_DEVICE_OPTIX=ON', '-DWITH_CUDA_DYNLOAD=ON',
    "-DOPTIX_ROOT_DIR:PATH=$optix", '-DWITH_WINDOWS_BUNDLE_CRT=OFF', '-DWITH_WINDOWS_RELEASE_PDB=OFF'
)
Invoke-Checked cmake $configure
if ($ConfigureOnly) { return }
Invoke-Checked cmake @('--build', $build, '--parallel', $Jobs, '--target', 'ba-cycles-sdk')

$relative = '5.3/scripts/addons_core/cycles/lib'
if (!$env:PORTABLE_BLENDER_DIR -and !(Test-Path "$portable/$relative/kernel_optix.ptx.zst")) {
    $zip = Join-Path $build 'blender-5.3.0-windows-x64.zip'
    try {
        Get-Archive $zip '3ac567a63d59d9934f7b9213bfb27ba05760e1fb366f8f55c381573ec3eabfa8' `
            "$mirror/blender-5.3.0-windows-x64.zip"
        New-Item -ItemType Directory -Force -Path $portable | Out-Null
        Invoke-Checked tar.exe @('-xf', $zip, '-C', $portable, '--strip-components', '1', "*/$relative/kernel_*.zst")
    } finally {
        if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
    }
}
