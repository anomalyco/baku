# Windows x64

To install a signed release (PowerShell):

```powershell
irm https://anoma.ly/release/baku/cli/stable/install-ps1 | iex
```

## Build from source

Use 64-bit PowerShell 5.1 or 7, Git with Git LFS, stable Rust (`x86_64-pc-windows-msvc`),
and VS 2022 Build Tools with Desktop development with C++, Windows SDK and CMake tools
(includes Ninja). The scripts import `vcvars64.bat` automatically. Use a short local
NTFS path for the checkout and Cycles SDK build. Clone `dev` with `--depth 1`.

```powershell
$env:BLENDER_SRC_ROOT = "$HOME\src\cycles-sdk"
$env:BAKU_NATIVE_DIR = "$HOME\opt\baku-native"
.\tools\ci-build-native.ps1 -Prefix $env:BAKU_NATIVE_DIR -Jobs 6
$env:BA_CYCLES_WORKER = "$env:BAKU_NATIVE_DIR\lib\cycles\ba-cycles-worker.exe"
$env:BA_STOCK_BLENDER = "$env:BLENDER_SRC_ROOT\blender-official\blender.exe"
cargo build --locked --release -p ba-cli -p ba-daemon
cargo test --locked --workspace
cargo check --manifest-path tear/Cargo.toml --locked --all-targets
.\target\release\ba.exe --version
.\target\release\ba.exe describe script.run
```

`ci-build-native.ps1` calls `build-cycles-sdk.ps1`, `build-cycles-worker.ps1` and
`build-edit-codecs.ps1` to stage the standalone Cycles 5.3 worker
(`lib\cycles\ba-cycles-worker.exe`), its runtime DLLs, colour management and CUDA/OptiX
kernels alongside the FFmpeg 8 edit codecs (`bin\*.dll` and `lib\edit\ba_media.dll`).
`build-cycles-sdk.ps1` checks out Blender 5.3.0, its Windows x64 libraries and the OptiX
headers, applies `patches/cycles-5.3-worker.patch`, and builds the standalone Cycles
archives. Use `-ConfigureOnly` on `build-cycles-sdk.ps1` to stop before compilation. To
reuse a checkout, set `BLENDER_DIR`, `BLENDER_LIBDIR` or `BLENDER_BUILD_DIR`. The official
Blender Windows zip supplies CUDA and OptiX kernels; `PORTABLE_BLENDER_DIR` can point at an
already verified Blender 5.3.0 distribution. Set `BA_STOCK_BLENDER` to its `blender.exe`
for the stock comparison tests. Cycles CPU needs no NVIDIA driver.

`ba.exe` and `ba-daemon.exe` are pure-Rust executables with no Blender link-time
dependency. During development set `BA_CYCLES_WORKER` so Cargo's render tests locate
`ba-cycles-worker.exe`. The release stages `lib\cycles` and `lib\edit` beside
`bin\ba-daemon.exe`, relative to the install, so it needs no environment configuration.

Sessions use native Windows AF_UNIX (Windows 10 1803 or later). Keep `BAKU_RUNTIME_DIR`
(default `%USERPROFILE%\.baku`) on a private local drive. Winsock limits a socket path
to 107 UTF-8 bytes. Use a short runtime directory if the path is too long.

## Package and install

```powershell
$env:RELEASE_VERSION = '0.4.30'  # replace with the release version
$env:BAKU_NATIVE_DIR = "$HOME\opt\baku-native"
.\tools\release-build.ps1 .\dist
```

For signing, run with `-StageOnly`, sign `ba.exe` and `ba-daemon.exe` under
`dist\stage\baku-<version>-windows-x64\bin`, then run with `-Pack`. The resulting
`baku-<version>-windows-x64.zip` is portable. Unpack it and run `bin\ba.exe` directly
for a local build.

`.\.github\release\install.ps1 -ReleaseUrl <signed-release-directory>` requires `SHA256SUMS` and the
release key's signature (`SHA256SUMS.sshsig` via OpenSSH 8.1+ or `SHA256SUMS.sig` via
OpenSSL 3). It installs under `%LOCALAPPDATA%\baku\versions\<version>`, switches the
`current` junction and adds a `bin\ba.cmd` shim to the user PATH. Open a new terminal
to use `ba`. Use `-NoPath` for an isolated installation, `-Uninstall` to remove it.
