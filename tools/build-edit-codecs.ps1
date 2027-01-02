# Build the private Baku Edit ABI from the FFmpeg 8 DLLs already shipped
# beside ba.exe. This PE has no code or entry point, only export forwarders.
# Dot-sourced by release-build.ps1 for both staging and the final ZIP gate.
param([string] $Package)

function Get-EditForwarders([string] $Bin) {
    $providers = @{}
    foreach ($module in 'avcodec-62', 'avformat-62', 'avutil-60') {
        $path = Join-Path $Bin "$module.dll"
        $exports = & dumpbin.exe /nologo /exports $path
        if ($LASTEXITCODE) { throw "Could not read $path" }
        foreach ($line in $exports) {
            if ($line -match '^\s+\d+\s+[\da-f]+\s+[\da-f]+\s+(av[a-z_0-9]+)\s*$') {
                $providers[$Matches[1]] = $module
            }
        }
    }
    $media = Join-Path $PSScriptRoot '..\blood\ba-edit\edit_media.c'
    $symbols = [ordered]@{}
    $inside = $false
    foreach ($line in Get-Content -LiteralPath $media) {
        if ($line -match '^static int ed_load_symbols\(') { $inside = $true; continue }
        if (!$inside) { continue }
        if ($line -match '^#undef ED_SYM') { break }
        if ($line -notmatch '^\s*ED_SYM\([a-z_0-9]+,\s*"(av[a-z_0-9]+)"\);') { continue }
        $name = $Matches[1]
        if (!$providers[$name]) { throw "Missing FFmpeg edit export: $name" }
        $symbols[$name] = "$($providers[$name]).$name"
    }
    if (!$symbols.Count) { throw 'Missing edit codec API' }
    return $symbols
}

function New-EditCodecs([string] $Root) {
    $symbols = Get-EditForwarders (Join-Path $Root 'bin')
    $out = Join-Path $Root 'lib\edit'
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $tmp = Join-Path $out ('.link-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $def = Join-Path $tmp 'ba_media.def'
    $dll = Join-Path $tmp 'ba_media.dll'
    try {
        $lines = @('LIBRARY ba_media', 'EXPORTS')
        foreach ($entry in $symbols.GetEnumerator()) { $lines += "$($entry.Key)=$($entry.Value)" }
        [IO.File]::WriteAllLines($def, $lines, [Text.Encoding]::ASCII)
        & link.exe /nologo /dll /noentry /nodefaultlib /machine:x64 /noimplib "/def:$def" "/out:$dll"
        if ($LASTEXITCODE) { throw "Could not link $dll" }
        Move-Item -LiteralPath $dll -Destination (Join-Path $out 'ba_media.dll') -Force
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force
    }
}

function Test-EditCodecs([string] $Root) {
    $dll = Join-Path $Root 'lib\edit\ba_media.dll'
    $item = Get-Item -LiteralPath $dll -ErrorAction Stop
    if ($item.PSIsContainer -or !$item.Length -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Missing, linked or empty edit library: $dll"
    }
    $headers = & dumpbin.exe /nologo /headers $dll
    if ($LASTEXITCODE -or !($headers -match '^\s*8664 machine ') -or !($headers -match '^\s*DLL\s*$')) {
        throw "Expected a nonempty x64 PE DLL: $dll"
    }
    $symbols = Get-EditForwarders (Join-Path $Root 'bin')
    $exports = & dumpbin.exe /nologo /exports $dll
    if ($LASTEXITCODE) { throw "Could not inspect $dll" }
    foreach ($line in $exports) {
        if ($line -match '^\s+\d+\s+[\da-f]+\s+(\S+)\s+\(forwarded to ([^)]+)\)') {
            if ($symbols[$Matches[1]] -cne $Matches[2]) { throw "Unexpected edit forwarder: $line" }
            $symbols.Remove($Matches[1])
        }
    }
    if ($symbols.Count) { throw "Missing edit forwarders: $($symbols.Keys -join ', ')" }
}

if ($MyInvocation.InvocationName -ne '.') {
    $ErrorActionPreference = 'Stop'
    . "$PSScriptRoot\msvc.ps1"
    if (!$Package) { throw 'Usage: build-edit-codecs.ps1 -Package <staged prefix>' }
    New-EditCodecs $Package
    Test-EditCodecs $Package
}
