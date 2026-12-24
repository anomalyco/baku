#!/usr/bin/env bash
# Verify and archive the package staged by build-cycles-worker.sh.
# Usage: pack-cycles-worker.sh [--slim] [--verify] [--install] [--out DIR] [PACKAGE_DIR]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
pkg="${BA_CYCLES_WORKER_OUT:-$repo/build/ba-cycles-worker}/package"
out="${BA_CYCLES_WORKER_PACK_OUT:-$repo/dist}"
prefix="${BA_CYCLES_WORKER_PREFIX:-$HOME/.local}"
flavor=full
archive=1
install=0
while (($#)); do
  case "$1" in
    --slim) flavor=slim ;;
    --verify|--no-archive) archive=0 ;;
    --install) install=1 ;;
    --out) out="${2:?missing output directory}"; shift ;;
    --prefix) prefix="${2:?missing install prefix}"; shift ;;
    --package) pkg="${2:?missing package directory}"; shift ;;
    -h|--help) sed -n '2,3p' "$0"; exit ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) pkg="$1" ;;
  esac
  shift
done

# Use the same tar writer, ordering, timestamps and metadata on BSD and GNU
# hosts. Python is a build tool only; no interpreter is shipped or loaded.
python3 - "$pkg" "$out" "$prefix" "$flavor" "$archive" "$install" <<'PY'
import gzip, hashlib, os, pathlib, platform, re, shutil, subprocess, sys, tarfile, tempfile

Path = pathlib.Path
pkg, out, prefix = (Path(p).resolve() for p in sys.argv[1:4])
flavor, archive, install = sys.argv[4:]
exe = pkg / 'ba-cycles-worker'
darwin = sys.platform == 'darwin'
linux = sys.platform.startswith('linux')
windows = sys.platform == 'win32'
env = dict(os.environ, LC_ALL='C')
for var in ['LD_LIBRARY_PATH', 'LD_PRELOAD', 'DYLD_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES']:
    env.pop(var, None)

def check(ok, why):
    if not ok:
        raise SystemExit(why)

def inspect(path):
    args = ['otool', '-L'] if darwin else ['readelf', '-d']
    text = subprocess.check_output([*args, str(path)], env=env, text=True)
    deps = (re.findall(r'^\s+(.+?) \(compatibility version', text, re.M) if darwin
            else re.findall(r'\(NEEDED\).*?\[(.*?)\]', text))
    check(deps, f'No imports in {path}')
    gpu_oidn = (path.parent == pkg / 'lib' and
                re.search(r'OpenImageDenoise_device_(cuda|hip|sycl)', path.name))
    linux_gpu_driver = re.compile(
        r'^lib(cuda\.so\.1|amdhip64\.so(\.[0-9]+)?|ze_loader\.so(\.[0-9]+)?)$')
    windows_gpu_driver = re.compile(r'^(nvcuda|amdhip64.*|ze_loader)\.dll$', re.I)
    for dep in deps:
        check(not forbidden.search(dep), f'Forbidden import: {dep} in {path}')
        if gpu_oidn and ((linux and linux_gpu_driver.match(dep)) or
                         (windows and windows_gpu_driver.match(dep))):
            continue
        if darwin:
            if dep.startswith(('/System/Library/', '/usr/lib/')):
                continue
            check(re.fullmatch(r'@(rpath|loader_path)/[^/]+', dep), f'Non-relative import: {dep}')
        elif re.match(r'^(ld-linux|lib(c|m|dl|pthread|rt|gcc_s|stdc\+\+|atomic|util|resolv|nsl|crypt)\.so)', dep):
            continue
        else:
            check('/' not in dep, f'Non-relative import: {dep}')
        check((pkg / 'lib' / Path(dep).name).is_file(), f'Missing import: {dep} in {path}')

forbidden = re.compile(r'(^|/)(lib)?(baku|python|bf_|blender)([._0-9]|$)', re.I)
for name in ['ba-cycles-worker', 'colormanagement/config.ocio', 'colormanagement/luts/AgX_Base_sRGB.cube',
             'source/kernel/device/metal' if darwin else 'lib/kernel_optix.ptx.zst']:
    check((pkg / name).exists(), f'Missing {name}')
check(any((pkg / 'lib').glob('*OpenImageDenoise_device_cpu*')), 'Missing OIDN CPU plugin')
files = sorted(pkg.rglob('*'))
for p in files:
    rel = p.relative_to(pkg)
    check(not p.is_symlink() and (p.is_file() or p.is_dir()), f'Unexpected entry: {p}')
    check(rel.parts[0] in {'lib', 'source', 'shader', 'license', 'colormanagement', exe.name}, f'Unexpected file: {p}')
    check(not forbidden.search(p.name), f'Forbidden file: {p}')
    if p == exe or (p.parent == pkg / 'lib' and not p.name.startswith('kernel_')):
        inspect(p)
subprocess.run([str(exe), '--dump-node-registry'], env=env, check=True, stdout=subprocess.DEVNULL)
print('verified', pkg)
if archive == '1' or install == '1':
    out.mkdir(parents=True, exist_ok=True)
    name = f'ba-cycles-worker-{sys.platform}-{platform.machine()}-{flavor}'
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp) / 'worker.tar.gz'
        with tmp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=6) as gz, tarfile.open(fileobj=gz, mode='w|') as tar:
            for p in files:
                info = tar.gettarinfo(str(p), str(Path(name) / p.relative_to(pkg)))
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ''
                info.mode = 0o755 if p.is_dir() or p == exe else 0o644
                if p.is_dir():
                    tar.addfile(info)
                else:
                    with p.open('rb') as f:
                        tar.addfile(info, f)
        h = hashlib.sha256()
        with tmp.open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        digest = h.hexdigest()
        if archive == '1':
            dest = out / (name + '.tar.gz')
            tmp.replace(dest)
            print(dest, dest.stat().st_size, 'bytes', digest)
        if install == '1':
            root = prefix / 'lib' / 'ba-cycles-wave3d'
            target = root / digest
            link = prefix / 'bin' / exe.name
            check(not os.path.lexists(link) or (link.is_symlink() and root in link.resolve().parents),
                  f'Conflicting install: {link}')
            root.mkdir(parents=True, exist_ok=True)
            link.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as stage:
                if not target.exists():
                    shutil.copytree(pkg, Path(stage) / 'pkg').rename(target)
                switch = Path(stage) / 'link'
                switch.symlink_to(target / exe.name)
                switch.replace(link)
            print('installed', link, '->', target)
PY
