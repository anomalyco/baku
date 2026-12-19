//! P-CCL-PRODUCTION: installed authoring engine versus standalone Cycles.
//! Set BA_CYCLES_WORKER and BA_CYCLES_DEVICES=CPU,OPTIX. Each oracle
//! invocation runs in a fresh process; the candidate never loads libbaku.
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

#[path = "../../native/ba-cycles-worker/tests/fixture.rs"]
mod fixture;
#[path = "../../native/ba-cycles-worker/tests/oracle.rs"]
mod oracle;

const ENTITY: &str = "1142534733420102030405060708090a";
const REGISTRY: &str = "d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8";

fn mesh(kind: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    if matches!(kind, "bake" | "collapsed" | "outside" | "subpixel") {
        // Six distinct atlas islands, with space between them for margin tests.
        let mut xyz = vec![];
        for z in [-1., 1.] {
            for y in [-1., 1.] {
                for x in [-1., 1.] {
                    xyz.extend([x, y, z]);
                }
            }
        }
        let mut triangles = vec![];
        let mut uv = vec![];
        for (face, [a, b, c, d]) in [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ]
        .into_iter()
        .enumerate()
        {
            triangles.extend([a, b, c, a, c, d]);
            for (u, v) in [(0., 0.), (1., 0.), (1., 1.), (0., 0.), (1., 1.), (0., 1.)] {
                uv.extend([
                    (face % 3) as f32 * 0.3125 + 0.0625 + u * 0.25,
                    (face / 3) as f32 * 0.375 + 0.1875 + v * 0.25,
                ]);
            }
        }
        if kind == "collapsed" {
            uv.fill(0.5);
        } else if kind == "subpixel" {
            // Positive area entirely inside one texel, away from its center.
            uv.iter_mut().for_each(|x| *x /= 2048.);
        } else if kind == "outside" {
            uv.iter_mut().for_each(|x| *x += 2.);
        }
        return (xyz, triangles, uv);
    }
    if kind == "triangle" {
        return (
            vec![-1., -1., 0., 1., -1., 0., 1., 1., 0.],
            vec![0, 1, 2],
            vec![],
        );
    }
    let mut xyz = vec![-1., -1., 0., 1., -1., 0., 1., 1., 0., -1., 1., 0.];
    // Same bounds and topology, deliberately different silhouette. A worker
    // which ignores the lease must fail the reference comparison.
    if kind == "proxy" {
        xyz[6] = 0.125;
    }
    (xyz, vec![0, 1, 2, 0, 2, 3], vec![])
}

fn worker() -> Option<PathBuf> {
    env::var_os("BA_CYCLES_WORKER").map(|path| fs::canonicalize(path).unwrap())
}

fn write(dir: &Path, kind: &str) {
    fixture::write(
        dir,
        kind,
        *blake3::Hash::from_hex(REGISTRY).unwrap().as_bytes(),
        false,
    );
}

fn candidate(bin: &Path, dir: &Path, device: &str) -> Command {
    let mut cmd = Command::new(bin);
    cmd.current_dir(dir)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .args([
            "--device",
            device,
            "--scene",
            "scene.bsg",
            "--arena",
            "scene.bin",
            "--out-exr",
            "worker.exr",
            "--out-png",
            "worker.png",
        ]);
    cmd
}

fn checked(output: Output) -> String {
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{:?}\n{text}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    text.into_owned()
}

#[test]
fn production_oracle() {
    if let Some(dir) = env::var_os("BA_PROD_ORACLE") {
        oracle::render(
            Path::new(&dir),
            &env::var("BA_PROD_CASE").unwrap(),
            &env::var("BA_PROD_DEVICE").unwrap(),
            false,
        );
    }
}

fn compare(dir: &Path, reference: &str, candidate: &str) -> f64 {
    let load = |name: &str| image::open(dir.join(name)).unwrap().to_rgba32f();
    let a = load(reference);
    let b = load(candidate);
    assert_eq!(a.dimensions(), b.dimensions());
    assert_eq!(a.dimensions(), (512, 512));
    let mut peak = 1.0_f64;
    let mut error = 0.;
    let mut varied = false;
    for (x, y) in a.pixels().zip(b.pixels()) {
        for i in 0..3 {
            assert!(x[i].is_finite() && y[i].is_finite());
            peak = peak.max(f64::from(x[i]).abs());
            error += (f64::from(x[i]) - f64::from(y[i])).powi(2);
            varied |= (x[i] - a.get_pixel(0, 0)[i]).abs() > 0.01;
        }
    }
    assert!(varied, "constant reference image");
    10. * (peak * peak * f64::from(a.width() * a.height() * 3) / error).log10()
}

fn parity(kind: &str) {
    let Some(bin) = worker() else { return };
    let scratch = tempfile::tempdir().unwrap();
    let root = env::var_os("BA_PROD_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| scratch.path().to_owned());
    for device in env::var("BA_CYCLES_DEVICES")
        .unwrap_or_else(|_| "CPU".into())
        .split(',')
    {
        let dir = root.join(format!("{kind}-{device}"));
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        write(&dir, kind);
        let mut cmd = candidate(&bin, &dir, device);
        if kind == "bake" {
            cmd.args([
                "--bake-object",
                ENTITY,
                "--bake-type",
                "COMBINED",
                "--bake-margin",
                "0",
            ]);
        }
        checked(cmd.output().unwrap());
        if kind == "bake" {
            assert_eq!(
                image::open(dir.join("worker.png")).unwrap().color(),
                image::ColorType::Rgba16
            );
        }
        checked(
            Command::new(env::current_exe().unwrap())
                .args(["--exact", "production_oracle", "--nocapture"])
                .env("BA_PROD_CASE", kind)
                .env("BA_PROD_DEVICE", device)
                .env("BA_PROD_ORACLE", &dir)
                .output()
                .unwrap(),
        );
        let psnr = compare(&dir, "oracle.exr", "worker.exr");
        eprintln!("{kind} {device} PSNR={psnr:.8} dB");
        assert!(psnr >= 60., "{kind} {device} {psnr} dB");
        #[cfg(target_os = "macos")]
        if kind == "lease" && device == "METAL" {
            metal_lease(&bin, &dir);
        }
        if kind == "lease" && device == "OPTIX" {
            lease(&bin, &dir);
        }
    }
}

#[test]
fn lightmap() {
    parity("bake");
}
#[test]
fn motion_blur() {
    parity("motion");
}
#[test]
fn hair_curves() {
    parity("hair");
}
#[test]
fn smoke_volume() {
    parity("volume");
}
#[test]
fn device_lease() {
    parity("lease");
}

#[test]
fn zero_texels() {
    let Some(bin) = worker() else { return };
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for device in env::var("BA_CYCLES_DEVICES")
        .unwrap_or_else(|_| "CPU".into())
        .split(',')
    {
        for kind in ["collapsed", "outside", "subpixel"] {
            write(dir, kind);
            let out = candidate(&bin, dir, device)
                .args(["--bake-object", ENTITY, "--bake-type", "COMBINED"])
                .output()
                .unwrap();
            assert!(!out.status.success());
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(err.contains("bake wrote 0 texels"), "{err}");
            assert!(!dir.join("worker.png").exists() && !dir.join("worker.exr").exists());
        }
    }
}

#[test]
fn bake_command() {
    let Some(bin) = worker() else { return };
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    write(dir, "bake");
    let mut child = Command::new(bin)
        .current_dir(dir)
        .args(["--serve", "stdio", "--device", "CPU"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let job = serde_json::json!({"command":"bake","revision":1,"width":128,"height":128,
        "bsg_path":"scene.bsg","arena_path":"scene.bin","bake_object":ENTITY,"bake_type":"NORMAL",
        "bake_margin":2,"out_png":"normal.png"});
    writeln!(child.stdin.take().unwrap(), "{job}").unwrap();
    let text = checked(child.wait_with_output().unwrap());
    let result: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(result["texels"], 6 * 32 * 32);
    assert_eq!(image::open(dir.join("normal.png")).unwrap().width(), 128);
}

#[cfg(not(target_os = "linux"))]
fn lease(_: &Path, _: &Path) {
    panic!("OPAQUE_FD requires Linux");
}

#[cfg(target_os = "linux")]
fn lease(bin: &Path, dir: &Path) {
    use ba_fluid_gpu::{
        gpu_context::GpuContext,
        interop::{Export, live_allocations},
    };
    use serde_json::{Value, json};
    use std::{
        io::{BufRead, BufReader},
        os::unix::process::CommandExt,
    };

    let ctx = GpuContext::for_interop().unwrap();
    let allocate = |kind: &str| {
        let (xyz, triangles, _) = mesh(kind);
        let vertices = xyz.len() / 3;
        let count = triangles.len() / 3;
        let surface = ba_fluid_gpu::mesher::FluidMesh {
            positions: xyz.as_chunks::<3>().0.to_vec(),
            normals: vec![[0., 0., 1.]; vertices],
            velocities: vec![[0.; 3]; vertices],
            indices: triangles.into_iter().map(|i| i as u32).collect(),
            ..Default::default()
        };
        let export = ba_fluid_gpu::interop::cached_mesh(&ctx, &surface).expect("Vulkan export");
        let (_, mem, bytes) = export.handle();
        let uuid: String = export
            .device_id()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let payload = json!({"memory_fd":mem,"semaphore_fd":export.fence_fd().unwrap(),"uuid":uuid,
                           "bytes":bytes,"vertices":vertices,"triangles":count,"value":1});
        (export, payload)
    };
    let inherit = |cmd: &mut Command, exports: &[(Export, Value)]| {
        let fds: Vec<i32> = exports
            .iter()
            .flat_map(|(v, _)| [v.handle().1 as i32, v.fence_fd().unwrap()])
            .collect();
        // SAFETY: fcntl is async-signal safe and only the child inherits these
        // handles. Producers are held immutable until the child has exited.
        unsafe {
            cmd.pre_exec(move || {
                for &fd in &fds {
                    if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
    };
    fs::rename(dir.join("worker.exr"), dir.join("canonical.exr")).unwrap();
    write(dir, "proxy");
    let baseline = live_allocations();
    for bad in ["uuid", "bytes", "value", ""] {
        let exports = [allocate("lease")];
        let mut request = exports[0].1.clone();
        match bad {
            "uuid" => request[bad] = json!("00000000000000000000000000000000"),
            "bytes" => request[bad] = json!(4),
            "value" => request[bad] = json!(2),
            _ => {}
        }
        let mut cmd = candidate(bin, dir, "OPTIX");
        inherit(&mut cmd, &exports);
        let out = cmd
            .args(["--lease-object", ENTITY, "--lease", &request.to_string()])
            .output()
            .unwrap();
        if !bad.is_empty() {
            let err = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(1), "accepted bad {bad}: {err}");
            let reason = match bad {
                "uuid" => "UUID",
                "bytes" => "lease size",
                "value" => "timeline fence",
                _ => unreachable!(),
            };
            assert!(err.contains(reason), "wrong rejection for {bad}: {err}");
            assert!(!dir.join("worker.exr").exists());
            eprintln!("rejected bad {bad}: {err}");
            continue;
        }
        let text = checked(out);
        let stats: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(stats["host_readback_bytes"], 0);
        let psnr = compare(dir, "canonical.exr", "worker.exr");
        let oracle = compare(dir, "oracle.exr", "worker.exr");
        eprintln!("OptiX lease vs slab PSNR={psnr:.8} dB; vs oracle PSNR={oracle:.8} dB; {stats}");
        assert!(oracle >= 60.);
        assert!(psnr >= 60.);
    }

    fn resources(pid: u32) -> (usize, u64) {
        let fds = fs::read_dir(format!("/proc/{pid}/fd")).unwrap().count();
        let list = checked(
            Command::new("nvidia-smi")
                .args([
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ])
                .output()
                .unwrap(),
        );
        let vram = list
            .lines()
            .find_map(|line| {
                let (p, m) = line.split_once(',')?;
                (p.trim() == pid.to_string()).then(|| m.trim().parse().unwrap())
            })
            .expect("worker GPU memory");
        (fds, vram)
    }

    // A distinct allocation and timeline semaphore for each render. Inherit
    // them once at exec; this keeps the process FD baseline stable throughout.
    let exports: Vec<_> = (0..108)
        .map(|i| allocate(if i % 2 == 0 { "lease" } else { "triangle" }))
        .collect();
    let mut cmd = Command::new(bin);
    inherit(&mut cmd, &exports);
    let mut child = cmd
        .current_dir(dir)
        .args(["--serve", "stdio", "--device", "OPTIX"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut read = || -> Value {
        serde_json::from_str(&lines.next().expect("missing lease response").unwrap()).unwrap()
    };
    let registry = *blake3::Hash::from_hex(REGISTRY).unwrap().as_bytes();
    let send =
        |input: &mut std::process::ChildStdin, revision: u64, kind: &str, lease: Option<&Value>| {
            fixture::lease_frame(dir, kind, registry, revision);
            let mut job = json!({"revision":revision,"width":64,"height":64,
           "bsg_path":"scene.bsg","arena_path":"scene.bin"});
            if let Some(payload) = lease {
                job["command"] = json!("lease");
                job["samples"] = json!(1);
                job["lease_object"] = json!(ENTITY);
                job["lease"] = payload.clone();
            } else {
                job["cancel_previous"] = json!(true);
                job["denoise_start_sample"] = json!(0);
                job["progressive_samples"] = json!([1]);
            }
            writeln!(input, "{job}").unwrap();
        };
    let preview = |frame: &Value| {
        let bytes = fs::read(frame["shm_path"].as_str().unwrap()).unwrap();
        bytes[64..64 + 64 * 64 * 4].to_vec()
    };
    // An unchanged BSG digest must not suppress a new external BLAS, and
    // the first ordinary revision after release must restore the CPU proxy.
    send(&mut input, 1, "proxy", None);
    let proxy = preview(&read());
    let mut start = None;
    for (i, (_, payload)) in exports.iter().enumerate() {
        let revision = if i == 0 { 2 } else { i as u64 + 3 };
        let kind = if i % 2 == 0 { "proxy" } else { "triangle" };
        send(&mut input, revision, kind, Some(payload));
        let frame = read();
        assert_eq!(frame["revision"], revision, "{frame}");
        assert_eq!(frame["blas_builds"], 1, "{frame}");
        let release = read();
        assert_eq!(release["released"], revision, "{release}");
        assert_eq!(release["stats"]["host_readback_bytes"], 0);
        if i == 0 {
            assert_ne!(preview(&frame), proxy, "leased frame still shows the proxy");
            send(&mut input, 3, "proxy", None);
            assert_eq!(preview(&read()), proxy, "lease leaked into ordinary render");
        }
        if i == 7 {
            start = Some(resources(child.id()));
        }
    }
    let end = resources(child.id());
    eprintln!(
        "100 lease cycles (FD, VRAM MiB) {:?} -> {end:?}",
        start.unwrap()
    );
    assert_eq!(start.unwrap(), end);
    drop(input);
    assert!(child.wait().unwrap().success());
    drop(exports);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert_eq!(live_allocations(), baseline);
}
#[cfg(target_os = "macos")]
fn metal_lease(bin: &Path, dir: &Path) {
    use ba_fluid_gpu::{gpu_context::GpuContext, interop::cached_mesh, mesher::FluidMesh};
    use std::os::{fd::AsRawFd, unix::process::CommandExt};
    let ctx = GpuContext::for_interop().unwrap();
    let (xyz, indices, _) = mesh("lease");
    let mesh = FluidMesh {
        positions: xyz.as_chunks::<3>().0.to_vec(),
        normals: vec![[0., 0., 1.]; 4],
        velocities: vec![[0.; 3]; 4],
        indices: indices.into_iter().map(|i| i as u32).collect(),
        ..Default::default()
    };
    let export = cached_mesh(&ctx, &mesh).unwrap();
    let memory = export.descriptors()[0].as_raw_fd();
    let id = u64::from_ne_bytes(export.device_id()[..8].try_into().unwrap());
    let lease = serde_json::json!({"memory_fd": memory, "bytes":export.handle().2,
        "registry_id":id,"vertices":4,"triangles":2,"value":1});
    fs::rename(dir.join("worker.exr"), dir.join("canonical.exr")).unwrap();
    write(dir, "proxy");
    let mut cmd = candidate(bin, dir, "METAL");
    // SAFETY: fcntl is async-signal safe. The parent retains the completed,
    // immutable shared allocation until the child has joined.
    unsafe {
        cmd.pre_exec(move || {
            if libc::fcntl(memory, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let text = checked(
        cmd.args(["--lease-object", ENTITY, "--lease", &lease.to_string()])
            .output()
            .unwrap(),
    );
    let stats: serde_json::Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    let psnr = compare(dir, "canonical.exr", "worker.exr");
    eprintln!("Metal lease PSNR={psnr:.8} dB; {stats}");
    assert_eq!(stats["host_readback_bytes"], 0);
    assert!(psnr >= 60.);
}
