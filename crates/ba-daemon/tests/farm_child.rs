//! Native containment and pixel parity through the installed renderer.
#![cfg(feature = "farm")]

use ba_commands::{
    HandlerRegistry, NativeEngine, SessionState, handlers::render::render_farm_unit, render_export,
};
use ba_farm::{Device, Product, Recipe, Unit, sandbox};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
#[cfg(unix)]
use std::process::Stdio;
use std::{fs, path::Path};

struct Editor {
    commands: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
}

impl Editor {
    fn new(engine: &mut NativeEngine, device: &str) -> Self {
        let mut editor = Self {
            commands: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("farm-child"),
            config: BaConfig::default(),
        };
        editor.call(engine, "session.reset", json!({"width":256,"height":144}));
        editor.call(
            engine,
            "script.run",
            json!({"params":{"device":device}, "code":r#"
        const sc=C.scene;
        sc.render.engine='CYCLES';
        sc.cycles.device=params.device;
        sc.cycles.use_denoising=false;
        const cam=D.objects.new('Cam', D.cameras.new('Cam'));
        sc.collection.objects.link(cam);
        cam.location=[4,-4,3];
        cam.rotation_euler=Vector([0,0,0]).sub(cam.location).to_track_quat('-Z','Y').to_euler();
        sc.camera=cam;
        await bpy.ops.mesh.primitive_cube_add({size:1.4});
        const light=D.objects.new('Key',D.lights.new('Key','POINT'));
        sc.collection.objects.link(light);
        light.data.energy=800;
        light.location=[3,-2,4];
        return true;"#}),
        );
        editor
    }

    fn call(&mut self, engine: &mut NativeEngine, cmd: &str, params: Value) -> Value {
        self.commands
            .dispatch(
                cmd,
                &params,
                engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )
            .unwrap()
    }
}

// A container can prohibit nested user namespaces. Verify the kernel's
// refusal independently; a broken farm launcher alone must never count as
// an unsupported host.
#[cfg(target_os = "linux")]
fn namespaces_denied() -> bool {
    let probe = std::process::Command::new("/usr/bin/bwrap")
        .args([
            "--unshare-user",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--",
            "/usr/bin/true",
        ])
        .env_clear()
        .output()
        .unwrap();
    !probe.status.success()
        && String::from_utf8_lossy(&probe.stderr)
            .contains("No permissions to create a new namespace")
}

fn cpu_child(dir: &Path, scene: &[u8], task: &Value) -> Option<Vec<u8>> {
    let daemon_path = daemon_bin();
    let daemon = daemon_path.as_path();
    let library = ba_daemon::cycles_runtime_dir().unwrap();
    let lib = library.as_path();
    let input = dir.join("scene.blend");
    fs::write(&input, scene).unwrap();
    let output = dir.join("out");
    #[cfg(unix)]
    let linked = {
        if let Some(index) = ba_protocol::farm::linked::Index::parse(scene).unwrap() {
            let tree = dir.join("linked");
            fs::create_dir(&tree).unwrap();
            let mut rest = scene;
            for (name, len) in index.entries() {
                let (file, tail) = rest.split_at(len);
                let dst = tree.join(name);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::write(&dst, file).unwrap();
                rest = tail;
            }
            true
        } else {
            false
        }
    };
    #[cfg(unix)]
    {
        let launch = sandbox::command_with_tree(daemon, lib, &input, &output, Device::Cpu, linked);
        #[cfg(target_os = "linux")]
        if !sandbox::available(Device::Cpu) && namespaces_denied() {
            assert!(
                launch.is_err(),
                "a refused namespace must not produce a command"
            );
            assert!(!output.exists(), "a refused launch must not create a frame");
            eprintln!("kernel denied a user namespace: checked fail-closed refusal");
            return None;
        }
        let mut child = launch.unwrap().stdin(Stdio::piped()).spawn().unwrap();
        let mut owner = child.stdin.take().unwrap();
        ba_protocol::write_frame(&mut owner, task).unwrap();
        let result = child.wait_with_output().unwrap();
        drop(owner);
        assert!(
            result.status.success(),
            "{}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        );
        Some(sandbox::read_output(&output).unwrap())
    }
    #[cfg(windows)]
    {
        use std::time::{Duration, Instant};
        fs::create_dir(&output).unwrap();
        let mut job =
            sandbox::windows::Job::spawn(daemon, lib, &input, &output, Device::Cpu).unwrap();
        job.start(&ba_protocol::encode_frame(task).unwrap())
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            if let Some(success) = job.try_wait().unwrap() {
                assert!(success, "AppContainer renderer refused unit");
                break;
            }
            assert!(Instant::now() < deadline, "AppContainer renderer timed out");
            std::thread::sleep(Duration::from_millis(30));
        }
        Some(sandbox::read_output(&output).unwrap())
    }
}

fn reference_task() -> Value {
    let recipe = Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 64,
        height: 64,
        percentage: 100,
        samples: 1,
    };
    let unit = Unit {
        ordinal: 0,
        frame: 1,
        recipe_index: 0,
    };
    json!({"recipe":recipe,"unit":unit,"probe":true})
}

#[test]
fn desktop_process_even_with_a_valid_probe_is_refused_before_blender_init() {
    let temp = tempfile::tempdir().unwrap();
    let (reader, mut writer) = std::io::pipe().unwrap();
    ba_protocol::write_frame(&mut writer, &reference_task()).unwrap();
    drop(writer);
    let result = std::process::Command::new(daemon_bin())
        .arg("--render-child")
        .current_dir(temp.path())
        .stdin(reader)
        .output()
        .unwrap();
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    assert!(
        message.contains("not bubblewrap's init")
            || message.contains("missing syscall filter")
            || message.contains("missing Seatbelt")
            || message.contains("not in an AppContainer"),
        "{message}"
    );
    assert!(!temp.path().join(sandbox::FRAME_FILE).exists());
}

#[test]
fn contained_cycles_reference() {
    let temp = tempfile::tempdir().unwrap();
    let Some(png) = cpu_child(temp.path(), b"baku/reference/1", &reference_task()) else {
        return;
    };
    ba_farm::png::validate(&png, [64, 64]).unwrap();
}

#[test]
fn cpu_child_enforces_containment_pixel_parity_and_export_policy() {
    let mut engine_owned = NativeEngine::init_default(false).unwrap();
    let engine = &mut engine_owned;
    let root = tempfile::tempdir().unwrap();
    let mut editor = Editor::new(engine, "CPU");
    let before = editor.call(engine, "session.info", json!({"digest":true}));
    let scene = render_export::seal(engine, root.path()).expect("valid self-contained export");
    let after = editor.call(engine, "session.info", json!({"digest":true}));
    for key in ["digest", "dirty", "filepath", "snapshots_count"] {
        assert_eq!(before[key], after[key], "{key}");
    }
    for product in [Product::Sequence, Product::Tile] {
        let recipe = Recipe {
            product,
            device: Device::Cpu,
            width: 256,
            height: 144,
            percentage: 100,
            samples: 4,
        };
        let unit = Unit {
            ordinal: 1,
            frame: 3,
            recipe_index: 0,
        };
        let dir = root.path().join(format!("{product:?}"));
        fs::create_dir(&dir).unwrap();
        let remote = cpu_child(&dir, &scene, &json!({"recipe":recipe,"unit":unit}));
        let home = render_farm_unit(
            engine,
            recipe,
            unit,
            &root.path().join(format!("home-{product:?}")),
        )
        .unwrap();
        let checked = ba_farm::png::canonical(&home, [256, 144]).unwrap();
        if let Some(remote) = remote {
            assert!(
                ba_farm::png::canonical(&remote, [256, 144]).unwrap() == checked,
                "child pixels changed"
            );
        }
        fs::write(root.path().join("outside.png"), checked).unwrap();
    }
    // External asset outside any project root (absolute path) is ALLOWED and
    // staged into a safe relative `_ext/<hash>/<file>` slot under `/in/linked/`.
    editor.call(
        engine,
        "script.run",
        json!({"code":"const img=D.images.load(params.path); img.use_fake_user=true; return true;","params":{"path":root.path().join("outside.png")}}),
    );
    let ext_bytes = render_export::seal(engine, root.path())
        .expect("external asset outside root must be allowed");
    let ext_index = ba_protocol::farm::linked::Index::parse(&ext_bytes)
        .unwrap()
        .unwrap();
    assert_eq!(ext_index.files.len(), 1);
    assert!(
        ext_index.files[0].0.starts_with("_ext/") && ext_index.files[0].0.ends_with("/outside.png"),
        "expected safe relative _ext slot, got {}",
        ext_index.files[0].0
    );
    // Verify the sandboxed child opens, rechecks inside `/in/linked`, and renders cleanly!
    {
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 256,
            height: 144,
            percentage: 100,
            samples: 4,
        };
        let unit = Unit {
            ordinal: 2,
            frame: 3,
            recipe_index: 0,
        };
        let dir = root.path().join("ext-child");
        fs::create_dir(&dir).unwrap();
        if let Some(remote) = cpu_child(&dir, &ext_bytes, &json!({"recipe":recipe,"unit":unit})) {
            let home =
                render_farm_unit(engine, recipe, unit, &root.path().join("ext-home")).unwrap();
            assert!(
                ba_farm::png::canonical(&remote, [256, 144]).unwrap()
                    == ba_farm::png::canonical(&home, [256, 144]).unwrap(),
                "external-asset child pixels changed"
            );
        }
    }

    // In-root `//` assets still preserve their clean project-relative paths.
    let project = root.path().canonicalize().unwrap().join("film");
    let shot = project.join("shots/s11/shot.blend");
    fs::create_dir_all(shot.parent().unwrap()).unwrap();
    fs::create_dir(project.join("assets")).unwrap();
    let texture = project.join("assets/tex.png");
    fs::copy(root.path().join("outside.png"), &texture).unwrap();
    engine.file_save(&shot, false, false).unwrap();
    editor.call(
        engine,
        "script.run",
        json!({"code":r#"
        const image=D.images.get('outside.png');
        image.use_fake_user=true;
        image.filepath='//../../assets/tex.png';
    "#}),
    );
    let bytes = render_export::seal(engine, root.path()).unwrap();
    let index = ba_protocol::farm::linked::Index::parse(&bytes)
        .unwrap()
        .unwrap();
    assert_eq!(index.scene, "shots/s11/shot.blend");
    assert_eq!(index.files.len(), 1);
    assert_eq!(index.files[0].0, "assets/tex.png");
    let tex = fs::read(texture).unwrap();
    assert_eq!(&bytes[index.scene_len..][..tex.len()], tex);

    // Sibling / parent-traversing regular asset outside project root is ALSO allowed
    // and rewritten into a safe relative `_ext/<hash>/outside.png` slot (ZERO `..` in Index!).
    editor.call(
        engine,
        "script.run",
        json!({"code":"D.images.get('outside.png').filepath='//../../../outside.png';"}),
    );
    let sib_bytes =
        render_export::seal(engine, root.path()).expect("sibling outside.png must be allowed");
    let sib_index = ba_protocol::farm::linked::Index::parse(&sib_bytes)
        .unwrap()
        .unwrap();
    assert_eq!(sib_index.scene, "shots/s11/shot.blend");
    assert_eq!(sib_index.files.len(), 1);
    assert!(
        sib_index.files[0].0.starts_with("_ext/") && sib_index.files[0].0.ends_with("/outside.png"),
        "expected sandboxed _ext slot, got {}",
        sib_index.files[0].0
    );
    {
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 256,
            height: 144,
            percentage: 100,
            samples: 4,
        };
        let unit = Unit {
            ordinal: 3,
            frame: 3,
            recipe_index: 0,
        };
        let dir = root.path().join("sib-child");
        fs::create_dir(&dir).unwrap();
        if let Some(remote) = cpu_child(&dir, &sib_bytes, &json!({"recipe":recipe,"unit":unit})) {
            let home =
                render_farm_unit(engine, recipe, unit, &root.path().join("sib-home")).unwrap();
            assert!(
                ba_farm::png::canonical(&remote, [256, 144]).unwrap()
                    == ba_farm::png::canonical(&home, [256, 144]).unwrap(),
                "sibling-asset child pixels changed"
            );
        }
    }

    // Sensitive credential & system paths (direct AND via symlink) MUST be hard-denied
    // with `asset_outside_root` and report the exact offending path locally.
    let fake_ssh = root.path().canonicalize().unwrap().join(".ssh");
    fs::create_dir_all(&fake_ssh).unwrap();
    let fake_key = fake_ssh.join("id_ed25519");
    fs::write(&fake_key, b"PRIVATE KEY").unwrap();
    let fake_baku = root.path().canonicalize().unwrap().join(".config/baku");
    fs::create_dir_all(&fake_baku).unwrap();
    let fake_identity = fake_baku.join("identity.key");
    fs::write(&fake_identity, b"BAKU IDENTITY").unwrap();

    for denied in [
        fake_key.to_string_lossy().into_owned(),
        fake_identity.to_string_lossy().into_owned(),
        "/proc/self/environ".to_owned(),
    ] {
        editor.call(
            engine,
            "script.run",
            json!({"code":"D.images.get('outside.png').filepath=params.path;","params":{"path":denied}}),
        );
        let err = render_export::seal_detailed(engine, root.path()).unwrap_err();
        assert_eq!(err.reason, render_export::ASSET_OUTSIDE_ROOT, "{denied}");
        assert!(
            err.local_detail().is_some_and(|d| d.contains(&denied)
                || d.contains("id_ed25519")
                || d.contains("identity.key")
                || d.contains("/proc/self/environ")),
            "missing offending path diagnostic for {denied}: {err:?}"
        );
    }
    #[cfg(unix)]
    {
        let evil_link = root
            .path()
            .canonicalize()
            .unwrap()
            .join("innocent_albedo.png");
        std::os::unix::fs::symlink(&fake_key, &evil_link).unwrap();
        editor.call(
            engine,
            "script.run",
            json!({"code":"D.images.get('outside.png').filepath=params.path;","params":{"path":evil_link}}),
        );
        let err = render_export::seal_detailed(engine, root.path()).unwrap_err();
        assert_eq!(err.reason, render_export::ASSET_OUTSIDE_ROOT);
        let detail = err
            .local_detail()
            .expect("symlink refusal must include local detail");
        assert!(
            detail.contains("innocent_albedo.png") && detail.contains("id_ed25519"),
            "symlink refusal must expose both link and canonical target locally: {detail}"
        );
    }
    // Restore clean image filepath, and verify an external font file outside
    // the project root (mirroring `/usr/share/fonts/...`) also stages cleanly
    // into `/in/linked/_ext/...` and opens inside the contained child.
    editor.call(
        engine,
        "script.run",
        json!({"code":"D.images.get('outside.png').filepath='//../../assets/tex.png';"}),
    );
    let system_font = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/Library/Fonts/Arial.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    .into_iter()
    .map(std::path::PathBuf::from)
    .find(|p| p.is_file());
    if let Some(font_path) = system_font {
        editor.call(
            engine,
            "script.run",
            json!({
                "code": "const f = D.fonts.load(params.path); f.use_fake_user = true; return f.filepath;",
                "params": {"path": font_path}
            }),
        );
        let font_bytes = render_export::seal(engine, root.path())
            .expect("external system font outside root must be allowed");
        let font_index = ba_protocol::farm::linked::Index::parse(&font_bytes)
            .unwrap()
            .unwrap();
        assert!(
            font_index
                .files
                .iter()
                .any(|(slot, _)| slot.starts_with("_ext/") && slot.ends_with(".ttf")),
            "expected external font staged in _ext/, got {:?}",
            font_index.files
        );
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 256,
            height: 144,
            percentage: 100,
            samples: 4,
        };
        let unit = Unit {
            ordinal: 4,
            frame: 3,
            recipe_index: 0,
        };
        let dir = root.path().join("font-child");
        fs::create_dir(&dir).unwrap();
        let _ = cpu_child(&dir, &font_bytes, &json!({"recipe":recipe,"unit":unit}));
    }

    sealed_fluid_take_seeks_out_of_order_and_restores_proxies(engine);
}

#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore = "requires exclusive local Metal test capacity"]
async fn contained_metal_reference() {
    use std::time::Duration;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        process::Command,
        time::timeout,
    };

    assert_eq!(std::env::var("BAKU_GPU").as_deref(), Ok("1"));
    let root = tempfile::tempdir().unwrap();
    let work = root.path().canonicalize().unwrap();
    // This process never initializes a GPU. Only the Seatbelt child does.
    let scene = {
        let mut engine = NativeEngine::init_default(false).unwrap();
        let _editor = Editor::new(&mut engine, "GPU");
        render_export::seal(&engine, &work).unwrap()
    };
    let input = work.join("scene.blend");
    fs::write(&input, b"baku/reference/1").unwrap();
    let output = work.join("out");
    let library = ba_daemon::cycles_runtime_dir().unwrap();
    let daemon_path = daemon_bin();
    let daemon = daemon_path.as_path();
    let recipe = Recipe {
        device: Device::Metal,
        product: Product::Sequence,
        width: 64,
        height: 64,
        percentage: 100,
        samples: 1,
    };
    let unit = Unit {
        ordinal: 0,
        frame: 1,
        recipe_index: 0,
    };
    let command = sandbox::command(daemon, &library, &input, &output, Device::Metal).unwrap();
    let mut child = Command::from(command)
        .kill_on_drop(true)
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut requests = child.stdin.take().unwrap();
    let mut replies = child.stdout.take().unwrap();
    let production = Recipe {
        width: 128,
        height: 72,
        ..recipe
    };
    for (probe, recipe, unit) in [
        (true, recipe, unit),
        (false, production, unit),
        (
            false,
            production,
            Unit {
                ordinal: 1,
                frame: 2,
                ..unit
            },
        ),
    ] {
        let request = ba_protocol::encode_frame(&json!({
            "recipe":recipe, "unit":unit, "probe":probe, "retain":true
        }))
        .unwrap();
        requests.write_all(&request).await.unwrap();
        let reply: Value = timeout(Duration::from_secs(600), async {
            let len = replies.read_u32().await.unwrap();
            assert!((1..=2048).contains(&len));
            let mut bytes = vec![0; len as usize];
            replies.read_exact(&mut bytes).await.unwrap();
            serde_json::from_slice(&bytes).unwrap()
        })
        .await
        .expect("no Metal receipt");
        assert_eq!(reply["unit"], json!(unit));
        let start = reply["started_us"].as_u64().unwrap();
        assert!(start > 0 && reply["ended_us"].as_u64().unwrap() >= start);
        let image = sandbox::read_output(&output).unwrap();
        ba_farm::png::validate(&image, recipe.dimensions().unwrap()).unwrap();
        fs::remove_file(output.join(sandbox::FRAME_FILE)).unwrap();
        if probe {
            // Only the broker can replace the trusted warm-up placeholder.
            fs::write(&input, &scene).unwrap();
        }
    }
    drop(requests);
    let status = timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("orphaned Metal child")
        .unwrap();
    assert_eq!(status.code(), Some(125), "child must stop on parent EOF");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_warm_contained_child_20_frames_zero_leak_and_pixel_exact() {
    use std::time::{Duration, Instant};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt, BufReader},
        process::Command,
        time::timeout,
    };

    if !sandbox::available(Device::Cpu) && namespaces_denied() {
        eprintln!("kernel denied a user namespace: skipping warm Linux bwrap test");
        return;
    }

    let root = tempfile::tempdir().unwrap();
    let work = root.path().canonicalize().unwrap();
    let scene = {
        let mut engine = NativeEngine::init_default(false).unwrap();
        let _editor = Editor::new(&mut engine, "CPU");
        render_export::seal(&engine, &work).unwrap()
    };
    let recipe = Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 128,
        height: 72,
        percentage: 100,
        samples: 2,
    };

    // Baseline: cold one-shot contained child for frames 1..=3.
    let mut cold_ms = Vec::new();
    let mut cold_frames = Vec::new();
    for frame in 1..=3i32 {
        let unit = Unit {
            ordinal: (frame - 1) as u32,
            frame,
            recipe_index: 0,
        };
        let d = work.join(format!("cold-{frame}"));
        fs::create_dir(&d).unwrap();
        let t0 = Instant::now();
        let png = cpu_child(&d, &scene, &json!({"recipe": recipe, "unit": unit})).unwrap();
        cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        cold_frames.push(ba_farm::png::canonical(&png, [128, 72]).unwrap());
    }
    let cold_mean_ms = cold_ms.iter().sum::<f64>() / cold_ms.len() as f64;

    // Warm contained Linux bwrap child across 20 consecutive frames of ONE sealed offer.
    let warm_dir = work.join("warm");
    fs::create_dir(&warm_dir).unwrap();
    let input = warm_dir.join("scene.blend");
    fs::write(&input, &scene).unwrap();
    let output = warm_dir.join("out");
    let library = ba_daemon::cycles_runtime_dir().unwrap();
    let daemon_path = daemon_bin();
    let daemon = daemon_path.as_path();
    let warm = sandbox::linux::Isolation::default()
        .warm_command(daemon, &library, &input, &output, Device::Cpu, false)
        .unwrap();
    let mut child = Command::from(warm.command)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    drop(warm.info_write);
    let mut requests = child.stdin.take().unwrap();
    let mut replies = BufReader::new(child.stdout.take().unwrap());

    // Read bubblewrap's dedicated --info-fd 901 JSON and locate inner PID.
    let mut header = Vec::new();
    std::io::Read::read_to_end(&mut warm.info_read.unwrap(), &mut header).unwrap();
    let info: Value = serde_json::from_slice(&header).unwrap();
    let bwrap_pid = info["child-pid"].as_u64().unwrap() as u32;
    let inner_pid = timeout(Duration::from_secs(5), async {
        let children = format!("/proc/{bwrap_pid}/task/{bwrap_pid}/children");
        loop {
            if let Ok(text) = fs::read_to_string(&children)
                && let Some(pid) = text.split_ascii_whitespace().next()
                && let Ok(pid) = pid.parse::<u32>()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("inner render pid");

    let read_rss_kb = |pid: u32| -> u64 {
        fs::read_to_string(format!("/proc/{pid}/status"))
            .unwrap()
            .lines()
            .find_map(|line| {
                line.strip_prefix("VmRSS:")?
                    .split_ascii_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .unwrap_or(0)
    };

    let mut warm_ms = Vec::new();
    let mut rss_after_f2 = 0u64;
    let mut rss_after_f20 = 0u64;
    for frame in 1..=20i32 {
        if frame > 1 {
            sandbox::reset_output(&output).unwrap();
        }
        let unit = Unit {
            ordinal: (frame - 1) as u32,
            frame,
            recipe_index: 0,
        };
        let t0 = Instant::now();
        let request = ba_protocol::encode_frame(&json!({
            "recipe": recipe, "unit": unit, "probe": false, "retain": true
        }))
        .unwrap();
        requests.write_all(&request).await.unwrap();
        requests.flush().await.unwrap();
        let reply: Value = timeout(Duration::from_secs(120), async {
            let len = replies.read_u32().await.unwrap();
            assert!((1..=2048).contains(&len));
            let mut bytes = vec![0; len as usize];
            replies.read_exact(&mut bytes).await.unwrap();
            serde_json::from_slice(&bytes).unwrap()
        })
        .await
        .expect("no warm Linux receipt");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(reply["unit"], json!(unit));
        let image = sandbox::read_output(&output).unwrap();
        let canonical = ba_farm::png::canonical(&image, [128, 72]).unwrap();
        if frame <= 3 {
            assert_eq!(
                canonical,
                cold_frames[(frame - 1) as usize],
                "warm Linux child pixels diverged on frame {frame}"
            );
        }
        if frame >= 2 {
            warm_ms.push(elapsed_ms);
        }
        if frame == 2 {
            rss_after_f2 = read_rss_kb(inner_pid);
        }
        if frame == 20 {
            rss_after_f20 = read_rss_kb(inner_pid);
        }
    }
    let warm_mean_ms = warm_ms.iter().sum::<f64>() / warm_ms.len() as f64;
    let rss_delta_kb = rss_after_f20.saturating_sub(rss_after_f2);
    eprintln!(
        "LINUX_WARM_CHILD_BENCH: cold_mean_ms={cold_mean_ms:.1} warm_mean_ms={warm_mean_ms:.1} speedup={:.2}x rss_f2_kb={rss_after_f2} rss_f20_kb={rss_after_f20} rss_delta_kb={rss_delta_kb}",
        cold_mean_ms / warm_mean_ms
    );
    assert!(
        warm_mean_ms < cold_mean_ms,
        "warm child ({warm_mean_ms:.1} ms) must be faster than cold spawn ({cold_mean_ms:.1} ms)"
    );
    assert!(
        rss_delta_kb < 64 * 1024,
        "memory leak detected across 20 warm frames: +{rss_delta_kb} KiB"
    );

    // Dropping stdin must cleanly fence and terminate the contained child (code 125).
    drop(requests);
    let status = timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("orphaned Linux warm child")
        .unwrap();
    assert_eq!(status.code(), Some(125), "child must stop on parent EOF");
}

/// A worker can play the sealed copy after the home files are gone.
fn sealed_fluid_take_seeks_out_of_order_and_restores_proxies(engine: &mut NativeEngine) {
    use ba_commands::render_export::fluids::Bundle;
    use ba_fluid_gpu::{
        export::{BfluidFrame, write_bfluid_file},
        gas_solver::GasVolumeFrame,
        mesher::FluidMesh,
        vdb_writer::write_vdb_bytes,
    };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let cache = root.join("take");
    fs::create_dir(&cache).unwrap();
    for frame in 1..=4 {
        let mesh = FluidMesh {
            positions: vec![[frame as f32, 0., 0.], [0., 1., 0.], [0., 0., 0.]],
            normals: vec![[0., 0., 1.]; 3],
            velocities: vec![[0.; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        write_bfluid_file(
            &cache.join(format!("frame_{frame:04}.bfluid")),
            &BfluidFrame {
                frame,
                mesh,
                ..Default::default()
            },
        )
        .unwrap();
        let gas = GasVolumeFrame {
            frame,
            resolution: [8; 3],
            domain_min: [0.; 3],
            voxel_size: 0.1,
            active_bricks: vec![],
            total_density: 0.,
            max_temp_k: 300.,
            step_ms: 0.,
        };
        fs::write(
            cache.join(format!("smoke_{frame:04}.vdb")),
            write_vdb_bytes(&gas, false).unwrap(),
        )
        .unwrap();
    }
    engine.file_reset(128, 128, 1, 24).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("farm-fluid-test");
    let mut cfg = BaConfig::default();
    let mut script = |engine: &mut NativeEngine, code: &str| {
        handlers
            .dispatch(
                "script.run",
                &json!({"code":code}),
                engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap()["result"]
            .clone()
    };
    script(
        engine,
        r#"
    const s=C.scene; s.render.engine="CYCLES";
    const camera=D.objects.new("Cam",D.cameras.new("Cam"));
    s.collection.objects.link(camera); camera.location=[0,0,5]; s.camera=camera;
    const ob=D.objects.new("Water",D.meshes.new("Proxy"));
    s.collection.objects.link(ob);
    ob["baku_fluid_sequence_dir"]="//take";
    const v=D.volumes.new("Mist"); s.collection.objects.link(D.objects.new("Smoke",v));
    v.filepath="//take/smoke_0001.vdb"; v.is_sequence=true;
    v.frame_start=1; v.frame_duration=4; v.frame_offset=0;
    "#,
    );
    // A studio shot can use both keyed samples and volumes in a shared
    // sibling cache. The same parent traversal above the project is invalid.
    let shot = root.join("shots/s15/shot.blend");
    fs::create_dir_all(shot.parent().unwrap()).unwrap();
    fs::create_dir(root.join("edit")).unwrap();
    fs::write(root.join("edit/project.json"), b"{}").unwrap();
    fs::rename(&cache, root.join("caches")).unwrap();
    engine.file_save(&shot, false, false).unwrap();
    script(
        engine,
        r#"
        D.objects['Water']["baku_fluid_sequence_dir"]="//../../caches";
        D.volumes['Mist'].filepath="//../../caches/smoke_0001.vdb";
        C.scene.render.use_persistent_data=true;
    "#,
    );
    // External VDB volumes are refused with CACHE on native farm exports.
    assert_eq!(
        Bundle::capture(engine, &root, &[1, 2], true).err(),
        Some(render_export::CACHE)
    );
    script(
        engine,
        r#"
        D.objects.remove(D.objects['Smoke']);
        D.volumes.remove(D.volumes['Mist']);
    "#,
    );
    let sibling = Bundle::capture(engine, &root, &[1, 2], true)
        .unwrap()
        .unwrap();
    sibling
        .bind(engine, 2, &root)
        .unwrap()
        .finish(engine)
        .unwrap();
    assert_eq!(
        script(engine, "return C.scene.render.use_persistent_data;"),
        true
    );
    // Fluid proxy pointing into a denied credential directory is refused.
    let denied_dir = root.join(".ssh");
    fs::create_dir_all(&denied_dir).unwrap();
    script(
        engine,
        r#"D.objects['Water']["baku_fluid_sequence_dir"]="//../../.ssh";"#,
    );
    assert_eq!(
        Bundle::capture(engine, &root, &[1], true).err(),
        Some(render_export::ASSET_OUTSIDE_ROOT)
    );
    fs::rename(root.join("caches"), &cache).unwrap();
    script(
        engine,
        r#"
        D.objects['Water']["baku_fluid_sequence_dir"]="//take";
    "#,
    );
    engine
        .file_save(root.join("main.blend"), false, false)
        .unwrap();
    #[cfg(unix)]
    {
        // A symlink pointing into `.ssh` is still hard-denied after canonicalize!
        let ssh_key = denied_dir.join("id_ed25519");
        fs::write(&ssh_key, b"PRIVATE KEY").unwrap();
        std::os::unix::fs::symlink(&ssh_key, cache.join("frame_0005.bfluid")).unwrap();
        assert!(matches!(
            Bundle::capture(engine, &root, &[5], true),
            Err(render_export::ASSET_OUTSIDE_ROOT)
        ));
        let _ = fs::remove_file(cache.join("frame_0005.bfluid"));
    }
    let layers = root.join("layers");
    fs::create_dir(&layers).unwrap();
    ba_fluid_gpu::sequence::write_test_take(&layers).unwrap();
    script(
        engine,
        r#"
    for(const layer of ["liquid","spray","wetting","thin_film","shallow_water","foam"]) {
        const data = layer === "foam" ? D.meshes.new("Drops") : D.meshes.new(layer);
        const ob = D.objects.new(layer,data);
        C.scene.collection.objects.link(ob);
        ob["baku_fluid_layer"] = layer;
        ob["baku_fluid_sequence_dir"] = "//layers";
    }
    "#,
    );
    engine
        .file_save(root.join("main.blend"), false, false)
        .unwrap();
    // A second scene's out-of-range proxy must not block the active one.
    script(
        engine,
        r#"
        const unused=D.objects.new("Elsewhere",D.meshes.new("Unused"));
        const other=D.scenes.new("Other"); other.render.engine="CYCLES"; other.collection.objects.link(unused);
        unused["baku_fluid_sequence_dir"]="//absent";
    "#,
    );
    let local = ba_commands::render_export::fluids::Local::discover(engine)
        .unwrap()
        .unwrap();
    local.bind(engine, 2).unwrap().finish(engine).unwrap();

    // Instance-only objects count. The explicitly named liquid pattern
    // must win over the neighboring, valid but unrelated layer manifest.
    for frame in 1..=4 {
        fs::copy(
            cache.join(format!("frame_{frame:04}.bfluid")),
            layers.join(format!("alternate_{frame:04}.bfluid")),
        )
        .unwrap();
    }
    script(
        engine,
        r#"
        const group=D.collections.new("Instances");
        const proxy=D.objects.new("Explicit",D.meshes.new("InstanceMesh"));
        group.objects.link(proxy);
        proxy["baku_fluid_path"]="//layers/alternate_0001.bfluid";
        const instance=D.objects.new("Instance",null);
        C.scene.collection.objects.link(instance);
        instance.instance_type="COLLECTION"; instance.instance_collection=group;
    "#,
    );
    let local = ba_commands::render_export::fluids::Local::discover(engine)
        .unwrap()
        .unwrap();
    let bound = local.bind(engine, 2).unwrap();
    assert_eq!(
        script(
            engine,
            "return D.objects['Explicit'].data.vertices[0].co[0];"
        ),
        2.0
    );
    bound.finish(engine).unwrap();

    // Local playback may use a sibling take, even though it is outside
    // the export root. Missing later samples are not opened on frame 1.
    let nested = root.join("nested");
    fs::create_dir(&nested).unwrap();
    engine
        .file_save(nested.join("local.blend"), false, false)
        .unwrap();
    script(
        engine,
        r#"
        D.objects['Water']["baku_fluid_sequence_dir"]="//../take";
        D.objects['Explicit']["baku_fluid_path"]="//../layers/alternate_0001.bfluid";
        for(const name of ["liquid","spray","wetting","thin_film","shallow_water","foam"])
            D.objects[name]["baku_fluid_sequence_dir"]="//../layers";
    "#,
    );
    let local = ba_commands::render_export::fluids::Local::discover(engine)
        .unwrap()
        .unwrap();
    local.bind(engine, 1).unwrap().finish(engine).unwrap();
    assert!(local.bind(engine, 5).is_err());
    engine
        .file_save(root.join("main.blend"), false, false)
        .unwrap();
    script(
        engine,
        r#"
        D.objects['Water']["baku_fluid_sequence_dir"]="//take";
        D.objects['Explicit']["baku_fluid_path"]="//layers/alternate_0001.bfluid";
        for(const name of ["liquid","spray","wetting","thin_film","shallow_water","foam"])
            D.objects[name]["baku_fluid_sequence_dir"]="//layers";
    "#,
    );
    let sidecar = layers.join("spray_0001.scalars");
    let saved = fs::read(&sidecar).unwrap();
    fs::remove_file(&sidecar).unwrap();
    assert_eq!(
        Bundle::capture(engine, &root, &[1], true).err(),
        Some(render_export::MISSING_DATA)
    );
    fs::write(sidecar, saved).unwrap();
    // Different proxy clocks in one scene: a hold and reverse on a strided
    // index, a separate unindexed take, and unchanged scene-time VDB/Water.
    script(
        engine,
        r#"
        D.objects['Explicit']["baku_fluid_frames"]="[4,2,1,3]";
        D.objects['liquid']["baku_fluid_frames"]="[4,3,3,2]";
    "#,
    );
    let local = ba_commands::render_export::fluids::Local::discover(engine)
        .unwrap()
        .unwrap();
    let bound = local.bind(engine, 1).unwrap();
    let mapped = script(
        engine,
        "return [D.objects['Explicit'].data.vertices[0].co[0],D.objects['liquid'].data.attributes.get('foam').data[0].value];",
    );
    assert_eq!(mapped[0].as_f64(), Some(4.));
    assert_eq!(mapped[1].as_f64(), Some(0.75));
    bound.finish(engine).unwrap();
    engine
        .file_save(root.join("main.blend"), false, false)
        .unwrap();
    let take = Bundle::capture(engine, &root, &[1, 2, 3, 4], true)
        .unwrap()
        .unwrap();
    assert!(take.external());
    assert!(take.bytes.ends_with(b"BAFLUID1"));
    fs::remove_dir_all(layers).unwrap();
    let incoming = root.join("worker.blend");
    fs::write(&incoming, &take.bytes).unwrap();
    fs::remove_dir_all(&cache).unwrap();
    let remote = root.join("worker");
    fs::create_dir(&remote).unwrap();
    let mut task = reference_task();
    task["probe"] = json!(false);
    task["unit"]["frame"] = json!(2);
    if let Some(png) = cpu_child(&remote, &take.bytes, &task) {
        ba_farm::png::validate(&png, [64, 64]).unwrap();
    }
    engine.file_open_copy(&incoming).unwrap();
    let mut transferred = memmap2::MmapMut::map_anon(take.bytes.len()).unwrap();
    transferred.copy_from_slice(&take.bytes);
    drop(take);
    let take = Bundle::parse(transferred.make_read_only().unwrap()).unwrap();
    take.eligible(engine).unwrap();
    for frame in [4, 1, 3, 2] {
        let guard = take.bind(engine, frame, &root).unwrap();
        assert_eq!(
            script(
                engine,
                "return D.objects['Explicit'].data.vertices[0].co[0];"
            )
            .as_f64(),
            Some([4., 2., 1., 3.][frame as usize - 1])
        );
        let attributes = script(
            engine,
            r#"
            const field = (layer,key) => D.objects[layer].data.attributes.get(key).data[0].value;
            const film = D.objects["thin_film"].data.attributes.get("thickness");
            return [field("liquid","foam"),field("spray","kind"),field("spray","film_radius"),
                field("wetting","receiver"),Math.max(...Array.from(film.data, v => v.value)),
                field("shallow_water","height"),
                field("foam","kind"),field("foam","wall_limit")];"#,
        );
        let sample = if frame < 3 { 1.0 } else { 3.0 };
        assert_eq!(attributes[0], if frame == 4 { 0.25 } else { 0.75 });
        assert_eq!(attributes[1], 1.0);
        assert_eq!(attributes[2], attributes[7]);
        assert_eq!(attributes[3], 0.0);
        assert!((attributes[4].as_f64().unwrap() - 0.01 * sample).abs() < 1e-6);
        assert!(attributes[5].is_number());
        assert_eq!(attributes[6], 1.0);
        let actual = script(
            engine,
            "return D.objects['Water'].data.vertices[0].co[0];",
        );
        assert_eq!(actual.as_f64(), Some(frame as f64));
        guard.finish(engine).unwrap();
        assert_eq!(
            script(
                engine,
                "return [D.objects['foam'].data.name,D.objects['wetting'].data.vertices.length];"
            ),
            json!(["Drops", 0])
        );
        assert_eq!(
            script(
                engine,
                "return D.objects['Water'].data.name;"
            ),
            json!("Proxy")
        );
    }
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
