//! Exercise the real actor/renderer protocol with a world-space XPBD capture.
//! `cargo run -p ba-daemon --example cloth_worker -- DIR`
#[cfg(not(all(
    feature = "script",
    feature = "farm",
    any(target_os = "macos", target_os = "linux")
)))]
fn main() {}

#[cfg(all(
    feature = "script",
    feature = "farm",
    any(target_os = "macos", target_os = "linux")
))]
fn main() {
    use ba_cloth_gpu::{PRESETS, Settings, Solver, Topology};
    use ba_commands::{
        HandlerRegistry, NativeEngine, SessionState,
        external::Surface,
        render_executor::{Operation, Outcome, RenderExecutor, Scene, Task},
    };
    use ba_daemon::{ServerOptions, renderer::Local};
    use ba_protocol::BaConfig;
    use ba_spec::SpecRegistry;
    use serde_json::json;
    use std::path::PathBuf;

    let arg = std::env::args().nth(1).expect("output directory");
    if arg == "--render-worker" {
        return ba_daemon::renderer::serve().unwrap();
    }
    let dir = std::path::absolute(arg).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = BaConfig {
        cycles_device: if cfg!(target_os = "macos") {
            "METAL"
        } else {
            "OPTIX"
        }
        .into(),
        gpu_slot_prefix: Some(
            PathBuf::from(std::env::var_os("HOME").unwrap()).join(".baku/gpu-slot"),
        ),
        ..Default::default()
    };
    let mut engine = NativeEngine::init_default(false).unwrap();
    let mut state = SessionState::new("m2-xpbd");
    engine.file_reset(96, 96, 4, 24).unwrap();
    let code = r#"
const sc=C.scene;
sc.render.engine='CYCLES';
sc.cycles.device='GPU';
sc.cycles.samples=4;
sc.cycles.use_denoising=false;
sc.cycles.use_adaptive_sampling=false;
sc.render.dither_intensity=0;
const light=D.lights.new('Sun','SUN');
light.energy=2;
sc.collection.objects.link(D.objects.new('Sun',light));
const camera=D.objects.new('Camera',D.cameras.new('Camera'));
sc.collection.objects.link(camera);
camera.location=[0,0,6];
sc.camera=camera;
return true;
"#;
    HandlerRegistry::new()
        .dispatch(
            "script.run",
            &json!({"code":code}),
            &mut engine,
            &mut state,
            &mut config,
            &SpecRegistry::load_all(),
        )
        .unwrap();
    let opts = ServerOptions {
        session_id: format!("m2-{}", std::process::id()),
        gpu: true,
        ..Default::default()
    };
    let mut worker = Local::new(&opts);
    let scratch = tempfile::tempdir().unwrap();
    let stage = |engine: &NativeEngine, name: &str| {
        let path = scratch.path().join(".render.blend");
        engine.file_save_exact(&path).unwrap();
        let digest = ba_commands::render_executor::staged_digest(&path).unwrap();
        ba_commands::render_bake::capture_scoped(engine, &scratch.path().join(".render-pixels"))
            .unwrap();
        Task {
            farm_job: None,
            op: Operation::Frame,
            frames: Some((1, 1)),
            config: config.clone(),
            params: json!({"engine":"CYCLES","device":"GPU","path":dir.join(name),"file_format":"PNG"}),
            scene: Scene::Exact {
                revision: 1,
                routing: ba_commands::render_executor::routing(engine),
                digest,
                document_path: None,
            },
            scratch: scratch.path().to_owned(),
            extensions: Vec::new(),
            metal_tile_cap: None,
        }
    };
    let rest = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let triangles = [[0, 1, 2], [2, 3, 0]];
    let topology = Topology::new(&rest, &triangles, &[], &[0.; 4], PRESETS[0]).unwrap();
    let mut solver = Solver::new_for_render(topology, Settings::default(), &[], &[]).unwrap();
    solver.enqueue(&rest, &[]).unwrap();
    let export = solver.render_surface(&triangles).unwrap().expect("export");
    assert_eq!(solver.transfers, 0);
    engine
        .mesh_upload(
            "Cloth",
            &[0., 0., 0., 0.1, 0., 0., 0., 0.1, 0.],
            &[0, 1, 2],
            &[3],
            true,
        )
        .unwrap();
    worker.reserve(&config).unwrap();
    let surface = Surface {
        object: "Cloth",
        count: 4,
        triangles: 2,
        bounds: [-2., -2., -1., 2., 2., 1.],
    };
    // SAFETY: a dedicated local identity proxy and a single exact Cycles
    // frame. The producer validates the snapshot; no file supplies handles.
    let streamed =
        unsafe { worker.execute_external(stage(&engine, "stream.png"), surface, export) }.unwrap();
    assert!(matches!(streamed, Outcome::Rendered(_)));
    // Independent reference: read back the same snapshot only after rendering.
    let points = solver.drain().unwrap().remove(0);
    engine
        .mesh_upload(
            "Cloth",
            points.as_flattened(),
            &[0, 1, 2, 2, 3, 0],
            &[3, 3],
            true,
        )
        .unwrap();
    let _ = std::fs::remove_dir_all(scratch.path().join(".render-pixels"));
    worker.reserve(&config).unwrap();
    let standard = worker.execute(stage(&engine, "reference.png")).unwrap();
    assert!(matches!(standard, Outcome::Rendered(_)));
    let pixels = |name: &str| image::open(dir.join(name)).unwrap().to_rgba8().into_raw();
    let actual = pixels("stream.png");
    let reference = pixels("reference.png");
    assert!(reference.windows(5).any(|window| window[0] != window[4]));
    assert_eq!(reference.len(), actual.len());
    let mut squared = 0u64;
    let mut max = 0;
    for (&a, &b) in actual.iter().zip(&reference) {
        let d = a.abs_diff(b);
        max = max.max(d);
        squared += u64::from(d).pow(2);
    }
    let psnr = 10. * (255f64.powi(2) * actual.len() as f64 / squared as f64).log10();
    eprintln!("XPBD worker PSNR={psnr} max={max}");
    assert!(max <= 1 && psnr >= 60.);
}
