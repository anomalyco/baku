//! Automatic .bfluid proxy playback vs the RNA fallback on the same device.
#![cfg(all(
    feature = "script",
    feature = "farm",
    any(target_os = "macos", target_os = "linux")
))]
use ba_commands::{HandlerRegistry, NativeEngine, SessionState, handlers::render};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::PathBuf;

#[test]
#[ignore = "requires a real MetalRT/OptiX device"]
fn keyed_cache_streams_and_restores_the_proxy() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("sequence");
    std::fs::create_dir(&cache).unwrap();
    ba_fluid_gpu::sequence::write_test_take(&cache).unwrap();
    let backend = if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    };
    let mut config = BaConfig {
        gpu_slot_prefix: Some(
            PathBuf::from(std::env::var_os("HOME").unwrap()).join(".baku/gpu-slot"),
        ),
        cycles_device: backend.into(),
        ..Default::default()
    };
    let _permit = ba_supervisor::Permit::acquire_with_prefix(
        config.max_gpu_sessions,
        &ba_supervisor::gpu_slot_prefix(&config),
    )
    .unwrap();
    let mut engine = NativeEngine::init_default(true).unwrap();
    assert_eq!(
        render::activate_cycles_device(&mut engine, backend)
            .unwrap()
            .0,
        backend
    );
    let mut state = SessionState::new("cache-stream");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let preview_config = config.clone();
    let mut call = |cmd: &str, params: Value| {
        handlers
            .dispatch(cmd, &params, &mut engine, &mut state, &mut config, &specs)
            .unwrap()
    };
    call("session.reset", json!({"width":96,"height":64}));
    let code = r#"
const sc=C.scene;
sc.render.engine='CYCLES';
sc.cycles.device='GPU';
sc.cycles.use_denoising=false;
sc.cycles.use_adaptive_sampling=false;
sc.render.dither_intensity=0;
const light=D.lights.new('Sun','SUN');
light.energy=2;
sc.collection.objects.link(D.objects.new('Sun',light));
const camera=D.objects.new('Camera',D.cameras.new('Camera'));
sc.collection.objects.link(camera);
camera.location=[1,0.5,6];
sc.camera=camera;
const ob=D.objects.new("Liquid",D.meshes.new("LiquidProxy"));
sc.collection.objects.link(ob);
ob["baku_fluid_sequence_dir"]=params.cache;
ob["baku_fluid_layer"]="liquid";
ob["baku_fluid_frames"]="[3,1,1,3]";
return true;
"#;
    call("script.run", json!({"code":code,"params":{"cache":cache}}));
    let mut take = |name: &str| {
        let out = dir.path().join(name);
        let report = call(
            "render.sequence",
            json!({"frame_start":1,"frame_end":4,"out_dir":out,"device":"GPU","samples":2,"width":96,"height":64}),
        );
        assert_eq!(report["frames_rendered"], 4);
        let state = call(
            "script.run",
            json!({"code":"const ob=D.objects['Liquid'];const a=[ob.data.name,ob.data.vertices.length]; if(!ob.modifiers.length){const m=ob.modifiers.new('Fallback','TRIANGULATE');m.show_render=false;} return a;"}),
        );
        assert_eq!(state["result"], json!(["LiquidProxy", 0]));
        (1..=4)
            .map(|i| {
                image::open(out.join(format!("frame_{i:04}.png")))
                    .unwrap()
                    .to_rgba8()
                    .into_raw()
            })
            .collect::<Vec<_>>()
    };
    let actual = take("stream");
    assert_eq!(
        ba_commands::render_export::fluids::streamed_frames(),
        4,
        "GPU playback silently fell back"
    );
    let reference = take("fallback");
    assert_eq!(
        ba_commands::render_export::fluids::streamed_frames(),
        4,
        "modified proxy must materialize"
    );
    assert!(reference[0] != reference[1]);
    assert!(
        actual == reference,
        "streamed frames differ from the materialized cache"
    );

    // Production playback: a complex scene takes the materialized path,
    // replacing mesh IDs on each singleton render, including held frames.
    // Re-enter that path with persistent Cycles data and a second keyed
    // proxy. Neither proxy may survive as a transient evaluated mesh.
    call(
        "script.run",
        json!({"code":r#"
        C.scene.render.use_persistent_data=true;
        const ob=D.objects.new('SplashDetail',D.meshes.new('DetailProxy'));
        C.scene.collection.objects.link(ob);
        ob["baku_fluid_sequence_dir"]=params.cache;
        ob["baku_fluid_layer"]="liquid";
        ob["baku_fluid_frames"]="[1,3,3,1]";
        ob.location.x=0.5;
        ob.keyframe_insert("location", -1, 1);
        ob.location.x=1;
        ob.keyframe_insert("location", -1, 4);
    "#,"params":{"cache":cache}}),
    );
    let repeated = dir.path().join("keyed");
    let report = call(
        "render.sequence",
        json!({
            "frame_start":1, "frame_end":4, "out_dir":repeated,
            "device":"GPU", "samples":2, "width":96, "height":64
        }),
    );
    assert_eq!(report["frames_rendered"], 4);
    assert_eq!(report["chunk_size"], 1);
    assert_eq!(
        call(
            "script.run",
            json!({"code":r#"
        return [D.objects['Liquid'].data.name,D.objects['SplashDetail'].data.name,D.meshes.length];
    "#})
        )["result"],
        json!(["LiquidProxy", "DetailProxy", 2])
    );
    assert_eq!(ba_commands::render_export::fluids::streamed_frames(), 4);

    // A real disk-backed solve should publish one lightweight proxy while
    // editing. Saving must produce a portable track, even after a cache move.
    call("session.reset", json!({"width":96,"height":64}));
    let code = r#"
const sc=C.scene;
sc.render.engine="CYCLES";
sc.cycles.device="GPU";
sc.cycles.samples=2;
sc.cycles.use_denoising=false;
sc.cycles.use_adaptive_sampling=false;
sc.render.dither_intensity=0;
const camera=D.objects.new("Camera",D.cameras.new("Camera"));
sc.collection.objects.link(camera);
camera.location=[0,0,1.9];sc.camera=camera;
const light=D.lights.new("Sun","SUN");
light.energy=3;sc.collection.objects.link(D.objects.new("Sun",light));
return ba.fluid.solve({
    preset:"arterial_blood",foam:false,auto_material:false,allow_coarse:true,
    frames:3,sequence_dir:"active",layers:["liquid"],playback:"keyed",
    resolution:[32,32,32],domain_min:[-0.5,-0.5,0],domain_max:[0.5,0.5,1],
    emitters:[{shape:{Sphere:{center:[0,0,0.54],radius:0.16}},
        initial_velocity:[0.5,0,0],continuous:false}],
    output_object:"Splash",max_particles:12000
}).gpu_fluid.mesh;
"#;
    let solved = call(
        "script.run",
        json!({"root":dir.path(),"code":code,"timeout_ms":90000}),
    );
    assert_eq!(solved["result"]["uploads"], 1, "{solved}");
    let inspect = json!({"code":"const a=D.collections['Splash'].objects;return [a.length,D.objects['Splash'].data.vertices.length];"});
    assert_eq!(call("script.run", inspect.clone())["result"], json!([1, 0]));
    let picture = |file: &str| json!({"path":dir.path().join(file),"engine":"CYCLES","device":"GPU","frame":2,"width":96,"height":64,"samples":2});
    call("render.frame", picture("live.png"));
    assert_eq!(ba_commands::render_export::fluids::streamed_frames(), 5);
    let mut clipped = picture("outside.png");
    clipped["frame"] = json!(4);
    call("render.frame", clipped);
    assert_eq!(ba_commands::render_export::fluids::streamed_frames(), 5);
    call(
        "script.run",
        json!({"code":"C.view_layer.material_override=D.materials.new('Override'); return true;"}),
    );
    call("render.frame", picture("override.png"));
    assert_eq!(
        ba_commands::render_export::fluids::streamed_frames(),
        5,
        "material overrides require a real mesh"
    );
    call(
        "script.run",
        json!({"code":"C.view_layer.material_override=null; return true;"}),
    );
    let mut cpu = picture("cpu.png");
    cpu["device"] = json!("CPU");
    call("render.frame", cpu);
    assert_eq!(ba_commands::render_export::fluids::streamed_frames(), 5);
    engine.scene_set_frame(2).unwrap();
    let preview = render::watch_preview_options(
        &mut engine,
        &preview_config,
        2,
        &json!({"width":96,"height":64}),
    )
    .unwrap();
    let preview = image::load_from_memory(&preview).unwrap().to_rgba8();
    assert!(
        preview == image::open(dir.path().join("live.png")).unwrap().to_rgba8(),
        "preview lost the live fluid"
    );
    assert_eq!(ba_commands::render_export::fluids::streamed_frames(), 6);
    let mut call = |cmd: &str, params: Value| {
        handlers
            .dispatch(cmd, &params, &mut engine, &mut state, &mut config, &specs)
            .unwrap()
    };
    let blend = dir.path().join("portable.blend");
    call("session.save", json!({"path":blend,"copy":true}));
    assert_eq!(call("script.run", inspect)["result"], json!([1, 0]));
    let staged = dir.path().join("post.blend");
    call(
        "script.run",
        json!({"code":"return true;","post":{"save":staged}}),
    );
    std::fs::rename(dir.path().join("active"), dir.path().join("moved")).unwrap();
    call("session.open", json!({"path":blend}));
    call("render.frame", picture("portable.png"));
    let read = |name: &str| {
        image::open(dir.path().join(name))
            .unwrap()
            .to_rgba8()
            .into_raw()
    };
    call("session.open", json!({"path":staged}));
    call("render.frame", picture("post.png"));
    assert!(
        read("post.png") == read("portable.png"),
        "script post.save left a cache-only proxy"
    );
    let live = read("live.png");
    let portable = read("portable.png");
    assert!(live.windows(5).any(|w| w[0] != w[4]));
    assert!(
        read("outside.png") != live,
        "a clipped frame kept the previous sample"
    );
    if let Some(stock) = std::env::var_os("BA_STOCK_BLENDER") {
        let out = std::process::Command::new(stock)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("BLENDER_SYSTEM_RESOURCES")
            .args(["-b", "--factory-startup", "--disable-autoexec"])
            .arg(&blend)
            .arg("-o")
            .arg(dir.path().join("stock#"))
            .args(["-F", "PNG", "-f", "2", "--", "--cycles-device", "CPU"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            read("stock2.png") == read("cpu.png"),
            "stock CPU and live materialized CPU differ"
        );
        eprintln!("KEYED stock CPU cache-free parity: exact");
    }
    let max = live
        .iter()
        .zip(&portable)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap();
    let mse = live
        .iter()
        .zip(&portable)
        .map(|(x, y)| f64::from(x.abs_diff(*y)).powi(2))
        .sum::<f64>()
        / live.len() as f64;
    let psnr = 10. * (255f64.powi(2) / mse).log10();
    eprintln!("KEYED liquid live vs portable PSNR={psnr} max={max}");
    assert!(max <= 1 && psnr >= 60.);
}
