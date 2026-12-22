//! `cargo run -p ba-commands --features script --example cycles_stream -- rna|gpu|rain|atlas DIR`
//! Separate processes for high-water RSS. "gpu" requires the reference PNG
//! left by "rna"; each run warms the same tiny proxy before timing.
#[cfg(not(all(feature = "script", any(target_os = "macos", target_os = "linux"))))]
fn main() {
    eprintln!("requires --features script and MetalRT or OptiX");
}

#[cfg(all(feature = "script", any(target_os = "macos", target_os = "linux")))]
fn main() {
    use ba_commands::handlers::gpu;
    use ba_protocol::BaConfig;
    use serde_json::Value;

    let mode = std::env::args().nth(1).expect("rna or gpu");
    assert!(matches!(mode.as_str(), "gpu" | "rna" | "rain" | "atlas"));
    let dir = std::path::absolute(std::env::args().nth(2).expect("output directory")).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let backend = if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    };
    let cfg = BaConfig {
        cycles_device: backend.into(),
        gpu_slot_prefix: Some(
            std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".baku/gpu-slot"),
        ),
        ..Default::default()
    };
    let _permit = ba_supervisor::Permit::acquire_with_prefix(
        cfg.max_gpu_sessions,
        &ba_supervisor::gpu_slot_prefix(&cfg),
    )
    .unwrap();
    gpu::run_command(gpu::settings(&cfg, true), || {
        gpu::acquire()?;
        measure(&mode, &dir, backend, cfg);
        Ok(Value::Null)
    })
    .unwrap();
}

#[cfg(all(feature = "script", any(target_os = "macos", target_os = "linux")))]
#[allow(clippy::too_many_arguments)]
fn render_png(
    handlers: &ba_commands::HandlerRegistry,
    specs: &ba_spec::SpecRegistry,
    engine: &mut ba_commands::NativeEngine,
    state: &mut ba_commands::SessionState,
    cfg: &mut ba_protocol::BaConfig,
    path: std::path::PathBuf,
    width: i32,
    height: i32,
    samples: i32,
) -> Result<f64, ba_core::dom::ShimError> {
    let out = handlers
        .dispatch(
            "render.frame",
            &serde_json::json!({
                "path": path,
                "engine": "CYCLES",
                "frame": 1,
                "width": width,
                "height": height,
                "samples": samples,
                "detail": true,
            }),
            engine,
            state,
            cfg,
            specs,
        )
        .map_err(|e| ba_core::dom::ShimError::invalid(e.message))?;
    Ok(out["elapsed_ms"].as_f64().unwrap_or(0.0))
}

#[cfg(all(feature = "script", any(target_os = "macos", target_os = "linux")))]
fn measure(mode: &str, dir: &std::path::Path, backend: &str, mut cfg: ba_protocol::BaConfig) {
    use ba_commands::{HandlerRegistry, NativeEngine, SessionState, handlers::render};
    use ba_spec::SpecRegistry;
    use serde_json::json;
    use std::time::Instant;
    let mut engine = NativeEngine::init_default(true).unwrap();
    assert_eq!(
        render::activate_cycles_device(&mut engine, backend)
            .unwrap()
            .0,
        backend
    );
    let mut state = SessionState::new("m2-grid");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    engine.file_reset(160, 120, 4, 24).unwrap();
    let code = r#"
const sc=C.scene;
sc.render.engine='CYCLES';
sc.cycles.device='GPU';
sc.cycles.use_denoising=false;
sc.cycles.use_adaptive_sampling=false;
sc.cycles.seed=19;
sc.render.dither_intensity=0;
const light=D.lights.new('Sun','SUN');
light.energy=2;
sc.collection.objects.link(D.objects.new('Sun',light));
const camera=D.objects.new('Camera',D.cameras.new('Camera'));
sc.collection.objects.link(camera);
camera.location=[0,0,9];
sc.camera=camera;
return true;
"#;
    handlers
        .dispatch(
            "script.run",
            &json!({"code":code}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    if mode == "atlas" {
        return atlases(&mut engine, dir, &mut cfg);
    }
    if mode == "rain" {
        return droplets(&mut engine, dir, &mut cfg);
    }
    engine
        .mesh_upload(
            "Surface",
            &[-0.1, -0.1, 0., 0.1, -0.1, 0., 0., 0.1, 0.],
            &[0, 1, 2],
            &[3],
            true,
        )
        .unwrap();
    render_png(
        &handlers,
        &specs,
        &mut engine,
        &mut state,
        &mut cfg,
        dir.join("proxy.png"),
        160,
        120,
        4,
    )
    .unwrap();
    if std::env::var_os("BAKU_INTEROP_COLD").is_some() {
        engine.gpu_release().unwrap();
    }
    let (bridge, cycles, total) = if mode == "rna" {
        let mut xyz = Vec::with_capacity(501 * 501 * 3);
        let mut faces = Vec::with_capacity(500_000 * 3);
        for y in 0..=500 {
            for x in 0..=500 {
                xyz.extend([(x - 250) as f32 / 128., (y - 250) as f32 / 128., 0.]);
                if x < 500 && y < 500 {
                    let v = y * 501 + x;
                    faces.extend([v, v + 1, v + 502, v + 502, v + 501, v]);
                }
            }
        }
        let sizes = vec![3; 500_000];
        let start = Instant::now();
        engine
            .mesh_upload("Surface", &xyz, &faces, &sizes, true)
            .unwrap();
        let bridge = start.elapsed();
        let render_ms = render_png(
            &handlers,
            &specs,
            &mut engine,
            &mut state,
            &mut cfg,
            dir.join("rna.png"),
            160,
            120,
            4,
        )
        .unwrap();
        (bridge, render_ms, start.elapsed())
    } else {
        use ba_commands::external::{Surface, with_surface};
        use ba_fluid_gpu::{gpu_context::GpuContext, interop::Export};
        let ctx = GpuContext::for_interop().expect("external device");
        let shader = ctx.create_shader("grid", include_str!("grid.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grid"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        let n = 501 * 501u32;
        let bytes = u64::from(n) * 16 + 500_000 * 12;
        let start = Instant::now();
        // SAFETY: every word is written exactly once by the grid shader.
        // No outstanding encoder, bind group or public handle is retained.
        let buffer = unsafe {
            Export::produce(&ctx, bytes, |buffer, encoder| {
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(n.div_ceil(128), 1, 1);
            })
        }
        .expect("export");
        let surface = Surface {
            object: "Surface",
            count: n,
            triangles: 500_000,
            bounds: [-1.953125, -1.953125, 0., 1.953125, 1.953125, 0.],
        };
        // SAFETY: single-user proxy at identity, diffuse, no modifiers or
        // motion blur. grid.wgsl constructs valid indices by construction.
        let (bridge, cycles) = unsafe {
            with_surface(&mut engine, surface, buffer, |eng| {
                let bridge = start.elapsed();
                let ms = render_png(
                    &handlers,
                    &specs,
                    eng,
                    &mut state,
                    &mut cfg,
                    dir.join("gpu.png"),
                    160,
                    120,
                    4,
                )?;
                Ok((bridge, ms))
            })
        }
        .unwrap()
        .expect("Cycles did not consume external geometry");
        let elapsed = start.elapsed();
        if std::env::var_os("BAKU_INTEROP_PROFILE").is_some() {
            render_png(
                &handlers,
                &specs,
                &mut engine,
                &mut state,
                &mut cfg,
                dir.join("restored.png"),
                160,
                120,
                4,
            )
            .unwrap();
            let rgba = |name: &str| image::open(dir.join(name)).unwrap().to_rgba8().into_raw();
            assert!(
                rgba("proxy.png") == rgba("restored.png"),
                "external frame leaked into normal playback"
            );
        }
        (bridge, cycles, elapsed)
    };
    // SAFETY: getrusage initializes the local structure on success.
    let mut usage = std::mem::MaybeUninit::uninit();
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
        0
    );
    let peak = unsafe { usage.assume_init() }.ru_maxrss as f64
        / if cfg!(target_os = "macos") {
            1e6
        } else {
            1e6 / 1024.
        };
    let pixels = |name: &str| image::open(dir.join(name)).unwrap().to_rgba8().into_raw();
    let reference = pixels("rna.png");
    assert!(reference != pixels("proxy.png"), "missing visible geometry");
    let actual = pixels(&format!("{mode}.png"));
    assert_eq!(reference.len(), actual.len());
    let diffs = reference.iter().zip(&actual).map(|(a, b)| a.abs_diff(*b));
    let max = diffs.clone().max().unwrap();
    let mse = diffs.map(|v| f64::from(v).powi(2)).sum::<f64>() / reference.len() as f64;
    let psnr = 10. * (255f64.powi(2) / mse).log10();
    eprintln!(
        "GRID {mode} {backend} bridge_ms={:.3} cycles_ms={cycles:.3} wall_ms={:.3} peak_mb={peak:.1} psnr={psnr:.3} max={max}",
        bridge.as_secs_f64() * 1000.,
        total.as_secs_f64() * 1000.
    );
    assert!(psnr >= 60. && max <= 1);
}

#[cfg(all(feature = "script", any(target_os = "macos", target_os = "linux")))]
fn droplets(
    engine: &mut ba_commands::NativeEngine,
    dir: &std::path::Path,
    config: &mut ba_protocol::BaConfig,
) {
    use ba_commands::{
        HandlerRegistry, SessionState,
        external::{Surface, with_surface},
    };
    use ba_fluid_gpu::precipitation::{PrecipitationField, RainConfig};
    use ba_spec::SpecRegistry;
    use serde_json::json;
    let mut rain = RainConfig {
        drops: 512,
        domain_min: [-0.5, -0.5, 0.],
        domain_max: [0.5, 0.5, 1.],
        ..Default::default()
    };
    rain.optics.width = 6.;
    let mut field = PrecipitationField::for_droplets(rain).unwrap();
    let (count, export) = field.droplets(3).unwrap().expect("visible rain");
    let mut state = SessionState::new("m2-rain");
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    handlers
        .dispatch(
            "script.run",
            &json!({"code": r#"
const sc=C.scene;
sc.camera.location=[0,0,2.3];
const cloud=D.pointclouds.new("Rain");
cloud.resize(1);
sc.collection.objects.link(D.objects.new("Rain",cloud));
return true;
"#}),
            engine,
            &mut state,
            config,
            &specs,
        )
        .unwrap();
    let surface = Surface {
        object: "Rain",
        count,
        triangles: 0,
        bounds: [-4., -4., -4., 4., 4., 4.],
    };
    // SAFETY: a new local point cloud at identity, no modifiers or motion;
    // the analytic field is bounded by the test domain, blades are disabled.
    unsafe {
        with_surface(engine, surface, export, |eng| {
            render_png(
                &handlers,
                &specs,
                eng,
                &mut state,
                config,
                dir.join("drops.png"),
                160,
                160,
                4,
            )
        })
    }
    .unwrap()
    .expect("external points");
    let source = field.frame(3).unwrap();
    assert_eq!(source.streaks.len(), count as usize);
    let mut xyz = vec![];
    let mut radius = vec![];
    for s in source.streaks {
        xyz.extend_from_slice(&s.head[..3]);
        radius.push(0.5 * s.head[3]);
    }
    handlers
        .dispatch(
            "script.run",
            &json!({
                "code": r#"
const cloud=D.objects["Rain"].data;
cloud.resize(params.radius.length);
const a=cloud.attributes;
const r=a.get("radius") || a.new("radius","FLOAT","POINT");
a.get("position").data.foreach_set("vector",new Float32Array(params.xyz));
r.data.foreach_set("value",new Float32Array(params.radius));
return true;
"#,
                "params": {"xyz": xyz, "radius": radius},
            }),
            engine,
            &mut state,
            config,
            &specs,
        )
        .unwrap();
    render_png(
        &handlers,
        &specs,
        engine,
        &mut state,
        config,
        dir.join("drops-reference.png"),
        160,
        160,
        4,
    )
    .unwrap();
    let load = |name: &str| image::open(dir.join(name)).unwrap().to_rgba8().into_raw();
    let actual = load("drops.png");
    let reference = load("drops-reference.png");
    assert_eq!(actual.len(), reference.len());
    assert!(reference.windows(5).any(|w| w[0] != w[4]));
    let errors = actual.iter().zip(&reference).map(|(x, y)| x.abs_diff(*y));
    let max = errors.clone().max().unwrap();
    let mse = errors.map(|d| f64::from(d).powi(2)).sum::<f64>() / actual.len() as f64;
    let psnr = 10. * (255f64.powi(2) / mse).log10();
    eprintln!("DROPLETS count={count} PSNR={psnr} max={max}");
    assert!(max <= 1 && psnr >= 60.);
}

#[cfg(all(feature = "script", any(target_os = "macos", target_os = "linux")))]
fn atlases(
    engine: &mut ba_commands::NativeEngine,
    dir: &std::path::Path,
    config: &mut ba_protocol::BaConfig,
) {
    use ba_commands::{HandlerRegistry, SessionState, external::with_image};
    use ba_fluid_gpu::{
        gpu_context::GpuContext,
        precipitation::{Bead, DropletMesher, PrecipitationField, RainConfig, SurfaceDrops},
        thin_film::{ThinFilmConfig, ThinFilmSolver},
    };
    use ba_spec::SpecRegistry;
    use serde_json::json;
    let mut state = SessionState::new("m2-atlas");
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    handlers
        .dispatch(
            "script.run",
            &json!({
                "code": r#"
await bpy.ops.mesh.primitive_plane_add({size:5});
const m=D.materials.new("Surface");
m.use_nodes=true;
C.active_object.data.materials.append(m);
const n=m.node_tree.nodes,l=m.node_tree.links;
n.clear();
const image=D.images.new("Wetness",128,128);
image.colorspace_settings.name="Non-Color";
const tex=n.new("ShaderNodeTexImage"); tex.image=image;
const emit=n.new("ShaderNodeEmission");
l.new(tex.outputs["Color"],emit.inputs["Color"]);
l.new(emit.outputs["Emission"],n.new("ShaderNodeOutputMaterial").inputs["Surface"]);
return true;
"#,
                "atomic": false,
            }),
            engine,
            &mut state,
            config,
            &specs,
        )
        .unwrap();
    let load = |name: &str| image::open(dir.join(name)).unwrap().to_rgba8().into_raw();
    let check = |engine: &mut ba_commands::NativeEngine,
                     state: &mut SessionState,
                     config: &mut ba_protocol::BaConfig,
                     label: &str,
                     atlas,
                     mask: Vec<f32>| {
        let gpu = format!("{label}-gpu.png");
        let cpu = format!("{label}-cpu.png");
        render_png(
            &handlers,
            &specs,
            engine,
            state,
            config,
            dir.join("placeholder.png"),
            128,
            128,
            2,
        )
        .unwrap();
        with_image(engine, "Wetness", atlas, |eng| {
            render_png(
                &handlers,
                &specs,
                eng,
                state,
                config,
                dir.join(&gpu),
                128,
                128,
                2,
            )
        })
        .unwrap()
        .expect("image import");
        let reference: Vec<_> = mask.into_iter().flat_map(|a| [a, a, a, 1.]).collect();
        handlers
            .dispatch(
                "script.run",
                &json!({
                    "code": r#"const im=D.images["Wetness"];im.pixels=new Float32Array(params.rgba);im.update();return true;"#,
                    "params": {"rgba": reference},
                    "atomic": false,
                }),
                engine,
                state,
                config,
                &specs,
            )
            .unwrap();
        engine.gpu_release().unwrap();
        render_png(
            &handlers,
            &specs,
            engine,
            state,
            config,
            dir.join(&cpu),
            128,
            128,
            2,
        )
        .unwrap();
        let a = load(&gpu);
        let b = load(&cpu);
        assert!(
            b != load("placeholder.png"),
            "atlas did not change the image"
        );
        assert_eq!(a.len(), b.len());
        let delta = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y));
        let max = delta.clone().max().unwrap();
        let mse = delta.map(|d| f64::from(d).powi(2)).sum::<f64>() / a.len() as f64;
        let psnr = 10. * (255f64.powi(2) / mse).log10();
        eprintln!("ATLAS {label} PSNR={psnr} max={max}");
        assert!(psnr >= 60. && max <= 1);
    };
    let ctx = GpuContext::for_interop().unwrap();
    let cfg = ThinFilmConfig {
        resolution: [128, 128],
        ..Default::default()
    };
    let mut film = ThinFilmSolver::new(ctx.clone(), cfg).unwrap();
    let cells = (0..128 * 128)
        .map(|i| {
            if i / 128 % 17 < 8 && i % 128 > 32 {
                [0.0003, 0., 0., 1.]
            } else {
                [0.; 4]
            }
        })
        .collect::<Vec<_>>();
    film.write_state(&cells).unwrap();
    film.step_frame(1. / 60., None).unwrap();
    let wet = film.wetness_atlas().unwrap();
    check(
        engine,
        &mut state,
        config,
        "wetness",
        wet,
        film.read_state().unwrap().iter().map(|p| p[3]).collect(),
    );
    let rain_config = RainConfig::resolve(&json!({
        "thin_film":{"resolution":[128,128],"origin":[-0.9,0.,0.],"width_m":1.8,"height_m":2.},
        "domain_min":[-1.,-1.,0.],"domain_max":[1.,1.,3.],
        "wind":[0.,3.],"rate_mm_hr":90.,"drops":4096
    }))
    .unwrap();
    let mut rain = PrecipitationField::for_wetness(rain_config).unwrap();
    let rain_mask = rain.wetness_atlas(5).unwrap().unwrap();
    let wet_cells = rain.frame(5).unwrap().film;
    let mask = wet_cells[..128 * 128]
        .iter()
        .map(|p| p[3])
        .collect::<Vec<_>>();
    assert!(mask.iter().any(|&x| x > 0.), "no rain reached the film");
    check(engine, &mut state, config, "rain", rain_mask, mask);
    let drops = SurfaceDrops {
        count: 64,
        sliding: 0,
        width_m: 0.06,
        height_m: 0.06,
        mist: 0.8,
        ..Default::default()
    };
    let mesher = DropletMesher::new(ctx, &drops).unwrap();
    let bead = Bead {
        body: [0.05, 0.02, 0., 0.],
        trail: [0.01, 0.04, 0., 0.002],
        history: [0.03, 0.03, 0.004, 0.],
        ..Default::default()
    };
    let (mesh, mask) = mesher.mesh_with_atlas(&[bead]).unwrap();
    check(
        engine,
        &mut state,
        config,
        "condensation",
        mask.unwrap(),
        mesh.clear[mesh.clear.len() - 128 * 128..].to_vec(),
    );
}