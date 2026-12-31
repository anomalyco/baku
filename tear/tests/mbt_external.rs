//! M2: publish, resize, drop and re-import single-use outputs. Run in an
//! isolated process with a real GPU; the ordinary suite remains GPU-free.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use ba_commands::external::{Surface, with_surface};
use ba_commands::handlers::{gpu, render};
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::ShimError;
use ba_fluid_gpu::{gpu_context::GpuContext, interop::Export};
use ba_core::engine_abi::BaConfig;
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

#[path = "support/scene.rs"]
mod scene;

struct HeldPermit(std::fs::File);

impl Drop for HeldPermit {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn acquire_permit(limit: usize, prefix: &std::path::Path) -> HeldPermit {
    for index in 1..=limit.max(1) {
        let path = std::path::PathBuf::from(format!("{}-{index}.lock", prefix.display()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .expect("open gpu permit lock");
        if file.try_lock().is_ok() {
            return HeldPermit(file);
        }
    }
    panic!("no free GPU permit");
}

fn descriptors() -> usize {
    let folder = if cfg!(target_os = "linux") {
        "/proc/self/fd"
    } else {
        "/dev/fd"
    };
    std::fs::read_dir(folder).unwrap().count()
}

#[test]
#[ignore = "real Cycles MetalRT / OptiX; needs a GPU slot and the M2 native build"]
fn topology_and_handoff() {
    let backend = if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    };
    let cfg = BaConfig {
        gpu_slot_prefix: Some(
            std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".baku/gpu-slot"),
        ),
        ..Default::default()
    };
    let _permit = acquire_permit(
        cfg.max_gpu_sessions,
        &ba_commands::engine_os::gpu_slot_prefix(&cfg),
    );
    gpu::run_command(gpu::settings(&cfg, true), || {
        gpu::acquire()?;
        let mut engine = NativeEngine::init_default(true).unwrap();
        assert_eq!(
            render::activate_cycles_device(&mut engine, backend)
                .unwrap()
                .0,
            backend
        );
        let ctx = GpuContext::for_interop().unwrap();
        let shader = ctx.create_shader("mesh-mbt", include_str!("support/stream.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        let dir = tempfile::tempdir().unwrap();
        let png = dir.path().join("test.png");
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let draw = |eng: &mut NativeEngine| {
            let mut state = SessionState::new("mbt-external");
            let mut config = cfg.clone();
            handlers
                .dispatch(
                    "render.frame",
                    &json!({
                        "path": &png,
                        "engine": "CYCLES",
                        "frame": 1,
                        "width": 48,
                        "height": 36,
                        "samples": 1,
                        "attach": "none",
                    }),
                    eng,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .map_err(|e| ShimError::invalid(e.message))?;
            Ok::<_, ShimError>(image::open(&png).unwrap().to_rgba8().into_raw())
        };
        let make = |rows: u32| {
            let n = 500 * rows;
            let t = 998 * rows.saturating_sub(1);
            // SAFETY: producer writes all words and retains no bindings.
            unsafe {
                Export::produce(&ctx, u64::from(n * 16 + t * 12), |buffer, encoder| {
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
        };
        property(r#gen::vec(r#gen::u32_range(4..=72), 96..=96), |_, tail| {
            let mut scene = scene::Scene::new(&mut engine);
            scene.js(r#"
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
camera.location=[0,0,9];
sc.camera=camera;
return true;
"#);
            let mut start = 0;
            for (step, rows) in [0, 1000, 6, 64].into_iter().chain(tail).enumerate() {
                if rows == 0 {
                    prop_assert!(make(0).is_none());
                    scene
                        .engine
                        .mesh_upload("Fluid", &[], &[], &[], true)
                        .unwrap();
                    continue;
                }
                let n = 500 * rows;
                let t = 998 * (rows - 1);
                let mut xyz = Vec::with_capacity(n as usize * 3);
                let mut faces = Vec::with_capacity(t as usize * 3);
                for i in 0..n {
                    xyz.extend([
                        (i % 500) as f32 / 128. - 2.,
                        (i / 500) as f32 / 32. - 1.,
                        0.,
                    ]);
                    if i % 500 < 499 && i + 500 < n {
                        let v = i as i32;
                        faces.extend([v, v + 1, v + 501, v + 501, v + 500, v]);
                    }
                }
                scene
                    .engine
                    .mesh_upload("Fluid", &xyz, &faces, &vec![3; t as usize], true)
                    .unwrap();
                if step % 17 == 0 {
                    scene.js(r#"
const mat=D.materials.new("Diffuse");
mat.diffuse_color=[0.08,0.6,0.25,1.];
const slots=D.objects["Fluid"].data.materials;
slots.clear(); slots.append(mat);
return true;
"#);
                }
                scene.engine.gpu_release().unwrap();
                let reference = draw(scene.engine).unwrap();
                scene
                    .engine
                    .mesh_upload(
                        "Fluid",
                        &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
                        &[0, 1, 2],
                        &[3],
                        true,
                    )
                    .unwrap();
                // Model cancellation before consumption by abandoning an export.
                if step % 11 == 0 {
                    drop(make(rows).unwrap())
                }
                let surface = Surface {
                    object: "Fluid",
                    count: n,
                    triangles: t,
                    bounds: [
                        -2.,
                        -1.,
                        0.,
                        499. / 128. - 2.,
                        (rows - 1) as f32 / 32. - 1.,
                        0.,
                    ],
                };
                // SAFETY: sole identity proxy, diffuse shader, one offline frame.
                let actual =
                    unsafe { with_surface(scene.engine, surface, make(rows).unwrap(), draw) }
                        .unwrap()
                        .unwrap();
                prop_assert_eq!(reference.len(), actual.len());
                let mut err = 0u64;
                for (&a, &b) in reference.iter().zip(&actual) {
                    let d = a.abs_diff(b);
                    prop_assert!(d <= 1);
                    err += u64::from(d) * u64::from(d);
                }
                prop_assert!(err * 1_000_000 <= 255 * 255 * reference.len() as u64);
                if step == 4 {
                    start = descriptors()
                }
            }
            ctx.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(30)),
                })
                .unwrap();
            let allocations = ba_fluid_gpu::interop::live_allocations();
            let end = descriptors();
            eprintln!(
                "100 topology transitions: fds {start} -> {end}; live GPU slabs {allocations}"
            );
            prop_assert_eq!(allocations, 0);
            prop_assert!(end <= start);
        })
        .runs(1)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("M2-FENCED-PROXY")
        .check();
        Ok(Value::Null)
    })
    .unwrap();
}

#[test]
fn invalid_exports_never_register() {
    // Invalid descriptors and uninitialised/invalid surfaces must return None
    // without dereferencing handles or invoking the render callback.
    property(r#gen::u32_range(2..=500_000), |_, count| {
        let bytes = 28 * u64::from(count) - 1;
        prop_assert!(unsafe { Export::receive(bytes, [0; 16], Vec::new()) }.is_none());
        #[cfg(target_os = "macos")]
        {
            let f = std::os::fd::OwnedFd::from(tempfile::tempfile().unwrap());
            prop_assert!(unsafe { Export::receive(bytes, [0; 16], vec![f]) }.is_none());
        }
        #[cfg(target_os = "linux")]
        {
            let make_export = || {
                let a = std::os::fd::OwnedFd::from(tempfile::tempfile().unwrap());
                let b = std::os::fd::OwnedFd::from(tempfile::tempfile().unwrap());
                unsafe { Export::receive(bytes, [0; 16], vec![a, b]) }.unwrap()
            };
            let mut cpu_engine = NativeEngine::init_default(false).unwrap();
            let valid = Surface {
                object: "Fluid",
                count,
                triangles: count,
                bounds: [-1., -1., -1., 1., 1., 1.],
            };
            let out = unsafe {
                with_surface::<()>(&mut cpu_engine, valid, make_export(), |_| {
                    panic!("GPU-disabled engine must not invoke render")
                })
            }
            .unwrap();
            prop_assert!(out.is_none());

            let mut gpu_engine = NativeEngine::init_default(true).unwrap();
            for bad in [
                Surface {
                    object: "bad\0name",
                    count,
                    triangles: count,
                    bounds: [0.; 6],
                },
                Surface {
                    object: "Fluid",
                    count: 1,
                    triangles: 0,
                    bounds: [0.; 6],
                },
                Surface {
                    object: "Fluid",
                    count,
                    triangles: count,
                    bounds: [f32::NAN, 0., 0., 1., 1., 1.],
                },
                Surface {
                    object: "Fluid",
                    count,
                    triangles: count,
                    bounds: [2., 0., 0., 1., 1., 1.],
                },
                Surface {
                    object: "Fluid",
                    count,
                    triangles: count,
                    bounds: [-1., -1., -1., 1., 1., 1.],
                },
            ] {
                let out = unsafe {
                    with_surface::<()>(&mut gpu_engine, bad, make_export(), |_| {
                        panic!("unwired/invalid surface must not invoke render")
                    })
                }
                .unwrap();
                prop_assert!(out.is_none());
            }
        }
    })
    .runs(16)
    .property_id("M2-TRUNCATED-SLAB")
    .check();
}