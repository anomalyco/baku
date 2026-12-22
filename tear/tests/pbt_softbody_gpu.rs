//! Signed volume, animated targets and contact on the production WGSL path.
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, PRESETS, SoftSolver},
};
use glam::Vec3;
use tear_pbt::prelude::*;

fn determinant(p: &[Point], tet: [u32; 4]) -> f32 {
    let [a, b, c, d] = tet.map(|i| Vec3::from(p[i as usize]));
    (b - a).cross(c - a).dot(d - a)
}
const TET: [u32; 4] = [0, 1, 2, 3];
const REST: [Point; 4] = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];

#[test]
fn signed_recovery_and_goal_motion() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(-1.0..=0.0), |_cx, j| {
        let mut pose = REST;
        pose[3][2] *= j as f32;
        let mut solver = SoftSolver::from_pose(
            Cage::explicit(REST.to_vec(), vec![TET]),
            &pose,
            &REST,
            &[1., 1., 1., 0.],
            PRESETS[3],
            Settings {
                iterations: 2,
                gravity: [0.; 3],
                ..Default::default()
            },
            &[],
            &[],
        )
        .unwrap();
        for i in 0..6 {
            let targets = REST.map(|[x, y, z]| [x + 0.001 * i as f32, y, z]);
            let p = solver.advance(&targets, &[]).unwrap();
            prop_assert_eq!(&p[..3], &targets[..3]);
            let ratio = determinant(&p, TET) / determinant(&REST, TET);
            prop_assert!(ratio > 0.);
            if i == 5 {
                prop_assert!((ratio - 1.).abs() < 0.03);
            }
        }
    })
    .property_id("P-SOFTBODY-1")
    .title("Negative signed volumes recover while three moving pins track exactly")
    .seed(0xb0d1)
    .slow_case_ms(Some(60000))
    .total_generation_timeout_ms(Some(180_000))
    .runs(24)
    .check();
}

#[test]
fn platen_compression() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let nodes = [
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0.1, 0.1, 0.],
        [0., 0.1, 0.],
        [0., 0., 0.1],
        [0.1, 0., 0.1],
        [0.1, 0.1, 0.1],
        [0., 0.1, 0.1],
    ];
    let faces = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let c = Cage::generate(&nodes, &faces, 2).unwrap();
    let rest = c.volume();
    property(r#gen::f64_range(0.02..=0.04), |_cx, depth| {
        let ceiling = |i| 0.103 - depth as f32 * i as f32 / 16.;
        let body = |z| {
            [
                [-1., -1., -0.003],
                [2., -1., -0.003],
                [-1., 2., -0.003],
                [-1., -1., z],
                [-1., 2., z],
                [2., -1., z],
            ]
        };
        let run = || {
            let mut solver = SoftSolver::new(
                Cage::explicit(c.nodes.clone(), c.tets.clone()),
                &c.nodes,
                &vec![0.; c.nodes.len()],
                PRESETS[1],
                Settings {
                    iterations: 6,
                    ..Default::default()
                },
                &body(ceiling(0)),
                &[[0, 1, 2], [3, 4, 5]],
            )
            .unwrap();
            for i in 1..=16 {
                solver.enqueue(&c.nodes, &body(ceiling(i))).unwrap();
            }
            solver.drain().unwrap()
        };
        let samples = run();
        prop_assert!(samples == run());
        for (frame, p) in samples.iter().enumerate() {
            prop_assert!(
                p.iter()
                    .all(|v| v[2] >= -0.00001 && v[2] <= ceiling(frame + 1) - 0.00299)
            );
            let mut volume = 0.;
            for &tet in &c.tets {
                let dv = determinant(p, tet) / 6.;
                prop_assert!(dv > 0.);
                volume += dv;
            }
            prop_assert!((volume / rest - 1.).abs() < 0.03);
        }
    })
    .property_id("P-SOFTBODY-2")
    .title("Muscle compressed 20–40%: positive tets, <3% volume loss, exact replay and contact")
    .seed(0xb0d2)
    // Each trial includes two cold solver builds and 32 real GPU frames.
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(360_000))
    .runs(12)
    .check();
}

#[test]
fn buffer_budget() {
    property(r#gen::f64_range(0.001..=100.), |_cx, scale| {
        let nodes = REST.map(|p| p.map(|x| x * scale as f32));
        let s = Settings {
            budget_mb: 0,
            ..Default::default()
        };
        let err = SoftSolver::new(
            Cage::explicit(nodes.to_vec(), vec![TET]),
            &nodes,
            &[0.; 4],
            PRESETS[2],
            s,
            &[],
            &[],
        )
        .err()
        .unwrap();
        prop_assert!(err.contains("budget"));
    })
    .property_id("P-SOFTBODY-3")
    .title("Zero GPU budget rejects even the smallest valid cage")
    .seed(0xb0d3)
    .check();
}

#[test]
fn keyed_playback_after_reopen() {
    use ba_commands::{HandlerRegistry, SessionState};
    use ba_protocol::{BaConfig, GpuMode};
    use ba_spec::SpecRegistry;
    use serde_json::json;

    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    property(r#gen::f64_range(0.04..=0.25), |_cx, side| {
        let (before, after) = {
            let mut engine = ba_commands::NativeEngine::new().unwrap();
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("body.blend");
            engine.file_reset(64, 64, 1, 24).unwrap();
            let handlers = HandlerRegistry::new();
            let specs = SpecRegistry::load_all();
            let mut state = SessionState::new("tear-softbody");
            let mut config = BaConfig {
                gpu: GpuMode::On,
                ..Default::default()
            };
            ba_commands::handlers::gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy"}),
                None,
            );
            let mut js = |eng: &mut ba_commands::NativeEngine, code: &str| {
                handlers
                    .dispatch(
                        "script.run",
                        &json!({"code":code,"params":{"side":side},"atomic":false}),
                        eng,
                        &mut state,
                        &mut config,
                        &specs,
                    )
                    .unwrap()["result"]
                    .take()
            };
            js(&mut engine, r#"
                const h=params.side,d=D.meshes.new("Tet");
                d.from_pydata([[0,0,0],[h,0,0],[0,h,0],[0,0,h]],[],
                              [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]);
                d.update();
                const o=D.objects.new("Tet",d); C.scene.collection.objects.link(o);
                o.modifiers.new("Soft","SOFT_BODY").settings.use_goal=false;
                return ba.softbody.solve({objects:["Tet"],frames:6,preset:"muscle",
                                          resolution:2,solver:"GPU",iterations:2});
            "#);
            let probe = r#"return [6,1,4,2,5,3].map(f=>{
                C.scene.frame_set(f);
                return Array.from(bulk.mesh_read({object:"Tet"}).positions);
            })"#;
            let before = js(&mut engine, probe);
            engine.file_save(&path, false, false).unwrap();
            engine.file_reset(64, 64, 1, 24).unwrap();
            engine.file_open(&path).unwrap();
            (before, js(&mut engine, probe))
        };
        prop_assert!(before[0] != before[1]);
        prop_assert_eq!(before, after);
    })
    .property_id("P-SOFTBODY-4")
    .title("Keyed GPU samples survive a file reset and nonsequential playback")
    .seed(0xb0d4)
    .runs(5)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .check();
}
