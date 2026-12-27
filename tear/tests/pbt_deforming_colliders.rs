//! Property-based and ABI/FFI tests for deforming mesh & actor colliders and
//! automatic snow-to-solid per-vertex contact feedback.

use ba_ffi::{
    BA_OBSTACLE_ACTOR, BA_OBSTACLE_DEFORMING_MESH, BA_OBSTACLE_KIND_MASK, BA_OBSTACLE_STICKY,
    BA_SNOW_SOLID_ACTOR, BA_SNOW_SOLID_DEFORMING_MESH, BaObstacle, BaSnowSolid, BaStatus,
    ba_host_api, ba_scene_free, ba_scene_new, ba_scene_snow_apply_contact,
    ba_scene_snow_vertex_contact,
};
use ba_fluid_gpu::collider::{
    DeformingBvh, DeformingMeshData, DeformingMeshFrame, SNOW_DEFORM_HEADER_FLOATS,
    SNOW_DEFORM_NODE_FLOATS,
};
use glam::Vec3;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn box_tris() -> Vec<[u32; 3]> {
    vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
}

fn box_verts(min: [f32; 3], max: [f32; 3]) -> Vec<[f32; 3]> {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
}

#[test]
fn pbt_swept_aabb_convexity_and_zero_alloc_refit() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let tris = box_tris();
    for _case in 0..64 {
        let mut frames = Vec::new();
        for f in 0..5 {
            let base = box_verts([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]);
            let verts = base
                .into_iter()
                .map(|p| {
                    [
                        p[0] + rng.f32(-0.08, 0.08),
                        p[1] + rng.f32(-0.08, 0.08),
                        p[2] + rng.f32(-0.08, 0.08),
                    ]
                })
                .collect();
            frames.push(DeformingMeshFrame {
                frame: f,
                vertices: verts,
            });
        }
        let mesh = DeformingMeshData::new(tris.clone(), frames);
        mesh.validate().unwrap();
        let mut bvh = DeformingBvh::new(&mesh).unwrap();
        let mut fluid_buf = Vec::with_capacity(bvh.node_count() * 2);
        let mut snow_buf = Vec::with_capacity(bvh.snow_slot_floats());
        assert_eq!(
            bvh.snow_slot_floats(),
            SNOW_DEFORM_HEADER_FLOATS + bvh.node_count() * SNOW_DEFORM_NODE_FLOATS
        );
        let fc = fluid_buf.capacity();
        let sc = snow_buf.capacity();
        let dt = 1.0 / 24.0;
        let mut pos = Vec::new();
        let mut vel = Vec::new();
        for end_f in 1..=4u32 {
            bvh.refit_step(&mesh, end_f, dt);
            bvh.pack_fluid_nodes(128, &mut fluid_buf);
            bvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut snow_buf);
            assert_eq!(fluid_buf.capacity(), fc);
            assert_eq!(snow_buf.capacity(), sc);
            let (lo, hi) = bvh.swept_bounds();
            for _ in 0..8 {
                let alpha = rng.f32(0.0, 1.0);
                let t = f64::from(end_f - 1) + f64::from(alpha);
                mesh.sample_into(t, dt, &mut pos, &mut vel);
                for (i, p) in pos.iter().enumerate() {
                    for c in 0..3 {
                        assert!(p[c] >= lo[c] - 1e-6 && p[c] <= hi[c] + 1e-6);
                        let a = mesh.frames[(end_f - 1) as usize].vertices[i][c];
                        let b = mesh.frames[end_f as usize].vertices[i][c];
                        assert!((p[c] - ((1.0 - alpha) * a + alpha * b)).abs() < 1e-5);
                        if alpha > 0.0 {
                            assert!((vel[i][c] - (b - a) / dt).abs() < 1e-3);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn pbt_thin_closed_box_pseudonormal_sign_and_affine_velocity() {
    let mut rng = Rng(0x517c_c1b7_2722_0a95);
    let tris = box_tris();
    let dt = 1.0 / 24.0;
    for _case in 0..64 {
        let half_t = rng.f32(0.0005, 0.02);
        let hx = rng.f32(0.05, 0.3);
        let hz = rng.f32(0.05, 0.3);
        let v0 = box_verts([-hx, -half_t, -hz], [hx, half_t, hz]);
        let v_lin = Vec3::new(rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0));
        let v1: Vec<[f32; 3]> = v0
            .iter()
            .map(|&p| (Vec3::from(p) + v_lin * dt).to_array())
            .collect();
        let mesh = DeformingMeshData::new(
            tris.clone(),
            vec![
                DeformingMeshFrame {
                    frame: 0,
                    vertices: v0,
                },
                DeformingMeshFrame {
                    frame: 1,
                    vertices: v1,
                },
            ],
        );
        // Interior probe
        let px = rng.f32(-0.8 * hx, 0.8 * hx);
        let py = rng.f32(-0.5 * half_t, 0.5 * half_t);
        let pz = rng.f32(-0.8 * hz, 0.8 * hz);
        let alpha = rng.f32(0.01, 1.0);
        let shift = v_lin * (alpha * dt);
        let (n_in, d_in, vs_in) = mesh.evaluate_sdf_and_velocity(
            (Vec3::new(px, py, pz) + shift).to_array(),
            f64::from(alpha),
            dt,
        );
        assert!(d_in < 0.0, "expected inside thin box, got {d_in}");
        assert!((Vec3::from(n_in).length() - 1.0).abs() < 1e-4);
        assert!((Vec3::from(vs_in) - v_lin).length() < 1e-3);

        // Exterior probe (including edge & corner Voronoi regions)
        let ox = if rng.next_u64() & 1 == 0 {
            hx + rng.f32(0.001, 0.1)
        } else {
            -hx - rng.f32(0.001, 0.1)
        };
        let oy = rng.f32(-0.05, 0.05);
        let oz = rng.f32(-hz - 0.05, hz + 0.05);
        let (n_out, d_out, vs_out) = mesh.evaluate_sdf_and_velocity(
            (Vec3::new(ox, oy, oz) + shift).to_array(),
            f64::from(alpha),
            dt,
        );
        assert!(d_out > 0.0, "expected outside thin box, got {d_out}");
        assert!((Vec3::from(n_out).length() - 1.0).abs() < 1e-4);
        assert!((Vec3::from(vs_out) - v_lin).length() < 1e-3);
    }
}

#[test]
fn c_abi_sizes_and_appended_host_slots() {
    assert_eq!(size_of::<BaSnowSolid>(), 52);
    assert_eq!(size_of::<BaObstacle>(), 48);
    assert_eq!(BA_SNOW_SOLID_DEFORMING_MESH, 6);
    assert_eq!(BA_SNOW_SOLID_ACTOR, 7);
    assert_eq!(BA_OBSTACLE_STICKY, 1);
    assert_eq!(BA_OBSTACLE_DEFORMING_MESH & BA_OBSTACLE_KIND_MASK, 256);
    assert_eq!(BA_OBSTACLE_ACTOR & BA_OBSTACLE_KIND_MASK, 512);
    assert_eq!(BA_OBSTACLE_DEFORMING_MESH & BA_OBSTACLE_STICKY, 0);
    assert_eq!(BA_OBSTACLE_ACTOR & BA_OBSTACLE_STICKY, 0);

    let api = unsafe { &*ba_host_api() };
    assert_eq!(
        api.scene_snow_vertex_contact as *const () as usize,
        ba_scene_snow_vertex_contact as *const () as usize
    );
    assert_eq!(
        api.scene_snow_apply_contact as *const () as usize,
        ba_scene_snow_apply_contact as *const () as usize
    );

    let mut scene = 0u64;
    assert_eq!(unsafe { ba_scene_new(&mut scene) }, BaStatus::Ok);
    let mut len = 0usize;
    assert_eq!(
        unsafe { ba_scene_snow_vertex_contact(scene, 0, 0, std::ptr::null_mut(), 0, &mut len) },
        BaStatus::InvalidArgument
    );
    assert_eq!(
        unsafe { ba_scene_snow_apply_contact(scene, 0, 0) },
        BaStatus::InvalidArgument
    );
    assert_eq!(unsafe { ba_scene_free(scene) }, BaStatus::Ok);
}
