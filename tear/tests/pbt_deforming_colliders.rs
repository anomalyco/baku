//! Property-based and ABI/FFI tests for deforming mesh & actor colliders and
//! automatic snow-to-solid per-vertex contact feedback.

use std::time::Instant;

use ba_ffi::{
    BA_OBSTACLE_ACTOR, BA_OBSTACLE_DEFORMING_MESH, BA_OBSTACLE_KIND_MASK, BA_OBSTACLE_STICKY,
    BA_SNOW_SOLID_ACTOR, BA_SNOW_SOLID_DEFORMING_MESH, BaObstacle, BaSnowSolid, BaStatus,
    ba_host_api, ba_scene_free, ba_scene_new, ba_scene_snow_apply_contact,
    ba_scene_snow_vertex_contact,
};
use ba_fluid_gpu::{
    DomainConfig, LiquidPreset, LiquidRecipe,
    collider::{
        Collider, ColliderShape, DeformingBvh, DeformingMeshData, DeformingMeshFrame, SDF_FAR,
        SNOW_DEFORM_HEADER_FLOATS, SNOW_DEFORM_NODE_FLOATS,
    },
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::{GpuContext, gpu_available},
    liquid_solver::GpuLiquidSolver,
    session::FluidSession,
    types::{GpuColliderPrim, GpuParticle},
};
use ba_snow_gpu::{
    CoupledStepper, SnowCollider, SnowConfig, SnowLiquidCoupling, SnowMaterial, SnowParticle,
    SnowSceneConfig, SnowSession, SnowSolver, Volume, VolumeShape,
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

fn gpu_or_skip() -> bool {
    let ok = gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

fn make_collider(id: &str, shape: ColliderShape) -> Collider {
    Collider {
        id: id.to_string(),
        shape,
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: Some(0.0),
        adhesion_override: Some(0.0),
        enabled: true,
    }
}

fn snow_ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.6, 200.0)
}

fn snow_slab(min: [f32; 3], max: [f32; 3], spacing: f32) -> Vec<SnowParticle> {
    let n = [0, 1, 2].map(|k| ((max[k] - min[k]) / spacing).round() as usize);
    let mut out = Vec::with_capacity(n[0] * n[1] * n[2]);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let pos = [
                    min[0] + (x as f32 + 0.5) * spacing,
                    min[1] + (y as f32 + 0.5) * spacing,
                    min[2] + (z as f32 + 0.5) * spacing,
                ];
                out.push(SnowParticle {
                    position: pos,
                    fill: 1.0,
                    velocity: [0.0; 3],
                    material: 0,
                    compaction: 0.0,
                    damage: 0.0,
                    overburden: (max[2] - pos[2]).max(0.0),
                    reserved: 0,
                });
            }
        }
    }
    out
}

fn seed_liquid_block(
    min: [f32; 3],
    max: [f32; 3],
    spacing: f32,
    vel: [f32; 3],
    density: f32,
) -> Vec<GpuParticle> {
    let vol = spacing * spacing * spacing;
    let mass = density * vol;
    let nx = ((max[0] - min[0]) / spacing).round() as u32;
    let ny = ((max[1] - min[1]) / spacing).round() as u32;
    let nz = ((max[2] - min[2]) / spacing).round() as u32;
    let mut out = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = [
                    min[0] + (ix as f32 + 0.5) * spacing,
                    min[1] + (iy as f32 + 0.5) * spacing,
                    min[2] + (iz as f32 + 0.5) * spacing,
                ];
                out.push(GpuParticle {
                    pos_mass: [p[0], p[1], p[2], mass],
                    vel_vol: [vel[0], vel[1], vel[2], vol],
                    c0_wet: [0.0; 4],
                    c1_age: [0.0; 4],
                    c2_flags: [1.0, 0.0, 0.0, f32::from_bits(1)],
                });
            }
        }
    }
    out
}

fn total_momentum(particles: &[GpuParticle]) -> Vec3 {
    let mut acc = glam::DVec3::ZERO;
    for p in particles {
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        let m = f64::from(p.pos_mass[3]);
        acc += glam::DVec3::new(
            f64::from(p.vel_vol[0]),
            f64::from(p.vel_vol[1]),
            f64::from(p.vel_vol[2]),
        ) * m;
    }
    acc.as_vec3()
}

fn assert_prim_finite(p: &GpuColliderPrim) {
    for values in [
        p.p0,
        p.p1,
        p.vel_lin,
        p.vel_ang_adh,
        p.rotation,
        p.pivot,
        p.translation,
    ] {
        assert!(
            values.iter().all(|v| v.is_finite()),
            "non-finite GpuColliderPrim field: {values:?}"
        );
    }
}

fn cylinder_triangles(rings: u32, segs: u32) -> Vec<[u32; 3]> {
    let mut tris = Vec::with_capacity(((rings * 2 + 2) * segs) as usize);
    // Bottom cap: outward normal -Z.
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([0, 1 + n, 1 + s]);
    }
    // Side wall: outward radial normal, CCW winding.
    for r in 0..rings {
        let a = 1 + r * segs;
        let b = a + segs;
        for s in 0..segs {
            let n = (s + 1) % segs;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    // Top cap: outward normal +Z.
    let top = 1 + (rings + 1) * segs;
    let last = 1 + rings * segs;
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([top, last + s, last + n]);
    }
    tris
}

#[allow(clippy::too_many_arguments)]
fn cylinder_vertices(
    rings: u32,
    segs: u32,
    cx: f32,
    cy: f32,
    z0: f32,
    z1: f32,
    radius: f32,
    wave: f32,
    bend: f32,
) -> Vec<[f32; 3]> {
    let mut verts = Vec::with_capacity(((rings + 1) * segs + 2) as usize);
    let end_x = cx + bend;
    verts.push([end_x, cy, z0]);
    for r in 0..=rings {
        let u = r as f32 / rings as f32;
        let s = (u - 0.5) * 2.0;
        let cxu = cx + bend * s * s;
        let rad = radius * (1.0 + wave * s * s);
        for si in 0..segs {
            let phi = si as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push([
                cxu + rad * phi.cos(),
                cy + rad * phi.sin(),
                z0 + u * (z1 - z0),
            ]);
        }
    }
    verts.push([end_x, cy, z1]);
    verts
}

/// Closed, outward-wound ~50.5k-triangle deforming cylinder (100 rings, 250
/// radial segments) translated along +X with genuine non-rigid bulge/bend.
fn high_poly_cylinder_mesh(
    cx0: f32,
    speed: f32,
    wave_amp: f32,
    bend_amp: f32,
) -> DeformingMeshData {
    let rings = 100u32;
    let segs = 250u32;
    let tris = cylinder_triangles(rings, segs);
    assert_eq!(tris.len(), 50_500);
    let frames = (0..=4u32)
        .map(|f| {
            let t = f as f32;
            let cx = cx0 + speed * t;
            let wave = wave_amp * (t * 0.55).sin();
            let bend = bend_amp * (t * 0.4).cos();
            DeformingMeshFrame {
                frame: f as i32,
                vertices: cylinder_vertices(rings, segs, cx, 0.0, -0.16, 0.16, 0.11, wave, bend),
            }
        })
        .collect();
    DeformingMeshData::new(tris, frames)
}

fn liquid_domain(min: [f32; 3], max: [f32; 3], res: [u32; 3]) -> DomainConfig {
    let mut domain = DomainConfig {
        resolution: res,
        domain_min: min,
        domain_max: max,
        fps: 24.0,
        gravity: [0.0, 0.0, 0.0],
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut domain);
    domain.gravity = [0.0, 0.0, 0.0];
    domain.liquid.v6 = true;
    domain.liquid.whitewater.enabled = false;
    domain.min_substeps = 4;
    domain.max_substeps = 32;
    domain
}

fn canonical_snow(mut pts: Vec<SnowParticle>) -> Vec<SnowParticle> {
    pts.sort_by(|a, b| {
        a.position[0]
            .to_bits()
            .cmp(&b.position[0].to_bits())
            .then_with(|| a.position[1].to_bits().cmp(&b.position[1].to_bits()))
            .then_with(|| a.position[2].to_bits().cmp(&b.position[2].to_bits()))
            .then_with(|| a.fill.to_bits().cmp(&b.fill.to_bits()))
            .then_with(|| a.material.cmp(&b.material))
    });
    pts
}

fn box_sdf(p: [f32; 3], center: [f32; 3], half: [f32; 3]) -> f32 {
    let q = [
        (p[0] - center[0]).abs() - half[0],
        (p[1] - center[1]).abs() - half[1],
        (p[2] - center[2]).abs() - half[2],
    ];
    let outside = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
    let d_out =
        (outside[0] * outside[0] + outside[1] * outside[1] + outside[2] * outside[2]).sqrt();
    d_out + q[0].max(q[1]).max(q[2]).min(0.0)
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

// ---------------------------------------------------------------------------
// Adversarial deforming-collider tests: high-poly, fast sweeps, shared
// snow+liquid actors, AABB culling/grazing, and substep velocity parity.
// ---------------------------------------------------------------------------

#[test]
fn pbt_high_poly_deforming_collider_build_pack_and_fluid_response() {
    if !gpu_or_skip() {
        return;
    }
    let dt = 1.0 / 24.0;
    let moving = high_poly_cylinder_mesh(-0.26, 0.06, 0.05, 0.06);
    let tri_count = moving.triangles.len();
    assert_eq!(tri_count, 50_500);
    assert!((50_000..=100_000).contains(&tri_count));
    moving.validate().unwrap();
    assert!(!moving.is_open(), "50k-triangle cylinder must be closed");

    // Genuine non-rigid deformation between frames (opposite points across the
    // cylinder change distance as the bulge and bend evolve).
    let ring0_a = 1usize;
    let ring0_b = 1usize + 125;
    let d0 = Vec3::from(moving.frames[0].vertices[ring0_a])
        .distance(Vec3::from(moving.frames[0].vertices[ring0_b]));
    let d3 = Vec3::from(moving.frames[3].vertices[ring0_a])
        .distance(Vec3::from(moving.frames[3].vertices[ring0_b]));
    assert!(
        (d3 - d0).abs() > 1e-3,
        "expected genuine non-rigid vertex deformation, d0={d0}, d3={d3}"
    );

    let t0 = Instant::now();
    let mut bvh = DeformingBvh::new(&moving).unwrap();
    let build_s = t0.elapsed().as_secs_f64();
    assert_eq!(bvh.node_count(), tri_count);
    assert!(!bvh.is_open());
    assert!(
        build_s < 15.0,
        "50k-triangle BVH build exceeded bound: {build_s:.3}s"
    );

    let mut fluid_buf = Vec::with_capacity(bvh.node_count() * 2);
    let mut snow_buf = Vec::with_capacity(bvh.snow_slot_floats());
    let fluid_cap = fluid_buf.capacity();
    let snow_cap = snow_buf.capacity();
    let mut refit_ms = Vec::new();
    let mut pack_ms = Vec::new();
    for end_frame in 1..=4u32 {
        let t = Instant::now();
        bvh.refit_step(&moving, end_frame, dt);
        refit_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        let (lo, hi) = bvh.swept_bounds();
        let (lo_a, hi_a) = moving.bounds_at(f64::from(end_frame - 1));
        let (lo_b, hi_b) = moving.bounds_at(f64::from(end_frame));
        for c in 0..3 {
            assert!(lo[c].is_finite() && hi[c].is_finite());
            assert!((lo[c] - lo_a[c].min(lo_b[c])).abs() < 1e-4);
            assert!((hi[c] - hi_a[c].max(hi_b[c])).abs() < 1e-4);
        }
        let expected_disp = moving.max_displacement_in_step(end_frame - 1);
        assert!(
            (bvh.max_displacement() - expected_disp).abs() < 1e-4,
            "frame {end_frame}: max_displacement {} vs {}",
            bvh.max_displacement(),
            expected_disp
        );
        assert!(bvh.max_speed().is_finite());
        assert!((bvh.max_speed() - expected_disp / dt).abs() < 1e-3);

        let t = Instant::now();
        bvh.pack_fluid_nodes(256, &mut fluid_buf);
        bvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut snow_buf);
        pack_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(fluid_buf.len(), tri_count * 2);
        assert_eq!(
            snow_buf.len(),
            SNOW_DEFORM_HEADER_FLOATS + tri_count * SNOW_DEFORM_NODE_FLOATS
        );
        assert_eq!(fluid_buf.capacity(), fluid_cap);
        assert_eq!(snow_buf.capacity(), snow_cap);
        for prim in &fluid_buf {
            assert_prim_finite(prim);
        }
        // Header indices 0..=7, 10 and 15 are physical floats; 8, 9 and 11..=14
        // are bit-packed integers/sentinel values by ABI.
        for &i in &[0usize, 1, 2, 3, 4, 5, 6, 7, 10, 15] {
            assert!(
                snow_buf[i].is_finite(),
                "non-finite header float at {i}: {}",
                snow_buf[i]
            );
        }
        assert_eq!(snow_buf[3], 1.0 / dt);
        assert_eq!(snow_buf[7], bvh.max_speed());
        assert_eq!(snow_buf[8].to_bits(), tri_count as u32);
        assert!(
            snow_buf[SNOW_DEFORM_HEADER_FLOATS..]
                .iter()
                .all(|v| v.is_finite()),
            "non-finite snow node float in 50k-triangle slot"
        );
    }
    let max_refit_ms = refit_ms.iter().copied().fold(0.0f64, f64::max);
    let max_pack_ms = pack_ms.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "high-poly BVH: tris={tri_count} build={build_s:.3}s max_refit={max_refit_ms:.2}ms max_pack={max_pack_ms:.2}ms"
    );
    assert!(
        max_refit_ms < 2000.0,
        "50k-triangle refit exceeded bound: {max_refit_ms:.2}ms"
    );
    assert!(
        max_pack_ms < 2000.0,
        "50k-triangle pack exceeded bound: {max_pack_ms:.2}ms"
    );

    // GPU collision response: a moving 50k-triangle piston pushes a liquid
    // block in +X, while the same geometry held static leaves it essentially
    // at rest. No active particle may lodge deep inside the final mesh.
    let ctx = GpuContext::acquire().unwrap();
    let domain = liquid_domain([-0.35, -0.25, -0.25], [0.35, 0.25, 0.25], [28, 20, 20]);
    let dx = 0.025f32;
    let seed = seed_liquid_block(
        [0.0, -0.08, -0.08],
        [0.12, 0.08, 0.08],
        dx * 0.5,
        [0.0; 3],
        domain.liquid.rest_density,
    );
    assert!(!seed.is_empty());

    let static_verts = moving.frames[0].vertices.clone();
    let mut static_frames = Vec::new();
    for f in 0..=4u32 {
        static_frames.push(DeformingMeshFrame {
            frame: f as i32,
            vertices: static_verts.clone(),
        });
    }
    let static_mesh = DeformingMeshData::new(moving.triangles.clone(), static_frames);

    let run = |mesh: DeformingMeshData, expect_fast_sweep: bool| -> Vec<GpuParticle> {
        let mut solver = GpuLiquidSolver::new(ctx.clone(), domain.clone()).unwrap();
        let cols = [make_collider(
            "high_poly_piston",
            ColliderShape::DeformingMesh(mesh),
        )];
        let t = Instant::now();
        solver.upload_colliders(&cols).unwrap();
        let upload_s = t.elapsed().as_secs_f64();
        assert!(
            upload_s < 10.0,
            "50k-triangle collider upload exceeded bound: {upload_s:.3}s"
        );
        solver.append_particles(&seed).unwrap();
        let dt = domain.frame_dt();
        let mut step_s = Vec::new();
        let mut substeps = Vec::new();
        for f in 0..4u32 {
            let t = Instant::now();
            let stats = solver.step_frame(f, f as f32 * dt, &cols).unwrap();
            let elapsed = t.elapsed().as_secs_f64();
            assert!(stats.step_ms.is_finite() && stats.max_speed.is_finite());
            assert!(stats.substeps > 0);
            step_s.push(elapsed);
            substeps.push(stats.substeps);
        }
        eprintln!(
            "high-poly fluid: upload={upload_s:.3}s steps_ms={:?} substeps={substeps:?}",
            step_s
                .iter()
                .map(|s| (s * 1000.0).round())
                .collect::<Vec<_>>()
        );
        for s in &step_s {
            assert!(*s < 8.0, "50k-triangle GPU step exceeded bound: {s:.3}s");
        }
        if expect_fast_sweep {
            assert!(
                substeps.iter().any(|s| *s >= 10),
                "fast 60mm/frame sweep must raise substeps, got {substeps:?}"
            );
        }
        solver.read_particles().unwrap()
    };

    let moving_pts = run(moving.clone(), true);
    let static_pts = run(static_mesh, false);
    let p_moving = total_momentum(&moving_pts);
    let p_static = total_momentum(&static_pts);
    eprintln!("high-poly piston momentum: moving={p_moving:?} static={p_static:?}");
    assert!(
        p_moving.x > p_static.x + 0.05,
        "50k-triangle piston failed to push liquid: moving={p_moving:?} static={p_static:?}"
    );
    assert!(p_moving.x > 0.05, "weak collision response: {p_moving:?}");

    let mut deep_inside = 0usize;
    for p in &moving_pts {
        for v in p
            .pos_mass
            .iter()
            .chain(p.vel_vol.iter())
            .chain(p.c0_wet.iter())
            .chain(p.c1_age.iter())
            .chain(p.c2_flags.iter())
        {
            assert!(v.is_finite(), "non-finite liquid particle field: {p:?}");
        }
    }
    let stride = (moving_pts.len() / 64).max(1);
    for p in moving_pts.iter().step_by(stride) {
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
        let (n, d, vs) = moving.evaluate_sdf_and_velocity(pos, 4.0, dt);
        assert!(Vec3::from(n).is_finite() && d.is_finite());
        assert!(vs.iter().all(|v| v.is_finite()));
        if d < -0.75 * dx {
            deep_inside += 1;
        }
    }
    assert_eq!(
        deep_inside, 0,
        "{deep_inside} sampled liquid particles tunneled deep inside the 50k-triangle piston"
    );
}

#[test]
fn pbt_fast_deforming_sweep_no_tunneling_high_substeps() {
    if !gpu_or_skip() {
        return;
    }
    let domain = liquid_domain([-0.32, -0.24, -0.24], [0.32, 0.24, 0.24], [32, 24, 24]);
    let dx = 0.02f32;
    let dt = domain.frame_dt();
    let tris = box_tris();
    let half = [0.02, 0.22, 0.22];
    // Sweep 0.12 m per frame = 6 cell widths/frame. Step f uses mesh frame f+1.
    let frames = (0..=4u32)
        .map(|f| {
            let cx = -0.24 + 0.12 * f as f32;
            DeformingMeshFrame {
                frame: f as i32,
                vertices: box_verts(
                    [cx - half[0], -half[1], -half[2]],
                    [cx + half[0], half[1], half[2]],
                ),
            }
        })
        .collect();
    let mesh = DeformingMeshData::new(tris, frames);
    mesh.validate().unwrap();
    let sweep = mesh.max_displacement_in_step(0);
    eprintln!(
        "fast sweep per-frame displacement={sweep:.4} m ({:.1} cells)",
        sweep / dx
    );
    assert!(sweep > 5.0 * dx, "sweep must exceed multiple cell widths");
    let (tlo, thi) = mesh.total_bounds();
    assert!(tlo[0] <= -0.26 + 1e-4 && thi[0] >= 0.26 - 1e-4);
    let mut bvh = DeformingBvh::new(&mesh).unwrap();
    bvh.refit_step(&mesh, 4, dt);
    let (slo, shi) = bvh.swept_bounds();
    let (b3lo, b3hi) = mesh.bounds_at(3.0);
    let (b4lo, b4hi) = mesh.bounds_at(4.0);
    assert!((slo[0] - b3lo[0].min(b4lo[0])).abs() < 1e-4);
    assert!((shi[0] - b3hi[0].max(b4hi[0])).abs() < 1e-4);
    assert!(shi[0] - slo[0] > 0.1);
    assert!((bvh.max_speed() - sweep / dt).abs() < 1e-3);

    let ctx = GpuContext::acquire().unwrap();
    let seed = seed_liquid_block(
        [0.02, -0.10, -0.10],
        [0.14, 0.10, 0.10],
        dx * 0.5,
        [0.0; 3],
        domain.liquid.rest_density,
    );
    assert!(!seed.is_empty());
    let mut solver = GpuLiquidSolver::new(ctx, domain.clone()).unwrap();
    let cols = [make_collider(
        "fast_plate",
        ColliderShape::DeformingMesh(mesh),
    )];
    solver.upload_colliders(&cols).unwrap();
    solver.append_particles(&seed).unwrap();

    let mut step_times = Vec::new();
    let mut substeps = Vec::new();
    for f in 0..4u32 {
        let t = Instant::now();
        let stats = solver.step_frame(f, f as f32 * dt, &cols).unwrap();
        let elapsed = t.elapsed().as_secs_f64();
        assert!(stats.step_ms.is_finite() && stats.max_speed.is_finite());
        assert!(
            stats.requested_substeps >= 24,
            "requested={}",
            stats.requested_substeps
        );
        assert!(stats.substeps >= 24, "substeps={}", stats.substeps);
        assert!(stats.substeps <= 64);
        step_times.push(elapsed);
        substeps.push(stats.substeps);
    }
    eprintln!(
        "fast sweep GPU: substeps={substeps:?} steps_ms={:?}",
        step_times
            .iter()
            .map(|s| (s * 1000.0).round())
            .collect::<Vec<_>>()
    );
    for t in &step_times {
        assert!(*t < 8.0, "fast sweep step exceeded bound: {t:.3}s");
    }

    let pts = solver.read_particles().unwrap();
    assert!(
        pts.len() >= seed.len(),
        "particle count shrank during sweep: {} -> {}",
        seed.len(),
        pts.len()
    );
    let mut mean_x0 = 0.0f64;
    for p in &seed {
        mean_x0 += f64::from(p.pos_mass[0]) / seed.len() as f64;
    }
    let mut mean_x1 = 0.0f64;
    let mut deep_inside = 0usize;
    let mut active = 0usize;
    for p in &pts {
        for v in p
            .pos_mass
            .iter()
            .chain(p.vel_vol.iter())
            .chain(p.c0_wet.iter())
            .chain(p.c1_age.iter())
            .chain(p.c2_flags.iter())
        {
            assert!(v.is_finite(), "non-finite particle after fast sweep: {p:?}");
        }
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        active += 1;
        let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
        mean_x1 += f64::from(pos[0]);
        // Final mesh frame after 4 steps is frame 4: center x = 0.24.
        if box_sdf(pos, [0.24, 0.0, 0.0], half) < -0.75 * dx {
            deep_inside += 1;
        }
    }
    assert!(active > 0);
    mean_x1 /= active as f64;
    eprintln!(
        "fast sweep: particles {}/{} active={active} mean_x {mean_x0:.4} -> {mean_x1:.4}, deep_inside={deep_inside}",
        pts.len(),
        seed.len()
    );
    assert_eq!(
        deep_inside, 0,
        "{deep_inside} particles tunneled inside the fast-swept plate"
    );
    assert!(
        mean_x1 > mean_x0 + 0.05,
        "fast plate missed liquid: mean_x {mean_x0:.4} -> {mean_x1:.4}"
    );
    let p = total_momentum(&pts);
    assert!(
        p.x > 0.05,
        "fast sweep failed to transfer +X momentum: {p:?}"
    );
}

#[test]
fn pbt_shared_snow_liquid_deforming_actor_no_aliasing() {
    if !gpu_or_skip() {
        return;
    }
    let tris = box_tris();
    let base = box_verts([-0.05, -0.05, -0.055], [0.05, 0.05, 0.055]);
    let frames: Vec<DeformingMeshFrame> = (0..=7u32)
        .map(|f| {
            let t = f as f32;
            let cx = -0.16 + 0.055 * t;
            let shear = 0.10 * (t * 0.9).sin();
            let swell = 1.0 + 0.12 * (t * 0.7).cos();
            let verts = base
                .iter()
                .map(|&p| {
                    let factor = if p[2] > 0.0 {
                        1.0 + 0.5 * shear
                    } else {
                        1.0 - 0.5 * shear
                    };
                    [cx + p[0] * factor, p[1] * swell, 0.085 + p[2] * swell]
                })
                .collect();
            DeformingMeshFrame {
                frame: f as i32,
                vertices: verts,
            }
        })
        .collect();
    let mesh = DeformingMeshData::new(tris, frames);
    mesh.validate().unwrap();
    assert!(!mesh.is_open());
    let non_rigid = Vec3::from(mesh.frames[0].vertices[0])
        .distance(Vec3::from(mesh.frames[0].vertices[6]))
        - Vec3::from(mesh.frames[3].vertices[0]).distance(Vec3::from(mesh.frames[3].vertices[6]));
    assert!(non_rigid.abs() > 1e-3, "actor must deform non-rigidly");

    let ctx = GpuContext::acquire().unwrap();
    let cell = 0.04f32;
    let snow_cfg = SnowConfig {
        cell,
        fps: 24.0,
        min: [-0.3, -0.3, -0.05],
        max: [0.3, 0.3, 0.45],
        gravity: [0.0, 0.0, -9.81],
        materials: vec![SnowMaterial::packed()],
        colliders: vec![
            snow_ground(),
            SnowCollider::new("shared_actor", ColliderShape::DeformingMesh(mesh.clone()))
                .grip(0.45, 120.0),
        ],
        measure_contact: true,
        tile_vram_target: u64::MAX,
        rest_frames: 3,
        ..Default::default()
    };
    let mut snow = SnowSession::with_context(
        ctx.clone(),
        SnowSceneConfig {
            solver: snow_cfg,
            volumes: vec![Volume {
                shape: VolumeShape::Box {
                    min: [-0.20, -0.20, 0.0],
                    max: [0.20, 0.20, 0.10],
                },
                velocity: [0.0; 3],
                material: 0,
                at_rest: true,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(snow.solver().has_vertex_contact(1));
    assert!(!snow.solver().has_vertex_contact(0));

    let mut domain = DomainConfig {
        resolution: [20, 20, 20],
        domain_min: [-0.25, -0.25, 0.0],
        domain_max: [0.25, 0.25, 0.45],
        fps: 24.0,
        gravity: [0.0, 0.0, -9.81],
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut domain);
    domain.gravity = [0.0, 0.0, -9.81];
    domain.liquid.v6 = true;
    domain.liquid.whitewater.enabled = false;
    domain.min_substeps = 4;
    domain.max_substeps = 24;
    let fluid_dx = (domain.domain_max[0] - domain.domain_min[0]) / domain.resolution[0] as f32;
    let mut fluid = FluidSession::new();
    fluid.init_domain(domain.clone()).unwrap();
    fluid
        .add_obstacle(make_collider(
            "floor",
            ColliderShape::Plane {
                normal: [0.0, 0.0, 1.0],
                offset: 0.0,
            },
        ))
        .unwrap();
    fluid
        .add_obstacle(make_collider(
            "shared_actor",
            ColliderShape::DeformingMesh(mesh.clone()),
        ))
        .unwrap();
    fluid
        .add_emitter(LiquidEmitter {
            id: "drop".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.12],
                radius: 0.04,
            },
            initial_velocity: [0.0, 0.0, -0.5],
            continuous: true,
            particles_per_cell: 4,
            start_frame: 0,
            end_frame: Some(3),
            jitter: 0.5,
            enabled: true,
            keyframes: Vec::new(),
            phase: None,
        })
        .unwrap();

    let coupling = SnowLiquidCoupling::default();
    assert!(
        CoupledStepper::prepare(&mut fluid, &mut snow, &coupling).unwrap(),
        "overlapping snow/liquid domains must enable coupling"
    );
    assert!(fluid.liquid_solver().unwrap().has_dynamic_solid());

    let snow_initial = snow.solver().read_particles().unwrap();
    let mut total_actor_impulse = Vec3::ZERO;
    let mut min_liquid_actor_distance = f32::INFINITY;
    let mut saw_liquid = false;
    let dt = 1.0 / 24.0;
    for f in 0..5u32 {
        let stats = CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).unwrap();
        assert!(stats.max_speed.is_finite());
        assert_eq!(stats.frame, f + 1);
        let actor_impulse = Vec3::from(snow.solver().contact()[1].impulse);
        assert!(actor_impulse.is_finite());
        total_actor_impulse += actor_impulse;

        let sp = snow.solver().read_particles().unwrap();
        assert!(!sp.is_empty());
        for p in &sp {
            assert!(p.position.iter().all(|v| v.is_finite()));
            assert!(p.velocity.iter().all(|v| v.is_finite()));
            assert!(p.compaction.is_finite() && p.damage.is_finite());
        }
        let lp = fluid.read_particles().unwrap();
        if !lp.is_empty() {
            saw_liquid = true;
        }
        let frame = f64::from(f + 1);
        for p in &lp {
            let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
            assert!(p.pos_mass.iter().all(|v| v.is_finite()));
            assert!(p.vel_vol.iter().all(|v| v.is_finite()));
            if (p.c2_flags[3].to_bits() & 1) == 0 {
                continue;
            }
            let (n, d, vs) = mesh.evaluate_sdf_and_velocity(pos, frame, dt);
            assert!(Vec3::from(n).is_finite() && d.is_finite());
            assert!(vs.iter().all(|v| v.is_finite()));
            if d.is_finite() {
                min_liquid_actor_distance = min_liquid_actor_distance.min(d.abs());
                assert!(
                    d > -0.75 * fluid_dx,
                    "frame {f}: liquid particle tunneled into shared actor: d={d}"
                );
            }
        }
    }
    assert!(saw_liquid, "emitter must produce liquid particles");

    let frame = snow.current_frame();
    assert_eq!(frame, 5);
    let fb = snow.solver().vertex_contact(1).unwrap();
    assert_eq!(fb.len(), mesh.vertex_count());
    assert!(snow.solver().vertex_contact(0).unwrap().is_empty());
    for c in &fb {
        assert!(c.snow_pack.is_finite() && (0.0..=1.0).contains(&c.snow_pack));
        assert!(c.snow_wet.is_finite() && (0.0..=1.0).contains(&c.snow_wet));
        assert!(c.snow_stain.iter().all(|v| v.is_finite()));
    }
    assert!(
        fb.iter().any(|c| c.snow_pack > 0.01),
        "shared deforming actor must accumulate snow contact feedback"
    );
    assert!(
        total_actor_impulse.length() > 1e-6,
        "shared actor received no snow contact impulse: {total_actor_impulse:?}"
    );
    assert!(
        min_liquid_actor_distance.is_finite(),
        "liquid never approached the shared deforming actor"
    );

    let snow_final = snow.solver().read_particles().unwrap();
    let mut snow_moved = 0.0f32;
    for (a, b) in snow_initial.iter().zip(&snow_final) {
        snow_moved = snow_moved.max(Vec3::from(a.position).distance(Vec3::from(b.position)));
    }
    assert!(snow_moved > 1e-4, "snow did not respond to shared actor");
    let mut deep_snow = 0usize;
    for p in &snow_final {
        let (_, d, _) = mesh.evaluate_sdf_and_velocity(p.position, f64::from(frame), dt);
        assert!(d.is_finite());
        if d < -0.75 * cell {
            deep_snow += 1;
        }
    }
    assert_eq!(
        deep_snow, 0,
        "{deep_snow} snow particles tunneled inside the shared deforming actor"
    );
    let liquid_final = fluid.read_particles().unwrap();
    let mut liquid_deep = 0usize;
    for p in &liquid_final {
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
        let (_, d, _) = mesh.evaluate_sdf_and_velocity(pos, f64::from(frame), dt);
        assert!(d.is_finite());
        if d < -0.75 * fluid_dx {
            liquid_deep += 1;
        }
    }
    assert_eq!(
        liquid_deep, 0,
        "{liquid_deep} liquid particles tunneled inside the shared deforming actor"
    );
    eprintln!(
        "shared actor: snow_pack_max={:.3} impulse={total_actor_impulse:?} min_liq_distance={min_liquid_actor_distance:.4}",
        fb.iter().map(|c| c.snow_pack).fold(0.0f32, f32::max)
    );
}

#[test]
fn pbt_aabb_culling_far_high_poly_and_grazing_boundary() {
    if !gpu_or_skip() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    let cell = 0.04f32;
    let spacing = cell * 0.5;
    let pad_min = [-0.14, -0.14, 0.0];
    let pad_max = [0.14, 0.14, 0.10];
    let pad_points = snow_slab(pad_min, pad_max, spacing);
    let make_cfg = |label: &str, mesh: DeformingMeshData| SnowConfig {
        cell,
        fps: 24.0,
        min: [-0.2, -0.2, -0.05],
        max: [0.2, 0.2, 0.25],
        gravity: [0.0, 0.0, -9.81],
        materials: vec![SnowMaterial::packed()],
        colliders: vec![
            snow_ground(),
            SnowCollider::new(label, ColliderShape::DeformingMesh(mesh)).grip(0.4, 120.0),
        ],
        measure_contact: true,
        tile_vram_target: u64::MAX,
        ..Default::default()
    };

    // Far-away 50.5k-triangle deforming mesh: completely outside the active
    // domain, so the narrow-band SDF is not allocated, the root AABB rejects
    // every query, and sleeping snow must remain bit-for-bit unchanged.
    let far_mesh = high_poly_cylinder_mesh(120.0, 0.06, 0.04, 0.05);
    assert_eq!(far_mesh.triangles.len(), 50_500);
    let (far_lo, far_hi) = far_mesh.total_bounds();
    assert!(far_lo[0] > 119.0 && far_hi[0] < 121.0);
    assert!(far_lo[0] > 0.2 + 100.0);
    let t_cfg = Instant::now();
    let mut far = SnowSolver::with_context(ctx.clone(), make_cfg("far_actor", far_mesh)).unwrap();
    let far_cfg_s = t_cfg.elapsed().as_secs_f64();
    far.add(&pad_points, true).unwrap();
    let far_initial = far.read_particles().unwrap();
    let mut far_step_ms = Vec::new();
    for _ in 1..=3 {
        let t = Instant::now();
        let st = far.step_frame().unwrap();
        far_step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(st.max_speed.is_finite());
        assert_eq!(st.active, 0, "far deforming mesh woke sleeping snow");
        assert_eq!(st.active_blocks, 0);
        assert_eq!(st.parked_particles, 0);
        assert_eq!(far.contact()[1].impulse, [0.0; 3]);
        assert!(far.contact()[0].impulse.iter().all(|v| v.is_finite()));
    }
    let far_final = far.read_particles().unwrap();
    assert_eq!(
        canonical_snow(far_final),
        canonical_snow(far_initial),
        "far collider disturbed sleeping snow"
    );
    let far_max_ms = far_step_ms.iter().copied().fold(0.0f64, f64::max);
    eprintln!("far culled 50k tri: config={far_cfg_s:.3}s step_ms={far_step_ms:?}");
    assert!(
        far_cfg_s < 15.0,
        "far 50k config exceeded bound: {far_cfg_s:.3}s"
    );
    assert!(
        far_max_ms < 1500.0,
        "far culled 50k step exceeded bound: {far_max_ms:.2}ms"
    );
    drop(far);

    // Same 50.5k-triangle deforming mesh placed inside the domain must wake
    // snow and displace it: proves culling is spatial, not a dead collider.
    let overlap_mesh = high_poly_cylinder_mesh(0.0, 0.04, 0.04, 0.05);
    let mut overlap =
        SnowSolver::with_context(ctx.clone(), make_cfg("overlap_actor", overlap_mesh)).unwrap();
    overlap.add(&pad_points, true).unwrap();
    let overlap_initial = overlap.read_particles().unwrap();
    let mut any_active = false;
    let mut overlap_impulse = Vec3::ZERO;
    let mut overlap_step_ms = Vec::new();
    for _ in 1..=2 {
        let t = Instant::now();
        let st = overlap.step_frame().unwrap();
        overlap_step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(st.max_speed.is_finite());
        any_active |= st.active > 0;
        let imp = overlap.contact()[1].impulse;
        assert!(imp.iter().all(|v| v.is_finite()));
        overlap_impulse += Vec3::from(imp);
    }
    let overlap_final = overlap.read_particles().unwrap();
    let mut max_disp = 0.0f32;
    let overlap_before = canonical_snow(overlap_initial);
    let overlap_after = canonical_snow(overlap_final);
    for (a, b) in overlap_before.iter().zip(&overlap_after) {
        assert!(b.position.iter().all(|v| v.is_finite()));
        assert!(b.velocity.iter().all(|v| v.is_finite()));
        max_disp = max_disp.max(Vec3::from(a.position).distance(Vec3::from(b.position)));
    }
    eprintln!(
        "overlap 50k tri: active={any_active} max_disp={max_disp:.4} impulse={overlap_impulse:?} step_ms={overlap_step_ms:?}"
    );
    assert!(
        any_active,
        "overlapping 50k deforming collider failed to wake sleeping snow"
    );
    assert!(
        max_disp > 1e-4,
        "overlapping 50k deforming collider did not displace snow"
    );
    assert!(
        overlap_impulse.length() > 1e-6,
        "overlapping 50k collider recorded zero contact impulse"
    );
    for ms in &overlap_step_ms {
        assert!(
            *ms < 8000.0,
            "overlapping 50k step exceeded bound: {ms:.2}ms"
        );
    }
    drop(overlap);

    // Grazing-boundary tetrahedron: one boundary-crossing triangle enters and
    // exits the active domain across frames. Mesh frame k is the pose used by
    // solver step k.
    let base = [
        [-0.02, -0.06, 0.02],
        [-0.02, 0.06, 0.02],
        [0.02, 0.0, 0.02],
        [0.0, 0.0, 0.10],
    ];
    let mut cand_tris = vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let frame0: Vec<[f32; 3]> = base.iter().map(|p| [0.28 + p[0], p[1], p[2]]).collect();
    let centroid = frame0.iter().fold(Vec3::ZERO, |a, p| a + Vec3::from(*p)) / 4.0;
    for tri in &mut cand_tris {
        let a = Vec3::from(frame0[tri[0] as usize]);
        let b = Vec3::from(frame0[tri[1] as usize]);
        let c = Vec3::from(frame0[tri[2] as usize]);
        if (b - a).cross(c - a).dot(a - centroid) < 0.0 {
            tri.swap(1, 2);
        }
    }
    let cx_by_frame = [0.60f32, 0.60, 0.60, 0.155, 0.055, 0.02, 0.26, 0.28];
    let tet_frames: Vec<DeformingMeshFrame> = cx_by_frame
        .iter()
        .enumerate()
        .map(|(f, &cx)| {
            let deform = 0.004 * (f as f32 * 0.8).sin();
            DeformingMeshFrame {
                frame: f as i32,
                vertices: base
                    .iter()
                    .map(|&p| {
                        [
                            cx + p[0] + deform * (p[2] - 0.02),
                            p[1] * (1.0 + deform),
                            p[2],
                        ]
                    })
                    .collect(),
            }
        })
        .collect();
    let tet = DeformingMeshData::new(cand_tris, tet_frames);
    tet.validate().unwrap();
    assert!(!tet.is_open());
    let domain_max_x = 0.15f32;
    let domain_min_x = -0.15f32;
    let (lo0, _) = tet.bounds_at(0.0);
    let (lo1, _) = tet.bounds_at(1.0);
    let (lo2, _) = tet.bounds_at(2.0);
    let (lo3, hi3) = tet.bounds_at(3.0);
    let (lo4, hi4) = tet.bounds_at(4.0);
    let (lo5, hi5) = tet.bounds_at(5.0);
    let (lo6, _) = tet.bounds_at(6.0);
    let (lo7, _) = tet.bounds_at(7.0);
    assert!(lo0[0] > domain_max_x && lo1[0] > domain_max_x && lo2[0] > domain_max_x);
    assert!(
        lo3[0] < domain_max_x && hi3[0] > domain_max_x,
        "frame 3 must graze the domain boundary: [{}, {}]",
        lo3[0],
        hi3[0]
    );
    assert!(
        lo4[0] > domain_min_x && hi4[0] < domain_max_x,
        "frame 4 must lie inside the domain: [{}, {}]",
        lo4[0],
        hi4[0]
    );
    assert!(
        lo5[0] > domain_min_x && hi5[0] < domain_max_x,
        "frame 5 must lie inside the domain: [{}, {}]",
        lo5[0],
        hi5[0]
    );
    assert!(lo6[0] > domain_max_x && lo7[0] > domain_max_x);
    let mut bvh = DeformingBvh::new(&tet).unwrap();
    bvh.refit_step(&tet, 4, 1.0 / 24.0);
    let (slo, shi) = bvh.swept_bounds();
    assert!(slo.iter().chain(shi.iter()).all(|v| v.is_finite()));
    assert!(slo[0] < domain_max_x && shi[0] > domain_max_x);

    let graze_cell = 0.025f32;
    let graze_cfg = SnowConfig {
        cell: graze_cell,
        fps: 24.0,
        min: [-0.15, -0.15, -0.05],
        max: [0.15, 0.15, 0.15],
        gravity: [0.0, 0.0, -9.81],
        materials: vec![SnowMaterial::packed()],
        colliders: vec![
            snow_ground(),
            SnowCollider::new("grazing_tetra", ColliderShape::DeformingMesh(tet.clone()))
                .grip(0.3, 80.0),
        ],
        measure_contact: true,
        tile_vram_target: u64::MAX,
        ..Default::default()
    };
    let mut solver = SnowSolver::with_context(ctx, graze_cfg).unwrap();
    let graze_points = snow_slab(
        [-0.115, -0.115, 0.0],
        [0.115, 0.115, 0.10],
        graze_cell * 0.5,
    );
    solver.add(&graze_points, true).unwrap();
    let graze_initial = solver.read_particles().unwrap();
    let mut active = [0u32; 8];
    let mut impulse = [0.0f32; 8];
    for f in 1..=7u32 {
        let st = solver.step_frame().unwrap();
        assert!(st.max_speed.is_finite());
        assert_eq!(st.frame, f);
        active[f as usize] = st.active;
        let imp = solver.contact()[1].impulse;
        assert!(imp.iter().all(|v| v.is_finite()));
        impulse[f as usize] = Vec3::from(imp).length();
        if f == 1 {
            assert_eq!(st.active, 0, "outside collider must not wake snow");
            assert!(
                impulse[1] < 1e-6,
                "outside step produced contact impulse {}",
                impulse[1]
            );
            let after_outside = solver.read_particles().unwrap();
            assert_eq!(
                canonical_snow(after_outside),
                canonical_snow(graze_initial.clone()),
                "outside deforming collider disturbed resting snow"
            );
        }
    }
    eprintln!("grazing boundary: active={active:?} impulse={impulse:?}");
    assert!(
        active[3] > 0,
        "grazing triangle at the domain boundary must wake snow: active={:?}",
        active
    );
    assert!(active[4] > 0, "inside frame must keep snow active");
    assert!(
        impulse[4] > 1e-6,
        "inside frame must produce contact impulse: {:?}",
        impulse
    );
    assert!(active[5] > 0);
    let graze_final = solver.read_particles().unwrap();
    let mut graze_moved = 0.0f32;
    let graze_before = canonical_snow(graze_initial);
    let graze_after = canonical_snow(graze_final);
    for (a, b) in graze_before.iter().zip(&graze_after) {
        assert!(b.position.iter().all(|v| v.is_finite()));
        assert!(b.velocity.iter().all(|v| v.is_finite()));
        graze_moved = graze_moved.max(Vec3::from(a.position).distance(Vec3::from(b.position)));
    }
    assert!(graze_moved > 1e-4, "grazing tetra did not disturb snow");
}

#[test]
fn pbt_substep_interpolation_linear_rotational_and_edge_cases() {
    let tris = box_tris();
    let base = box_verts([-0.1, -0.05, -0.08], [0.1, 0.05, 0.08]);
    let dt = 1.0 / 24.0;
    let v = Vec3::new(1.5, -0.75, 0.4);

    // ---- Linear motion: exact vertex/substep/surface-velocity parity ----
    let lin_frames: Vec<DeformingMeshFrame> = (0..=4u32)
        .map(|f| DeformingMeshFrame {
            frame: f as i32,
            vertices: base
                .iter()
                .map(|&p| (Vec3::from(p) + v * (f as f32 * dt)).to_array())
                .collect(),
        })
        .collect();
    let lin = DeformingMeshData::new(tris.clone(), lin_frames);
    lin.validate().unwrap();
    assert!(!lin.is_open());

    let mut pos = Vec::new();
    let mut vel = Vec::new();
    for f0 in 0..4u32 {
        for &alpha in &[0.13f32, 0.5, 0.87] {
            let t = f64::from(f0) + f64::from(alpha);
            lin.sample_into(t, dt, &mut pos, &mut vel);
            for i in 0..base.len() {
                let t_f = t as f32;
                let expected_p = Vec3::from(base[i]) + v * (t_f * dt);
                let expected_v = v;
                assert!((Vec3::from(pos[i]) - expected_p).length() < 1e-4);
                assert!((Vec3::from(vel[i]) - expected_v).length() < 1e-4);
            }
        }
    }
    // Holds outside authored range with zero velocity.
    for &t in &[-0.5f64, 4.5] {
        lin.sample_into(t, dt, &mut pos, &mut vel);
        let held = if t < 0.0 {
            &lin.frames[0].vertices
        } else {
            &lin.frames[4].vertices
        };
        for i in 0..base.len() {
            assert!((Vec3::from(pos[i]) - Vec3::from(held[i])).length() < 1e-6);
            assert_eq!(vel[i], [0.0; 3]);
        }
    }

    let mut bvh = DeformingBvh::new(&lin).unwrap();
    let mut fluid_buf = Vec::with_capacity(bvh.node_count() * 2);
    let mut snow_buf = Vec::with_capacity(bvh.snow_slot_floats());
    for end in 1..=4u32 {
        bvh.refit_step(&lin, end, dt);
        assert_eq!(bvh.x0(), &lin.frames[(end - 1) as usize].vertices[..]);
        assert_eq!(bvh.x1(), &lin.frames[end as usize].vertices[..]);
        assert!((bvh.max_displacement() - v.length() * dt).abs() < 1e-4);
        assert!((bvh.max_speed() - v.length()).abs() < 1e-3);
        bvh.pack_fluid_nodes(32, &mut fluid_buf);
        bvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut snow_buf);
        assert_eq!(fluid_buf.len(), bvh.node_count() * 2);
        assert_eq!(
            snow_buf.len(),
            SNOW_DEFORM_HEADER_FLOATS + bvh.node_count() * SNOW_DEFORM_NODE_FLOATS
        );
        for prim in &fluid_buf {
            assert_prim_finite(prim);
        }
        assert_eq!(snow_buf[3], 1.0 / dt);
        assert!((snow_buf[7] - bvh.max_speed()).abs() < 1e-3);
        let (lo, hi) = bvh.swept_bounds();
        for c in 0..3 {
            assert_eq!(snow_buf[c], lo[c]);
            assert_eq!(snow_buf[4 + c], hi[c]);
        }
        assert!(
            snow_buf[SNOW_DEFORM_HEADER_FLOATS..]
                .iter()
                .all(|v| v.is_finite())
        );
    }
    let probe0 = Vec3::new(0.14, 0.02, 0.01);
    for f0 in 0..4u32 {
        for &alpha in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let t = f0 as f64 + alpha as f64;
            let t_f = t as f32;
            let probe = (probe0 + v * (t_f * dt)).to_array();
            let (n, d, vs) = lin.evaluate_sdf_and_velocity(probe, t, dt);
            assert!((d - 0.04).abs() < 1e-3, "t={t}: d={d}");
            assert!((Vec3::from(n) - Vec3::X).length() < 1e-3);
            if t == 0.0 {
                assert!(vs.iter().all(|c| c.abs() < 1e-6));
            } else {
                assert!((Vec3::from(vs) - v).length() < 1e-3);
            }
        }
    }

    // ---- Rotational motion: chord interpolation and rotary surface velocity ----
    let angle_per_frame = 0.04f32;
    let rotate = |theta: f32| -> Vec<[f32; 3]> {
        let (s, c) = theta.sin_cos();
        base.iter()
            .map(|&p| [p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]])
            .collect()
    };
    let rot_frames: Vec<DeformingMeshFrame> = (0..=4u32)
        .map(|f| DeformingMeshFrame {
            frame: f as i32,
            vertices: rotate(f as f32 * angle_per_frame),
        })
        .collect();
    let rot = DeformingMeshData::new(tris.clone(), rot_frames);
    rot.validate().unwrap();
    for f in 0..=4u32 {
        rot.sample_positions_into(f64::from(f), &mut pos);
        let expected = rotate(f as f32 * angle_per_frame);
        for i in 0..base.len() {
            assert!((Vec3::from(pos[i]) - Vec3::from(expected[i])).length() < 1e-5);
        }
    }
    for f0 in 0..4u32 {
        let p0 = &rot.frames[f0 as usize].vertices;
        let p1 = &rot.frames[f0 as usize + 1].vertices;
        for &alpha in &[0.13f32, 0.5, 0.87] {
            let t = f0 as f64 + alpha as f64;
            rot.sample_into(t, dt, &mut pos, &mut vel);
            for i in 0..base.len() {
                let expected_p = Vec3::from(p0[i]).lerp(Vec3::from(p1[i]), alpha);
                let expected_v = (Vec3::from(p1[i]) - Vec3::from(p0[i])) / dt;
                assert!((Vec3::from(pos[i]) - expected_p).length() < 1e-5);
                assert!((Vec3::from(vel[i]) - expected_v).length() < 1e-4);
            }
        }
    }
    let mut rbvh = DeformingBvh::new(&rot).unwrap();
    let mut rfluid = Vec::with_capacity(rbvh.node_count() * 2);
    let mut rsnow = Vec::with_capacity(rbvh.snow_slot_floats());
    for end in 1..=4u32 {
        rbvh.refit_step(&rot, end, dt);
        assert_eq!(rbvh.x0(), &rot.frames[(end - 1) as usize].vertices[..]);
        assert_eq!(rbvh.x1(), &rot.frames[end as usize].vertices[..]);
        let max_d = rot.frames[(end - 1) as usize]
            .vertices
            .iter()
            .zip(&rot.frames[end as usize].vertices)
            .map(|(a, b)| Vec3::from(*b).distance(Vec3::from(*a)) / dt)
            .fold(0.0f32, f32::max);
        assert!((rbvh.max_speed() - max_d).abs() < 1e-3);
        rbvh.pack_fluid_nodes(16, &mut rfluid);
        rbvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut rsnow);
        for prim in &rfluid {
            assert_prim_finite(prim);
        }
        assert!(
            rsnow[SNOW_DEFORM_HEADER_FLOATS..]
                .iter()
                .all(|v| v.is_finite())
        );
    }
    let omega = Vec3::new(0.0, 0.0, angle_per_frame / dt);
    for f0 in 0..4u32 {
        let alpha = 0.5f32;
        let t = f0 as f64 + f64::from(alpha);
        let theta_mid = (f0 as f32 + alpha) * angle_per_frame;
        let (s, c) = theta_mid.sin_cos();
        let p_local = Vec3::new(0.14, 0.02, 0.01);
        let probe = [
            p_local.x * c - p_local.y * s,
            p_local.x * s + p_local.y * c,
            p_local.z,
        ];
        let (n, d, vs) = rot.evaluate_sdf_and_velocity(probe, t, dt);
        assert!(d.is_finite());
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-3);
        assert!(vs.iter().all(|v| v.is_finite()));
        let q_surf = Vec3::from(probe) - Vec3::from(n) * d;
        let expected = omega.cross(q_surf);
        assert!(
            (Vec3::from(vs) - expected).length() < 3e-3,
            "f0={f0}: rotary surface velocity {:?} vs expected {:?}",
            vs,
            expected
        );
    }

    // ---- Edge cases: empty/reversed/zero-dt/degenerate/inverted winding ----
    let empty = DeformingMeshData::new(Vec::new(), Vec::new());
    assert!(empty.validate().is_err());
    assert!(DeformingBvh::new(&empty).is_err());
    let mut epos = vec![[1.0; 3]];
    let mut evel = vec![[2.0; 3]];
    empty.sample_into(0.5, dt, &mut epos, &mut evel);
    assert!(epos.is_empty() && evel.is_empty());
    let (en, ed, evs) = empty.evaluate_sdf_and_velocity([0.0; 3], 0.0, dt);
    assert_eq!(ed, SDF_FAR);
    assert_eq!(en, [0.0, 0.0, 1.0]);
    assert_eq!(evs, [0.0; 3]);
    assert_eq!(empty.bounds_at(0.0), ([0.0; 3], [0.0; 3]));
    assert_eq!(empty.total_bounds(), ([0.0; 3], [0.0; 3]));
    let no_frames = DeformingMeshData::new(tris.clone(), Vec::new());
    assert!(no_frames.validate().is_err());
    assert!(DeformingBvh::new(&no_frames).is_err());

    let mut bad_count = lin.clone();
    bad_count.frames[1].vertices.pop();
    assert!(bad_count.validate().is_err());
    let reversed_order = DeformingMeshData::new(
        tris.clone(),
        vec![lin.frames[1].clone(), lin.frames[0].clone()],
    );
    assert!(reversed_order.validate().is_err());
    assert!(DeformingBvh::new(&reversed_order).is_err());
    let duplicate_frame = DeformingMeshData::new(
        tris.clone(),
        vec![lin.frames[0].clone(), lin.frames[0].clone()],
    );
    assert!(duplicate_frame.validate().is_err());

    // Zero, negative, NaN and infinite frame_dt: finite zero velocities and
    // zero-speed packed headers, never NaN.
    let mut dtdt_bvh = DeformingBvh::new(&lin).unwrap();
    let mut dfbuf = Vec::new();
    let mut dsnow = Vec::new();
    for bad_dt in [0.0f32, -dt, f32::NAN, f32::INFINITY] {
        lin.sample_into(0.5, bad_dt, &mut pos, &mut vel);
        assert!(pos.iter().all(|p| p.iter().all(|c| c.is_finite())));
        assert!(
            vel.iter()
                .all(|p| p.iter().all(|c| *c == 0.0 && c.is_finite()))
        );
        assert_eq!(lin.max_speed(0.5, bad_dt), 0.0);
        dtdt_bvh.refit_step(&lin, 1, bad_dt);
        assert_eq!(dtdt_bvh.max_speed(), 0.0);
        assert!(dtdt_bvh.max_displacement().is_finite());
        dtdt_bvh.pack_fluid_nodes(0, &mut dfbuf);
        dtdt_bvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut dsnow);
        for prim in &dfbuf {
            assert_prim_finite(prim);
        }
        assert_eq!(dsnow[3], 0.0);
        assert_eq!(dsnow[7], 0.0);
        assert!(
            dsnow[SNOW_DEFORM_HEADER_FLOATS..]
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // Degenerate triangles (repeated indices and collinear zero-area) mixed
    // with valid box triangles must not panic or emit NaN. Pure degenerate
    // meshes are rejected.
    let mut deg_verts = base.clone();
    deg_verts.push([0.0, 0.0, 0.0]);
    deg_verts.push([0.1, 0.0, 0.0]);
    deg_verts.push([0.2, 0.0, 0.0]);
    let mut deg_tris = tris.clone();
    deg_tris.push([0, 0, 1]);
    deg_tris.push([8, 9, 10]);
    let deg_frame0 = deg_verts.clone();
    let deg_frame1: Vec<[f32; 3]> = deg_verts
        .iter()
        .map(|&p| (Vec3::from(p) + v * dt).to_array())
        .collect();
    let deg = DeformingMeshData::new(
        deg_tris.clone(),
        vec![
            DeformingMeshFrame {
                frame: 0,
                vertices: deg_frame0,
            },
            DeformingMeshFrame {
                frame: 1,
                vertices: deg_frame1,
            },
        ],
    );
    deg.validate().unwrap();
    let mut dbvh = DeformingBvh::new(&deg).unwrap();
    assert_eq!(dbvh.node_count(), tris.len() + 1);
    dbvh.refit_step(&deg, 1, dt);
    let mut dbuf = Vec::new();
    let mut ds = Vec::new();
    dbvh.pack_fluid_nodes(0, &mut dbuf);
    dbvh.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut ds);
    for prim in &dbuf {
        assert_prim_finite(prim);
    }
    assert!(
        ds[SNOW_DEFORM_HEADER_FLOATS..]
            .iter()
            .all(|v| v.is_finite())
    );
    let (dn, dd, dvs) = deg.evaluate_sdf_and_velocity([0.0, 0.0, 0.0], 0.5, dt);
    assert!(Vec3::from(dn).is_finite() && (Vec3::from(dn).length() - 1.0).abs() < 1e-4);
    assert!(dd < 0.0 && dd.is_finite());
    assert!(dvs.iter().all(|v| v.is_finite()));

    let all_degen = DeformingMeshData::new(
        vec![[0, 0, 1], [8, 9, 10]],
        vec![DeformingMeshFrame {
            frame: 0,
            vertices: deg_verts,
        }],
    );
    assert!(all_degen.validate().is_err());
    assert!(DeformingBvh::new(&all_degen).is_err());

    // Reversed winding is accepted but flips the signed-distance sign; every
    // output must stay finite and the unit normal well defined.
    let rev_tris: Vec<[u32; 3]> = tris.iter().map(|t| [t[0], t[2], t[1]]).collect();
    let rev = DeformingMeshData::new(
        rev_tris,
        vec![DeformingMeshFrame {
            frame: 0,
            vertices: base.clone(),
        }],
    );
    rev.validate().unwrap();
    let mut rb = DeformingBvh::new(&rev).unwrap();
    rb.refit_step(&rev, 1, dt);
    rb.pack_fluid_nodes(0, &mut dbuf);
    rb.pack_snow_slot(0.01, u32::MAX, [0; 3], 0.02, &mut ds);
    for prim in &dbuf {
        assert_prim_finite(prim);
    }
    assert!(
        ds[SNOW_DEFORM_HEADER_FLOATS..]
            .iter()
            .all(|v| v.is_finite())
    );
    let (rn, rd, rvs) = rev.evaluate_sdf_and_velocity([0.0, 0.0, 0.0], 0.0, dt);
    assert!(Vec3::from(rn).is_finite() && (Vec3::from(rn).length() - 1.0).abs() < 1e-4);
    assert!(rd.is_finite() && rvs.iter().all(|v| v.is_finite()));
    assert!(rd > 0.0, "inverted winding must flip sign, got {rd}");

    // Frame index edge probes (NaN/outside) remain finite.
    let (nn, nd, nvs) = lin.evaluate_sdf_and_velocity([0.2, 0.0, 0.0], f64::NAN, dt);
    assert!(Vec3::from(nn).is_finite() && nd.is_finite());
    assert!(nvs.iter().all(|v| v.is_finite()));
    assert!(lin.max_displacement_in_step(100).is_finite());
    assert!(lin.bounds_at(f64::NAN).0.iter().all(|v| v.is_finite()));
}
