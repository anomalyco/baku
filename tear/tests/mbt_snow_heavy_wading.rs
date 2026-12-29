//! Heavy-scene MBT tests: layered deep snow wading with deforming legs,
//! adherent clump tracking, layered stratification, wake relief, cumulative
//! vertex contact persistence, .bsnow cache round-trips, .blend reopen through
//! BASIMSRC and GPU Cycles rendering, plus in-air shake shedding.

use std::collections::{BTreeSet, HashMap};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ba_core::dom::{Kind, NativeEngine};
use ba_ffi::sim_persist::{
    PersistedContactTarget, PersistedSimSources, PersistedSnowSource, SnowBindSpec,
    apply_snow_frame_to_engine, read_persisted_sim_sources, write_persisted_sim_sources,
};
use ba_ffi::{
    BaCamera, BaLight, BaPbr, BaStatus, ba_scene_add_light, ba_scene_add_mesh, ba_scene_assign,
    ba_scene_export_bsg1, ba_scene_pbr, ba_scene_shot, ba_scene_sky, ba_scene_snow_look,
    last_error_string, with_engine_scene,
};
use ba_fluid_gpu::collider::{ColliderShape, DeformingMeshData, DeformingMeshFrame};
use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
use ba_snow_gpu::{
    AirKind, ClingTracker, Cover, PowderConfig, SnowCollider, SnowConfig, SnowFrame, SnowMaterial,
    SnowSceneConfig, SnowSession, SolidVertexContact, Surface, cache, cover::CoverConfig,
};
use glam::Vec3;

static GPU_LOCK: Mutex<()> = Mutex::new(());

const SNOW_TOP: f32 = 0.30;
const LEFT_COLLIDER: u32 = 1;
const RIGHT_COLLIDER: u32 = 2;

const GROUND_VERTS: [[f32; 3]; 4] = [
    [-1.0, -0.5, 0.0],
    [1.0, -0.5, 0.0],
    [1.0, 0.5, 0.0],
    [-1.0, 0.5, 0.0],
];
const GROUND_TRIS: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

fn lock_gpu() -> MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn us(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn cosine_ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    0.5 * (1.0 - (std::f32::consts::PI * t).cos())
}

/// Closed, outward-wound articulated two-segment leg + boot mesh.
#[allow(clippy::too_many_arguments)]
fn articulated_leg_mesh(
    rings: u32,
    segs: u32,
    height: f32,
    center_x: f32,
    center_y: f32,
    sole_z: f32,
    knee_bend: f32,
    ankle_flex: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::with_capacity(((rings + 1) * segs + 2) as usize);
    let ring_center = |u: f32| -> (f32, f32, f32, f32) {
        let z = sole_z + u * height;
        let knee_offset = if u < 0.5 {
            let s = 0.5 - u;
            knee_bend * (1.0 - 2.0 * s) - ankle_flex * (2.0 * s)
        } else {
            let s = u - 0.5;
            knee_bend * (1.0 - 2.0 * s)
        };
        let boot_t = ((0.22 - u) / 0.22).clamp(0.0, 1.0);
        let rx = 0.055 + 0.045 * boot_t;
        let ry = 0.052 + 0.012 * boot_t;
        let cx = center_x + knee_offset + 0.03 * boot_t;
        (cx, z, rx, ry)
    };

    let (bcx, bcz, _, _) = ring_center(0.0);
    verts.push([bcx, center_y, bcz]);
    for r in 0..=rings {
        let u = r as f32 / rings as f32;
        let (cx, cz, rx, ry) = ring_center(u);
        for s in 0..segs {
            let phi = s as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push([cx + rx * phi.cos(), center_y + ry * phi.sin(), cz]);
        }
    }
    let top_idx = verts.len() as u32;
    let (tcx, tcz, _, _) = ring_center(1.0);
    verts.push([tcx, center_y, tcz]);

    let mut tris = Vec::with_capacity(((rings * 2 + 2) * segs) as usize);
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([0, 1 + n, 1 + s]);
    }
    for r in 0..rings {
        let a = 1 + r * segs;
        let b = a + segs;
        for s in 0..segs {
            let n = (s + 1) % segs;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    let last = 1 + rings * segs;
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([top_idx, last + s, last + n]);
    }
    (verts, tris)
}

fn build_leg_frames(
    rings: u32,
    segs: u32,
    height: f32,
    center_y: f32,
    max_frame: u32,
    pose: impl Fn(u32) -> (f32, f32, f32, f32),
) -> (Vec<[u32; 3]>, Vec<DeformingMeshFrame>) {
    let (_, tris) = articulated_leg_mesh(rings, segs, height, 0.0, center_y, 0.0, 0.0, 0.0);
    let frames = (0..=max_frame)
        .map(|f| {
            let (x, z, knee_bend, ankle_flex) = pose(f);
            let (vertices, _) =
                articulated_leg_mesh(rings, segs, height, x, center_y, z, knee_bend, ankle_flex);
            DeformingMeshFrame {
                frame: f as i32,
                vertices,
            }
        })
        .collect();
    (tris, frames)
}

fn left_wading_pose(f: u32) -> (f32, f32, f32, f32) {
    let ff = f as f32;
    let z = if ff <= 4.0 {
        0.36 + (0.03 - 0.36) * smoothstep01(ff / 4.0)
    } else if ff <= 25.0 {
        0.03
    } else if ff <= 36.0 {
        0.03 + (0.50 - 0.03) * cosine_ease((ff - 25.0) / 11.0)
    } else {
        0.50
    };
    let x = if ff <= 10.0 {
        -0.55
    } else if ff <= 24.0 {
        -0.55 + 0.50 * smoothstep01((ff - 10.0) / 14.0)
    } else {
        -0.05
    };
    let stride = ((ff - 10.0) / 14.0).clamp(0.0, 1.0);
    let flex = if ff > 10.0 && ff < 24.0 {
        (std::f32::consts::PI * stride).sin()
    } else {
        0.0
    };
    let knee = 0.07 * flex;
    let ankle = if flex > 0.0 {
        0.04 * (2.0 * std::f32::consts::PI * stride).sin()
    } else {
        0.0
    };
    (x, z, knee, ankle)
}

fn right_wading_pose(f: u32) -> (f32, f32, f32, f32) {
    let ff = f as f32;
    let z = if ff <= 12.0 {
        0.38
    } else if ff <= 16.0 {
        0.38 + (0.03 - 0.38) * cosine_ease((ff - 12.0) / 4.0)
    } else if ff <= 38.0 {
        0.03
    } else {
        0.03 + (0.48 - 0.03) * cosine_ease((ff - 38.0) / 10.0)
    };
    let x = if ff <= 22.0 {
        -0.10
    } else if ff <= 38.0 {
        -0.10 + 0.55 * smoothstep01((ff - 22.0) / 16.0)
    } else {
        0.45
    };
    let stride = ((ff - 22.0) / 16.0).clamp(0.0, 1.0);
    let flex = if ff > 22.0 && ff < 38.0 {
        (std::f32::consts::PI * stride).sin()
    } else {
        0.0
    };
    let knee = 0.08 * flex;
    let ankle = if flex > 0.0 {
        0.045 * (2.0 * std::f32::consts::PI * stride).sin()
    } else {
        0.0
    };
    (x, z, knee, ankle)
}

fn ground_collider() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.65, 200.0)
}

fn min_z_by_vertex(frames: &[DeformingMeshFrame], vertex_count: usize) -> Vec<f32> {
    let mut mins = vec![f32::INFINITY; vertex_count];
    for frame in frames {
        for (i, p) in frame.vertices.iter().enumerate() {
            mins[i] = mins[i].min(p[2]);
        }
    }
    mins
}

fn assert_mesh_frame_ok(frame: &SnowFrame) {
    let mesh = &frame.mesh;
    let count = mesh.positions.len();
    assert!(count > 0, "frame {}: empty snow mesh", frame.frame);
    assert_eq!(
        mesh.normals.len(),
        count,
        "frame {}: normals len",
        frame.frame
    );
    assert_eq!(
        mesh.surface.len(),
        count,
        "frame {}: surface len",
        frame.frame
    );
    assert_eq!(
        mesh.velocities.len(),
        count,
        "frame {}: velocities len",
        frame.frame
    );
    assert!(
        mesh.indices.len().is_multiple_of(3),
        "frame {}: index count not a multiple of 3",
        frame.frame
    );
    for p in &mesh.positions {
        assert!(
            p.iter().all(|v| v.is_finite()),
            "frame {}: non-finite mesh position {p:?}",
            frame.frame
        );
    }
    for n in &mesh.normals {
        assert!(
            n.iter().all(|v| v.is_finite()),
            "frame {}: non-finite mesh normal {n:?}",
            frame.frame
        );
    }
    for s in &mesh.surface {
        assert!(
            s.iter().all(|v| v.is_finite()),
            "frame {}: non-finite snow_state {s:?}",
            frame.frame
        );
    }
    for v in &mesh.velocities {
        assert!(
            v.iter().all(|x| x.is_finite()),
            "frame {}: non-finite velocity {v:?}",
            frame.frame
        );
    }
    for tri in mesh.indices.chunks_exact(3) {
        for &i in tri {
            assert!(
                (i as usize) < count,
                "frame {}: index {i} >= vertex count {count}",
                frame.frame
            );
        }
        assert!(
            tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2],
            "frame {}: degenerate index triangle {tri:?}",
            frame.frame
        );
    }
    for contact in &frame.contacts {
        for c in &contact.vertices {
            assert!(c.snow_pack.is_finite() && (0.0..=1.0).contains(&c.snow_pack));
            assert!(c.snow_wet.is_finite() && (0.0..=1.0).contains(&c.snow_wet));
            assert!(
                c.snow_stain
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
        }
    }
    for p in &frame.cling {
        assert!(p.position.iter().all(|v| v.is_finite()));
        assert!(p.velocity.iter().all(|v| v.is_finite()));
        assert!(p.radius.is_finite() && p.radius > 0.0);
        assert!(p.bary_u.is_finite() && p.bary_v.is_finite());
        assert!(p.normal_offset.is_finite());
        assert!(p.pack.is_finite() && p.wet.is_finite() && p.random.is_finite());
    }
}

fn contacts_for(frame: &SnowFrame, collider_index: u32) -> &[SolidVertexContact] {
    frame
        .contacts
        .iter()
        .find(|c| c.collider_index == collider_index)
        .map(|c| c.vertices.as_slice())
        .unwrap_or_else(|| {
            panic!(
                "frame {}: missing contact frame for collider {collider_index}",
                frame.frame
            )
        })
}

struct WakeStats {
    flank_z: f32,
    trough_z: f32,
    rim_z: f32,
    max_tilt_deg: f32,
    trough_comp: f32,
    flank_comp: f32,
}

fn analyze_wake(frame: &SnowFrame) -> WakeStats {
    let mesh = &frame.mesh;
    // Measure the connected snow-bed top surface (upward-facing, below airborne
    // clods lifted on the boots at z > 0.45 m, and excluding the z=0 bottom cap).
    let mut flank_zs = Vec::new();
    let mut trough_zs = Vec::new();
    let mut rim_zs = Vec::new();
    let mut wall_tilts = Vec::new();
    let mut trough_comp = 0.0_f32;
    let mut trough_n = 0usize;
    let mut flank_comp = 0.0_f32;
    let mut flank_n = 0usize;

    let band = |d: f32| (0.07..=0.18).contains(&d);
    for (i, p) in mesh.positions.iter().enumerate() {
        let [x, y, z] = *p;
        let n = mesh.normals[i];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len <= 0.0 || !len.is_finite() {
            continue;
        }
        let nz = (n[2] / len).clamp(-1.0, 1.0);
        // Undisturbed flank top surface (far from both stride corridors).
        if (-0.80..=0.80).contains(&x)
            && (0.36..=0.44).contains(&y.abs())
            && nz > 0.7
            && (0.20..=0.40).contains(&z)
        {
            flank_zs.push(z);
            flank_comp += mesh.surface[i][0];
            flank_n += 1;
        }
        // Carved stride corridor floor (upward-facing snow bed, excluding airborne clods).
        let in_left_trough = (-0.48..=-0.08).contains(&x) && (y + 0.14).abs() <= 0.04;
        let in_right_trough = (-0.02..=0.38).contains(&x) && (y - 0.14).abs() <= 0.04;
        if (in_left_trough || in_right_trough) && nz > 0.25 && (0.01..=0.32).contains(&z) {
            trough_zs.push(z);
            if z < 0.20 {
                trough_comp += mesh.surface[i][0];
                trough_n += 1;
            }
        }
        // Raised rim ridge flanking the carved trench (still attached to bed, z <= 0.45 m).
        let in_left_rim = (-0.58..=0.05).contains(&x) && band((y + 0.14).abs());
        let in_right_rim = (-0.15..=0.52).contains(&x) && band((y - 0.14).abs());
        if (in_left_rim || in_right_rim) && nz > 0.3 && (0.20..=0.45).contains(&z) {
            rim_zs.push(z);
        }
        // Trench wall steepness (exclude z=0 bottom cap and overhanging undersides).
        let near_left = (-0.55..=0.05).contains(&x) && (y + 0.14).abs() <= 0.16;
        let near_right = (-0.12..=0.48).contains(&x) && (y - 0.14).abs() <= 0.16;
        if (near_left || near_right) && (0.06..=0.36).contains(&z) && nz >= 0.0 {
            let tilt = nz.acos().to_degrees();
            if tilt.is_finite() {
                wall_tilts.push(tilt);
            }
        }
    }
    assert!(!flank_zs.is_empty(), "frame {}: no flank top vertices", frame.frame);
    assert!(!trough_zs.is_empty(), "frame {}: no trough vertices", frame.frame);
    assert!(!rim_zs.is_empty(), "frame {}: no rim vertices", frame.frame);
    assert!(!wall_tilts.is_empty(), "frame {}: no trench wall vertices", frame.frame);
    assert!(trough_n > 0, "frame {}: no deep trough floor vertices (z < 0.20)", frame.frame);

    let pct = |vals: &mut [f32], q: f32| -> f32 {
        vals.sort_by(f32::total_cmp);
        let idx = ((vals.len() - 1) as f32 * q).round() as usize;
        vals[idx]
    };
    let flank_z = pct(&mut flank_zs, 0.50);
    let trough_z = pct(&mut trough_zs, 0.25);
    let rim_z = pct(&mut rim_zs, 0.95);
    let p90_tilt = pct(&mut wall_tilts, 0.90);
    WakeStats {
        flank_z,
        trough_z,
        rim_z,
        max_tilt_deg: p90_tilt,
        trough_comp: trough_comp / trough_n as f32,
        flank_comp: flank_comp / flank_n as f32,
    }
}

fn check_cling_attachment(
    frame: &SnowFrame,
    left_frames: &[DeformingMeshFrame],
    right_frames: &[DeformingMeshFrame],
    left_tris: &[[u32; 3]],
    right_tris: &[[u32; 3]],
) -> BTreeSet<u32> {
    let mut left_ids = BTreeSet::new();
    let mut left_count = 0usize;
    let frame_idx = frame.frame as usize;
    for point in &frame.cling {
        assert!(
            (0.0005..=0.0030).contains(&point.radius),
            "frame {}: cling radius {} outside [0.5, 3.0] mm",
            frame.frame,
            point.radius
        );
        let (frames, tris) = match point.collider_index {
            LEFT_COLLIDER => (left_frames, left_tris),
            RIGHT_COLLIDER => (right_frames, right_tris),
            other => panic!("frame {}: unexpected cling collider {other}", frame.frame),
        };
        let mesh_frame = &frames[frame_idx];
        assert_eq!(mesh_frame.frame, frame.frame as i32);
        let verts = &mesh_frame.vertices;
        let tri_i = point.tri_index as usize;
        assert!(
            tri_i < tris.len(),
            "frame {}: cling tri_index {tri_i} >= {}",
            frame.frame,
            tris.len()
        );
        let [ia, ib, ic] = tris[tri_i];
        let va = Vec3::from(verts[ia as usize]);
        let vb = Vec3::from(verts[ib as usize]);
        let vc = Vec3::from(verts[ic as usize]);
        let w = 1.0 - point.bary_u - point.bary_v;
        let p_bary = va * w + vb * point.bary_u + vc * point.bary_v;
        let n_face = (vb - va).cross(vc - va).normalize();
        let pos = Vec3::from(point.position);
        assert!(
            (pos - p_bary).length() < 0.001,
            "frame {}: cling point detaches from barycentric surface by {} m",
            frame.frame,
            (pos - p_bary).length()
        );
        assert!(
            (pos - (p_bary + n_face * point.normal_offset)).length() < 1e-4,
            "frame {}: cling normal offset mismatch {} m",
            frame.frame,
            (pos - (p_bary + n_face * point.normal_offset)).length()
        );
        if point.collider_index == LEFT_COLLIDER {
            left_count += 1;
            left_ids.insert(point.id);
        }
    }
    assert!(
        left_count >= 50,
        "frame {}: left leg cling count {left_count} < 50",
        frame.frame
    );
    assert!(!left_ids.is_empty());
    left_ids
}

fn cstr(text: &str) -> CString {
    CString::new(text).expect("CString")
}

fn ok(status: BaStatus, what: &str) {
    assert_eq!(status, BaStatus::Ok, "{what}: {}", last_error_string());
}

fn flat_xyz(verts: &[[f32; 3]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(verts.len() * 3);
    for v in verts {
        out.extend_from_slice(v);
    }
    out
}

fn flat_faces(tris: &[[u32; 3]]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        out.extend_from_slice(t);
    }
    out
}

fn flat_faces_i32(tris: &[[u32; 3]]) -> Vec<i32> {
    flat_faces(tris).into_iter().map(|i| i as i32).collect()
}

fn create_pbr(scene: u64, name: &str, base_color: [f32; 3], roughness: f32) -> u32 {
    let pbr = BaPbr {
        base_color,
        metallic: 0.0,
        roughness,
        ior: 1.45,
        specular: 0.4,
        coat: 0.0,
        coat_roughness: 0.03,
        transmission: 0.0,
        sss: 0.0,
        aniso: 0.0,
        emission: [0.0; 3],
        emission_strength: 0.0,
        volume_absorption_color: [1.0; 3],
        volume_absorption_density: 0.0,
        volume_scatter_color: [1.0; 3],
        volume_scatter_density: 0.0,
        volume_anisotropy: 0.0,
        thin_wall: 0,
        bump: 0.0,
        noise_scale: 5.0,
    };
    let mut id = 0u32;
    let cname = cstr(name);
    unsafe {
        ok(
            ba_scene_pbr(scene, cname.as_ptr(), &pbr, &mut id),
            "scene_pbr",
        );
    }
    id
}

fn add_mesh_object(
    scene: u64,
    name: &str,
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    material: u32,
) -> u32 {
    let xyz = flat_xyz(verts);
    let indices = flat_faces(tris);
    let cname = cstr(name);
    let mut id = 0u32;
    unsafe {
        ok(
            ba_scene_add_mesh(
                scene,
                cname.as_ptr(),
                xyz.as_ptr(),
                verts.len(),
                indices.as_ptr(),
                tris.len(),
                &mut id,
            ),
            "scene_add_mesh",
        );
    }
    ok(ba_scene_assign(scene, id, material), "scene_assign");
    id
}

fn update_object_mesh(
    engine: &mut NativeEngine,
    name: &str,
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
) {
    let xyz = flat_xyz(verts);
    let faces = flat_faces_i32(tris);
    let sizes = vec![3i32; tris.len()];
    engine
        .mesh_upload(name, &xyz, &faces, &sizes, true)
        .unwrap_or_else(|e| panic!("update mesh {name}: {e}"));
    let obj = engine
        .find(Kind::Object, name)
        .unwrap_or_else(|e| panic!("find object {name}: {e}"));
    let slots = engine.material_slots(obj).unwrap();
    assert!(
        slots.first().and_then(|slot| *slot).is_some(),
        "{name} lost its material slot after vertex update"
    );
}

fn build_wade_blend(
    path: &Path,
    cache_dir: &Path,
    left_frames: &[DeformingMeshFrame],
    right_frames: &[DeformingMeshFrame],
    left_tris: &[[u32; 3]],
    right_tris: &[[u32; 3]],
) {
    let mut engine = NativeEngine::new().expect("wade engine");
    engine.file_reset(320, 180, 16, 24).expect("file_reset");
    let left0 = &left_frames[0].vertices;
    let right0 = &right_frames[0].vertices;
    let left_count = u32::try_from(left0.len()).expect("left count");
    let right_count = u32::try_from(right0.len()).expect("right count");

    let ((), _) = with_engine_scene(&mut engine, |scene| {
        // Author camera, lights, world, materials and meshes on the engine scene.
        let boot_mat = create_pbr(scene, "BootDark", [0.03, 0.035, 0.045], 0.86);
        let ground_mat = create_pbr(scene, "GroundMat", [0.16, 0.19, 0.24], 0.92);
        let mut snow_mat = 0u32;
        unsafe {
            ok(ba_scene_snow_look(scene, &mut snow_mat), "snow_look");
        }
        let _ground = add_mesh_object(scene, "Ground", &GROUND_VERTS, &GROUND_TRIS, ground_mat);
        let _left = add_mesh_object(scene, "LeftLeg", left0, left_tris, boot_mat);
        let _right = add_mesh_object(scene, "RightLeg", right0, right_tris, boot_mat);
        ok(ba_scene_sky(scene, 0.22, 0.28, 0.38), "sky");
        let sun = BaLight {
            kind: 2,
            eye: [0.7, -0.8, 2.0],
            target: [0.0, 0.0, 0.0],
            rgb: [1.0, 0.96, 0.9],
            energy: 4.0,
            size: 0.04,
            kelvin: 0.0,
            angle: 0.0,
            blend: 0.0,
        };
        let mut light_id = 0u32;
        unsafe {
            ok(ba_scene_add_light(scene, &sun, &mut light_id), "sun light");
        }
        let fill = BaLight {
            kind: 4,
            eye: [0.9, 0.7, 1.3],
            target: [0.0, -0.1, 0.2],
            rgb: [0.82, 0.9, 1.0],
            energy: 80.0,
            size: 0.9,
            kelvin: 0.0,
            angle: 0.0,
            blend: 0.0,
        };
        unsafe {
            ok(
                ba_scene_add_light(scene, &fill, &mut light_id),
                "fill light",
            );
        }
        let camera = BaCamera {
            eye: [0.08, -1.15, 0.72],
            target: [0.05, 0.0, 0.20],
            lens_mm: 32.0,
            focus_m: 0.0,
            fstop: 0.0,
            shutter: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            continuous: 0,
        };
        let cam_name = cstr("WadeCam");
        unsafe {
            ok(
                ba_scene_shot(scene, 0, cam_name.as_ptr(), &camera),
                "wade camera",
            );
        }
    });

    let sources = PersistedSimSources {
        snow: vec![PersistedSnowSource {
            index: 0,
            cache_dir: cache_dir.to_string_lossy().into_owned(),
            fps: 24.0,
            last_frame: 48,
            show_powder_mesh: true,
            mist_density: 0.0,
            mist_cell: 0.0,
            snow_material: "Snow.Look".into(),
            flake_material: "Snow.Look".into(),
            powder_material: "Snow.Look".into(),
            contact_targets: vec![
                PersistedContactTarget {
                    collider_index: LEFT_COLLIDER,
                    object_name: "LeftLeg".into(),
                    vertex_offset: 0,
                    vertex_count: left_count,
                },
                PersistedContactTarget {
                    collider_index: RIGHT_COLLIDER,
                    object_name: "RightLeg".into(),
                    vertex_offset: 0,
                    vertex_count: right_count,
                },
            ],
        }],
        liquids: Vec::new(),
    };
    engine.flush_deferred().expect("flush wade edits");
    write_persisted_sim_sources(&mut engine, &sources).expect("write BASIMSRC");
    engine
        .file_save(path, false, false)
        .expect("save wade.blend");
}

fn verify_left_leg_feedback(engine: &NativeEngine, frame: u32, left_min_z: &[f32]) {
    let obj = engine
        .find(Kind::Object, "LeftLeg")
        .unwrap_or_else(|e| panic!("frame {frame}: LeftLeg object missing: {e}"));
    let data = engine.ptr(obj, "data").unwrap().unwrap();
    let pack = engine
        .foreach_get_floats(data, "attributes", "snow_pack", 1)
        .unwrap_or_else(|e| panic!("frame {frame}: LeftLeg snow_pack missing: {e}"));
    let wet = engine
        .foreach_get_floats(data, "attributes", "snow_wet", 1)
        .unwrap_or_else(|e| panic!("frame {frame}: LeftLeg snow_wet missing: {e}"));
    let stain = engine
        .foreach_get_floats(data, "attributes", "snow_stain", 4)
        .unwrap_or_else(|e| panic!("frame {frame}: LeftLeg snow_stain missing: {e}"));
    assert_eq!(pack.len(), left_min_z.len(), "frame {frame}: pack len");
    assert_eq!(wet.len(), left_min_z.len(), "frame {frame}: wet len");
    assert_eq!(
        stain.len(),
        left_min_z.len() * 4,
        "frame {frame}: stain len"
    );

    let mut max_pack = 0.0_f32;
    let mut packed_vertices = 0usize;
    let mut upper_checked = 0usize;
    let mut max_wet = 0.0_f32;
    for (vi, (&p, &w)) in pack.iter().zip(&wet).enumerate() {
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        assert!(w.is_finite() && (0.0..=1.0).contains(&w));
        max_wet = max_wet.max(w);
        if left_min_z[vi] < 0.20 {
            max_pack = max_pack.max(p);
            if p > 0.3 {
                packed_vertices += 1;
            }
        }
        if left_min_z[vi] > SNOW_TOP + 0.25 {
            upper_checked += 1;
            assert_eq!(p, 0.0, "frame {frame}: upper vertex {vi} snow_pack {p}");
            assert_eq!(w, 0.0, "frame {frame}: upper vertex {vi} snow_wet {w}");
        }
    }
    for &s in &stain {
        assert!(
            s.is_finite() && (0.0..=1.0).contains(&s),
            "frame {frame}: stain {s}"
        );
    }
    assert!(
        max_pack > 0.3,
        "frame {frame}: LeftLeg max snow_pack {max_pack} <= 0.3"
    );
    assert!(
        packed_vertices >= 15,
        "frame {frame}: only {packed_vertices} immersed LeftLeg vertices have pack > 0.3"
    );
    assert!(
        upper_checked >= 20,
        "frame {frame}: expected upper LeftLeg vertices above snow, got {upper_checked}"
    );
    assert!(
        max_wet > 0.0,
        "frame {frame}: LeftLeg snow_wet never accumulated on immersed vertices"
    );
}

fn decode_exported_snapshot(descriptor: &[u8], arena: &[u8]) -> ba_scene_graph::Snapshot {
    assert!(descriptor.len() >= 128 && &descriptor[..4] == b"BSG1");
    let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
    assert_eq!(descriptor.len(), 128 + count * 64);
    let mut offset = 0usize;
    let mut payloads = Vec::new();
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let length = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
        payloads.extend_from_slice(&arena[offset..offset + length]);
        let padding = if length == 0 {
            64
        } else {
            (64 - length % 64) % 64
        };
        offset += length + padding;
    }
    assert_eq!(offset, arena.len());
    ba_scene_graph::Snapshot::read_payloads(
        descriptor,
        std::io::Cursor::new(&payloads),
        payloads.len() as u64,
    )
    .expect("valid exported BSG1 snapshot")
}

fn snapshot_entity_is_named(
    snapshot: &ba_scene_graph::Snapshot,
    entity: &ba_scene_graph::Entity,
    name: &str,
) -> bool {
    let Some(bytes) = snapshot.bytes(entity.name) else {
        return false;
    };
    if bytes.len() < 8 {
        return false;
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    bytes.get(8..8 + len) == Some(name.as_bytes())
}

fn export_bsg1_and_check_cling(
    engine: &mut NativeEngine,
    dir: &Path,
    frame: &SnowFrame,
    frame_id: u32,
) {
    let descriptor_path = dir.join("scene.bsg");
    let arena_path = dir.join("scene.bin");
    let descriptor_c = cstr(descriptor_path.to_str().expect("descriptor path"));
    let arena_c = cstr(arena_path.to_str().expect("arena path"));
    let ((), _) = with_engine_scene(engine, |scene| unsafe {
        ok(
            ba_scene_export_bsg1(scene, descriptor_c.as_ptr(), arena_c.as_ptr(), 320, 180, 16),
            "scene_export_bsg1",
        );
    });
    let descriptor = fs::read(&descriptor_path).expect("read scene.bsg");
    let arena = fs::read(&arena_path).expect("read scene.bin");
    let snapshot = decode_exported_snapshot(&descriptor, &arena);
    let entity = ba_core::scene::entities(&snapshot)
        .find(|entity| snapshot_entity_is_named(&snapshot, entity, "Snow.0.Cling"))
        .expect("Snow.0.Cling entity in exported BSG1");
    let root = snapshot.root_record();
    let asset = ba_core::scene::ids(&snapshot, root.assets)
        .filter_map(|id| snapshot.asset(id))
        .find(|bytes| bytes.starts_with(b"BAPCLD02") && bytes.get(8..24) == Some(&entity.id[..]))
        .expect("BAPCLD02 asset for Snow.0.Cling in exported BSG1");
    assert!(
        asset.len() >= 48,
        "frame {frame_id}: truncated BAPCLD02 asset"
    );
    let flags = u32::from_le_bytes(asset[40..44].try_into().unwrap());
    let count = u32::from_le_bytes(asset[44..48].try_into().unwrap());
    assert_ne!(
        flags & 0x4,
        0,
        "frame {frame_id}: Snow.0.Cling BAPCLD02 missing velocity flag: {flags:#x}"
    );
    assert_ne!(
        flags & 0x2,
        0,
        "frame {frame_id}: Snow.0.Cling BAPCLD02 missing random flag: {flags:#x}"
    );
    assert_eq!(
        count as usize,
        frame.cling.len(),
        "frame {frame_id}: BAPCLD02 point count {count} != cling {}",
        frame.cling.len()
    );
}

fn locate_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Some(fs::canonicalize(&path).unwrap_or(path));
        }
    }
    let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives under repo root");
    let built = root.join("build/ba-cycles-worker/package").join(&exe);
    if built.is_file() {
        return Some(fs::canonicalize(&built).unwrap_or(built));
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let installed = PathBuf::from(home)
        .join(".local/share/baku/current/lib/cycles")
        .join(&exe);
    installed
        .is_file()
        .then(|| fs::canonicalize(&installed).unwrap_or(installed))
}

fn run_worker(worker: &Path, dir: &Path, png_name: &str, oidn: bool) -> std::process::Output {
    let mut command = Command::new(worker);
    command
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .current_dir(dir);
    command.args([
        "--scene",
        "scene.bsg",
        "--arena",
        "scene.bin",
        "--device",
        "OPTIX",
        "--out-png",
        png_name,
    ]);
    if oidn {
        command.arg("--oidn");
    }
    command.output().expect("spawn ba-cycles-worker")
}

fn render_cycles_frame(worker: &Path, dir: &Path, png_name: &str) -> (image::RgbImage, f64, bool) {
    let started = Instant::now();
    let mut used_oidn = true;
    let mut output = run_worker(worker, dir, png_name, true);
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
        if stderr.contains("denois") || stderr.contains("oidn") {
            used_oidn = false;
            output = run_worker(worker, dir, png_name, false);
        }
    }
    let wall_ms = ms(started.elapsed());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "ba-cycles-worker ({}) OPTIX render {png_name} failed\nstdout:\n{stdout}\nstderr:\n{stderr}",
        worker.display()
    );
    let path = dir.join(png_name);
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("open rendered PNG {}: {e}", path.display()))
        .to_rgb8();
    (img, wall_ms, used_oidn)
}

fn luma(pixel: &image::Rgb<u8>) -> f64 {
    (0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2]))
        / 255.0
}

fn assert_no_torn_low_coverage_flaps(frame: &SnowFrame, cell: f32) {
    let m = &frame.mesh;
    let lifted_z = SNOW_TOP + 1.5 * cell;
    // Exposure = 1 - near / 24 within r = 1.2 cells; > 0.75 means fewer than 6
    // supporting particles (isolated sheared wisp rather than a vertex spanning
    // a B18-closed 1-cell pinhole in a coherent mound).
    let high_exp_lifted = m
        .positions
        .iter()
        .zip(&m.surface)
        .filter(|(p, sf)| p[2] > lifted_z && sf[1] > 0.25 && sf[3] > 0.75)
        .count();
    assert_eq!(
        high_exp_lifted, 0,
        "frame {}: found {high_exp_lifted} sparse high-exposure damaged vertices clinging above z={lifted_z:.3}",
        frame.frame
    );

    let nv = m.positions.len();
    let nt = m.indices.len() / 3;
    let mut v2t: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for t in 0..nt {
        for k in 0..3 {
            v2t[m.indices[3 * t + k] as usize].push(t);
        }
    }
    let mut vis = vec![false; nt];
    let mut stack = Vec::new();
    let mut comps = Vec::new();
    for t0 in 0..nt {
        if vis[t0] {
            continue;
        }
        vis[t0] = true;
        stack.push(t0);
        let mut tris = 0usize;
        let mut vol6 = 0.0_f64;
        let mut area = 0.0_f64;
        let mut z_sum = 0.0_f64;
        while let Some(t) = stack.pop() {
            tris += 1;
            let idx = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]];
            let p0 = Vec3::from(m.positions[idx[0] as usize]);
            let p1 = Vec3::from(m.positions[idx[1] as usize]);
            let p2 = Vec3::from(m.positions[idx[2] as usize]);
            area += 0.5 * (p1 - p0).cross(p2 - p0).length() as f64;
            vol6 += p0.as_dvec3().dot(p1.as_dvec3().cross(p2.as_dvec3()));
            z_sum += ((p0.z + p1.z + p2.z) / 3.0) as f64;
            for &vi in &idx {
                for &nt2 in &v2t[vi as usize] {
                    if !vis[nt2] {
                        vis[nt2] = true;
                        stack.push(nt2);
                    }
                }
            }
        }
        let thick_cells = if area > 1e-12 {
            (2.0 * (vol6 / 6.0).abs() / area) / cell as f64
        } else {
            0.0
        };
        comps.push((tris, thick_cells, z_sum / tris.max(1) as f64));
    }
    comps.sort_by(|a, b| b.0.cmp(&a.0));
    // For a flat sheet 2V/A equals thickness t, whereas for a solid sphere of
    // diameter D it equals D/3 (so a 1.5-cell round clod has 2V/A = 0.50 dx).
    // Flag detached lifted sheets with 2V/A < 0.45 dx.
    let torn_lifted: Vec<_> = comps
        .iter()
        .skip(1)
        .filter(|&&(tris, thick, mean_z)| tris >= 160 && thick < 0.45 && mean_z > lifted_z as f64)
        .copied()
        .collect();
    assert!(
        torn_lifted.is_empty(),
        "frame {}: found detached thin lifted flaps (tris, thick_dx, mean_z): {torn_lifted:?}",
        frame.frame
    );
}

fn lower_half_luma(img: &image::RgbImage) -> f64 {
    let (w, h) = img.dimensions();
    let y0 = h / 2;
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for y in y0..h {
        for x in 0..w {
            sum += luma(img.get_pixel(x, y));
            n += 1;
        }
    }
    sum / n.max(1) as f64
}
fn luma_stats(img: &image::RgbImage) -> (f64, f64, f64) {
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    let mut non_black = 0usize;
    for pixel in img.pixels() {
        let value = luma(pixel);
        sum += value;
        sum2 += value * value;
        if value > 0.02 {
            non_black += 1;
        }
    }
    let count = img.pixels().len() as f64;
    let mean = sum / count;
    let variance = (sum2 / count - mean * mean).max(0.0);
    (mean, variance.sqrt(), non_black as f64 / count)
}

fn luma_mae(a: &image::RgbImage, b: &image::RgbImage) -> f64 {
    assert_eq!(a.dimensions(), b.dimensions());
    let mut sum = 0.0_f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        sum += (luma(pa) - luma(pb)).abs();
    }
    sum / a.pixels().len() as f64
}

#[test]
fn heavy_layered_snow_wading_48_frames_cling_persist_and_optix_render() {
    if !gpu_available() {
        eprintln!("skip heavy_layered_snow_wading: no GPU adapter available");
        return;
    }
    let _guard = lock_gpu();
    let ctx = GpuContext::acquire().expect("GPU adapter reported available but acquire failed");
    let weak = Arc::downgrade(&ctx);

    let rings = 16u32;
    let segs = 16u32;
    let leg_height = 0.68_f32;
    let (left_tris, left_frames) =
        build_leg_frames(rings, segs, leg_height, -0.14, 48, left_wading_pose);
    let (right_tris, right_frames) =
        build_leg_frames(rings, segs, leg_height, 0.14, 48, right_wading_pose);
    assert_eq!(left_tris, right_tris, "legs must share topology");
    assert_eq!(left_frames.len(), 49);
    let left_vertex_count = left_frames[0].vertices.len();
    let left_min_z = min_z_by_vertex(&left_frames, left_vertex_count);

    let left_mesh = DeformingMeshData::new(left_tris.clone(), left_frames.clone());
    let right_mesh = DeformingMeshData::new(right_tris.clone(), right_frames.clone());
    assert!(!left_mesh.is_open(), "left leg mesh must be closed");
    assert!(!right_mesh.is_open(), "right leg mesh must be closed");

    let ground_surface = Surface {
        vertices: GROUND_VERTS.to_vec(),
        triangles: GROUND_TRIS.to_vec(),
        holds_snow: true,
    };
    let cover_base = CoverConfig {
        depth_m: 0.18,
        min: [-1.0, -0.5],
        max: [1.0, 0.5],
        undulation: 0.0,
        grain: 0.4,
        material: 0,
        ..Default::default()
    };
    let cover_top = CoverConfig {
        depth_m: 0.12,
        min: [-1.0, -0.5],
        max: [1.0, 0.5],
        undulation: 0.0,
        grain: 0.6,
        material: 1,
        seed: 7,
        ..Default::default()
    };
    let scene_config = SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.03,
            fps: 24.0,
            min: [-1.15, -0.65, -0.06],
            max: [1.15, 0.65, 1.10],
            materials: vec![SnowMaterial::packed(), SnowMaterial::powder()],
            colliders: vec![
                ground_collider(),
                SnowCollider::new("LeftLeg", ColliderShape::DeformingMesh(left_mesh))
                    .grip(0.65, 260.0)
                    .cling(1.0),
                SnowCollider::new("RightLeg", ColliderShape::DeformingMesh(right_mesh))
                    .grip(0.65, 260.0)
                    .cling(1.0),
            ],
            ..Default::default()
        },
        covers: vec![
            Cover {
                surfaces: vec![ground_surface.clone()],
                config: cover_base,
            },
            Cover {
                surfaces: vec![ground_surface],
                config: cover_top,
            },
        ],
        powder: Some(PowderConfig {
            threshold: 0.45,
            rate: 120.0,
            ..Default::default()
        }),
        ..Default::default()
    };
    let snow_config = scene_config.solver.clone();
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_dir = tmp.path().join("wading_cache");
    fs::create_dir_all(&cache_dir).expect("create cache dir");

    let (frame20, frame48) = {
        let mut snow =
            SnowSession::with_context(Arc::clone(&ctx), scene_config).expect("wading snow session");

        let particles = snow.solver().read_particles().expect("read particles");
        let mut count0 = 0usize;
        let mut count1 = 0usize;
        let mut sum_z0 = 0.0_f64;
        let mut sum_z1 = 0.0_f64;
        let mut max_z = f32::NEG_INFINITY;
        let mut max_comp0 = 0.0_f32;
        let mut max_comp1 = 0.0_f32;
        for p in &particles {
            max_z = max_z.max(p.position[2]);
            match p.material {
                0 => {
                    count0 += 1;
                    sum_z0 += f64::from(p.position[2]);
                    max_comp0 = max_comp0.max(p.compaction);
                }
                1 => {
                    count1 += 1;
                    sum_z1 += f64::from(p.position[2]);
                    max_comp1 = max_comp1.max(p.compaction);
                }
                _ => {}
            }
        }
        assert!(count0 > 0 && count1 > 0, "both snow layers must exist");
        assert!(
            (max_z - SNOW_TOP).abs() < 0.03,
            "layered snow top {max_z} != {SNOW_TOP} +/- 0.03"
        );
        let mean_z0 = sum_z0 / count0 as f64;
        let mean_z1 = sum_z1 / count1 as f64;
        assert!(
            mean_z1 > mean_z0 + 0.10,
            "powder top mean z {mean_z1} not 0.10 m above packed base {mean_z0}"
        );
        assert!(
            max_comp0 > 0.15,
            "buried packed layer seeded compaction {max_comp0} <= 0.15"
        );
        assert!(
            max_comp1 < 0.01,
            "top powder layer compaction {max_comp1} >= 0.01"
        );

        let key_frames: [u32; 12] = [0, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48];
        let mut writer = cache::Writer::new(&cache_dir);
        let mut retained: HashMap<u32, SnowFrame> = HashMap::new();
        let mut solve_ms = Vec::with_capacity(48);
        let mut frame_ms = Vec::with_capacity(49);
        let mut peak_powder = 0usize;
        let mut powder_nonzero_velocity = false;

        for f in 0..=48u32 {
            if f > 0 {
                let started = Instant::now();
                snow.step()
                    .unwrap_or_else(|e| panic!("step frame {f}: {e}"));
                solve_ms.push(ms(started.elapsed()));
            }
            let started = Instant::now();
            let frame = snow.frame().unwrap_or_else(|e| panic!("frame {f}: {e}"));
            frame_ms.push(ms(started.elapsed()));
            assert_eq!(frame.frame, f, "frame counter mismatch");

            let powder: Vec<_> = frame
                .air
                .iter()
                .filter(|a| a.kind == AirKind::Powder as u32)
                .collect();
            peak_powder = peak_powder.max(powder.len());
            for grain in &powder {
                assert!(grain.position.iter().all(|v| v.is_finite()));
                assert!(grain.velocity.iter().all(|v| v.is_finite()));
                assert!(grain.radius.is_finite() && grain.radius > 0.0);
                if Vec3::from(grain.velocity).length() > 1e-4 {
                    powder_nonzero_velocity = true;
                }
            }

            if key_frames.contains(&f) {
                assert_mesh_frame_ok(&frame);
                if matches!(f, 20 | 36 | 48) {
                    writer
                        .submit(frame.clone())
                        .unwrap_or_else(|e| panic!("cache submit frame {f}: {e}"));
                    retained.insert(f, frame);
                } else {
                    writer
                        .submit(frame)
                        .unwrap_or_else(|e| panic!("cache submit frame {f}: {e}"));
                }
            }
        }

        assert!(
            peak_powder > 0,
            "expected SnowPowder ejecta during wading, got none"
        );
        assert!(
            powder_nonzero_velocity,
            "expected finite non-zero SnowPowder velocities"
        );

        let written = writer.finish().expect("finish BSnow writer");
        assert_eq!(
            written as usize,
            key_frames.len(),
            "expected all key frames cached"
        );
        for f in key_frames {
            assert!(cache::has_frame(&cache_dir, f), "missing cached frame {f}");
        }

        let vram = snow.vram_stats();
        let peak_vram = vram.peak;
        assert!(
            peak_vram <= 96 * 1024 * 1024,
            "snow wading peak VRAM {:.1} MiB exceeded 96 MiB regression budget",
            peak_vram as f64 / (1024.0 * 1024.0)
        );
        let median_frame_ms = median(&frame_ms);
        assert!(
            median_frame_ms <= 30.0,
            "snow wading median remesh {median_frame_ms:.1} ms exceeded 30 ms regression budget"
        );

        let frame36 = retained.get(&36).expect("frame 36 retained");
        let frame48 = retained.get(&48).expect("frame 48 retained");
        let frame20_ref = retained.get(&20).expect("frame 20 retained");
        for key in [frame20_ref, frame36, frame48] {
            assert_no_torn_low_coverage_flaps(key, 0.03);
        }

        for &f in &[20u32, 36, 48] {
            let stored = retained.get(&f).expect("stored key frame");
            let decoded = cache::read_frame(&cache_dir, f).expect("read BSNOW002 frame");
            assert_eq!(decoded.frame, f);
            assert_eq!(
                decoded.contacts, stored.contacts,
                "frame {f}: .bsnow contacts roundtrip mismatch"
            );
            assert_eq!(
                decoded.cling, stored.cling,
                "frame {f}: .bsnow cling roundtrip mismatch"
            );
        }

        let tracker = ClingTracker::new(&snow_config);
        assert!(!tracker.is_empty(), "cling tracker must be configured");
        let reference = tracker.evaluate(&snow_config, 48, &frame48.contacts);
        assert_eq!(
            reference, frame48.cling,
            "ClingTracker::evaluate must reproduce session frame 48 cling"
        );
        let mut eval_us = Vec::with_capacity(21);
        for _ in 0..21 {
            let started = Instant::now();
            let evaluated = tracker.evaluate(&snow_config, 48, &frame48.contacts);
            eval_us.push(us(started.elapsed()));
            assert_eq!(evaluated.len(), reference.len());
        }
        let median_eval_us = median(&eval_us);
        assert!(
            median_eval_us < 2000.0,
            "ClingTracker::evaluate median {median_eval_us:.1} us >= 2000 us"
        );

        let wake36 = analyze_wake(frame36);
        let wake48 = analyze_wake(frame48);
        eprintln!(
            "wake frame36: flank={:.4} trough={:.4} depth={:.4} rim_raise={:.4} tilt={:.1} comp={:.3}/{:.3}",
            wake36.flank_z,
            wake36.trough_z,
            wake36.flank_z - wake36.trough_z,
            wake36.rim_z - wake36.flank_z,
            wake36.max_tilt_deg,
            wake36.trough_comp,
            wake36.flank_comp
        );
        eprintln!(
            "wake frame48: flank={:.4} trough={:.4} depth={:.4} rim_raise={:.4} tilt={:.1} comp={:.3}/{:.3}",
            wake48.flank_z,
            wake48.trough_z,
            wake48.flank_z - wake48.trough_z,
            wake48.rim_z - wake48.flank_z,
            wake48.max_tilt_deg,
            wake48.trough_comp,
            wake48.flank_comp
        );
        assert!(
            wake48.flank_z - wake48.trough_z > 0.08,
            "carved trough depth {:.4} m <= 0.08 m",
            wake48.flank_z - wake48.trough_z
        );
        assert!(
            wake48.rim_z > wake48.flank_z + 0.008,
            "rim ridge {:.4} m not > flank + 0.008 m ({:.4})",
            wake48.rim_z,
            wake48.flank_z
        );
        assert!(
            wake48.max_tilt_deg > 40.0,
            "rim/wall normal tilt {:.1} deg <= 40 deg",
            wake48.max_tilt_deg
        );
        assert!(
            wake48.trough_comp > wake48.flank_comp,
            "trough compaction {:.3} not above undisturbed flank {:.3}",
            wake48.trough_comp,
            wake48.flank_comp
        );

        for frame in [frame36, frame48] {
            let contacts = contacts_for(frame, LEFT_COLLIDER);
            assert_eq!(contacts.len(), left_vertex_count);
            let mut max_pack = 0.0_f32;
            let mut packed_vertices = 0usize;
            let mut upper_checked = 0usize;
            for (vi, contact) in contacts.iter().enumerate() {
                assert!(contact.snow_pack.is_finite() && (0.0..=1.0).contains(&contact.snow_pack));
                assert!(contact.snow_wet.is_finite() && (0.0..=1.0).contains(&contact.snow_wet));
                if left_min_z[vi] < 0.20 {
                    max_pack = max_pack.max(contact.snow_pack);
                    if contact.snow_pack > 0.3 {
                        packed_vertices += 1;
                    }
                }
                if left_min_z[vi] > SNOW_TOP + 0.25 {
                    upper_checked += 1;
                    assert_eq!(
                        contact.snow_pack, 0.0,
                        "frame {}: upper left vertex {vi} snow_pack {}",
                        frame.frame, contact.snow_pack
                    );
                    assert_eq!(
                        contact.snow_wet, 0.0,
                        "frame {}: upper left vertex {vi} snow_wet {}",
                        frame.frame, contact.snow_wet
                    );
                }
            }
            assert!(
                max_pack > 0.3,
                "frame {}: left leg max snow_pack {max_pack} <= 0.3 after lift",
                frame.frame
            );
            assert!(
                packed_vertices >= 15,
                "frame {}: only {packed_vertices} immersed left vertices > 0.3",
                frame.frame
            );
            assert!(upper_checked >= 20);
        }

        let ids36 = check_cling_attachment(
            frame36,
            &left_frames,
            &right_frames,
            &left_tris,
            &right_tris,
        );
        let ids48 = check_cling_attachment(
            frame48,
            &left_frames,
            &right_frames,
            &left_tris,
            &right_tris,
        );
        for id in &ids36 {
            assert!(
                ids48.contains(id),
                "left cling id {id} did not persist from frame 36 to frame 48"
            );
        }
        assert!(ids48.len() >= ids36.len());

        let wade_vertices = particles.len();
        eprintln!(
            "HEAVY_SNOW_WADING_RECEIPT particles={} frames=48 solve_ms_median={:.1} solve_ms_max={:.1} frame_ms_median={:.1} frame_ms_max={:.1} peak_vram_mib={:.1} cling_eval_us_median={:.1} cling36={} cling48={} stable_ids={} powder_peak={}",
            wade_vertices,
            median(&solve_ms),
            solve_ms.iter().copied().fold(0.0_f64, f64::max),
            median(&frame_ms),
            frame_ms.iter().copied().fold(0.0_f64, f64::max),
            peak_vram as f64 / (1024.0 * 1024.0),
            median_eval_us,
            frame36.cling.len(),
            frame48.cling.len(),
            ids36.len(),
            peak_powder
        );

        let frame20 = retained.remove(&20).expect("take frame 20");
        let frame48 = retained.remove(&48).expect("take frame 48");
        drop(retained);
        drop(snow);
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        drop(ctx);
        assert!(
            weak.upgrade().is_none(),
            "GpuContext must be released after dropping snow session"
        );
        (frame20, frame48)
    };

    let blend_path = tmp.path().join("wade.blend");
    build_wade_blend(
        &blend_path,
        &cache_dir,
        &left_frames,
        &right_frames,
        &left_tris,
        &right_tris,
    );
    let expected_targets = vec![
        PersistedContactTarget {
            collider_index: LEFT_COLLIDER,
            object_name: "LeftLeg".into(),
            vertex_offset: 0,
            vertex_count: u32::try_from(left_vertex_count).expect("left vertex count"),
        },
        PersistedContactTarget {
            collider_index: RIGHT_COLLIDER,
            object_name: "RightLeg".into(),
            vertex_offset: 0,
            vertex_count: u32::try_from(right_frames[0].vertices.len())
                .expect("right vertex count"),
        },
    ];
    let worker = locate_cycles_worker();
    if let Some(worker) = &worker {
        eprintln!("heavy wading cycles worker: {}", worker.display());
    } else {
        eprintln!("heavy wading: ba-cycles-worker not found; skipping GPU OPTIX render");
    }

    let mut rendered: Vec<(u32, image::RgbImage)> = Vec::new();
    for (frame_id, frame) in [(20u32, &frame20), (48u32, &frame48)] {
        let mut reopened = NativeEngine::new().expect("fresh NativeEngine");
        reopened.file_open(&blend_path).expect("open wade.blend");
        let persisted = read_persisted_sim_sources(&reopened)
            .expect("read BASIMSRC")
            .expect("reopened .blend must carry BASIMSRC");
        assert_eq!(persisted.snow.len(), 1);
        let src = &persisted.snow[0];
        assert_eq!(src.index, 0);
        assert_eq!(src.fps, 24.0);
        assert_eq!(src.last_frame, 48);
        assert!(src.show_powder_mesh);
        assert_eq!(src.snow_material, "Snow.Look");
        assert_eq!(src.contact_targets, expected_targets);

        update_object_mesh(
            &mut reopened,
            "LeftLeg",
            &left_frames[frame_id as usize].vertices,
            &left_tris,
        );
        update_object_mesh(
            &mut reopened,
            "RightLeg",
            &right_frames[frame_id as usize].vertices,
            &right_tris,
        );
        reopened.flush_deferred().expect("flush leg mesh updates");

        let spec = SnowBindSpec {
            index: 0,
            target_object: "",
            fps: 24.0,
            show_powder_mesh: true,
            mist_density: 0.0,
            mist_cell: 0.0,
            snow_material: "Snow.Look",
            flake_material: "Snow.Look",
            powder_material: "Snow.Look",
            contact_targets: &src.contact_targets,
        };
        apply_snow_frame_to_engine(&mut reopened, &spec, frame, None)
            .unwrap_or_else(|e| panic!("frame {frame_id}: apply snow frame: {e:#}"));

        verify_left_leg_feedback(&reopened, frame_id, &left_min_z);
        assert!(
            reopened.find(Kind::Object, "Snow.0.Surface").is_ok(),
            "frame {frame_id}: Snow.0.Surface missing"
        );
        let cling_obj = reopened
            .find(Kind::Object, "Snow.0.Cling")
            .unwrap_or_else(|e| panic!("frame {frame_id}: Snow.0.Cling missing: {e}"));
        assert!(
            reopened.pointcloud_point_count(cling_obj).unwrap_or(0) > 0,
            "frame {frame_id}: Snow.0.Cling has no points"
        );
        let attrs = reopened
            .pointcloud_attribute_names(cling_obj)
            .expect("cling attributes");
        for expected in [
            "position",
            "velocity",
            "radius",
            "random",
            "snow_pack",
            "snow_wet",
            "snow_state",
        ] {
            assert!(
                attrs.iter().any(|name| name == expected),
                "frame {frame_id}: Snow.0.Cling missing attribute {expected}: {attrs:?}"
            );
        }
        let has_powder = frame.air.iter().any(|a| a.kind == AirKind::Powder as u32);
        if has_powder {
            let powder_obj = reopened
                .find(Kind::Object, "Snow.0.Powder")
                .unwrap_or_else(|e| panic!("frame {frame_id}: Snow.0.Powder missing: {e}"));
            assert!(
                reopened.pointcloud_point_count(powder_obj).unwrap_or(0) > 0,
                "frame {frame_id}: Snow.0.Powder has no points"
            );
        }

        reopened
            .frame_set(frame_id as i32)
            .expect("set playback frame");
        let render_dir = tmp.path().join(format!("render_{frame_id}"));
        fs::create_dir_all(&render_dir).expect("create render dir");
        export_bsg1_and_check_cling(&mut reopened, &render_dir, frame, frame_id);

        if let Some(worker) = &worker {
            let png_name = format!("frame_{frame_id}.png");
            let (img, wall_ms, used_oidn) = render_cycles_frame(worker, &render_dir, &png_name);
            assert_eq!(
                img.dimensions(),
                (320, 180),
                "frame {frame_id}: render dimensions"
            );
            let (mean, stddev, non_black) = luma_stats(&img);
            eprintln!(
                "heavy wading render frame {frame_id}: device=OPTIX oidn={used_oidn} wall_ms={wall_ms:.1} mean_luma={mean:.4} luma_stddev={stddev:.4} non_black={non_black:.3}"
            );
            assert!(
                mean > 0.05,
                "frame {frame_id}: render mean luma {mean:.4} <= 0.05"
            );
            assert!(
                stddev > 0.04,
                "frame {frame_id}: render luma stddev {stddev:.4} <= 0.04"
            );
            assert!(
                non_black > 0.2,
                "frame {frame_id}: non-black fraction {non_black:.3} <= 0.2"
            );
            rendered.push((frame_id, img));
        }
        drop(reopened);
    }
    if worker.is_some() {
        assert_eq!(rendered.len(), 2);
        assert_eq!(rendered[0].0, 20);
        assert_eq!(rendered[1].0, 48);
        let mae = luma_mae(&rendered[0].1, &rendered[1].1);
        eprintln!("heavy wading inter-frame render MAE frame20 vs frame48: {mae:.5}");
        assert!(
            mae > 0.005,
            "inter-frame render MAE {mae:.5} <= 0.005 (no visible wading motion or snow contact)"
        );

        // Optical invariant on the real OPTIX Snow.Look pipeline: heavily
        // compacted, fractured, pendular-moist dry snow (S_w = 0.08) stays
        // bright without gray-goo albedo collapse, while genuinely wet slush
        // (S_w = 0.75) darkens realistically.
        let worker = worker.as_ref().unwrap();
        let mut probe_luma = Vec::new();
        for (tag, state) in [
            ("dry_powder", [0.0f32, 0.0, 0.0, 0.0]),
            ("compacted_dry", [0.75, 0.95, 0.08, 0.0]),
            ("wet_slush", [0.50, 0.20, 0.75, 0.0]),
        ] {
            let mut probe = frame48.clone();
            probe.mesh.surface.fill(state);
            let mut eng = NativeEngine::new().expect("probe engine");
            eng.file_open(&blend_path).expect("open wade.blend");
            let persisted = read_persisted_sim_sources(&eng)
                .expect("read BASIMSRC")
                .expect("BASIMSRC present");
            let spec = SnowBindSpec {
                index: 0,
                target_object: "",
                fps: 24.0,
                show_powder_mesh: true,
                mist_density: 0.0,
                mist_cell: 0.0,
                snow_material: "Snow.Look",
                flake_material: "Snow.Look",
                powder_material: "Snow.Look",
                contact_targets: &persisted.snow[0].contact_targets,
            };
            apply_snow_frame_to_engine(&mut eng, &spec, &probe, None).expect("apply probe");
            eng.frame_set(48).expect("frame 48");
            let pdir = tmp.path().join(format!("optics_{tag}"));
            fs::create_dir_all(&pdir).expect("create probe dir");
            export_bsg1_and_check_cling(&mut eng, &pdir, &probe, 48);
            let (img, _, _) = render_cycles_frame(worker, &pdir, "probe.png");
            probe_luma.push((tag, lower_half_luma(&img)));
        }
        let dry_y = probe_luma[0].1;
        let packed_y = probe_luma[1].1;
        let wet_y = probe_luma[2].1;
        eprintln!(
            "SNOW_OPTICS_PROBE dry_powder={dry_y:.4} compacted_dry={packed_y:.4} (ratio={:.3}) wet_slush={wet_y:.4} (ratio={:.3})",
            packed_y / dry_y,
            wet_y / dry_y
        );
        assert!(
            packed_y >= dry_y * 0.90,
            "compacted dry snow darkened too much: {packed_y:.4} vs dry {dry_y:.4}"
        );
        assert!(
            wet_y <= dry_y * 0.78,
            "wet slush did not darken realistically: {wet_y:.4} vs dry {dry_y:.4}"
        );
    }
}

#[test]
fn vigorous_shake_gradually_sheds_packed_snow() {
    if !gpu_available() {
        eprintln!("skip vigorous_shake_gradually_sheds_packed_snow: no GPU adapter available");
        return;
    }
    let _guard = lock_gpu();
    let ctx = GpuContext::acquire().expect("GPU adapter reported available but acquire failed");
    let weak = Arc::downgrade(&ctx);

    let pose = |f: u32| -> (f32, f32, f32, f32) {
        let ff = f as f32;
        let (x, z) = if ff <= 4.0 {
            (0.0, 0.24 + (0.02 - 0.24) * smoothstep01(ff / 4.0))
        } else if ff <= 7.0 {
            (0.0, 0.02 + (0.34 - 0.02) * cosine_ease((ff - 4.0) / 3.0))
        } else {
            let sign = if f % 2 == 0 { 1.0 } else { -1.0 };
            (0.14 * sign, 0.34)
        };
        (x, z, 0.0, 0.0)
    };
    let (tris, frames) = build_leg_frames(10, 12, 0.46, 0.0, 12, pose);
    let boot_mesh = DeformingMeshData::new(tris, frames);
    assert!(!boot_mesh.is_open(), "shake boot mesh must be closed");

    let snow_top = 0.16_f32;
    let ground_surface = Surface {
        vertices: vec![
            [-0.3, -0.3, 0.0],
            [0.3, -0.3, 0.0],
            [0.3, 0.3, 0.0],
            [-0.3, 0.3, 0.0],
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        holds_snow: true,
    };
    let scene_config = SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.03,
            fps: 24.0,
            min: [-0.38, -0.38, -0.06],
            max: [0.38, 0.38, 1.0],
            materials: vec![SnowMaterial::packed()],
            colliders: vec![
                ground_collider(),
                SnowCollider::new("boot", ColliderShape::DeformingMesh(boot_mesh))
                    .grip(0.65, 260.0),
            ],
            ..Default::default()
        },
        covers: vec![Cover {
            surfaces: vec![ground_surface],
            config: CoverConfig {
                depth_m: snow_top,
                min: [-0.30, -0.30],
                max: [0.30, 0.30],
                undulation: 0.0,
                grain: 0.4,
                material: 0,
                ..Default::default()
            },
        }],
        ..Default::default()
    };
    let mut snow =
        SnowSession::with_context(Arc::clone(&ctx), scene_config).expect("shake snow session");

    let mut before: Option<Vec<SolidVertexContact>> = None;
    let mut after: Option<Vec<SolidVertexContact>> = None;
    for f in 1..=12u32 {
        snow.step()
            .unwrap_or_else(|e| panic!("step frame {f}: {e}"));
        if f == 7 {
            before = Some(
                snow.solver()
                    .vertex_contact(1)
                    .expect("contact feedback after lift"),
            );
        }
        if f == 12 {
            after = Some(
                snow.solver()
                    .vertex_contact(1)
                    .expect("contact feedback after shake"),
            );
        }
    }
    let before = before.expect("frame 7 contacts");
    let after = after.expect("frame 12 contacts");
    assert_eq!(before.len(), after.len());
    assert!(!before.is_empty());
    for contact in before.iter().chain(&after) {
        assert!(contact.snow_pack.is_finite() && (0.0..=1.0).contains(&contact.snow_pack));
        assert!(contact.snow_wet.is_finite() && (0.0..=1.0).contains(&contact.snow_wet));
        assert!(
            contact
                .snow_stain
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
    }
    let max_before = before.iter().map(|c| c.snow_pack).fold(0.0_f32, f32::max);
    let mean_before =
        before.iter().map(|c| f64::from(c.snow_pack)).sum::<f64>() / before.len() as f64;
    let mean_after = after.iter().map(|c| f64::from(c.snow_pack)).sum::<f64>() / after.len() as f64;
    eprintln!(
        "VIGOROUS_SHAKE_RECEIPT max_pack_after_lift={max_before:.4} mean_pack_before={mean_before:.4} mean_pack_after={mean_after:.4} ratio={:.3}",
        mean_after / mean_before.max(1e-12)
    );
    assert!(max_before > 0.2, "max pack after lift {max_before} <= 0.2");
    assert!(
        mean_after < mean_before * 0.9,
        "vigorous shake did not shed packed snow: before={mean_before:.4} after={mean_after:.4}"
    );

    drop(snow);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    drop(ctx);
    assert!(
        weak.upgrade().is_none(),
        "GpuContext must be released after dropping shake session"
    );
}
