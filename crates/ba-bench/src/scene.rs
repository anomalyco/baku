//! Toy scene construction and camera math for `ba-bench`.
//!
//! The toy scene is built natively in-process on `NativeEngine`: `create` /
//! `create_object` for object creation, `mesh_upload` for geometry, `rna_set_*`
//! for transforms and camera/light settings, and `custom_props_op_json` for
//! control properties. No Python and no subprocess.

use ba_commands::NativeEngine;
use ba_core::dom::Kind;
use serde_json::{Value, json};
use std::time::Instant;

fn quoted(name: &str) -> String {
    serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string())
}

/// Add one object of `type_name` (MESH, EMPTY, CAMERA, LIGHT, ARMATURE) under `name`.
pub fn add_object(eng: &mut NativeEngine, type_name: &str, name: &str) -> Result<(), String> {
    let data = match type_name {
        "MESH" => Some(eng.create(Kind::Mesh, name).map_err(|e| e.to_string())?),
        "CAMERA" => Some(eng.create(Kind::Camera, name).map_err(|e| e.to_string())?),
        "LIGHT" => Some(eng.create(Kind::Light, name).map_err(|e| e.to_string())?),
        "ARMATURE" => Some(
            eng.create(Kind::Armature, name)
                .map_err(|e| e.to_string())?,
        ),
        "EMPTY" => None,
        other => return Err(format!("unsupported object type {other:?}")),
    };
    let created = eng.create_object(name, data).map_err(|e| e.to_string())?;
    let created_name = eng
        .value(created)
        .map(|v| v.id_name().to_owned())
        .map_err(|e| e.to_string())?;
    if created_name != name {
        eng.rna_set_str(&format!("objects[{}].name", quoted(&created_name)), name)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Set an object's location, rotation (XYZ euler, radians) and/or scale.
pub fn set_transform(
    eng: &mut NativeEngine,
    name: &str,
    loc: Option<[f32; 3]>,
    rot: Option<[f32; 3]>,
    scale: Option<[f32; 3]>,
) -> Result<(), String> {
    let q = quoted(name);
    if let Some(v) = loc {
        eng.rna_set_f32_array(&format!("objects[{q}].location"), &v)
            .map_err(|e| e.to_string())?;
    }
    if let Some(v) = rot {
        eng.rna_set_f32_array(&format!("objects[{q}].rotation_euler"), &v)
            .map_err(|e| e.to_string())?;
    }
    if let Some(v) = scale {
        eng.rna_set_f32_array(&format!("objects[{q}].scale"), &v)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Set one float custom property through the custom-property op.
pub fn set_custom_prop(
    eng: &mut NativeEngine,
    object: &str,
    prop: &str,
    value: f64,
) -> Result<(), String> {
    eng.custom_props_op_json("apply", object, &json!({prop: value}).to_string())
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Read one float custom property (0.0 when absent).
#[allow(dead_code)]
pub fn get_custom_prop(eng: &mut NativeEngine, object: &str, prop: &str) -> Result<f64, String> {
    let raw = eng
        .custom_props_op_json("inspect", object, "{}")
        .map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    Ok(value
        .get(prop)
        .and_then(|p| p.get("value"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0))
}

/// Number of hero spheres in the toy scene.
pub const TOY_OBJECTS: usize = 24;

#[derive(Debug, Clone)]
pub struct ToyBuild {
    pub object_count: usize,
    pub reset_ms: f64,
    pub build_ms: f64,
    pub per_object_ms: f64,
    pub setup_ms: f64,
    pub notes: Vec<String>,
}

/// Build a small lit scene: a ring of shaded spheres over a ground plane, a
/// camera framed with Rust-computed look-at euler angles, and three point lights.
pub fn build_toy_scene(eng: &mut NativeEngine) -> Result<ToyBuild, String> {
    let mut notes = Vec::new();

    let t = Instant::now();
    eng.file_reset(320, 180, 4, 24).map_err(|e| e.to_string())?;
    let reset_ms = elapsed_ms(t);

    let (verts, faces, sizes) = sphere_geometry(16, 32);
    let (plane_verts, plane_faces, plane_sizes) = plane_geometry(6.0);

    let t = Instant::now();
    for i in 0..TOY_OBJECTS {
        let name = format!("Toy_{i:02}");
        add_object(eng, "MESH", &name)?;
        eng.mesh_upload(&name, &verts, &faces, &sizes, true)
            .map_err(|e| e.to_string())?;
        let angle = (i as f64) * std::f64::consts::TAU / (TOY_OBJECTS as f64);
        let radius = 2.4;
        let z = 0.35 + 0.25 * (i as f64 * 0.9).sin();
        let scale = 0.28 + 0.05 * ((i % 3) as f32);
        set_transform(
            eng,
            &name,
            Some([
                (angle.cos() * radius) as f32,
                (angle.sin() * radius) as f32,
                z as f32,
            ]),
            None,
            Some([scale, scale, scale]),
        )?;
    }
    let build_ms = elapsed_ms(t);
    let per_object_ms = build_ms / TOY_OBJECTS as f64;

    let t = Instant::now();
    add_object(eng, "MESH", "Toy_Ground")?;
    eng.mesh_upload(
        "Toy_Ground",
        &plane_verts,
        &plane_faces,
        &plane_sizes,
        false,
    )
    .map_err(|e| e.to_string())?;
    set_transform(
        eng,
        "Toy_Ground",
        Some([0.0, 0.0, -1.0]),
        None,
        Some([1.0, 1.0, 1.0]),
    )?;

    add_object(eng, "EMPTY", "Controls_Toy")?;
    set_custom_prop(eng, "Controls_Toy", "amount", 0.0)?;
    set_custom_prop(eng, "Controls_Toy", "offset", 0.0)?;

    let camera_pos = [5.8, -5.8, 4.2];
    let euler = look_at_euler(camera_pos, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    add_object(eng, "CAMERA", "Toy_Cam")?;
    eng.rna_set_any_json("scene.camera", &quoted("Toy_Cam"))
        .map_err(|e| e.to_string())?;
    set_transform(
        eng,
        "Toy_Cam",
        Some([
            camera_pos[0] as f32,
            camera_pos[1] as f32,
            camera_pos[2] as f32,
        ]),
        Some(euler),
        None,
    )?;
    if let Err(e) = eng.rna_set_f64("objects[\"Toy_Cam\"].data.lens", 50.0) {
        notes.push(format!("camera lens RNA set skipped: {e}"));
    }

    for (name, pos, energy, radius) in [
        ("Key", [4.5, -3.5, 5.5], 1200.0, 2.0),
        ("Fill", [-4.0, -2.5, 3.0], 500.0, 2.5),
        ("Rim", [0.0, 4.0, 4.5], 800.0, 1.5),
    ] {
        add_object(eng, "LIGHT", name)?;
        set_transform(
            eng,
            name,
            Some([pos[0] as f32, pos[1] as f32, pos[2] as f32]),
            None,
            None,
        )?;
        let path = format!("objects[\"{name}\"].data.energy");
        if let Err(e) = eng.rna_set_f64(&path, energy) {
            notes.push(format!("{name} energy RNA set skipped: {e}"));
        }
        let path = format!("objects[\"{name}\"].data.shadow_soft_size");
        if let Err(e) = eng.rna_set_f64(&path, radius) {
            notes.push(format!("{name} soft size RNA set skipped: {e}"));
        }
    }
    let setup_ms = elapsed_ms(t);

    let t = Instant::now();
    eng.depsgraph_update().map_err(|e| e.to_string())?;
    let eval_ms = elapsed_ms(t);
    notes.push(format!("toy depsgraph build {eval_ms:.2} ms"));

    Ok(ToyBuild {
        object_count: TOY_OBJECTS + 6, // spheres + ground + control + camera + 3 lights
        reset_ms,
        build_ms,
        per_object_ms,
        setup_ms,
        notes,
    })
}

/// Earliest hit point of the camera's centre ray with the toy sphere ring, so the
/// bench can report whether the framing is sane without an image round-trip.
#[cfg(test)]
fn camera_distance_to_origin(pos: [f64; 3]) -> f64 {
    (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt()
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Euler XYZ (radians) for a camera at `position` looking at `target`.
pub fn look_at_euler(position: [f64; 3], target: [f64; 3], up: [f64; 3]) -> [f32; 3] {
    let forward = normalize(sub(target, position));
    let right = normalize(cross(forward, up));
    let true_up = cross(right, forward);
    let back = neg(forward);

    // Rotation matrix whose columns are the camera's local axes in world space.
    let m = [
        [right[0], true_up[0], back[0]],
        [right[1], true_up[1], back[1]],
        [right[2], true_up[2], back[2]],
    ];

    // Blender's default rotation_mode is XYZ (R = Rz * Ry * Rx).
    let sy = -m[2][0];
    let cy = (1.0 - sy * sy).max(0.0).sqrt();
    let (rx, ry, rz) = if cy.abs() > 1e-6 {
        (m[2][1].atan2(m[2][2]), sy.asin(), m[1][0].atan2(m[0][0]))
    } else {
        ((-m[1][2]).atan2(m[1][1]), sy.asin(), 0.0)
    };
    [rx as f32, ry as f32, rz as f32]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn neg(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len <= f64::EPSILON {
        [0.0, 1.0, 0.0]
    } else {
        [a[0] / len, a[1] / len, a[2] / len]
    }
}

/// UV-sphere geometry as flat triangle data for `mesh_upload`.
pub fn sphere_geometry(lat: u32, lon: u32) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let lat = lat.max(3);
    let lon = lon.max(3);
    let mut verts: Vec<f32> = Vec::with_capacity((2 + (lat as usize - 1) * lon as usize) * 3);
    verts.extend_from_slice(&[0.0, 0.0, 1.0]);
    for i in 1..lat {
        let theta = std::f64::consts::PI * (i as f64) / (lat as f64);
        let z = theta.cos();
        let ring = theta.sin();
        for j in 0..lon {
            let phi = std::f64::consts::TAU * (j as f64) / (lon as f64);
            verts.push((ring * phi.cos()) as f32);
            verts.push((ring * phi.sin()) as f32);
            verts.push(z as f32);
        }
    }
    let south = (1 + (lat - 1) * lon) as i32;
    verts.extend_from_slice(&[0.0, 0.0, -1.0]);

    let ring_index = |i: u32, j: u32| -> i32 { 1 + ((i - 1) * lon + (j % lon)) as i32 };
    let mut faces: Vec<i32> = Vec::new();
    let mut sizes: Vec<i32> = Vec::new();

    for j in 0..lon {
        faces.extend_from_slice(&[0, ring_index(1, j), ring_index(1, j + 1)]);
        sizes.push(3);
    }
    for i in 1..lat - 1 {
        for j in 0..lon {
            let a = ring_index(i, j);
            let b = ring_index(i, j + 1);
            let c = ring_index(i + 1, j + 1);
            let d = ring_index(i + 1, j);
            faces.extend_from_slice(&[a, d, c]);
            sizes.push(3);
            faces.extend_from_slice(&[a, c, b]);
            sizes.push(3);
        }
    }
    for j in 0..lon {
        faces.extend_from_slice(&[south, ring_index(lat - 1, j + 1), ring_index(lat - 1, j)]);
        sizes.push(3);
    }

    (verts, faces, sizes)
}

/// Unit ground plane (4 vertices, 2 triangles) scaled at build time.
pub fn plane_geometry(size: f64) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let s = (size / 2.0) as f32;
    let verts = vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0];
    let faces = vec![0, 1, 2, 0, 2, 3];
    let sizes = vec![3, 3];
    (verts, faces, sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_geometry_is_closed_and_indexed() {
        let (verts, faces, sizes) = sphere_geometry(16, 32);
        assert_eq!(verts.len(), (2 + 15 * 32) * 3);
        assert_eq!(sizes.len() * 3, faces.len());
        assert!(sizes.iter().all(|s| *s == 3));
        let vert_count = (verts.len() / 3) as i32;
        assert!(faces.iter().all(|i| *i >= 0 && *i < vert_count));
        // Euler formula: V - E + F = 2 for a closed triangle mesh.
        let f = sizes.len() as i32;
        let e = faces.len() as i32 / 2; // each edge shared by exactly two tris
        assert_eq!(vert_count - e + f, 2);
    }

    #[test]
    fn plane_geometry_has_two_triangles() {
        let (verts, faces, sizes) = plane_geometry(6.0);
        assert_eq!(verts.len(), 12);
        assert_eq!(faces.len(), 6);
        assert_eq!(sizes, vec![3, 3]);
    }

    #[test]
    fn look_at_rotation_round_trips() {
        let pos = [5.0, -5.0, 3.0];
        let e = look_at_euler(pos, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        // Rebuild R = Rz * Ry * Rx and check the camera's -Z axis points at the target.
        let (sx, cx) = (e[0] as f64).sin_cos();
        let (sy, cy) = (e[1] as f64).sin_cos();
        let (sz, cz) = (e[2] as f64).sin_cos();
        let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
        let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
        let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
        let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            let mut out = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            out
        };
        let r = mul(mul(rz, ry), rx);
        let forward = [-r[0][2], -r[1][2], -r[2][2]];
        let expected = normalize(neg(pos));
        for i in 0..3 {
            assert!((forward[i] - expected[i]).abs() < 1e-4);
        }
        assert!((camera_distance_to_origin(pos) - (59.0f64).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn toy_scene_builds_natively_and_round_trips_custom_props() {
        let mut eng = NativeEngine::init_default(false).expect("native engine init");
        let build = build_toy_scene(&mut eng).expect("toy scene build");
        assert_eq!(build.object_count, TOY_OBJECTS + 6);
        assert_eq!(eng.items(Kind::Object).len(), TOY_OBJECTS + 6);
        assert!(
            !build.notes.iter().any(|n| n.contains("skipped")),
            "unexpected skipped RNA writes: {:?}",
            build.notes
        );
        set_custom_prop(&mut eng, "Controls_Toy", "amount", 0.75).expect("set custom prop");
        let got = get_custom_prop(&mut eng, "Controls_Toy", "amount").expect("get custom prop");
        assert!((got - 0.75).abs() < 1e-6);
    }
}
