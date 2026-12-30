use crate::common::{
    arg_f, arg_s, assert_daemon_alive, blood_stdout, bounds_near_inspect, dmat4_near, find_object,
    frame_row, inspect_mesh, inspect_object, json_mat4_row_major, json_num, json_vec3,
    local_trs_dmat4, near, near_rel, rpc_ok, run_blood, run_blood_err, vec3_near,
    world_aabb_dmat4,
};
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};
use std::fs;
use tear_pbt::prelude::*;

fn q6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn mat_col3(matrix: &DMat4, col: usize) -> [f64; 3] {
    let cols = matrix.to_cols_array_2d();
    [cols[col][0], cols[col][1], cols[col][2]]
}

fn max_abs_diff(a: &DMat4, b: &DMat4) -> f64 {
    let ac = a.to_cols_array_2d();
    let bc = b.to_cols_array_2d();
    let mut worst = 0.0f64;
    for (col_a, col_b) in ac.iter().zip(bc.iter()) {
        for (x, y) in col_a.iter().zip(col_b.iter()) {
            worst = worst.max((x - y).abs());
        }
    }
    worst
}

fn euler_xyz_rows(rot: [f64; 3]) -> [[f64; 3]; 3] {
    let (si, ci) = rot[0].sin_cos();
    let (sj, cj) = rot[1].sin_cos();
    let (sh, ch) = rot[2].sin_cos();
    [
        [cj * ch, sj * si * ch - ci * sh, sj * ci * ch + si * sh],
        [cj * sh, sj * si * sh + ci * ch, sj * ci * sh - si * ch],
        [-sj, cj * si, cj * ci],
    ]
}

fn affine_row_major(pos: [f64; 3], rot: [f64; 3], scale: [f64; 3]) -> [f64; 12] {
    let r = euler_xyz_rows(rot);
    [
        r[0][0] * scale[0],
        r[0][1] * scale[1],
        r[0][2] * scale[2],
        pos[0],
        r[1][0] * scale[0],
        r[1][1] * scale[1],
        r[1][2] * scale[2],
        pos[1],
        r[2][0] * scale[0],
        r[2][1] * scale[1],
        r[2][2] * scale[2],
        pos[2],
    ]
}

fn affine_from_mat4(matrix: &DMat4) -> [f64; 12] {
    let cols = matrix.to_cols_array_2d();
    [
        cols[0][0], cols[1][0], cols[2][0], cols[3][0], cols[0][1], cols[1][1], cols[2][1],
        cols[3][1], cols[0][2], cols[1][2], cols[2][2], cols[3][2],
    ]
}

fn quat_xyz(euler: [f64; 3]) -> DQuat {
    DQuat::from_rotation_z(euler[2])
        * DQuat::from_rotation_y(euler[1])
        * DQuat::from_rotation_x(euler[0])
}

fn scale_quat(q: DQuat, factor: f64) -> DQuat {
    DQuat::from_xyzw(q.x * factor, q.y * factor, q.z * factor, q.w * factor)
}

fn tagged_values(out: &str, tag: &str) -> Vec<f64> {
    let prefix = format!("{tag} ");
    out.lines()
        .find_map(|line| line.strip_prefix(prefix.as_str()))
        .unwrap_or_else(|| panic!("missing stdout line '{tag}': {out}"))
        .split_whitespace()
        .map(|token| {
            token
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("bad float '{token}': {e}"))
        })
        .collect()
}

fn assert_basis_orthonormal(prop: &str, what: &str, matrix: &DMat4) {
    let axes = [
        mat_col3(matrix, 0),
        mat_col3(matrix, 1),
        mat_col3(matrix, 2),
    ]
    .map(DVec3::from_array);
    for (i, a) in axes.iter().copied().enumerate() {
        near(prop, &format!("{what} axis {i} length"), a.length(), 1.0, 1e-4);
        for (j, b) in axes.iter().copied().enumerate() {
            if i < j {
                near(prop, &format!("{what} dot({i},{j})"), a.dot(b), 0.0, 1e-3);
            }
        }
    }
    let det = matrix.determinant();
    assert!(
        det > 0.99,
        "{prop}: {what}: expected right-handed det > 0.99, got {det}"
    );
}

fn expected_look_at(eye: [f64; 3], target: [f64; 3]) -> DMat4 {
    let eye_v = DVec3::from_array(eye);
    let dir = (DVec3::from_array(target) - eye_v).normalize();
    let up = if dir.z.abs() > 0.999_99 {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let z_axis = -dir;
    let y_axis = (up - dir * dir.dot(up)).normalize();
    let x_axis = y_axis.cross(z_axis);
    DMat4::from_cols(
        x_axis.extend(0.0),
        y_axis.extend(0.0),
        z_axis.extend(0.0),
        eye_v.extend(1.0),
    )
}

fn check_look_at(prop: &str, what: &str, detail: &Value, eye: [f64; 3], target: [f64; 3]) {
    let m = json_mat4_row_major(prop, &format!("{what}.world_matrix"), &detail["world_matrix"]);
    let expected = expected_look_at(eye, target);
    dmat4_near(prop, &format!("{what} look_at"), &m, &expected, 3e-3);
    let dir = (DVec3::from_array(target) - DVec3::from_array(eye)).normalize();
    let up = if dir.z.abs() > 0.999_99 {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let z_axis = -dir;
    let y_axis = (up - dir * dir.dot(up)).normalize();
    let x_axis = y_axis.cross(z_axis);
    vec3_near(
        prop,
        &format!("{what} +Z column (local -Z faces target)"),
        mat_col3(&m, 2),
        z_axis.to_array(),
        2e-3,
    );
    vec3_near(
        prop,
        &format!("{what} +Y column (projected world up)"),
        mat_col3(&m, 1),
        y_axis.to_array(),
        3e-3,
    );
    vec3_near(
        prop,
        &format!("{what} +X column (right-handed cross)"),
        mat_col3(&m, 0),
        x_axis.to_array(),
        3e-3,
    );
    vec3_near(
        prop,
        &format!("{what} translation column"),
        mat_col3(&m, 3),
        eye,
        2e-3,
    );
    assert_basis_orthonormal(prop, what, &m);
}

// ---------------------------------------------------------------------------
// BSG1 descriptor / BAINST01 independent parser (instances dual-path PBT)
// ---------------------------------------------------------------------------

fn u32_le(bytes: &[u8], offset: usize) -> u32 {
    let end = offset + 4;
    assert!(end <= bytes.len(), "truncated u32 at {offset}");
    u32::from_le_bytes(bytes[offset..end].try_into().expect("four bytes"))
}

fn f32_le(bytes: &[u8], offset: usize) -> f32 {
    let end = offset + 4;
    assert!(end <= bytes.len(), "truncated f32 at {offset}");
    f32::from_le_bytes(bytes[offset..end].try_into().expect("four bytes"))
}

fn parse_bsg1(prop: &str, descriptor: &[u8], arena: &[u8]) -> Vec<Vec<u8>> {
    assert!(
        descriptor.len() >= 128,
        "{prop}: BSG1 descriptor too short: {}",
        descriptor.len()
    );
    assert_eq!(&descriptor[..4], b"BSG1", "{prop}: descriptor magic");
    assert_eq!(
        u16::from_le_bytes(descriptor[4..6].try_into().expect("u16")),
        1,
        "{prop}: descriptor version"
    );
    let count = u32_le(descriptor, 24) as usize;
    assert_eq!(u32_le(descriptor, 28), 64, "{prop}: entry size");
    assert_eq!(
        descriptor.len(),
        128 + count * 64,
        "{prop}: descriptor entry table length"
    );
    let mut slabs = Vec::with_capacity(count);
    let mut offset = 0usize;
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let len = u64::from_le_bytes(row[48..56].try_into().expect("u64")) as usize;
        let end = offset + len;
        assert!(end <= arena.len(), "{prop}: arena truncated at slab {index}");
        slabs.push(arena[offset..end].to_vec());
        let padding = if len == 0 { 64 } else { (64 - (len % 64)) % 64 };
        offset = end + padding;
    }
    assert_eq!(offset, arena.len(), "{prop}: arena total length");
    slabs
}

struct Bainst {
    count: u32,
    transforms: Vec<[f32; 12]>,
}

fn parse_bainst(prop: &str, payload: &[u8]) -> Bainst {
    assert!(
        payload.starts_with(b"BAINST01"),
        "{prop}: missing BAINST01 magic"
    );
    let flags = u32_le(payload, 40);
    let count = u32_le(payload, 44);
    assert_eq!(flags, 0, "{prop}: expected plain BAINST01 flags=0, got {flags}");
    let mut transforms = Vec::with_capacity(count as usize);
    let mut offset = 48usize;
    for _ in 0..count {
        let mut values = [0.0f32; 12];
        for slot in &mut values {
            *slot = f32_le(payload, offset);
            offset += 4;
        }
        transforms.push(values);
    }
    assert_eq!(
        offset,
        payload.len(),
        "{prop}: BAINST01 payload length mismatch"
    );
    Bainst { count, transforms }
}

fn bsg1_instances(sb: &Sandbox, prop: &str) -> Vec<Bainst> {
    let descriptor = fs::read(sb.path("p.bsg")).unwrap_or_else(|e| panic!("{prop}: read p.bsg: {e}"));
    let arena = fs::read(sb.path("p.bin")).unwrap_or_else(|e| panic!("{prop}: read p.bin: {e}"));
    let slabs = parse_bsg1(prop, &descriptor, &arena);
    slabs
        .iter()
        .filter(|slab| slab.starts_with(b"BAINST01"))
        .map(|slab| parse_bainst(prop, slab))
        .collect()
}

struct InstSlotIn {
    pos: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    quat: [f64; 4],
}

fn instances_dual_script() -> String {
    let fields = [
        "x", "y", "z", "rx", "ry", "rz", "sx", "sy", "sz", "qx", "qy", "qz", "qw",
    ];
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for slot in 0..4 {
        for field in fields {
            out.push_str(&format!(
                "    let p{slot}{field} = baku.arg_f32(\"p{slot}{field}\", 0.0)\n"
            ));
        }
    }
    let join = |f: &dyn Fn(usize) -> String| -> String {
        (0..4).map(f).collect::<Vec<_>>().join(", ")
    };
    let positions = join(&|index| format!("p{index}x, p{index}y, p{index}z"));
    let rotations = join(&|index| format!("p{index}rx, p{index}ry, p{index}rz"));
    let scales = join(&|index| format!("p{index}sx, p{index}sy, p{index}sz"));
    let quats = join(&|index| format!("p{index}qx, p{index}qy, p{index}qz, p{index}qw"));
    out.push_str("    let proto = s.box(\"Proto\", 1.0, 1.0, 1.0)?\n");
    out.push_str(&format!(
        "    let _ = proto.instances_trs(\"CloudE\", [{positions}], [{rotations}], [{scales}])?\n"
    ));
    out.push_str(&format!(
        "    let _ = proto.instances_quat(\"CloudQ\", [{positions}], [{quats}], [{scales}])?\n"
    ));
    out.push_str("    baku.scene_export_bsg1(s.handle, c\"p.bsg\", c\"p.bin\", 64u32, 64u32, 4u32)?\n");
    out.push_str("}\n");
    out
}

fn instances_dual_args(slots: &[InstSlotIn; 4]) -> Vec<(String, String)> {
    let mut args = Vec::new();
    for (index, slot) in slots.iter().enumerate() {
        let pairs = [
            ("x", slot.pos[0]),
            ("y", slot.pos[1]),
            ("z", slot.pos[2]),
            ("rx", slot.rot[0]),
            ("ry", slot.rot[1]),
            ("rz", slot.rot[2]),
            ("sx", slot.scale[0]),
            ("sy", slot.scale[1]),
            ("sz", slot.scale[2]),
            ("qx", slot.quat[0]),
            ("qy", slot.quat[1]),
            ("qz", slot.quat[2]),
            ("qw", slot.quat[3]),
        ];
        for (field, value) in pairs {
            args.push(arg_f(&format!("p{index}{field}"), value));
        }
    }
    args
}

fn check_instances_bsg1(sb: &Sandbox, prop: &str, in_slots: &[InstSlotIn; 4], tol: f64) {
    let insts = bsg1_instances(sb, prop);
    assert_eq!(
        insts.len(),
        2,
        "{prop}: expected CloudE and CloudQ BAINST01 slabs, got {}",
        insts.len()
    );
    for inst in &insts {
        assert_eq!(inst.count, 4, "{prop}: instance count");
        for (index, slot) in in_slots.iter().enumerate() {
            let want_euler = affine_row_major(slot.pos, slot.rot, slot.scale);
            let qn = quat_xyz(slot.rot).normalize();
            let qm = DMat4::from_translation(DVec3::from_array(slot.pos))
                * DMat4::from_quat(qn)
                * DMat4::from_scale(DVec3::from_array(slot.scale));
            let want_quat = affine_from_mat4(&qm);
            let got = inst.transforms[index];
            for (slot_index, got_value) in got.iter().enumerate() {
                let got_f = f64::from(*got_value);
                let euler_want = want_euler[slot_index];
                assert!(
                    (got_f - euler_want).abs() <= tol,
                    "{prop}: inst {index} slot {slot_index} vs Euler oracle: got {got_f} want {euler_want}"
                );
                let quat_want = want_quat[slot_index];
                assert!(
                    (got_f - quat_want).abs() <= tol,
                    "{prop}: inst {index} slot {slot_index} vs quat oracle: got {got_f} want {quat_want}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-1: Euler XYZ order and full-circle periodicity
// ---------------------------------------------------------------------------

const EULER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let tri = s.mesh("Tri", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32])?
    let _ = tri.at(x, y, z)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?
}
"#;

fn run_trs_case(
    sb: &Sandbox,
    session: &str,
    script: &str,
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    prop: &str,
) -> (Value, Value) {
    let args = vec![
        arg_f("x", loc[0]),
        arg_f("y", loc[1]),
        arg_f("z", loc[2]),
        arg_f("rx", rot[0]),
        arg_f("ry", rot[1]),
        arg_f("rz", rot[2]),
        arg_f("sx", scale[0]),
        arg_f("sy", scale[1]),
        arg_f("sz", scale[2]),
    ];
    let _ = run_blood(sb, session, script, true, &args, prop);
    let detail = inspect_object(sb, session, "Tri", prop);
    let evaluated = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["Tri"], "frames": [1] }),
        prop,
    );
    (detail, evaluated)
}

fn assert_trs_case(
    prop: &str,
    detail: &Value,
    evaluated: &Value,
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
) -> DMat4 {
    let frames = frame_row(evaluated, 1);
    let objects = &frames["objects"];
    let row = find_object(objects, "Tri");
    let analytic = local_trs_dmat4(loc, rot, scale);
    let detail_m = json_mat4_row_major(prop, "detail.world_matrix", &detail["world_matrix"]);
    dmat4_near(prop, "detail.world_matrix", &detail_m, &analytic, 5e-4);
    let row_m = json_mat4_row_major(prop, "row.matrix_world", &row["matrix_world"]);
    dmat4_near(prop, "row.matrix_world", &row_m, &analytic, 2e-4);
    dmat4_near(prop, "detail vs row matrix_world", &detail_m, &row_m, 2e-4);
    let tr = &detail["transform"];
    vec3_near(
        prop,
        "transform.location",
        json_vec3(&tr["location"]),
        loc,
        1e-3,
    );
    vec3_near(
        prop,
        "transform.rotation_euler",
        json_vec3(&tr["rotation_euler"]),
        rot,
        1e-3,
    );
    let degrees = [
        rot[0].to_degrees(),
        rot[1].to_degrees(),
        rot[2].to_degrees(),
    ];
    vec3_near(
        prop,
        "transform.rotation_degrees",
        json_vec3(&tr["rotation_degrees"]),
        degrees,
        0.05,
    );
    vec3_near(prop, "transform.scale", json_vec3(&tr["scale"]), scale, 1e-3);
    vec3_near(
        prop,
        "row.local_location",
        json_vec3(&row["local_location"]),
        loc,
        1e-3,
    );
    vec3_near(
        prop,
        "row.local_rotation_euler",
        json_vec3(&row["local_rotation_euler"]),
        rot,
        1e-4,
    );
    vec3_near(
        prop,
        "row.local_scale",
        json_vec3(&row["local_scale"]),
        scale,
        1e-4,
    );
    for (axis, want) in loc.iter().copied().enumerate() {
        near(
            prop,
            &format!("detail.world_matrix[{axis}][3]"),
            json_num(&detail["world_matrix"][axis][3]),
            want,
            1e-3,
        );
    }
    detail_m
}

#[test]
fn t06d_s01_euler_xyz_order_full_circle_pbt() {
    let prop = "P-BB-06D-S01-1";
    let sb = Sandbox::new("t06-s01-1").expect("sandbox");
    let session = "s";

    // Deterministic 90-degree axis permutations pin R = Rz * Ry * Rx and row-major layout.
    for (rot, cols) in [
        (
            [FRAC_PI_2, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        ),
        (
            [0.0, FRAC_PI_2, 0.0],
            [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        ),
        (
            [0.0, 0.0, FRAC_PI_2],
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ),
    ] {
        let (detail, evaluated) =
            run_trs_case(&sb, session, EULER_SCRIPT, [0.0; 3], rot, [1.0; 3], prop);
        let m = assert_trs_case(prop, &detail, &evaluated, [0.0; 3], rot, [1.0; 3]);
        for (axis, want) in cols.iter().copied().enumerate() {
            vec3_near(
                prop,
                &format!("90deg rot {rot:?} axis {axis}"),
                mat_col3(&m, axis),
                want,
                5e-4,
            );
        }
    }

    // Explicit order check: Rz * Ry * Rx differs strongly from Rx * Ry * Rz.
    let rot = [0.7, 0.4, 0.9];
    let (detail, evaluated) =
        run_trs_case(&sb, session, EULER_SCRIPT, [0.0; 3], rot, [1.0; 3], prop);
    let m = assert_trs_case(prop, &detail, &evaluated, [0.0; 3], rot, [1.0; 3]);
    let reversed = DMat4::from_rotation_x(rot[0])
        * DMat4::from_rotation_y(rot[1])
        * DMat4::from_rotation_z(rot[2]);
    let delta = max_abs_diff(&m, &reversed);
    assert!(
        delta > 0.05,
        "{prop}: Rz*Ry*Rx and Rx*Ry*Rz should differ substantially for (0.7,0.4,0.9), max diff {delta}"
    );

    // Full circle: 2*pi authored angle wraps the matrix to identity but stays unwrapped in properties.
    let (detail, evaluated) =
        run_trs_case(&sb, session, EULER_SCRIPT, [0.0; 3], [TAU, 0.0, 0.0], [1.0; 3], prop);
    let _ = assert_trs_case(prop, &detail, &evaluated, [0.0; 3], [TAU, 0.0, 0.0], [1.0; 3]);
    let tr = &detail["transform"];
    near(
        prop,
        "TAU rotation_euler[0]",
        json_num(&tr["rotation_euler"][0]),
        TAU,
        1e-3,
    );
    near(
        prop,
        "TAU rotation_degrees[0]",
        json_num(&tr["rotation_degrees"][0]),
        360.0,
        0.05,
    );
    let m_tau = json_mat4_row_major(prop, "TAU world_matrix", &detail["world_matrix"]);
    for (axis, want) in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .iter()
    .copied()
    .enumerate()
    {
        vec3_near(
            prop,
            &format!("TAU identity axis {axis}"),
            mat_col3(&m_tau, axis),
            want,
            1e-4,
        );
    }

    let pi = std::f32::consts::PI;
    bb_property(
        prop,
        8,
        gens::tuple((
            gens::tuple((
                gens::f32_range(-100.0..=100.0),
                gens::f32_range(-100.0..=100.0),
                gens::f32_range(-100.0..=100.0),
            )),
            gens::tuple((
                gens::f32_range(-pi..=pi),
                gens::f32_range(-pi..=pi),
                gens::f32_range(-pi..=pi),
            )),
            gens::tuple((
                gens::f32_range(0.1..=3.0),
                gens::f32_range(0.1..=3.0),
                gens::f32_range(0.1..=3.0),
            )),
        )),
        |_cx, ((lx, ly, lz), (rx, ry, rz), (sx, sy, sz))| {
            let loc = [
                q6(f64::from(lx)),
                q6(f64::from(ly)),
                q6(f64::from(lz)),
            ];
            let rot = [
                q6(f64::from(rx)),
                q6(f64::from(ry)),
                q6(f64::from(rz)),
            ];
            let scale = [
                q6(f64::from(sx)),
                q6(f64::from(sy)),
                q6(f64::from(sz)),
            ];
            let (detail, evaluated) =
                run_trs_case(&sb, session, EULER_SCRIPT, loc, rot, scale, prop);
            let _ = assert_trs_case(prop, &detail, &evaluated, loc, rot, scale);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-2: zero / tiny / large translation precision and r5 rounding
// ---------------------------------------------------------------------------

#[test]
fn t06d_s01_trs_translation_precision() {
    let prop = "P-BB-06D-S01-2";
    let sb = Sandbox::new("t06-s01-2").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Zero", 1.0, 1.0, 1.0)?
    let _ = s.box("Tiny", 1.0, 1.0, 1.0)?.at(0.000001, -0.000002, 0.000003)?
    let _ = s.box("Large", 1.0, 1.0, 1.0)?.at(1000000.0, -500000.0, 250000.0)?.rot(0.25, -0.1, 0.3)?.scale(2.0, 1.0, 0.5)?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], prop);
    let zero = inspect_object(&sb, session, "Zero", prop);
    let tiny = inspect_object(&sb, session, "Tiny", prop);
    let large = inspect_object(&sb, session, "Large", prop);
    let evaluated = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["Zero", "Tiny", "Large"], "frames": [1] }),
        prop,
    );
    let frames = frame_row(&evaluated, 1);
    let objects = &frames["objects"];
    let zero_row = find_object(objects, "Zero");
    let tiny_row = find_object(objects, "Tiny");
    let large_row = find_object(objects, "Large");

    // Exact zero identity: no drift, no negative zero surprise.
    let zero_m = json_mat4_row_major(prop, "Zero detail world_matrix", &zero["world_matrix"]);
    dmat4_near(prop, "Zero identity", &zero_m, &DMat4::IDENTITY, 1e-6);
    for key in ["location", "rotation_euler", "rotation_degrees"] {
        vec3_near(
            prop,
            &format!("Zero transform.{key}"),
            json_vec3(&zero["transform"][key]),
            [0.0; 3],
            1e-6,
        );
    }
    vec3_near(
        prop,
        "Zero transform.scale",
        json_vec3(&zero["transform"]["scale"]),
        [1.0; 3],
        1e-6,
    );
    let zero_row_m = json_mat4_row_major(prop, "Zero row matrix_world", &zero_row["matrix_world"]);
    dmat4_near(prop, "Zero row identity", &zero_row_m, &DMat4::IDENTITY, 1e-6);

    // Tiny translation: evaluated row location fields preserve f32 1e-6 values; matrix_world and detail round to 5 decimals.
    let tiny_loc = [1e-6, -2e-6, 3e-6];
    vec3_near(
        prop,
        "Tiny row local_location",
        json_vec3(&tiny_row["local_location"]),
        tiny_loc,
        1e-9,
    );
    vec3_near(
        prop,
        "Tiny row location",
        json_vec3(&tiny_row["location"]),
        tiny_loc,
        1e-9,
    );
    let tiny_row_m = json_mat4_row_major(prop, "Tiny row matrix_world", &tiny_row["matrix_world"]);
    let tiny_cols = tiny_row_m.to_cols_array_2d();
    for (axis, want) in tiny_loc.iter().copied().enumerate() {
        let want_r5 = (want * 100_000.0).round() / 100_000.0;
        near(
            prop,
            &format!("Tiny row matrix_world[{axis}][3] (r5 rounded)"),
            json_num(&tiny_row["matrix_world"][axis][3]),
            want_r5,
            1e-9,
        );
        near(
            prop,
            &format!("Tiny row matrix column 3 ({axis}) (r5 rounded)"),
            tiny_cols[3][axis],
            want_r5,
            1e-9,
        );
    }
    let tiny_detail_m = json_mat4_row_major(prop, "Tiny detail world_matrix", &tiny["world_matrix"]);
    vec3_near(
        prop,
        "Tiny detail location (r5 rounded)",
        json_vec3(&tiny["transform"]["location"]),
        tiny_loc,
        1e-5,
    );
    vec3_near(
        prop,
        "Tiny row world_bbox.min",
        json_vec3(&tiny_row["world_bbox"]["min"]),
        [-0.5; 3],
        1e-4,
    );
    vec3_near(
        prop,
        "Tiny row world_bbox.max",
        json_vec3(&tiny_row["world_bbox"]["max"]),
        [0.5; 3],
        1e-4,
    );

    // Large translation: full precision survives in evaluated rows and detail round-trips within r5.
    let large_loc = [1_000_000.0, -500_000.0, 250_000.0];
    let large_rot = [0.25, -0.1, 0.3];
    let large_scale = [2.0, 1.0, 0.5];
    let large_analytic = local_trs_dmat4(large_loc, large_rot, large_scale);
    vec3_near(
        prop,
        "Large row local_location",
        json_vec3(&large_row["local_location"]),
        large_loc,
        1e-3,
    );
    vec3_near(
        prop,
        "Large row location",
        json_vec3(&large_row["location"]),
        large_loc,
        1e-3,
    );
    let large_row_m = json_mat4_row_major(prop, "Large row matrix_world", &large_row["matrix_world"]);
    dmat4_near(prop, "Large row matrix_world", &large_row_m, &large_analytic, 1e-3);
    let large_detail_m =
        json_mat4_row_major(prop, "Large detail world_matrix", &large["world_matrix"]);
    dmat4_near(
        prop,
        "Large detail world_matrix",
        &large_detail_m,
        &large_analytic,
        1e-3,
    );
    let (want_min, want_max) = world_aabb_dmat4([-0.5; 3], [0.5; 3], &large_analytic);
    vec3_near(
        prop,
        "Large row world_bbox.min",
        json_vec3(&large_row["world_bbox"]["min"]),
        want_min,
        0.25,
    );
    vec3_near(
        prop,
        "Large row world_bbox.max",
        json_vec3(&large_row["world_bbox"]["max"]),
        want_max,
        0.25,
    );
    vec3_near(
        prop,
        "Large detail world_bbox.min",
        json_vec3(&large["world_bbox"]["min"]),
        want_min,
        0.25,
    );
    vec3_near(
        prop,
        "Large detail world_bbox.max",
        json_vec3(&large["world_bbox"]["max"]),
        want_max,
        0.25,
    );

    // Detail (r5 rounded) and evaluated rows (unrounded) agree within rounding tolerance for all three.
    dmat4_near(prop, "Zero detail vs row", &zero_m, &zero_row_m, 2e-4);
    dmat4_near(prop, "Tiny detail vs row", &tiny_detail_m, &tiny_row_m, 2e-4);
    dmat4_near(prop, "Large detail vs row", &large_detail_m, &large_row_m, 2e-4);

    // scene.inspect detail rows report LOCAL authored TRS and world_bbox with include_bounds.
    let inspect = rpc_ok(
        &sb,
        session,
        "scene.inspect",
        json!({ "detail": true, "name_prefix": "Large", "include_bounds": true }),
        prop,
    );
    let row = find_object(&inspect["objects"], "Large");
    vec3_near(
        prop,
        "scene.inspect Large location (local)",
        json_vec3(&row["location"]),
        large_loc,
        1e-3,
    );
    vec3_near(
        prop,
        "scene.inspect Large rotation_euler (local)",
        json_vec3(&row["rotation_euler"]),
        large_rot,
        1e-3,
    );
    vec3_near(
        prop,
        "scene.inspect Large scale (local)",
        json_vec3(&row["scale"]),
        large_scale,
        1e-3,
    );
    vec3_near(
        prop,
        "scene.inspect Large world_bbox.min",
        json_vec3(&row["world_bbox"]["min"]),
        want_min,
        0.3,
    );
    vec3_near(
        prop,
        "scene.inspect Large world_bbox.max",
        json_vec3(&row["world_bbox"]["max"]),
        want_max,
        0.3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-3: matrix layout cross-surface (detail vs rows vs MeshInfo col-major)
// ---------------------------------------------------------------------------

const MATRIX_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let b = s.box("B", 2.0, 1.0, 0.5)?.at(10.0, 20.0, 30.0)?.rot(0.0, 0.0, 1.5707963)?.scale(2.0, 3.0, 4.0)?
    let _ = s.box("M", 2.0, 1.0, 0.5)?.at(-5.0, 2.0, 1.0)?.rot(0.7, -0.4, 1.1)?.scale(-1.5, 0.5, 2.0)?
    let md = b.read_mesh()?
    let mw = md.info.matrix_world
    let m0 = mw[0]
    let m1 = mw[1]
    let m4 = mw[4]
    let m10 = mw[10]
    let m12 = mw[12]
    let m13 = mw[13]
    let m14 = mw[14]
    let m15 = mw[15]
    say("MW ${m0} ${m1} ${m4} ${m10} ${m12} ${m13} ${m14} ${m15}")
    let p = b.pos()?
    let px = p[0]
    let py = p[1]
    let pz = p[2]
    say("POS ${px} ${py} ${pz}")
    let rt = b.rotation()?
    let rx = rt[0]
    let ry = rt[1]
    let rz = rt[2]
    say("ROT ${rx} ${ry} ${rz}")
    let sc = b.scale_vec()?
    let sx = sc[0]
    let sy = sc[1]
    let sz = sc[2]
    say("SCL ${sx} ${sy} ${sz}")
}
"#;

#[test]
fn t06d_s01_matrix_layout_cross_surface() {
    let prop = "P-BB-06D-S01-3";
    let sb = Sandbox::new("t06-s01-3").expect("sandbox");
    let session = "s";
    let result = run_blood(&sb, session, MATRIX_SCRIPT, true, &[], prop);
    let stdout = blood_stdout(&result);
    let mw = tagged_values(stdout, "MW");
    assert_eq!(mw.len(), 8, "{prop}: MW value count");
    near(prop, "MeshInfo.matrix_world[0] (col0.x)", mw[0], 0.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[1] (col0.y)", mw[1], 2.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[4] (col1.x)", mw[2], -3.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[10] (col2.z)", mw[3], 4.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[12] (tx)", mw[4], 10.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[13] (ty)", mw[5], 20.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[14] (tz)", mw[6], 30.0, 1e-3);
    near(prop, "MeshInfo.matrix_world[15]", mw[7], 1.0, 1e-3);

    let pos = tagged_values(stdout, "POS");
    let rt = tagged_values(stdout, "ROT");
    let sc = tagged_values(stdout, "SCL");
    assert_eq!(pos.len(), 3, "{prop}: POS value count");
    assert_eq!(rt.len(), 3, "{prop}: ROT value count");
    assert_eq!(sc.len(), 3, "{prop}: SCL value count");
    vec3_near(
        prop,
        "Blood Obj.pos",
        [pos[0], pos[1], pos[2]],
        [10.0, 20.0, 30.0],
        1e-3,
    );
    vec3_near(
        prop,
        "Blood Obj.rotation",
        [rt[0], rt[1], rt[2]],
        [0.0, 0.0, FRAC_PI_2],
        1e-3,
    );
    vec3_near(
        prop,
        "Blood Obj.scale_vec",
        [sc[0], sc[1], sc[2]],
        [2.0, 3.0, 4.0],
        1e-3,
    );

    let detail_b = inspect_object(&sb, session, "B", prop);
    near(
        prop,
        "B detail world_matrix[0][3] (tx)",
        json_num(&detail_b["world_matrix"][0][3]),
        10.0,
        2e-3,
    );
    near(
        prop,
        "B detail world_matrix[1][3] (ty)",
        json_num(&detail_b["world_matrix"][1][3]),
        20.0,
        2e-3,
    );
    near(
        prop,
        "B detail world_matrix[2][3] (tz)",
        json_num(&detail_b["world_matrix"][2][3]),
        30.0,
        2e-3,
    );
    near(
        prop,
        "B detail world_matrix[1][0] (row1 col0 = 2)",
        json_num(&detail_b["world_matrix"][1][0]),
        2.0,
        2e-3,
    );
    near(
        prop,
        "B detail world_matrix[0][1] (row0 col1 = -3)",
        json_num(&detail_b["world_matrix"][0][1]),
        -3.0,
        2e-3,
    );
    let b_m = json_mat4_row_major(prop, "B detail world_matrix", &detail_b["world_matrix"]);
    let b_expected = local_trs_dmat4(
        [10.0, 20.0, 30.0],
        [0.0, 0.0, FRAC_PI_2],
        [2.0, 3.0, 4.0],
    );
    dmat4_near(prop, "B detail world_matrix analytic", &b_m, &b_expected, 2e-3);

    let b_inspect = inspect_mesh(&sb, session, "B", prop);
    bounds_near_inspect(
        prop,
        "B mesh.inspect",
        &b_inspect,
        [8.5, 18.0, 29.0],
        [11.5, 22.0, 31.0],
        2e-3,
    );
    near(
        prop,
        "B mesh.inspect signed_volume",
        json_num(&b_inspect["signed_volume"]),
        24.0,
        2e-3,
    );

    let eval = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["B"], "frames": [1], "solver": "BLENDER" }),
        prop,
    );
    let result_row = &eval["results"][0];
    assert_eq!(result_row["object"].as_str(), Some("B"), "{prop}: mesh.evaluate object");
    let positions = result_row["positions"].as_array().expect("positions");
    assert_eq!(positions.len(), 8, "{prop}: B local box vertex count");
    let mut seen = 0u8;
    for value in positions {
        let p = json_vec3(value);
        near(prop, "B local |x|", p[0].abs(), 1.0, 1e-4);
        near(prop, "B local |y|", p[1].abs(), 0.5, 1e-4);
        near(prop, "B local |z|", p[2].abs(), 0.25, 1e-4);
        let mut bit = 0u8;
        if p[0] > 0.0 {
            bit |= 1;
        }
        if p[1] > 0.0 {
            bit |= 2;
        }
        if p[2] > 0.0 {
            bit |= 4;
        }
        seen |= 1u8 << bit;
    }
    assert_eq!(
        seen, 0xFF,
        "{prop}: B local positions must cover all 8 unique box corners; mask {seen:#x}"
    );

    let detail_mir = inspect_object(&sb, session, "M", prop);
    let mir_rot = [0.7, -0.4, 1.1];
    let mir_scale = [-1.5, 0.5, 2.0];
    let mir_expected = local_trs_dmat4([-5.0, 2.0, 1.0], mir_rot, mir_scale);
    let mir_m = json_mat4_row_major(prop, "M detail world_matrix", &detail_mir["world_matrix"]);
    dmat4_near(prop, "M detail world_matrix analytic", &mir_m, &mir_expected, 1e-3);
    let mir_inspect = inspect_mesh(&sb, session, "M", prop);
    let (m_min, m_max) = world_aabb_dmat4([-1.0, -0.5, -0.25], [1.0, 0.5, 0.25], &mir_expected);
    bounds_near_inspect(prop, "M mesh.inspect", &mir_inspect, m_min, m_max, 2e-3);
    near(
        prop,
        "M mesh.inspect signed_volume (positive despite mirror)",
        json_num(&mir_inspect["signed_volume"]),
        1.5,
        3e-3,
    );

    let evaluated = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["M"], "frames": [1] }),
        prop,
    );
    let frames = frame_row(&evaluated, 1);
    let m_row = find_object(&frames["objects"], "M");
    let m_row_m = json_mat4_row_major(prop, "M row matrix_world", &m_row["matrix_world"]);
    dmat4_near(prop, "M row matrix_world analytic", &m_row_m, &mir_expected, 1e-3);
    let m_row_scale = json_vec3(&m_row["scale"]);
    for (axis, want_abs) in [1.5, 0.5, 2.0].iter().copied().enumerate() {
        assert!(
            m_row_scale[axis] < 0.0,
            "{prop}: M row scale[{axis}] should be negative for det<0, got {}",
            m_row_scale[axis]
        );
        near(
            prop,
            &format!("M row |scale[{axis}]|"),
            m_row_scale[axis].abs(),
            want_abs,
            1e-3,
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-4: instances_quat / instances_trs equivalence PBT
// ---------------------------------------------------------------------------

#[test]
fn t06d_s01_instances_quat_euler_equivalence_pbt() {
    let prop = "P-BB-06D-S01-4";
    let sb = Sandbox::new("t06-s01-4").expect("sandbox");
    let session = "s";
    let script = instances_dual_script();

    // Deterministic sanity: 90-degree Z rotation via Euler and xyzw quaternion.
    let sanity_slots = [0usize, 1, 2, 3].map(|index| {
        let euler = [0.0, 0.0, FRAC_PI_2];
        let q = quat_xyz(euler).normalize();
        let q = match index {
            0 => q,
            1 => scale_quat(q, -2.5),
            2 => scale_quat(q, 0.25),
            _ => q,
        };
        InstSlotIn {
            pos: [1.0, 2.0, 3.0],
            rot: euler,
            scale: [1.0, 1.0, 1.0],
            quat: [q.x, q.y, q.z, q.w],
        }
    });
    let sanity_args = instances_dual_args(&sanity_slots);
    let _ = run_blood(&sb, session, &script, true, &sanity_args, prop);
    let sanity_insts = bsg1_instances(&sb, prop);
    assert_eq!(sanity_insts.len(), 2, "{prop}: sanity BAINST01 slab count");
    let expected_3x4 = [
        0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0,
    ];
    for inst in &sanity_insts {
        assert_eq!(inst.count, 4, "{prop}: sanity instance count");
        for t in &inst.transforms {
            for (slot_index, want) in expected_3x4.iter().copied().enumerate() {
                near(
                    prop,
                    &format!("sanity 90deg slot {slot_index}"),
                    f64::from(t[slot_index]),
                    want,
                    1e-4,
                );
            }
        }
    }
    check_instances_bsg1(&sb, prop, &sanity_slots, 1e-4);

    let pi = std::f32::consts::PI;
    let slot_gen = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-pi..=pi),
                gens::f32_range(-pi..=pi),
                gens::f32_range(-pi..=pi),
            )),
            gens::tuple((
                gens::f32_range(0.2..=2.0),
                gens::f32_range(0.2..=2.0),
                gens::f32_range(0.2..=2.0),
            )),
        ))
    };
    bb_property(
        prop,
        8,
        gens::tuple((slot_gen(), slot_gen(), slot_gen(), slot_gen())),
        |_cx, slots| {
            let raw = [slots.0, slots.1, slots.2, slots.3];
            let mut in_slots: [InstSlotIn; 4] = std::array::from_fn(|_| InstSlotIn {
                pos: [0.0; 3],
                rot: [0.0; 3],
                scale: [1.0; 3],
                quat: [0.0, 0.0, 0.0, 1.0],
            });
            for (index, ((px, py, pz), (rx, ry, rz), (sx, sy, sz))) in
                raw.into_iter().enumerate()
            {
                let pos = [q6(f64::from(px)), q6(f64::from(py)), q6(f64::from(pz))];
                let rot = [q6(f64::from(rx)), q6(f64::from(ry)), q6(f64::from(rz))];
                let scale = [q6(f64::from(sx)), q6(f64::from(sy)), q6(f64::from(sz))];
                let q = quat_xyz(rot).normalize();
                let q = match index {
                    0 => q,
                    1 => scale_quat(q, -2.5),
                    2 => scale_quat(q, 0.25),
                    _ => q,
                };
                in_slots[index] = InstSlotIn {
                    pos,
                    rot,
                    scale,
                    quat: [q.x, q.y, q.z, q.w],
                };
            }
            let args = instances_dual_args(&in_slots);
            let _ = run_blood(&sb, session, &script, true, &args, prop);
            check_instances_bsg1(&sb, prop, &in_slots, 1e-3);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-5: look_at camera / light orientation
// ---------------------------------------------------------------------------

const LOOK_AT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.add_camera("CamA", baku.camera(35.0).at(1.0, -2.0, 3.0).look_at(0.0, 0.0, 0.5))?
    let _ = s.add_camera("CamDown", baku.camera(50.0).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0))?
    let lamp = s.light(baku.area(100.0, 1.0).at(-2.0, 1.0, 2.5).look_at(0.0, 0.0, 0.0))?
    let _ = lamp.at(-2.0, 1.0, 2.5)?.look_at(0.0, 0.0, 0.0)?
}
"#;

#[test]
fn t06d_s01_look_at_camera_light_orientation() {
    let prop = "P-BB-06D-S01-5";
    let sb = Sandbox::new("t06-s01-5").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, LOOK_AT_SCRIPT, true, &[], prop);

    let cam_a = inspect_object(&sb, session, "CamA", prop);
    check_look_at(prop, "CamA", &cam_a, [1.0, -2.0, 3.0], [0.0, 0.0, 0.5]);

    let cam_down = inspect_object(&sb, session, "CamDown", prop);
    let down_m = json_mat4_row_major(prop, "CamDown world_matrix", &cam_down["world_matrix"]);
    let down_expected = DMat4::from_translation(DVec3::new(0.0, 0.0, 5.0));
    dmat4_near(prop, "CamDown identity orientation", &down_m, &down_expected, 2e-3);
    vec3_near(prop, "CamDown +Z column", mat_col3(&down_m, 2), [0.0, 0.0, 1.0], 2e-3);
    vec3_near(prop, "CamDown +Y column", mat_col3(&down_m, 1), [0.0, 1.0, 0.0], 2e-3);
    assert_basis_orthonormal(prop, "CamDown", &down_m);

    let light_rows = rpc_ok(
        &sb,
        session,
        "scene.inspect",
        json!({ "detail": true, "type_filter": ["LIGHT"] }),
        prop,
    );
    let light_name = light_rows["objects"]
        .as_array()
        .and_then(|rows| rows.first())
        .and_then(|row| row["name"].as_str())
        .expect("LIGHT row name")
        .to_owned();
    let light_detail = inspect_object(&sb, session, &light_name, prop);
    check_look_at(
        prop,
        "Light",
        &light_detail,
        [-2.0, 1.0, 2.5],
        [0.0, 0.0, 0.0],
    );

    // eye == target fails closed with a clear diagnostic and leaves the scene untouched.
    let bad = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.add_camera("Bad", baku.camera(50.0).at(1.0, 2.0, 3.0).look_at(1.0, 2.0, 3.0))?
}
"#;
    let err = run_blood_err(&sb, session, bad, false, &[], prop);
    assert_eq!(
        err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: eye==target must fail with SCRIPT_ERROR\n{}",
        err.summary()
    );
    let text = err.summary();
    assert!(
        text.contains("no direction to face"),
        "{prop}: diagnostic must mention no direction to face, got:\n{text}"
    );
    let cam_after = inspect_object(&sb, session, "CamA", prop);
    assert_eq!(
        cam_after["name"].as_str(),
        Some("CamA"),
        "{prop}: CamA must survive failed look_at script"
    );
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    assert_eq!(
        overview["counts"]["CAMERA"].as_u64(),
        Some(2),
        "{prop}: failed look_at camera must not be added (CAMERA count)"
    );
    assert_eq!(
        overview["counts"]["LIGHT"].as_u64(),
        Some(1),
        "{prop}: light count after failed script"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-6: transform helpers and gimbal / mirror decomposition
// ---------------------------------------------------------------------------

const HELPERS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = s.box("R", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.rot(0.1, 0.2, 0.0)?.scale(2.0, 1.0, 3.0)?
    let _ = r.rotate_by(0.0, 0.0, 1.5707963)?
    let _ = r.rotate_by(0.0, 0.0, 6.2831853)?
    let u = s.box("U", 1.0, 1.0, 1.0)?.at(4.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.5)?.scale(1.5, 2.0, 0.5)?
    let _ = u.scale_uniform(2.0)?
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(3.0, 0.0, 2.0)?.rot(0.0, 0.0, 0.785398)?.scale(1.0, 1.0, 2.0)?
    let _ = b.place_on_gap(a, 0.25)?
    let t = s.box("T", 1.0, 1.0, 1.0)?
    let sp = s.box("S", 2.0, 2.0, 2.0)?.at(5.0, 7.0, 0.0)?
    let _ = sp.align_to(t, 5u32, baku.AlignMode.Center)?
    let _ = s.box("Mir", 1.0, 1.0, 1.0)?.at(2.0, 3.0, 4.0)?.rot(0.7, -0.4, 1.1)?.scale(-2.0, 0.5, 3.0)?
    let _ = s.box("G", 1.0, 1.0, 1.0)?.rot(0.5, 1.5707963, -0.3)?
}
"#;

#[test]
fn t06d_s01_transform_helpers_decompose_gimbal_mirror() {
    let prop = "P-BB-06D-S01-6";
    let sb = Sandbox::new("t06-s01-6").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, HELPERS_SCRIPT, true, &[], prop);

    // rotate_by accumulates raw local Euler angles; a full turn wraps the matrix, not the angles.
    let r = inspect_object(&sb, session, "R", prop);
    let r_tr = &r["transform"];
    vec3_near(
        prop,
        "R rotation_euler raw accumulated",
        json_vec3(&r_tr["rotation_euler"]),
        [0.1, 0.2, FRAC_PI_2 + TAU],
        1e-3,
    );
    vec3_near(prop, "R location unchanged", json_vec3(&r_tr["location"]), [0.0; 3], 1e-3);
    vec3_near(
        prop,
        "R scale unchanged",
        json_vec3(&r_tr["scale"]),
        [2.0, 1.0, 3.0],
        1e-3,
    );
    let r_m = json_mat4_row_major(prop, "R world_matrix", &r["world_matrix"]);
    let r_expected = local_trs_dmat4([0.0; 3], [0.1, 0.2, FRAC_PI_2], [2.0, 1.0, 3.0]);
    dmat4_near(prop, "R wrapped world_matrix", &r_m, &r_expected, 2e-3);

    // scale_uniform multiplies scale components; determinant grows by factor^3 = 8.
    let u = inspect_object(&sb, session, "U", prop);
    let u_tr = &u["transform"];
    vec3_near(
        prop,
        "U scale after scale_uniform(2)",
        json_vec3(&u_tr["scale"]),
        [3.0, 4.0, 1.0],
        1e-3,
    );
    vec3_near(
        prop,
        "U location unchanged",
        json_vec3(&u_tr["location"]),
        [4.0, 0.0, 0.0],
        1e-3,
    );
    vec3_near(
        prop,
        "U rotation unchanged",
        json_vec3(&u_tr["rotation_euler"]),
        [0.0, 0.0, 0.5],
        1e-3,
    );
    let u_m = json_mat4_row_major(prop, "U world_matrix", &u["world_matrix"]);
    near_rel(prop, "U det grows 8x", u_m.determinant(), 12.0, 0.01, 1e-3);

    // place_on_gap stacks B above A with the requested gap along world Z only.
    let a = inspect_object(&sb, session, "A", prop);
    let b = inspect_object(&sb, session, "B", prop);
    let a_max = json_vec3(&a["world_bbox"]["max"]);
    let b_min = json_vec3(&b["world_bbox"]["min"]);
    let b_max = json_vec3(&b["world_bbox"]["max"]);
    near(prop, "A max.z", a_max[2], 0.5, 1e-3);
    near(
        prop,
        "place_on_gap B.min.z = A.max.z + 0.25",
        b_min[2],
        a_max[2] + 0.25,
        2e-3,
    );
    near(prop, "place_on_gap B x center", 0.5 * (b_min[0] + b_max[0]), 3.0, 2e-3);
    near(prop, "place_on_gap B y center", 0.5 * (b_min[1] + b_max[1]), 0.0, 2e-3);
    near(prop, "place_on_gap B height preserved", b_max[2] - b_min[2], 2.0, 2e-3);
    vec3_near(
        prop,
        "B rotation preserved",
        json_vec3(&b["transform"]["rotation_euler"]),
        [0.0, 0.0, FRAC_PI_4],
        1e-3,
    );
    vec3_near(
        prop,
        "B scale preserved",
        json_vec3(&b["transform"]["scale"]),
        [1.0, 1.0, 2.0],
        1e-3,
    );

    // align_to with axis_mask 5 (X|Z) and Center aligns only X/Z centers.
    let t = inspect_object(&sb, session, "T", prop);
    let sp = inspect_object(&sb, session, "S", prop);
    let t_min = json_vec3(&t["world_bbox"]["min"]);
    let t_max = json_vec3(&t["world_bbox"]["max"]);
    let s_min = json_vec3(&sp["world_bbox"]["min"]);
    let s_max = json_vec3(&sp["world_bbox"]["max"]);
    near(
        prop,
        "align_to S center x == T center x",
        0.5 * (s_min[0] + s_max[0]),
        0.5 * (t_min[0] + t_max[0]),
        2e-3,
    );
    near(
        prop,
        "align_to S center z == T center z",
        0.5 * (s_min[2] + s_max[2]),
        0.5 * (t_min[2] + t_max[2]),
        2e-3,
    );
    near(
        prop,
        "align_to S center y untouched",
        0.5 * (s_min[1] + s_max[1]),
        7.0,
        2e-3,
    );
    vec3_near(
        prop,
        "align_to S rotation unchanged",
        json_vec3(&sp["transform"]["rotation_euler"]),
        [0.0; 3],
        1e-3,
    );
    vec3_near(
        prop,
        "align_to S scale unchanged",
        json_vec3(&sp["transform"]["scale"]),
        [1.0; 3],
        1e-3,
    );

    let evaluated = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["Mir", "G"], "frames": [1] }),
        prop,
    );
    let frames = frame_row(&evaluated, 1);
    let objects = &frames["objects"];
    let mir_row = find_object(objects, "Mir");
    let mir_expected = local_trs_dmat4([2.0, 3.0, 4.0], [0.7, -0.4, 1.1], [-2.0, 0.5, 3.0]);
    let mir_row_m = json_mat4_row_major(prop, "Mir row matrix_world", &mir_row["matrix_world"]);
    dmat4_near(prop, "Mir row matrix_world analytic", &mir_row_m, &mir_expected, 2e-3);
    let mir_scale = json_vec3(&mir_row["scale"]);
    for (axis, want_abs) in [2.0, 0.5, 3.0].iter().copied().enumerate() {
        assert!(
            mir_scale[axis] < 0.0,
            "{prop}: Mir row scale[{axis}] should be negative, got {}",
            mir_scale[axis]
        );
        near(
            prop,
            &format!("Mir row |scale[{axis}]|"),
            mir_scale[axis].abs(),
            want_abs,
            1e-3,
        );
    }
    let mir_recon = local_trs_dmat4(
        json_vec3(&mir_row["location"]),
        json_vec3(&mir_row["rotation_euler"]),
        mir_scale,
    );
    dmat4_near(
        prop,
        "Mir T*R(dec)*S(dec) reconstructs matrix_world",
        &mir_recon,
        &mir_row_m,
        3e-3,
    );

    let g_row = find_object(objects, "G");
    let g_detail = inspect_object(&sb, session, "G", prop);
    let g_expected = local_trs_dmat4([0.0; 3], [0.5, FRAC_PI_2, -0.3], [1.0; 3]);
    let g_detail_m = json_mat4_row_major(prop, "G detail world_matrix", &g_detail["world_matrix"]);
    dmat4_near(prop, "G detail world_matrix analytic", &g_detail_m, &g_expected, 2e-3);
    let g_row_m = json_mat4_row_major(prop, "G row matrix_world", &g_row["matrix_world"]);
    dmat4_near(prop, "G row matrix_world analytic", &g_row_m, &g_expected, 2e-3);
    let g_rot = json_vec3(&g_row["rotation_euler"]);
    near(prop, "G gimbal |ry| ~ pi/2", g_rot[1].abs(), FRAC_PI_2, 1e-3);
    let g_recon = local_trs_dmat4(
        json_vec3(&g_row["location"]),
        g_rot,
        json_vec3(&g_row["scale"]),
    );
    dmat4_near(
        prop,
        "G T*R(dec)*S(dec) reconstructs matrix_world",
        &g_recon,
        &g_row_m,
        3e-3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-7: zero-scale rejection on authoring paths
// ---------------------------------------------------------------------------

const ZERO_SCALE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "zero_x")
    let base = s.box("Base", 1.0, 1.0, 1.0)?.at(1.0, 2.0, 3.0)?.rot(0.2, 0.3, 0.4)?.scale(2.0, 2.0, 2.0)?
    if mode == "zero_x" {
        let _ = base.scale(0.0, 1.0, 1.0)?
    } else if mode == "zero_y" {
        let _ = base.scale(1.0, 0.0, 1.0)?
    } else if mode == "zero_z" {
        let _ = base.scale(1.0, 1.0, 0.0)?
    } else if mode == "neg_xyz" {
        let _ = base.scale(-2.0, -0.5, -3.0)?
    } else if mode == "set_transform_zero" {
        baku.scene_set_transform(s.handle, base.id, [1.0, 2.0, 3.0, 0.2, 0.3, 0.4, 2.0, 0.0, 2.0])?
    } else {
        baku.scene_set_transform(s.handle, base.id, [5.0, -2.0, 1.0, 0.1, 0.2, 0.3, 1.5, 2.0, 0.5])?
    }
}
"#;

#[test]
fn t06d_s01_zero_scale_rejection() {
    let prop = "P-BB-06D-S01-7";
    let sb = Sandbox::new("t06-s01-7").expect("sandbox");
    let session = "s";

    for mode in ["zero_x", "zero_y", "zero_z", "set_transform_zero"] {
        let out = run_blood_err(&sb, session, ZERO_SCALE_SCRIPT, true, &[arg_s("mode", mode)], prop);
        assert_eq!(
            out.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{prop}: {mode}: zero scale must fail closed\n{}",
            out.summary()
        );
        let detail = rpc_ok(&sb, session, "scene.inspect", json!({ "detail": true }), prop);
        if let Some(rows) = detail["objects"].as_array() {
            for row in rows {
                let name = row["name"].as_str().unwrap_or("<unnamed>");
                let scale = json_vec3(&row["scale"]);
                for (axis, value) in scale.iter().copied().enumerate() {
                    assert!(
                        value.is_finite() && value.abs() > 1e-6,
                        "{prop}: {mode}: object '{name}' left with zero/invalid scale[{axis}] = {value}"
                    );
                }
            }
        }
        assert_daemon_alive(&sb, session, prop);
    }

    // Negative scales are accepted, mirror the mesh, and keep positive world signed volume.
    let _ = run_blood(
        &sb,
        session,
        ZERO_SCALE_SCRIPT,
        true,
        &[arg_s("mode", "neg_xyz")],
        prop,
    );
    let neg = inspect_object(&sb, session, "Base", prop);
    vec3_near(
        prop,
        "neg_xyz scale",
        json_vec3(&neg["transform"]["scale"]),
        [-2.0, -0.5, -3.0],
        1e-3,
    );
    let neg_m = json_mat4_row_major(prop, "neg_xyz world_matrix", &neg["world_matrix"]);
    let neg_expected = local_trs_dmat4([1.0, 2.0, 3.0], [0.2, 0.3, 0.4], [-2.0, -0.5, -3.0]);
    dmat4_near(prop, "neg_xyz analytic", &neg_m, &neg_expected, 2e-3);
    let neg_inspect = inspect_mesh(&sb, session, "Base", prop);
    near(
        prop,
        "neg_xyz mesh signed_volume",
        json_num(&neg_inspect["signed_volume"]),
        3.0,
        3e-3,
    );

    // scene_set_transform accepts non-zero scale and updates location/rotation/scale.
    let _ = run_blood(
        &sb,
        session,
        ZERO_SCALE_SCRIPT,
        true,
        &[arg_s("mode", "set_transform_ok")],
        prop,
    );
    let ok = inspect_object(&sb, session, "Base", prop);
    vec3_near(
        prop,
        "set_transform location",
        json_vec3(&ok["transform"]["location"]),
        [5.0, -2.0, 1.0],
        1e-3,
    );
    vec3_near(
        prop,
        "set_transform rotation_euler",
        json_vec3(&ok["transform"]["rotation_euler"]),
        [0.1, 0.2, 0.3],
        1e-3,
    );
    vec3_near(
        prop,
        "set_transform scale",
        json_vec3(&ok["transform"]["scale"]),
        [1.5, 2.0, 0.5],
        1e-3,
    );
    let ok_m = json_mat4_row_major(prop, "set_transform world_matrix", &ok["world_matrix"]);
    let ok_expected = local_trs_dmat4([5.0, -2.0, 1.0], [0.1, 0.2, 0.3], [1.5, 2.0, 0.5]);
    dmat4_near(prop, "set_transform analytic", &ok_m, &ok_expected, 2e-3);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-8: isolated suspected bug - move_by world-space contract
// ---------------------------------------------------------------------------

const MOVE_BY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(10.0, 0.0, 0.0)?.rot(0.0, 0.0, 1.5707963)?.scale(2.0, 1.0, 1.0)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?
    let _ = c.parent(p)?
    let _ = c.move_by(3.0, 0.0, 0.0)?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/object_ops.rs:192 — Obj.move_by documented as world-space translation (bindings/blood/objects.blood:581) adds delta to local location instead"]
fn t06d_s01_move_by_world_space_contract() {
    let prop = "P-BB-06D-S01-8";
    let sb = Sandbox::new("t06-s01-8").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, MOVE_BY_SCRIPT, true, &[], prop);
    let c = inspect_object(&sb, session, "C", prop);
    let c_tr = &c["transform"];
    vec3_near(
        prop,
        "C local rotation preserved",
        json_vec3(&c_tr["rotation_euler"]),
        [0.0; 3],
        1e-3,
    );
    vec3_near(
        prop,
        "C local scale preserved",
        json_vec3(&c_tr["scale"]),
        [1.0; 3],
        1e-3,
    );
    let c_m = json_mat4_row_major(prop, "C world_matrix", &c["world_matrix"]);
    vec3_near(
        prop,
        "move_by documented world translation (13,2,0)",
        mat_col3(&c_m, 3),
        [13.0, 2.0, 0.0],
        2e-3,
    );
    let evaluated = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["C"], "frames": [1] }),
        prop,
    );
    let frames = frame_row(&evaluated, 1);
    let c_row = find_object(&frames["objects"], "C");
    vec3_near(
        prop,
        "C world row location",
        json_vec3(&c_row["location"]),
        [13.0, 2.0, 0.0],
        2e-3,
    );
    vec3_near(
        prop,
        "C world row scale",
        json_vec3(&c_row["scale"]),
        [2.0, 1.0, 1.0],
        1e-3,
    );
    let c_rot = json_vec3(&c_row["rotation_euler"]);
    near(prop, "C world row rotation z", c_rot[2], FRAC_PI_2, 1e-3);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S01-9: isolated suspected mismatch - scene.inspect parented matrix_world
// ---------------------------------------------------------------------------

const PARENT_INSPECT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.5)?.scale(2.0, 1.0, 1.0)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?
    let _ = c.parent(p)?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-core/src/dom/inspect.rs:1082 — scene.inspect detail row only inserts documented matrix_world for CAMERA, omitting it for parented mesh objects"]
fn t06d_s01_scene_inspect_parented_mesh_matrix_world() {
    let prop = "P-BB-06D-S01-9";
    let sb = Sandbox::new("t06-s01-9").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, PARENT_INSPECT_SCRIPT, true, &[], prop);
    let res = rpc_ok(&sb, session, "scene.inspect", json!({ "detail": true }), prop);
    let row = find_object(&res["objects"], "C");
    vec3_near(
        prop,
        "scene.inspect C location is local authored",
        json_vec3(&row["location"]),
        [1.0, 0.0, 0.0],
        1e-4,
    );
    let mw = row.get("matrix_world").unwrap_or_else(|| {
        panic!("{prop}: scene.inspect row for parented mesh C lacks documented matrix_world: {row}")
    });
    let got = json_mat4_row_major(prop, "scene.inspect C matrix_world", mw);
    let expected = local_trs_dmat4([2.0, 0.0, 0.0], [0.0, 0.0, 0.5], [2.0, 1.0, 1.0])
        * local_trs_dmat4([1.0, 0.0, 0.0], [0.0; 3], [1.0; 3]);
    dmat4_near(prop, "scene.inspect C world matrix", &got, &expected, 2e-4);
}
