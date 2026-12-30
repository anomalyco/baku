//! T06 (scene_graph) black-box black-box tests.
//!
//! Covers Blood scene authoring and the scene.inspect / scene.object_inspect /
//! scene.validate / scene.overlaps commands, .blend save+reopen, transforms,
//! hierarchy, constraints, instancing, point clouds and boundary names.
#![cfg(unix)]

use ba_tear_bb::oracles::read_blend;
use ba_tear_bb::{CmdOut, Sandbox, bb_property, require_gpu};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use tear_pbt::prelude::*;

fn arg_f(key: &str, value: f64) -> (String, String) {
    (key.to_owned(), format!("{value:.4}"))
}

fn arg_s(key: &str, value: &str) -> (String, String) {
    (key.to_owned(), value.to_owned())
}

fn run_script(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) {
    let root = sb.work_dir.to_string_lossy().into_owned();
    let mut extra: Vec<&str> = vec!["--root", &root];
    if reset {
        extra.push("--reset");
    }
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let out = sb
        .run_blood_args(session, script, &extra, &refs)
        .expect("spawn ba run");
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    let _ = out.result().expect("ba run result JSON");
}

fn run_script_err(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) -> CmdOut {
    let root = sb.work_dir.to_string_lossy().into_owned();
    let mut extra: Vec<&str> = vec!["--root", &root];
    if reset {
        extra.push("--reset");
    }
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let out = sb
        .run_blood_args(session, script, &extra, &refs)
        .expect("spawn ba run");
    out.assert_err(prop);
    out.assert_no_legacy_error_codes(prop);
    out
}

fn inspect(sb: &Sandbox, session: &str, cmd: &str, params: Value, prop: &str) -> Value {
    let out = sb.ba_json(session, cmd, &params).expect("spawn ba");
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result().expect("command result JSON")
}

fn inspect_err(sb: &Sandbox, session: &str, cmd: &str, params: Value, prop: &str) -> CmdOut {
    let out = sb.ba_json(session, cmd, &params).expect("spawn ba");
    out.assert_err(prop);
    out.assert_no_panic(prop);
    out
}

fn expect_code(out: &CmdOut, code: &str, prop: &str) {
    assert_eq!(
        out.err_code().as_deref(),
        Some(code),
        "{prop}: expected error code {code}\n{}",
        out.summary()
    );
}

fn near(prop: &str, what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        got.is_finite() && (got - want).abs() <= tol,
        "{prop}: {what}: got {got}, want {want} (tolerance {tol})"
    );
}

fn json_num(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

fn json_vec3(value: &Value) -> [f64; 3] {
    let Some(items) = value.as_array() else {
        return [f64::NAN; 3];
    };
    [
        items.first().map_or(f64::NAN, json_num),
        items.get(1).map_or(f64::NAN, json_num),
        items.get(2).map_or(f64::NAN, json_num),
    ]
}

fn local_trs(loc: [f64; 3], rot: [f64; 3], scale: [f64; 3]) -> Mat4 {
    let l = Vec3::from_array(loc.map(|v| v as f32));
    let s = Vec3::from_array(scale.map(|v| v as f32));
    Mat4::from_translation(l)
        * Mat4::from_rotation_z(rot[2] as f32)
        * Mat4::from_rotation_y(rot[1] as f32)
        * Mat4::from_rotation_x(rot[0] as f32)
        * Mat4::from_scale(s)
}

fn matrix_near(prop: &str, what: &str, expected: &Mat4, actual: &Value, tol: f64) {
    let Some(rows) = actual.as_array() else {
        panic!("{prop}: {what}: matrix_world is not an array: {actual}");
    };
    assert_eq!(rows.len(), 4, "{prop}: {what}: matrix row count");
    let cols = expected.to_cols_array_2d();
    for (r, row) in rows.iter().enumerate() {
        let Some(cells) = row.as_array() else {
            panic!("{prop}: {what}: matrix row {r} is not an array");
        };
        assert_eq!(cells.len(), 4, "{prop}: {what}: matrix column count");
        for (c, cell) in cells.iter().enumerate() {
            let want = f64::from(cols[c][r]);
            near(prop, &format!("{what}[{r}][{c}]"), json_num(cell), want, tol);
        }
    }
}

fn vec3_near(prop: &str, what: &str, actual: &Value, expected: [f64; 3], tol: f64) {
    let got = json_vec3(actual);
    for axis in 0..3 {
        near(
            prop,
            &format!("{what}[{axis}]"),
            got[axis],
            expected[axis],
            tol,
        );
    }
}

fn world_aabb(
    local_min: [f64; 3],
    local_max: [f64; 3],
    matrix: &Mat4,
) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for mask in 0..8u8 {
        let corner = Vec3::new(
            if mask & 1 != 0 { local_max[0] } else { local_min[0] } as f32,
            if mask & 2 != 0 { local_max[1] } else { local_min[1] } as f32,
            if mask & 4 != 0 { local_max[2] } else { local_min[2] } as f32,
        );
        let p = matrix.transform_point3(corner);
        for (axis, value) in [p.x, p.y, p.z].into_iter().enumerate() {
            let value = f64::from(value);
            lo[axis] = lo[axis].min(value);
            hi[axis] = hi[axis].max(value);
        }
    }
    (lo, hi)
}

fn parent_forest(overview: &Value) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    let Some(entries) = overview.get("parents").and_then(Value::as_array) else {
        return out;
    };
    for entry in entries {
        let Some(name) = entry.get("name").and_then(Value::as_str) else {
            continue;
        };
        let children = entry
            .get("children")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        out.insert(name.to_owned(), children);
    }
    out
}

fn r4(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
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

// ---------------------------------------------------------------------------
// BSG1 descriptor / arena independent parser
// ---------------------------------------------------------------------------

struct Slab {
    _kind: u16,
    bytes: Vec<u8>,
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    let end = offset + 4;
    assert!(end <= bytes.len(), "P-BB-06-5: truncated u32 at {offset}");
    u32::from_le_bytes(bytes[offset..end].try_into().expect("four bytes"))
}

fn f32_at(bytes: &[u8], offset: usize) -> f32 {
    let end = offset + 4;
    assert!(end <= bytes.len(), "P-BB-06-5: truncated f32 at {offset}");
    f32::from_le_bytes(bytes[offset..end].try_into().expect("four bytes"))
}

fn parse_bsg1(descriptor: &[u8], arena: &[u8]) -> Vec<Slab> {
    assert!(
        descriptor.len() >= 128,
        "P-BB-06-5: BSG1 descriptor too short: {}",
        descriptor.len()
    );
    assert_eq!(&descriptor[..4], b"BSG1", "P-BB-06-5: descriptor magic");
    assert_eq!(
        u16::from_le_bytes(descriptor[4..6].try_into().expect("u16")),
        1,
        "P-BB-06-5: descriptor version"
    );
    let count = u32_at(descriptor, 24) as usize;
    assert_eq!(u32_at(descriptor, 28), 64, "P-BB-06-5: entry size");
    assert_eq!(
        descriptor.len(),
        128 + count * 64,
        "P-BB-06-5: descriptor entry table length"
    );
    let mut slabs = Vec::with_capacity(count);
    let mut offset = 0usize;
    let mut previous_hash = Vec::new();
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let hash = row[..32].to_vec();
        if !previous_hash.is_empty() {
            assert!(
                previous_hash <= hash,
                "P-BB-06-5: BSG1 entries are not sorted by hash"
            );
        }
        previous_hash = hash;
        let kind = u16::from_le_bytes(row[32..34].try_into().expect("u16"));
        let len = u64::from_le_bytes(row[48..56].try_into().expect("u64")) as usize;
        let end = offset + len;
        assert!(end <= arena.len(), "P-BB-06-5: arena truncated at slab {index}");
        slabs.push(Slab {
            _kind: kind,
            bytes: arena[offset..end].to_vec(),
        });
        let padding = if len == 0 { 64 } else { (64 - (len % 64)) % 64 };
        offset = end + padding;
    }
    assert_eq!(offset, arena.len(), "P-BB-06-5: arena total length");
    slabs
}

fn parse_attrs(
    data: &[u8],
    count: u32,
) -> (BTreeMap<String, (u32, Vec<f32>)>, usize) {
    let mut attrs = BTreeMap::new();
    let mut offset = 0usize;
    let attr_count = u32_at(data, offset) as usize;
    offset += 4;
    for _ in 0..attr_count {
        let name_len = u32_at(data, offset) as usize;
        offset += 4;
        let name_bytes = &data[offset..offset + name_len];
        let name = String::from_utf8(name_bytes.to_vec()).expect("P-BB-06-5: attr name utf8");
        offset += name_len;
        let components = u32_at(data, offset);
        offset += 4;
        let values_len = count as usize * components as usize;
        let mut values = Vec::with_capacity(values_len);
        for _ in 0..values_len {
            values.push(f32_at(data, offset));
            offset += 4;
        }
        attrs.insert(name, (components, values));
    }
    (attrs, offset)
}

struct InstPayload {
    count: u32,
    flags: u32,
    transforms: Vec<[f32; 12]>,
    ids: Option<Vec<u32>>,
    colors: Option<Vec<[f32; 4]>>,
    velocities: Option<Vec<[f32; 3]>>,
    attrs: BTreeMap<String, (u32, Vec<f32>)>,
}

fn parse_bainst(payload: &[u8]) -> InstPayload {
    assert!(
        payload.starts_with(b"BAINST01"),
        "P-BB-06-5: missing BAINST01 magic"
    );
    let flags = u32_at(payload, 40);
    let count = u32_at(payload, 44);
    let mut offset = 48usize;
    let mut transforms = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let mut values = [0.0f32; 12];
        for slot in &mut values {
            *slot = f32_at(payload, offset);
            offset += 4;
        }
        transforms.push(values);
    }
    let ids = if flags & 1 != 0 {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(u32_at(payload, offset));
            offset += 4;
        }
        Some(values)
    } else {
        None
    };
    let colors = if flags & 2 != 0 {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut color = [0.0f32; 4];
            for slot in &mut color {
                *slot = f32_at(payload, offset);
                offset += 4;
            }
            values.push(color);
        }
        Some(values)
    } else {
        None
    };
    let velocities = if flags & 4 != 0 {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut velocity = [0.0f32; 3];
            for slot in &mut velocity {
                *slot = f32_at(payload, offset);
                offset += 4;
            }
            values.push(velocity);
        }
        Some(values)
    } else {
        None
    };
    let attrs = if flags & 8 != 0 {
        let (attrs, used) = parse_attrs(&payload[offset..], count);
        offset += used;
        attrs
    } else {
        BTreeMap::new()
    };
    assert_eq!(
        offset,
        payload.len(),
        "P-BB-06-5: BAINST01 payload length mismatch"
    );
    InstPayload {
        count,
        flags,
        transforms,
        ids,
        colors,
        velocities,
        attrs,
    }
}

struct PcPayload {
    count: u32,
    flags: u32,
    points: Vec<[f32; 4]>,
    random: Option<Vec<f32>>,
    velocities: Option<Vec<[f32; 3]>>,
    attrs: BTreeMap<String, (u32, Vec<f32>)>,
}

fn parse_bapcld(payload: &[u8]) -> PcPayload {
    assert!(
        payload.starts_with(b"BAPCLD02"),
        "P-BB-06-5: missing BAPCLD02 magic"
    );
    let flags = u32_at(payload, 40);
    let count = u32_at(payload, 44);
    let mut offset = 48usize;
    let mut points = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let mut point = [0.0f32; 4];
        for slot in &mut point {
            *slot = f32_at(payload, offset);
            offset += 4;
        }
        points.push(point);
    }
    let random = if flags & 2 != 0 {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(f32_at(payload, offset));
            offset += 4;
        }
        Some(values)
    } else {
        None
    };
    let velocities = if flags & 4 != 0 {
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut velocity = [0.0f32; 3];
            for slot in &mut velocity {
                *slot = f32_at(payload, offset);
                offset += 4;
            }
            values.push(velocity);
        }
        Some(values)
    } else {
        None
    };
    let (attrs, used) = parse_attrs(&payload[offset..], count);
    offset += used;
    assert_eq!(
        offset,
        payload.len(),
        "P-BB-06-5: BAPCLD02 payload length mismatch"
    );
    PcPayload {
        count,
        flags,
        points,
        random,
        velocities,
        attrs,
    }
}

fn asset_payloads<'a>(slabs: &'a [Slab], magic: &[u8]) -> Vec<&'a [u8]> {
    slabs
        .iter()
        .filter(|slab| slab.bytes.starts_with(magic))
        .map(|slab| slab.bytes.as_slice())
        .collect()
}

// ---------------------------------------------------------------------------
// Scripts
// ---------------------------------------------------------------------------

fn trs_chain_script(save: Option<&str>) -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for slot in ["a", "b", "c"] {
        for index in 0..9 {
            out.push_str(&format!(
                "    let {slot}{index} = baku.arg_f32(\"{slot}{index}\", 0.0)\n"
            ));
        }
    }
    out.push_str(
        "    let a = s.box(\"A\", 1.0, 1.0, 1.0)?.at(a0, a1, a2)?.rot(a3, a4, a5)?.scale(a6, a7, a8)?\n",
    );
    out.push_str(
        "    let b = s.box(\"B\", 2.0, 1.0, 1.0)?.at(b0, b1, b2)?.rot(b3, b4, b5)?.scale(b6, b7, b8)?\n",
    );
    out.push_str("    let _ = b.parent(a)?\n");
    out.push_str(
        "    let c = s.box(\"C\", 1.0, 2.0, 1.0)?.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?\n",
    );
    out.push_str("    let _ = c.parent(b)?\n");
    if let Some(name) = save {
        out.push_str(&format!("    s.save_blend_current(\"{name}\")?\n"));
    }
    out.push_str("}\n");
    out
}

fn boxes_script() -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for slot in ["a", "b", "c"] {
        for index in 0..6 {
            out.push_str(&format!(
                "    let {slot}{index} = baku.arg_f32(\"{slot}{index}\", 1.0)\n"
            ));
        }
    }
    out.push_str(
        "    let _ = s.box(\"A\", 1.0, 1.0, 1.0)?.at(a0, a1, a2)?.scale(a3, a4, a5)?\n",
    );
    out.push_str(
        "    let _ = s.box(\"B\", 1.0, 1.0, 1.0)?.at(b0, b1, b2)?.scale(b3, b4, b5)?\n",
    );
    out.push_str(
        "    let _ = s.box(\"C\", 1.0, 1.0, 1.0)?.at(c0, c1, c2)?.scale(c3, c4, c5)?\n",
    );
    out.push_str("}\n");
    out
}

fn instances_pbt_script() -> String {
    let fields = [
        "x", "y", "z", "rx", "ry", "rz", "sx", "sy", "sz", "rad", "cr", "cg", "cb", "ca",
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
    let positions = join(&|slot| format!("p{slot}x, p{slot}y, p{slot}z"));
    let rotations = join(&|slot| format!("p{slot}rx, p{slot}ry, p{slot}rz"));
    let scales = join(&|slot| format!("p{slot}sx, p{slot}sy, p{slot}sz"));
    let radii = join(&|slot| format!("p{slot}rad"));
    let colors = join(&|slot| format!("p{slot}cr, p{slot}cg, p{slot}cb, p{slot}ca"));
    out.push_str("    let proto = s.box(\"Proto\", 1.0, 1.0, 1.0)?\n");
    out.push_str(&format!(
        "    let cloud = proto.instances_trs(\"Cloud\", [{positions}], [{rotations}], [{scales}])?\n"
    ));
    out.push_str("    let _ = cloud.instance_ids([7u32, 8u32, 9u32, 10u32])?\n");
    out.push_str(&format!(
        "    let _ = cloud.instance_colors([{colors}])?\n"
    ));
    out.push_str(
        "    let _ = cloud.instance_velocities([0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, -0.1, 0.0, 0.0])?\n",
    );
    out.push_str(&format!(
        "    let dust = s.point_cloud(\"Dust\", [{positions}], [{radii}])?\n"
    ));
    out.push_str("    let _ = dust.point_random([0.25, 0.5, 0.75, 1.0])?\n");
    out.push_str(&format!(
        "    let _ = dust.point_colors([{colors}])?\n"
    ));
    out.push_str(
        "    let _ = dust.point_velocities([0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, -0.1, 0.0, 0.0])?\n",
    );
    out.push_str("    baku.scene_export_bsg1(s.handle, c\"p.bsg\", c\"p.bin\", 64u32, 64u32, 4u32)?\n");
    out.push_str("}\n");
    out
}

fn deep_chain_script() -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for index in 0..8 {
        out.push_str(&format!(
            "    let p{index} = s.box(\"P{index}\", 1.0, 1.0, 1.0)?.at(0.5, 0.0, 0.0)?.rot(0.0, 0.0, 0.1)?\n"
        ));
        if index > 0 {
            let prev = index - 1;
            out.push_str(&format!("    let _ = p{index}.parent(p{prev})?\n"));
        }
    }
    out.push_str("}\n");
    out
}

// ---------------------------------------------------------------------------
// P-BB-06-1: inventory, hierarchy, collection readback and filters
// ---------------------------------------------------------------------------

const INVENTORY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n0 = baku.arg_str("n0", "A")
    let n1 = baku.arg_str("n1", "B")
    let n2 = baku.arg_str("n2", "C")
    let n3 = baku.arg_str("n3", "D")
    let n4 = baku.arg_str("n4", "E")
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let a = s.box(n0, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(paint)?
    let b = s.box(n1, 2.0, 1.0, 1.0)?.at(0.5, 0.0, 0.0)?.rot(0.0, 0.0, 0.3)?
    let _ = b.parent(a)?
    let c = s.box(n2, 1.0, 1.0, 2.0)?.at(0.0, 0.5, 0.0)?
    let _ = c.parent(b)?
    let d = s.box(n3, 1.0, 2.0, 1.0)?.at(1.0, 0.0, 0.0)?.scale(1.5, 0.5, 2.0)?
    let _ = d.parent(a)?
    let e = s.box(n4, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 1.0)?
    let _ = e.parent(d)?
}
"#;

/// P-BB-06-1: scene.inspect overview, detail rows, object_inspect detail,
/// filters, include_bounds and collection hierarchy stay consistent with an
/// independent scene model for generated names and limits.
#[test]
fn p_bb_06_1_inventory_hierarchy_and_filters() {
    let sb = Sandbox::new("t06-p1").expect("sandbox");
    let names_gen = gens::unique_vec(
        gens::string_of(gens::char_range('A'..='Z'), 1..=4),
        5..=5,
    );
    bb_property(
        "P-BB-06-1",
        10,
        gens::tuple((names_gen, gens::u8_range(0..=5))),
        |_cx, (names, limit)| {
            let mut args = Vec::new();
            for (index, name) in names.iter().enumerate() {
                args.push(arg_s(&format!("n{index}"), name));
            }
            run_script(
                &sb,
                "t06",
                INVENTORY_SCRIPT,
                true,
                &args,
                "P-BB-06-1",
            );

            let locals: [([f64; 3], [f64; 3], [f64; 3]); 5] = [
                ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                ([0.5, 0.0, 0.0], [0.0, 0.0, 0.3], [1.0, 1.0, 1.0]),
                ([0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.5, 2.0]),
                ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ];
            let parents: [Option<usize>; 5] = [None, Some(0), Some(1), Some(0), Some(3)];
            let halves: [[f64; 3]; 5] = [
                [0.5, 0.5, 0.5],
                [1.0, 0.5, 0.5],
                [0.5, 0.5, 1.0],
                [0.5, 1.0, 0.5],
                [0.5, 0.5, 0.5],
            ];
            let expected_parents: [Option<&str>; 5] = [
                None,
                Some(names[0].as_str()),
                Some(names[1].as_str()),
                Some(names[0].as_str()),
                Some(names[3].as_str()),
            ];
            let mut worlds = Vec::new();
            let mut expected_boxes = Vec::new();
            for index in 0..5 {
                let (loc, rot, scale) = locals[index];
                let local = local_trs(loc, rot, scale);
                let world = match parents[index] {
                    Some(parent) => worlds[parent] * local,
                    None => local,
                };
                let half = halves[index];
                expected_boxes.push(world_aabb(
                    [-half[0], -half[1], -half[2]],
                    [half[0], half[1], half[2]],
                    &world,
                ));
                worlds.push(world);
            }

            let overview = inspect(&sb, "t06", "scene.inspect", json!({}), "P-BB-06-1");
            prop_assert_eq!(
                overview["objects_total"].as_i64(),
                Some(5),
                "P-BB-06-1: objects_total mismatch: {overview}"
            );
            prop_assert_eq!(
                overview["counts"]["MESH"].as_i64(),
                Some(5),
                "P-BB-06-1: MESH count mismatch: {overview}"
            );
            let root = &overview["collections"][0];
            prop_assert_eq!(
                root["name"].as_str(),
                Some("Scene Collection"),
                "P-BB-06-1: collection root: {root}"
            );
            prop_assert_eq!(root["objects"].as_i64(), Some(5));
            let root_names: Vec<&str> = root["names"]["MESH"]
                .as_array()
                .map(|items| items.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let expected_names: Vec<&str> = names.iter().map(String::as_str).collect();
            prop_assert_eq!(
                &root_names,
                &expected_names,
                "P-BB-06-1: collection MESH names"
            );
            let forest = parent_forest(&overview);
            let mut expected_forest: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (index, parent) in parents.iter().enumerate() {
                if let Some(parent) = parent {
                    expected_forest
                        .entry(names[*parent].clone())
                        .or_default()
                        .push(names[index].clone());
                }
            }
            prop_assert_eq!(
                &forest,
                &expected_forest,
                "P-BB-06-1: overview parent forest"
            );

            let detail_rows = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"detail": true}),
                "P-BB-06-1",
            );
            let rows = detail_rows["objects"].as_array().expect("rows");
            prop_assert_eq!(rows.len(), 5, "P-BB-06-1: detail row count");
            let row_names: Vec<&str> = rows
                .iter()
                .filter_map(|row| row["name"].as_str())
                .collect();
            prop_assert_eq!(&row_names, &expected_names, "P-BB-06-1: row names order");
            for (index, row) in rows.iter().enumerate() {
                prop_assert_eq!(
                    row["type"].as_str(),
                    Some("MESH"),
                    "P-BB-06-1: row type"
                );
                let expected_parent = expected_parents[index]
                    .map_or(Value::Null, |name| json!(name));
                prop_assert_eq!(
                    &row["parent"],
                    &expected_parent,
                    "P-BB-06-1: row parent for {}",
                    names[index]
                );
                prop_assert_eq!(row["hide_render"].as_bool(), Some(false));
                prop_assert_eq!(row["hide_viewport"].as_bool(), Some(false));
                let (loc, _, _) = locals[index];
                prop_assert!(
                    (json_num(&row["location"][0]) - loc[0]).abs() < 1e-3,
                    "P-BB-06-1: row location for {}",
                    names[index]
                );
                let expected_materials: Vec<&str> = if index == 0 { vec!["Paint"] } else { vec![] };
                let got_materials: Vec<&str> = row["materials"]
                    .as_array()
                    .map(|items| items.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                prop_assert_eq!(
                    &got_materials,
                    &expected_materials,
                    "P-BB-06-1: row materials for {}",
                    names[index]
                );
            }

            for index in 0..5 {
                let detail = inspect(
                    &sb,
                    "t06",
                    "scene.object_inspect",
                    json!({"name": names[index]}),
                    "P-BB-06-1",
                );
                prop_assert_eq!(
                    detail["type"].as_str(),
                    Some("MESH"),
                    "P-BB-06-1: detail type for {}",
                    names[index]
                );
                let expected_parent = expected_parents[index]
                    .map_or(Value::Null, |name| json!(name));
                prop_assert_eq!(
                    &detail["parent"],
                    &expected_parent,
                    "P-BB-06-1: detail parent for {}",
                    names[index]
                );
                let (loc, rot, scale) = locals[index];
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&detail["transform"]["location"][axis]) - loc[axis]).abs()
                            < 1e-3,
                        "P-BB-06-1: detail location for {}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&detail["transform"]["rotation_euler"][axis]) - rot[axis]).abs()
                            < 1e-3,
                        "P-BB-06-1: detail rotation for {}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&detail["transform"]["scale"][axis]) - scale[axis]).abs()
                            < 1e-3,
                        "P-BB-06-1: detail scale for {}",
                        names[index]
                    );
                }
                let cols = worlds[index].to_cols_array_2d();
                for r in 0..4 {
                    for c in 0..4 {
                        let got = json_num(&detail["world_matrix"][r][c]);
                        let want = f64::from(cols[c][r]);
                        prop_assert!(
                            (got - want).abs() <= 1e-3,
                            "P-BB-06-1: detail matrix [{r}][{c}] for {}",
                            names[index]
                        );
                    }
                }
                let (lo, hi) = expected_boxes[index];
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&detail["world_bbox"]["min"][axis]) - lo[axis]).abs() < 2e-3,
                        "P-BB-06-1: detail bbox min for {}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&detail["world_bbox"]["max"][axis]) - hi[axis]).abs() < 2e-3,
                        "P-BB-06-1: detail bbox max for {}",
                        names[index]
                    );
                }
                prop_assert_eq!(
                    detail["mesh"]["vertices"].as_u64(),
                    Some(8),
                    "P-BB-06-1: detail mesh vertices for {}",
                    names[index]
                );
                prop_assert_eq!(
                    detail["mesh"]["polygons"].as_u64(),
                    Some(12),
                    "P-BB-06-1: detail mesh polygons for {}",
                    names[index]
                );
                let collections: Vec<&str> = detail["collections"]
                    .as_array()
                    .map(|items| items.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                prop_assert_eq!(
                    &collections,
                    &vec!["Scene Collection"],
                    "P-BB-06-1: detail collections for {}",
                    names[index]
                );
            }

            let prefix = names[0].chars().next().map(|c| c.to_string()).unwrap_or_default();
            let filtered = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"detail": true, "name_prefix": prefix}),
                "P-BB-06-1",
            );
            let filtered_names: Vec<&str> = filtered["objects"]
                .as_array()
                .map(|items| items.iter().filter_map(|row| row["name"].as_str()).collect())
                .unwrap_or_default();
            let expected_filtered: Vec<&str> = expected_names
                .iter()
                .copied()
                .filter(|name| name.starts_with(&prefix))
                .collect();
            prop_assert_eq!(
                &filtered_names,
                &expected_filtered,
                "P-BB-06-1: name_prefix filter for {prefix}"
            );
            prop_assert_eq!(filtered["objects_total"].as_i64(), Some(5));

            let limited = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"detail": true, "limit": limit}),
                "P-BB-06-1",
            );
            let limited_names: Vec<&str> = limited["objects"]
                .as_array()
                .map(|items| items.iter().filter_map(|row| row["name"].as_str()).collect())
                .unwrap_or_default();
            let keep = usize::from(limit).min(5);
            prop_assert_eq!(
                &limited_names,
                &expected_names[..keep],
                "P-BB-06-1: limit {limit} rows"
            );
            prop_assert_eq!(limited["objects_total"].as_i64(), Some(5));

            let meshes = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"type_filter": "light"}),
                "P-BB-06-1",
            );
            prop_assert_eq!(
                meshes["objects"].as_array().map(Vec::len),
                Some(0),
                "P-BB-06-1: unknown type filter rows"
            );
            prop_assert_eq!(meshes["objects_total"].as_i64(), Some(5));

            let bounded = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"include_bounds": true}),
                "P-BB-06-1",
            );
            let bounded_rows = bounded["objects"].as_array().expect("bounded rows");
            prop_assert_eq!(bounded_rows.len(), 5, "P-BB-06-1: include_bounds rows");
            for (index, row) in bounded_rows.iter().enumerate() {
                let (lo, hi) = expected_boxes[index];
                for axis in 0..3 {
                    let got_min = json_num(&row["world_bbox"]["min"][axis]);
                    let got_max = json_num(&row["world_bbox"]["max"][axis]);
                    prop_assert!(
                        (got_min - lo[axis]).abs() < 2e-3 && (got_max - hi[axis]).abs() < 2e-3,
                        "P-BB-06-1: include_bounds bbox for {}: got [{got_min},{got_max}] want [{},{}]",
                        names[index],
                        lo[axis],
                        hi[axis]
                    );
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06-2: world transform / parenting chain algebra
// ---------------------------------------------------------------------------

/// P-BB-06-2: for arbitrary local TRS chains, object_inspect rows and
/// scene.inspect rows agree with an independent glam XYZ-Euler world-matrix
/// and transformed-box oracle.
#[test]
fn p_bb_06_2_world_transform_chain_oracle() {
    let sb = Sandbox::new("t06-p2").expect("sandbox");
    let script = trs_chain_script(None);
    let trs = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
            )),
        ))
    };
    bb_property(
        "P-BB-06-2",
        12,
        gens::tuple((trs(), trs(), trs())),
        |_cx, (sa, sbv, sc)| {
            type TrsTuple = ((f32, f32, f32), (f32, f32, f32), (f32, f32, f32));
            let decode = |slot: &TrsTuple| {
                (
                    [r4(slot.0.0), r4(slot.0.1), r4(slot.0.2)],
                    [r4(slot.1.0), r4(slot.1.1), r4(slot.1.2)],
                    [r4(slot.2.0), r4(slot.2.1), r4(slot.2.2)],
                )
            };
            let a = decode(&sa);
            let b = decode(&sbv);
            let c = decode(&sc);
            let mut args = Vec::new();
            for (prefix, (loc, rot, scale)) in [("a", a), ("b", b), ("c", c)] {
                let values = [
                    loc[0], loc[1], loc[2], rot[0], rot[1], rot[2], scale[0], scale[1], scale[2],
                ];
                for (index, value) in values.into_iter().enumerate() {
                    let key = format!("{prefix}{index}");
                    args.push(arg_f(&key, value));
                }
            }
            run_script(&sb, "t06", &script, true, &args, "P-BB-06-2");

            let wa = local_trs(a.0, a.1, a.2);
            let wb = wa * local_trs(b.0, b.1, b.2);
            let wc = wb * local_trs(c.0, c.1, c.2);
            let worlds = [wa, wb, wc];
            let halves = [
                [0.5, 0.5, 0.5],
                [1.0, 0.5, 0.5],
                [0.5, 1.0, 0.5],
            ];
            let locals = [a, b, c];

            let rows = inspect(
                &sb,
                "t06",
                "scene.object_inspect",
                json!({"objects": ["A", "B", "C"], "frames": [1]}),
                "P-BB-06-2",
            );
            let frame = &rows["frames"][0];
            let objects = frame["objects"].as_array().expect("objects");
            prop_assert_eq!(objects.len(), 3, "P-BB-06-2: evaluated row count");
            let names: Vec<&str> = objects
                .iter()
                .filter_map(|row| row["name"].as_str())
                .collect();
            prop_assert_eq!(&names, &vec!["A", "B", "C"], "P-BB-06-2: row names");
            for (index, row) in objects.iter().enumerate() {
                let cols = worlds[index].to_cols_array_2d();
                for r in 0..4 {
                    for col in 0..4 {
                        let got = json_num(&row["matrix_world"][r][col]);
                        let want = f64::from(cols[col][r]);
                        prop_assert!(
                            (got - want).abs() <= 1e-3,
                            "P-BB-06-2: world matrix[{r}][{col}] for {}: got {got} want {want}",
                            names[index]
                        );
                    }
                }
                let (loc, rot, scale) = locals[index];
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&row["local_location"][axis]) - loc[axis]).abs() < 5e-4,
                        "P-BB-06-2: local location for {} axis {axis}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&row["local_rotation_euler"][axis]) - rot[axis]).abs() < 5e-4,
                        "P-BB-06-2: local rotation for {} axis {axis}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&row["local_scale"][axis]) - scale[axis]).abs() < 5e-4,
                        "P-BB-06-2: local scale for {} axis {axis}",
                        names[index]
                    );
                }
                let half = halves[index];
                let (lo, hi) = world_aabb(
                    [-half[0], -half[1], -half[2]],
                    [half[0], half[1], half[2]],
                    &worlds[index],
                );
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&row["world_bbox"]["min"][axis]) - lo[axis]).abs() < 2e-3,
                        "P-BB-06-2: world_bbox min for {} axis {axis}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&row["world_bbox"]["max"][axis]) - hi[axis]).abs() < 2e-3,
                        "P-BB-06-2: world_bbox max for {} axis {axis}",
                        names[index]
                    );
                }
                let translation = worlds[index].to_cols_array_2d()[3];
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&row["location"][axis]) - f64::from(translation[axis])).abs()
                            < 2e-3,
                        "P-BB-06-2: decomposed location for {} axis {axis}",
                        names[index]
                    );
                }
            }

            let detail_rows = inspect(
                &sb,
                "t06",
                "scene.inspect",
                json!({"detail": true}),
                "P-BB-06-2",
            );
            let sc_rows = detail_rows["objects"].as_array().expect("inspect rows");
            prop_assert_eq!(sc_rows.len(), 3, "P-BB-06-2: inspect row count");
            for (index, row) in sc_rows.iter().enumerate() {
                let (loc, _, scale) = locals[index];
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&row["location"][axis]) - loc[axis]).abs() <= 1e-3,
                        "P-BB-06-2: inspect location for {} axis {axis}",
                        names[index]
                    );
                    prop_assert!(
                        (json_num(&row["scale"][axis]) - scale[axis]).abs() <= 1e-3,
                        "P-BB-06-2: inspect scale for {} axis {axis}",
                        names[index]
                    );
                }
                let expected_parent = match index {
                    0 => Value::Null,
                    1 => json!("A"),
                    _ => json!("B"),
                };
                prop_assert_eq!(
                    &row["parent"],
                    &expected_parent,
                    "P-BB-06-2: inspect parent for {}",
                    names[index]
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06-11 / P-BB-06-2: deep hierarchies, unparent, reparent, delete, cycles
// ---------------------------------------------------------------------------

/// P-BB-06-11 / P-BB-06-2: an 8-deep parent chain evaluates the world matrix
/// oracle; unparent, reparent and delete-parent update descendants as
/// documented; cyclic and self parenting are rejected by rollback.
#[test]
fn p_bb_06_3_deep_hierarchy_unparent_reparent_delete_cycle() {
    let prop = "P-BB-06-11";
    let sb = Sandbox::new("t06-p3").expect("sandbox");
    let script = deep_chain_script();
    run_script(&sb, "t06", &script, true, &[], prop);

    let local = local_trs([0.5, 0.0, 0.0], [0.0, 0.0, 0.1], [1.0, 1.0, 1.0]);
    let mut worlds = Vec::new();
    let mut world = Mat4::IDENTITY;
    for index in 0..8 {
        world = if index == 0 { local } else { world * local };
        worlds.push(world);
    }
    let check_rows = |expected: &[Mat4], present: &[&str]| {
        let rows = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"objects": present, "frames": [1]}),
            prop,
        );
        let objects = rows["frames"][0]["objects"].as_array().expect("objects");
        assert_eq!(objects.len(), expected.len(), "{prop}: row count");
        for (row, want) in objects.iter().zip(expected) {
            matrix_near(
                prop,
                &format!("world of {}", row["name"].as_str().unwrap_or("?")),
                want,
                &row["matrix_world"],
                2e-3,
            );
        }
    };
    check_rows(
        &worlds,
        &["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"],
    );

    // Unparent P3: it and its descendants now hang off its local transform.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("P3")?
    let _ = o.unparent()?
}
"#,
        false,
        &[],
        prop,
    );
    let mut after_unparent = worlds[..3].to_vec();
    let mut root = local;
    for index in 3..8 {
        root = if index == 3 { local } else { root * local };
        after_unparent.push(root);
    }
    check_rows(
        &after_unparent,
        &["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"],
    );

    // Reparent P3 under P1.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let child = s.object("P3")?
    let parent = s.object("P1")?
    let _ = child.parent(parent)?
}
"#,
        false,
        &[],
        prop,
    );
    let mut after_reparent = worlds[..3].to_vec();
    after_reparent.push(worlds[1] * local);
    for index in 4..8 {
        let prev = after_reparent[index - 1];
        after_reparent.push(prev * local);
    }
    check_rows(
        &after_reparent,
        &["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"],
    );

    // Delete P1: P3 survives, becomes unparented in place, and its chain follows.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("P1")?
    o.delete()?
}
"#,
        false,
        &[],
        prop,
    );
    let detail_rows = inspect(
        &sb,
        "t06",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    let names: Vec<&str> = detail_rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert_eq!(
        names,
        vec!["P0", "P2", "P3", "P4", "P5", "P6", "P7"],
        "{prop}: delete parent removes only the parent"
    );
    let p3 = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "P3"}),
        prop,
    );
    assert_eq!(p3["parent"], Value::Null, "{prop}: P3 unparented on delete");
    matrix_near(prop, "P3 after parent delete", &local, &p3["world_matrix"], 2e-3);
    let mut after_delete = vec![worlds[0], local, local];
    for _ in 4..8 {
        let prev = *after_delete.last().unwrap();
        after_delete.push(prev * local);
    }
    check_rows(&after_delete, &["P0", "P2", "P3", "P4", "P5", "P6", "P7"]);
    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    let forest = parent_forest(&overview);
    assert!(!forest.contains_key("P1"), "{prop}: deleted parent in forest");
    assert!(
        forest
            .get("P3")
            .is_some_and(|kids| kids.iter().any(|k| k == "P4")),
        "{prop}: P3 should have P4 child"
    );

    // Cycle and self-parent attempts fail with SCRIPT_ERROR and roll back.
    let cycle_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?
    let c = s.box("C", 1.0, 1.0, 1.0)?
    let _ = b.parent(a)?
    let _ = c.parent(b)?
}
"#;
    run_script(&sb, "t06", cycle_script, true, &[], prop);
    let before = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
    let bad_cycle = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.object("A")?
    let c = s.object("C")?
    let _ = a.parent(c)?
}
"#;
    let out = run_script_err(&sb, "t06", bad_cycle, false, &[], prop);
    expect_code(&out, "SCRIPT_ERROR", prop);
    let after = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
    assert_eq!(before, after, "{prop}: cyclic parent must roll back");
    let bad_self = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.object("A")?
    let _ = a.parent(a)?
}
"#;
    let out = run_script_err(&sb, "t06", bad_self, false, &[], prop);
    expect_code(&out, "SCRIPT_ERROR", prop);
    let after = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
    assert_eq!(before, after, "{prop}: self parent must roll back");
}

// ---------------------------------------------------------------------------
// P-BB-06-3: object_inspect detail schema, animation and scratch frames
// ---------------------------------------------------------------------------

/// P-BB-06-3: object_inspect detail schema, linear keyed animation evaluation,
/// F-curve disclosure, scratch-frame reads that leave the scene frame alone,
/// evaluated rows order, and validation/NOT_FOUND errors.
#[test]
fn p_bb_06_4_detail_schema_animation_fcurves_frames() {
    let prop = "P-BB-06-3";
    let sb = Sandbox::new("t06-p4").expect("sandbox");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let a = s.box("Animated", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(paint)?
    let _ = a.key_loc(0u32, 0.0, 0.0, 0.0)?
    let _ = a.key_loc(10u32, 10.0, 0.0, 0.0)?
    let _ = a.key_rot(0u32, 0.0, 0.0, 0.0)?
    let _ = a.key_rot(10u32, 0.0, 0.0, 1.5707964)?
    let _ = a.interp(1u32, .Linear)?
    let _ = a.interp(2u32, .Linear)?
    let _ = s.box("Zed", 1.0, 1.0, 1.0)?.at(3.0, 0.0, 0.0)?
}
"#;
    run_script(&sb, "t06", script, true, &[], prop);

    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    let frame_current = overview["frame_current"].as_i64().expect("frame_current") as f64;
    let detail = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Animated"}),
        prop,
    );
    for key in [
        "name",
        "type",
        "frame",
        "parent",
        "hide_render",
        "hide_viewport",
        "transform",
        "world_matrix",
        "world_bbox",
        "mesh",
        "modifiers",
        "constraints",
        "materials",
        "custom_props",
        "drivers",
        "fcurves",
        "collections",
    ] {
        assert!(
            detail.get(key).is_some(),
            "{prop}: detail missing required key {key}: {detail}"
        );
    }
    assert_eq!(detail["type"], "MESH", "{prop}: detail type");
    assert_eq!(detail["mesh"]["vertices"], 8, "{prop}: mesh vertices");
    assert_eq!(detail["mesh"]["polygons"], 12, "{prop}: mesh polygons");
    assert_eq!(detail["materials"], json!(["Paint"]), "{prop}: materials");
    assert_eq!(detail["modifiers"], json!([]), "{prop}: modifiers");
    assert_eq!(detail["constraints"], json!([]), "{prop}: constraints");
    assert_eq!(detail["drivers"], json!([]), "{prop}: drivers");
    assert!(
        detail["fcurves"].as_array().is_some_and(|f| f.len() >= 2),
        "{prop}: expected key F-curves: {}",
        detail["fcurves"]
    );
    assert_eq!(detail["collections"], json!(["Scene Collection"]));
    let expected_x = frame_current;
    near(
        prop,
        "default-frame location x",
        json_num(&detail["transform"]["location"][0]),
        expected_x,
        1e-3,
    );
    near(
        prop,
        "default-frame rotation z",
        json_num(&detail["transform"]["rotation_euler"][2]),
        frame_current / 10.0 * std::f64::consts::FRAC_PI_2,
        2e-3,
    );

    let at5 = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Animated", "frame": 5}),
        prop,
    );
    assert_eq!(at5["frame"], 5, "{prop}: requested frame reported");
    near(
        prop,
        "frame 5 location x",
        json_num(&at5["transform"]["location"][0]),
        5.0,
        1e-3,
    );
    near(
        prop,
        "frame 5 rotation z",
        json_num(&at5["transform"]["rotation_euler"][2]),
        std::f64::consts::FRAC_PI_4,
        2e-3,
    );
    near(
        prop,
        "frame 5 world translation x",
        json_num(&at5["world_matrix"][0][3]),
        5.0,
        1e-3,
    );

    let after = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(
        after["frame_current"], overview["frame_current"],
        "{prop}: scratch frame read changed scene frame_current"
    );

    let rows = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"objects": ["Animated", "Zed"], "frames": [5, 2.5]}),
        prop,
    );
    let frames = rows["frames"].as_array().expect("frames");
    assert_eq!(frames.len(), 2, "{prop}: requested frame count");
    assert_eq!(frames[0]["frame"], 5);
    assert_eq!(frames[1]["frame"], 2.5);
    for frame in frames {
        let objs = frame["objects"].as_array().expect("frame objects");
        assert_eq!(
            objs.iter().map(|o| o["name"].as_str()).collect::<Vec<_>>(),
            vec![Some("Animated"), Some("Zed")],
            "{prop}: evaluated rows sorted by name"
        );
        let frame_value = json_num(&frame["frame"]);
        near(
            prop,
            "rows animated x",
            json_num(&objs[0]["location"][0]),
            frame_value,
            1e-3,
        );
        near(
            prop,
            "rows animated rotation z",
            json_num(&objs[0]["rotation_euler"][2]),
            frame_value / 10.0 * std::f64::consts::FRAC_PI_2,
            2e-3,
        );
        near(
            prop,
            "rows zed location x",
            json_num(&objs[1]["location"][0]),
            3.0,
            1e-3,
        );
    }

    let err = inspect_err(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Animated", "objects": ["Animated"]}),
        prop,
    );
    expect_code(&err, "VALIDATION_ERROR", prop);
    let err = inspect_err(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Animated", "frame": 1, "frames": [1]}),
        prop,
    );
    expect_code(&err, "VALIDATION_ERROR", prop);
    let err = inspect_err(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Animated", "frame": 2_000_000}),
        prop,
    );
    expect_code(&err, "VALIDATION_ERROR", prop);
    let err = inspect_err(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Nope"}),
        prop,
    );
    expect_code(&err, "NOT_FOUND", prop);
    let body = err.err_json().expect("error json");
    assert_eq!(
        body["error"]["details"]["object"].as_str(),
        Some("Nope"),
        "{prop}: NOT_FOUND details.object"
    );
    let available: Vec<&str> = body["error"]["details"]["available"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    assert!(
        available.contains(&"Animated") && available.contains(&"Zed"),
        "{prop}: NOT_FOUND available list: {available:?}"
    );
    let err = inspect_err(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"objects": ["Animated", "Ghost"]}),
        prop,
    );
    expect_code(&err, "NOT_FOUND", prop);
}

// ---------------------------------------------------------------------------
// P-BB-06-6: constraints in Blood SDK
// ---------------------------------------------------------------------------

/// P-BB-06-6: TrackTo, CopyTransforms and ChildOf constraints authored through
/// Blood evaluate into world matrices, expose metadata in object_inspect /
/// scene.inspect, clear cleanly, and a parent+constraint loop is reported as a
/// dependency_cycle warning.
#[test]
fn p_bb_06_5_constraints_track_copytransforms_childof_cycles() {
    let prop = "P-BB-06-6";
    let sb = Sandbox::new("t06-p5").expect("sandbox");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = s.box("Target", 1.0, 1.0, 1.0)?.at(3.0, 0.0, 0.0)?
    let a = s.box("Tracker", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
    let _ = a.constraint(.TrackTo, t, 1.0)?
    let a2 = s.box("Tracker2", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
    let _ = a2.track_to(t, 1.0, 5u32, 1u32)?
    let b = s.box("Copier", 1.0, 1.0, 1.0)?.at(5.0, 1.0, 2.0)?.scale(2.0, 1.0, 0.5)?
    let _ = b.constraint(.CopyTransforms, t, 1.0)?
    let c = s.box("ChildFollower", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?
    let _ = c.constraint(.ChildOf, t, 1.0)?
    let z = s.box("ZeroInfluence", 1.0, 1.0, 1.0)?.at(2.0, 2.0, 0.0)?
    let _ = z.constraint(.CopyTransforms, t, 0.0)?
}
"#;
    run_script(&sb, "t06", script, true, &[], prop);

    let track_to = |owner: [f64; 3], target: [f64; 3]| -> Mat4 {
        let mut dir = [
            target[0] - owner[0],
            target[1] - owner[1],
            target[2] - owner[2],
        ];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len > 0.0 {
            dir = [dir[0] / len, dir[1] / len, dir[2] / len];
        }
        let n = [-dir[0], -dir[1], -dir[2]];
        let dot = n[2];
        let proj = [-n[0] * dot, -n[1] * dot, 1.0 - n[2] * dot];
        let plen = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
        let proj = if plen > 0.0 {
            [proj[0] / plen, proj[1] / plen, proj[2] / plen]
        } else {
            [0.0, 1.0, 0.0]
        };
        let right = [
            proj[1] * n[2] - proj[2] * n[1],
            proj[2] * n[0] - proj[0] * n[2],
            proj[0] * n[1] - proj[1] * n[0],
        ];
        let rlen = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt();
        let right = if rlen > 0.0 {
            [right[0] / rlen, right[1] / rlen, right[2] / rlen]
        } else {
            [0.0, -1.0, 0.0]
        };
        let cols = [
            glam::Vec4::new(right[0] as f32, right[1] as f32, right[2] as f32, 0.0),
            glam::Vec4::new(proj[0] as f32, proj[1] as f32, proj[2] as f32, 0.0),
            glam::Vec4::new(n[0] as f32, n[1] as f32, n[2] as f32, 0.0),
            glam::Vec4::new(owner[0] as f32, owner[1] as f32, owner[2] as f32, 1.0),
        ];
        Mat4::from_cols(cols[0], cols[1], cols[2], cols[3])
    };

    let tracker = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Tracker"}),
        prop,
    );
    let tracker2 = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Tracker2"}),
        prop,
    );
    let tracker_world = track_to([0.0, 0.0, 0.0], [3.0, 0.0, 0.0]);
    matrix_near(prop, "Tracker world", &tracker_world, &tracker["world_matrix"], 2e-3);
    matrix_near(prop, "Tracker2 world", &tracker_world, &tracker2["world_matrix"], 2e-3);
    let constraints = tracker["constraints"].as_array().expect("constraints");
    assert_eq!(constraints.len(), 1, "{prop}: tracker constraint count");
    assert_eq!(constraints[0]["type"], "TRACK_TO", "{prop}: tracker type");
    assert_eq!(constraints[0]["target"], "Target", "{prop}: tracker target");
    near(
        prop,
        "tracker influence",
        json_num(&constraints[0]["influence"]),
        1.0,
        1e-6,
    );
    assert_eq!(constraints[0]["mute"], false, "{prop}: tracker mute");

    let copier = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Copier"}),
        prop,
    );
    matrix_near(
        prop,
        "Copier world",
        &local_trs([3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        &copier["world_matrix"],
        2e-3,
    );
    assert_eq!(copier["constraints"][0]["type"], "COPY_TRANSFORMS");
    assert_eq!(copier["constraints"][0]["target"], "Target");
    near(
        prop,
        "copier influence",
        json_num(&copier["constraints"][0]["influence"]),
        1.0,
        1e-6,
    );

    let child_follower = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "ChildFollower"}),
        prop,
    );
    matrix_near(
        prop,
        "ChildFollower initial world",
        &Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        &child_follower["world_matrix"],
        2e-3,
    );
    assert_eq!(child_follower["constraints"][0]["type"], "CHILD_OF");
    assert_eq!(child_follower["constraints"][0]["target"], "Target");

    let zero = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "ZeroInfluence"}),
        prop,
    );
    matrix_near(
        prop,
        "ZeroInfluence world",
        &Mat4::from_translation(Vec3::new(2.0, 2.0, 0.0)),
        &zero["world_matrix"],
        2e-3,
    );
    near(
        prop,
        "zero influence",
        json_num(&zero["constraints"][0]["influence"]),
        0.0,
        1e-6,
    );

    let rows = inspect(
        &sb,
        "t06",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    for (name, kind) in [
        ("Tracker", "TRACK_TO"),
        ("Copier", "COPY_TRANSFORMS"),
        ("ChildFollower", "CHILD_OF"),
    ] {
        let row = rows["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .find(|row| row["name"] == name)
            .unwrap_or_else(|| panic!("{prop}: row {name} missing"));
        assert_eq!(
            row["constraints"][0]["type"], kind,
            "{prop}: row constraint type for {name}"
        );
        assert_eq!(
            row["constraints"][0]["target"], "Target",
            "{prop}: row constraint target for {name}"
        );
    }

    // Move Target: TrackTo rotates toward the new direction, CopyTransforms
    // copies the new world matrix, ChildOf preserves the creation offset, and
    // influence 0 leaves the object alone.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = s.object("Target")?
    let _ = t.at(0.0, 5.0, 0.0)?
}
"#,
        false,
        &[],
        prop,
    );
    let tracker = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Tracker"}),
        prop,
    );
    matrix_near(
        prop,
        "Tracker after target move",
        &track_to([0.0, 0.0, 0.0], [0.0, 5.0, 0.0]),
        &tracker["world_matrix"],
        2e-3,
    );
    let copier = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Copier"}),
        prop,
    );
    matrix_near(
        prop,
        "Copier after target move",
        &Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
        &copier["world_matrix"],
        2e-3,
    );
    let child_follower = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "ChildFollower"}),
        prop,
    );
    matrix_near(
        prop,
        "ChildFollower after target move",
        &Mat4::from_translation(Vec3::new(-2.0, 5.0, 0.0)),
        &child_follower["world_matrix"],
        2e-3,
    );
    let zero = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "ZeroInfluence"}),
        prop,
    );
    matrix_near(
        prop,
        "ZeroInfluence after target move",
        &Mat4::from_translation(Vec3::new(2.0, 2.0, 0.0)),
        &zero["world_matrix"],
        2e-3,
    );

    // Clear constraints restores the local transform.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let b = s.object("Copier")?
    let _ = b.clear_constraints()?
}
"#,
        false,
        &[],
        prop,
    );
    let copier = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Copier"}),
        prop,
    );
    assert_eq!(copier["constraints"], json!([]), "{prop}: cleared constraints");
    let expected_local = local_trs([5.0, 1.0, 2.0], [0.0, 0.0, 0.0], [2.0, 1.0, 0.5]);
    matrix_near(
        prop,
        "Copier restored local",
        &expected_local,
        &copier["world_matrix"],
        2e-3,
    );

    // Parent + constraint loop is reported as a dependency_cycle warning.
    let cycle_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    let _ = b.parent(a)?
    let _ = a.constraint(.CopyTransforms, b, 1.0)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    run_script(&sb, "t06", cycle_script, true, &[], prop);
    let validated = inspect(&sb, "t06", "scene.validate", json!({}), prop);
    assert_eq!(validated["ok"], true, "{prop}: loop is a warning");
    let cycles: Vec<&Value> = validated["issues"]
        .as_array()
        .expect("issues")
        .iter()
        .filter(|issue| issue["code"] == "dependency_cycle")
        .collect();
    assert!(!cycles.is_empty(), "{prop}: missing dependency_cycle issue");
    assert_eq!(cycles[0]["severity"], "warning", "{prop}: cycle severity");
    let message = cycles[0]["message"].as_str().unwrap_or("");
    assert!(
        message.contains("A/TRANSFORM") && message.contains("B/TRANSFORM"),
        "{prop}: cycle message: {message}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06-4: collections, visibility and materials
// ---------------------------------------------------------------------------

/// P-BB-06-4: Blood collection readback (Scene.collection, Collection objects,
/// Scene.collections, find_object, material_slots) agrees with scene.inspect
/// and object_inspect; hide/show controls both visibility flags and the
/// default renderable set used by scene.overlaps.
#[test]
fn p_bb_06_6_collections_visibility_materials_readback() {
    let prop = "P-BB-06-4";
    let sb = Sandbox::new("t06-p6").expect("sandbox");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(paint)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(0.25, 0.0, 0.0)?
    let h = s.box("Hidden", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
    let _ = h.set_hidden(true)?
    let found = s.find_object("A")?
    if found is .Some(f) {
        let slots = f.material_slots()?
        if slots.len() != 1u64 {
            fail baku.BaError { status: baku.BA_ENGINE, said: "material slots count" }
        }
    } else {
        fail baku.BaError { status: baku.BA_ENGINE, said: "find_object missed A" }
    }
    let objs = s.scene_objects()?
    if objs.len() != 3u64 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "scene objects count" }
    }
    let glob = s.objects("*")?
    if glob.len() != 3u64 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "objects pattern count" }
    }
}
"#;
    run_script(&sb, "t06", script, true, &[], prop);

    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(overview["objects_total"], 3, "{prop}: object total");
    let root = &overview["collections"][0];
    assert_eq!(root["name"], "Scene Collection", "{prop}: collection root");
    assert_eq!(root["objects"], 3, "{prop}: collection object count");
    assert_eq!(
        root["names"]["MESH"],
        json!(["A", "B", "Hidden"]),
        "{prop}: collection member names"
    );
    assert_eq!(overview["counts"]["MESH"], 3, "{prop}: MESH count");

    let detail_a = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "A"}),
        prop,
    );
    assert_eq!(detail_a["materials"], json!(["Paint"]), "{prop}: A materials");
    assert_eq!(
        detail_a["collections"],
        json!(["Scene Collection"]),
        "{prop}: A collections"
    );
    let detail_b = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "B"}),
        prop,
    );
    assert_eq!(detail_b["materials"], json!([]), "{prop}: B materials");
    let detail_h = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Hidden"}),
        prop,
    );
    assert_eq!(detail_h["hide_render"], true, "{prop}: hidden hide_render");
    assert_eq!(
        detail_h["hide_viewport"], true,
        "{prop}: hidden hide_viewport"
    );

    let rows = inspect(
        &sb,
        "t06",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    let hidden_row = rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|row| row["name"] == "Hidden")
        .expect("hidden row");
    assert_eq!(hidden_row["hide_render"], true);
    assert_eq!(hidden_row["hide_viewport"], true);
    let a_row = rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|row| row["name"] == "A")
        .expect("A row");
    assert_eq!(a_row["materials"], json!(["Paint"]));

    let overlaps = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({}),
        prop,
    );
    assert_eq!(
        overlaps["objects_checked"], 2,
        "{prop}: hidden object excluded from default overlaps"
    );
    assert_eq!(overlaps["overlap_count"], 1, "{prop}: visible overlap count");
    let pairs = overlaps["pairs"].as_array().expect("pairs");
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0]["a"], "A");
    assert_eq!(pairs[0]["b"], "B");

    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let h = s.object("Hidden")?
    let _ = h.set_hidden(false)?
}
"#,
        false,
        &[],
        prop,
    );
    let shown = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Hidden"}),
        prop,
    );
    assert_eq!(shown["hide_render"], false, "{prop}: shown hide_render");
    assert_eq!(shown["hide_viewport"], false, "{prop}: shown hide_viewport");
    let overlaps = inspect(&sb, "t06", "scene.overlaps", json!({}), prop);
    assert_eq!(
        overlaps["objects_checked"], 3,
        "{prop}: shown object in default overlaps"
    );
    assert_eq!(overlaps["overlap_count"], 3, "{prop}: all pairs overlap");

    // Scene.collection / Scene.collections expose user collections; the embedded
    // scene master collection is not a top-level bpy.data.collections entry.
    let rigid = sb
        .write_file("rigid.blend", include_bytes!("../fixtures/rigid.blend"))
        .expect("write rigid fixture");
    let rigid = rigid.to_string_lossy().into_owned();
    let collection_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let fixture = baku.arg_str("fixture", "")
    let linked = s.link_asset(fixture, "Collection", false)?
    if linked.len() == 0u64 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "linked collection has no objects" }
    }
    let col = s.collection("Collection")?
    let cname = col.name()?
    if cname != "Collection" {
        fail baku.BaError { status: baku.BA_ENGINE, said: "collection name" }
    }
    let direct = col.objects()?
    let all = col.all_objects()?
    if direct.len() == 0u64 || all.len() < direct.len() || all.len() != linked.len() {
        fail baku.BaError { status: baku.BA_ENGINE, said: "collection objects count" }
    }
    let found = s.find_collection("Collection")?
    if found is .Some(c) {
        if c.name()? != "Collection" {
            fail baku.BaError { status: baku.BA_ENGINE, said: "find_collection name" }
        }
    } else {
        fail baku.BaError { status: baku.BA_ENGINE, said: "find_collection missed Collection" }
    }
    let missing = s.find_collection("NoSuchCollection")?
    if missing is .Some(_) {
        fail baku.BaError { status: baku.BA_ENGINE, said: "find_collection found missing" }
    }
    let cols = s.collections()?
    if cols.len() < 1u64 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "collections empty" }
    }
}
"#;
    run_script(
        &sb,
        "t06c",
        collection_script,
        true,
        &[arg_s("fixture", &rigid)],
        prop,
    );
    let linked_overview = inspect(&sb, "t06c", "scene.inspect", json!({}), prop);
    let linked_root = &linked_overview["collections"][0];
    assert_eq!(linked_root["name"], "Scene Collection", "{prop}: linked root");
    let linked_collection = linked_root["children"]
        .as_array()
        .and_then(|children| children.iter().find(|child| child["name"] == "Collection"))
        .expect("linked Collection child in scene.inspect");
    assert!(
        linked_collection["objects"].as_u64().unwrap_or(0) > 0,
        "{prop}: linked Collection direct objects"
    );
    let linked_names: usize = linked_collection["names"]
        .as_object()
        .map(|names| {
            names
                .values()
                .filter_map(Value::as_array)
                .map(Vec::len)
                .sum()
        })
        .unwrap_or(0);
    assert_eq!(
        linked_names as u64,
        linked_collection["objects"].as_u64().unwrap_or(u64::MAX),
        "{prop}: linked Collection names equal object count"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06-11 / P-BB-06-10: primitives, duplicate vs instance, delete
// ---------------------------------------------------------------------------

/// P-BB-06-10 / P-BB-06-11: all Blood primitives create bounded meshes,
/// duplicate copies the datablock while instance shares it (observed through
/// in-place mesh update), hide flags toggle, and deleting a parent unlinks its
/// child in place.
#[test]
fn p_bb_06_7_primitives_duplicate_instance_delete() {
    let prop = "P-BB-06-11";
    let sb = Sandbox::new("t06-p7").expect("sandbox");
    let primitives = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Box", 2.0, 4.0, 6.0)?.at(1.0, 2.0, 3.0)?.mat(paint)?
    let _ = s.plane("Plane", 2.0, 6.0)?.at(0.0, 0.0, 1.0)?
    let _ = s.sphere("Ball", 2.0, 16u32)?.at(5.0, 0.0, 0.0)?
    let _ = s.cylinder("Cyl", 1.0, 2.0, 12u32)?.at(0.0, 5.0, 0.0)?
    let _ = s.cone("Cone", 1.0, 2.0, 12u32)?.at(-5.0, 0.0, 0.0)?
    let _ = s.tube("Tube", 1.0, 0.4, 2.0, 12u32)?.at(0.0, -5.0, 0.0)?
    let _ = s.mesh("Tetra", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?
}
"#;
    run_script(&sb, "t06", primitives, true, &[], prop);

    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(overview["counts"]["MESH"], 7, "{prop}: primitive count");

    let box_detail = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Box"}),
        prop,
    );
    assert_eq!(box_detail["materials"], json!(["Paint"]));
    assert_eq!(box_detail["mesh"]["vertices"], 8);
    assert_eq!(box_detail["mesh"]["polygons"], 12);
    vec3_near(
        prop,
        "Box bbox min",
        &box_detail["world_bbox"]["min"],
        [0.0, 0.0, 0.0],
        1e-3,
    );
    vec3_near(
        prop,
        "Box bbox max",
        &box_detail["world_bbox"]["max"],
        [2.0, 4.0, 6.0],
        1e-3,
    );

    let plane_detail = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Plane"}),
        prop,
    );
    assert_eq!(plane_detail["materials"], json!([]));
    assert_eq!(plane_detail["mesh"]["vertices"], 4);
    assert_eq!(plane_detail["mesh"]["polygons"], 1);
    vec3_near(
        prop,
        "Plane bbox min",
        &plane_detail["world_bbox"]["min"],
        [-1.0, -3.0, 1.0],
        1e-3,
    );
    vec3_near(
        prop,
        "Plane bbox max",
        &plane_detail["world_bbox"]["max"],
        [1.0, 3.0, 1.0],
        1e-3,
    );

    let tetra_detail = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Tetra"}),
        prop,
    );
    assert_eq!(tetra_detail["mesh"]["vertices"], 4);
    assert_eq!(tetra_detail["mesh"]["polygons"], 4);
    vec3_near(
        prop,
        "Tetra bbox min",
        &tetra_detail["world_bbox"]["min"],
        [0.0, 0.0, 0.0],
        1e-3,
    );
    vec3_near(
        prop,
        "Tetra bbox max",
        &tetra_detail["world_bbox"]["max"],
        [1.0, 1.0, 1.0],
        1e-3,
    );

    for (name, center, min_extent, max_extent) in [
        ("Ball", [5.0, 0.0, 0.0], 3.2, 4.05),
        ("Cyl", [0.0, 5.0, 0.0], 1.5, 2.05),
        ("Cone", [-5.0, 0.0, 0.0], 1.5, 2.05),
        ("Tube", [0.0, -5.0, 0.0], 1.5, 2.05),
    ] {
        let detail = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        assert!(
            detail["mesh"]["vertices"].as_u64().is_some_and(|v| v > 0),
            "{prop}: {name} has no vertices"
        );
        assert!(
            detail["mesh"]["polygons"].as_u64().is_some_and(|v| v > 0),
            "{prop}: {name} has no polygons"
        );
        let min = json_vec3(&detail["world_bbox"]["min"]);
        let max = json_vec3(&detail["world_bbox"]["max"]);
        for axis in 0..3 {
            let extent = max[axis] - min[axis];
            assert!(
                (min_extent..=max_extent).contains(&extent),
                "{prop}: {name} axis {axis} extent {extent} outside [{min_extent},{max_extent}]"
            );
            let mid = 0.5 * (min[axis] + max[axis]);
            assert!(
                (mid - center[axis]).abs() < 0.35,
                "{prop}: {name} axis {axis} center {mid} far from {}",
                center[axis]
            );
        }
    }

    let lifecycle = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let o = s.box("Orig", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.5)?.scale(2.0, 1.0, 1.0)?.mat(paint)?
    let _ = o.duplicate("Deep")?
    let _ = o.instance("Linked")?
    let p = s.box("Parent", 1.0, 1.0, 1.0)?.at(0.0, 2.0, 0.0)?
    let c = s.box("Child", 1.0, 1.0, 1.0)?.at(0.0, 1.0, 0.0)?
    let _ = c.parent(p)?
    let h = s.box("Hidden", 1.0, 1.0, 1.0)?
    let _ = h.set_hidden(true)?
}
"#;
    run_script(&sb, "t06", lifecycle, true, &[], prop);

    let orig = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Orig"}),
        prop,
    );
    let deep = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Deep"}),
        prop,
    );
    let linked = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Linked"}),
        prop,
    );
    let expected_world = local_trs([1.0, 0.0, 0.0], [0.0, 0.0, 0.5], [2.0, 1.0, 1.0]);
    for (name, detail) in [("Orig", &orig), ("Deep", &deep), ("Linked", &linked)] {
        matrix_near(prop, name, &expected_world, &detail["world_matrix"], 2e-3);
        assert_eq!(detail["mesh"]["vertices"], 8, "{prop}: {name} verts");
        assert_eq!(detail["mesh"]["polygons"], 12, "{prop}: {name} polys");
        assert_eq!(detail["materials"], json!(["Paint"]), "{prop}: {name} material");
    }
    let child = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Child"}),
        prop,
    );
    assert_eq!(child["parent"], "Parent", "{prop}: child parent");
    matrix_near(
        prop,
        "Child world",
        &Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        &child["world_matrix"],
        2e-3,
    );
    let hidden = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Hidden"}),
        prop,
    );
    assert_eq!(hidden["hide_render"], true, "{prop}: hidden render flag");
    assert_eq!(hidden["hide_viewport"], true, "{prop}: hidden viewport flag");

    let update = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("Orig")?
    let _ = o.update_mesh([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?
}
"#;
    run_script(&sb, "t06", update, false, &[], prop);
    let counts = |name: &str| {
        let detail = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        (
            detail["mesh"]["vertices"].as_u64().unwrap_or(0),
            detail["mesh"]["polygons"].as_u64().unwrap_or(0),
        )
    };
    assert_eq!(counts("Orig"), (4, 4), "{prop}: Orig updated mesh");
    assert_eq!(counts("Linked"), (4, 4), "{prop}: instance shares mesh");
    assert_eq!(counts("Deep"), (8, 12), "{prop}: duplicate keeps own mesh");

    let delete = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.object("Parent")?
    p.delete()?
    let l = s.object("Linked")?
    l.delete()?
}
"#;
    run_script(&sb, "t06", delete, false, &[], prop);
    let rows = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
    let names: Vec<&str> = rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert_eq!(
        names,
        vec!["Orig", "Deep", "Child", "Hidden"],
        "{prop}: delete result rows"
    );
    let child = inspect(
        &sb,
        "t06",
        "scene.object_inspect",
        json!({"name": "Child"}),
        prop,
    );
    assert_eq!(child["parent"], Value::Null, "{prop}: child unparented on delete");
    matrix_near(
        prop,
        "Child after parent delete",
        &Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        &child["world_matrix"],
        2e-3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06-5: bulk instancing & point clouds through BSG1 assets
// ---------------------------------------------------------------------------

/// P-BB-06-5: instances_trs composes packed row-major 3x4 affine transforms
/// and point clouds/instance attributes lower into BAINST01/BAPCLD02 assets
/// whose payloads match an independent parser and math oracle.
#[test]
fn p_bb_06_8_instances_point_clouds_bsg1_oracle() {
    let prop = "P-BB-06-5";
    let sb = Sandbox::new("t06-p8").expect("sandbox");
    let script = instances_pbt_script();
    let slot = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-1.5..=1.5),
                gens::f32_range(-1.5..=1.5),
                gens::f32_range(-1.5..=1.5),
            )),
            gens::tuple((
                gens::f32_range(0.25..=2.0),
                gens::f32_range(0.25..=2.0),
                gens::f32_range(0.25..=2.0),
            )),
            gens::f32_range(0.01..=0.5),
            gens::tuple((
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
            )),
        ))
    };
    bb_property(
        "P-BB-06-5",
        8,
        gens::tuple((slot(), slot(), slot(), slot())),
        |_cx, slots| {
            let slots = [slots.0, slots.1, slots.2, slots.3];
            let mut args = Vec::new();
            let mut positions = [[0.0; 3]; 4];
            let mut rotations = [[0.0; 3]; 4];
            let mut scales = [[0.0; 3]; 4];
            let mut radii = [0.0; 4];
            let mut colors = [[0.0; 4]; 4];
            for (
                index,
                ((px, py, pz), (rx, ry, rz), (sx, sy, sz), rad, (c0, c1, c2, c3)),
            ) in slots.into_iter().enumerate()
            {
                positions[index] = [r4(px), r4(py), r4(pz)];
                rotations[index] = [r4(rx), r4(ry), r4(rz)];
                scales[index] = [r4(sx), r4(sy), r4(sz)];
                radii[index] = r4(rad);
                colors[index] = [r4(c0), r4(c1), r4(c2), r4(c3)];
                let pairs = [
                    ("x", r4(px)),
                    ("y", r4(py)),
                    ("z", r4(pz)),
                    ("rx", r4(rx)),
                    ("ry", r4(ry)),
                    ("rz", r4(rz)),
                    ("sx", r4(sx)),
                    ("sy", r4(sy)),
                    ("sz", r4(sz)),
                    ("rad", r4(rad)),
                    ("cr", r4(c0)),
                    ("cg", r4(c1)),
                    ("cb", r4(c2)),
                    ("ca", r4(c3)),
                ];
                for (field, value) in pairs {
                    args.push(arg_f(&format!("p{index}{field}"), value));
                }
            }
            run_script(&sb, "t06", &script, true, &args, prop);
            let descriptor = fs::read(sb.path("p.bsg")).expect("descriptor");
            let arena = fs::read(sb.path("p.bin")).expect("arena");
            let slabs = parse_bsg1(&descriptor, &arena);
            let insts = asset_payloads(&slabs, b"BAINST01");
            let clouds = asset_payloads(&slabs, b"BAPCLD02");
            prop_assert_eq!(insts.len(), 1, "P-BB-06-5: BAINST01 slab count");
            prop_assert_eq!(clouds.len(), 1, "P-BB-06-5: BAPCLD02 slab count");
            let inst = parse_bainst(insts[0]);
            prop_assert_eq!(inst.count, 4, "P-BB-06-5: instance count");
            prop_assert_eq!(inst.flags, 7, "P-BB-06-5: instance flags ids/colors/velocities");
            prop_assert_eq!(
                inst.ids.as_deref(),
                Some(&[7u32, 8, 9, 10][..]),
                "P-BB-06-5: instance ids"
            );
            let inst_vel = inst.velocities.as_ref().expect("instance velocities");
            let expected_vel = [
                0.1f32, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, -0.1, 0.0, 0.0,
            ];
            prop_assert_eq!(
                inst_vel.iter().flatten().copied().collect::<Vec<_>>(),
                expected_vel.to_vec(),
                "P-BB-06-5: instance velocities"
            );
            prop_assert!(inst.attrs.is_empty(), "P-BB-06-5: unexpected instance attrs");
            let inst_colors = inst.colors.as_ref().expect("instance colors");
            for index in 0..4 {
                let expected = affine_row_major(
                    positions[index],
                    rotations[index],
                    scales[index],
                );
                for (slot, want) in expected.iter().enumerate() {
                    let got = f64::from(inst.transforms[index][slot]);
                    prop_assert!(
                        (got - want).abs() <= 1e-3,
                        "P-BB-06-5: instance {index} affine[{slot}]: got {got} want {want}"
                    );
                }
                for channel in 0..4 {
                    let got = f64::from(inst_colors[index][channel]);
                    let want = colors[index][channel];
                    prop_assert!(
                        (got - want).abs() <= 1e-3,
                        "P-BB-06-5: instance {index} color[{channel}]: got {got} want {want}"
                    );
                }
            }

            let cloud = parse_bapcld(clouds[0]);
            prop_assert_eq!(cloud.count, 4, "P-BB-06-5: point count");
            prop_assert_eq!(cloud.flags, 6, "P-BB-06-5: point flags random/velocity");
            let random = cloud.random.as_ref().expect("point random");
            let expected_random = [0.25f32, 0.5, 0.75, 1.0];
            prop_assert_eq!(
                random.as_slice(),
                &expected_random,
                "P-BB-06-5: point random"
            );
            let cloud_vel = cloud.velocities.as_ref().expect("point velocities");
            prop_assert_eq!(
                cloud_vel.iter().flatten().copied().collect::<Vec<_>>(),
                expected_vel.to_vec(),
                "P-BB-06-5: point velocities"
            );
            for index in 0..4 {
                for axis in 0..3 {
                    let got = f64::from(cloud.points[index][axis]);
                    let want = positions[index][axis];
                    prop_assert!(
                        (got - want).abs() <= 1e-3,
                        "P-BB-06-5: point {index} pos[{axis}]: got {got} want {want}"
                    );
                }
                let got_r = f64::from(cloud.points[index][3]);
                prop_assert!(
                    (got_r - radii[index]).abs() <= 1e-3,
                    "P-BB-06-5: point {index} radius: got {got_r} want {}",
                    radii[index]
                );
            }
            let (components, attr_colors) = cloud.attrs.get("color").expect("color attr");
            prop_assert_eq!(*components, 4, "P-BB-06-5: point color components");
            for index in 0..4 {
                for channel in 0..4 {
                    let got = f64::from(attr_colors[index * 4 + channel]);
                    let want = colors[index][channel];
                    prop_assert!(
                        (got - want).abs() <= 1e-3,
                        "P-BB-06-5: point {index} color[{channel}]: got {got} want {want}"
                    );
                }
            }
            prop_assert_eq!(cloud.attrs.len(), 1, "P-BB-06-5: point attr count");
        },
    )
    .check();
}

/// P-BB-06-5: instances_at / instances_quat / Scene.instances / point cloud
/// helpers round-trip through the BSG1 assets, invalid argument counts fail
/// with SCRIPT_ERROR and roll the scene back, and POINTCLOUD objects survive
/// scene inspect.
#[test]
fn p_bb_06_9_instances_point_clouds_helpers_and_validation() {
    let prop = "P-BB-06-5";
    let sb = Sandbox::new("t06-p9").expect("sandbox");
    let helpers = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let proto = s.box("Proto", 1.0, 1.0, 1.0)?
    let _ = proto.instances_at("CloudAt", [0.0, 0.0, 0.0, 1.0, 2.0, 3.0])?
    let _ = proto.instances_quat("CloudQ", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [2.0])?
    let _ = s.instances("CloudT", proto, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])?
    let dust = s.point_cloud("Dust", [0.0, 0.0, 0.0, 1.0, 2.0, 3.0], [0.1, 0.25])?
    let _ = dust.point_random([0.25, 0.75])?
    let _ = dust.point_colors([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5])?
    let _ = dust.point_velocities([0.1, 0.0, 0.0, 0.0, 0.2, 0.0])?
    let _ = s.point_cloud("Plain", [4.0, 5.0, 6.0], [0.5])?
    baku.scene_export_bsg1(s.handle, c"h.bsg", c"h.bin", 64u32, 64u32, 4u32)?
}
"#;
    run_script(&sb, "t06", helpers, true, &[], prop);
    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(overview["counts"]["MESH"], 1, "{prop}: prototype count");
    assert_eq!(
        overview["counts"]["POINTCLOUD"], 5,
        "{prop}: instance/point cloud count"
    );
    for name in ["CloudAt", "CloudQ", "CloudT", "Dust", "Plain"] {
        let detail = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        assert_eq!(detail["type"], "POINTCLOUD", "{prop}: {name} type");
    }

    let descriptor = fs::read(sb.path("h.bsg")).expect("descriptor");
    let arena = fs::read(sb.path("h.bin")).expect("arena");
    let slabs = parse_bsg1(&descriptor, &arena);
    let insts: Vec<InstPayload> = asset_payloads(&slabs, b"BAINST01")
        .into_iter()
        .map(parse_bainst)
        .collect();
    let clouds: Vec<PcPayload> = asset_payloads(&slabs, b"BAPCLD02")
        .into_iter()
        .map(parse_bapcld)
        .collect();
    assert_eq!(insts.len(), 3, "{prop}: three instance clouds");
    assert_eq!(clouds.len(), 2, "{prop}: two point clouds");

    let at = insts
        .iter()
        .find(|inst| inst.count == 2)
        .expect("CloudAt count 2");
    assert_eq!(at.flags, 0, "{prop}: CloudAt flags");
    let identity = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    for (index, pos) in [[0.0f32, 0.0, 0.0], [1.0, 2.0, 3.0]].into_iter().enumerate() {
        let mut want = identity;
        want[3] = pos[0];
        want[7] = pos[1];
        want[11] = pos[2];
        for (slot, expected) in want.iter().enumerate() {
            near(
                prop,
                &format!("CloudAt instance {index} slot {slot}"),
                f64::from(at.transforms[index][slot]),
                f64::from(*expected),
                1e-5,
            );
        }
    }
    let mut unit_identity_seen = 0;
    let mut scaled_identity_seen = 0;
    for inst in &insts {
        if inst.count != 1 {
            continue;
        }
        let t = inst.transforms[0];
        if (0..12).all(|i| (f64::from(t[i]) - f64::from(identity[i])).abs() < 1e-5) {
            unit_identity_seen += 1;
        }
        let diag2 = [
            2.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0,
        ];
        if (0..12).all(|i| (f64::from(t[i]) - f64::from(diag2[i])).abs() < 1e-5) {
            scaled_identity_seen += 1;
        }
    }
    assert_eq!(unit_identity_seen, 1, "{prop}: CloudT identity transform");
    assert_eq!(scaled_identity_seen, 1, "{prop}: CloudQ scaled transform");

    let dust = clouds
        .iter()
        .find(|cloud| cloud.count == 2)
        .expect("Dust count 2");
    assert_eq!(dust.flags, 6, "{prop}: Dust flags");
    assert_eq!(dust.random.as_deref(), Some(&[0.25f32, 0.75][..]));
    assert_eq!(
        dust.velocities
            .as_ref()
            .map(|v| v.iter().flatten().copied().collect::<Vec<_>>()),
        Some(vec![0.1f32, 0.0, 0.0, 0.0, 0.2, 0.0])
    );
    assert_eq!(
        dust.points[0],
        [0.0f32, 0.0, 0.0, 0.1],
        "{prop}: Dust point 0"
    );
    assert_eq!(
        dust.points[1],
        [1.0f32, 2.0, 3.0, 0.25],
        "{prop}: Dust point 1"
    );
    let (components, color_values) = dust.attrs.get("color").expect("Dust color");
    assert_eq!(*components, 4, "{prop}: Dust color width");
    assert_eq!(
        color_values,
        &vec![1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5],
        "{prop}: Dust colors"
    );
    let plain = clouds
        .iter()
        .find(|cloud| cloud.count == 1)
        .expect("Plain count 1");
    assert_eq!(plain.flags, 0, "{prop}: Plain flags");
    assert_eq!(plain.points, vec![[4.0f32, 5.0, 6.0, 0.5]]);
    assert!(plain.attrs.is_empty(), "{prop}: Plain attrs");

    // Invalid arguments fail and roll back the scene.
    let bad_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let proto = s.box("Proto", 1.0, 1.0, 1.0)?
    let mode = baku.arg_str("mode", "bad_points_len")
    if mode == "bad_points_len" {
        let _ = s.point_cloud("Bad", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [0.1])?
    } else if mode == "bad_radius_neg" {
        let _ = s.point_cloud("Bad", [0.0, 0.0, 0.0], [-0.1])?
    } else if mode == "bad_inst_len" {
        let _ = proto.instances_at("Bad", [0.0, 0.0, 0.0, 1.0])?
    } else if mode == "bad_scale_len" {
        let _ = proto.instances_trs("Bad", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [], [1.0, 2.0, 3.0])?
    } else if mode == "bad_quat_zero" {
        let _ = proto.instances_quat("Bad", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [])?
    } else {
        let _ = proto.instances("Bad", [1.0, 2.0, 3.0])?
    }
}
"#;
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Keep", 1.0, 1.0, 1.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let before = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
    for (mode, needs_fix) in [
        ("bad_points_len", true),
        ("bad_radius_neg", false),
        ("bad_inst_len", true),
        ("bad_scale_len", true),
        ("bad_quat_zero", false),
        ("bad_inst_transform_len", true),
    ] {
        let out = run_script_err(
            &sb,
            "t06",
            bad_script,
            false,
            &[arg_s("mode", mode)],
            prop,
        );
        expect_code(&out, "SCRIPT_ERROR", prop);
        if needs_fix {
            let body = out.err_json().expect("error json");
            let hint = body["error"].get("fix_hint").and_then(Value::as_str);
            let message = body["error"]["message"].as_str().unwrap_or("");
            assert!(
                hint.is_some_and(|h| !h.is_empty()) || message.contains("fix:"),
                "{prop}: {mode} error should carry a fix hint: {body}"
            );
        }
        let after = inspect(&sb, "t06", "scene.inspect", json!({"detail": true}), prop);
        assert_eq!(before, after, "{prop}: {mode} must roll back");
    }
}

// ---------------------------------------------------------------------------
// P-BB-06-7: scene.overlaps AABB oracle
// ---------------------------------------------------------------------------

/// P-BB-06-7: random axis-aligned box positions and scales match an
/// independent AABB overlap-volume/fraction/gap oracle, including limit
/// truncation while total counts stay full.
#[test]
fn p_bb_06_10_overlaps_aabb_oracle() {
    let prop = "P-BB-06-7";
    let sb = Sandbox::new("t06-p10").expect("sandbox");
    let script = boxes_script();
    let slot = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
            )),
        ))
    };
    bb_property(
        "P-BB-06-7",
        15,
        gens::tuple((slot(), slot(), slot(), gens::u8_range(0..=2))),
        |_cx, (sa, sbv, sc, limit)| {
            let decode = |slot: &((f32, f32, f32), (f32, f32, f32))| {
                (
                    [r4(slot.0.0), r4(slot.0.1), r4(slot.0.2)],
                    [r4(slot.1.0), r4(slot.1.1), r4(slot.1.2)],
                )
            };
            let boxes = [decode(&sa), decode(&sbv), decode(&sc)];
            let mut args = Vec::new();
            for (prefix, (pos, scale)) in [("a", boxes[0]), ("b", boxes[1]), ("c", boxes[2])] {
                let values = [pos[0], pos[1], pos[2], scale[0], scale[1], scale[2]];
                for (index, value) in values.into_iter().enumerate() {
                    args.push(arg_f(&format!("{prefix}{index}"), value));
                }
            }
            run_script(&sb, "t06", &script, true, &args, prop);
            let names = ["A", "B", "C"];
            let mut lo = [[0.0; 3]; 3];
            let mut hi = [[0.0; 3]; 3];
            for index in 0..3 {
                let (pos, scale) = boxes[index];
                for axis in 0..3 {
                    lo[index][axis] = pos[axis] - 0.5 * scale[axis];
                    hi[index][axis] = pos[axis] + 0.5 * scale[axis];
                }
            }
            struct PairOracle {
                a: &'static str,
                b: &'static str,
                min: [f64; 3],
                max: [f64; 3],
                volume: f64,
                fraction: f64,
            }
            let mut expected_pairs = Vec::new();
            let mut expected_gaps: Vec<(&'static str, &'static str, f64)> = Vec::new();
            for i in 0..3 {
                for j in (i + 1)..3 {
                    let mut min = [0.0; 3];
                    let mut max = [0.0; 3];
                    let mut apart = false;
                    let mut dist2 = 0.0;
                    for axis in 0..3 {
                        min[axis] = lo[i][axis].max(lo[j][axis]);
                        max[axis] = hi[i][axis].min(hi[j][axis]);
                        if max[axis] < min[axis] {
                            apart = true;
                            let delta = min[axis] - max[axis];
                            dist2 += delta * delta;
                        }
                    }
                    if apart {
                        expected_gaps.push((names[i], names[j], dist2.sqrt()));
                    } else {
                        let volume = (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]);
                        let vol_i = (hi[i][0] - lo[i][0]) * (hi[i][1] - lo[i][1]) * (hi[i][2] - lo[i][2]);
                        let vol_j = (hi[j][0] - lo[j][0]) * (hi[j][1] - lo[j][1]) * (hi[j][2] - lo[j][2]);
                        let smaller = vol_i.min(vol_j);
                        let fraction = if smaller > 1e-9 { volume / smaller } else { 1.0 };
                        expected_pairs.push(PairOracle {
                            a: names[i],
                            b: names[j],
                            min,
                            max,
                            volume,
                            fraction,
                        });
                    }
                }
            }
            let result = inspect(
                &sb,
                "t06",
                "scene.overlaps",
                json!({"objects": ["A", "B", "C"], "gap": true}),
                prop,
            );
            prop_assert_eq!(result["mode"].as_str(), Some("aabb"));
            prop_assert_eq!(result["objects_checked"].as_u64(), Some(3));
            prop_assert_eq!(
                result["aabb_candidates"].as_u64(),
                Some(expected_pairs.len() as u64),
                "P-BB-06-7: aabb_candidates"
            );
            prop_assert_eq!(
                result["overlap_count"].as_u64(),
                Some(expected_pairs.len() as u64),
                "P-BB-06-7: overlap_count"
            );
            let pairs = result["pairs"].as_array().expect("pairs");
            prop_assert_eq!(pairs.len(), expected_pairs.len(), "P-BB-06-7: pair count");
            for (row, want) in pairs.iter().zip(&expected_pairs) {
                prop_assert_eq!(row["a"].as_str(), Some(want.a), "P-BB-06-7: pair a");
                prop_assert_eq!(row["b"].as_str(), Some(want.b), "P-BB-06-7: pair b");
                for axis in 0..3 {
                    prop_assert!(
                        (json_num(&row["aabb_overlap"]["min"][axis]) - want.min[axis]).abs()
                            <= 2e-3,
                        "P-BB-06-7: overlap min axis {axis}"
                    );
                    prop_assert!(
                        (json_num(&row["aabb_overlap"]["max"][axis]) - want.max[axis]).abs()
                            <= 2e-3,
                        "P-BB-06-7: overlap max axis {axis}"
                    );
                }
                prop_assert!(
                    (json_num(&row["aabb_overlap_volume"]) - want.volume).abs() <= 2e-3,
                    "P-BB-06-7: overlap volume got {} want {}",
                    row["aabb_overlap_volume"],
                    want.volume
                );
                prop_assert!(
                    (json_num(&row["aabb_overlap_fraction"]) - want.fraction).abs() <= 2e-3,
                    "P-BB-06-7: overlap fraction got {} want {}",
                    row["aabb_overlap_fraction"],
                    want.fraction
                );
            }
            expected_gaps.sort_by(|x, y| x.2.total_cmp(&y.2));
            let gaps = result["gaps"].as_array().expect("gaps");
            prop_assert_eq!(gaps.len(), expected_gaps.len(), "P-BB-06-7: gap count");
            for (row, (a, b, distance)) in gaps.iter().zip(&expected_gaps) {
                prop_assert_eq!(row["a"].as_str(), Some(*a), "P-BB-06-7: gap a");
                prop_assert_eq!(row["b"].as_str(), Some(*b), "P-BB-06-7: gap b");
                prop_assert!(
                    (json_num(&row["distance"]) - *distance).abs() <= 2e-3,
                    "P-BB-06-7: gap distance got {} want {distance}",
                    row["distance"]
                );
            }

            let limited = inspect(
                &sb,
                "t06",
                "scene.overlaps",
                json!({"objects": ["A", "B", "C"], "gap": true, "limit": limit}),
                prop,
            );
            prop_assert_eq!(
                limited["overlap_count"].as_u64(),
                Some(expected_pairs.len() as u64),
                "P-BB-06-7: limited overlap_count stays full"
            );
            prop_assert_eq!(
                limited["aabb_candidates"].as_u64(),
                Some(expected_pairs.len() as u64),
                "P-BB-06-7: limited aabb_candidates stays full"
            );
            let keep = usize::from(limit).min(expected_pairs.len());
            let limited_pairs = limited["pairs"].as_array().expect("limited pairs");
            prop_assert_eq!(limited_pairs.len(), keep, "P-BB-06-7: limit pair rows");
            for (row, want) in limited_pairs.iter().zip(expected_pairs.iter().take(keep)) {
                prop_assert_eq!(row["a"].as_str(), Some(want.a));
                prop_assert_eq!(row["b"].as_str(), Some(want.b));
            }
            let gap_keep = usize::from(limit).min(expected_gaps.len());
            let limited_gaps = limited["gaps"].as_array().expect("limited gaps");
            prop_assert_eq!(limited_gaps.len(), gap_keep, "P-BB-06-7: limit gap rows");
            for (row, (a, b, _)) in limited_gaps.iter().zip(expected_gaps.iter().take(gap_keep)) {
                prop_assert_eq!(row["a"].as_str(), Some(*a));
                prop_assert_eq!(row["b"].as_str(), Some(*b));
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06-7: exact overlaps, hierarchy, visibility and errors
// ---------------------------------------------------------------------------

/// P-BB-06-7: AABB vs exact geometry (crossing, touching, coplanar faces,
/// containment, rotated false positives), gap ordering, hierarchy expansion,
/// hidden object inclusion/exclusion, limit=0 and NOT_FOUND/VALIDATION errors.
#[test]
fn p_bb_06_11_overlaps_exact_hierarchy_visibility_errors() {
    let prop = "P-BB-06-7";
    let sb = Sandbox::new("t06-p11").expect("sandbox");

    // Crossing boxes.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(0.75, 0.25, 0.25)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.at(10.0, 0.0, 0.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let exact = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": ["A", "B", "C"], "exact": true}),
        prop,
    );
    assert_eq!(exact["mode"], "exact");
    assert_eq!(exact["objects_checked"], 3);
    assert_eq!(exact["aabb_candidates"], 1);
    assert_eq!(exact["overlap_count"], 1);
    let pairs = exact["pairs"].as_array().expect("pairs");
    assert_eq!(pairs.len(), 1);
    let row = &pairs[0];
    assert_eq!(row["a"], "A");
    assert_eq!(row["b"], "B");
    assert!(row["intersecting_tris"].as_u64().unwrap_or(0) > 0);
    assert_eq!(row["contained"], Value::Null);
    vec3_near(
        prop,
        "intersection min",
        &row["intersection"]["min"],
        [0.25, -0.25, -0.25],
        1e-4,
    );
    vec3_near(
        prop,
        "intersection max",
        &row["intersection"]["max"],
        [0.5, 0.5, 0.5],
        1e-4,
    );
    near(
        prop,
        "crossing overlap volume",
        json_num(&row["aabb_overlap_volume"]),
        0.140625,
        1e-4,
    );
    near(
        prop,
        "crossing overlap fraction",
        json_num(&row["aabb_overlap_fraction"]),
        0.140625,
        1e-4,
    );

    // Touching and coplanar-face cases.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.at(0.75, 0.0, 0.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let boxes = inspect(&sb, "t06", "scene.overlaps", json!({}), prop);
    assert_eq!(boxes["aabb_candidates"], 3, "{prop}: touching aabb candidates");
    assert_eq!(boxes["overlap_count"], 3, "{prop}: touching aabb overlaps");
    let volumes: BTreeMap<(String, String), f64> = boxes["pairs"]
        .as_array()
        .expect("pairs")
        .iter()
        .map(|row| {
            (
                (
                    row["a"].as_str().unwrap_or("").to_owned(),
                    row["b"].as_str().unwrap_or("").to_owned(),
                ),
                json_num(&row["aabb_overlap_volume"]),
            )
        })
        .collect();
    near(
        prop,
        "A-B touching volume",
        *volumes.get(&("A".to_string(), "B".to_string())).unwrap_or(&f64::NAN),
        0.0,
        1e-5,
    );
    near(
        prop,
        "A-C coplanar volume",
        *volumes.get(&("A".to_string(), "C".to_string())).unwrap_or(&f64::NAN),
        0.25,
        1e-4,
    );
    near(
        prop,
        "B-C coplanar volume",
        *volumes.get(&("B".to_string(), "C".to_string())).unwrap_or(&f64::NAN),
        0.75,
        1e-4,
    );
    let exact = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"exact": true, "gap": true}),
        prop,
    );
    assert_eq!(exact["aabb_candidates"], 3, "{prop}: touching exact candidates");
    assert_eq!(exact["overlap_count"], 0, "{prop}: touching/coplanar not exact");
    assert_eq!(exact["pairs"], json!([]), "{prop}: exact pairs empty");
    let gaps = exact["gaps"].as_array().expect("gaps");
    assert_eq!(gaps.len(), 3, "{prop}: exact gaps include failed candidates");
    assert!(
        gaps.iter().all(|gap| json_num(&gap["distance"]).abs() < 1e-6),
        "{prop}: failed exact candidates report zero gap: {gaps:?}"
    );

    // Containment.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Outer", 2.0, 2.0, 2.0)?
    let _ = s.box("Inner", 1.0, 1.0, 1.0)?.scale(0.5, 0.5, 0.5)?.at(0.1, 0.0, 0.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let contained = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": ["Outer", "Inner"], "exact": true}),
        prop,
    );
    assert_eq!(contained["overlap_count"], 1, "{prop}: containment counted");
    let row = &contained["pairs"][0];
    assert_eq!(row["a"], "Outer");
    assert_eq!(row["b"], "Inner");
    assert_eq!(row["contained"], "b_in_a", "{prop}: containment direction");
    assert_eq!(row["intersecting_tris"], 0, "{prop}: containment no crossings");
    assert_eq!(row["intersection"], Value::Null);
    near(
        prop,
        "containment fraction",
        json_num(&row["aabb_overlap_fraction"]),
        1.0,
        1e-5,
    );

    // Rotated boxes: AABB false positive filtered by exact mode.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?.rot(0.0, 0.0, 0.785398)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(0.8, 0.8, 0.0)?.rot(0.0, 0.0, 0.785398)?
}
"#,
        true,
        &[],
        prop,
    );
    let boxes = inspect(&sb, "t06", "scene.overlaps", json!({}), prop);
    assert_eq!(boxes["overlap_count"], 1, "{prop}: rotated AABB overlap");
    let reach = 0.5 * std::f64::consts::SQRT_2;
    let side = 2.0 * reach - 0.8;
    let row = &boxes["pairs"][0];
    near(
        prop,
        "rotated AABB volume",
        json_num(&row["aabb_overlap_volume"]),
        side * side,
        2e-3,
    );
    near(
        prop,
        "rotated AABB fraction",
        json_num(&row["aabb_overlap_fraction"]),
        side * side / 2.0,
        2e-3,
    );
    let exact = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"exact": true, "gap": true}),
        prop,
    );
    assert_eq!(exact["aabb_candidates"], 1, "{prop}: rotated exact candidates");
    assert_eq!(exact["overlap_count"], 0, "{prop}: rotated exact filtered");
    assert_eq!(exact["pairs"], json!([]));
    assert_eq!(
        exact["gaps"],
        json!([{"a": "A", "b": "B", "distance": 0.0}]),
        "{prop}: rotated gap row"
    );

    // Hierarchy and hidden objects.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("Parent", 1.0, 1.0, 1.0)?
    let c = s.box("Child", 1.0, 1.0, 1.0)?
    let _ = c.parent(p)?
    let _ = s.box("Other", 1.0, 1.0, 1.0)?.at(0.25, 0.0, 0.0)?
    let h = s.box("Hidden", 1.0, 1.0, 1.0)?
    let _ = h.set_hidden(true)?
}
"#,
        true,
        &[],
        prop,
    );
    let default = inspect(&sb, "t06", "scene.overlaps", json!({}), prop);
    assert_eq!(default["objects_checked"], 3, "{prop}: hidden excluded default");
    assert_eq!(default["overlap_count"], 3, "{prop}: three visible pairs");
    let hierarchy = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"ignore_same_hierarchy": true}),
        prop,
    );
    assert_eq!(hierarchy["skipped_same_hierarchy"], 1, "{prop}: skipped pair");
    assert_eq!(hierarchy["overlap_count"], 2, "{prop}: cross-hierarchy pairs");
    let expanded = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": ["Parent"], "against": ["Other"], "include_children": true}),
        prop,
    );
    assert_eq!(expanded["objects_checked"], 3, "{prop}: expanded objects");
    assert_eq!(expanded["overlap_count"], 2, "{prop}: expanded pairs");
    let against = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"against": ["Other"]}),
        prop,
    );
    assert_eq!(against["objects_checked"], 3, "{prop}: against objects checked");
    assert_eq!(against["overlap_count"], 2, "{prop}: against pairs");
    let named_hidden = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": ["Parent", "Hidden"]}),
        prop,
    );
    assert_eq!(named_hidden["objects_checked"], 2, "{prop}: named hidden checked");
    assert_eq!(named_hidden["overlap_count"], 1, "{prop}: named hidden overlaps");
    let limited = inspect(&sb, "t06", "scene.overlaps", json!({"limit": 0}), prop);
    assert_eq!(limited["pairs"], json!([]), "{prop}: limit 0 pairs empty");
    assert_eq!(limited["overlap_count"], 3, "{prop}: limit 0 keeps count");
    assert_eq!(limited["aabb_candidates"], 3, "{prop}: limit 0 candidates");

    // Gap ordering.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(3.0, 0.0, 0.0)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.at(5.0, 0.0, 0.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let ordered = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"gap": true}),
        prop,
    );
    assert_eq!(ordered["overlap_count"], 0, "{prop}: separated boxes");
    assert_eq!(ordered["aabb_candidates"], 0);
    assert_eq!(
        ordered["gaps"],
        json!([
            {"a": "B", "b": "C", "distance": 1.0},
            {"a": "A", "b": "B", "distance": 2.0},
            {"a": "A", "b": "C", "distance": 4.0}
        ]),
        "{prop}: gaps sorted nearest first"
    );

    // Error paths.
    let err = inspect_err(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": ["A", "Nope"], "against": ["Gone"], "frame": 5}),
        prop,
    );
    expect_code(&err, "NOT_FOUND", prop);
    let body = err.err_json().expect("error json");
    assert_eq!(
        body["error"]["details"]["missing"],
        json!(["Nope", "Gone"]),
        "{prop}: missing object details"
    );
    for params in [
        json!({"against": ["Nope"]}),
        json!({"limit": -1}),
        json!({"limit": 1.5}),
        json!({"frame": 2_000_000}),
    ] {
        let err = inspect_err(&sb, "t06", "scene.overlaps", params.clone(), prop);
        let expected = if params.get("against").is_some() {
            "NOT_FOUND"
        } else {
            "VALIDATION_ERROR"
        };
        expect_code(&err, expected, prop);
    }
}

// ---------------------------------------------------------------------------
// P-BB-06-8: scene.validate health, suppression, targets and exit code 6
// ---------------------------------------------------------------------------

fn issues_with_code<'a>(result: &'a Value, code: &str) -> Vec<&'a Value> {
    result["issues"]
        .as_array()
        .map(|issues| issues.iter().filter(|issue| issue["code"] == code).collect())
        .unwrap_or_default()
}

fn count_severity(result: &Value, severity: &str) -> usize {
    result["issues"]
        .as_array()
        .map(|issues| {
            issues
                .iter()
                .filter(|issue| issue["severity"] == severity)
                .count()
        })
        .unwrap_or(0)
}

/// P-BB-06-8: validate returns exit code 6 on a failed check, reports
/// missing_camera, zero_energy_light, dependency_cycle and no_material with
/// consistent counts, honors suppress/profile geometry_only, and evaluates
/// support and light targets (resting/floating/penetrating, tolerance,
/// blocked light, hidden support unknown) plus target refusal errors.
#[test]
fn p_bb_06_12_validate_health_suppression_targets_exit6() {
    let prop = "P-BB-06-8";
    let sb = Sandbox::new("t06-p12").expect("sandbox");
    let _ = inspect(&sb, "t06", "session.reset", json!({}), prop);
    let out = sb
        .ba_json("t06", "scene.validate", &json!({}))
        .expect("spawn ba");
    out.assert_exit(prop, 6);
    out.assert_no_legacy_error_codes(prop);
    let failed = out.result().expect("validate result JSON");
    assert_eq!(failed["ok"], false, "{prop}: empty scene not ok");
    assert!(
        failed["error_count"].as_u64().unwrap_or(0) >= 1,
        "{prop}: empty scene error count"
    );
    let missing = issues_with_code(&failed, "missing_camera");
    assert!(!missing.is_empty(), "{prop}: missing_camera issue absent");
    assert_eq!(missing[0]["severity"], "error");
    assert_eq!(missing[0]["object"], Value::Null);

    // Health issues, suppression, geometry_only profile.
    let health_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.mat(paint)?
    let _ = s.box("Bare", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?
    let _ = s.light(baku.point(0.0, 0.1).at(1.0, 1.0, 2.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    run_script(&sb, "t06", health_script, true, &[], prop);
    let before = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    let health = inspect(&sb, "t06", "scene.validate", json!({}), prop);
    assert_eq!(health["ok"], true, "{prop}: health scene has no errors");
    assert_eq!(health["error_count"], 0);
    assert_eq!(
        health["warning_count"].as_u64().unwrap_or(0) as usize,
        count_severity(&health, "warning"),
        "{prop}: warning_count matches issues"
    );
    assert_eq!(
        health["info_count"].as_u64().unwrap_or(0) as usize,
        count_severity(&health, "info"),
        "{prop}: info_count matches issues"
    );
    assert_eq!(
        health["error_count"].as_u64().unwrap_or(0) as usize,
        count_severity(&health, "error"),
        "{prop}: error_count matches issues"
    );
    let no_material = issues_with_code(&health, "no_material");
    assert_eq!(no_material.len(), 1, "{prop}: one bare mesh");
    assert_eq!(no_material[0]["severity"], "info");
    assert_eq!(no_material[0]["object"], "Bare");
    let dark = issues_with_code(&health, "zero_energy_light");
    assert_eq!(dark.len(), 1, "{prop}: dark light warning");
    assert_eq!(dark[0]["severity"], "warning");
    assert_eq!(dark[0]["object"], "Light");
    assert!(issues_with_code(&health, "missing_camera").is_empty());

    let issues = health["issues"].as_array().expect("issues");
    let matched: Vec<&str> = issues
        .iter()
        .filter_map(|issue| issue["code"].as_str())
        .filter(|code| *code == "no_material" || *code == "zero_energy_light")
        .collect();
    let suppressed = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"suppress": ["no_material", "zero_energy_light"]}),
        prop,
    );
    assert_eq!(suppressed["ok"], true);
    assert_eq!(
        suppressed["suppressed_count"].as_u64().unwrap_or(0) as usize,
        matched.len(),
        "{prop}: suppressed_count arithmetic"
    );
    let codes: BTreeSet<&str> = suppressed["suppressed_codes"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    assert!(
        codes.contains("no_material") && codes.contains("zero_energy_light"),
        "{prop}: suppressed_codes {codes:?}"
    );
    assert!(issues_with_code(&suppressed, "no_material").is_empty());
    assert!(issues_with_code(&suppressed, "zero_energy_light").is_empty());
    assert_eq!(suppressed["warning_count"], 0);
    assert_eq!(suppressed["info_count"], 0);

    let geometry = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"profile": "geometry_only"}),
        prop,
    );
    assert_eq!(geometry["ok"], true);
    assert!(
        issues_with_code(&geometry, "no_material").is_empty(),
        "{prop}: geometry_only suppresses no_material"
    );
    let suppressed_codes: BTreeSet<&str> = geometry["suppressed_codes"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    assert!(
        suppressed_codes.contains("no_material"),
        "{prop}: geometry_only suppressed_codes"
    );
    assert_eq!(
        geometry["warning_count"], 1,
        "{prop}: geometry_only keeps zero_energy_light"
    );
    let after = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(before, after, "{prop}: validate is read-only");

    // Support and light targets.
    let target_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Cube", 1.0, 1.0, 1.0)?
    let _ = s.plane("Floor", 10.0, 10.0)?.at(0.0, 0.0, -0.5)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    run_script(&sb, "t06", target_script, true, &[], prop);
    let frame_before = inspect(&sb, "t06", "scene.inspect", json!({}), prop)["frame_current"].clone();
    let targets = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [
            {"subject": "Cube", "support": "Floor"},
            {"subject": "Cube", "light": "Light"}
        ]}),
        prop,
    );
    assert_eq!(targets["ok"], true);
    let target_list = targets["targets"].as_array().expect("targets");
    assert_eq!(target_list.len(), 2, "{prop}: target count");
    let support = &target_list[0];
    assert_eq!(support["subject"], "Cube");
    assert_eq!(support["support"], "Floor");
    assert_eq!(support["state"], "resting", "{prop}: resting target");
    near(prop, "resting clearance", json_num(&support["clearance"]), 0.0, 1e-6);
    near(prop, "resting penetration", json_num(&support["penetration"]), 0.0, 1e-6);
    near(prop, "resting tolerance", json_num(&support["tolerance"]), 0.001, 1e-9);
    near(prop, "resting hit ratio", json_num(&support["support_hit_ratio"]), 1.0, 1e-6);
    near(prop, "resting contact ratio", json_num(&support["contact_ratio"]), 1.0, 1e-6);
    assert_eq!(support["unpaired"], 0);
    assert!(
        support["samples"].as_u64().unwrap_or(0) >= 81,
        "{prop}: support samples"
    );
    let light = &target_list[1];
    assert_eq!(light["subject"], "Cube");
    assert_eq!(light["light"], "Light");
    assert_eq!(light["type"], "POINT");
    assert_eq!(light["state"], "measured", "{prop}: light measured");
    near(prop, "unblocked ratio", json_num(&light["unblocked_ratio"]), 1.0, 1e-6);
    assert_eq!(light["blockers"], json!([]), "{prop}: unblocked blockers");
    assert!(light["samples"].as_u64().unwrap_or(0) > 0);
    assert!(issues_with_code(&targets, "support_gap").is_empty());
    assert!(issues_with_code(&targets, "light_blocked").is_empty());

    // Floating, tolerance, penetrating.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = s.object("Floor")?
    let _ = f.at(0.0, 0.0, -1.0)?
}
"#,
        false,
        &[],
        prop,
    );
    let floating = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        prop,
    );
    assert_eq!(floating["targets"][0]["state"], "floating");
    near(prop, "floating clearance", json_num(&floating["targets"][0]["clearance"]), 0.5, 1e-6);
    let gap_issue = issues_with_code(&floating, "support_gap");
    assert_eq!(gap_issue.len(), 1, "{prop}: support_gap issue");
    assert_eq!(gap_issue[0]["severity"], "warning");
    assert_eq!(gap_issue[0]["object"], "Cube");
    let loose = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Floor", "tolerance": 0.6}]}),
        prop,
    );
    assert_eq!(loose["targets"][0]["state"], "resting", "{prop}: loose tolerance resting");
    let tight = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Floor", "tolerance": 0.1}]}),
        prop,
    );
    assert_eq!(tight["targets"][0]["state"], "floating", "{prop}: tight tolerance floating");

    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = s.object("Floor")?
    let _ = f.at(0.0, 0.0, -0.25)?
}
"#,
        false,
        &[],
        prop,
    );
    let sinking = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        prop,
    );
    assert_eq!(sinking["targets"][0]["state"], "penetrating");
    near(prop, "penetration", json_num(&sinking["targets"][0]["penetration"]), 0.25, 1e-6);
    let penetration_issue = issues_with_code(&sinking, "support_penetration");
    assert_eq!(penetration_issue.len(), 1);
    assert_eq!(penetration_issue[0]["severity"], "warning");
    assert_eq!(penetration_issue[0]["object"], "Cube");

    // Blocked light by a wide sheet between light and cube.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Floor")?.at(0.0, 0.0, -0.5)?
    let _ = s.plane("Shade", 40.0, 40.0)?.at(0.0, 0.0, 2.5)?
}
"#,
        false,
        &[],
        prop,
    );
    let blocked = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
        prop,
    );
    let light = &blocked["targets"][0];
    assert_eq!(light["state"], "measured");
    near(prop, "blocked ratio", json_num(&light["unblocked_ratio"]), 0.0, 1e-6);
    assert_eq!(
        light["blockers"],
        json!([{"name": "Shade", "ratio": 1.0}]),
        "{prop}: light blockers"
    );
    let blocked_issue = issues_with_code(&blocked, "light_blocked");
    assert_eq!(blocked_issue.len(), 1, "{prop}: light_blocked issue");
    assert_eq!(blocked_issue[0]["severity"], "warning");

    // Hidden support is unknown.
    run_script(
        &sb,
        "t06",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = s.object("Floor")?
    let _ = f.set_hidden(true)?
}
"#,
        false,
        &[],
        prop,
    );
    let unknown_support = inspect(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        prop,
    );
    let target = &unknown_support["targets"][0];
    assert_eq!(target["state"], "unknown", "{prop}: hidden support unknown");
    let reasons: Vec<&str> = target["reasons"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    assert!(
        reasons.contains(&"support:not_rendered"),
        "{prop}: hidden support reasons {reasons:?}"
    );
    let unknown_issues = issues_with_code(&unknown_support, "target_unknown");
    assert_eq!(unknown_issues.len(), 1, "{prop}: target_unknown issue");
    assert_eq!(unknown_issues[0]["severity"], "info");

    // Target refusal errors.
    let err = inspect_err(
        &sb,
        "t06",
        "scene.validate",
        json!({"targets": [{"subject": "Cube", "support": "Table"}]}),
        prop,
    );
    expect_code(&err, "NOT_FOUND", prop);
    for params in [
        json!({"targets": [{"subject": "Cube", "light": "Camera"}]}),
        json!({"targets": [{"subject": "Cube", "support": "Cube", "light": "Light"}]}),
        json!({"targets": [{"subject": "Cube", "light": "Light", "tolerance": 0.1}]}),
        json!({"targets": [{"subject": "Cube"}]}),
    ] {
        let err = inspect_err(&sb, "t06", "scene.validate", params, prop);
        expect_code(&err, "VALIDATION_ERROR", prop);
    }
    let frame_after = inspect(&sb, "t06", "scene.inspect", json!({}), prop)["frame_current"].clone();
    assert_eq!(frame_before, frame_after, "{prop}: validate changed scene frame");
}

// ---------------------------------------------------------------------------
// P-BB-06-10: save/reopen roundtrip PBT
// ---------------------------------------------------------------------------

/// P-BB-06-10: a random parented TRS chain saved with save_blend_current and
/// opened through session.open preserves object types, parents, local TRS,
/// world matrices and bounds.
#[test]
fn p_bb_06_13_save_reopen_roundtrip() {
    let prop = "P-BB-06-10";
    let sb = Sandbox::new("t06-p13").expect("sandbox");
    let script = trs_chain_script(Some("roundtrip.blend"));
    let trs = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
            )),
        ))
    };
    bb_property(
        "P-BB-06-10",
        8,
        gens::tuple((trs(), trs(), trs())),
        |_cx, (sa, sbv, sc)| {
            type TrsTuple = ((f32, f32, f32), (f32, f32, f32), (f32, f32, f32));
            let decode = |slot: &TrsTuple| {
                (
                    [r4(slot.0.0), r4(slot.0.1), r4(slot.0.2)],
                    [r4(slot.1.0), r4(slot.1.1), r4(slot.1.2)],
                    [r4(slot.2.0), r4(slot.2.1), r4(slot.2.2)],
                )
            };
            let mut args = Vec::new();
            for (prefix, slot) in [("a", sa), ("b", sbv), ("c", sc)] {
                let (loc, rot, scale) = decode(&slot);
                let values = [
                    loc[0], loc[1], loc[2], rot[0], rot[1], rot[2], scale[0], scale[1], scale[2],
                ];
                for (index, value) in values.into_iter().enumerate() {
                    args.push(arg_f(&format!("{prefix}{index}"), value));
                }
            }
            let blend = sb.path("roundtrip.blend");
            let _ = fs::remove_file(&blend);
            run_script(&sb, "t06", &script, true, &args, prop);
            assert!(
                read_blend(&blend).is_ok(),
                "P-BB-06-10: written .blend must be readable"
            );
            let path = blend.to_string_lossy().into_owned();
            let opened = inspect(
                &sb,
                "t06r",
                "session.open",
                json!({"path": path}),
                prop,
            );
            prop_assert_eq!(opened["object_count"].as_i64(), Some(3), "P-BB-06-10: opened object count");
            let before = inspect(
                &sb,
                "t06",
                "scene.object_inspect",
                json!({"objects": ["A", "B", "C"], "frames": [1]}),
                prop,
            );
            let after = inspect(
                &sb,
                "t06r",
                "scene.object_inspect",
                json!({"objects": ["A", "B", "C"], "frames": [1]}),
                prop,
            );
            let before_objs = before["frames"][0]["objects"].as_array().expect("before");
            let after_objs = after["frames"][0]["objects"].as_array().expect("after");
            prop_assert_eq!(before_objs.len(), 3);
            prop_assert_eq!(after_objs.len(), 3);
            for (b, a) in before_objs.iter().zip(after_objs) {
                for key in ["name", "type", "parent"] {
                    prop_assert_eq!(
                        &a[key],
                        &b[key],
                        "P-BB-06-10: reopened {key} for {}",
                        b["name"]
                    );
                }
                for key in ["location", "rotation_euler", "scale", "local_location"] {
                    for axis in 0..3 {
                        let got = json_num(&a[key][axis]);
                        let want = json_num(&b[key][axis]);
                        prop_assert!(
                            (got - want).abs() <= 1e-3,
                            "P-BB-06-10: reopened {key}[{axis}] for {}: got {got} want {want}",
                            b["name"]
                        );
                    }
                }
                for r in 0..4 {
                    for c in 0..4 {
                        let got = json_num(&a["matrix_world"][r][c]);
                        let want = json_num(&b["matrix_world"][r][c]);
                        prop_assert!(
                            (got - want).abs() <= 1e-4,
                            "P-BB-06-10: reopened matrix[{r}][{c}] for {}",
                            b["name"]
                        );
                    }
                }
                for axis in 0..3 {
                    for bound in ["min", "max"] {
                        let got = json_num(&a["world_bbox"][bound][axis]);
                        let want = json_num(&b["world_bbox"][bound][axis]);
                        prop_assert!(
                            (got - want).abs() <= 1e-3,
                            "P-BB-06-10: reopened bbox {bound}[{axis}] for {}",
                            b["name"]
                        );
                    }
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06-10 / P-BB-06-5: save/reopen data sharing, constraints, instances
// ---------------------------------------------------------------------------

/// P-BB-06-10 / P-BB-06-5: save+reopen preserves parent links, hide flags,
/// material slots, constraints, instance/point clouds and duplicate/instance
/// datablock sharing (verified through an in-place mesh update after reopen).
#[test]
fn p_bb_06_14_save_reopen_data_sharing_constraints_instances() {
    let prop = "P-BB-06-10";
    let sb = Sandbox::new("t06-p14").expect("sandbox");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let o = s.box("Orig", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.4)?.mat(paint)?
    let _ = o.duplicate("Dup")?
    let _ = o.instance("Inst")?
    let c = s.box("Child", 1.0, 1.0, 1.0)?.at(0.0, 1.0, 0.0)?
    let _ = c.parent(o)?
    let f = s.box("Follower", 1.0, 1.0, 1.0)?.at(4.0, 1.0, 0.0)?
    let _ = f.constraint(.CopyTransforms, o, 0.75)?
    let h = s.box("Hidden", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?
    let _ = h.set_hidden(true)?
    let _ = s.instances("Cloud", o, [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])?
    let _ = s.point_cloud("Dust", [0.0, 0.0, 1.0, 1.0, 2.0, 3.0], [0.05, 0.1])?
    s.save_blend_current("full.blend")?
}
"#;
    run_script(&sb, "t06", script, true, &[], prop);
    let blend = sb.path("full.blend");
    let info = read_blend(&blend).expect("blend oracle");
    assert!(info.block_count > 0, "{prop}: blend block count");
    assert!(info.has_endb, "{prop}: blend ENDB marker");
    let path = blend.to_string_lossy().into_owned();
    let opened = inspect(
        &sb,
        "t06r",
        "session.open",
        json!({"path": path}),
        prop,
    );
    assert_eq!(opened["object_count"], 8, "{prop}: reopened object count");

    let names = [
        "Orig", "Dup", "Inst", "Child", "Follower", "Hidden", "Cloud", "Dust",
    ];
    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    let reopened_overview = inspect(&sb, "t06r", "scene.inspect", json!({}), prop);
    for key in ["objects_total", "counts", "collections"] {
        assert_eq!(
            reopened_overview[key], overview[key],
            "{prop}: reopened overview {key}"
        );
    }
    assert_eq!(overview["counts"]["MESH"], 6);
    assert_eq!(overview["counts"]["POINTCLOUD"], 2);

    for name in names {
        let before = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        let after = inspect(
            &sb,
            "t06r",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        for key in ["name", "type", "parent", "hide_render", "hide_viewport"] {
            assert_eq!(after[key], before[key], "{prop}: reopened {key} of {name}");
        }
        assert_eq!(after["materials"], before["materials"], "{prop}: {name} materials");
        assert_eq!(after["mesh"], before["mesh"], "{prop}: {name} mesh");
        let before_constraints = before["constraints"].as_array().expect("constraints");
        let after_constraints = after["constraints"].as_array().expect("constraints");
        assert_eq!(
            after_constraints.len(),
            before_constraints.len(),
            "{prop}: {name} constraint count"
        );
        for (a, b) in after_constraints.iter().zip(before_constraints) {
            for key in ["type", "target", "influence", "mute"] {
                assert_eq!(a[key], b[key], "{prop}: {name} constraint {key}");
            }
        }
        if before["transform"].is_object() {
            for key in ["location", "rotation_euler", "scale"] {
                for axis in 0..3 {
                    near(
                        prop,
                        &format!("{name} transform {key} axis {axis}"),
                        json_num(&after["transform"][key][axis]),
                        json_num(&before["transform"][key][axis]),
                        1e-4,
                    );
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    let got = json_num(&after["world_matrix"][r][c]);
                    let want = json_num(&before["world_matrix"][r][c]);
                    assert!(
                        (got - want).abs() <= 1e-3,
                        "{prop}: {name} matrix[{r}][{c}] got {got} want {want}"
                    );
                }
            }
        }
    }
    let follower = inspect(
        &sb,
        "t06r",
        "scene.object_inspect",
        json!({"name": "Follower"}),
        prop,
    );
    assert_eq!(follower["constraints"][0]["type"], "COPY_TRANSFORMS");
    assert_eq!(follower["constraints"][0]["target"], "Orig");
    near(
        prop,
        "reopened Follower influence",
        json_num(&follower["constraints"][0]["influence"]),
        0.75,
        1e-5,
    );
    let hidden = inspect(
        &sb,
        "t06r",
        "scene.object_inspect",
        json!({"name": "Hidden"}),
        prop,
    );
    assert_eq!(hidden["hide_render"], true);
    assert_eq!(hidden["hide_viewport"], true);
    let child = inspect(
        &sb,
        "t06r",
        "scene.object_inspect",
        json!({"name": "Child"}),
        prop,
    );
    assert_eq!(child["parent"], "Orig");

    // Shared mesh survives reopen while the duplicate stays independent.
    let update = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("Orig")?
    let _ = o.update_mesh([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?
}
"#;
    run_script(&sb, "t06r", update, false, &[], prop);
    let counts = |name: &str| {
        let detail = inspect(
            &sb,
            "t06r",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        (
            detail["mesh"]["vertices"].as_u64().unwrap_or(0),
            detail["mesh"]["polygons"].as_u64().unwrap_or(0),
        )
    };
    assert_eq!(counts("Orig"), (4, 4), "{prop}: reopened Orig updated");
    assert_eq!(counts("Inst"), (4, 4), "{prop}: reopened shared instance");
    assert_eq!(counts("Dup"), (8, 12), "{prop}: reopened independent duplicate");
    assert_eq!(counts("Child"), (8, 12), "{prop}: reopened Child untouched");
}

// ---------------------------------------------------------------------------
// P-BB-06-1 / P-BB-06-11: special and unicode names
// ---------------------------------------------------------------------------

/// P-BB-06-11: unicode, punctuation, whitespace, long and duplicate object
/// names round-trip through Blood, inspect, object_inspect, overlaps and
/// save+reopen; long names truncate at the ID name limit and duplicates get
/// numeric suffixes.
#[test]
fn p_bb_06_15_special_unicode_boundary_names() {
    let prop = "P-BB-06-11";
    let sb = Sandbox::new("t06-p15").expect("sandbox");
    let names = [
        "Café_立方体_Ω".to_owned(),
        "A B-C.D".to_owned(),
        "quote'and\"double".to_owned(),
        "semi;colon(paren)[bracket]".to_owned(),
        "emoji_🎲_ok".to_owned(),
        " spaced name ".to_owned(),
    ];
    let long_name = format!("Long_{}", "é_".repeat(100));
    let mut boundary = 255usize.min(long_name.len());
    while !long_name.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let expected_long = long_name[..boundary].to_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n0 = baku.arg_str("n0", "A")
    let n1 = baku.arg_str("n1", "B")
    let n2 = baku.arg_str("n2", "C")
    let n3 = baku.arg_str("n3", "D")
    let n4 = baku.arg_str("n4", "E")
    let n5 = baku.arg_str("n5", "F")
    let nlong = baku.arg_str("nlong", "L")
    let _ = s.box(n0, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
    let _ = s.box(n1, 1.0, 1.0, 1.0)?.at(0.25, 0.0, 0.0)?
    let _ = s.box(n2, 1.0, 1.0, 1.0)?.at(4.0, 0.0, 0.0)?
    let _ = s.box(n3, 1.0, 1.0, 1.0)?.at(6.0, 0.0, 0.0)?
    let _ = s.box(n4, 1.0, 1.0, 1.0)?.at(8.0, 0.0, 0.0)?
    let _ = s.box(n5, 1.0, 1.0, 1.0)?.at(10.0, 0.0, 0.0)?
    let _ = s.box(nlong, 1.0, 1.0, 1.0)?.at(12.0, 0.0, 0.0)?
    let _ = s.box("Dup", 1.0, 1.0, 1.0)?.at(14.0, 0.0, 0.0)?
    let _ = s.box("Dup", 1.0, 1.0, 1.0)?.at(16.0, 0.0, 0.0)?
    s.save_blend_current("names.blend")?
}
"#;
    let mut args: Vec<(String, String)> = names
        .iter()
        .enumerate()
        .map(|(index, name)| arg_s(&format!("n{index}"), name))
        .collect();
    args.push(arg_s("nlong", &long_name));
    run_script(&sb, "t06", script, true, &args, prop);

    let expected_names: Vec<String> = names
        .iter()
        .cloned()
        .chain(std::iter::once(expected_long))
        .chain(["Dup".to_owned(), "Dup.001".to_owned()])
        .collect();
    let overview = inspect(&sb, "t06", "scene.inspect", json!({}), prop);
    assert_eq!(overview["objects_total"], 9, "{prop}: object count");
    assert_eq!(overview["counts"]["MESH"], 9, "{prop}: mesh count");
    let rows = inspect(
        &sb,
        "t06",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    let row_names: Vec<String> = rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|row| row["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(row_names, expected_names, "{prop}: special names round-trip");
    for name in &expected_names {
        let detail = inspect(
            &sb,
            "t06",
            "scene.object_inspect",
            json!({"name": name}),
            prop,
        );
        assert_eq!(detail["name"], name.as_str(), "{prop}: detail name {name}");
        assert_eq!(detail["type"], "MESH", "{prop}: detail type {name}");
    }

    let overlaps = inspect(&sb, "t06", "scene.overlaps", json!({}), prop);
    assert_eq!(overlaps["objects_checked"], 9, "{prop}: all objects checked");
    assert_eq!(overlaps["overlap_count"], 1, "{prop}: only first pair overlaps");
    let pairs = overlaps["pairs"].as_array().expect("pairs");
    assert_eq!(pairs[0]["a"], names[0].as_str());
    assert_eq!(pairs[0]["b"], names[1].as_str());
    let against = inspect(
        &sb,
        "t06",
        "scene.overlaps",
        json!({"objects": [names[0]], "against": [names[1]]}),
        prop,
    );
    assert_eq!(against["overlap_count"], 1, "{prop}: unicode against overlap");

    let blend = sb.path("names.blend");
    let path = blend.to_string_lossy().into_owned();
    let opened = inspect(
        &sb,
        "t06r",
        "session.open",
        json!({"path": path}),
        prop,
    );
    assert_eq!(opened["object_count"], 9, "{prop}: reopened name count");
    let reopened = inspect(
        &sb,
        "t06r",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    let reopened_names: Vec<String> = reopened["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|row| row["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(
        reopened_names, expected_names,
        "{prop}: reopened special names preserved"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06-G1: GPU workbench render oracle for hierarchy and visibility
// ---------------------------------------------------------------------------

/// P-BB-06-G1: rendering a parented hierarchy and an equivalent baked scene
/// produces matching pixels, and hiding the child removes its pixels.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_06_16_render_hierarchy_visibility_oracle() {
    let prop = "P-BB-06-G1";
    require_gpu(prop);
    let sb = Sandbox::new_gpu("t06-p16").expect("gpu sandbox");
    let root = sb.work_dir.to_string_lossy().into_owned();
    let parent_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.6)?
    let c = s.box("C", 0.5, 0.5, 0.5)?.at(1.0, 0.0, 0.0)?
    let _ = c.parent(p)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0) })?
}
"#;
    let cos = 0.6f64.cos();
    let sin = 0.6f64.sin();
    let baked_script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let _ = s.box("P", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.6)?
    let _ = s.box("C", 0.5, 0.5, 0.5)?.at({cos:.6}, {sin:.6}, 0.0)?.rot(0.0, 0.0, 0.6)?
    s.shot(baku.Shot {{ frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0) }})?
}}
"#
    );
    let hidden_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.6)?
    let c = s.box("C", 0.5, 0.5, 0.5)?.at(1.0, 0.0, 0.0)?
    let _ = c.parent(p)?
    let _ = c.set_hidden(true)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0) })?
}
"#;
    let render = |label: &str, script: &str| {
        let png = sb.path(format!("{label}.png"));
        let png_s = png.to_string_lossy().into_owned();
        let out = sb
            .run_blood(
                "t06",
                script,
                &[
                    "--root",
                    &root,
                    "--reset",
                    "--preset",
                    "workbench",
                    "--size",
                    "96x96",
                    "--render",
                    &png_s,
                ],
            )
            .expect("spawn render");
        out.assert_ok(prop);
        png
    };
    let parent_png = render("parent", parent_script);
    let parent_img = ba_tear_bb::oracles::read_image(&parent_png).expect("parent png");
    assert_eq!(parent_img.width, 96, "{prop}: render width");
    assert_eq!(parent_img.height, 96, "{prop}: render height");
    assert!(
        parent_img.non_black_frac > 0.005,
        "{prop}: parent render is blank"
    );
    let baked_png = render("baked", &baked_script);
    let baked_img = ba_tear_bb::oracles::read_image(&baked_png).expect("baked png");
    let diff = ba_tear_bb::oracles::image_diff(&parent_img, &baked_img).expect("image diff");
    assert!(
        diff.mae <= 2.0,
        "{prop}: parented and baked renders differ: mae={} changed={}",
        diff.mae,
        diff.changed_frac
    );
    let hidden_png = render("hidden", hidden_script);
    let hidden_img = ba_tear_bb::oracles::read_image(&hidden_png).expect("hidden png");
    let hidden_diff =
        ba_tear_bb::oracles::image_diff(&parent_img, &hidden_img).expect("hidden diff");
    assert!(
        hidden_diff.changed_frac > 0.001 && hidden_diff.mae > 0.01,
        "{prop}: hiding child did not change pixels: changed={} mae={}",
        hidden_diff.changed_frac,
        hidden_diff.mae
    );
}
