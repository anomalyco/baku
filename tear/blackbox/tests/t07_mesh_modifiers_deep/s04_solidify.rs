use ba_tear_bb::bb_property;
use crate::common::{
    arg_b, arg_f, arg_u, inspect_mesh, inspect_object, json_num, json_vec3, near, near_rel, rpc_ok,
    run_blood, run_blood_err, vec3_near,
};
use ba_tear_bb::Sandbox;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const P1: &str = "P-BB-07D-S04-1";
const P2: &str = "P-BB-07D-S04-2";
const P3: &str = "P-BB-07D-S04-3";
const P4: &str = "P-BB-07D-S04-4";
const P5: &str = "P-BB-07D-S04-5";
const P6: &str = "P-BB-07D-S04-6";

const SOLID_PLANE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = baku.arg_f32("t", 0.2)
    let w = baku.arg_f32("w", 1.0)
    let h = baku.arg_f32("h", 1.0)
    let mneg = s.plane("MNeg", w, h)?
    let _ = mneg.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: -1.0 })?
    let mzero = s.plane("MZero", w, h)?
    let _ = mzero.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 0.0 })?
    let mpos = s.plane("MPos", w, h)?
    let _ = mpos.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 1.0 })?
    let rimoff = s.plane("RimOff", w, h)?
    let _ = rimoff.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 0.0, flags: 1u32 })?
    let setrimoff = s.plane("SetRimOff", w, h)?
    let _ = setrimoff.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 0.0 })?
    let _ = setrimoff.set_modifier_param("Sol", "use_rim", 0.0)?
    let direct = s.plane("Direct", w, h)?
    let _ = direct.solidify(t, -1.0)?
    let def = s.plane("Default", w, h)?
    let _ = def.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: 0.0, param1: 0.0 })?
}
"#;

const SOLID_CUBE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = baku.arg_f32("t", 0.1)
    let plain = s.box("Plain", 1.0, 1.0, 1.0)?
    let _ = plain.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: -1.0 })?
    let even = s.box("Even", 1.0, 1.0, 1.0)?
    let _ = even.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: -1.0 })?
    let _ = even.set_modifier_param("Sol", "use_even_offset", 1.0)?
    let flip = s.box("Flip", 1.0, 1.0, 1.0)?
    let _ = flip.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: -1.0 })?
    let _ = flip.set_modifier_param("Sol", "use_flip_normals", 1.0)?
    let both = s.box("EvenFlip", 1.0, 1.0, 1.0)?
    let _ = both.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: -1.0 })?
    let _ = both.set_modifier_param("Sol", "use_even_offset", 1.0)?
    let _ = both.set_modifier_param("Sol", "use_flip_normals", 1.0)?
}
"#;

const SOLID_L_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = baku.arg_f32("t", 0.2)
    let plain = s.mesh("LPlain", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32, 1u32, 0u32, 4u32, 1u32, 4u32, 5u32])?
    let _ = plain.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 0.0 })?
    let even = s.mesh("LEven", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32, 1u32, 0u32, 4u32, 1u32, 4u32, 5u32])?
    let _ = even.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: 0.0 })?
    let _ = even.set_modifier_param("Sol", "use_even_offset", 1.0)?
}
"#;

const SOLID_LIFE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_u32("step", 0u32)
    let t = baku.arg_f32("t", 0.2)
    let off = baku.arg_f32("off", -1.0)
    let even = baku.arg_bool("even", false)
    let flip = baku.arg_bool("flip", false)
    if step == 0u32 {
        let _ = s.box("SBox", 1.0, 1.0, 1.0)?
    } else if step == 1u32 {
        let o = s.object("SBox")?
        let _ = o.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: off })?
    } else if step == 2u32 {
        let o = s.object("SBox")?
        let _ = o.remove_modifier("Sol")?
    } else if step == 3u32 {
        let o = s.object("SBox")?
        let _ = o.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: off })?
        let _ = o.clear_modifiers()?
    } else if step == 5u32 {
        let o = s.object("SBox")?
        let _ = o.set_modifier_param("Sol", "thickness", t)?
        let _ = o.set_modifier_param("Sol", "offset", off)?
        if even {
            let _ = o.set_modifier_param("Sol", "use_even_offset", 1.0)?
        }
        if flip {
            let _ = o.set_modifier_param("Sol", "use_flip_normals", 1.0)?
        }
    } else if step == 6u32 {
        let o = s.object("SBox")?
        let _ = o.apply_modifiers()?
    }
}
"#;

const SOLID_ERR_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    if mode == 0u32 {
        let p = s.plane("Z", 1.0, 1.0)?
        let _ = p.solidify(0.0, 0.0)?
    } else if mode == 1u32 {
        let p = s.plane("R", 1.0, 1.0)?
        let _ = p.remove_modifier("NoSuch")?
    } else {
        let p = s.plane("S", 1.0, 1.0)?
        let _ = p.set_modifier_param("NoSuch", "thickness", 0.1)?
    }
}
"#;

const SOLID_PLANE_PBT_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w = baku.arg_f32("w", 1.0)
    let h = baku.arg_f32("h", 1.0)
    let t = baku.arg_f32("t", 0.1)
    let off = baku.arg_f32("off", 0.0)
    let flip = baku.arg_bool("flip", false)
    let p = s.plane("P", w, h)?
    let _ = p.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: off })?
    if flip {
        let _ = p.set_modifier_param("Sol", "use_flip_normals", 1.0)?
    }
}
"#;

const SOLID_GRID_PBT_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = baku.arg_f32("t", 0.1)
    let off = baku.arg_f32("off", 0.0)
    let rim_off = baku.arg_bool("rim_off", false)
    let flags = 0u32
    if rim_off {
        flags = 1u32
    }
    let grid = s.mesh("Grid", [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0], [0u32, 1u32, 4u32, 0u32, 4u32, 3u32, 1u32, 2u32, 5u32, 1u32, 5u32, 4u32, 3u32, 4u32, 7u32, 3u32, 7u32, 6u32, 4u32, 5u32, 8u32, 4u32, 8u32, 7u32])?
    let _ = grid.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: t, param1: off, flags: flags })?
}
"#;

struct Topo {
    watertight: bool,
    verts: i64,
    tris: i64,
    components: i64,
    boundary: i64,
    non_manifold: i64,
    genus: Option<i64>,
}

fn closed_topo(verts: i64, tris: i64, components: i64) -> Topo {
    Topo {
        watertight: true,
        verts,
        tris,
        components,
        boundary: 0,
        non_manifold: 0,
        genus: Some(0),
    }
}

fn open_topo(verts: i64, tris: i64, components: i64, boundary: i64) -> Topo {
    Topo {
        watertight: false,
        verts,
        tris,
        components,
        boundary,
        non_manifold: 0,
        genus: None,
    }
}

fn assert_topo(prop: &str, what: &str, mesh: &Value, want: Topo) {
    assert_eq!(
        mesh["watertight"].as_bool(),
        Some(want.watertight),
        "{prop}: {what}: watertight"
    );
    assert_eq!(
        mesh["vertices"].as_i64(),
        Some(want.verts),
        "{prop}: {what}: vertices"
    );
    assert_eq!(
        mesh["triangles"].as_i64(),
        Some(want.tris),
        "{prop}: {what}: triangles"
    );
    assert_eq!(
        mesh["connected_components"].as_i64(),
        Some(want.components),
        "{prop}: {what}: connected_components"
    );
    assert_eq!(
        mesh["boundary_edges"].as_i64(),
        Some(want.boundary),
        "{prop}: {what}: boundary_edges"
    );
    assert_eq!(
        mesh["non_manifold_edges"].as_i64(),
        Some(want.non_manifold),
        "{prop}: {what}: non_manifold_edges"
    );
    match want.genus {
        Some(g) => assert_eq!(mesh["genus"].as_i64(), Some(g), "{prop}: {what}: genus"),
        None => assert!(mesh["genus"].is_null(), "{prop}: {what}: genus must be null"),
    }
}

fn assert_bbox(
    prop: &str,
    what: &str,
    mesh: &Value,
    want_min: [f64; 3],
    want_max: [f64; 3],
    tol: f64,
) {
    let min = json_vec3(&mesh["bbox"]["min"]);
    let max = json_vec3(&mesh["bbox"]["max"]);
    vec3_near(prop, &format!("{what}.bbox.min"), min, want_min, tol);
    vec3_near(prop, &format!("{what}.bbox.max"), max, want_max, tol);
}

fn eval_positions(prop: &str, eval: &Value, object: &str) -> Vec<[f64; 3]> {
    let rows = eval["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate results missing"));
    let row = rows
        .iter()
        .find(|r| r["object"].as_str() == Some(object))
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate row missing for {object}"));
    assert_eq!(
        row["solver"].as_str(),
        Some("BLENDER"),
        "{prop}: {object}: solver"
    );
    let positions = row["positions"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {object}: positions missing"));
    let out: Vec<[f64; 3]> = positions.iter().map(json_vec3).collect();
    for (i, p) in out.iter().enumerate() {
        assert!(
            p.iter().all(|x| x.is_finite()),
            "{prop}: {object}: position {i} non-finite: {p:?}"
        );
    }
    out
}

fn min_abs_axis(positions: &[[f64; 3]], axis: usize) -> f64 {
    positions
        .iter()
        .map(|p| p[axis].abs())
        .fold(f64::INFINITY, f64::min)
}

fn count_axis_near(positions: &[[f64; 3]], axis: usize, want: f64, tol: f64) -> usize {
    positions
        .iter()
        .filter(|p| (p[axis] - want).abs() <= tol)
        .count()
}

fn has_point_near(positions: &[[f64; 3]], want: [f64; 3], tol: f64) -> bool {
    positions
        .iter()
        .any(|p| p.iter().zip(want.iter()).all(|(a, b)| (*a - *b).abs() <= tol))
}

fn assert_no_modifiers(sb: &Sandbox, session: &str, name: &str, prop: &str, what: &str) {
    let info = inspect_object(sb, session, name, prop);
    let mods = info["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: modifiers missing"));
    assert!(
        mods.is_empty(),
        "{prop}: {what}: expected no modifiers, got {mods:?}"
    );
}

fn assert_solidify_modifier(sb: &Sandbox, session: &str, name: &str, prop: &str) {
    let info = inspect_object(sb, session, name, prop);
    let mods = info["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: modifiers missing"));
    assert_eq!(mods.len(), 1, "{prop}: expected one modifier, got {mods:?}");
    assert_eq!(mods[0]["name"].as_str(), Some("Sol"), "{prop}: modifier name");
    assert_eq!(
        mods[0]["type"].as_str(),
        Some("SOLIDIFY"),
        "{prop}: modifier type"
    );
}

fn assert_base_box(sb: &Sandbox, session: &str, prop: &str, what: &str) {
    assert_no_modifiers(sb, session, "SBox", prop, what);
    let mesh = inspect_mesh(sb, session, "SBox", prop);
    assert_topo(prop, what, &mesh, closed_topo(8, 12, 1));
    assert_bbox(prop, what, &mesh, [-0.5; 3], [0.5; 3], 1e-4);
    near_rel(
        prop,
        &format!("{what} volume"),
        json_num(&mesh["signed_volume"]),
        1.0,
        1e-4,
        1e-5,
    );
}

#[test]
fn t07d_s04_plane_offsets_rim_and_direct_equivalence() {
    const PROP: &str = P1;
    const T: f64 = 0.2;
    const DEF_T: f64 = 0.02;
    let sb = Sandbox::new("t07-s04-1").expect("sandbox");
    let session = "t07-sol-1";
    let args = [arg_f("t", T), arg_f("w", 1.0), arg_f("h", 1.0)];
    let _ = run_blood(&sb, session, SOLID_PLANE_SCRIPT, true, &args, PROP);

    for (name, z_min, z_max) in [
        ("MNeg", -T, 0.0),
        ("MZero", -T * 0.5, T * 0.5),
        ("MPos", 0.0, T),
    ] {
        let mesh = inspect_mesh(&sb, session, name, PROP);
        assert_topo(PROP, name, &mesh, closed_topo(8, 12, 1));
        assert_bbox(
            PROP,
            name,
            &mesh,
            [-0.5, -0.5, z_min],
            [0.5, 0.5, z_max],
            1e-4,
        );
        near_rel(
            PROP,
            &format!("{name} volume"),
            json_num(&mesh["signed_volume"]),
            T,
            1e-4,
            1e-5,
        );
    }

    for name in ["RimOff", "SetRimOff"] {
        let mesh = inspect_mesh(&sb, session, name, PROP);
        assert_topo(PROP, name, &mesh, open_topo(8, 4, 2, 8));
        assert_bbox(
            PROP,
            name,
            &mesh,
            [-0.5, -0.5, -T * 0.5],
            [0.5, 0.5, T * 0.5],
            1e-4,
        );
        assert!(
            json_num(&mesh["signed_volume"]).is_finite(),
            "{PROP}: {name}: signed_volume must be finite"
        );
    }

    let direct = inspect_mesh(&sb, session, "Direct", PROP);
    assert_topo(PROP, "Direct", &direct, closed_topo(8, 12, 1));
    assert_bbox(
        PROP,
        "Direct",
        &direct,
        [-0.5, -0.5, -T],
        [0.5, 0.5, 0.0],
        1e-4,
    );
    near_rel(
        PROP,
        "Direct volume",
        json_num(&direct["signed_volume"]),
        T,
        1e-4,
        1e-5,
    );

    let default = inspect_mesh(&sb, session, "Default", PROP);
    assert_topo(PROP, "Default", &default, closed_topo(8, 12, 1));
    assert_bbox(
        PROP,
        "Default",
        &default,
        [-0.5, -0.5, -DEF_T * 0.5],
        [0.5, 0.5, DEF_T * 0.5],
        1e-4,
    );
    near_rel(
        PROP,
        "Default volume",
        json_num(&default["signed_volume"]),
        DEF_T,
        1e-4,
        1e-5,
    );
}

#[test]
fn t07d_s04_cube_even_offset_and_flip_normals() {
    const PROP: &str = P2;
    const T: f64 = 0.1;
    let sb = Sandbox::new("t07-s04-2").expect("sandbox");
    let session = "t07-sol-2";
    let args = [arg_f("t", T)];
    let _ = run_blood(&sb, session, SOLID_CUBE_SCRIPT, true, &args, PROP);

    let plain = inspect_mesh(&sb, session, "Plain", PROP);
    let even = inspect_mesh(&sb, session, "Even", PROP);
    let flip = inspect_mesh(&sb, session, "Flip", PROP);
    let even_flip = inspect_mesh(&sb, session, "EvenFlip", PROP);
    for (name, mesh) in [
        ("Plain", &plain),
        ("Even", &even),
        ("Flip", &flip),
        ("EvenFlip", &even_flip),
    ] {
        assert_topo(PROP, name, mesh, closed_topo(16, 24, 2));
        assert_bbox(PROP, name, mesh, [-0.5; 3], [0.5; 3], 1e-4);
    }

    let want_plain = 1.0 - (1.0 - 2.0 * T / 3.0_f64.sqrt()).powi(3);
    let want_even = 1.0 - (1.0 - 2.0 * T).powi(3);
    let plain_vol = json_num(&plain["signed_volume"]);
    let even_vol = json_num(&even["signed_volume"]);
    let flip_vol = json_num(&flip["signed_volume"]);
    let even_flip_vol = json_num(&even_flip["signed_volume"]);
    assert!(plain_vol > 0.0, "{PROP}: Plain volume must be positive");
    assert!(even_vol > 0.0, "{PROP}: Even volume must be positive");
    assert!(flip_vol < 0.0, "{PROP}: Flip volume must be negative");
    assert!(
        even_flip_vol < 0.0,
        "{PROP}: EvenFlip volume must be negative"
    );
    near_rel(PROP, "Plain volume", plain_vol, want_plain, 3e-3, 1e-6);
    near_rel(PROP, "Even volume", even_vol, want_even, 2e-3, 1e-6);
    near_rel(PROP, "Flip vs -Plain", flip_vol, -plain_vol, 2e-3, 1e-6);
    near_rel(
        PROP,
        "EvenFlip vs -Even",
        even_flip_vol,
        -even_vol,
        2e-3,
        1e-6,
    );

    let eval = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["Plain", "Even"], "solver": "BLENDER" }),
        PROP,
    );
    let plain_positions = eval_positions(PROP, &eval, "Plain");
    let even_positions = eval_positions(PROP, &eval, "Even");
    assert_eq!(
        plain_positions.len(),
        16,
        "{PROP}: Plain evaluated vertex count"
    );
    assert_eq!(
        even_positions.len(),
        16,
        "{PROP}: Even evaluated vertex count"
    );
    for axis in [0usize, 1, 2] {
        near(
            PROP,
            &format!("Plain inner min |axis {axis}|"),
            min_abs_axis(&plain_positions, axis),
            0.5 - T / 3.0_f64.sqrt(),
            1e-3,
        );
        near(
            PROP,
            &format!("Even inner min |axis {axis}|"),
            min_abs_axis(&even_positions, axis),
            0.5 - T,
            1e-3,
        );
    }
}

#[test]
fn t07d_s04_even_offset_keeps_folded_face_planes_parallel() {
    const PROP: &str = P3;
    const T: f64 = 0.2;
    let sb = Sandbox::new("t07-s04-3").expect("sandbox");
    let session = "t07-sol-3";
    let args = [arg_f("t", T)];
    let _ = run_blood(&sb, session, SOLID_L_SCRIPT, true, &args, PROP);

    let plain = inspect_mesh(&sb, session, "LPlain", PROP);
    let even = inspect_mesh(&sb, session, "LEven", PROP);
    for (name, mesh) in [("LPlain", &plain), ("LEven", &even)] {
        assert_topo(PROP, name, mesh, closed_topo(12, 20, 1));
        assert_bbox(
            PROP,
            name,
            mesh,
            [0.0, -T * 0.5, -T * 0.5],
            [1.0, 1.0, 1.0],
            1e-3,
        );
        let vol = json_num(&mesh["signed_volume"]);
        assert!(vol.is_finite() && vol > 0.0, "{PROP}: {name}: volume {vol}");
    }

    let eval = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["LPlain", "LEven"], "solver": "BLENDER" }),
        PROP,
    );
    let plain_positions = eval_positions(PROP, &eval, "LPlain");
    let even_positions = eval_positions(PROP, &eval, "LEven");
    assert_eq!(
        plain_positions.len(),
        12,
        "{PROP}: LPlain evaluated vertex count"
    );
    assert_eq!(
        even_positions.len(),
        12,
        "{PROP}: LEven evaluated vertex count"
    );

    near(
        PROP,
        "LEven count at z=t/2",
        count_axis_near(&even_positions, 2, T * 0.5, 1e-3) as f64,
        4.0,
        0.5,
    );
    near(
        PROP,
        "LEven count at y=t/2",
        count_axis_near(&even_positions, 1, T * 0.5, 1e-3) as f64,
        4.0,
        0.5,
    );
    near(
        PROP,
        "LPlain count at z=t/2",
        count_axis_near(&plain_positions, 2, T * 0.5, 1e-3) as f64,
        2.0,
        0.5,
    );
    near(
        PROP,
        "LPlain count at y=t/2",
        count_axis_near(&plain_positions, 1, T * 0.5, 1e-3) as f64,
        2.0,
        0.5,
    );
    assert!(
        has_point_near(&even_positions, [0.0, T * 0.5, T * 0.5], 1e-3),
        "{PROP}: LEven missing crease vertex at (0, t/2, t/2)"
    );
    assert!(
        has_point_near(&even_positions, [1.0, T * 0.5, T * 0.5], 1e-3),
        "{PROP}: LEven missing crease vertex at (1, t/2, t/2)"
    );
    let crease = T / (2.0 * std::f64::consts::SQRT_2);
    assert!(
        has_point_near(&plain_positions, [0.0, crease, crease], 1e-3),
        "{PROP}: LPlain missing non-even crease vertex at (0, t/(2*sqrt2), t/(2*sqrt2))"
    );
    assert!(
        !has_point_near(&plain_positions, [0.0, T * 0.5, T * 0.5], 1e-3),
        "{PROP}: LPlain unexpectedly has even-offset crease vertex"
    );
}

#[test]
fn t07d_s04_modifier_lifecycle_and_errors() {
    const PROP: &str = P4;
    let sb = Sandbox::new("t07-s04-4").expect("sandbox");
    let session = "t07-sol-4";

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        true,
        &[arg_u("step", 0)],
        PROP,
    );
    assert_base_box(&sb, session, PROP, "init");

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[
            arg_u("step", 1),
            arg_f("t", 0.2),
            arg_f("off", -1.0),
        ],
        PROP,
    );
    assert_solidify_modifier(&sb, session, "SBox", PROP);
    let added = inspect_mesh(&sb, session, "SBox", PROP);
    assert_topo(PROP, "after add", &added, closed_topo(16, 24, 2));
    assert_bbox(
        PROP,
        "after add",
        &added,
        [-0.5; 3],
        [0.5; 3],
        1e-4,
    );
    let want_added = 1.0 - (1.0 - 2.0 * 0.2 / 3.0_f64.sqrt()).powi(3);
    near_rel(
        PROP,
        "after add volume",
        json_num(&added["signed_volume"]),
        want_added,
        3e-3,
        1e-6,
    );

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[arg_u("step", 2)],
        PROP,
    );
    assert_base_box(&sb, session, PROP, "after remove");

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[
            arg_u("step", 3),
            arg_f("t", 0.2),
            arg_f("off", -1.0),
        ],
        PROP,
    );
    assert_base_box(&sb, session, PROP, "after add+clear");

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[
            arg_u("step", 1),
            arg_f("t", 0.3),
            arg_f("off", -1.0),
        ],
        PROP,
    );
    assert_solidify_modifier(&sb, session, "SBox", PROP);
    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[
            arg_u("step", 5),
            arg_f("t", 0.3),
            arg_f("off", -1.0),
            arg_b("even", true),
            arg_b("flip", false),
        ],
        PROP,
    );
    assert_solidify_modifier(&sb, session, "SBox", PROP);
    let even = inspect_mesh(&sb, session, "SBox", PROP);
    assert_topo(PROP, "after set even", &even, closed_topo(16, 24, 2));
    let want_even = 1.0 - (1.0_f64 - 2.0 * 0.3).powi(3);
    near_rel(
        PROP,
        "even volume",
        json_num(&even["signed_volume"]),
        want_even,
        2e-3,
        1e-6,
    );

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[
            arg_u("step", 5),
            arg_f("t", 0.3),
            arg_f("off", -1.0),
            arg_b("even", true),
            arg_b("flip", true),
        ],
        PROP,
    );
    let flipped = inspect_mesh(&sb, session, "SBox", PROP);
    assert_topo(PROP, "after flip", &flipped, closed_topo(16, 24, 2));
    near_rel(
        PROP,
        "flipped volume",
        json_num(&flipped["signed_volume"]),
        -want_even,
        2e-3,
        1e-6,
    );

    let _ = run_blood(
        &sb,
        session,
        SOLID_LIFE_SCRIPT,
        false,
        &[arg_u("step", 6)],
        PROP,
    );
    assert_no_modifiers(&sb, session, "SBox", PROP, "after apply");
    let applied = inspect_mesh(&sb, session, "SBox", PROP);
    assert_topo(PROP, "after apply", &applied, closed_topo(16, 24, 2));
    near_rel(
        PROP,
        "applied volume",
        json_num(&applied["signed_volume"]),
        -want_even,
        2e-3,
        1e-6,
    );

    for mode in 0u32..3u32 {
        let out = run_blood_err(
            &sb,
            session,
            SOLID_ERR_SCRIPT,
            true,
            &[arg_u("mode", mode)],
            PROP,
        );
        assert!(!out.success(), "{PROP}: error mode {mode} unexpectedly succeeded");
    }
}

#[test]
fn t07d_s04_pbt_plane_offset_and_flip() {
    const PROP: &str = P5;
    let sb = Sandbox::new("t07-s04-5").expect("sandbox");
    let session = "t07-sol-p5";
    bb_property(
        PROP,
        7,
        gens::tuple((
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.05..=0.4),
            gens::u32_range(0..=2),
            gens::bool(),
        )),
        |_cx, val| {
            let (w, h, t, off_idx, flip) = val;
            let w = f64::from(w);
            let h = f64::from(h);
            let t = f64::from(t);
            let off = match off_idx {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            };
            let (z_min, z_max) = match off_idx {
                0 => (-t, 0.0),
                1 => (-t * 0.5, t * 0.5),
                _ => (0.0, t),
            };
            let args = [
                arg_f("w", w),
                arg_f("h", h),
                arg_f("t", t),
                arg_f("off", off),
                arg_b("flip", flip),
            ];
            let _ = run_blood(&sb, session, SOLID_PLANE_PBT_SCRIPT, true, &args, PROP);
            let mesh = inspect_mesh(&sb, session, "P", PROP);
            assert_topo(PROP, "plane", &mesh, closed_topo(8, 12, 1));
            assert_bbox(
                PROP,
                "plane",
                &mesh,
                [-w * 0.5, -h * 0.5, z_min],
                [w * 0.5, h * 0.5, z_max],
                1e-4,
            );
            let want_vol = if flip { -w * h * t } else { w * h * t };
            near_rel(
                PROP,
                "plane volume",
                json_num(&mesh["signed_volume"]),
                want_vol,
                1e-4,
                1e-5,
            );
        },
    )
    .check();
}

#[test]
fn t07d_s04_pbt_grid_rim_toggle() {
    const PROP: &str = P6;
    let sb = Sandbox::new("t07-s04-6").expect("sandbox");
    let session = "t07-sol-p6";
    bb_property(
        PROP,
        7,
        gens::tuple((
            gens::f32_range(0.05..=0.4),
            gens::u32_range(0..=2),
            gens::bool(),
        )),
        |_cx, val| {
            let (t, off_idx, rim) = val;
            let t = f64::from(t);
            let off = match off_idx {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            };
            let (z_min, z_max) = match off_idx {
                0 => (-t, 0.0),
                1 => (-t * 0.5, t * 0.5),
                _ => (0.0, t),
            };
            let args = [
                arg_f("t", t),
                arg_f("off", off),
                arg_b("rim_off", !rim),
            ];
            let _ = run_blood(&sb, session, SOLID_GRID_PBT_SCRIPT, true, &args, PROP);
            let mesh = inspect_mesh(&sb, session, "Grid", PROP);
            assert_bbox(
                PROP,
                "grid",
                &mesh,
                [0.0, 0.0, z_min],
                [1.0, 1.0, z_max],
                1e-4,
            );
            if rim {
                assert_topo(PROP, "grid rim", &mesh, closed_topo(18, 32, 1));
                near_rel(
                    PROP,
                    "grid rim volume",
                    json_num(&mesh["signed_volume"]),
                    t,
                    1e-4,
                    1e-5,
                );
            } else {
                assert_topo(PROP, "grid no rim", &mesh, open_topo(18, 16, 2, 16));
                assert!(
                    json_num(&mesh["signed_volume"]).is_finite(),
                    "{PROP}: grid no rim signed_volume must be finite"
                );
            }
        },
    )
    .check();
}
