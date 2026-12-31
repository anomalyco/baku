//! Seeded property-based tests for the pure-Rust `ba-shape` interface (P-SH-1..P-SH-5).
//! Migrated from the removed Psychoscript VM directly onto `ba_shape` and `NativeEngine`
//! with identical trial counts and strict watertight/volume/round-trip assertions.
use ba_core::dom::{Kind, NativeEngine, mesh::MeshGeometry};
use ba_shape::{
    Geometry,
    shape::{bounds, modify, placement, solids},
};
use glam::DVec3;
use serde_json::json;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
    fn usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
}

#[derive(Debug)]
struct MeshStats {
    watertight: bool,
    volume: f64,
}

fn stats(g: &Geometry) -> MeshStats {
    if g.positions.is_empty() || g.indices.is_empty() {
        return MeshStats {
            watertight: false,
            volume: 0.0,
        };
    }
    if g.positions.iter().flatten().any(|v| !v.is_finite()) {
        return MeshStats {
            watertight: false,
            volume: f64::NAN,
        };
    }
    let mut directed: HashMap<(u32, u32), usize> = HashMap::with_capacity(g.indices.len() * 3);
    let mut six_vol = 0.0_f64;
    let mut degenerate = false;
    for &[a, b, c] in &g.indices {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= g.positions.len() || ib >= g.positions.len() || ic >= g.positions.len() {
            return MeshStats {
                watertight: false,
                volume: 0.0,
            };
        }
        let pa = DVec3::new(
            g.positions[ia][0] as f64,
            g.positions[ia][1] as f64,
            g.positions[ia][2] as f64,
        );
        let pb = DVec3::new(
            g.positions[ib][0] as f64,
            g.positions[ib][1] as f64,
            g.positions[ib][2] as f64,
        );
        let pc = DVec3::new(
            g.positions[ic][0] as f64,
            g.positions[ic][1] as f64,
            g.positions[ic][2] as f64,
        );
        if a == b || b == c || c == a || (pb - pa).cross(pc - pa).length_squared() <= 1e-30 {
            degenerate = true;
        }
        six_vol += pa.dot(pb.cross(pc));
        *directed.entry((a, b)).or_insert(0) += 1;
        *directed.entry((b, c)).or_insert(0) += 1;
        *directed.entry((c, a)).or_insert(0) += 1;
    }
    let closed_oriented = directed
        .iter()
        .all(|(&(u, v), &cnt)| cnt == 1 && directed.get(&(v, u)) == Some(&1));
    MeshStats {
        watertight: !degenerate && closed_oriented,
        volume: six_vol / 6.0,
    }
}

fn to_mesh_geometry(g: &Geometry) -> MeshGeometry {
    let mut corner_verts = Vec::with_capacity(g.indices.len() * 3);
    let mut face_offsets = Vec::with_capacity(g.indices.len() + 1);
    face_offsets.push(0);
    for &[a, b, c] in &g.indices {
        corner_verts.extend([a as i32, b as i32, c as i32]);
        face_offsets.push(corner_verts.len() as i32);
    }
    MeshGeometry {
        positions: g.positions.clone(),
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

#[test]
fn pbt_shape_closed_solids_1024() {
    let mut rng = Rng::new(101);
    for i in 0..1024 {
        let kind = i % 10;
        let g = match kind {
            0 => solids::build(
                "box",
                &[
                    json!(rng.f(0.02, 2.0)),
                    json!(rng.f(0.02, 2.0)),
                    json!(rng.f(0.02, 2.0)),
                ],
                &json!({}),
            ),
            1 => {
                let (w, d, h) = (rng.f(0.1, 2.0), rng.f(0.1, 2.0), rng.f(0.1, 2.0));
                let r = w.min(d).min(h) * rng.f(0.05, 0.35);
                solids::build("rbox", &[json!(w), json!(d), json!(h), json!(r)], &json!({"segs": 6}))
            }
            2 => {
                let (w, d, h) = (rng.f(0.1, 2.0), rng.f(0.1, 2.0), rng.f(0.1, 2.0));
                let xy = w.min(d) * rng.f(0.05, 0.35);
                let tb = h * rng.f(0.02, 0.25);
                solids::build(
                    "rbox",
                    &[
                        json!(w),
                        json!(d),
                        json!(h),
                        json!({"xy": xy, "top": tb, "bottom": tb}),
                    ],
                    &json!({"segs": 5}),
                )
            }
            3 => solids::build(
                "cyl",
                &[json!(rng.f(0.02, 1.0)), json!(rng.f(0.02, 2.0))],
                &json!({"segs": rng.usize(8, 24)}),
            ),
            4 => solids::build(
                "cone",
                &[
                    json!(rng.f(0.01, 1.0)),
                    json!(rng.f(0.01, 1.0)),
                    json!(rng.f(0.02, 2.0)),
                ],
                &json!({"segs": rng.usize(8, 24)}),
            ),
            5 => {
                let r = rng.f(0.02, 0.5);
                solids::build(
                    "capsule",
                    &[json!(r), json!(r * rng.f(2.1, 5.0))],
                    &json!({"segs": 12, "rings": 8}),
                )
            }
            6 => solids::build(
                "dome",
                &[json!(rng.f(0.05, 1.0)), json!(rng.f(0.05, 1.0))],
                &json!({"segs": 12, "rings": 6}),
            ),
            7 => solids::build(
                "wedge",
                &[
                    json!(rng.f(0.05, 2.0)),
                    json!(rng.f(0.05, 2.0)),
                    json!(rng.f(0.05, 2.0)),
                ],
                &json!({}),
            ),
            8 => {
                let r = rng.f(0.01, 0.2);
                solids::build(
                    "torus",
                    &[json!(r * rng.f(1.5, 4.0)), json!(r)],
                    &json!({"segs": 16, "rings": 8}),
                )
            }
            _ => solids::build(
                "cushion",
                &[
                    json!(rng.f(0.1, 1.5)),
                    json!(rng.f(0.1, 1.5)),
                    json!(rng.f(0.04, 0.5)),
                ],
                &json!({"puff": rng.f(0.0, 0.8), "segs": 8}),
            ),
        }
        .unwrap_or_else(|e| panic!("trial {i} (kind {kind}) build failed: {e:#}"));
        let st = stats(&g);
        assert!(
            st.watertight && st.volume > 0.0 && st.volume.is_finite(),
            "trial {i} (kind {kind}) failed solid: {st:?}"
        );
    }
}

#[test]
fn pbt_shape_placement_and_qa_1024() {
    let mut rng = Rng::new(202);
    for i in 0..1024 {
        let (w, d, h1, h2) = (
            rng.f(0.1, 1.0),
            rng.f(0.1, 1.0),
            rng.f(0.05, 0.5),
            rng.f(0.05, 0.5),
        );
        let z0 = rng.f(-1.0, 2.0);
        let gap = rng.f(-0.005, 0.02);
        let a0 = solids::build("box", &[json!(w), json!(d), json!(h1)], &json!({})).unwrap();
        let a = placement::apply(&a0, "z0", &[json!(z0)], None, &json!({})).unwrap();
        let b0 = solids::build(
            "cyl",
            &[json!(w.min(d) * 0.3), json!(h2)],
            &json!({"segs": 8}),
        )
        .unwrap();
        let b = placement::apply(&b0, "on", &[], Some(&a), &json!({"gap": gap})).unwrap();
        let (_, a_max) = bounds(&a);
        let (b_min, _) = bounds(&b);
        let err = (b_min.z as f64 - (a_max.z as f64 + gap)).abs();
        assert!(err < 1e-3, "trial {i}: placement error {err}");
    }
}

#[test]
fn pbt_shape_mirror_flip_cleave_recess_256() {
    let mut rng = Rng::new(303);
    for i in 0..256 {
        let (w, d, h) = (rng.f(0.2, 1.5), rng.f(0.2, 1.5), rng.f(0.2, 1.5));
        let cut_z = rng.f(-h * 0.35, h * 0.35);
        let rw = w * rng.f(0.2, 0.6);
        let rh = h * rng.f(0.2, 0.6);
        let rd = d * rng.f(0.1, 0.4);
        let s = solids::build("box", &[json!(w), json!(d), json!(h)], &json!({})).unwrap();
        let c = modify::cleave(&s, &[json!("z"), json!(cut_z)], &json!({})).unwrap();
        let r = modify::detail(
            &s,
            "recess",
            &[json!("front")],
            &json!({"w": rw, "h": rh, "depth": rd}),
        )
        .unwrap();
        let small = solids::build("box", &[json!(0.05)], &json!({})).unwrap();
        let moved =
            placement::apply(&small, "move", &[json!(0.2), json!(0.0), json!(0.0)], None, &json!({}))
                .unwrap();
        let m = modify::mirror_pair(&moved, &[json!("x")], &json!({})).unwrap();
        let (ss, cs, rs, ms) = (stats(&s), stats(&c), stats(&r), stats(&m));
        assert!(cs.watertight, "trial {i}: cleave not watertight: {cs:?}");
        assert!(rs.watertight, "trial {i}: recess not watertight: {rs:?}");
        assert!(
            rs.volume < ss.volume,
            "trial {i}: recess volume {} >= {}",
            rs.volume,
            ss.volume
        );
        assert!(
            (ms.volume - 2.0 * 0.000125).abs() < 1e-5,
            "trial {i}: mirror volume {}",
            ms.volume
        );
    }
}

#[test]
fn pbt_shape_revolve_cw_ccw_256() {
    let mut rng = Rng::new(404);
    for i in 0..256 {
        let r0 = rng.f(0.04, 0.25);
        let r1 = r0 + rng.f(0.01, 0.08);
        let h = rng.f(0.03, 0.4);
        let cw = solids::build(
            "revolve",
            &[json!([[r0, 0.0], [r0, h], [r1, h], [r1, 0.0], [r0, 0.0]])],
            &json!({"segs": 24}),
        )
        .unwrap();
        let ccw = solids::build(
            "revolve",
            &[json!([[r0, 0.0], [r1, 0.0], [r1, h], [r0, h], [r0, 0.0]])],
            &json!({"segs": 24}),
        )
        .unwrap();
        let (cws, ccws) = (stats(&cw), stats(&ccw));
        assert!(
            cws.watertight
                && ccws.watertight
                && cws.volume > 0.0
                && ccws.volume > 0.0
                && (cws.volume - ccws.volume).abs() < 1e-4,
            "trial {i}: cw={cws:?} ccw={ccws:?}"
        );
    }
}

#[test]
fn pbt_shape_shader_graph_and_rig_roundtrip_32() {
    for seed in 0u64..32 {
        let dir = tempfile::tempdir().unwrap();
        let temp = 1800.0 + ((seed * 250) % 7000) as f64;
        let chains = 2 + (seed % 4) as usize;
        let h = 0.25 * chains as f64;

        let mut engine = NativeEngine::new().unwrap();
        let mat = engine.create(Kind::Material, &format!("G_{seed}")).unwrap();
        engine.enable_nodes(mat).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
        let bb = engine
            .create_node(tree, "ShaderNodeBlackbody", "Blackbody")
            .unwrap();
        let bb_temp = engine
            .create_input_socket(bb, "NodeSocketFloat", "Temperature", "Temperature")
            .unwrap();
        engine.set_socket_float(bb_temp, temp as f32).unwrap();
        let bb_col = engine
            .create_output_socket(bb, "NodeSocketColor", "Color", "Color")
            .unwrap();
        let base_col = engine.find_socket(bsdf, "Base Color").unwrap();
        engine.create_link(tree, bb, bb_col, bsdf, base_col).unwrap();

        let body_geo = solids::build("box", &[json!(0.2), json!(0.2), json!(h)], &json!({})).unwrap();
        let body_geo =
            placement::apply(&body_geo, "z0", &[json!(0.0)], None, &json!({})).unwrap();
        let mesh = engine.create(Kind::Mesh, "Body_Mesh").unwrap();
        engine.mesh_replace(mesh, &to_mesh_geometry(&body_geo)).unwrap();
        let body = engine.create_object("Body", Some(mesh)).unwrap();
        engine.append_material(body, mat).unwrap();

        let arm = engine.create(Kind::Armature, &format!("R_{seed}")).unwrap();
        let mut prev = None;
        for i in 0..chains {
            let z0 = 0.25 * i as f32;
            let z1 = 0.25 * (i + 1) as f32;
            let bone = engine
                .create_bone(arm, &format!("b{i}"), [0.0, 0.0, z0], [0.0, 0.0, z1], prev)
                .unwrap();
            prev = Some(bone);
        }
        let arm_obj = engine.create_object(&format!("R_{seed}"), Some(arm)).unwrap();
        engine.ensure_object_pose(arm_obj).unwrap();

        let blend_path = dir.path().join("out.blend");
        engine.save(&blend_path).unwrap();
        let bytes = std::fs::read(&blend_path).unwrap();
        let parsed = ba_data_abi::blend::Blend::parse(&bytes).expect("Blend::parse");
        let arms: Vec<_> = parsed.armatures().collect();
        assert_eq!(arms.len(), 1);
        assert_eq!(arms[0].bones.len(), chains);
        let mut store =
            ba_core::SceneStore::new(ba_data_abi::scene_graph::Scene::default().build().unwrap());
        ba_core::blend_bridge::load_blend_to_store(&blend_path, &mut store)
            .expect("load_blend_to_store");
    }
}
