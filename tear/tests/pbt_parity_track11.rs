//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track11() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track11"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    // P-PC-61: inputs formerly declined by invented count, depth and work
    // ceilings follow the general Blender behaviour instead.
    mod p_pc_61_no_caps {
        use super::super::super::*;
        use ba_geonodes_gpu::FieldExpr;
        use glam::Vec3;

        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn single_vertex(engine: &Engine, position: [f32; 3]) -> Result<ba_geonodes_gpu::Mesh> {
            ba_geonodes_gpu::Mesh::new(
                engine,
                &[Vec3::from_array(position)],
                Topology::default(),
                &[],
            )
        }

        #[test]
        fn p_pc_61_field_depth_and_nodes_follow_general_expressions() -> Result<()> {
            let engine = Engine::cpu();
            let mesh = single_vertex(&engine, [0.25, -0.5, 1.5])?;
            let (mut deep, mut wide, mut shallow, mut narrow) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let depth = if next().is_multiple_of(2) {
                    20 + (next() % 40) as usize
                } else {
                    65 + (next() % 80) as usize
                };
                let leaves = if next().is_multiple_of(2) {
                    60 + (next() % 150) as usize
                } else {
                    280 + (next() % 120) as usize
                };
                let mut chain = FieldExpr::Float(0.0);
                for _ in 0..depth {
                    chain = FieldExpr::Add(Box::new(chain), Box::new(FieldExpr::Float(1.0)));
                }
                let mut level: Vec<FieldExpr> =
                    (0..leaves).map(|_| FieldExpr::Float(1.0)).collect();
                while level.len() > 1 {
                    let mut upper = Vec::with_capacity(level.len().div_ceil(2));
                    let mut items = level.into_iter();
                    while let Some(a) = items.next() {
                        if let Some(b) = items.next() {
                            upper.push(FieldExpr::Add(Box::new(a), Box::new(b)));
                        } else {
                            upper.push(a);
                        }
                    }
                    level = upper;
                }
                let tree = level.pop().context("leaf tree")?;
                let offset = FieldExpr::Add(Box::new(chain), Box::new(tree));
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &offset,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = depth as f32 + leaves as f32;
                let got = out[0];
                ensure!(
                    (got.x - (0.25 + expected)).abs() < 1e-4
                        && (got.y - (-0.5 + expected)).abs() < 1e-4
                        && (got.z - (1.5 + expected)).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected offset {expected}"
                );
                let nodes = 2 * depth + 2 * leaves + 1;
                if depth > 64 {
                    deep += 1;
                } else {
                    shallow += 1;
                }
                if nodes > 512 {
                    wide += 1;
                } else {
                    narrow += 1;
                }
            }
            assert!(deep > 0 && shallow > 0 && wide > 0 && narrow > 0);
            Ok(())
        }

        fn ramp_model(t: f32, stops: &[(f32, Vec3)]) -> Vec3 {
            let mut k = 0usize;
            for (i, (position, _)) in stops.iter().enumerate() {
                if *position <= t {
                    k = i;
                }
            }
            if t < stops[0].0 {
                return stops[0].1;
            }
            if k + 1 >= stops.len() {
                return stops[k].1;
            }
            let (a, ca) = stops[k];
            let (b, cb) = stops[k + 1];
            let denom = b - a;
            let f = if denom.abs() > 1e-12 {
                ((t - a) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ca.lerp(cb, f)
        }

        #[test]
        fn p_pc_61_color_ramp_accepts_more_than_sixteen_stops() -> Result<()> {
            let engine = Engine::cpu();
            let (mut above, mut below) = (0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let count = if next().is_multiple_of(2) {
                    1 + (next() % 16) as usize
                } else {
                    17 + (next() % 16) as usize
                };
                let step = 0.9 / count as f32;
                let mut stops: Vec<(f32, Vec3)> = (0..count)
                    .map(|i| {
                        let position =
                            (i as f32 + 0.05 + 0.9 * ((next() % 1000) as f32 / 1000.0)) * step;
                        let color = Vec3::new(
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                        );
                        (position, color)
                    })
                    .collect();
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                let fac = -0.2 + 1.4 * ((next() % 1000) as f32 / 1000.0);
                let mesh = single_vertex(&engine, [fac, 0.0, 0.0])?;
                let ramp = FieldExpr::ColorRamp {
                    fac: Box::new(FieldExpr::Position),
                    stops: stops.clone(),
                };
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &ramp,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = ramp_model(fac.clamp(0.0, 1.0), &stops);
                let got = out[0];
                ensure!(
                    (got.x - (fac + expected.x)).abs() < 1e-4
                        && (got.y - expected.y).abs() < 1e-4
                        && (got.z - expected.z).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected {expected:?}"
                );
                if count > 16 {
                    above += 1;
                } else {
                    below += 1;
                }
            }
            assert!(above > 0 && below > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_preflight_accepts_uncapped_modifier_inputs() -> Result<()> {
            let engine = Engine::cpu();
            let (mut level_above, mut face_above, mut weld_above) = (0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let kind = next() % 3;
                let (n, expected_ok, op) = match kind {
                    0 => {
                        let level = next() % 16;
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if (7..=11).contains(&level) {
                            level_above += 1;
                        }
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            level <= 11,
                            Modifier::Subsurf(ba_geonodes_gpu::Subsurf {
                                levels: level,
                                simple: false,
                            }),
                        )
                    }
                    1 => {
                        let segments = 1 + (next() % 1000);
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Bevel(ba_geonodes_gpu::Bevel::edges(1.0, segments)),
                        )
                    }
                    _ => {
                        let (n, count) = if next().is_multiple_of(2) {
                            (8usize, 1_000_000u32)
                        } else {
                            (3 + (next() % 5) as usize, 1 + (next() % 1000))
                        };
                        if n.checked_mul(n)
                            .and_then(|work| work.checked_mul(count as usize - 1))
                            .is_some_and(|work| work > 32_000_000)
                        {
                            weld_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Array(ba_geonodes_gpu::Array {
                                count,
                                constant: Vec3::ZERO,
                                relative: Vec3::ZERO,
                                object: glam::Mat4::IDENTITY,
                                merge: Some(0.001),
                            }),
                        )
                    }
                };
                let positions: Vec<Vec3> = (0..n)
                    .map(|i| Vec3::new(i as f32, (i % 3) as f32, 0.0))
                    .collect();
                let mut topology = Topology::default();
                let face: Vec<u32> = (0..n as u32).collect();
                topology.push(&face);
                let cage = ba_geonodes_gpu::Mesh::new(&engine, &positions, topology, &[])?;
                let mut remaining = usize::MAX;
                let result = preflight(&op, &cage, &mut remaining);
                assert_eq!(result.is_ok(), expected_ok, "seed {seed} kind {kind}");
                if result.is_ok() {
                    assert!(remaining < usize::MAX);
                } else {
                    assert_eq!(remaining, usize::MAX);
                }
            }
            assert!(level_above > 0 && face_above > 0 && weld_above > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_overflow_header_counts_return_errors() -> Result<()> {
            use ba_blend::writer;
            let bytes = writer::Scene {
                materials: vec![writer::Shader::default()],
                meshes: vec![writer::MeshObject {
                    name: "Mesh".into(),
                    geometry: writer::Geometry {
                        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                        face_offsets: vec![0, 3],
                        corner_verts: vec![0, 1, 2],
                        material_indices: vec![0],
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }
            .encode(ba_blend::Compression::Raw)?;
            let base = Blend::parse(&bytes)?;
            let mesh = base.ids("ME").next().context("mesh")?;
            let mesh_old = mesh.old();
            let groups = [
                ["verts_num", "totvert"],
                ["edges_num", "totedge"],
                ["faces_num", "totpoly"],
                ["corners_num", "totloop"],
            ];
            let mut targets = Vec::new();
            for pair in groups {
                for name in pair {
                    if let Some(field) = mesh.field(name) {
                        targets.push((name, field.bytes().len()));
                        break;
                    }
                }
            }
            ensure!(!targets.is_empty(), "mesh header fields missing");
            for seed in 0..TRIALS {
                let (name, len) = targets[seed % targets.len()];
                let value = match len {
                    2 => 0x7fffu64,
                    4 => 0x7fff_ffffu64,
                    8 => 0x7fff_ffff_ffff_ffffu64,
                    _ => continue,
                };
                let field = mesh.field(name).context("mesh count field")?;
                let at = field.bytes().as_ptr() as usize - base.as_bytes().as_ptr() as usize;
                let mut patched = bytes.clone();
                patched[at..at + len].copy_from_slice(&value.to_le_bytes()[..len]);
                let file = Blend::parse(&patched)?;
                assert!(
                    file.mesh(mesh_old).is_err(),
                    "seed {seed} field {name} accepted an oversized header count"
                );
            }
            let engine = Engine::cpu();
            let bad = Topology {
                indices: vec![0, 1, 2],
                face_offsets: vec![0, u32::MAX],
            };
            assert!(
                ba_geonodes_gpu::Mesh::new(&engine, &[Vec3::ZERO], bad, &[]).is_err(),
                "topology offset beyond the index buffer must be rejected"
            );
            Ok(())
        }
    }

    // P-PC-56: collection-instancing Empties expand off-scene members once
    // per occurrence with Blender's collection cache visibility, offsets,
    // random ids and light copies.
    mod p_pc_56_collection_instances {
        use super::super::super::*;
        use crate::blend_bridge::key;
        use anyhow::{Context, Result, ensure};
        use ba_blend::{
            Blend, Block, Compression, Dna, Header,
            writer::{Geometry, MeshObject, Scene as WriterScene, Shader as WriterShader},
        };
        use ba_scene_graph::{Entity, Id, Scene};
        use std::collections::HashMap;
        use std::path::Path;

        const TRIALS: usize = 1024;
        const NAMESPACE: Id = [0x56; 16];
        const POOL: [&str; 5] = ["Nested", "Member0", "Member1", "Member2", "Light"];

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn field_offset(dna: &Dna, ty: &str, path: &str) -> Result<usize> {
            let parts: Vec<_> = path.split('.').collect();
            let mut index = dna.find(ty).with_context(|| ty.to_owned())?;
            let mut offset = 0;
            for (i, part) in parts.iter().enumerate() {
                let field = dna.field(index, part).with_context(|| path.to_owned())?;
                offset += field.offset;
                if i + 1 < parts.len() {
                    index = dna
                        .find(dna.type_name(field.ty))
                        .with_context(|| dna.type_name(field.ty).to_owned())?;
                }
            }
            Ok(offset)
        }

        fn field_size(dna: &Dna, ty: &str, path: &str) -> Result<usize> {
            let parts: Vec<_> = path.split('.').collect();
            let mut index = dna.find(ty).with_context(|| ty.to_owned())?;
            for (i, part) in parts.iter().enumerate() {
                let field = dna.field(index, part).with_context(|| path.to_owned())?;
                if i + 1 == parts.len() {
                    return Ok(field.size);
                }
                index = dna
                    .find(dna.type_name(field.ty))
                    .with_context(|| dna.type_name(field.ty).to_owned())?;
            }
            unreachable!()
        }

        fn spec(dna: &Dna, ty: &str, path: &str) -> Result<(usize, usize)> {
            Ok((field_offset(dna, ty, path)?, field_size(dna, ty, path)?))
        }

        fn put_int(bytes: &mut [u8], offset: usize, size: usize, value: i64) {
            bytes[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
        }

        fn put_ptr(bytes: &mut [u8], offset: usize, value: u64) {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn put_f32(bytes: &mut [u8], offset: usize, values: &[f32]) {
            for (i, &v) in values.iter().enumerate() {
                bytes[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        fn record_block(
            dna: &Dna,
            header: Header,
            code: &str,
            old: u64,
            ty: &str,
            payload: &[u8],
        ) -> Result<Vec<u8>> {
            let sdna = dna.find(ty).with_context(|| ty.to_owned())?;
            let mut code_bytes = [0u8; 4];
            code_bytes[..code.len()].copy_from_slice(code.as_bytes());
            let block = Block {
                code: code_bytes,
                old,
                sdna,
                count: 1,
                len: payload.len(),
                start: 0,
            };
            let mut out = block.encode(header)?;
            out.extend_from_slice(payload);
            Ok(out)
        }

        fn insert_after(bytes: &mut Vec<u8>, owner: u64, extra: &[u8]) -> Result<()> {
            let file = Blend::parse(bytes)?;
            let block = file.block(owner).context("owner block")?;
            let at = block.start + block.len;
            bytes.splice(at..at, extra.iter().copied());
            Ok(())
        }

        fn write_int(
            file: &mut Blend<'_>,
            old: u64,
            (offset, size): (usize, usize),
            value: i64,
        ) -> Result<()> {
            ensure!(matches!(size, 1 | 2 | 4 | 8), "integer field size");
            put_int(
                &mut file.data_mut(old)?[offset..offset + size],
                0,
                size,
                value,
            );
            Ok(())
        }

        fn write_ptr(
            file: &mut Blend<'_>,
            old: u64,
            (offset, _): (usize, usize),
            value: u64,
        ) -> Result<()> {
            put_ptr(file.data_mut(old)?, offset, value);
            Ok(())
        }

        fn write_f32(
            file: &mut Blend<'_>,
            old: u64,
            (offset, _): (usize, usize),
            values: &[f32],
        ) -> Result<()> {
            put_f32(file.data_mut(old)?, offset, values);
            Ok(())
        }

        struct Fixture {
            bytes: Vec<u8>,
            objects: HashMap<&'static str, u64>,
            collections: [u64; 3],
            members: [[u64; 5]; 3],
            children: [[u64; 2]; 3],
            modifier: u64,
            fields: Fields,
        }

        struct Fields {
            obj_loc: (usize, usize),
            obj_type: (usize, usize),
            obj_data: (usize, usize),
            obj_transflag: (usize, usize),
            obj_dup_group: (usize, usize),
            obj_parent: (usize, usize),
            obj_restrict: (usize, usize),
            obj_col: (usize, usize),
            obj_mod_first: (usize, usize),
            obj_mod_last: (usize, usize),
            coll_flag: (usize, usize),
            coll_offset: (usize, usize),
            coll_gobject_first: (usize, usize),
            coll_gobject_last: (usize, usize),
            coll_children_first: (usize, usize),
            coll_children_last: (usize, usize),
            link_next: (usize, usize),
            link_prev: (usize, usize),
            child_next: (usize, usize),
            child_prev: (usize, usize),
            mod_mode: (usize, usize),
        }

        fn fixture() -> Result<Fixture> {
            let mesh = |name: &'static str| MeshObject {
                name: name.into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    corner_verts: vec![0, 1, 2],
                    face_offsets: vec![0, 3],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            };
            let names = ["Instancer", "Nested", "Member0", "Member1", "Member2"];
            let mut bytes = WriterScene {
                materials: vec![WriterShader::default()],
                meshes: names.iter().map(|n| mesh(n)).collect(),
                ..Default::default()
            }
            .encode(Compression::Raw)?;
            let modifier = 0x7100_0000u64;
            let collections = [0x7200_0000u64, 0x7200_1000, 0x7200_2000];
            let member_old = |collection: usize, slot: usize| {
                0x7210_0000u64 + collection as u64 * 0x100 + slot as u64 * 0x10
            };
            let child_old = |collection: usize, slot: usize| {
                0x7220_0000u64 + collection as u64 * 0x100 + slot as u64 * 0x10
            };
            let (objects, fields, mod_block, extra, header) = {
                let base = Blend::parse(&bytes)?;
                let header = base.header();
                let dna = base.dna();
                let object = |name: &str| -> Result<u64> {
                    base.objects()
                        .find(|o| o.name == name)
                        .map(|o| o.old)
                        .with_context(|| name.to_owned())
                };
                let objects = HashMap::from([
                    ("Instancer", object("Instancer")?),
                    ("Nested", object("Nested")?),
                    ("Member0", object("Member0")?),
                    ("Member1", object("Member1")?),
                    ("Member2", object("Member2")?),
                    ("Light", object("Light")?),
                ]);
                let fields = Fields {
                    obj_loc: spec(dna, "Object", "loc")?,
                    obj_type: spec(dna, "Object", "type")?,
                    obj_data: spec(dna, "Object", "data")?,
                    obj_transflag: spec(dna, "Object", "transflag")?,
                    obj_dup_group: spec(dna, "Object", "dup_group")?,
                    obj_parent: spec(dna, "Object", "parent")?,
                    obj_restrict: spec(dna, "Object", "restrictflag")?,
                    obj_col: spec(dna, "Object", "col")?,
                    obj_mod_first: spec(dna, "Object", "modifiers.first")?,
                    obj_mod_last: spec(dna, "Object", "modifiers.last")?,
                    coll_flag: spec(dna, "Collection", "flag")?,
                    coll_offset: spec(dna, "Collection", "dupli_ofs")?,
                    coll_gobject_first: spec(dna, "Collection", "gobject.first")?,
                    coll_gobject_last: spec(dna, "Collection", "gobject.last")?,
                    coll_children_first: spec(dna, "Collection", "children.first")?,
                    coll_children_last: spec(dna, "Collection", "children.last")?,
                    link_next: spec(dna, "CollectionObject", "next")?,
                    link_prev: spec(dna, "CollectionObject", "prev")?,
                    child_next: spec(dna, "CollectionChild", "next")?,
                    child_prev: spec(dna, "CollectionChild", "prev")?,
                    mod_mode: spec(dna, "SubsurfModifierData", "modifier.mode")?,
                };
                let modifier_size = dna
                    .structure(dna.find("SubsurfModifierData").context("subsurf")?)
                    .context("subsurf layout")?
                    .size;
                let mut payload = vec![0u8; modifier_size];
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "modifier.type")?,
                    4,
                    1,
                );
                put_int(&mut payload, fields.mod_mode.0, fields.mod_mode.1, 3);
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "levels")?,
                    2,
                    1,
                );
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "renderLevels")?,
                    2,
                    1,
                );
                let mod_block = record_block(
                    dna,
                    header,
                    "DATA",
                    modifier,
                    "SubsurfModifierData",
                    &payload,
                )?;
                let pool_old: Vec<u64> = POOL.iter().map(|n| objects[*n]).collect();
                let mut extra = Vec::new();
                let coll_size = dna
                    .structure(dna.find("Collection").context("collection")?)
                    .context("collection layout")?
                    .size;
                let link_size = dna
                    .structure(dna.find("CollectionObject").context("link")?)
                    .context("link layout")?
                    .size;
                let child_size = dna
                    .structure(dna.find("CollectionChild").context("child")?)
                    .context("child layout")?
                    .size;
                for (i, &collection) in collections.iter().enumerate() {
                    let mut payload = vec![0u8; coll_size];
                    let name = format!("GRC{i}");
                    let name_offset = field_offset(dna, "Collection", "id.name")?;
                    payload[name_offset..name_offset + name.len()].copy_from_slice(name.as_bytes());
                    extra.extend(record_block(
                        dna,
                        header,
                        "GR",
                        collection,
                        "Collection",
                        &payload,
                    )?);
                    for (slot, &object_old) in pool_old.iter().enumerate() {
                        let mut payload = vec![0u8; link_size];
                        put_ptr(
                            &mut payload,
                            field_offset(dna, "CollectionObject", "ob")?,
                            object_old,
                        );
                        extra.extend(record_block(
                            dna,
                            header,
                            "DATA",
                            member_old(i, slot),
                            "CollectionObject",
                            &payload,
                        )?);
                    }
                    for slot in 0..2 {
                        let mut payload = vec![0u8; child_size];
                        put_ptr(
                            &mut payload,
                            field_offset(dna, "CollectionChild", "collection")?,
                            collections[1 + slot],
                        );
                        extra.extend(record_block(
                            dna,
                            header,
                            "DATA",
                            child_old(i, slot),
                            "CollectionChild",
                            &payload,
                        )?);
                    }
                }
                (objects, fields, mod_block, extra, header)
            };
            insert_after(&mut bytes, objects["Member0"], &mod_block)?;
            let header_start = {
                let fresh = Blend::parse(&bytes)?;
                let last = fresh.blocks().last().context("end block")?;
                last.start - header.block_size()
            };
            bytes.splice(header_start..header_start, extra);
            let mut file = Blend::parse(&bytes)?;
            write_ptr(
                &mut file,
                objects["Member0"],
                fields.obj_mod_first,
                modifier,
            )?;
            write_ptr(&mut file, objects["Member0"], fields.obj_mod_last, modifier)?;
            write_ptr(
                &mut file,
                objects["Member1"],
                fields.obj_parent,
                objects["Member0"],
            )?;
            bytes = file.as_bytes().to_vec();
            Ok(Fixture {
                bytes,
                objects,
                collections,
                members: std::array::from_fn(|i| std::array::from_fn(|k| member_old(i, k))),
                children: std::array::from_fn(|i| std::array::from_fn(|k| child_old(i, k))),
                modifier,
                fields,
            })
        }

        fn ray_mask(bits: u32) -> u32 {
            let mut mask = 0;
            for bit in 0..6 {
                if bits & (1 << (3 + bit)) == 0 {
                    mask |= 1 << bit;
                }
            }
            mask
        }

        fn hidden_render(bits: u32) -> bool {
            bits & (1 << 2) != 0
        }

        fn rot(value: u32, bits: u32) -> u32 {
            value.rotate_left(bits)
        }

        fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 14));
            *a ^= *c;
            *a = a.wrapping_sub(rot(*c, 11));
            *b ^= *a;
            *b = b.wrapping_sub(rot(*a, 25));
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 16));
            *a ^= *c;
            *a = a.wrapping_sub(rot(*c, 4));
            *b ^= *a;
            *b = b.wrapping_sub(rot(*a, 14));
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 24));
        }

        fn model_hash_int_2d(kx: u32, ky: u32) -> u32 {
            let base = 0xdead_beefu32.wrapping_add(2 << 2).wrapping_add(13);
            let (mut a, mut b, mut c) = (base.wrapping_add(kx), base.wrapping_add(ky), base);
            final_mix(&mut a, &mut b, &mut c);
            c
        }

        fn model_hash_string(text: &str) -> u32 {
            let mut hash = 0u32;
            for byte in text.bytes() {
                hash = hash.wrapping_mul(37).wrapping_add(u32::from(byte));
            }
            hash
        }

        fn model_random(member: &str, indices: &[u32], root: &str) -> u32 {
            let mut id = model_hash_string(member);
            for &index in indices.iter().rev() {
                id = model_hash_int_2d(id, index);
            }
            id ^ model_hash_int_2d(model_hash_string(root), 0)
        }

        #[derive(Clone)]
        struct FlatMember {
            name: &'static str,
            hidden: bool,
            index: u32,
        }

        fn flatten(
            trial: &Trial,
            collection: usize,
            inherited_hidden: bool,
            order: &mut Vec<FlatMember>,
            indices: &mut HashMap<&'static str, usize>,
        ) {
            let hidden = inherited_hidden || trial.collection_hide_render[collection];
            for &slot in &trial.members[collection] {
                let name = POOL[slot];
                if let Some(&index) = indices.get(name) {
                    order[index].hidden &= hidden;
                } else {
                    let entry = order.len();
                    indices.insert(name, entry);
                    order.push(FlatMember {
                        name,
                        hidden,
                        index: entry as u32,
                    });
                }
            }
            for &child in &trial.children[collection] {
                flatten(trial, child, hidden, order, indices);
            }
        }

        fn flatten_tree(trial: &Trial, root: usize) -> Vec<FlatMember> {
            let mut order = Vec::new();
            let mut indices = HashMap::new();
            flatten(trial, root, false, &mut order, &mut indices);
            order
        }

        struct Expected {
            name: &'static str,
            pos: [f32; 3],
            rays: u32,
            random: u32,
            color: Option<[f32; 4]>,
            light: bool,
        }

        struct Trial {
            loc: HashMap<&'static str, [f32; 3]>,
            bits: HashMap<&'static str, u32>,
            root_col: [f32; 4],
            collection_hide_render: [bool; 3],
            collection_flag: [i64; 3],
            collection_offset: [[f32; 3]; 3],
            members: [Vec<usize>; 3],
            children: [Vec<usize>; 3],
            nested_target: usize,
            modifier: bool,
        }

        #[derive(Default)]
        struct Stats {
            copies: usize,
            nested: usize,
            lights: usize,
            hidden: usize,
            ray_zero: usize,
            colored: usize,
            modifier_on: usize,
            modifier_off: usize,
        }

        fn run_trial(fixture: &Fixture, seed: usize) -> Result<Stats> {
            let mut next = rng(seed.wrapping_add(0x5600));
            fn coord(next: &mut impl FnMut() -> u32) -> f32 {
                ((next() % 41) as f32 - 20.) / 4.
            }
            let mut loc = HashMap::new();
            for name in [
                "Instancer",
                "Nested",
                "Member0",
                "Member1",
                "Member2",
                "Light",
            ] {
                loc.insert(name, [coord(&mut next), coord(&mut next), coord(&mut next)]);
            }
            let mut bits = HashMap::new();
            for name in ["Nested", "Member0", "Member1", "Member2", "Light"] {
                let mut value = 0u32;
                if next().is_multiple_of(8) {
                    value |= 1 << 2;
                }
                for bit in 3..=8 {
                    if next().is_multiple_of(7) {
                        value |= 1 << bit;
                    }
                }
                if next().is_multiple_of(3) {
                    value |= 1 << 0;
                }
                if next().is_multiple_of(3) {
                    value |= 1 << 1;
                }
                if next().is_multiple_of(16) {
                    value |= 0x1f8;
                }
                bits.insert(name, value);
            }
            let mut root_bits = 0u32;
            for bit in 3..=8 {
                if next().is_multiple_of(8) {
                    root_bits |= 1 << bit;
                }
            }
            if next().is_multiple_of(64) {
                root_bits |= 0x1f8;
            }
            bits.insert("Instancer", root_bits);
            let root_col = if next().is_multiple_of(3) {
                [1.; 4]
            } else {
                [
                    0.1 + (next() % 16) as f32 / 10.,
                    0.1 + (next() % 16) as f32 / 10.,
                    0.1 + (next() % 16) as f32 / 10.,
                    0.25 + (next() % 12) as f32 / 10.,
                ]
            };
            let mut collection_hide_render = [false; 3];
            let mut collection_flag = [0i64; 3];
            for i in 0..3 {
                if next().is_multiple_of(if i == 0 { 8 } else { 3 }) {
                    collection_hide_render[i] = true;
                    collection_flag[i] |= 1 << 3;
                }
                if next().is_multiple_of(3) {
                    collection_flag[i] |= 1 << 0;
                }
            }
            let collection_offset: [[f32; 3]; 3] =
                std::array::from_fn(|_| [coord(&mut next), coord(&mut next), coord(&mut next)]);
            let mut children: [Vec<usize>; 3] = Default::default();
            if !next().is_multiple_of(3) {
                children[0].push(1);
            }
            if next().is_multiple_of(2) {
                children[0].push(2);
            }
            if next().is_multiple_of(2) {
                children[1].push(2);
            }
            let mut members: [Vec<usize>; 3] = Default::default();
            if !next().is_multiple_of(4) {
                members[0].push(0);
            }
            for list in &mut members {
                for slot in 1..5 {
                    if next().is_multiple_of(2) {
                        list.push(slot);
                    }
                }
            }
            let nested_target = if next().is_multiple_of(2) { 1 } else { 2 };
            let modifier = next().is_multiple_of(2);
            let trial = Trial {
                loc,
                bits,
                root_col,
                collection_hide_render,
                collection_flag,
                collection_offset,
                members,
                children,
                nested_target,
                modifier,
            };
            let mut file = Blend::parse(&fixture.bytes)?;
            for (name, &old) in &fixture.objects {
                write_f32(&mut file, old, fixture.fields.obj_loc, &trial.loc[*name])?;
                write_int(
                    &mut file,
                    old,
                    fixture.fields.obj_restrict,
                    i64::from(trial.bits[*name]),
                )?;
            }
            write_f32(
                &mut file,
                fixture.objects["Instancer"],
                fixture.fields.obj_col,
                &trial.root_col,
            )?;
            for (name, target) in [
                ("Instancer", fixture.collections[0]),
                ("Nested", fixture.collections[trial.nested_target]),
            ] {
                let old = fixture.objects[name];
                write_int(&mut file, old, fixture.fields.obj_type, 0)?;
                write_ptr(&mut file, old, fixture.fields.obj_data, 0)?;
                write_int(&mut file, old, fixture.fields.obj_transflag, 1 << 8)?;
                write_ptr(&mut file, old, fixture.fields.obj_dup_group, target)?;
            }
            write_int(
                &mut file,
                fixture.modifier,
                fixture.fields.mod_mode,
                if trial.modifier { 3 } else { 1 },
            )?;
            for collection in 0..3 {
                let old = fixture.collections[collection];
                write_int(
                    &mut file,
                    old,
                    fixture.fields.coll_flag,
                    trial.collection_flag[collection],
                )?;
                write_f32(
                    &mut file,
                    old,
                    fixture.fields.coll_offset,
                    &trial.collection_offset[collection],
                )?;
                let list = &trial.members[collection];
                if list.is_empty() {
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_first, 0)?;
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_last, 0)?;
                } else {
                    let links: Vec<u64> = list
                        .iter()
                        .map(|&slot| fixture.members[collection][slot])
                        .collect();
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_first, links[0])?;
                    write_ptr(
                        &mut file,
                        old,
                        fixture.fields.coll_gobject_last,
                        *links.last().unwrap(),
                    )?;
                    for (i, &link) in links.iter().enumerate() {
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.link_next,
                            links.get(i + 1).copied().unwrap_or(0),
                        )?;
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.link_prev,
                            i.checked_sub(1).map_or(0, |j| links[j]),
                        )?;
                    }
                }
                let list = &trial.children[collection];
                if list.is_empty() {
                    write_ptr(&mut file, old, fixture.fields.coll_children_first, 0)?;
                    write_ptr(&mut file, old, fixture.fields.coll_children_last, 0)?;
                } else {
                    let links: Vec<u64> = list
                        .iter()
                        .map(|&child| fixture.children[collection][child - 1])
                        .collect();
                    write_ptr(&mut file, old, fixture.fields.coll_children_first, links[0])?;
                    write_ptr(
                        &mut file,
                        old,
                        fixture.fields.coll_children_last,
                        *links.last().unwrap(),
                    )?;
                    for (i, &link) in links.iter().enumerate() {
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.child_next,
                            links.get(i + 1).copied().unwrap_or(0),
                        )?;
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.child_prev,
                            i.checked_sub(1).map_or(0, |j| links[j]),
                        )?;
                    }
                }
            }
            let root_old = fixture.objects["Instancer"];
            let root_matrix = file
                .objects()
                .find(|o| o.name == "Instancer")
                .context("root")?
                .matrix_world;
            let mut scene = Scene::default();
            scene.render.shutter = [0., 0.];
            let mut root_entity = Entity::new(key(NAMESPACE, b"OB", root_old));
            root_entity.geometry = [0; 16];
            root_entity.transform = std::array::from_fn(|i| root_matrix[i % 4][i / 4]);
            root_entity.visibility = ray_mask(trial.bits["Instancer"]);
            scene.entities.insert(root_entity.id, root_entity);
            nonmesh::render_instances(&file, Path::new("."), &mut scene, NAMESPACE, |_| true)?;

            let root_ray = ray_mask(trial.bits["Instancer"]);
            let world_loc = |name: &str| {
                let mut position = trial.loc[name];
                if name == "Member1" {
                    for i in 0..3 {
                        position[i] += trial.loc["Member0"][i];
                    }
                }
                position
            };
            let mut expected: Vec<Expected> = Vec::new();
            let mut stats = Stats::default();
            let offset0 = trial.collection_offset[0];
            let mut nested_visible = None;
            if root_ray == 0 {
                stats.ray_zero += 1;
            }
            if root_ray != 0 {
                for member in flatten_tree(&trial, 0) {
                    if member.hidden || hidden_render(trial.bits[member.name]) {
                        stats.hidden += 1;
                        continue;
                    }
                    if member.name == "Nested" {
                        nested_visible = Some(member.index);
                        continue;
                    }
                    let rays = ray_mask(trial.bits[member.name]) & root_ray;
                    if rays == 0 {
                        stats.ray_zero += 1;
                        continue;
                    }
                    let source = world_loc(member.name);
                    let pos = [
                        trial.loc["Instancer"][0] - offset0[0] + source[0],
                        trial.loc["Instancer"][1] - offset0[1] + source[1],
                        trial.loc["Instancer"][2] - offset0[2] + source[2],
                    ];
                    expected.push(Expected {
                        name: member.name,
                        pos,
                        rays,
                        random: model_random(member.name, &[member.index], "Instancer"),
                        color: (trial.root_col != [1.; 4]).then_some(trial.root_col),
                        light: member.name == "Light",
                    });
                }
            }
            if let Some(nested_index) = nested_visible {
                let target = trial.nested_target;
                let offset_t = trial.collection_offset[target];
                let nested_base = [
                    trial.loc["Instancer"][0] - offset0[0] + trial.loc["Nested"][0],
                    trial.loc["Instancer"][1] - offset0[1] + trial.loc["Nested"][1],
                    trial.loc["Instancer"][2] - offset0[2] + trial.loc["Nested"][2],
                ];
                for member in flatten_tree(&trial, target) {
                    if member.hidden || hidden_render(trial.bits[member.name]) {
                        stats.hidden += 1;
                        continue;
                    }
                    if member.name == "Nested" {
                        continue;
                    }
                    let rays = ray_mask(trial.bits[member.name]) & root_ray;
                    if rays == 0 {
                        stats.ray_zero += 1;
                        continue;
                    }
                    let source = world_loc(member.name);
                    let pos = [
                        nested_base[0] - offset_t[0] + source[0],
                        nested_base[1] - offset_t[1] + source[1],
                        nested_base[2] - offset_t[2] + source[2],
                    ];
                    expected.push(Expected {
                        name: member.name,
                        pos,
                        rays,
                        random: model_random(
                            member.name,
                            &[nested_index, member.index],
                            "Instancer",
                        ),
                        color: (trial.root_col != [1.; 4]).then_some(trial.root_col),
                        light: member.name == "Light",
                    });
                    stats.nested += 1;
                }
            }
            let root_id = key(NAMESPACE, b"OB", root_old);
            let name_of = |entity: &Entity| -> Result<String> {
                let bytes = scene.resources.bytes(entity.name).context("entity name")?;
                let len = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
                Ok(std::str::from_utf8(&bytes[8..8 + len])?.to_owned())
            };
            let attr = |entity: &Entity, label: &str| -> Result<Option<Vec<u8>>> {
                if entity.attrs == ba_scene_graph::NULL {
                    return Ok(None);
                }
                let records = scene.resources.bytes(entity.attrs).context("attrs")?;
                ensure!(records.len().is_multiple_of(80), "attribute record size");
                for record in records.as_chunks::<80>().0 {
                    let name_hash: [u8; 32] = record[..32].try_into().unwrap();
                    let text = scene.resources.bytes(name_hash).context("label")?;
                    let len = u32::from_le_bytes(text[4..8].try_into()?) as usize;
                    if std::str::from_utf8(&text[8..8 + len])? != label {
                        continue;
                    }
                    ensure!(
                        u16::from_le_bytes(record[32..34].try_into()?) == 9
                            && u16::from_le_bytes(record[34..36].try_into()?) == 8
                            && u64::from_le_bytes(record[40..48].try_into()?) == 1,
                        "entity attribute layout"
                    );
                    let data: [u8; 32] = record[48..80].try_into().unwrap();
                    return Ok(Some(
                        scene
                            .resources
                            .bytes(data)
                            .context("attribute data")?
                            .to_vec(),
                    ));
                }
                Ok(None)
            };
            let mut actual_keys = Vec::new();
            let mut geometry_by_name: HashMap<String, Id> = HashMap::new();
            for entity in scene.entities.values().filter(|e| e.id != root_id) {
                let name = name_of(entity)?;
                let pos = [
                    entity.transform[3],
                    entity.transform[7],
                    entity.transform[11],
                ];
                let dupli = attr(entity, "dupli")?.context("missing dupli attribute")?;
                let low = f32::from_le_bytes(dupli[0..4].try_into()?);
                let high = f32::from_le_bytes(dupli[4..8].try_into()?);
                ensure!(
                    (0. ..=65535.).contains(&low) && (0. ..=65535.).contains(&high),
                    "dupli random id range"
                );
                let random = (low as u32) | ((high as u32) << 16);
                let color = attr(entity, "color")?.map(|bytes| {
                    std::array::from_fn(|i| {
                        f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                    })
                });
                if color.is_some() {
                    stats.colored += 1;
                }
                let is_light = name == "Light";
                ensure!(
                    scene.lights.contains_key(&entity.id) == is_light,
                    "light copy record parity"
                );
                if is_light {
                    ensure!(entity.geometry == [0; 16], "light copy geometry");
                } else {
                    if let Some(&geometry) = geometry_by_name.get(&name) {
                        ensure!(geometry == entity.geometry, "member copies share geometry");
                    } else {
                        ensure!(
                            !geometry_by_name
                                .values()
                                .any(|&other| other == entity.geometry),
                            "distinct members shared geometry"
                        );
                        geometry_by_name.insert(name.clone(), entity.geometry);
                    }
                }
                actual_keys.push((
                    name,
                    pos.map(|x| (x * 1000.).round() as i64),
                    entity.visibility,
                    random,
                    color.map(|c| c.map(f32::to_bits)),
                    entity.id,
                ));
            }
            ensure!(
                scene.lights.len() == expected.iter().filter(|e| e.light).count(),
                "light copy count"
            );
            let mut expected_keys: Vec<_> = expected
                .iter()
                .map(|e| {
                    (
                        e.name.to_owned(),
                        e.pos.map(|x| (x * 1000.).round() as i64),
                        e.rays,
                        e.random,
                        e.color.map(|c| c.map(f32::to_bits)),
                    )
                })
                .collect();
            let mut actual_short: Vec<_> = actual_keys
                .iter()
                .cloned()
                .map(|(a, b, c, d, e, _)| (a, b, c, d, e))
                .collect();
            expected_keys.sort();
            actual_short.sort();
            ensure!(
                actual_short == expected_keys,
                "seed {seed}: copy list differs (expected {} actual {})",
                expected_keys.len(),
                actual_short.len()
            );
            for entity_id in actual_keys.iter().filter(|k| k.0 == "Light").map(|k| k.5) {
                ensure!(scene.lights.contains_key(&entity_id), "light record");
            }
            if let Some(&geometry) = geometry_by_name.get("Member0") {
                let triangles = scene.meshes[&geometry].indices.len();
                if trial.modifier {
                    ensure!(triangles > 1, "modifier member was not evaluated");
                    stats.modifier_on += 1;
                } else {
                    ensure!(triangles == 1, "unmodified member changed topology");
                    stats.modifier_off += 1;
                }
            }
            stats.copies = actual_keys.len();
            stats.lights = expected.iter().filter(|e| e.light).count();
            Ok(stats)
        }

        #[test]
        fn p_pc_56_collection_copies_follow_dupli_expansion() -> Result<()> {
            let fixture = fixture()?;
            let mut total = Stats::default();
            for seed in 0..TRIALS {
                let stats = run_trial(&fixture, seed)?;
                total.copies += stats.copies;
                total.nested += stats.nested;
                total.lights += stats.lights;
                total.hidden += stats.hidden;
                total.ray_zero += stats.ray_zero;
                total.colored += stats.colored;
                total.modifier_on += stats.modifier_on;
                total.modifier_off += stats.modifier_off;
            }
            ensure!(total.copies > 0 && total.nested > 0 && total.lights > 0);
            ensure!(total.hidden > 0 && total.ray_zero > 0 && total.colored > 0);
            ensure!(total.modifier_on > 0 && total.modifier_off > 0);
            Ok(())
        }

        #[test]
        fn p_pc_56_visibility_color_and_random_ids_match_blender() -> Result<()> {
            let fixture = fixture()?;
            let (mut colored, mut hidden, mut zero_rays, mut nested) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let stats = run_trial(&fixture, seed + 7 * TRIALS)?;
                colored += stats.colored;
                hidden += stats.hidden;
                zero_rays += stats.ray_zero;
                nested += stats.nested;
            }
            ensure!(colored > 0 && hidden > 0 && zero_rays > 0 && nested > 0);
            Ok(())
        }
    }
}
