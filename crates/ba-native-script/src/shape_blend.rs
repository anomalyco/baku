//! Save shape shading in Blender 5.3's optional boolean mesh attributes.
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block, Dna, Endian, buffers::MeshBuffers};
use glam::Vec3;

// Use the writer's actual edge indices. Cutting smooth fans at sharp edges
// keeps Blender and the native importer on the original welded topology.
fn sharp_edges(mesh: MeshBuffers<'_>, g: &crate::Geometry, angle: f32) -> Result<Vec<u8>> {
    ensure!(
        (0.0..=std::f32::consts::PI).contains(&angle),
        "invalid smooth angle"
    );
    let threshold = angle.cos();
    let mut sharp = vec![1; mesh.edges.len];
    #[derive(Clone, Copy)]
    enum Edge {
        Unseen,
        Boundary(Vec3, u32),
        Shared,
    }
    let mut edges_seen = vec![Edge::Unseen; mesh.edges.len];
    let (corners, tail) = mesh.corner_edges.items.as_chunks::<3>();
    ensure!(
        tail.is_empty() && corners.len() == g.indices.len(),
        "expected shape triangles"
    );
    for (face, edges) in g.indices.iter().zip(corners) {
        let [a, b, c] = face.map(|v| Vec3::from_array(g.positions[v as usize]));
        let n = (b - a).cross(c - a).normalize_or_zero();
        for (&v, &id) in face.iter().zip(edges) {
            let edge = u32::from_le_bytes(id) as usize;
            match edges_seen[edge] {
                Edge::Unseen => edges_seen[edge] = Edge::Boundary(n, v),
                Edge::Boundary(other, start) => {
                    sharp[edge] = u8::from(start == v || n.dot(other) < threshold);
                    edges_seen[edge] = Edge::Shared;
                }
                Edge::Shared => sharp[edge] = 1, // Non-manifold.
            }
        }
    }
    Ok(sharp)
}

fn record(dna: &Dna, ty: usize, fields: &[(&str, u64)]) -> Result<Vec<u8>> {
    let mut bytes = vec![0; dna.structure(ty).context("missing attribute SDNA")?.size];
    for &(name, value) in fields {
        let f = dna
            .field(ty, name)
            .with_context(|| format!("missing attribute field {name}"))?;
        ensure!(
            f.size <= 8 && (f.size == 8 || value < 1 << (8 * f.size)),
            "attribute field overflow"
        );
        bytes[f.offset..f.offset + f.size].copy_from_slice(&value.to_le_bytes()[..f.size]);
    }
    Ok(bytes)
}

pub(crate) fn write(raw: Vec<u8>, doc: &crate::Document) -> Result<Vec<u8>> {
    let objects = &doc.studio["objects"];
    if !objects
        .as_array()
        .is_some_and(|a| a.iter().any(|o| o["shape"] == true))
    {
        return Ok(raw);
    }
    let file = Blend::parse(&raw)?;
    let header = file.header();
    ensure!(
        header.endian == Endian::Little && header.pointer_size == 8,
        "unexpected mesh writer layout"
    );
    let dna = file.dna();
    let array = dna
        .find("AttributeArray")
        .context("missing AttributeArray")?;
    let mut address = file
        .blocks()
        .iter()
        .map(|b| b.old)
        .max()
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut cursor = 0;
    for (object, mesh) in doc.meshes.iter().zip(file.mesh_buffers()) {
        let Some(meta) = crate::studio::named(objects, &object.name).filter(|o| o["shape"] == true)
        else {
            continue;
        };
        let mesh = mesh?;
        ensure!(mesh.name == object.name, "unexpected mesh order");
        let sharp_attr = if meta["smooth"] == true {
            meta["angle"]
                .as_f64()
                .map(|angle| -> Result<(&[u8], u64, Vec<u8>)> {
                    Ok((
                        b"sharp_edge\0",
                        1,
                        sharp_edges(mesh, &object.geometry, angle as f32)?,
                    ))
                })
                .transpose()?
        } else {
            Some((
                b"sharp_face\0" as &[u8],
                2,
                vec![1; mesh.face_offsets.len.saturating_sub(1)],
            ))
        }
        .filter(|(_, _, flags)| flags.contains(&1));

        let crease_weights = if let Some(arr) = meta["shapeCreases"].as_array()
            && !arr.is_empty()
        {
            let mut map = std::collections::HashMap::with_capacity(arr.len());
            for item in arr {
                if let (Some(u), Some(v), Some(w)) =
                    (item[0].as_u64(), item[1].as_u64(), item[2].as_f64())
                {
                    let (a, b) = (u as u32, v as u32);
                    let key = if a < b { (a, b) } else { (b, a) };
                    let wf = (w as f32).clamp(0.0, 1.0);
                    if wf > 0.0 {
                        map.insert(key, wf);
                    }
                }
            }
            let mut floats = Vec::with_capacity(mesh.edges.len);
            let mut any = false;
            for eb in mesh.edges.items {
                let a = u32::from_le_bytes([eb[0], eb[1], eb[2], eb[3]]);
                let b = u32::from_le_bytes([eb[4], eb[5], eb[6], eb[7]]);
                let key = if a < b { (a, b) } else { (b, a) };
                let w = map.get(&key).copied().unwrap_or(0.0);
                if w > 0.0 {
                    any = true;
                }
                floats.push(w);
            }
            any.then_some(floats)
        } else {
            None
        };

        let added_count = usize::from(sharp_attr.is_some()) + usize::from(crease_weights.is_some());
        if added_count == 0 {
            continue;
        }

        // Grow the Attribute block in its owning mesh's DATA namespace.
        // Copy unchanged ranges once, even with many shapes.
        let owner = file.block(mesh.old).context("missing mesh")?;
        let storage = file
            .get(mesh.old)
            .and_then(|m| m.field("attribute_storage"))
            .context("missing attribute storage")?;
        let attrs = *storage
            .block(storage.ptr("dna_attributes"))
            .context("missing attributes")?;
        let count = storage
            .field("dna_attributes_num")
            .context("missing attribute count")?;
        let offset = owner.start + count.offset();
        ensure!(
            count.bytes().len() == 4 && count.int("") == i64::try_from(attrs.count)?,
            "unexpected attribute count"
        );
        if cursor == 0 {
            out.reserve_exact(raw.len());
        }
        out.extend_from_slice(&raw[cursor..offset]);
        out.extend(u32::try_from(attrs.count + added_count)?.to_le_bytes());
        out.extend_from_slice(&raw[offset + 4..attrs.start - header.block_size()]);
        let mut append = |sdna, bytes: &[u8]| -> Result<u64> {
            address = address.checked_add(16).context("mesh address overflow")?;
            out.extend(
                Block {
                    code: *b"DATA",
                    old: address,
                    sdna,
                    count: 1,
                    len: bytes.len(),
                    start: 0,
                }
                .encode(header)?,
            );
            out.extend_from_slice(bytes);
            Ok(address)
        };
        let mut extra_attrs = Vec::new();
        if let Some((name, domain, flags)) = sharp_attr {
            let data = record(
                dna,
                array,
                &[("data", append(0, &flags)?), ("size", flags.len() as u64)],
            )?;
            // Zero-initialized data_type and storage_type mean Bool and Array.
            extra_attrs.extend(record(
                dna,
                attrs.sdna,
                &[
                    ("domain", domain),
                    ("name", append(0, name)?),
                    ("data", append(array, &data)?),
                ],
            )?);
        }
        if let Some(floats) = crease_weights {
            let raw_floats: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            let data = record(
                dna,
                array,
                &[
                    ("data", append(0, &raw_floats)?),
                    ("size", floats.len() as u64),
                ],
            )?;
            // domain = 1 (Edge), data_type = 5 (CD_PROP_FLOAT / DT_FLOAT), storage_type = 0 (Array).
            extra_attrs.extend(record(
                dna,
                attrs.sdna,
                &[
                    ("domain", 1),
                    ("data_type", 5),
                    ("name", append(0, b"crease_edge\0")?),
                    ("data", append(array, &data)?),
                ],
            )?);
        }
        out.extend(
            Block {
                count: attrs.count + added_count,
                len: attrs.len + extra_attrs.len(),
                ..attrs
            }
            .encode(header)?,
        );
        out.extend_from_slice(file.payload(&attrs));
        out.extend(extra_attrs);
        cursor = attrs.start + attrs.len;
    }
    if cursor == 0 {
        return Ok(raw);
    }
    out.reserve_exact(raw.len() - cursor);
    out.extend_from_slice(&raw[cursor..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use ba_core::{SceneStore, blend_bridge, scene};
    use glam::Vec3;
    use serde_json::json;

    #[test]
    fn session_save_roundtrips_shape_shading() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        crate::execute(
            dir,
            "script.run",
            &json!({"root":dir,"code":r#"
            const box = ba.shape.box(2);
            box.flat().commit("Flat");
            ba.mesh.cube({name:"Legacy",size:2});
            box.smooth(35).commit("Split");
            box.smooth(120).commit("Smooth");
            ba.shape.cyl(1,2,{segs:16}).smooth(35).mat("plastic").commit("Cylinder");
            ba.session.save({path:"shading.blend"});
        "#}),
        )?;
        let mut store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
        let loaded = blend_bridge::load_blend_to_store(dir.join("shading.blend"), &mut store)?;
        let scene = scene::rebuild(&store.head())?;
        let mesh = |name| {
            let id = loaded.sidecar.object_id(name).unwrap();
            &scene.meshes[&scene.entities[&id].geometry]
        };
        assert_eq!(mesh("Legacy").tri_flags, [1; 12]);
        for name in ["Flat", "Split", "Smooth"] {
            let m = mesh(name);
            assert_eq!((m.positions.len(), m.indices.len()), (8, 12));
            assert_eq!(m.tri_flags, [u8::from(name != "Flat"); 12]);
            for (i, face) in m.indices.iter().enumerate() {
                let p = face.map(|v| Vec3::from_array(m.positions[v as usize]));
                let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
                for j in 0..3 {
                    let index = if m.corner_normals {
                        3 * i + j
                    } else {
                        face[j] as usize
                    };
                    let expected = if name == "Smooth" {
                        p[j].normalize()
                    } else {
                        n
                    };
                    assert!(
                        Vec3::from_array(m.normals[index]).dot(expected) > 0.9999,
                        "{name}"
                    );
                }
            }
        }
        let m = mesh("Cylinder");
        assert!(m.corner_normals);
        let solid = crate::Object {
            geometry: crate::Geometry {
                positions: m.positions.clone(),
                indices: m.indices.clone(),
            },
            ..Default::default()
        };
        assert_eq!(crate::topology::inspect(&solid)?["watertight"], true);
        for (i, face) in m.indices.iter().enumerate() {
            let p = face.map(|v| Vec3::from_array(m.positions[v as usize]));
            let cap = p[0].z == p[1].z && p[1].z == p[2].z;
            for (j, point) in p.iter().enumerate() {
                let expected = if cap {
                    Vec3::Z * point.z.signum()
                } else {
                    point.with_z(0.).normalize()
                };
                assert!(Vec3::from_array(m.normals[3 * i + j]).dot(expected) > 0.9999);
            }
        }
        Ok(())
    }
}
