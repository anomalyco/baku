//! Lossless BSG1 snapshot rebuilding.
//!
//! `rebuild` reconstructs a `Scene` from a valid `Snapshot` and shares immutable
//! out-of-line resource slabs (names, attributes, motions, raw streams,
//! assets and standalone material graphs) into `Scene::resources`. Building
//! that scene again reproduces the original root and slab set.

use anyhow::{Context, Result, anyhow, bail};
use ba_data_abi::scene_graph::{
    AssetIndex, Attribute, ColorConfig, Entity, H, Id, MaterialGraph, Mesh, Motion, NULL,
    RenderSettings, Resources, Scene, Snapshot, World, shader::Value,
};
use std::collections::BTreeMap;

/// Iterate the IDs of a BSG1 directory slab (for example `root.geometry` or
/// `root.materials`). Directory rows are 48 bytes: a 16-byte ID and a hash.
pub fn ids(s: &Snapshot, directory: H) -> impl Iterator<Item = Id> + '_ {
    s.bytes(directory)
        .unwrap_or(&[])
        .as_chunks::<48>()
        .0
        .iter()
        .filter_map(|row| row[..16].try_into().ok())
}

fn page_ids(s: &Snapshot) -> impl Iterator<Item = Id> + '_ {
    let pages = s.root_record().pages;
    s.bytes(pages)
        .unwrap_or(&[])
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(move |row| {
            let hash = *row;
            let page = if hash == NULL {
                &[][..]
            } else {
                s.bytes(hash).unwrap_or(&[])
            };
            page.as_chunks::<48>()
                .0
                .iter()
                .filter_map(|row| row[..16].try_into().ok())
        })
}

/// Iterate all entities in stable ID order.
pub fn entities(s: &Snapshot) -> impl Iterator<Item = Entity> + '_ {
    page_ids(s).filter_map(move |id| s.entity(id))
}

fn slab_of<'a>(s: &'a Snapshot, h: H, kind: u16, what: &str) -> Result<&'a ba_data_abi::scene_graph::Slab> {
    if h == NULL {
        bail!("missing {what} slab");
    }
    let slab = s.slab(h).ok_or_else(|| anyhow!("missing {what} slab"))?;
    if slab.entry.kind != kind {
        bail!("{what} slab has kind {}, expected {kind}", slab.entry.kind);
    }
    Ok(slab)
}

fn raw_of<'a>(s: &'a Snapshot, h: H, what: &str) -> Result<&'a [u8]> {
    Ok(slab_of(s, h, 13, what)?.bytes())
}

pub(crate) fn decode_string(bytes: &[u8], what: &str) -> Result<String> {
    if bytes.len() < 8 {
        bail!("truncated {what}");
    }
    let count = u32::from_le_bytes(bytes[0..4].try_into().expect("four bytes"));
    if count != 1 {
        bail!("{what} is not a single string");
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes")) as usize;
    if len != bytes.len() - 8 {
        bail!("{what} length mismatch");
    }
    let text = std::str::from_utf8(&bytes[8..]).with_context(|| format!("{what} is not UTF-8"))?;
    Ok(text.to_owned())
}

fn decode_provenance(bytes: &[u8]) -> Result<String> {
    if bytes.len() < 4 {
        bail!("truncated provenance");
    }
    let len = u32::from_le_bytes(bytes[0..4].try_into().expect("four bytes")) as usize;
    if len != bytes.len() - 4 {
        bail!("provenance length mismatch");
    }
    let text = std::str::from_utf8(&bytes[4..]).context("provenance is not UTF-8")?;
    Ok(text.to_owned())
}

fn decode_attributes(bytes: &[u8], what: &str) -> Result<Vec<Attribute>> {
    if !bytes.len().is_multiple_of(80) {
        bail!("{what} table length mismatch");
    }
    let mut attrs = Vec::with_capacity(bytes.len() / 80);
    for row in bytes.as_chunks::<80>().0 {
        attrs.push(Attribute {
            name: row[0..32].try_into().expect("32 bytes"),
            domain: u16::from_le_bytes(row[32..34].try_into().expect("two bytes")),
            format: u16::from_le_bytes(row[34..36].try_into().expect("two bytes")),
            semantic: u16::from_le_bytes(row[36..38].try_into().expect("two bytes")),
            flags: u16::from_le_bytes(row[38..40].try_into().expect("two bytes")),
            count: u64::from_le_bytes(row[40..48].try_into().expect("eight bytes")),
            data: row[48..80].try_into().expect("32 bytes"),
        });
    }
    Ok(attrs)
}

fn decode_motion(bytes: &[u8]) -> Result<Motion> {
    if bytes.len() != 80 {
        bail!("motion record length mismatch");
    }
    Ok(Motion {
        n: u32::from_le_bytes(bytes[0..4].try_into().expect("four bytes")),
        mode: u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes")),
        open: f32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")),
        close: f32::from_le_bytes(bytes[12..16].try_into().expect("four bytes")),
        times: bytes[16..48].try_into().expect("32 bytes"),
        values: bytes[48..80].try_into().expect("32 bytes"),
    })
}

fn decode_mesh(s: &Snapshot, view: &ba_data_abi::scene_graph::MeshView<'_>) -> Result<Mesh> {
    // MeshView already validated the lengths, indices and float encoding.
    fn floats<const N: usize>(row: &[u8]) -> [f32; N] {
        std::array::from_fn(|i| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    let record = &view.record;
    Ok(Mesh {
        positions: view.positions.iter().map(|row| floats(row)).collect(),
        indices: view
            .indices
            .iter()
            .map(|row| {
                std::array::from_fn(|i| {
                    u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap())
                })
            })
            .collect(),
        normals: view
            .normals
            .unwrap_or_default()
            .iter()
            .map(|row| floats(row))
            .collect(),
        corner_normals: record.flags != 0,
        uv: view
            .uv
            .unwrap_or_default()
            .iter()
            .map(|row| floats(row))
            .collect(),
        tri_material: view
            .tri_material
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect(),
        tri_flags: view.tri_flags.to_vec(),
        slots: view.slots.to_vec(),
        attrs: if record.attrs == NULL {
            vec![]
        } else {
            decode_attributes(
                s.bytes(record.attrs).context("missing mesh attributes")?,
                "mesh attributes",
            )?
        },
        author_topology: record.author_topology,
        deform: record.deform,
    })
}
fn copy_raw(s: &Snapshot, r: &mut Resources, h: H, what: &str) -> Result<()> {
    slab_of(s, h, 13, what)?;
    r.share(s, h)
        .with_context(|| format!("cannot share {what}"))
}

fn copy_string(s: &Snapshot, r: &mut Resources, h: H, what: &str) -> Result<()> {
    let slab = slab_of(s, h, 14, what)?;
    let text = decode_string(slab.bytes(), what)?;
    let got = r
        .string(&text)
        .with_context(|| format!("cannot copy {what}"))?;
    if got != h {
        bail!("{what} slab hash changed while rebuilding");
    }
    Ok(())
}

fn copy_attributes(s: &Snapshot, r: &mut Resources, h: H, what: &str) -> Result<()> {
    if h == NULL {
        return Ok(());
    }
    let slab = slab_of(s, h, 5, what)?;
    let mut attrs = decode_attributes(slab.bytes(), what)?;
    for attr in &attrs {
        copy_string(s, r, attr.name, "attribute name")?;
        copy_raw(s, r, attr.data, "attribute data")?;
    }
    let got = r
        .attributes(&mut attrs)
        .with_context(|| format!("cannot copy {what}"))?;
    if got != h {
        bail!("{what} slab hash changed while rebuilding");
    }
    Ok(())
}

fn copy_motion(s: &Snapshot, r: &mut Resources, h: H, what: &str) -> Result<()> {
    if h == NULL {
        return Ok(());
    }
    let slab = slab_of(s, h, 12, what)?;
    let motion = decode_motion(slab.bytes())?;
    copy_raw(s, r, motion.times, "motion times")?;
    copy_raw(s, r, motion.values, "motion values")?;
    if motion.mode == 2 {
        let values = raw_of(s, motion.values, "motion values")?;
        if !values.len().is_multiple_of(32) {
            bail!("motion position stream list length mismatch");
        }
        for &stream in values.as_chunks::<32>().0 {
            copy_raw(s, r, stream, "motion position stream")?;
        }
    }
    let got = r
        .motion(&motion)
        .with_context(|| format!("cannot copy {what}"))?;
    if got != h {
        bail!("{what} slab hash changed while rebuilding");
    }
    Ok(())
}

pub(crate) fn copy_graph_resources(
    s: &Snapshot,
    r: &mut Resources,
    graph: &MaterialGraph,
) -> Result<()> {
    for node in graph.nodes.values() {
        for value in node.params.values() {
            match value {
                Value::Asset(hash) => copy_raw(s, r, *hash, "shader image asset")?,
                Value::Array(hash) => copy_raw(s, r, *hash, "shader ramp array")?,
                _ => {}
            }
        }
    }
    Ok(())
}

fn copy_graph(s: &Snapshot, r: &mut Resources, h: H, what: &str) -> Result<()> {
    if h == NULL {
        return Ok(());
    }
    let slab = slab_of(s, h, 6, what)?;
    let graph_bytes = slab.bytes();
    if graph_bytes.len() < 64 {
        bail!("truncated {what} graph");
    }
    let strings_hash: H = graph_bytes[32..64].try_into().expect("32 bytes");
    let strings_slab = slab_of(s, strings_hash, 14, what)?;
    let graph = MaterialGraph::decode(graph_bytes, strings_slab.bytes())
        .with_context(|| format!("invalid {what} graph"))?;
    copy_graph_resources(s, r, &graph)?;
    let got = r
        .material(&graph)
        .with_context(|| format!("cannot copy {what} graph"))?;
    if got != h {
        bail!("{what} graph slab hash changed while rebuilding");
    }
    Ok(())
}

/// Rebuild a builder `Scene` from a valid BSG1 snapshot without losing any
/// record or resource type.
pub fn rebuild(s: &Snapshot) -> Result<Scene> {
    let root = s.root_record();
    let mut resources = Resources::reusing(s);

    let mut entities_map = BTreeMap::new();
    for id in page_ids(s) {
        let entity = s
            .entity(id)
            .ok_or_else(|| anyhow!("missing entity {id:?}"))?;
        if entity.name != NULL {
            copy_string(s, &mut resources, entity.name, "entity name")?;
        }
        if entity.attrs != NULL {
            copy_attributes(s, &mut resources, entity.attrs, "entity attributes")?;
        }
        if entity.motion != NULL {
            copy_motion(s, &mut resources, entity.motion, "entity motion")?;
        }
        if entity.override_slots != NULL {
            copy_raw(
                s,
                &mut resources,
                entity.override_slots,
                "entity override slots",
            )?;
        }
        entities_map.insert(entity.id, entity);
    }

    let mut meshes = BTreeMap::new();
    for id in ids(s, root.geometry) {
        let view = s.mesh_view(id).context("missing mesh")?;
        let mesh = decode_mesh(s, &view)?;
        let record = &view.record;
        if record.attrs != NULL {
            copy_attributes(s, &mut resources, record.attrs, "mesh attributes")?;
        }
        if record.deform != NULL {
            copy_motion(s, &mut resources, record.deform, "mesh deform")?;
        }
        meshes.insert(id, mesh);
    }

    let mut materials = BTreeMap::new();
    for id in ids(s, root.materials) {
        let graph = s
            .material(id)
            .ok_or_else(|| anyhow!("missing material {id:?}"))?;
        copy_graph_resources(s, &mut resources, &graph)?;
        materials.insert(id, graph);
    }

    let mut cameras = BTreeMap::new();
    for id in ids(s, root.cameras) {
        let camera = s
            .camera(id)
            .ok_or_else(|| anyhow!("missing camera {id:?}"))?;
        cameras.insert(id, camera);
    }

    let mut lights = BTreeMap::new();
    for id in ids(s, root.lights) {
        let light = s.light(id).ok_or_else(|| anyhow!("missing light {id:?}"))?;
        copy_graph(s, &mut resources, light.shader, "light shader")?;
        lights.insert(id, light);
    }

    let world: World = s.world();
    copy_graph(s, &mut resources, world.shader, "world shader")?;

    let render: RenderSettings = s.render_settings();
    let color: ColorConfig = s.color_config();
    copy_string(s, &mut resources, color.linear_space, "color linear space")?;
    copy_string(s, &mut resources, color.display, "color display")?;
    copy_string(s, &mut resources, color.view, "color view")?;
    if color.look != NULL {
        copy_string(s, &mut resources, color.look, "color look")?;
    }

    let mut assets = BTreeMap::new();
    for id in ids(s, root.assets) {
        let data = s.asset(id).ok_or_else(|| anyhow!("missing asset {id:?}"))?;
        assets.insert(id, data.to_vec());
    }

    let provenance = decode_provenance(slab_of(s, root.provenance, 15, "provenance")?.bytes())?;

    Ok(Scene {
        document_id: root.document_id,
        scene_id: root.scene_id,
        frame: root.frame,
        subframe: root.subframe,
        fps: [root.fps_num, root.fps_den],
        entities: entities_map,
        meshes,
        materials,
        cameras,
        lights,
        world,
        render,
        color,
        assets: AssetIndex(assets),
        provenance,
        resources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::scene_graph::{
        Camera, Entity, IDENTITY, Light, Motion, NULL,
        shader::{Link, Node, Value},
    };
    use std::collections::BTreeMap;

    fn id(n: u32) -> Id {
        let mut id = [0; 16];
        id[..4].copy_from_slice(&n.to_le_bytes());
        id
    }

    fn principled_params() -> BTreeMap<&'static str, Value> {
        let mut params = BTreeMap::new();
        params.insert("alpha", Value::F32(1.0));
        params.insert("coat", Value::F32(0.0));
        params.insert("emission_color", Value::F3([0.0, 0.0, 0.0]));
        params.insert("emission_strength", Value::F32(0.0));
        params.insert("ior", Value::F32(1.5));
        params.insert("metallic", Value::F32(0.0));
        params.insert("roughness", Value::F32(0.4));
        params.insert("transmission", Value::F32(0.0));
        params
    }

    fn image_graph(asset: H) -> MaterialGraph {
        let mut image_params = BTreeMap::new();
        image_params.insert("alpha_type", Value::Enum("auto".into()));
        image_params.insert("colorspace", Value::Str("sRGB".into()));
        image_params.insert("filename", Value::Asset(asset));
        let mut nodes = BTreeMap::new();
        nodes.insert(
            1,
            Node {
                ty: "principled_bsdf",
                params: principled_params(),
            },
        );
        nodes.insert(
            2,
            Node {
                ty: "image_texture",
                params: image_params,
            },
        );
        MaterialGraph {
            nodes,
            links: vec![
                Link {
                    src: 1,
                    out: "BSDF",
                    dst: 0,
                    inlet: "surface",
                },
                Link {
                    src: 2,
                    out: "color",
                    dst: 1,
                    inlet: "base_color",
                },
            ],
        }
    }

    fn ramp_graph(ramp: H) -> MaterialGraph {
        let mut ramp_params = BTreeMap::new();
        ramp_params.insert("color_ramp", Value::Array(ramp));
        ramp_params.insert("fac", Value::F32(0.5));
        let mut nodes = BTreeMap::new();
        nodes.insert(
            1,
            Node {
                ty: "principled_bsdf",
                params: principled_params(),
            },
        );
        nodes.insert(
            2,
            Node {
                ty: "rgb_ramp",
                params: ramp_params,
            },
        );
        MaterialGraph {
            nodes,
            links: vec![
                Link {
                    src: 1,
                    out: "BSDF",
                    dst: 0,
                    inlet: "surface",
                },
                Link {
                    src: 2,
                    out: "color",
                    dst: 1,
                    inlet: "base_color",
                },
            ],
        }
    }

    fn background_graph(ramp: H) -> MaterialGraph {
        let mut bg_params = BTreeMap::new();
        bg_params.insert("strength", Value::F32(0.8));
        let mut ramp_params = BTreeMap::new();
        ramp_params.insert("color_ramp", Value::Array(ramp));
        ramp_params.insert("fac", Value::F32(0.25));
        let mut nodes = BTreeMap::new();
        nodes.insert(
            1,
            Node {
                ty: "background_shader",
                params: bg_params,
            },
        );
        nodes.insert(
            2,
            Node {
                ty: "rgb_ramp",
                params: ramp_params,
            },
        );
        MaterialGraph {
            nodes,
            links: vec![
                Link {
                    src: 1,
                    out: "background",
                    dst: 0,
                    inlet: "surface",
                },
                Link {
                    src: 2,
                    out: "color",
                    dst: 1,
                    inlet: "color",
                },
            ],
        }
    }

    fn rich_scene() -> Scene {
        let mut s = Scene::default();
        let asset_data = vec![1u8, 2, 3, 4];
        let asset_hash = s.resources.raw(1, asset_data.clone()).unwrap();
        s.assets.0.insert(id(50), asset_data);
        s.world.environment = asset_hash;

        let mut ramp_bytes = Vec::with_capacity(257 * 16);
        for i in 0..257 {
            for v in [i as f32 / 256.0, 0.5, 0.25, 1.0] {
                ramp_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let ramp = s.resources.raw(8, ramp_bytes).unwrap();

        let image = image_graph(asset_hash);
        let image_hash = s.resources.material(&image).unwrap();
        s.materials
            .insert(id(1), MaterialGraph::principled([0.2, 0.4, 0.6]));
        s.materials.insert(id(2), image);
        s.materials.insert(id(3), ramp_graph(ramp));
        let world_graph = background_graph(ramp);
        s.world.shader = s.resources.material(&world_graph).unwrap();
        s.world.rotation = [0.0, -1.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0, 5.0];
        s.world.strength = 0.75;
        s.world.visibility = 7;

        let positions: Vec<[f32; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mask_name = s.resources.string("mask").unwrap();
        let mask_data = s
            .resources
            .raw(
                5,
                [1.0f32, 0.5, 0.25]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        let weight_name = s.resources.string("weight").unwrap();
        let weight_data = s
            .resources
            .raw(
                5,
                [0.1f32, 0.2, 0.3]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        let attrs = s
            .resources
            .attributes(&mut [
                Attribute {
                    name: weight_name,
                    domain: 1,
                    format: 5,
                    semantic: 0,
                    flags: 0,
                    count: 3,
                    data: weight_data,
                },
                Attribute {
                    name: mask_name,
                    domain: 1,
                    format: 5,
                    semantic: 0,
                    flags: 0,
                    count: 3,
                    data: mask_data,
                },
            ])
            .unwrap();
        let deform_a = s
            .resources
            .raw(
                7,
                positions
                    .iter()
                    .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
                    .collect(),
            )
            .unwrap();
        let mut moved = positions.clone();
        moved[1][0] = 2.0;
        let deform_b = s
            .resources
            .raw(
                7,
                moved
                    .iter()
                    .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
                    .collect(),
            )
            .unwrap();
        let mut streams = Vec::new();
        streams.extend_from_slice(&deform_a);
        streams.extend_from_slice(&deform_b);
        let deform_values = s.resources.raw(1, streams).unwrap();
        let deform_times = s
            .resources
            .raw(
                5,
                [0.0f32, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        let deform = s
            .resources
            .motion(&Motion {
                n: 2,
                mode: 2,
                open: 0.0,
                close: 1.0,
                times: deform_times,
                values: deform_values,
            })
            .unwrap();
        let mesh = Mesh {
            positions,
            indices: vec![[0, 1, 2]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            corner_normals: true,
            uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            tri_material: vec![0],
            tri_flags: vec![1],
            attrs: vec![
                Attribute {
                    name: mask_name,
                    domain: 1,
                    format: 5,
                    semantic: 0,
                    flags: 0,
                    count: 3,
                    data: mask_data,
                },
                Attribute {
                    name: weight_name,
                    domain: 1,
                    format: 5,
                    semantic: 0,
                    flags: 0,
                    count: 3,
                    data: weight_data,
                },
            ],
            slots: vec![id(1)],
            author_topology: NULL,
            deform,
        };
        let _ = attrs;
        s.meshes.insert(id(1), mesh);

        let times = s
            .resources
            .raw(
                5,
                [-1.0f32, 0.0, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        let mut samples = Vec::new();
        for x in [-1.0f32, 0.0, 1.0] {
            let mut m = IDENTITY;
            m[3] = x;
            samples.extend(m.into_iter().flat_map(f32::to_le_bytes));
        }
        let values = s.resources.raw(10, samples).unwrap();
        let motion = s
            .resources
            .motion(&Motion {
                n: 3,
                mode: 1,
                open: -1.0,
                close: 1.0,
                times,
                values,
            })
            .unwrap();
        let visible_name = s.resources.string("visible").unwrap();
        let visible_data = s.resources.raw(5, 1.0f32.to_le_bytes().to_vec()).unwrap();
        let entity_attrs = s
            .resources
            .attributes(&mut [Attribute {
                name: visible_name,
                domain: 9,
                format: 5,
                semantic: 0,
                flags: 0,
                count: 1,
                data: visible_data,
            }])
            .unwrap();
        let override_slots = s.resources.raw(1, id(1).to_vec()).unwrap();

        for i in 1..=4 {
            let mut entity = Entity::new(id(i));
            if i == 1 {
                entity.geometry = id(1);
                entity.override_slots = override_slots;
                entity.motion = motion;
                entity.attrs = entity_attrs;
                entity.name = s.resources.string("Cube 🧊").unwrap();
                entity.transform[3] = 2.5;
            } else {
                entity.transform[11] = 5.0 * i as f32;
            }
            s.entities.insert(entity.id, entity);
        }

        s.cameras.insert(
            id(3),
            Camera {
                entity: id(3),
                projection: 1,
                fit: 0,
                lens_mm: 50.0,
                sensor_x_mm: 36.0,
                sensor_y_mm: 24.0,
                shift_x: 0.0,
                shift_y: 0.0,
                ortho_scale: 1.0,
                near: 0.1,
                far: 1000.0,
                focus_m: 10.0,
                fstop: 2.8,
                aperture_ratio: 1.0,
                blade_rotation: 0.0,
                blades: 0,
                options: NULL,
            },
        );
        s.render.camera = id(3);
        s.render.width = 800;
        s.render.height = 600;
        s.render.aspect = [4.0, 3.0];
        s.render.shutter = [0.0, 0.5];
        s.render.samples = 16;
        s.render.seed = 7;

        s.lights.insert(
            id(4),
            Light {
                entity: id(4),
                kind: 1,
                flags: 0,
                rgb: [1.0, 0.8, 0.6],
                energy: 50.0,
                size_x: 0.0,
                size_y: 0.0,
                radius: 0.1,
                spot_angle: 1.0,
                blend: 0.0,
                sun_angle: 0.0,
                shader: image_hash,
                options: NULL,
            },
        );

        s.color.ocio_digest = [7; 32];
        s.color.linear_space = s.resources.string("Linear Rec.709").unwrap();
        s.color.display = s.resources.string("sRGB - Display").unwrap();
        s.color.view = s.resources.string("AgX").unwrap();
        s.color.look = s.resources.string("AgX - Punchy").unwrap();
        s.color.exposure = -0.5;
        s.color.gamma = 2.2;
        s.provenance = "ba-core scene rebuild roundtrip ✓".into();
        s.document_id = [9; 16];
        s.scene_id = [10; 16];
        s.frame = 42;
        s.subframe = 0.25;
        s.fps = [30000, 1001];

        s
    }

    #[test]
    fn rich_snapshot_roundtrips_losslessly() {
        let scene = rich_scene();
        let provenance = scene.provenance.clone();
        let expected_entities = scene.entities.keys().copied().collect::<Vec<_>>();
        let expected_meshes = scene.meshes.keys().copied().collect::<Vec<_>>();
        let expected_materials = scene.materials.keys().copied().collect::<Vec<_>>();
        let expected_cameras = scene.cameras.keys().copied().collect::<Vec<_>>();
        let expected_lights = scene.lights.keys().copied().collect::<Vec<_>>();
        let expected_assets = scene.assets.0.keys().copied().collect::<Vec<_>>();
        let snap = scene.build().expect("rich snapshot builds");
        let root = snap.root_record();

        assert_eq!(
            ids(&snap, root.geometry).collect::<Vec<_>>(),
            expected_meshes
        );
        assert_eq!(
            ids(&snap, root.materials).collect::<Vec<_>>(),
            expected_materials
        );
        assert_eq!(
            ids(&snap, root.cameras).collect::<Vec<_>>(),
            expected_cameras
        );
        assert_eq!(ids(&snap, root.lights).collect::<Vec<_>>(), expected_lights);
        assert_eq!(ids(&snap, root.assets).collect::<Vec<_>>(), expected_assets);

        let got_entities: Vec<Entity> = entities(&snap).collect();
        assert_eq!(
            got_entities.iter().map(|e| e.id).collect::<Vec<_>>(),
            expected_entities
        );
        for entity in &got_entities {
            assert_eq!(snap.entity(entity.id).as_ref(), Some(entity));
        }

        let rebuilt = rebuild(&snap).expect("snapshot rebuilds");
        assert_eq!(rebuilt.provenance, provenance);
        assert_eq!(
            rebuilt.assets.0.get(&id(50)).map(Vec::as_slice),
            Some(&[1u8, 2, 3, 4][..])
        );
        let again = rebuilt.build().expect("rebuilt scene builds");
        assert_eq!(again.root(), snap.root());
        assert_eq!(again.descriptor(), snap.descriptor());
        assert_eq!(again.slabs().count(), snap.slabs().count());
        for slab in snap.slabs() {
            if slab.entry.kind == 13 {
                assert!(std::ptr::eq(again.slab(slab.entry.hash).unwrap(), slab));
            }
            assert_eq!(
                again.slab(slab.entry.hash).map(|s| s.bytes()),
                Some(slab.bytes())
            );
        }
    }

    #[test]
    fn rebuilt_scene_can_replace_meshes_and_materials() {
        let scene = rich_scene();
        let snap = scene.build().expect("rich snapshot builds");
        let mut rebuilt = rebuild(&snap).expect("snapshot rebuilds");
        let original_entity = rebuilt.entities.get(&id(1)).unwrap().clone();

        rebuilt
            .materials
            .insert(id(1), MaterialGraph::principled([1.0, 0.0, 0.0]));
        let mesh = rebuilt.meshes.get_mut(&id(1)).unwrap();
        mesh.positions[0] = [-1.0, 0.0, 0.0];
        mesh.attrs.reverse();

        let changed = rebuilt.build().expect("edited rebuilt scene builds");
        assert_ne!(changed.root(), snap.root());
        assert_eq!(
            changed.entity(id(1)).as_ref(),
            Some(&original_entity),
            "entity fields survive resource rebuilding"
        );
        assert_eq!(
            changed.mesh_view(id(1)).unwrap().position(0),
            Some([-1.0, 0.0, 0.0])
        );
        assert_eq!(
            changed.material(id(1)).unwrap(),
            MaterialGraph::principled([1.0, 0.0, 0.0])
        );
        assert_eq!(changed.asset(id(50)), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(changed.world(), snap.world());
        assert_eq!(changed.color_config(), snap.color_config());
    }
}
