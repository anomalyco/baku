//! Bake an immutable projection. UV generation is opt-in and applies only
//! to the worker's copy; authored per-corner coordinates always win.
use crate::{SceneStore, blend_bridge, cycles_live::StagedInput, scene};
use anyhow::{Context, Result, bail, ensure};
use ba_blend::mesh::Mesh as BlendMesh;
use ba_scene_graph::shader::{Link, MaterialGraph, Node, Value as ShaderValue};
use ba_scene_graph::{Scene, wire};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::{fs, path::Path, process::Command};

const TYPES: &[&str] = &[
    "COMBINED",
    "DIFFUSE",
    "GLOSSY",
    "TRANSMISSION",
    "EMIT",
    "NORMAL",
    "AO",
    "ROUGHNESS",
    "SHADOW",
    "UV",
    "ENVIRONMENT",
    "POSITION",
];

fn color_bytes(value: f32) -> [u8; 4] {
    (if value == 0. { 0. } else { value }).to_le_bytes()
}

fn pass_filter(p: &Value) -> Result<String> {
    let direct = p.get("pass_direct").and_then(Value::as_bool);
    let indirect = p.get("pass_indirect").and_then(Value::as_bool);
    let color = p.get("pass_color").and_then(Value::as_bool);
    let has_flags = direct.is_some() || indirect.is_some() || color.is_some();
    let Some(value) = p.get("pass_filter").filter(|value| !value.is_null()) else {
        if !has_flags {
            return Ok(String::new());
        }
        let mut out = Vec::new();
        if direct.unwrap_or(true) {
            out.push("DIRECT");
        }
        if indirect.unwrap_or(true) {
            out.push("INDIRECT");
        }
        if color.unwrap_or(true) {
            out.push("COLOR");
        }
        return Ok(out.join(","));
    };
    let raw: Vec<String> = match value {
        Value::String(text) => text
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .collect(),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .context("pass_filter entries must be strings")
            })
            .collect::<Result<_>>()?,
        _ => bail!("pass_filter must be a string or array of strings"),
    };
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for token in raw {
        ensure!(
            matches!(
                token.as_str(),
                "DIRECT"
                    | "INDIRECT"
                    | "COLOR"
                    | "DIFFUSE"
                    | "GLOSSY"
                    | "TRANSMISSION"
                    | "SUBSURFACE"
                    | "AO"
                    | "EMIT"
                    | "NONE"
            ),
            "invalid bake pass filter {token:?}"
        );
        if seen.insert(token.clone()) {
            out.push(token);
        }
    }
    if has_flags {
        let mut set: BTreeSet<String> = out.into_iter().collect();
        for (flag, token) in [(direct, "DIRECT"), (indirect, "INDIRECT"), (color, "COLOR")] {
            match flag {
                Some(true) => {
                    set.insert(token.to_owned());
                }
                Some(false) => {
                    set.remove(token);
                }
                None => {}
            }
        }
        out = ["DIRECT", "INDIRECT", "COLOR"]
            .into_iter()
            .filter(|t| set.contains(*t))
            .map(str::to_owned)
            .collect();
    }
    Ok(out.join(","))
}

fn requested_uv_map(p: &Value) -> Result<Option<String>> {
    let mut chosen: Option<String> = None;
    for key in ["uv_map", "uv_layer"] {
        let Some(value) = p.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        let name = value
            .as_str()
            .with_context(|| format!("{key} must be a string"))?;
        ensure!(!name.is_empty(), "{key} must not be empty");
        if let Some(previous) = &chosen {
            ensure!(previous == name, "uv_map and uv_layer name different UV maps");
        }
        chosen = Some(name.to_owned());
    }
    Ok(chosen)
}

fn authored_corners(
    authored: &BlendMesh,
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
) -> Option<Vec<[usize; 3]>> {
    if authored.positions.len() != positions.len() {
        return None;
    }
    let mut corners = Vec::with_capacity(triangles.len());
    let mut triangles = triangles.iter();
    for face in 0..authored.face_count() {
        let start = usize::try_from(*authored.face_offsets.get(face)?).ok()?;
        let verts = authored.face_verts(face)?;
        for _ in 0..verts.len().checked_sub(2)? {
            let triangle = triangles.next()?;
            let mut mapped = [0usize; 3];
            for (slot, &vertex) in mapped.iter_mut().zip(triangle) {
                let vertex = i32::try_from(vertex).ok()?;
                *slot = start + verts.iter().position(|&candidate| candidate == vertex)?;
            }
            corners.push(mapped);
        }
    }
    triangles.next().is_none().then_some(corners)
}

fn layer_triangle_uvs(
    object: &str,
    authored: &BlendMesh,
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    evaluated_uvs: &[[f32; 2]],
    layer_name: &str,
    carried_name: Option<&str>,
) -> Result<Vec<[f32; 2]>> {
    let map = authored.uv_map(layer_name).ok_or_else(|| {
        anyhow::anyhow!("UV map {layer_name:?} not found on object {object:?}")
    })?;
    ensure!(
        map.values.len() == authored.corner_verts.len(),
        "UV map {layer_name:?} on object {object:?} does not match its face corners"
    );
    if let Some(corners) = authored_corners(authored, positions, triangles) {
        let mut out = Vec::with_capacity(triangles.len() * 3);
        for triangle in corners {
            for corner in triangle {
                out.push(map.values[corner]);
            }
        }
        return Ok(out);
    }
    if carried_name == Some(layer_name) && evaluated_uvs.len() == triangles.len() * 3 {
        return Ok(evaluated_uvs.to_vec());
    }
    bail!("UV map {layer_name:?} does not reach the evaluated mesh of object {object:?}");
}

fn rewrite_graph(graph: &MaterialGraph, render_uv: &str) -> Option<MaterialGraph> {
    let mut out = graph.clone();
    let texcoord: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "texture_coordinate")
        .map(|(&id, _)| id)
        .collect();
    let default_uvmap: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.ty == "uvmap"
                && match node.params.get("attribute") {
                    None => true,
                    Some(ShaderValue::Str(s)) => s.is_empty(),
                    _ => false,
                }
        })
        .map(|(&id, _)| id)
        .collect();
    let uv_links = out.links.iter().any(|link| {
        (link.out == "UV" && texcoord.contains(&link.src)) || default_uvmap.contains(&link.src)
    });
    let unlinked: Vec<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "image_texture")
        .filter_map(|(&id, _)| {
            (!out
                .links
                .iter()
                .any(|link| link.dst == id && link.inlet == "vector"))
            .then_some(id)
        })
        .collect();
    if !uv_links && unlinked.is_empty() {
        return None;
    }
    let attr_id = out.nodes.keys().next_back().copied().unwrap_or(0) + 1;
    let mut params = BTreeMap::new();
    params.insert(
        "attribute",
        ShaderValue::Str(format!(".cycles.uv.{render_uv}")),
    );
    out.nodes.insert(
        attr_id,
        Node {
            ty: "attribute",
            params,
        },
    );
    for link in &mut out.links {
        if (link.out == "UV" && texcoord.contains(&link.src)) || default_uvmap.contains(&link.src) {
            link.src = attr_id;
            link.out = "vector";
        }
    }
    for target in unlinked {
        out.links.push(Link {
            src: attr_id,
            out: "vector",
            dst: target,
            inlet: "vector",
        });
    }
    let mut keep = BTreeSet::new();
    keep.insert(0u32);
    loop {
        let mut changed = false;
        for link in &out.links {
            if keep.contains(&link.dst)
                && !keep.contains(&link.src)
                && out.nodes.contains_key(&link.src)
            {
                keep.insert(link.src);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out.nodes.retain(|id, _| keep.contains(id));
    out.links
        .retain(|link| keep.contains(&link.src) && keep.contains(&link.dst));
    Some(out)
}

fn rewrite_materials(
    scene: &mut Scene,
    entity: [u8; 16],
    geometry: [u8; 16],
    render_uv: &str,
) -> bool {
    let Some(mesh) = scene.meshes.get(&geometry) else {
        return false;
    };
    let slots = mesh.slots.clone();
    let mut mapping = HashMap::new();
    for old in slots {
        if mapping.contains_key(&old) {
            continue;
        }
        let Some(graph) = scene.materials.get(&old) else {
            continue;
        };
        let Some(rewritten) = rewrite_graph(graph, render_uv) else {
            continue;
        };
        let hash = blake3::hash(
            &[
                &b"bake target material"[..],
                &old,
                &entity,
                &geometry,
            ]
            .concat(),
        );
        let mut private = [0u8; 16];
        private.copy_from_slice(&hash.as_bytes()[..16]);
        scene.materials.insert(private, rewritten);
        mapping.insert(old, private);
    }
    if mapping.is_empty() {
        return false;
    }
    if let Some(mesh) = scene.meshes.get_mut(&geometry) {
        for slot in &mut mesh.slots {
            if let Some(new) = mapping.get(slot) {
                *slot = *new;
            }
        }
    }
    true
}

fn emit_uv_attribute(
    scene: &mut Scene,
    geometry: [u8; 16],
    owner: &str,
    label: &str,
    uvs: &[[f32; 2]],
) -> Result<()> {
    let mesh = scene.meshes.get(&geometry).context("missing bake mesh")?;
    ensure!(
        uvs.len() == mesh.indices.len() * 3,
        "UV attribute does not match bake triangles"
    );
    let positions: Vec<u8> = mesh
        .positions
        .iter()
        .flatten()
        .copied()
        .flat_map(color_bytes)
        .collect();
    let indices: Vec<u8> = mesh
        .indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut data = b"BAATTR01".to_vec();
    data.extend(wire::slab_hash(
        13,
        7,
        12,
        mesh.positions.len() as u64,
        &positions,
    ));
    data.extend(wire::slab_hash(
        13,
        9,
        12,
        mesh.indices.len() as u64,
        &indices,
    ));
    data.extend((owner.len() as u32).to_le_bytes());
    data.extend(owner.as_bytes());
    data.extend((label.len() as u32).to_le_bytes());
    data.extend(label.as_bytes());
    data.push(1);
    for uv in uvs {
        for value in [uv[0], uv[1], 0., 1.] {
            data.extend(color_bytes(value));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    let id: [u8; 16] = hash[..16].try_into().unwrap();
    scene.assets.0.entry(id).or_insert(data);
    Ok(())
}

pub fn bake(binary: &Path, blend: &Path, p: &Value) -> Result<Value> {
    let object = p["object"].as_str().context("missing bake object")?;
    let path = std::path::absolute(p["path"].as_str().context("missing bake path")?)?;
    let exr = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("exr"));
    ensure!(
        exr || path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "expected .png or .exr output"
    );
    let resolution = u32::try_from(p["resolution"].as_u64().unwrap_or(1024))?;
    ensure!(
        (1..=4096).contains(&resolution),
        "bake resolution exceeds 16,777,216 pixels"
    );
    let axis = |key: &str| -> Result<u32> {
        match p.get(key) {
            None | Some(Value::Null) => Ok(resolution),
            Some(value) => {
                let n = value
                    .as_u64()
                    .with_context(|| format!("bake {key} must be an integer"))?;
                let n = u32::try_from(n).with_context(|| format!("bake {key} is out of range"))?;
                ensure!(
                    (1..=16384).contains(&n),
                    "bake {key} must be between 1 and 16384"
                );
                Ok(n)
            }
        }
    };
    let width = axis("width")?;
    let height = axis("height")?;
    let samples = u32::try_from(p["samples"].as_u64().unwrap_or(16))?;
    let device = p["device"].as_str().unwrap_or("CPU");
    let pass = p["type"].as_str().unwrap_or("COMBINED");
    ensure!(
        TYPES.contains(&pass),
        "invalid bake type {pass:?}; expected one of {}",
        TYPES.join(", ")
    );
    let pass_filter = pass_filter(p)?;
    let margin = p["margin"].as_u64().unwrap_or(0);
    let mut store = SceneStore::new(Scene::default().build()?);
    let loaded = blend_bridge::load_blend_to_store(blend, &mut store)?;
    let id = loaded
        .sidecar
        .object_id(object)
        .with_context(|| format!("unknown bake target {object:?}"))?;
    let mut scene = scene::rebuild(&store.head())?;
    let entity = id.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let blend = loaded.sidecar.blend();
    let raw_object = blend
        .objects()
        .find(|raw| raw.name == object)
        .with_context(|| format!("unknown bake target {object:?}"))?;
    let authored = blend
        .mesh(raw_object.data)
        .with_context(|| format!("reading bake target {object:?}"))?;
    let raw_mesh = blend
        .get(raw_object.data)
        .with_context(|| format!("reading bake target {object:?}"))?;
    let active_name = raw_mesh.string("active_uv_map_attribute").to_owned();
    let default_name = raw_mesh.string("default_uv_map_attribute").to_owned();
    let carried_name = authored
        .uv_maps
        .iter()
        .find(|layer| !default_name.is_empty() && layer.name == default_name)
        .or_else(|| {
            authored
                .uv_maps
                .iter()
                .find(|layer| !active_name.is_empty() && layer.name == active_name)
        })
        .or_else(|| authored.uv_maps.iter().find(|layer| layer.name == "UVMap"))
        .or_else(|| authored.uv_maps.first())
        .map(|layer| layer.name.clone());
    let mut geometry = scene
        .entities
        .get(&id)
        .context("missing bake entity")?
        .geometry;
    let (positions, triangles, evaluated_uvs) = {
        let mesh = scene
            .meshes
            .get(&geometry)
            .context("bake target is not a mesh")?;
        ensure!(!mesh.indices.is_empty(), "bake wrote 0 texels: empty mesh");
        (
            mesh.positions.clone(),
            mesh.indices.clone(),
            mesh.uv.clone(),
        )
    };
    let requested = requested_uv_map(p)?;
    let mut new_uv: Option<Vec<[f32; 2]>> = None;
    let mut generated = false;
    let mut render_uv_name: Option<String> = None;
    let render_uv_candidate = |bake_name: &str| -> Option<String> {
        let render_name = if !default_name.is_empty() {
            default_name.as_str()
        } else if !active_name.is_empty() {
            active_name.as_str()
        } else {
            authored
                .uv_maps
                .first()
                .map(|layer| layer.name.as_str())
                .unwrap_or("")
        };
        if !render_name.is_empty()
            && render_name != bake_name
            && authored.uv_map(render_name).is_some()
        {
            Some(render_name.to_owned())
        } else {
            None
        }
    };
    if let Some(name) = &requested {
        ensure!(
            p["unwrap"] != true && p.get("uv").is_none_or(Value::is_null),
            "cannot combine uv_map/uv_layer with uv or unwrap"
        );
        let uvs = layer_triangle_uvs(
            object,
            &authored,
            &positions,
            &triangles,
            &evaluated_uvs,
            name,
            carried_name.as_deref(),
        )?;
        new_uv = Some(uvs);
        render_uv_name = render_uv_candidate(name);
    } else {
        if let Some(uv) = p.get("uv").filter(|value| !value.is_null()) {
            ensure!(
                p["unwrap"] != true && evaluated_uvs.is_empty(),
                "cannot replace authored UVs or combine --uv and --unwrap"
            );
            let uv: Vec<[f32; 2]> = serde_json::from_value(uv.clone())?;
            ensure!(
                uv.len() == triangles.len() * 3,
                "expected one UV pair per triangle corner"
            );
            new_uv = Some(uv);
        }
        if new_uv.is_none() && evaluated_uvs.is_empty() {
            ensure!(
                p["unwrap"] == true,
                "object {object:?} has no UV map; pass --unwrap true to generate an atlas"
            );
            new_uv = Some(atlas_uvs(triangles.len()));
            generated = true;
        }
        // Bake into the active UV layer while keeping the render UV layer
        // available for shader texture sampling during the bake.
        if new_uv.is_none() && !generated {
            let target_uv = if !active_name.is_empty() && authored.uv_map(&active_name).is_some() {
                Some(active_name.as_str())
            } else {
                carried_name.as_deref()
            };
            if let Some(bake_name) = target_uv {
                if carried_name.as_deref() != Some(bake_name) {
                    let uvs = layer_triangle_uvs(
                        object,
                        &authored,
                        &positions,
                        &triangles,
                        &evaluated_uvs,
                        bake_name,
                        carried_name.as_deref(),
                    )?;
                    new_uv = Some(uvs);
                }
                render_uv_name = render_uv_candidate(bake_name);
            }
        }
    }
    if let Some(uvs) = new_uv {
        let shared = scene
            .entities
            .values()
            .any(|other| other.id != id && other.geometry == geometry);
        if shared {
            let mut copy = scene
                .meshes
                .get(&geometry)
                .context("bake target is not a mesh")?
                .clone();
            copy.uv = uvs;
            let hash = blake3::hash(
                &[
                    &b"bake target"[..],
                    &geometry,
                    &id,
                ]
                .concat(),
            );
            let mut private = [0u8; 16];
            private.copy_from_slice(&hash.as_bytes()[..16]);
            scene.meshes.insert(private, copy);
            scene
                .entities
                .get_mut(&id)
                .context("missing bake entity")?
                .geometry = private;
            geometry = private;
        } else if let Some(mesh) = scene.meshes.get_mut(&geometry) {
            mesh.uv = uvs;
        }
    }
    let mut render_attribute = None;
    if let Some(render_uv) = &render_uv_name {
        let render_uvs = layer_triangle_uvs(
            object,
            &authored,
            &positions,
            &triangles,
            &evaluated_uvs,
            render_uv,
            carried_name.as_deref(),
        )?;
        if rewrite_materials(&mut scene, id, geometry, render_uv) {
            render_attribute = Some((render_uv.clone(), render_uvs));
        }
    }
    if scene.cameras.is_empty() {
        let mut candidate = 1u128;
        while scene.entities.contains_key(&candidate.to_le_bytes()) {
            candidate += 1;
        }
        let cam_id = candidate.to_le_bytes();
        let mut cam_entity = ba_scene_graph::Entity::new(cam_id);
        cam_entity.transform[11] = 10.;
        scene.entities.insert(cam_id, cam_entity);
        scene.cameras.insert(
            cam_id,
            ba_scene_graph::Camera {
                entity: cam_id,
                projection: 1,
                fit: 0,
                lens_mm: 50.,
                sensor_x_mm: 36.,
                sensor_y_mm: 24.,
                shift_x: 0.,
                shift_y: 0.,
                ortho_scale: 1.,
                near: 0.1,
                far: 1000.,
                focus_m: 10.,
                fstop: 0.,
                aperture_ratio: 1.,
                blade_rotation: 0.,
                blades: 0,
                options: ba_scene_graph::NULL,
            },
        );
    }
    if !scene.cameras.contains_key(&scene.render.camera)
        && let Some(&first_cam) = scene.cameras.keys().next()
    {
        scene.render.camera = first_cam;
    }
    scene.render.width = width;
    scene.render.height = height;
    scene.render.samples = samples;
    scene.render.shutter = [0.; 2];
    if let Some((render_uv, uvs)) = &render_attribute {
        let label = format!(".cycles.uv.{render_uv}");
        emit_uv_attribute(&mut scene, geometry, object, &label, uvs)?;
    }
    let input = StagedInput::create(&scene.build()?)?;
    let parent = path.parent().context("missing parent directory")?;
    fs::create_dir_all(parent)?;
    let output = tempfile::Builder::new()
        .suffix(if exr { ".exr" } else { ".png" })
        .tempfile_in(parent)?
        .into_temp_path();
    let mut command = Command::new(binary);
    ba_protocol::platform::suppress_console_window(&mut command);
    command
        .arg("--scene")
        .arg(&input.bsg)
        .arg("--arena")
        .arg(&input.arena)
        .args([
            "--device",
            device,
            "--bake-object",
            &entity,
            "--bake-type",
            pass,
            "--bake-margin",
            &margin.to_string(),
        ]);
    if !pass_filter.is_empty() {
        command.args(["--bake-pass-filter", &pass_filter]);
    }
    let result = command
        .arg(if exr { "--out-exr" } else { "--out-png" })
        .arg(&output)
        .output()?;
    ensure!(
        result.status.success(),
        "ba-cycles-worker: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    let texels = String::from_utf8_lossy(&result.stdout)
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find_map(|v| v["texels"].as_u64())
        .context("missing bake coverage")?;
    ensure!(texels > 0, "bake wrote 0 texels");
    let image = image::open(&output)?;
    ensure!(
        image.width() == width && image.height() == height,
        "wrong lightmap dimensions"
    );
    if exr {
        ensure!(
            image
                .as_rgba32f()
                .is_some_and(|pixels| pixels.as_raw().iter().all(|x| x.is_finite())),
            "invalid float lightmap"
        );
    } else {
        ensure!(image.as_rgba16().is_some(), "expected raw RGBA16 lightmap");
    }
    let bytes = fs::metadata(&output)?.len();
    output.persist(&path)?;
    Ok(
        json!({"path":path,"object":object,"type":pass,"texels":texels,"bytes":bytes,
        "width":width,"height":height,"resolution":width.max(height),"device":device,
        "samples":samples,"margin":margin,"uv":if generated {"generated"} else {"mesh"}}),
    )
}

fn atlas_uvs(count: usize) -> Vec<[f32; 2]> {
    let side = (count as f64).sqrt().ceil() as usize;
    let mut uv = Vec::with_capacity(3 * count);
    for i in 0..count {
        let x = (i % side) as f32;
        let y = (i / side) as f32;
        let n = side as f32;
        uv.extend([
            [x / n, y / n],
            [(x + 1.) / n, y / n],
            [(x + 0.5) / n, (y + 1.) / n],
        ]);
    }
    uv
}
