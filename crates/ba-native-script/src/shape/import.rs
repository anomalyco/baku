//! Native pure-Rust scene importer (`.blend`, `.glb`, `.gltf`, `.obj`, `.stl`) and mesh compare.
//! Zero `libbaku` / daemon dependency; enforces `--root` confinement when `draft.root` is set.
use super::diag;
use crate::{Draft, Geometry, Transform};
use anyhow::{Context, Result, bail, ensure};
use ba_blend::{Blend, scene::ObjectType};
use base64::{Engine, engine::general_purpose::STANDARD};
use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn resolve_confined(draft: &Draft, raw: &str) -> Result<PathBuf> {
    let p = Path::new(raw);
    if let Some(root) = &draft.root {
        let base = fs::canonicalize(root)
            .with_context(|| format!("error[BA404]: invalid root '{}'", root.display()))?;
        let cand = if p.is_absolute() { p.to_path_buf() } else { base.join(p) };
        let canon = fs::canonicalize(&cand)
            .with_context(|| format!("error[BA404]: cannot find import file '{raw}'"))?;
        ensure!(
            canon.starts_with(&base),
            "error[BA404]: import path '{raw}' escapes root '{}'",
            base.display()
        );
        Ok(canon)
    } else {
        fs::canonicalize(p).with_context(|| format!("error[BA404]: cannot find import file '{raw}'"))
    }
}

struct ImportedMesh {
    name: String,
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    mat: ImportedMat,
}

#[derive(Clone)]
struct ImportedMat {
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emission: [f32; 3],
    emission_strength: f32,
    transmission: f32,
}

impl Default for ImportedMat {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0; 3],
            emission_strength: 0.0,
            transmission: 0.0,
        }
    }
}

fn load_blend(path: &Path) -> Result<Vec<ImportedMesh>> {
    let bytes = fs::read(path).with_context(|| format!("read '{}'", path.display()))?;
    let blend = Blend::parse(&bytes).map_err(|e| anyhow::anyhow!("parse .blend '{}': {e}", path.display()))?;
    let mut mats: HashMap<String, ImportedMat> = HashMap::new();
    for m in blend.materials() {
        let mut im = ImportedMat {
            base_color: [m.r, m.g, m.b, m.a],
            metallic: m.metallic,
            roughness: m.roughness,
            ..ImportedMat::default()
        };
        if let Some(tree) = &m.node_tree
            && let Some(bsdf) = tree.principled().and_then(|n| n.principled())
        {
            im.base_color = bsdf.base_color;
            im.metallic = bsdf.metallic;
            im.roughness = bsdf.roughness;
            im.emission = [bsdf.emission_color[0], bsdf.emission_color[1], bsdf.emission_color[2]];
            im.emission_strength = bsdf.emission_strength;
            im.transmission = bsdf.transmission_weight;
        }
        mats.insert(m.name.clone(), im);
    }
    let meshes: HashMap<u64, _> = blend
        .meshes()
        .filter_map(Result::ok)
        .map(|m| (m.old, m))
        .collect();
    let mut out = Vec::new();
    for obj in blend.objects() {
        if obj.ty != ObjectType::Mesh {
            continue;
        }
        let Some(mesh) = meshes.get(&obj.data) else { continue };
        let mat4 = Mat4::from_cols_array_2d(&obj.matrix_world);
        let positions: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|&p| mat4.transform_point3(Vec3::from_array(p)).to_array())
            .collect();
        let flip = mat4.determinant() < 0.0;
        let mut indices = Vec::new();
        for w in mesh.face_offsets.windows(2) {
            let a = w[0].max(0) as usize;
            let b = (w[1].max(0) as usize).min(mesh.corner_verts.len());
            if b.saturating_sub(a) < 3 { continue; }
            let v0 = mesh.corner_verts[a] as u32;
            for k in (a + 1)..(b - 1) {
                let v1 = mesh.corner_verts[k] as u32;
                let v2 = mesh.corner_verts[k + 1] as u32;
                if (v0 as usize) < positions.len() && (v1 as usize) < positions.len() && (v2 as usize) < positions.len() {
                    indices.push(if flip { [v0, v2, v1] } else { [v0, v1, v2] });
                }
            }
        }
        if positions.is_empty() || indices.is_empty() { continue; }
        let mat = obj
            .material_slots
            .first()
            .filter(|slot| !slot.is_empty())
            .and_then(|slot| mats.get(&slot.name))
            .cloned()
            .unwrap_or_default();
        out.push(ImportedMesh { name: obj.name.clone(), positions, indices, mat });
    }
    Ok(out)
}

fn read_le_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
fn read_le_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}
fn read_le_f32(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn load_gltf(path: &Path) -> Result<Vec<ImportedMesh>> {
    let bytes = fs::read(path).with_context(|| format!("read '{}'", path.display()))?;
    let (root, glb_bin): (Value, Option<Vec<u8>>) = if bytes.starts_with(b"glTF") {
        ensure!(bytes.len() >= 12, "truncated GLB header");
        let mut off = 12usize;
        let mut json_val = None;
        let mut bin_val = None;
        while let Some(hdr_end) = off.checked_add(8) && hdr_end <= bytes.len() {
            let len = read_le_u32(&bytes, off).context("truncated GLB chunk len")? as usize;
            let ty = &bytes[off + 4..hdr_end];
            let chunk_end = hdr_end.checked_add(len).filter(|&e| e <= bytes.len()).context("truncated GLB chunk")?;
            if ty == b"JSON" {
                json_val = Some(serde_json::from_slice(&bytes[hdr_end..chunk_end])?);
            } else if ty == b"BIN\0" {
                bin_val = Some(bytes[hdr_end..chunk_end].to_vec());
            }
            off = chunk_end;
        }
        (json_val.context("GLB missing JSON chunk")?, bin_val)
    } else {
        (serde_json::from_slice(&bytes)?, None)
    };

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for (i, buf) in root["buffers"].as_array().into_iter().flatten().enumerate() {
        if let Some(uri) = buf["uri"].as_str() {
            if let Some(rest) = uri.strip_prefix("data:")
                && let Some((_, b64)) = rest.split_once(";base64,")
            {
                buffers.push(STANDARD.decode(b64)?);
            } else {
                let bp = parent.join(uri);
                ensure!(fs::canonicalize(&bp)?.starts_with(fs::canonicalize(parent)?), "glTF buffer escapes directory");
                buffers.push(fs::read(bp)?);
            }
        } else if i == 0 && let Some(b) = &glb_bin {
            buffers.push(b.clone());
        } else {
            buffers.push(Vec::new());
        }
    }
    let views = root["bufferViews"].as_array().cloned().unwrap_or_default();
    let accessors = root["accessors"].as_array().cloned().unwrap_or_default();
    let slice_accessor = |idx: usize, expected_elem: usize| -> Option<(&[u8], usize, usize, u64)> {
        let acc = accessors.get(idx)?;
        let bv = views.get(acc["bufferView"].as_u64()? as usize)?;
        let buf = buffers.get(bv["buffer"].as_u64()? as usize)?;
        let boff = usize::try_from(bv["byteOffset"].as_u64().unwrap_or(0)).ok()?
            .checked_add(usize::try_from(acc["byteOffset"].as_u64().unwrap_or(0)).ok()?)?;
        let count = usize::try_from(acc["count"].as_u64()?).ok()?;
        let comp = acc["componentType"].as_u64()?;
        let comp_sz: usize = match comp { 5120 | 5121 => 1, 5122 | 5123 => 2, 5125 | 5126 => 4, _ => return None };
        let elem: usize = match acc["type"].as_str()? { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, _ => return None };
        if elem != expected_elem { return None; }
        let item_sz = comp_sz.checked_mul(elem)?;
        let stride = match bv["byteStride"].as_u64() {
            Some(s) => usize::try_from(s).ok().filter(|&v| v >= item_sz)?,
            None => item_sz,
        };
        if count > 0 {
            let end = boff.checked_add(stride.checked_mul(count - 1)?)?.checked_add(item_sz)?;
            if end > buf.len() { return None; }
        } else if boff > buf.len() {
            return None;
        }
        Some((&buf[boff..], count, stride, comp))
    };

    let mut mats = Vec::new();
    for m in root["materials"].as_array().into_iter().flatten() {
        let pbr = &m["pbrMetallicRoughness"];
        let mut im = ImportedMat::default();
        if let Some(bc) = pbr["baseColorFactor"].as_array().filter(|a| a.len() == 4) {
            im.base_color = [bc[0].as_f64().unwrap_or(1.0) as f32, bc[1].as_f64().unwrap_or(1.0) as f32, bc[2].as_f64().unwrap_or(1.0) as f32, bc[3].as_f64().unwrap_or(1.0) as f32];
        }
        im.metallic = pbr["metallicFactor"].as_f64().unwrap_or(1.0) as f32;
        im.roughness = pbr["roughnessFactor"].as_f64().unwrap_or(1.0) as f32;
        if let Some(ef) = m["emissiveFactor"].as_array().filter(|a| a.len() == 3) {
            im.emission = [ef[0].as_f64().unwrap_or(0.0) as f32, ef[1].as_f64().unwrap_or(0.0) as f32, ef[2].as_f64().unwrap_or(0.0) as f32];
            if im.emission.iter().any(|&v| v > 0.0) { im.emission_strength = 1.0; }
        }
        mats.push(im);
    }

    let nodes = root["nodes"].as_array().cloned().unwrap_or_default();
    let mut has_parent = vec![false; nodes.len()];
    for n in &nodes {
        for c in n["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
            if let Some(s) = has_parent.get_mut(c as usize) { *s = true; }
        }
    }
    let meshes = root["meshes"].as_array().cloned().unwrap_or_default();
    let mut out = Vec::new();

    fn node_mat(n: &Value) -> Mat4 {
        if let Some(m) = n["matrix"].as_array().filter(|a| a.len() == 16) {
            let mut cols = [0.0f32; 16];
            for (i, v) in m.iter().enumerate() { cols[i] = v.as_f64().unwrap_or(0.0) as f32; }
            return Mat4::from_cols_array(&cols);
        }
        let t = n["translation"].as_array().filter(|a| a.len() == 3).map(|a| Vec3::new(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32)).unwrap_or(Vec3::ZERO);
        let r_raw = n["rotation"].as_array().filter(|a| a.len() == 4).map(|a| Quat::from_xyzw(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32, a[3].as_f64().unwrap_or(1.0) as f32)).unwrap_or(Quat::IDENTITY);
        let r = if r_raw.length_squared().is_finite() && r_raw.length_squared() > 1e-12 { r_raw.normalize() } else { Quat::IDENTITY };
        let s = n["scale"].as_array().filter(|a| a.len() == 3).map(|a| Vec3::new(a[0].as_f64().unwrap_or(1.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32)).unwrap_or(Vec3::ONE);
        Mat4::from_scale_rotation_translation(s, r, t)
    }

    let mut visited = vec![false; nodes.len()];
    let mut stack: Vec<(usize, Mat4)> = (0..nodes.len()).filter(|&i| !has_parent[i]).map(|i| (i, Mat4::IDENTITY)).collect();
    while let Some((ni, parent_m)) = stack.pop() {
        if ni >= nodes.len() || visited[ni] { continue; }
        visited[ni] = true;
        let n = &nodes[ni];
        let world = parent_m * node_mat(n);
        let flip = world.determinant() < 0.0;
        if let Some(mi) = n["mesh"].as_u64()
            && let Some(m) = meshes.get(mi as usize)
        {
            let base_name = n["name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("Imported");
            let prims = m["primitives"].as_array().cloned().unwrap_or_default();
            for (pi, prim) in prims.iter().enumerate() {
                if prim["mode"].as_u64().unwrap_or(4) != 4 { continue; }
                let Some(pos_idx) = prim["attributes"]["POSITION"].as_u64() else { continue };
                let Some((pbuf, pcnt, pstride, 5126)) = slice_accessor(pos_idx as usize, 3) else { continue };
                // Exact bit-canonical weld (collapsing -0.0 -> 0.0) so UV/normal-split glTF vertices stay watertight for QA & CSG.
                let mut weld: HashMap<[u32; 3], u32> = HashMap::with_capacity(pcnt);
                let mut remap = Vec::with_capacity(pcnt);
                let mut positions = Vec::with_capacity(pcnt);
                let mut ok_pos = true;
                for k in 0..pcnt {
                    let o = k * pstride;
                    let (Some(x), Some(y), Some(z)) = (read_le_f32(pbuf, o), read_le_f32(pbuf, o + 4), read_le_f32(pbuf, o + 8)) else {
                        ok_pos = false;
                        break;
                    };
                    let v = world.transform_point3(Vec3::new(x, y, z));
                    let p3 = [v.x, -v.z, v.y];
                    let key = [
                        (if p3[0] == 0.0 { 0.0f32 } else { p3[0] }).to_bits(),
                        (if p3[1] == 0.0 { 0.0f32 } else { p3[1] }).to_bits(),
                        (if p3[2] == 0.0 { 0.0f32 } else { p3[2] }).to_bits(),
                    ];
                    let id = *weld.entry(key).or_insert_with(|| {
                        let next = positions.len() as u32;
                        positions.push(p3);
                        next
                    });
                    remap.push(id);
                }
                if !ok_pos { continue; }
                let raw_idx: Vec<u32> = if let Some(ii) = prim["indices"].as_u64()
                    && let Some((ibuf, icnt, istride, icomp)) = slice_accessor(ii as usize, 1)
                {
                    (0..icnt).filter_map(|k| {
                        let o = k * istride;
                        match icomp {
                            5121 => ibuf.get(o).map(|&b| u32::from(b)),
                            5123 => read_le_u16(ibuf, o).map(u32::from),
                            5125 => read_le_u32(ibuf, o),
                            _ => None,
                        }
                    }).collect()
                } else {
                    (0..pcnt as u32).collect()
                };
                let mut indices = Vec::with_capacity(raw_idx.len() / 3);
                for tri in raw_idx.as_chunks::<3>().0 {
                    if let (Some(&a), Some(&b), Some(&c)) = (remap.get(tri[0] as usize), remap.get(tri[1] as usize), remap.get(tri[2] as usize))
                        && a != b && b != c && a != c
                    {
                        indices.push(if flip { [a, c, b] } else { [a, b, c] });
                    }
                }
                if indices.is_empty() { continue; }
                let mat = prim["material"].as_u64().and_then(|i| mats.get(i as usize)).cloned().unwrap_or_default();
                let name = if prims.len() > 1 { format!("{base_name}_{pi}") } else { base_name.to_owned() };
                out.push(ImportedMesh { name, positions, indices, mat });
            }
        }
        for c in n["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
            if let Ok(ci) = usize::try_from(c) && ci < nodes.len() && !visited[ci] {
                stack.push((ci, world));
            }
        }
    }
    Ok(out)
}

fn load_obj(path: &Path) -> Result<Vec<ImportedMesh>> {
    let text = fs::read_to_string(path).with_context(|| format!("read '{}'", path.display()))?;
    let mut all_v: Vec<[f32; 3]> = Vec::new();
    let mut groups: Vec<(String, Vec<[u32; 3]>)> = Vec::new();
    let mut cur_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported").to_owned();
    let mut cur_tris: Vec<[u32; 3]> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if let Some(rest) = s.strip_prefix("v ") {
            let nums: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if nums.len() >= 3 { all_v.push([nums[0], nums[1], nums[2]]); }
        } else if let Some(rest) = s.strip_prefix("o ").or_else(|| s.strip_prefix("g ")) {
            if !cur_tris.is_empty() {
                groups.push((cur_name.clone(), std::mem::take(&mut cur_tris)));
            }
            let n = rest.trim();
            if !n.is_empty() { cur_name = n.to_owned(); }
        } else if let Some(rest) = s.strip_prefix("f ") {
            let idxs: Vec<u32> = rest.split_whitespace().filter_map(|tok| {
                let raw: i64 = tok.split('/').next()?.parse().ok()?;
                let resolved = if raw < 0 { all_v.len() as i64 + raw } else { raw - 1 };
                u32::try_from(resolved).ok().filter(|&v| (v as usize) < all_v.len())
            }).collect();
            if idxs.len() >= 3 {
                for k in 1..(idxs.len() - 1) {
                    cur_tris.push([idxs[0], idxs[k], idxs[k + 1]]);
                }
            }
        }
    }
    if !cur_tris.is_empty() { groups.push((cur_name, cur_tris)); }
    let mut out = Vec::new();
    for (name, tris) in groups {
        let mut remap = HashMap::new();
        let mut positions = Vec::new();
        let mut indices = Vec::with_capacity(tris.len());
        for t in tris {
            let mut nt = [0u32; 3];
            for k in 0..3 {
                nt[k] = *remap.entry(t[k]).or_insert_with(|| {
                    let id = positions.len() as u32;
                    positions.push(all_v[t[k] as usize]);
                    id
                });
            }
            indices.push(nt);
        }
        out.push(ImportedMesh { name, positions, indices, mat: ImportedMat::default() });
    }
    Ok(out)
}

fn load_stl(path: &Path) -> Result<Vec<ImportedMesh>> {
    let bytes = fs::read(path).with_context(|| format!("read '{}'", path.display()))?;
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported").to_owned();
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    if bytes.len() >= 84 {
        let count = read_le_u32(&bytes, 80).unwrap_or(0) as usize;
        if count.checked_mul(50).and_then(|n| n.checked_add(84)) == Some(bytes.len()) {
            for i in 0..count {
                let o = 84 + i * 50 + 12;
                let base = positions.len() as u32;
                for v in 0..3 {
                    let vo = o + v * 12;
                    positions.push([read_le_f32(&bytes, vo).unwrap(), read_le_f32(&bytes, vo + 4).unwrap(), read_le_f32(&bytes, vo + 8).unwrap()]);
                }
                indices.push([base, base + 1, base + 2]);
            }
            return Ok(vec![ImportedMesh { name, positions, indices, mat: ImportedMat::default() }]);
        }
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut tri = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if let Some(rest) = s.strip_prefix("vertex ") {
            let n: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if n.len() >= 3 { tri.push([n[0], n[1], n[2]]); }
            if tri.len() == 3 {
                let base = positions.len() as u32;
                positions.append(&mut tri);
                indices.push([base, base + 1, base + 2]);
            }
        }
    }
    Ok(vec![ImportedMesh { name, positions, indices, mat: ImportedMat::default() }])
}

pub(super) fn import_file(draft: &mut Draft, p: &Value) -> Result<Value> {
    let raw = p["path"].as_str().ok_or_else(|| diag::err("BA301", "import() requires a file path", None, "doc.import('model.glb')", None))?;
    let path = resolve_confined(draft, raw)?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let loaded = match ext.as_str() {
        "blend" => load_blend(&path)?,
        "glb" | "gltf" => load_gltf(&path)?,
        "obj" => load_obj(&path)?,
        "stl" => load_stl(&path)?,
        other => bail!("error[BA404]: unsupported import format '.{other}' (supported: .blend, .glb, .gltf, .obj, .stl)"),
    };
    let prefix = p["prefix"].as_str().unwrap_or("");
    let replace = p["replace"].as_bool().unwrap_or(false);
    let scale = p["scale"].as_f64().unwrap_or(1.0) as f32;
    let offset = p["at"].as_array().or_else(|| p["offset"].as_array()).filter(|a| a.len() == 3).map(|a| {
        [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32]
    }).unwrap_or([0.0; 3]);

    let mut imported = Vec::new();
    for mut item in loaded {
        if scale != 1.0 || offset != [0.0; 3] {
            for pt in &mut item.positions {
                pt[0] = pt[0] * scale + offset[0];
                pt[1] = pt[1] * scale + offset[1];
                pt[2] = pt[2] * scale + offset[2];
            }
        }
        let mut name = if prefix.is_empty() { item.name.clone() } else { format!("{prefix}{}", item.name) };
        if name.is_empty() { name = "Imported".into(); }
        if name.len() >= 64 { name.truncate(63); }
        let vcount = item.positions.len();
        let tcount = item.indices.len();
        let geom = Geometry { positions: item.positions, indices: item.indices };
        let final_name = if replace && let Some(ex) = draft.doc.meshes.iter_mut().find(|m| m.name == name) {
            ex.geometry = geom;
            ex.transform = Transform::default();
            draft.dirty = true;
            name
        } else {
            let res = draft.add("Imported", &json!({"name": name}), geom)?;
            draft.dirty = true;
            res["object"].as_str().unwrap_or(&name).to_owned()
        };
        imported.push(json!({
            "name": final_name,
            "vertices": vcount,
            "triangles": tcount,
            "mat": {
                "base_color": item.mat.base_color,
                "metallic": item.mat.metallic,
                "roughness": item.mat.roughness,
                "emission": item.mat.emission,
                "emission_strength": item.mat.emission_strength,
                "transmission": item.mat.transmission,
            },
        }));
    }
    Ok(json!({
        "ok": true,
        "path": path,
        "format": ext,
        "count": imported.len(),
        "parts": imported,
    }))
}

/// Compare two committed meshes (vertex/tri counts, AABB delta, bidirectional nearest-vertex Hausdorff/mean mm).
pub(super) fn compare_meshes(draft: &Draft, p: &Value) -> Result<Value> {
    let a_name = p["a"].as_str().or_else(|| p["object_a"].as_str()).ok_or_else(|| diag::err("BA301", "compare requires 'a' and 'b' part names", None, "", None))?;
    let b_name = p["b"].as_str().or_else(|| p["object_b"].as_str()).ok_or_else(|| diag::err("BA301", "compare requires 'a' and 'b' part names", None, "", None))?;
    let oa = draft.doc.meshes.iter().find(|m| m.name == a_name).ok_or_else(|| diag::err("BA202", format!("part '{a_name}' not found"), None, "", None))?;
    let ob = draft.doc.meshes.iter().find(|m| m.name == b_name).ok_or_else(|| diag::err("BA202", format!("part '{b_name}' not found"), None, "", None))?;
    let ma = oa.transform.matrix();
    let mb = ob.transform.matrix();
    let pa: Vec<Vec3> = oa.geometry.positions.iter().map(|&v| ma.transform_point3(Vec3::from_array(v))).collect();
    let pb: Vec<Vec3> = ob.geometry.positions.iter().map(|&v| mb.transform_point3(Vec3::from_array(v))).collect();
    // Stride to keep worst-case O(N*M) comparison bounded in wall time while sampling uniformly across the entire mesh.
    let stride = |n: usize| (n / 2048).max(1);
    let directed = |src: &[Vec3], dst: &[Vec3]| -> (f32, f32) {
        if src.is_empty() || dst.is_empty() { return (0.0, 0.0); }
        let ss = stride(src.len());
        let ds = stride(dst.len());
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f64;
        let mut cnt = 0usize;
        for &p in src.iter().step_by(ss) {
            let mut best = f32::INFINITY;
            for &q in dst.iter().step_by(ds) {
                let d2 = p.distance_squared(q);
                if d2 < best { best = d2; }
            }
            let d = best.sqrt();
            if d > max_d { max_d = d; }
            sum_d += d as f64;
            cnt += 1;
        }
        (max_d, if cnt > 0 { (sum_d / cnt as f64) as f32 } else { 0.0 })
    };
    let (h_ab, m_ab) = directed(&pa, &pb);
    let (h_ba, m_ba) = directed(&pb, &pa);
    let hausdorff_mm = (h_ab.max(h_ba) * 1000.0 * 100.0).round() / 100.0;
    let mean_mm = ((m_ab + m_ba) * 0.5 * 1000.0 * 100.0).round() / 100.0;
    Ok(json!({
        "ok": true,
        "a": a_name,
        "b": b_name,
        "vertices_a": oa.geometry.positions.len(),
        "vertices_b": ob.geometry.positions.len(),
        "triangles_a": oa.geometry.indices.len(),
        "triangles_b": ob.geometry.indices.len(),
        "hausdorff_mm": hausdorff_mm,
        "mean_mm": mean_mm,
    }))
}