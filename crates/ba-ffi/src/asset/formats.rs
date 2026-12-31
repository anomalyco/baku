//! Universal native asset import/export for GLB, FBX, OBJ, STL, PLY, USD/USDA, and BVH.
use super::*;
use anyhow::{Context, anyhow, bail, ensure};
use ba_data_abi::blend::writer::{Geometry, MeshObject, Scene, Shader, Transform};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

pub(super) fn load_mesh_geometry_from_file(path: &Path) -> anyhow::Result<Geometry> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let imp = match ext.as_str() {
        "obj" => import_obj(path)?,
        "stl" => import_stl(path)?,
        "ply" => import_ply(path)?,
        "fbx" => import_fbx(path)?,
        "usd" | "usda" => import_usda(path)?,
        "glb" | "gltf" => Import::glb(path)?,
        "blend" => Import::blend(path)?,
        _ => bail!("unsupported mesh sequence format: .{ext}"),
    };
    imp.objects
        .into_iter()
        .next()
        .map(|o| o.geometry)
        .ok_or_else(|| anyhow!("no mesh geometry found in {}", path.display()))
}

pub(super) fn import_any(path: &Path) -> anyhow::Result<Import> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "blend" => Import::blend(path),
        "glb" | "gltf" => Import::glb(path),
        "fbx" => import_fbx(path),
        "obj" => import_obj(path),
        "stl" => import_stl(path),
        "ply" => import_ply(path),
        "usd" | "usda" => import_usda(path),
        "bvh" => import_bvh(path),
        _ => bail!("unsupported asset format '.{ext}' (supported: blend, glb, gltf, fbx, obj, stl, ply, usd, usda, bvh)"),
    }
}

pub(super) fn export_any(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "blend" => {
            let bytes = scene.encode(ba_data_abi::blend::Compression::Raw)?;
            fs::write(path, bytes)?;
            Ok(())
        }
        "glb" => export_glb(scene, path),
        "fbx" => export_fbx(scene, path),
        "obj" => export_obj(scene, path),
        "stl" => export_stl(scene, path),
        "ply" => export_ply(scene, path),
        "usd" | "usda" => export_usda(scene, path),
        "bvh" => export_bvh(scene, path),
        _ => bail!("unsupported export format '.{ext}' (supported: blend, glb, fbx, obj, stl, ply, usd, usda, bvh)"),
    }
}

// ---------------------------------------------------------------------------
// OBJ
// ---------------------------------------------------------------------------

fn import_obj(path: &Path) -> anyhow::Result<Import> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut all_v: Vec<[f32; 3]> = Vec::new();
    let mut all_vt: Vec<[f32; 2]> = Vec::new();
    let mut out = Import::default();
    let mut cur_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ObjMesh")
        .to_owned();
    let mut cur_faces: Vec<Vec<(usize, Option<usize>)>> = Vec::new();

    let flush = |name: &str,
                 faces: &mut Vec<Vec<(usize, Option<usize>)>>,
                 all_v: &[[f32; 3]],
                 all_vt: &[[f32; 2]],
                 out: &mut Import|
     -> anyhow::Result<()> {
        if faces.is_empty() {
            return Ok(());
        }
        let mut remap: HashMap<usize, i32> = HashMap::new();
        let mut positions = Vec::new();
        let mut corner_verts = Vec::new();
        let mut face_offsets = vec![0i32];
        let mut uvs = Vec::new();
        let any_uv = faces.iter().flatten().any(|(_, vt)| vt.is_some());
        for f in faces.drain(..) {
            if f.len() < 3 {
                continue;
            }
            for (vi, vt) in f {
                let idx = *remap.entry(vi).or_insert_with(|| {
                    let i = positions.len() as i32;
                    positions.push(all_v[vi]);
                    i
                });
                corner_verts.push(idx);
                if any_uv {
                    uvs.push(vt.and_then(|t| all_vt.get(t).copied()).unwrap_or([0.0, 0.0]));
                }
            }
            face_offsets.push(corner_verts.len() as i32);
        }
        if face_offsets.len() > 1 {
            out.objects.push(MeshObject {
                name: name.to_owned(),
                geometry: Geometry {
                    positions,
                    edges: Vec::new(),
                    corner_verts,
                    face_offsets,
                    uvs,
                    material_indices: Vec::new(),
                },
                transform: Transform::default(),
            });
        }
        Ok(())
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let x: f32 = parts.next().context("obj v.x")?.parse()?;
                let y: f32 = parts.next().context("obj v.y")?.parse()?;
                let z: f32 = parts.next().context("obj v.z")?.parse()?;
                all_v.push([x, y, z]);
            }
            "vt" => {
                let u: f32 = parts.next().context("obj vt.u")?.parse()?;
                let v: f32 = parts.next().unwrap_or("0").parse()?;
                all_vt.push([u, v]);
            }
            "o" | "g" => {
                flush(&cur_name, &mut cur_faces, &all_v, &all_vt, &mut out)?;
                if let Some(n) = parts.next() {
                    cur_name = n.to_owned();
                }
            }
            "f" => {
                let mut face = Vec::new();
                for tok in parts {
                    let mut segs = tok.split('/');
                    let vi_raw: isize = segs.next().context("obj face index")?.parse()?;
                    let vi = if vi_raw > 0 {
                        (vi_raw - 1) as usize
                    } else {
                        all_v
                            .len()
                            .checked_add_signed(vi_raw)
                            .context("obj negative v index out of range")?
                    };
                    ensure!(vi < all_v.len(), "obj vertex index out of range");
                    let vt = match segs.next() {
                        Some(s) if !s.is_empty() => {
                            let ti: isize = s.parse()?;
                            let idx = if ti > 0 {
                                (ti - 1) as usize
                            } else {
                                all_vt
                                    .len()
                                    .checked_add_signed(ti)
                                    .context("obj negative vt index")?
                            };
                            Some(idx)
                        }
                        _ => None,
                    };
                    face.push((vi, vt));
                }
                if face.len() >= 3 {
                    cur_faces.push(face);
                }
            }
            _ => {}
        }
    }
    flush(&cur_name, &mut cur_faces, &all_v, &all_vt, &mut out)?;
    ensure!(!out.objects.is_empty(), "OBJ contained no faces");
    Ok(out)
}

fn export_obj(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut text = String::from("# Baku Wavefront OBJ export\n");
    let mut v_base = 1usize;
    let mut vt_base = 1usize;
    for obj in &scene.meshes {
        let g = &obj.geometry;
        if g.face_offsets.len() < 2 {
            continue;
        }
        let m = scene::mat4_from_transform(&obj.transform)?;
        let _ = writeln!(text, "o {}", obj.name);
        for &p in &g.positions {
            let wp = m.transform_point3(Vec3::from(p));
            // Blender/OBJ is Y-up: convert world Z-up (x, y, z) to (x, z, -y).
            // This is a proper rotation, so winding and UVs stay as written.
            let _ = writeln!(text, "v {} {} {}", wp.x, wp.z, -wp.y);
        }
        let has_uv = g.uvs.len() == g.corner_verts.len() && !g.uvs.is_empty();
        if has_uv {
            for &[u, v] in &g.uvs {
                let _ = writeln!(text, "vt {u} {v}");
            }
        }
        for w in g.face_offsets.windows(2) {
            let start = w[0] as usize;
            let end = w[1] as usize;
            text.push('f');
            for (offset, &cv) in g.corner_verts[start..end].iter().enumerate() {
                let vi = cv as usize + v_base;
                if has_uv {
                    let ti = start + offset + vt_base;
                    let _ = write!(text, " {vi}/{ti}");
                } else {
                    let _ = write!(text, " {vi}");
                }
            }
            text.push('\n');
        }
        v_base += g.positions.len();
        if has_uv {
            vt_base += g.uvs.len();
        }
    }
    fs::write(path, text)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// STL (binary & ASCII)
// ---------------------------------------------------------------------------

fn import_stl(path: &Path) -> anyhow::Result<Import> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut corner_verts: Vec<i32> = Vec::new();
    let mut face_offsets: Vec<i32> = vec![0];
    let mut dedup: HashMap<[u32; 3], i32> = HashMap::new();
    let mut add_vert = |p: [f32; 3]| -> i32 {
        let key = p.map(|v| if v == 0.0 { 0u32 } else { v.to_bits() });
        *dedup.entry(key).or_insert_with(|| {
            let i = positions.len() as i32;
            positions.push(p);
            i
        })
    };

    let is_binary = bytes.len() >= 84 && {
        let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
        bytes.len() == 84 + tri_count * 50
    };

    if is_binary {
        let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
        for i in 0..tri_count {
            let off = 84 + i * 50 + 12; // skip facet normal
            for k in 0..3 {
                let o = off + k * 12;
                let p = [
                    f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()),
                    f32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap()),
                    f32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap()),
                ];
                ensure!(p.iter().all(|v| v.is_finite()), "nonfinite STL vertex");
                corner_verts.push(add_vert(p));
            }
            face_offsets.push(corner_verts.len() as i32);
        }
    } else {
        let text = std::str::from_utf8(&bytes).context("invalid ASCII STL")?;
        let mut tri = Vec::with_capacity(3);
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("vertex") {
                let nums: Vec<f32> = rest
                    .split_whitespace()
                    .map(|s| s.parse::<f32>())
                    .collect::<std::result::Result<_, _>>()?;
                ensure!(nums.len() == 3, "invalid ASCII STL vertex");
                tri.push(add_vert([nums[0], nums[1], nums[2]]));
                if tri.len() == 3 {
                    corner_verts.append(&mut tri);
                    face_offsets.push(corner_verts.len() as i32);
                }
            }
        }
    }
    ensure!(face_offsets.len() > 1, "STL contained no triangles");
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("StlMesh")
        .to_owned();
    let mut out = Import::default();
    out.objects.push(MeshObject {
        name,
        geometry: Geometry {
            positions,
            edges: Vec::new(),
            corner_verts,
            face_offsets,
            uvs: Vec::new(),
            material_indices: Vec::new(),
        },
        transform: Transform::default(),
    });
    Ok(out)
}

fn export_stl(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3])> = Vec::new();
    for obj in &scene.meshes {
        let m = scene::mat4_from_transform(&obj.transform)?;
        let g = &obj.geometry;
        for w in g.face_offsets.windows(2) {
            let face = &g.corner_verts[w[0] as usize..w[1] as usize];
            for i in 1..face.len().saturating_sub(1) {
                let p0 = m.transform_point3(Vec3::from(g.positions[face[0] as usize])).to_array();
                let p1 = m.transform_point3(Vec3::from(g.positions[face[i] as usize])).to_array();
                let p2 = m.transform_point3(Vec3::from(g.positions[face[i + 1] as usize])).to_array();
                tris.push((p0, p1, p2));
            }
        }
    }
    let mut out = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    header[..15].copy_from_slice(b"Baku binary STL");
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (a, b, c) in tris {
        let n = (Vec3::from(b) - Vec3::from(a))
            .cross(Vec3::from(c) - Vec3::from(a))
            .normalize_or_zero()
            .to_array();
        for v in [n, a, b, c] {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// PLY (ASCII & binary little-endian)
// ---------------------------------------------------------------------------

fn ply_type_bytes(ty: &str) -> Option<usize> {
    match ty {
        "char" | "uchar" | "int8" | "uint8" => Some(1),
        "short" | "ushort" | "int16" | "uint16" => Some(2),
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => Some(4),
        "double" | "float64" => Some(8),
        _ => None,
    }
}

fn read_ply_scalar_f32(buf: &[u8], off: &mut usize, ty: &str) -> anyhow::Result<f32> {
    let sz = ply_type_bytes(ty).ok_or_else(|| anyhow!("unknown PLY type {ty}"))?;
    ensure!(*off + sz <= buf.len(), "truncated binary PLY");
    let s = &buf[*off..*off + sz];
    *off += sz;
    Ok(match ty {
        "float" | "float32" => f32::from_le_bytes(s.try_into().unwrap()),
        "double" | "float64" => f64::from_le_bytes(s.try_into().unwrap()) as f32,
        "uchar" | "uint8" => s[0] as f32,
        "char" | "int8" => s[0] as i8 as f32,
        "short" | "int16" => i16::from_le_bytes(s.try_into().unwrap()) as f32,
        "ushort" | "uint16" => u16::from_le_bytes(s.try_into().unwrap()) as f32,
        "int" | "int32" => i32::from_le_bytes(s.try_into().unwrap()) as f32,
        "uint" | "uint32" => u32::from_le_bytes(s.try_into().unwrap()) as f32,
        _ => unreachable!(),
    })
}

fn read_ply_scalar_u32(buf: &[u8], off: &mut usize, ty: &str) -> anyhow::Result<u32> {
    Ok(read_ply_scalar_f32(buf, off, ty)?.round().max(0.0) as u32)
}

fn import_ply(path: &Path) -> anyhow::Result<Import> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let header_end = bytes
        .windows(b"end_header".len())
        .position(|w| w == b"end_header")
        .ok_or_else(|| anyhow!("PLY missing end_header"))?;
    let mut data_start = header_end + b"end_header".len();
    if bytes.get(data_start) == Some(&b'\r') {
        data_start += 1;
    }
    if bytes.get(data_start) == Some(&b'\n') {
        data_start += 1;
    }
    let header = std::str::from_utf8(&bytes[..header_end]).context("non-UTF8 PLY header")?;
    let mut is_binary = false;
    let mut v_count = 0usize;
    let mut f_count = 0usize;
    let mut section = "";
    let mut v_props: Vec<(String, String)> = Vec::new();
    let mut f_list_types = ("uchar".to_owned(), "int".to_owned());

    for line in header.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" if parts.len() >= 2 => {
                is_binary = parts[1] == "binary_little_endian";
                ensure!(
                    parts[1] == "ascii" || is_binary,
                    "unsupported PLY format {}",
                    parts[1]
                );
            }
            "element" if parts.len() >= 3 => {
                section = parts[1];
                if section == "vertex" {
                    v_count = parts[2].parse()?;
                } else if section == "face" {
                    f_count = parts[2].parse()?;
                }
            }
            "property" if section == "vertex" && parts.len() >= 3 => {
                v_props.push((parts[1].to_owned(), parts[2].to_owned()));
            }
            "property" if section == "face" && parts.len() >= 5 && parts[1] == "list" => {
                f_list_types = (parts[2].to_owned(), parts[3].to_owned());
            }
            _ => {}
        }
    }
    ensure!(v_count > 0 && f_count > 0, "PLY must have vertices and faces");
    let mut positions = Vec::with_capacity(v_count);
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];

    if is_binary {
        let mut off = data_start;
        for _ in 0..v_count {
            let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
            for (ty, name) in &v_props {
                let val = read_ply_scalar_f32(&bytes, &mut off, ty)?;
                match name.as_str() {
                    "x" => x = val,
                    "y" => y = val,
                    "z" => z = val,
                    _ => {}
                }
            }
            positions.push([x, y, z]);
        }
        for _ in 0..f_count {
            let n = read_ply_scalar_u32(&bytes, &mut off, &f_list_types.0)? as usize;
            ensure!(n >= 3, "degenerate PLY face");
            for _ in 0..n {
                let vi = read_ply_scalar_u32(&bytes, &mut off, &f_list_types.1)? as usize;
                ensure!(vi < v_count, "PLY face index out of range");
                corner_verts.push(vi as i32);
            }
            face_offsets.push(corner_verts.len() as i32);
        }
    } else {
        let body = std::str::from_utf8(&bytes[data_start..]).context("invalid ASCII PLY body")?;
        let mut lines = body.lines().filter(|l| !l.trim().is_empty());
        let ix = v_props.iter().position(|(_, n)| n == "x").unwrap_or(0);
        let iy = v_props.iter().position(|(_, n)| n == "y").unwrap_or(1);
        let iz = v_props.iter().position(|(_, n)| n == "z").unwrap_or(2);
        for _ in 0..v_count {
            let line = lines.next().context("truncated ASCII PLY vertices")?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            positions.push([
                toks[ix].parse()?,
                toks[iy].parse()?,
                toks[iz].parse()?,
            ]);
        }
        for _ in 0..f_count {
            let line = lines.next().context("truncated ASCII PLY faces")?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            let n: usize = toks[0].parse()?;
            ensure!(n >= 3 && toks.len() > n, "invalid ASCII PLY face");
            for tok in &toks[1..=n] {
                let vi: usize = tok.parse()?;
                ensure!(vi < v_count, "PLY face index out of range");
                corner_verts.push(vi as i32);
            }
            face_offsets.push(corner_verts.len() as i32);
        }
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("PlyMesh")
        .to_owned();
    let mut out = Import::default();
    out.objects.push(MeshObject {
        name,
        geometry: Geometry {
            positions,
            edges: Vec::new(),
            corner_verts,
            face_offsets,
            uvs: Vec::new(),
            material_indices: Vec::new(),
        },
        transform: Transform::default(),
    });
    Ok(out)
}

fn export_ply(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for obj in &scene.meshes {
        let m = scene::mat4_from_transform(&obj.transform)?;
        let g = &obj.geometry;
        let base = verts.len() as u32;
        for &p in &g.positions {
            verts.push(m.transform_point3(Vec3::from(p)).to_array());
        }
        for w in g.face_offsets.windows(2) {
            faces.push(
                g.corner_verts[w[0] as usize..w[1] as usize]
                    .iter()
                    .map(|&v| base + v as u32)
                    .collect(),
            );
        }
    }
    let mut out = format!(
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        verts.len(),
        faces.len()
    );
    for [x, y, z] in verts {
        let _ = writeln!(out, "{x} {y} {z}");
    }
    for f in faces {
        let _ = write!(out, "{}", f.len());
        for vi in f {
            let _ = write!(out, " {vi}");
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FBX (ufbx reader + ufbx-write binary writer)
// ---------------------------------------------------------------------------

fn import_fbx(path: &Path) -> anyhow::Result<Import> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_z_up(),
        target_unit_meters: 1.0,
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        ..Default::default()
    };
    let scene = ufbx::load_memory(&bytes, opts).map_err(|e| anyhow!("ufbx: {}", e.description))?;
    let mut out = Import::default();
    for mat in &scene.materials {
        let c = mat.pbr.base_color.value_vec4;
        let r = if mat.pbr.roughness.has_value {
            mat.pbr.roughness.value_vec4.x as f32
        } else {
            0.5
        };
        let m = if mat.pbr.metalness.has_value {
            mat.pbr.metalness.value_vec4.x as f32
        } else {
            0.0
        };
        out.materials.push(Shader {
            name: if mat.element.name.is_empty() {
                format!("FbxMat.{}", out.materials.len())
            } else {
                mat.element.name.to_string()
            },
            base_color: [c.x as f32, c.y as f32, c.z as f32, 1.0],
            roughness: r.clamp(0.0, 1.0),
            metallic: m.clamp(0.0, 1.0),
            bump_strength: 0.0,
            ..Default::default()
        });
    }
    let mat_lookup: HashMap<u32, i32> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(i, m)| (m.element.element_id, i as i32))
        .collect();
    for node in &scene.nodes {
        let Some(mesh) = &node.mesh else {
            continue;
        };
        if mesh.faces.is_empty() {
            continue;
        }
        let positions: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .map(|v| [v.x as f32, v.y as f32, v.z as f32])
            .collect();
        let mut corner_verts = Vec::new();
        let mut face_offsets = vec![0i32];
        let mut uvs = Vec::new();
        let has_uv = !mesh.vertex_uv.indices.is_empty() || !mesh.vertex_uv.values.is_empty();
        let mut material_indices = Vec::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            let start = f.index_begin as usize;
            let end = start + f.num_indices as usize;
            for idx in start..end {
                corner_verts.push(mesh.vertex_indices[idx] as i32);
                if has_uv {
                    let uv = mesh.vertex_uv[idx];
                    uvs.push([uv.x as f32, uv.y as f32]);
                }
            }
            face_offsets.push(corner_verts.len() as i32);
            if !node.materials.is_empty() {
                let slot = mesh.face_material.get(fi).copied().unwrap_or(0) as usize;
                let mat_id = node
                    .materials
                    .get(slot)
                    .and_then(|m| mat_lookup.get(&m.element.element_id))
                    .copied()
                    .unwrap_or(0);
                material_indices.push(mat_id);
            }
        }
        let gm = &node.geometry_to_world;
        let mat4 = Mat4::from_cols_array(&[
            gm.m00 as f32,
            gm.m10 as f32,
            gm.m20 as f32,
            0.0,
            gm.m01 as f32,
            gm.m11 as f32,
            gm.m21 as f32,
            0.0,
            gm.m02 as f32,
            gm.m12 as f32,
            gm.m22 as f32,
            0.0,
            gm.m03 as f32,
            gm.m13 as f32,
            gm.m23 as f32,
            1.0,
        ]);
        let transform = scene::transform_from_mat4(mat4).unwrap_or_default();
        out.objects.push(MeshObject {
            name: if node.element.name.is_empty() {
                format!("FbxMesh.{}", out.objects.len())
            } else {
                node.element.name.to_string()
            },
            geometry: Geometry {
                positions,
                edges: Vec::new(),
                corner_verts,
                face_offsets,
                uvs,
                material_indices,
            },
            transform,
        });
    }
    ensure!(!out.objects.is_empty(), "FBX contained no visible meshes");
    Ok(out)
}

fn export_fbx(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    use ufbx_write::{
        AttributeMapping, BLENDER_COMPAT_CREATOR, CoordinateAxes, CoordinateAxis, FBX_VERSION_7400,
        MaterialType, Scene as FbxScene, Vec2 as FbxVec2, Vec3 as FbxVec3,
    };
    let mut fbx = FbxScene::new(true).map_err(|e| anyhow!("ufbx_write init: {e}"))?;
    fbx.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveZ,
        front: CoordinateAxis::NegativeY,
    });
    fbx.set_unit_scale_factor(100.0);
    let mut mats = Vec::with_capacity(scene.materials.len());
    for mat in &scene.materials {
        let h = fbx.create_material(MaterialType::FbxPhong, &mat.name);
        mats.push(h);
    }
    for obj in &scene.meshes {
        let g = &obj.geometry;
        if g.face_offsets.len() < 2 {
            continue;
        }
        let m = scene::mat4_from_transform(&obj.transform)?;
        let node = fbx.create_node(&obj.name);
        let mesh = fbx.create_mesh(&obj.name);
        let verts: Vec<FbxVec3> = g
            .positions
            .iter()
            .map(|&p| {
                let wp = m.transform_point3(Vec3::from(p));
                FbxVec3 {
                    x: wp.x as f64,
                    y: wp.y as f64,
                    z: wp.z as f64,
                }
            })
            .collect();
        fbx.mesh_set_vertices(mesh, &verts);
        fbx.mesh_set_polygons(mesh, &g.corner_verts, &g.face_offsets)
            .map_err(|e| anyhow!("ufbx_write polygons: {e}"))?;
        if g.uvs.len() == g.corner_verts.len() && !g.uvs.is_empty() {
            let uvs: Vec<FbxVec2> = g
                .uvs
                .iter()
                .map(|&[u, v]| FbxVec2 {
                    x: u as f64,
                    y: v as f64,
                })
                .collect();
            fbx.mesh_set_uvs(mesh, 0, "UVMap", &uvs, AttributeMapping::PolygonVertex);
        }
        if let Some(&first_mat) = g.material_indices.first()
            && let Some(&mh) = mats.get(first_mat.max(0) as usize)
        {
            fbx.node_set_material(node, 0, mh);
        }
        fbx.mesh_add_instance(mesh, node);
    }
    fbx.prepare(false);
    let errors = fbx.take_errors();
    if let Some(err) = fbx.fatal_error().or_else(|| errors.into_iter().next()) {
        bail!("FBX export failed: {err}");
    }
    fbx.save_file(path, FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
        .map(|_| ())
        .map_err(|e| anyhow!("FBX save failed: {e}"))
}

// ---------------------------------------------------------------------------
// GLB (binary glTF 2.0 writer)
// ---------------------------------------------------------------------------

fn export_glb(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes_json = Vec::new();
    let mut nodes_json = Vec::new();

    let push_view = |bin: &mut Vec<u8>,
                     views: &mut Vec<serde_json::Value>,
                     bytes: &[u8],
                     target: u32|
     -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        let idx = views.len();
        views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
            "target": target,
        }));
        idx
    };

    let materials_json: Vec<serde_json::Value> = scene
        .materials
        .iter()
        .map(|m| {
            serde_json::json!({
                "name": m.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": m.base_color,
                    "metallicFactor": m.metallic,
                    "roughnessFactor": m.roughness,
                },
                "emissiveFactor": [
                    m.emission_color[0] * m.emission_strength,
                    m.emission_color[1] * m.emission_strength,
                    m.emission_color[2] * m.emission_strength,
                ],
            })
        })
        .collect();

    for obj in &scene.meshes {
        let g = &obj.geometry;
        if g.face_offsets.len() < 2 {
            continue;
        }
        let m = scene::mat4_from_transform(&obj.transform)?;
        // Convert Z-up to glTF Y-up: (x, z, -y)
        let mut pos_bytes = Vec::with_capacity(g.positions.len() * 12);
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for &p in &g.positions {
            let wp = m.transform_point3(Vec3::from(p));
            let gp = [wp.x, wp.z, -wp.y];
            for k in 0..3 {
                min_p[k] = min_p[k].min(gp[k]);
                max_p[k] = max_p[k].max(gp[k]);
                pos_bytes.extend_from_slice(&gp[k].to_le_bytes());
            }
        }
        let mut idx_bytes = Vec::new();
        let mut tri_indices = 0usize;
        for w in g.face_offsets.windows(2) {
            let face = &g.corner_verts[w[0] as usize..w[1] as usize];
            for i in 1..face.len().saturating_sub(1) {
                for &v in &[face[0], face[i], face[i + 1]] {
                    idx_bytes.extend_from_slice(&(v as u32).to_le_bytes());
                    tri_indices += 1;
                }
            }
        }
        if tri_indices == 0 {
            continue;
        }
        let pos_bv = push_view(&mut bin, &mut buffer_views, &pos_bytes, 34962);
        let idx_bv = push_view(&mut bin, &mut buffer_views, &idx_bytes, 34963);
        let pos_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": g.positions.len(),
            "type": "VEC3",
            "min": min_p,
            "max": max_p,
        }));
        let idx_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": tri_indices,
            "type": "SCALAR",
        }));
        let mut prim = serde_json::json!({
            "attributes": { "POSITION": pos_acc },
            "indices": idx_acc,
        });
        if let Some(&mat) = g.material_indices.first()
            && (mat as usize) < materials_json.len()
        {
            prim["material"] = serde_json::json!(mat);
        }
        let mesh_idx = meshes_json.len();
        meshes_json.push(serde_json::json!({
            "name": obj.name,
            "primitives": [prim],
        }));
        nodes_json.push(serde_json::json!({
            "name": obj.name,
            "mesh": mesh_idx,
        }));
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let root_nodes: Vec<usize> = (0..nodes_json.len()).collect();
    let gltf_json = serde_json::json!({
        "asset": { "version": "2.0", "generator": "Baku" },
        "scene": 0,
        "scenes": [{ "nodes": root_nodes }],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&gltf_json)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    fs::write(path, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// USD / USDA (OpenUSD ASCII reader & writer)
// ---------------------------------------------------------------------------

fn parse_usda_f32_tuples(raw: &str) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(open) = rest.find('(') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find(')') else {
            break;
        };
        let inside = &rest[..close];
        let nums: Vec<f32> = inside
            .split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        if nums.len() == 3 {
            out.push([nums[0], nums[1], nums[2]]);
        }
        rest = &rest[close + 1..];
    }
    out
}

fn parse_usda_i32_list(raw: &str) -> Vec<i32> {
    raw.split(|c: char| c == ',' || c.is_whitespace() || c == '[' || c == ']')
        .filter_map(|s| s.parse::<i32>().ok())
        .collect()
}

fn import_usda(path: &Path) -> anyhow::Result<Import> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(text.trim_start().starts_with("#usda"), "expected #usda ASCII file");
    let mut out = Import::default();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("def Mesh ") {
        rest = &rest[pos + "def Mesh ".len()..];
        let q1 = rest.find('"').context("usda mesh name open quote")?;
        let after_q1 = &rest[q1 + 1..];
        let q2 = after_q1.find('"').context("usda mesh name close quote")?;
        let name = after_q1[..q2].to_owned();
        let brace = after_q1[q2 + 1..].find('{').context("usda mesh block")?;
        let body_start = &after_q1[q2 + 1 + brace + 1..];
        let mut depth = 1usize;
        let mut end_idx = body_start.len();
        for (i, ch) in body_start.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end_idx = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let block = &body_start[..end_idx];
        let extract_array = |key: &str| -> Option<&str> {
            let p = block.find(key)?;
            let after = &block[p + key.len()..];
            let lb = after.find('[')?;
            let rb = after[lb + 1..].find(']')?;
            Some(&after[lb + 1..lb + 1 + rb])
        };
        let positions = extract_array("point3f[] points")
            .map(parse_usda_f32_tuples)
            .unwrap_or_default();
        let counts = extract_array("int[] faceVertexCounts")
            .map(parse_usda_i32_list)
            .unwrap_or_default();
        let indices = extract_array("int[] faceVertexIndices")
            .map(parse_usda_i32_list)
            .unwrap_or_default();
        if !positions.is_empty() && !counts.is_empty() && !indices.is_empty() {
            let mut face_offsets = vec![0i32];
            let mut acc = 0i32;
            for c in counts {
                acc += c;
                face_offsets.push(acc);
            }
            if acc as usize == indices.len() {
                out.objects.push(MeshObject {
                    name,
                    geometry: Geometry {
                        positions,
                        edges: Vec::new(),
                        corner_verts: indices,
                        face_offsets,
                        uvs: Vec::new(),
                        material_indices: Vec::new(),
                    },
                    transform: Transform::default(),
                });
            }
        }
        rest = &body_start[end_idx..];
    }
    ensure!(!out.objects.is_empty(), "USDA contained no meshes");
    Ok(out)
}

fn export_usda(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut out = String::from(
        "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n)\n\ndef Xform \"World\"\n{\n",
    );
    for (idx, obj) in scene.meshes.iter().enumerate() {
        let g = &obj.geometry;
        if g.face_offsets.len() < 2 {
            continue;
        }
        let m = scene::mat4_from_transform(&obj.transform)?;
        let safe_name: String = obj
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let prim_name = if safe_name.is_empty() || safe_name.chars().next().unwrap().is_ascii_digit() {
            format!("Mesh_{idx}")
        } else {
            safe_name
        };
        let _ = writeln!(out, "    def Mesh \"{prim_name}\"\n    {{");
        out.push_str("        int[] faceVertexCounts = [");
        for (i, w) in g.face_offsets.windows(2).enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", w[1] - w[0]);
        }
        out.push_str("]\n        int[] faceVertexIndices = [");
        for (i, &vi) in g.corner_verts.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{vi}");
        }
        out.push_str("]\n        point3f[] points = [");
        for (i, &p) in g.positions.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let wp = m.transform_point3(Vec3::from(p));
            let _ = write!(out, "({}, {}, {})", wp.x, wp.y, wp.z);
        }
        out.push_str("]\n    }\n");
    }
    out.push_str("}\n");
    fs::write(path, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// BVH (Biovision Hierarchy motion capture reader & writer)
// ---------------------------------------------------------------------------

fn import_bvh(path: &Path) -> anyhow::Result<Import> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(text.contains("HIERARCHY"), "BVH missing HIERARCHY section");
    let mut stack: Vec<(String, Vec3)> = Vec::new();
    let mut joints: Vec<(String, Vec3, Option<Vec3>)> = Vec::new();
    let mut pending_name = String::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("ROOT ") {
            pending_name = rest.trim().to_owned();
        } else if let Some(rest) = line.strip_prefix("JOINT ") {
            pending_name = rest.trim().to_owned();
        } else if line.starts_with("End Site") {
            pending_name = format!(
                "{}_end",
                stack.last().map(|(n, _)| n.as_str()).unwrap_or("root")
            );
        } else if let Some(rest) = line.strip_prefix("OFFSET ") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if nums.len() == 3 {
                let parent_pos = stack.last().map(|(_, p)| *p);
                let pos = parent_pos.unwrap_or(Vec3::ZERO) + Vec3::new(nums[0], nums[1], nums[2]);
                let name = if pending_name.is_empty() {
                    format!("Joint.{}", joints.len())
                } else {
                    std::mem::take(&mut pending_name)
                };
                joints.push((name.clone(), pos, parent_pos));
                stack.push((name, pos));
            }
        } else if line == "}" {
            stack.pop();
        } else if line == "MOTION" {
            break;
        }
    }
    ensure!(!joints.is_empty(), "BVH contained no joints");
    // Build a clean articulated bone visualization mesh for the imported BVH skeleton.
    let mut positions = Vec::new();
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    for (_, pos, parent) in &joints {
        let a = parent.unwrap_or(*pos - Vec3::new(0.0, 0.0, 0.05));
        let b = *pos;
        let d = b - a;
        let len = d.length().max(0.02);
        let dir = if d.length_squared() > 1e-8 {
            d.normalize()
        } else {
            Vec3::Z
        };
        let u = dir.any_orthonormal_vector() * (len * 0.08).max(0.01);
        let v = dir.cross(u);
        let mid = a + dir * (len * 0.2);
        let base = positions.len() as i32;
        positions.extend([
            a.to_array(),
            (mid + u).to_array(),
            (mid + v).to_array(),
            (mid - u).to_array(),
            (mid - v).to_array(),
            b.to_array(),
        ]);
        let tris = [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 1],
            [5, 2, 1],
            [5, 3, 2],
            [5, 4, 3],
            [5, 1, 4],
        ];
        for t in tris {
            for k in t {
                corner_verts.push(base + k);
            }
            face_offsets.push(corner_verts.len() as i32);
        }
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("BvhSkeleton")
        .to_owned();
    let mut out = Import::default();
    out.objects.push(MeshObject {
        name,
        geometry: Geometry {
            positions,
            edges: Vec::new(),
            corner_verts,
            face_offsets,
            uvs: Vec::new(),
            material_indices: Vec::new(),
        },
        transform: Transform::default(),
    });
    Ok(out)
}

fn export_bvh(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    let mut out = String::from("HIERARCHY\nROOT Root\n{\n\tOFFSET 0.0 0.0 0.0\n\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n");
    let mut channel_count = 6usize;
    for obj in &scene.meshes {
        let [x, y, z] = obj.transform.location;
        let safe: String = obj
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let _ = writeln!(
            out,
            "\tJOINT {safe}\n\t{{\n\t\tOFFSET {x} {y} {z}\n\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n\t\tEnd Site\n\t\t{{\n\t\t\tOFFSET 0.0 0.0 0.1\n\t\t}}\n\t}}"
        );
        channel_count += 3;
    }
    out.push_str("}\nMOTION\nFrames: 1\nFrame Time: 0.0416667\n");
    for i in 0..channel_count {
        if i > 0 {
            out.push(' ');
        }
        out.push_str("0.0");
    }
    out.push('\n');
    fs::write(path, out)?;
    Ok(())
}