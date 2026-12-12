//! FBX mesh geometry export: polygons (preserving quads/n-gons), normals, UVs,
//! vertex colors (sRGB), tangents/binormals, and per-face materials.

use std::collections::HashMap;

use ufbx_write::{AttributeMapping, Mesh, Node, Vec2, Vec3, Vec4};

use super::super::scene::{self, Result, rna::R};
use super::{FbxCtx, material};

pub(super) fn write(ctx: &mut FbxCtx<'_>, ob: R, node: Node, mesh: R) -> Result<Option<Mesh>> {
    let polys = mesh.ptr("polygons")?;
    let poly_count = polys.len()?;
    let verts_coll = mesh.ptr("vertices")?;
    let vert_count = verts_coll.len()?;
    if vert_count == 0 {
        return Ok(None);
    }

    let mesh_name = ob
        .ptr("data")
        .and_then(|d| d.string("name"))
        .unwrap_or_else(|_| "Mesh".into());
    let fbx_mesh = ctx.fbx.create_mesh(&mesh_name);
    ctx.fbx.mesh_add_instance(fbx_mesh, node);

    // 1. Vertices in object space (matching bake_space_transform = false).
    let co = verts_coll.floats("co", 3)?;
    let vertices: Vec<Vec3> = co
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vec3 {
            x: v[0] as f64,
            y: v[1] as f64,
            z: v[2] as f64,
        })
        .collect();
    ctx.fbx.mesh_set_vertices(fbx_mesh, &vertices);

    if poly_count == 0 {
        return Ok(Some(fbx_mesh));
    }

    // 2. Polygons: prefix-sum face_offsets of length poly_count + 1.
    let loops = mesh.ptr("loops")?;
    let loop_count = loops.len()?;
    let loop_verts = loops.ints("vertex_index", 1)?;
    let loop_starts = polys.ints("loop_start", 1)?;
    let loop_totals = polys.ints("loop_total", 1)?;

    let mut indices = Vec::with_capacity(loop_count);
    let mut face_offsets = Vec::with_capacity(poly_count + 1);
    face_offsets.push(0i32);
    let mut max_poly_verts = 0i32;
    let mut needs_remap = false;
    for (i, (&start, &total)) in loop_starts.iter().zip(&loop_totals).enumerate() {
        if start as usize != indices.len() {
            needs_remap = true;
        }
        max_poly_verts = max_poly_verts.max(total);
        let s = start.max(0) as usize;
        let t = total.max(0) as usize;
        if s + t > loop_verts.len() {
            return Err(format!(
                "mesh '{mesh_name}' polygon {i} loops [{s}..{}] exceed loop count {}",
                s + t,
                loop_verts.len()
            ));
        }
        indices.extend_from_slice(&loop_verts[s..s + t]);
        face_offsets.push(indices.len() as i32);
    }
    if indices.iter().any(|&v| v < 0 || v as usize >= vert_count) {
        return Err(format!("mesh '{mesh_name}' has out-of-range vertex index"));
    }
    ctx.fbx.mesh_set_polygons(fbx_mesh, &indices, &face_offsets);

    let reorder_loop_vec = |raw: &[f32], width: usize| -> Vec<f32> {
        if !needs_remap {
            return raw.to_vec();
        }
        let mut out = Vec::with_capacity(indices.len() * width);
        for (&start, &total) in loop_starts.iter().zip(&loop_totals) {
            let s = start.max(0) as usize * width;
            let e = s + total.max(0) as usize * width;
            out.extend_from_slice(&raw[s..e]);
        }
        out
    };

    // 3. Normals (matching Blender's normals_domain behavior).
    let domain = mesh
        .string("normals_domain")
        .unwrap_or_else(|_| "CORNER".into());
    if domain == "POINT" {
        let vn = mesh.ptr("vertex_normals")?.floats("vector", 3)?;
        let normals: Vec<Vec3> = vn
            .as_chunks::<3>()
            .0
            .iter()
            .map(|n| Vec3 {
                x: n[0] as f64,
                y: n[1] as f64,
                z: n[2] as f64,
            })
            .collect();
        ctx.fbx
            .mesh_set_normals(fbx_mesh, &normals, AttributeMapping::Vertex);
    } else {
        let cn_raw = mesh.ptr("corner_normals")?.floats("vector", 3)?;
        let cn = reorder_loop_vec(&cn_raw, 3);
        let normals: Vec<Vec3> = cn
            .as_chunks::<3>()
            .0
            .iter()
            .map(|n| Vec3 {
                x: n[0] as f64,
                y: n[1] as f64,
                z: n[2] as f64,
            })
            .collect();
        ctx.fbx
            .mesh_set_normals(fbx_mesh, &normals, AttributeMapping::PolygonVertex);
    }

    // 4. UV layers (Blender & FBX are both V-up — no V-flip).
    let uv_layers = mesh.ptr("uv_layers")?.items()?;
    let mut uv_names = Vec::with_capacity(uv_layers.len());
    for (set_idx, layer) in uv_layers.iter().enumerate() {
        let name = layer.string("name")?;
        let raw = layer.ptr("uv")?.floats("vector", 2)?;
        let data = reorder_loop_vec(&raw, 2);
        let uvs: Vec<Vec2> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|uv| Vec2 {
                x: uv[0] as f64,
                y: uv[1] as f64,
            })
            .collect();
        ctx.fbx.mesh_set_uvs(
            fbx_mesh,
            set_idx as i32,
            &name,
            &uvs,
            AttributeMapping::PolygonVertex,
        );
        uv_names.push(name);
    }

    // 5. Tangents & binormals (when UV layers exist and all faces have <= 4 vertices).
    if !uv_names.is_empty() {
        if max_poly_verts <= 4 {
            match mesh.invoke("calc_tangents") {
                Ok(()) => {
                    let tan_raw = reorder_loop_vec(&loops.floats("tangent", 3)?, 3);
                    let bitan_raw = reorder_loop_vec(&loops.floats("bitangent", 3)?, 3);
                    let tangents: Vec<Vec3> = tan_raw
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|v| Vec3 {
                            x: v[0] as f64,
                            y: v[1] as f64,
                            z: v[2] as f64,
                        })
                        .collect();
                    let binormals: Vec<Vec3> = bitan_raw
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|v| Vec3 {
                            x: v[0] as f64,
                            y: v[1] as f64,
                            z: v[2] as f64,
                        })
                        .collect();
                    ctx.fbx.mesh_set_tangents(
                        fbx_mesh,
                        0,
                        &uv_names[0],
                        &tangents,
                        AttributeMapping::PolygonVertex,
                    );
                    ctx.fbx.mesh_set_binormals(
                        fbx_mesh,
                        0,
                        &uv_names[0],
                        &binormals,
                        AttributeMapping::PolygonVertex,
                    );
                }
                Err(e) => {
                    ctx.warnings
                        .push(format!("{mesh_name}: omitted tangents: {e}"));
                }
            }
        } else {
            ctx.warnings.push(format!(
                "{mesh_name}: omitted tangents because mesh has polygons with more than 4 vertices"
            ));
        }
    }

    // 6. Color attributes (all layers, in sRGB matching Blender's default `colors_type='SRGB'`).
    let color_attrs = mesh.ptr("color_attributes")?.items()?;
    for (set_idx, attr) in color_attrs.iter().enumerate() {
        let name = attr.string("name")?;
        let attr_domain = attr.string("domain")?;
        let data_coll = attr.ptr("data")?;
        let raw = data_coll
            .floats("color_srgb", 4)
            .or_else(|_| data_coll.floats("color", 4))?;
        let colors: Vec<Vec4> = if attr_domain == "POINT" {
            indices
                .iter()
                .map(|&vi| {
                    let base = (vi as usize) * 4;
                    Vec4 {
                        x: raw.get(base).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64,
                        y: raw.get(base + 1).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64,
                        z: raw.get(base + 2).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64,
                        w: raw.get(base + 3).copied().unwrap_or(1.0).clamp(0.0, 1.0) as f64,
                    }
                })
                .collect()
        } else {
            let reordered = reorder_loop_vec(&raw, 4);
            reordered
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| Vec4 {
                    x: c[0].clamp(0.0, 1.0) as f64,
                    y: c[1].clamp(0.0, 1.0) as f64,
                    z: c[2].clamp(0.0, 1.0) as f64,
                    w: c[3].clamp(0.0, 1.0) as f64,
                })
                .collect()
        };
        ctx.fbx.mesh_set_colors(
            fbx_mesh,
            set_idx as i32,
            &name,
            &colors,
            AttributeMapping::PolygonVertex,
        );
    }

    // 7. Materials: attach unique materials to the node in slot order and write per-face indices.
    let slot_count = ob
        .ptr("material_slots")
        .and_then(|s| s.len())
        .unwrap_or(0)
        .max(mesh.ptr("materials").and_then(|m| m.len()).unwrap_or(0));
    if slot_count > 0 {
        let mut slot_to_fbx: Vec<Option<i32>> = vec![None; slot_count];
        let mut mat_to_fbx: HashMap<u64, i32> = HashMap::new();
        let mut next_fbx_idx = 0i32;

        for (slot, entry) in slot_to_fbx.iter_mut().enumerate() {
            let Some(mat_r) = scene::resolve_material_slot(ob, mesh, slot)? else {
                continue;
            };
            let fbx_mat = material::write(ctx, mat_r)?;
            let idx = *mat_to_fbx.entry(fbx_mat.0).or_insert_with(|| {
                let assigned = next_fbx_idx;
                ctx.fbx.node_set_material(node, assigned as usize, fbx_mat);
                next_fbx_idx += 1;
                assigned
            });
            *entry = Some(idx);
        }

        if next_fbx_idx == 1 {
            ctx.fbx.mesh_set_single_material(fbx_mesh, 0);
        } else if next_fbx_idx > 1 {
            let raw_mat_idx = polys.ints("material_index", 1)?;
            let mapped: Vec<i32> = raw_mat_idx
                .into_iter()
                .map(|s| {
                    let s = if s < 0 || (s as usize) >= slot_to_fbx.len() {
                        0
                    } else {
                        s as usize
                    };
                    slot_to_fbx.get(s).copied().flatten().unwrap_or(0)
                })
                .collect();
            ctx.fbx.mesh_set_face_material(fbx_mesh, &mapped);
        }
    }

    Ok(Some(fbx_mesh))
}
