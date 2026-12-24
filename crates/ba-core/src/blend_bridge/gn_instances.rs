//! Instance on Points and Realize Instances over the interpreter's
//! geometry model, following `node_geo_instance_on_points.cc` and
//! `realize_instances.cc` for the mesh realization path.

use super::mesh_nodes::{Attr, Data, Domain, Geo, Instances, Kind, Storage};
use super::node_noise;
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::rc::Rc;

fn is_mesh_builtin(name: &str) -> bool {
    matches!(
        name,
        "position"
            | "material_index"
            | ".edge_verts"
            | ".corner_vert"
            | ".corner_edge"
            | "sharp_face"
            | "sharp_edge"
    )
}

fn is_pointcloud_builtin(name: &str) -> bool {
    matches!(name, "position" | "radius")
}

fn is_instance_builtin(name: &str) -> bool {
    matches!(name, "instance_transform" | ".reference_index")
}

fn is_source_builtin(geo: &Geo, name: &str) -> bool {
    if geo.cloud {
        is_pointcloud_builtin(name)
    } else {
        is_mesh_builtin(name)
    }
}

pub(super) struct InstanceInput<'a> {
    pub selection: &'a [bool],
    pub pick: &'a [bool],
    pub indices: &'a [i32],
    pub rotation: Quat,
    pub scale: &'a [[f32; 3]],
    pub instance: Option<Rc<Geo>>,
}

/// `add_instances_from_component` for a point cloud or mesh point domain.
pub(super) fn instance_on_points(points: &Geo, input: InstanceInput<'_>) -> Result<Geo> {
    ensure!(
        points.instances.is_none(),
        "unsupported instance on instances"
    );
    let selected: Vec<usize> = input
        .selection
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| s.then_some(i))
        .collect();
    if selected.is_empty() {
        return Ok(Geo::default());
    }
    let instance_ok = match &input.instance {
        Some(geo) => {
            ensure!(
                geo.instances.is_none() && !geo.cloud,
                "unsupported instance reference geometry"
            );
            // UV/color layers are carried as `.ba_uv.*` / `.ba_col_*` attributes.
            true
        }
        None => false,
    };
    let any_pick = selected.iter().any(|&i| input.pick[i]);
    if any_pick && instance_ok {
        // The source instance has no nested instances: pick resolves to the
        // empty reference for every point.
    }
    let full_handle = 0i32;
    let mut handles = Vec::with_capacity(selected.len());
    let mut transforms = Vec::with_capacity(selected.len());
    for &i in &selected {
        let position = points.positions[i];
        let scale = input.scale[i];
        let m = Mat4::from_scale_rotation_translation(
            Vec3::from_array(scale),
            input.rotation,
            Vec3::from_array(position),
        );
        transforms.push(m);
        let _ = input.indices[i];
        handles.push(if input.pick[i] { -1 } else { full_handle });
    }
    let count = selected.len();
    let mut attrs = Vec::new();
    for attr in &points.attrs {
        if attr.name == "position" || attr.name == ".reference_index" {
            continue;
        }
        if is_source_builtin(points, &attr.name) && !is_instance_builtin(&attr.name) {
            continue;
        }
        if is_instance_builtin(&attr.name) {
            continue;
        }
        let (data, storage) = if attr.domain == Domain::Point {
            (attr.data.clone(), attr.storage)
        } else {
            match points.read_attr(attr, Domain::Point) {
                Ok((data, storage)) => (data, storage),
                Err(_) => continue,
            }
        };
        let out = if storage == Storage::Single {
            let v = match data.kind() {
                Kind::Bool => Data::Bool(vec![
                    match &data {
                        Data::Bool(v) => v.first().copied().unwrap_or(false),
                        _ => false,
                    };
                    count
                ]),
                Kind::Int => Data::Int(vec![
                    match &data {
                        Data::Int(v) => v.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    count
                ]),
                Kind::Float => Data::Float(vec![
                    match &data {
                        Data::Float(v) => v.first().copied().unwrap_or(0.0),
                        _ => 0.0,
                    };
                    count
                ]),
                Kind::Vector => Data::Vector(vec![
                    match &data {
                        Data::Vector(v) => v.first().copied().unwrap_or([0.0; 3]),
                        _ => [0.0; 3],
                    };
                    count
                ]),
                Kind::Color => Data::Color(vec![
                    match &data {
                        Data::Color(v) => v.first().copied().unwrap_or([0.0; 4]),
                        _ => [0.0; 4],
                    };
                    count
                ]),
            };
            (v, Storage::Single)
        } else {
            (data.gather(&selected), Storage::Array)
        };
        attrs.push(Attr {
            name: attr.name.clone(),
            domain: Domain::Point,
            data: out.0,
            storage: out.1,
        });
    }
    Ok(Geo {
        instances: Some(Instances {
            references: vec![input.instance],
            handles,
            transforms,
            attrs,
        }),
        complete: true,
        ..Geo::default()
    })
}

fn domain_priority(domain: Domain) -> u8 {
    match domain {
        Domain::Point => 4,
        Domain::Edge => 3,
        Domain::Corner => 2,
        Domain::Face => 1,
        Domain::Curve | Domain::Instance => 0,
    }
}

fn kind_complexity(kind: Kind) -> u8 {
    match kind {
        Kind::Bool => 0,
        Kind::Int => 1,
        Kind::Float => 2,
        Kind::Vector => 3,
        Kind::Color => 4,
    }
}

fn domain_size(geo: &Geo, domain: Domain) -> usize {
    geo.domain_size(domain)
}

fn scalar_of(data: &Data, idx: usize) -> Data {
    match data {
        Data::Bool(v) => Data::Bool(vec![v[idx]]),
        Data::Int(v) => Data::Int(vec![v[idx]]),
        Data::Float(v) => Data::Float(vec![v[idx]]),
        Data::Vector(v) => Data::Vector(vec![v[idx]]),
        Data::Color(v) => Data::Color(vec![v[idx]]),
    }
}

fn zeros(kind: Kind, n: usize) -> Data {
    Data::zeros(kind, n)
}

fn fill_data(kind: Kind, value: &Data, n: usize) -> Data {
    match kind {
        Kind::Bool => {
            let v = match value {
                Data::Bool(v) => v.first().copied().unwrap_or(false),
                _ => false,
            };
            Data::Bool(vec![v; n])
        }
        Kind::Int => {
            let v = match value {
                Data::Int(v) => v.first().copied().unwrap_or(0),
                _ => 0,
            };
            Data::Int(vec![v; n])
        }
        Kind::Float => {
            let v = match value {
                Data::Float(v) => v.first().copied().unwrap_or(0.0),
                _ => 0.0,
            };
            Data::Float(vec![v; n])
        }
        Kind::Vector => {
            let v = match value {
                Data::Vector(v) => v.first().copied().unwrap_or([0.0; 3]),
                _ => [0.0; 3],
            };
            Data::Vector(vec![v; n])
        }
        Kind::Color => {
            let v = match value {
                Data::Color(v) => v.first().copied().unwrap_or([0.0; 4]),
                _ => [0.0; 4],
            };
            Data::Color(vec![v; n])
        }
    }
}

fn first_equal(a: &Data, b: &Data) -> bool {
    let av = scalar_of(a, 0);
    let bv = scalar_of(b, 0);
    av == bv
}

fn copy_slice(dst: &mut Data, at: usize, src: &Data) {
    match (dst, src) {
        (Data::Bool(d), Data::Bool(s)) => d[at..at + s.len()].copy_from_slice(s),
        (Data::Int(d), Data::Int(s)) => d[at..at + s.len()].copy_from_slice(s),
        (Data::Float(d), Data::Float(s)) => d[at..at + s.len()].copy_from_slice(s),
        (Data::Vector(d), Data::Vector(s)) => d[at..at + s.len()].copy_from_slice(s),
        (Data::Color(d), Data::Color(s)) => d[at..at + s.len()].copy_from_slice(s),
        _ => unreachable!(),
    }
}

fn fill_slice(dst: &mut Data, at: usize, value: &Data) {
    match dst {
        Data::Bool(d) => {
            let v = match value {
                Data::Bool(v) => v.first().copied().unwrap_or(false),
                _ => false,
            };
            d[at..].fill(v);
        }
        Data::Int(d) => {
            let v = match value {
                Data::Int(v) => v.first().copied().unwrap_or(0),
                _ => 0,
            };
            d[at..].fill(v);
        }
        Data::Float(d) => {
            let v = match value {
                Data::Float(v) => v.first().copied().unwrap_or(0.0),
                _ => 0.0,
            };
            d[at..].fill(v);
        }
        Data::Vector(d) => {
            let v = match value {
                Data::Vector(v) => v.first().copied().unwrap_or([0.0; 3]),
                _ => [0.0; 3],
            };
            d[at..].fill(v);
        }
        Data::Color(d) => {
            let v = match value {
                Data::Color(v) => v.first().copied().unwrap_or([0.0; 4]),
                _ => [0.0; 4],
            };
            d[at..].fill(v);
        }
    }
}

/// Realize the mesh instances of an instances component; selection and
/// depth are already resolved to all instances at every level.
pub(super) fn realize_instances(instances: &Instances) -> Result<Geo> {
    // Only pure instance references to meshes. Nested instances and point
    // clouds are outside the modelled subset.
    for geo in instances.references.iter().flatten() {
        ensure!(
            geo.instances.is_none(),
            "unsupported nested instance realization"
        );
        ensure!(!geo.cloud, "unsupported point cloud realization");
        ensure!(
            geo.unmodeled.is_empty(),
            "unsupported instance reference layers"
        );
        ensure!(
            geo.weights.is_empty() && geo.groups.is_empty(),
            "unsupported instance vertex groups"
        );
    }
    // Unique referenced meshes by pointer, in reference order.
    let mut unique: Vec<Rc<Geo>> = Vec::new();
    let mut ref_to_unique: Vec<Option<usize>> = Vec::with_capacity(instances.references.len());
    for reference in &instances.references {
        match reference {
            Some(geo) => {
                if let Some(idx) = unique.iter().position(|u| Rc::ptr_eq(u, geo)) {
                    ref_to_unique.push(Some(idx));
                } else {
                    unique.push(geo.clone());
                    ref_to_unique.push(Some(unique.len() - 1));
                }
            }
            None => ref_to_unique.push(None),
        }
    }
    struct Task {
        mesh: usize,
        transform: Mat4,
        instance: usize,
        id: u32,
    }
    let mut create_id = false;
    let mut merged: Vec<(String, Domain, Kind)> = Vec::new();
    let mut add = |name: &str, domain: Domain, kind: Kind| {
        if let Some(entry) = merged.iter_mut().find(|e| e.0 == name) {
            if domain_priority(domain) > domain_priority(entry.1) {
                entry.1 = domain;
            }
            if kind_complexity(kind) > kind_complexity(entry.2) {
                entry.2 = kind;
            }
        } else {
            merged.push((name.to_owned(), domain, kind));
        }
    };
    for attr in &instances.attrs {
        if attr.name == "instance_transform" || attr.name == ".reference_index" {
            continue;
        }
        add(&attr.name, Domain::Point, attr.data.kind());
    }
    for mesh in &unique {
        for attr in &mesh.attrs {
            add(&attr.name, attr.domain, attr.data.kind());
        }
    }
    let mut ordered: Vec<(String, Domain, Kind)> = Vec::new();
    let mut create_material_index = false;
    for (name, domain, kind) in merged {
        if matches!(
            name.as_str(),
            "position" | ".edge_verts" | ".corner_vert" | ".corner_edge" | "custom_normal"
        ) {
            continue;
        }
        if name == "id" {
            create_id = true;
            continue;
        }
        if name == "material_index" {
            create_material_index = true;
            continue;
        }
        ordered.push((name, domain, kind));
    }
    let id_attr = instances.attrs.iter().find(|a| a.name == "id");
    let stored_ids: Option<Vec<i32>> = match id_attr {
        Some(Attr {
            data: Data::Int(v), ..
        }) => Some(v.clone()),
        _ => None,
    };
    let mut tasks: Vec<Task> = Vec::new();
    for i in 0..instances.handles.len() {
        let h = instances.handles[i];
        let Ok(h) = usize::try_from(h) else { continue };
        let Some(Some(idx)) = ref_to_unique.get(h).copied() else {
            continue;
        };
        let mesh = &unique[idx];
        if mesh.positions.is_empty() {
            continue;
        }
        let local_id = if create_id {
            match &stored_ids {
                Some(ids) => ids[i] as u32,
                None => i as u32,
            }
        } else {
            0
        };
        let id = if create_id {
            node_noise::hash2(0, local_id)
        } else {
            0
        };
        tasks.push(Task {
            mesh: idx,
            transform: instances.transforms[i],
            instance: i,
            id,
        });
    }
    if tasks.is_empty() {
        return Ok(Geo::default());
    }
    // Per mesh attribute data adapted to the ordered domain/kind.
    struct MeshField {
        data: Data,
        single: bool,
    }
    let mut mesh_fields: Vec<Vec<Option<MeshField>>> = Vec::with_capacity(unique.len());
    for mesh in &unique {
        let mut row = Vec::with_capacity(ordered.len());
        for (name, domain, kind) in &ordered {
            if let Some(attr) = mesh.attr(name) {
                let single = attr.storage == Storage::Single;
                let (data, _) = mesh
                    .read_attr(attr, *domain)
                    .with_context(|| format!("realize attribute {name}"))?;
                let data = if data.kind() != *kind {
                    data.convert(*kind)
                } else {
                    data
                };
                row.push(Some(MeshField { data, single }));
            } else {
                row.push(None);
            }
        }
        mesh_fields.push(row);
    }
    // Instance attribute fallbacks by rounded instance value.
    let fallback = |inst: usize, name: &str, kind: Kind| -> Option<Data> {
        let attr = instances.attrs.iter().find(|a| a.name == name)?;
        let v = scalar_of(&attr.data, inst);
        Some(if v.kind() == kind { v } else { v.convert(kind) })
    };
    let mut dst_domain_size = [0usize; 4];
    let idx = |d: Domain| match d {
        Domain::Point => 0,
        Domain::Edge => 1,
        Domain::Face => 2,
        Domain::Corner => 3,
        Domain::Curve | Domain::Instance => 0,
    };
    for task in &tasks {
        let mesh = &unique[task.mesh];
        for domain in [Domain::Point, Domain::Edge, Domain::Face, Domain::Corner] {
            dst_domain_size[idx(domain)] += domain_size(mesh, domain);
        }
    }
    // Attributes.
    let mut out_attrs: Vec<Attr> = Vec::new();
    if create_id {
        let mut data = Vec::with_capacity(dst_domain_size[0]);
        for task in &tasks {
            let mesh = &unique[task.mesh];
            let stored: Option<Vec<i32>> = match mesh.attr("id") {
                Some(Attr {
                    domain: Domain::Point,
                    data: Data::Int(v),
                    ..
                }) => Some(v.clone()),
                _ => None,
            };
            for i in 0..mesh.positions.len() {
                let seed = match &stored {
                    Some(v) => v[i] as u32,
                    None => i as u32,
                };
                data.push(node_noise::hash2(task.id, seed) as i32);
            }
        }
        out_attrs.push(Attr {
            name: "id".into(),
            domain: Domain::Point,
            data: Data::Int(data),
            storage: Storage::Array,
        });
    }
    for (attr_i, (name, domain, kind)) in ordered.iter().enumerate() {
        let total = dst_domain_size[idx(*domain)];
        // Try the single-value output path.
        let mut all_single = true;
        let mut first: Option<Data> = None;
        let mut all_equal = true;
        for task in &tasks {
            let value = match &mesh_fields[task.mesh][attr_i] {
                Some(field) if field.single => {
                    if field.data.len() == 0 {
                        zeros(*kind, 1)
                    } else {
                        scalar_of(&field.data, 0)
                    }
                }
                Some(_) => {
                    all_single = false;
                    break;
                }
                None => match fallback(task.instance, name, *kind) {
                    Some(v) => v,
                    None => zeros(*kind, 1),
                },
            };
            if let Some(f) = &first {
                if !first_equal(f, &value) {
                    all_equal = false;
                }
            } else {
                first = Some(value);
            }
        }
        if all_single && all_equal {
            let v = first.unwrap_or_else(|| zeros(*kind, 1));
            out_attrs.push(Attr {
                name: name.clone(),
                domain: *domain,
                data: fill_data(*kind, &v, total),
                storage: Storage::Single,
            });
            continue;
        }
        let mut data = zeros(*kind, total);
        let mut at = 0usize;
        for task in &tasks {
            let mesh = &unique[task.mesh];
            let len = domain_size(mesh, *domain);
            match &mesh_fields[task.mesh][attr_i] {
                Some(field) => {
                    let src = if field.data.len() == len {
                        field.data.clone()
                    } else if field.data.len() == 1 {
                        fill_data(*kind, &field.data, len)
                    } else {
                        // A single storage attribute usually carries the full domain.
                        fill_data(*kind, &scalar_of(&field.data, 0), len)
                    };
                    copy_slice(&mut data, at, &src);
                }
                None => {
                    let value = match fallback(task.instance, name, *kind) {
                        Some(v) => v,
                        None => zeros(*kind, 1),
                    };
                    let mut slice = zeros(*kind, len);
                    fill_slice(&mut slice, 0, &value);
                    copy_slice(&mut data, at, &slice);
                }
            }
            at += len;
        }
        out_attrs.push(Attr {
            name: name.clone(),
            domain: *domain,
            data,
            storage: Storage::Array,
        });
    }
    // Materials and material_index.
    let mut unique_materials: Vec<u64> = Vec::new();
    let mut mesh_slot_maps: Vec<Vec<usize>> = Vec::with_capacity(unique.len());
    for mesh in &unique {
        let slots: Vec<u64> = if mesh.materials.is_empty() {
            vec![0]
        } else {
            mesh.materials.clone()
        };
        let mut map = Vec::with_capacity(slots.len());
        for id in slots {
            let pos = match unique_materials.iter().position(|&m| m == id) {
                Some(p) => p,
                None => {
                    unique_materials.push(id);
                    unique_materials.len() - 1
                }
            };
            map.push(pos);
        }
        mesh_slot_maps.push(map);
    }
    let all_default = unique_materials.len() <= 1 && unique_materials.first() == Some(&0);
    let materials: Vec<u64> = if all_default {
        Vec::new()
    } else {
        unique_materials.clone()
    };
    if create_material_index || unique_materials.len() > 1 {
        let mut data = Vec::with_capacity(dst_domain_size[2]);
        for task in &tasks {
            let mesh = &unique[task.mesh];
            let map = &mesh_slot_maps[task.mesh];
            let faces = mesh.face_count();
            let src_indices: Vec<i32> = match mesh.attr("material_index") {
                Some(Attr {
                    domain: Domain::Face,
                    data: Data::Int(v),
                    ..
                }) => v.clone(),
                _ => vec![0; faces],
            };
            for &src in &src_indices {
                let mapped = if mesh.materials.is_empty() {
                    map.first().copied().unwrap_or(0)
                } else if src >= 0 && (src as usize) < mesh.materials.len() {
                    map[src as usize]
                } else {
                    map.first().copied().unwrap_or(0)
                };
                data.push(mapped as i32);
            }
        }
        out_attrs.push(Attr {
            name: "material_index".into(),
            domain: Domain::Face,
            data: Data::Int(data),
            storage: Storage::Array,
        });
    }
    // Topology.
    let mut positions = Vec::with_capacity(dst_domain_size[0]);
    let mut edges: Vec<[i32; 2]> = Vec::with_capacity(dst_domain_size[1]);
    let mut corner_verts: Vec<i32> = Vec::with_capacity(dst_domain_size[3]);
    let mut corner_edges: Vec<i32> = Vec::with_capacity(dst_domain_size[3]);
    let mut face_offsets: Vec<i32> = Vec::new();
    let mut corners_total = 0i32;
    for task in &tasks {
        let mesh = &unique[task.mesh];
        let vert_off = positions.len() as i32;
        let edge_off = edges.len() as i32;
        for &p in &mesh.positions {
            let v = task.transform.transform_point3(Vec3::from_array(p));
            positions.push(v.to_array());
        }
        for &e in &mesh.edges {
            edges.push([e[0] + vert_off, e[1] + vert_off]);
        }
        for &c in &mesh.corner_verts {
            corner_verts.push(c + vert_off);
        }
        for &e in &mesh.corner_edges {
            corner_edges.push(e + edge_off);
        }
        if !mesh.face_offsets.is_empty() {
            if face_offsets.is_empty() {
                face_offsets.push(0);
            }
            for pair in mesh.face_offsets.windows(2) {
                corners_total += pair[1] - pair[0];
                face_offsets.push(corners_total);
            }
            // Note: mesh.face_offsets is already cumulative local; pair spans
            // are added above.
        }
    }
    let geo = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        attrs: out_attrs,
        materials,
        complete: true,
        source: false,
        ..Geo::default()
    };
    geo.check()?;
    Ok(geo)
}
