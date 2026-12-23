//! Topology-bound edits, projected labels and Cycles object settings.
use super::*;
use ba_scene_graph::{Attribute, MaterialGraph, shader::Value};
use glam::{Vec2, Vec3};
use std::collections::BTreeMap;

#[derive(Clone)]
pub(super) struct Strands {
    pub rest: Vec<[f32; 3]>,
    pub offsets: Vec<u32>,
    pub radii: Vec<f32>,
    pub frames: Vec<Vec<[f32; 3]>>,
}
#[derive(Clone)]
pub(super) struct Morph {
    name: String,
    delta: Vec<[f32; 3]>,
    weight: f32,
    keys: BTreeMap<u32, f32>,
}
type AttributeData = (bool, Vec<[f32; 4]>);
#[derive(Clone, Default)]
pub(super) struct Objects {
    pub shapes: HashMap<u32, Vec<Morph>>,
    pub attrs: BTreeMap<(u32, String), AttributeData>,
    pub curves: BTreeMap<u32, Strands>,
    visibility: BTreeMap<u32, (u32, u32)>,
    pub cloth: HashMap<u32, Vec<Vec<[f32; 3]>>>,
    pub rigid: HashMap<u32, Vec<ba_rigid_gpu::Pose>>,
}

impl Objects {
    pub fn holdouts(&self) -> impl Iterator<Item = u32> + '_ {
        self.visibility
            .iter()
            .filter_map(|(&id, &(_, flags))| (flags & 1 != 0).then_some(id))
    }

    pub fn bound(&self, id: u32) -> bool {
        self.shapes.contains_key(&id)
            || self.cloth.contains_key(&id)
            || self.curves.contains_key(&id)
            || self.attrs.keys().any(|k| k.0 == id)
    }

    pub fn sample(&self, scene: &mut Scene, frame: u32) -> Result {
        for (&id, keys) in &self.shapes {
            let p = &mut scene.meshes[id as usize].geometry.positions;
            for key in keys {
                if p.len() != key.delta.len() {
                    return Err(invalid("morph topology changed"));
                }
                let w = match (
                    key.keys.range(..=frame).next_back(),
                    key.keys.range(frame..).next(),
                ) {
                    (Some((&a, &x)), Some((&b, &y))) if a != b => {
                        x + (y - x) * (frame - a) as f32 / (b - a) as f32
                    }
                    (Some((_, &x)), _) | (_, Some((_, &x))) => x,
                    _ => key.weight,
                };
                for (point, delta) in p.iter_mut().zip(&key.delta) {
                    *point = (Vec3::from(*point) + Vec3::from(*delta) * w).into();
                }
            }
        }
        for (&id, frames) in &self.cloth {
            let p = &mut scene.meshes[id as usize].geometry.positions;
            let points = &frames[(frame as usize).min(frames.len() - 1)];
            if p.len() != points.len() {
                return Err(invalid("cloth topology changed"));
            }
            p.clone_from(points);
        }
        for (&id, curves) in &self.curves {
            if let Some(points) = curves
                .frames
                .get((frame as usize).min(curves.frames.len().saturating_sub(1)))
            {
                scene.meshes[id as usize].geometry.positions =
                    ribbon(points, &curves.radii, &curves.offsets);
            }
        }
        for (&id, frames) in &self.rigid {
            let t = &mut scene.meshes[id as usize].transform;
            let pose = frames[(frame as usize).min(frames.len() - 1)];
            t.location = pose.position.into();
            t.rotation = pose.rotation.to_euler(glam::EulerRot::XYZ).into();
        }
        Ok(())
    }

    pub fn export(&self, g: &mut ba_scene_graph::Scene) -> anyhow::Result<()> {
        for ((id, name), (corner, values)) in &self.attrs {
            let Some(m) = g.meshes.get_mut(&scene::id(4, *id as usize)) else {
                continue;
            };
            let count = if *corner {
                m.indices.len() * 3
            } else {
                m.positions.len()
            };
            anyhow::ensure!(values.len() == count, "attribute {name} topology changed");
            m.attrs.push(Attribute {
                name: g.resources.string(name)?,
                domain: if *corner { 4 } else { 1 },
                format: 8,
                semantic: 0,
                flags: 0,
                count: count as u64,
                data: g.resources.raw(
                    8,
                    values
                        .iter()
                        .flatten()
                        .copied()
                        .flat_map(scene::color_bytes)
                        .collect(),
                )?,
            });
        }
        for (&id, curves) in &self.curves {
            let Some(mesh) = g.meshes.get(&scene::id(4, id as usize)) else {
                continue;
            };
            let mut bytes = b"BAHAIR01".to_vec();
            scene::mesh_hashes(&mut bytes, mesh);
            let points = curves
                .frames
                .get((g.frame as usize).min(curves.frames.len().saturating_sub(1)))
                .unwrap_or(&curves.rest);
            bytes.extend((points.len() as u32).to_le_bytes());
            bytes.extend(((curves.offsets.len() - 1) as u32).to_le_bytes());
            bytes.extend(
                points
                    .iter()
                    .flatten()
                    .chain(&curves.radii)
                    .copied()
                    .flat_map(scene::color_bytes),
            );
            bytes.extend(curves.offsets.iter().copied().flat_map(u32::to_le_bytes));
            g.assets.intern_encoded(vec![bytes.into()])?;
        }
        // BALIT002 carries the two Cycles-only object flags, keyed by entity ID.
        let mut rays = b"BALIT002".to_vec();
        for n in [
            3u32,
            1024,
            1f32.to_bits(),
            0,
            2,
            1.5f32.to_bits(),
            0.01f32.to_bits(),
        ] {
            rays.extend(n.to_le_bytes())
        }
        let header = rays.len();
        for (&id, &(mask, flags)) in &self.visibility {
            let Some(e) = g.entities.get_mut(&scene::id(3, id as usize)) else {
                continue;
            };
            e.visibility = mask;
            if flags == 0 {
                continue;
            }
            rays.extend(e.id);
            rays.extend(flags.to_le_bytes());
            rays.extend(0u32.to_le_bytes());
            rays.extend(std::f32::consts::PI.to_le_bytes());
            for _ in 0..2 {
                rays.extend([0]);
                rays.extend(u64::MAX.to_le_bytes())
            }
            rays.extend(0u32.to_le_bytes());
            rays.extend(i32::MAX.to_le_bytes());
        }
        if rays.len() > header {
            g.assets.intern_encoded(vec![rays.into()])?;
        }
        Ok(())
    }
}

/// # Safety
/// data borrows count tuples with 1, 3 or 4 components. name is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_set_attribute(
    scene: u64,
    id: u32,
    name: *const c_char,
    domain: u32,
    components: u32,
    data: *const f32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| {
        let name = unsafe { text(name)? };
        let geo = &film::mesh(d, id)?.geometry;
        let expected = match domain {
            0 => geo.positions.len(),
            1 => geo.corner_verts.len(),
            2 => geo.face_offsets.len() - 1,
            _ => return Err(invalid("attribute domain")),
        };
        if count != expected || !matches!(components, 1 | 3 | 4) {
            return Err(invalid("attribute tuple count or width"));
        }
        let width = components as usize;
        let data = unsafe {
            slice(
                data,
                count
                    .checked_mul(width)
                    .ok_or_else(|| invalid("attribute overflow"))?,
            )?
        };
        if !data.iter().all(|x| x.is_finite()) {
            return Err(invalid("nonfinite attribute"));
        }
        let rgba = |i: usize| match &data[i * width..][..width] {
            &[v] => [v, v, v, 1.],
            &[r, g, b] => [r, g, b, 1.],
            v => v.try_into().unwrap(),
        };
        let mut values = Vec::new();
        if domain == 0 {
            values.extend((0..count).map(rgba))
        } else {
            for (face, w) in geo.face_offsets.windows(2).enumerate() {
                let start = w[0] as usize;
                for i in start + 1..w[1] as usize - 1 {
                    values.extend(
                        [start, i, i + 1].map(|c| rgba(if domain == 1 { c } else { face })),
                    );
                }
            }
        }
        d.film
            .objects
            .attrs
            .insert((id, name), (domain != 0, values));
        Ok(())
    })
}

/// # Safety
/// xyz borrows count absolute local positions, out receives the key ordinal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_add_shape_key(
    scene: u64,
    id: u32,
    name: *const c_char,
    xyz: *const f32,
    count: usize,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let name = unsafe { text(name)? };
        let basis = &film::mesh(d, id)?.geometry.positions;
        if basis.len() != count {
            return Err(invalid("shape key point count"));
        }
        let delta: Vec<[f32; 3]> = unsafe { slice(xyz.cast::<[f32; 3]>(), count)? }
            .iter()
            .zip(basis)
            .map(|(&p, &b)| (Vec3::from(p) - Vec3::from(b)).into())
            .collect();
        if !delta.iter().flatten().all(|x| x.is_finite())
            || d.film.objects.cloth.contains_key(&id)
            || d.film.objects.curves.contains_key(&id)
        {
            return Err(invalid("invalid morph positions or target"));
        }
        let keys = d.film.objects.shapes.entry(id).or_default();
        if keys.iter().any(|k| k.name == name) {
            return Err(invalid("duplicate shape key"));
        }
        let index = u32::try_from(keys.len()).map_err(|_| invalid("shape key id overflow"))?;
        keys.push(Morph {
            name,
            delta,
            weight: 0.,
            keys: BTreeMap::new(),
        });
        unsafe { out.write(index) };
        Ok(())
    })
}
fn weight(scene: u64, id: u32, key: u32, frame: Option<u32>, value: f32) -> BaStatus {
    film::edit(scene, |d| {
        if !value.is_finite() {
            return Err(invalid("nonfinite weight"));
        }
        let key = d
            .film
            .objects
            .shapes
            .get_mut(&id)
            .and_then(|keys| keys.get_mut(key as usize))
            .ok_or_else(|| invalid("shape key id"))?;
        if let Some(f) = frame {
            key.keys.insert(f, value);
        } else {
            key.keys.clear();
            key.weight = value;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_set_shape_key(scene: u64, id: u32, key: u32, value: f32) -> BaStatus {
    weight(scene, id, key, None, value)
}
#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_key_shape_key(
    scene: u64,
    id: u32,
    key: u32,
    frame: u32,
    value: f32,
) -> BaStatus {
    weight(scene, id, key, Some(frame), value)
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_set_visibility(
    scene: u64,
    id: u32,
    mask: u32,
    holdout: u32,
    catcher: u32,
) -> BaStatus {
    film::edit(scene, |d| {
        film::mesh(d, id)?;
        if mask > 63 || holdout > 1 || catcher > 1 {
            return Err(invalid("visibility bits"));
        }
        d.film
            .objects
            .visibility
            .insert(id, (mask, holdout | catcher << 1));
        Ok(())
    })
}

fn ribbon(points: &[[f32; 3]], radii: &[f32], offsets: &[u32]) -> Vec<[f32; 3]> {
    // Ribbon for snapshot saves. BAHAIR01 replaces it with true Cycles keys.
    let mut verts = vec![];
    for w in offsets.windows(2) {
        for i in w[0]..w[1] {
            let p = Vec3::from(points[i as usize]);
            let next = Vec3::from(points[(i + 1).min(w[1] - 1) as usize]);
            let prev = Vec3::from(points[i.saturating_sub(1).max(w[0]) as usize]);
            let side = (next - prev)
                .try_normalize()
                .unwrap_or(Vec3::Z)
                .any_orthonormal_vector()
                * radii[i as usize];
            verts.extend([(p - side).to_array(), (p + side).to_array()]);
        }
    }
    verts
}

/// # Safety
/// Each of the count points has an xyz triple and radius. offsets has strands+1 elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_curves(
    scene: u64,
    name: *const c_char,
    mat: u32,
    xyz: *const f32,
    radius: *const f32,
    count: usize,
    offsets: *const u32,
    strands: usize,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let out = pointer(out)?;
        film::check_material(d, mat)?;
        if strands == 0
            || strands > count / 2
            || count > MAX_VERTICES / 2
            || count - strands > MAX_TRIANGLES / 2
        {
            return Err(invalid("strand counts"));
        }
        let (points, radii, offsets) = unsafe {
            (
                slice(xyz.cast::<[f32; 3]>(), count)?,
                slice(radius, count)?,
                slice(offsets, strands + 1)?,
            )
        };
        if offsets[0] != 0
            || offsets[strands] as usize != count
            || offsets.windows(2).any(|w| w[1].saturating_sub(w[0]) < 2)
            || !points.iter().flatten().all(|v| v.is_finite())
            || !radii.iter().all(|v| v.is_finite() && *v >= 0.)
        {
            return Err(invalid("strand data"));
        }
        let verts = ribbon(points, radii, offsets);
        let mut indices = vec![];
        for w in offsets.windows(2) {
            for i in w[0]..w[1] - 1 {
                let k = 2 * i;
                indices.extend([k, k + 1, k + 2, k + 2, k + 1, k + 3]);
            }
        }
        let mut geo = film::triangles(verts, indices)?;
        geo.material_indices = vec![mat as i32; geo.face_offsets.len() - 1];
        let id = film::insert_mesh(d, unsafe { text(name)? }, geo, false)?;
        d.film.objects.curves.insert(
            id,
            Strands {
                rest: points.to_vec(),
                radii: radii.to_vec(),
                offsets: offsets.to_vec(),
                frames: vec![],
            },
        );
        unsafe { out.write(id) };
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaDecal {
    pub face: u32,
    pub at_u: f32,
    pub at_v: f32,
    pub size_x: f32,
    pub size_y: f32,
    pub rotation: f32,
}
fn project(g: &Geometry, c: BaDecal, aspect: f32) -> Result<Geometry> {
    if ![c.at_u, c.at_v, c.size_x, c.size_y, c.rotation]
        .into_iter()
        .all(f32::is_finite)
        || c.size_x < 0.
        || c.size_y < 0.
        || c.size_x.max(c.size_y) == 0.
    {
        return Err(invalid("decal placement"));
    }
    let point = |i: i32| Vec3::from(g.positions[g.corner_verts[i as usize] as usize]);
    let normal = |i: i32| {
        (point(i + 1) - point(i))
            .cross(point(i + 2) - point(i))
            .normalize_or_zero()
    };
    let n = match c.face {
        0 => -Vec3::Y,
        1 => Vec3::Y,
        2 => -Vec3::X,
        3 => Vec3::X,
        4 => Vec3::Z,
        5 => -Vec3::Z,
        f => {
            let i = (f - 6) as usize;
            if i >= g.face_offsets.len() - 1 {
                return Err(invalid("decal face index"));
            }
            normal(g.face_offsets[i])
        }
    };
    if n == Vec3::ZERO {
        return Err(invalid("degenerate face"));
    }
    let u = if n.z.abs() > 0.9999 { Vec3::Y } else { Vec3::Z }
        .cross(n)
        .normalize();
    let v = n.cross(u);
    let plane = |p: Vec3| Vec2::new(p.dot(u), p.dot(v));
    let faces: Vec<_> = g
        .face_offsets
        .windows(2)
        .enumerate()
        .filter(|(i, w)| {
            if c.face >= 6 {
                *i == c.face as usize - 6
            } else {
                normal(w[0]).dot(n) > 0.0001
            }
        })
        .map(|(_, w)| w[0]..w[1])
        .collect();
    if faces.is_empty() {
        return Err(invalid("no faces toward projector"));
    }
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for f in &faces {
        for i in f.clone() {
            let q = plane(point(i));
            lo = lo.min(q);
            hi = hi.max(q)
        }
    }
    let center = lo + (hi - lo) * Vec2::new(c.at_u, c.at_v);
    let width = match (c.size_x, c.size_y) {
        (0., h) => h * aspect,
        (w, 0.) => w,
        (w, h) => w.min(h * aspect),
    };
    let size = Vec2::new(width, width / aspect);
    if !size.is_finite() || size.min_element() <= 0. || !center.is_finite() {
        return Err(invalid("decal size or center"));
    }
    let offset = n * ((hi - lo).max_element() * 0.00002);
    let mut geo = Geometry {
        face_offsets: vec![0],
        ..Default::default()
    };
    for f in faces {
        for i in f {
            let p = point(i);
            let uv =
                Vec2::from_angle(-c.rotation).rotate(plane(p) - center) / size + Vec2::splat(0.5);
            if !uv.is_finite() {
                return Err(invalid("decal projection overflow"));
            }
            geo.uvs.push(uv.into());
            geo.corner_verts.push(geo.positions.len() as i32);
            geo.positions.push((p + offset).into());
        }
        geo.face_offsets.push(geo.positions.len() as i32);
    }
    Ok(geo)
}

/// # Safety
/// path names an encoded image. cfg and out are valid throughout this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_decal(
    scene: u64,
    target: u32,
    path: *const c_char,
    cfg: *const BaDecal,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let (path, c) = unsafe { (path_text(path)?, pointer(cfg.cast_mut())?.read()) };
        let bytes = fs::read(path).map_err(io)?;
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(&bytes))
            .with_guessed_format()
            .map_err(io)?
            .into_dimensions()
            .map_err(engine)?;
        let mut geo = project(&film::mesh(d, target)?.geometry, c, w as f32 / h as f32)?;
        let hash = d
            .textures
            .assets
            .intern_encoded(vec![bytes.into()])
            .map_err(engine)?;
        let mut g = MaterialGraph::principled([1.; 3]);
        let img = shader::add(&mut g, "image_texture")?;
        shader::set(&mut g, img, "filename", Value::Asset(hash))?;
        shader::set(&mut g, img, "extension", Value::Enum("black".into()))?;
        shader::link(&mut g, img, "color", 1, "base_color")?;
        shader::link(&mut g, img, "alpha", 1, "alpha")?;
        // Preserve the implicit material on unassigned receivers.
        let mat = d.scene.materials.len().max(1);
        let name = format!("Decal.{}.{}", target, mat);
        geo.material_indices = vec![mat as i32; geo.face_offsets.len() - 1];
        let id = film::insert_mesh(d, name.clone(), geo, false)?;
        if d.scene.materials.is_empty() {
            d.scene.materials.push(ba_blend::writer::Shader {
                bump_strength: 0.,
                ..Default::default()
            });
        }
        d.scene.materials.push(ba_blend::writer::Shader {
            name,
            ..Default::default()
        });
        d.textures.graphs.insert(mat, g);
        d.film.parents.insert(id, target);
        d.film.objects.visibility.insert(id, (31, 0));
        unsafe { out.write(id) };
        Ok(())
    })
}
