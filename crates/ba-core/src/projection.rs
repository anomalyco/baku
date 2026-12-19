//! Static BSG1 → BKU1. All metadata goes through the existing checked codec.
//! Cached projections are written directly from shared immutable storage.
use ba_protocol::watch::{CHUNK, TOTAL};
use ba_scene_graph::{Affine, H, Id, MeshView, NULL, RevisionDelta, Snapshot};
use ba_ui_rpc::binary::{self, Camera, Delta, Entity, Object, Pack, Response};
use std::{
    collections::{HashMap, HashSet},
    io::{self, Write},
    sync::{Arc, Mutex},
};

fn invalid() -> io::Error {
    io::Error::from(io::ErrorKind::InvalidData)
}

fn matrix([a, b, c, x, d, e, f, y, g, h, i, z]: Affine) -> [f32; 16] {
    [a, d, g, 0., b, e, h, 0., c, f, i, 0., x, y, z, 1.]
}

fn ids(scene: &Snapshot) -> impl Iterator<Item = Id> + '_ {
    scene
        .bytes(scene.root_record().pages)
        .unwrap()
        .as_chunks::<32>()
        .0
        .iter()
        .filter_map(|hash| scene.bytes(*hash))
        .flat_map(|page| {
            page.as_chunks::<48>()
                .0
                .iter()
                .map(|row| row[..16].try_into().unwrap())
        })
}

// BKU1 addresses objects by name. Use the stable ID as the wire name,
// including for unnamed objects, duplicate display names and tombstones.
#[derive(Default)]
struct Strings {
    table: Vec<String>,
    indices: HashMap<Id, u32>,
}
impl Strings {
    fn sid(&mut self, id: Id) -> u32 {
        *self.indices.entry(id).or_insert_with(|| {
            let index = self.table.len() as u32;
            self.table.push(format!("{:032x}", u128::from_be_bytes(id)));
            index
        })
    }
}

struct Mesh {
    hash: H,
    bytes: Vec<u8>,
}
fn face_normal(view: &MeshView<'_>, triangle: [u32; 3]) -> [u8; 12] {
    let [a, b, c] = triangle.map(|v| view.position(v as usize).unwrap().map(f64::from));
    let diff = |p: [f64; 3]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let [x, y, z] = diff(b);
    let [u, v, w] = diff(c);
    let n = [y * w - z * v, z * u - x * w, x * v - y * u];
    let length = n.iter().map(|k| k * k).sum::<f64>().sqrt();
    if length == 0. {
        return [0; 12];
    }
    n.map(|a| ((a / length) as f32).to_le_bytes())
        .as_flattened()
        .try_into()
        .unwrap()
}

fn expand(view: &MeshView<'_>) -> io::Result<Mesh> {
    let t = view.indices.len();
    let fixed = 8 + 13 * t;
    if fixed > CHUNK {
        return Err(invalid());
    }
    let max_vertices = (CHUNK - fixed) / 24;
    if view.positions.len() > max_vertices {
        return Err(invalid());
    }
    let mut used = vec![false; view.positions.len()];
    let mut bytes = vec![0; 8];
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let mut vertices = HashMap::new();
    // UV is not a BKU1 stream, but two corners with differing UVs must
    // still address different vertices. Likewise for split/flat normals.
    for i in 0..t {
        let triangle = view.triangle(i).unwrap();
        let face = view.normals.is_none().then(|| face_normal(view, triangle));
        for (j, v) in triangle.into_iter().enumerate() {
            used[v as usize] = true;
            let corner = i * 3 + j;
            let normal = match view.normals {
                Some(n) if view.record.flags & 1 != 0 => n[corner],
                Some(n) => n[v as usize],
                None => face.unwrap(),
            };
            let key = (v, normal, view.uv.map(|uv| uv[corner]));
            let index = match vertices.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    if normals.len() >= max_vertices {
                        return Err(invalid());
                    }
                    bytes.extend(view.positions[v as usize]);
                    let index = normals.len() as u32;
                    normals.push(normal);
                    *e.insert(index)
                }
            };
            indices.push(index.to_le_bytes());
        }
    }
    // Keep loose vertices too: an unreferenced vertex still contributes
    // to the projected content and may be the entire mesh.
    for (i, referenced) in used.into_iter().enumerate() {
        if !referenced {
            if normals.len() >= max_vertices {
                return Err(invalid());
            }
            bytes.extend(view.positions[i]);
            normals.push(match view.normals {
                Some(n) if view.record.flags & 1 == 0 => n[i],
                _ => [0; 12],
            });
        }
    }
    bytes[..4].copy_from_slice(&(normals.len() as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&(t as u32).to_le_bytes());
    bytes.extend_from_slice(normals.as_flattened());
    bytes.extend_from_slice(indices.as_flattened());
    bytes.extend(view.tri_flags.iter().map(|f| f >> 1));
    Ok(Mesh {
        hash: *blake3::hash(&bytes).as_bytes(),
        bytes,
    })
}

#[derive(Default)]
struct Cache {
    meshes: HashMap<H, Arc<Mesh>>,
    bytes: usize,
}

fn row(strings: &mut Strings, e: &ba_scene_graph::Entity, kind: u8) -> Entity {
    Entity {
        name: strings.sid(e.id),
        kind,
        parent: if e.parent == [0; 16] {
            u32::MAX
        } else {
            strings.sid(e.parent)
        },
        collections: vec![],
    }
}

// The directories key camera/light *records*, not necessarily their entities.
// Resolve them from the pinned revision, not a potentially newer head.
pub struct Projection {
    cache: Mutex<Cache>,
    initial: Bindings,
}

#[derive(Clone)]
struct Bindings {
    directories: [H; 3],
    cameras: std::collections::BTreeMap<Id, ba_scene_graph::Camera>,
    active: Option<Id>,
    lights: HashSet<Id>,
}

impl Bindings {
    fn new(scene: &Snapshot) -> Self {
        let root = scene.root_record();
        let directory = |h| crate::scene::ids(scene, h);
        let active = scene
            .camera(scene.render_settings().camera)
            .map(|c| c.entity);
        let cameras = directory(root.cameras)
            .map(|key| {
                let c = scene.camera(key).unwrap();
                (c.entity, c)
            })
            .collect();
        let lights = directory(root.lights)
            .map(|key| scene.light(key).unwrap().entity)
            .collect();
        Self {
            directories: [root.cameras, root.lights, root.render],
            cameras,
            active,
            lights,
        }
    }

    fn kind(&self, e: &ba_scene_graph::Entity) -> u8 {
        if self.cameras.contains_key(&e.id) {
            1
        } else if self.lights.contains(&e.id) {
            2
        } else if e.geometry != [0; 16] {
            0
        } else {
            6
        }
    }
}

impl Projection {
    pub fn new(scene: &Snapshot) -> Self {
        Self {
            cache: Mutex::default(),
            initial: Bindings::new(scene),
        }
    }

    fn bindings(&self, scene: &Snapshot) -> std::borrow::Cow<'_, Bindings> {
        let root = scene.root_record();
        if self.initial.directories == [root.cameras, root.lights, root.render] {
            std::borrow::Cow::Borrowed(&self.initial)
        } else {
            std::borrow::Cow::Owned(Bindings::new(scene))
        }
    }

    fn mesh(&self, scene: &Snapshot, id: Id) -> io::Result<Arc<Mesh>> {
        let view = scene.mesh_view(id).ok_or_else(invalid)?;
        let m = &view.record;
        let mut key = blake3::Hasher::new();
        for h in [&m.positions, &m.normals, &m.uv, &m.indices, &m.tri_flags] {
            key.update(h);
        }
        let key = *key.update(&m.flags.to_le_bytes()).finalize().as_bytes();
        if let Some(hit) = self.cache.lock().unwrap().meshes.get(&key).cloned() {
            return Ok(hit);
        }
        let mesh = Arc::new(expand(&view)?);
        let mut cache = self.cache.lock().unwrap();
        if let Some(hit) = cache.meshes.get(&key) {
            return Ok(hit.clone());
        }
        if cache.bytes + mesh.bytes.len() > TOTAL {
            *cache = Cache::default()
        }
        cache.bytes += mesh.bytes.len();
        cache.meshes.insert(key, mesh.clone());
        Ok(mesh)
    }

    pub fn snapshot_at(
        &self,
        out: &mut impl Write,
        id: u32,
        scene: &Snapshot,
        delta: Option<&RevisionDelta>,
        previous: Option<&Snapshot>,
        presentation: (Option<i32>, Option<Vec<u8>>),
    ) -> io::Result<()> {
        let (frame, prelude) = presentation;
        let patch = prelude.is_some();
        let root = scene.root_record();
        let bindings = self.bindings(scene);
        let mut strings = Strings::default();
        let mut meshes = vec![];
        let mut seen = HashSet::new();
        let mut raw = 0;
        let mut objects = vec![];
        let mut entities = vec![];
        let mut removed = vec![];
        let mut camera = None;
        let mut cameras = vec![];
        let mut sections = if delta.is_none() {
            1 | 4 | 8 | 16 | 32 | 64
        } else {
            0
        };
        if frame.is_some() {
            sections |= 2
        }
        let changed = if let Some(d) = delta {
            if d.revision != scene.revision() || d.root != scene.root() {
                return Err(invalid());
            }
            removed.extend(d.removed_entities.iter().map(|v| strings.sid(*v)));
            d.added_entities
                .iter()
                .chain(&d.modified_entities)
                .copied()
                .collect::<Vec<_>>()
        } else {
            ids(scene).take(65537).collect()
        };
        if changed.len() > 65536 {
            return Err(invalid());
        }
        // BKU1 outliner and camera arrays replace their whole section. The
        // negotiated BCO1 stream instead patches only the addressed IDs.
        let mut layout = false;
        let previous_bindings = previous
            .filter(|s| {
                let old = s.root_record();
                [old.cameras, old.lights, old.render] != bindings.directories
            })
            .map(|s| self.bindings(s));
        let mut changed_camera = previous_bindings
            .as_ref()
            .is_some_and(|old| old.directories[0] != root.cameras || old.active != bindings.active);
        if changed_camera && bindings.active.is_none() {
            sections |= 32;
        }
        for key in changed {
            let e = scene.entity(key).ok_or_else(invalid)?;
            let old = previous.and_then(|s| s.entity(key));
            let kind = bindings.kind(&e);
            let name = strings.sid(key);
            let mut object = Object {
                name,
                matrix: Some(matrix(e.transform)),
                visible: e.visibility != 0,
                hash: None,
                color: None,
                polygons: None,
            };
            if kind == 0
                && (old.as_ref().is_none_or(|old| old.geometry != e.geometry)
                    || previous.and_then(|s| s.mesh(e.geometry)) != scene.mesh(e.geometry))
            {
                let mesh = self.mesh(scene, e.geometry)?;
                object.hash = Some(mesh.hash);
                object.polygons = scene.mesh(e.geometry).map(|m| m.triangles);
                if seen.insert(mesh.hash) {
                    raw += mesh.bytes.len();
                    if raw > TOTAL {
                        return Err(invalid());
                    }
                    meshes.push(mesh);
                }
            }
            objects.push(object);
            changed_camera |= kind == 1;
            if old.as_ref().is_none_or(|prior| {
                previous_bindings
                    .as_deref()
                    .unwrap_or(&bindings)
                    .kind(prior)
                    != kind
                    || prior.parent != e.parent
            }) {
                layout = true;
                entities.push(row(&mut strings, &e, kind));
            }
        }
        if !patch && delta.is_some() && (layout || !removed.is_empty()) {
            entities.clear();
            for key in ids(scene) {
                if entities.len() >= 65536 {
                    return Err(invalid());
                }
                let e = scene.entity(key).ok_or_else(invalid)?;
                entities.push(row(&mut strings, &e, bindings.kind(&e)));
            }
            layout = true;
        }
        if layout {
            sections |= 1
        }
        if changed_camera {
            sections |= 64;
            for (&key, c) in &bindings.cameras {
                if patch && !strings.indices.contains_key(&key) {
                    continue;
                }
                let active = Some(key) == bindings.active;
                let optics = Camera {
                    name: strings.sid(key),
                    matrix_world: matrix(scene.entity(key).ok_or_else(invalid)?.transform),
                    lens_mm: c.lens_mm,
                    sensor_width_mm: c.sensor_x_mm,
                    ortho_scale: c.ortho_scale,
                    clip_start: c.near,
                    clip_end: c.far,
                    flags: u8::from(c.projection == 2) | u8::from(active) << 1,
                };
                if active {
                    sections |= 32;
                    camera = Some(optics.clone())
                }
                cameras.push(optics);
            }
        }
        let timing = delta.is_none()
            || previous.is_some_and(|s| {
                let old = s.root_record();
                (old.frame, old.fps_num, old.fps_den) != (root.frame, root.fps_num, root.fps_den)
            });
        if timing {
            sections |= 4 | 8 | 16;
        }
        let response = Response::Scene {
            delta: Delta {
                revision: scene.revision(),
                frame: frame.unwrap_or_default(),
                start: if timing { root.frame } else { 0 },
                end: if timing { root.frame } else { 0 },
                fps: if timing {
                    root.fps_num as f32 / root.fps_den as f32
                } else {
                    0.
                },
                sections: sections | 256,
                strings: strings.table,
                camera,
                cameras,
                objects,
                removed,
                entities,
                blend_path: None,
                subscription: Some(scene.revision()),
                meshes: meshes.len() as u32,
            },
        };
        // BCO1: deliver the change and BKU1 metadata in one pipe write.
        // Mesh buffers always go directly from the immutable cache.
        let prefix = response.prefix(id, raw + 36 * meshes.len())?;
        if let Some(mut record) = prelude {
            record.extend_from_slice(&prefix);
            out.write_all(&record)?;
        } else {
            out.write_all(&prefix)?;
        }
        for m in meshes {
            binary::Mesh {
                hash: m.hash,
                len: m.bytes.len() as u32,
            }
            .write(out)?;
            out.write_all(&m.bytes)?;
        }
        Ok(())
    }
}
impl Projection {
    pub fn playback(
        &self,
        out: &mut impl Write,
        id: u32,
        scene: &Snapshot,
        start: Option<i32>,
        end: Option<i32>,
        include_skin: Option<bool>,
    ) -> io::Result<()> {
        let root = scene.root_record();
        let start = start.unwrap_or(root.frame);
        let end = end.unwrap_or(start);
        let frames = u32::try_from(i64::from(end) - i64::from(start) + 1).map_err(|_| invalid())?;
        let bindings = self.bindings(scene);
        let mut strings = Strings::default();
        let mut objects = vec![];
        let mut cameras = vec![];
        let mut transforms = vec![];
        let mut visible = vec![];
        let mut optics = vec![];
        for key in ids(scene) {
            let e = scene.entity(key).ok_or_else(invalid)?;
            if objects.len() >= 65536
                || e.motion != NULL
                || scene.mesh(e.geometry).is_some_and(|m| m.deform != NULL)
            {
                return Err(invalid());
            }
            if let Some(c) = bindings.cameras.get(&key) {
                cameras.push(objects.len() as u32);
                optics.extend(c.lens_mm.to_le_bytes());
                optics.extend(c.ortho_scale.to_le_bytes());
            }
            objects.push(strings.sid(key));
            transforms.extend_from_slice(matrix(e.transform).map(f32::to_le_bytes).as_flattened());
            visible.push(u8::from(e.visibility != 0));
        }
        let pack = Pack {
            revision: scene.revision(),
            start,
            end,
            fps: root.fps_num as f32 / root.fps_den as f32,
            frames,
            strings: strings.table,
            objects,
            cameras,
            rigs: vec![],
            skins: vec![],
            include_skin: include_skin.unwrap_or(false),
        };
        let layout = pack.layout()?;
        let response = Response::PlaybackPack { pack };
        out.write_all(&response.prefix(id, layout.bytes)?)?;
        // Static pose: repeat the rows rather than materializing a frame stack.
        for _ in 0..frames {
            out.write_all(&transforms)?
        }
        for _ in 0..frames {
            out.write_all(&visible)?
        }
        let pad = layout.camera_lenses - layout.visibility - visible.len() * frames as usize;
        out.write_all(&[0; 3][..pad])?;
        for _ in 0..frames {
            out.write_all(&optics)?
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../ba-scene-graph/tests/common/mod.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::fixtures::{fixture, id};
    use super::*;
    use ba_scene_graph::{CommitRequest, SceneStore};

    #[test]
    fn cache_and_legacy_layout_survive_revisions() {
        let mut scene = fixture();
        // Record ID and object ID are independent in BSG1.
        let camera = scene.cameras.remove(&id(3)).unwrap();
        scene.cameras.insert(id(21), camera);
        scene.render.camera = id(21);
        let store = SceneStore::new(scene.build().unwrap());
        let old = store.head();
        let projection = Projection::new(&old);
        let cached = projection.mesh(&old, id(1)).unwrap();
        let mut sub = store.subscribe("test");
        let mut added = ba_scene_graph::Entity::new(id(6));
        added.geometry = id(1);
        store
            .commit(CommitRequest {
                base_revision: 0,
                actor_id: "test".into(),
                ops: vec![added.into()],
            })
            .unwrap();
        let new = store.head();
        let delta = sub.try_recv().unwrap();
        assert!(Arc::ptr_eq(&cached, &projection.mesh(&new, id(1)).unwrap()));
        for (change, patch, expected) in [
            (None, false, 5),
            (Some(&*delta), false, 5),
            (Some(&*delta), true, 1),
        ] {
            let mut data = vec![];
            projection
                .snapshot_at(
                    &mut data,
                    17,
                    &new,
                    change,
                    change.map(|_| &*old),
                    (None, patch.then(Vec::new)),
                )
                .unwrap();
            let mut input = data.as_slice();
            let frame = binary::Frame::read(&mut input, 17).unwrap();
            assert!(input.is_empty());
            let Response::Scene { delta } = frame.response else {
                panic!()
            };
            assert_eq!(delta.entities.len(), expected);
            if change.is_none() {
                assert_eq!(delta.camera.unwrap().matrix_world[14], 5.);
                assert_eq!(frame.meshes.len(), 2);
            } else {
                assert_eq!(delta.objects.len(), 1);
                assert_eq!(frame.meshes.len(), 1);
            }
        }
    }
}
