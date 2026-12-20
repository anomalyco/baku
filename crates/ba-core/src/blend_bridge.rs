//! Authoring and evaluated data have different lifetimes. The original SDNA
//! document stays here, never in the BSG1 lease or on the UI wire.
mod geometry;
mod image;
mod smooth;
mod surface;
mod topology;

use crate::{SceneStore, scene};
use anyhow::{Context, Result, ensure};
use ba_blend::{
    Blend, Compression,
    scene::{Camera, Light, LightType, Object, ObjectType, SensorFit},
    writer,
};
use ba_scene_graph::{self as graph, Entity, Id, MaterialGraph, NULL, Scene, Snapshot};
use glam::{EulerRot, Mat4};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::Write,
    path::Path,
    sync::Arc,
};

pub struct LoadedBlend {
    pub revision: u64,
    pub sidecar: BlendSidecar,
}

pub struct BlendSidecar {
    blend: Blend<'static>,
    namespace: Id,
    original: Arc<Snapshot>,
}

impl BlendSidecar {
    pub fn blend(&self) -> &Blend<'static> {
        &self.blend
    }
    pub fn object_id(&self, name: &str) -> Option<Id> {
        self.blend
            .objects()
            .find(|o| o.name == name)
            .map(|o| key(self.namespace, b"OB", o.old))
    }
    pub fn material_id(&self, name: &str) -> Option<Id> {
        self.blend
            .materials()
            .find(|m| m.name == name)
            .map(|m| key(self.namespace, b"MA", m.old))
    }
}

/// The standalone graph store can be initialized before it is shared. The
/// core store additionally publishes resource replacements to live readers.
pub trait BlendStore {
    fn base_revision(&self) -> u64;
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>>;
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>>;
}
impl BlendStore for graph::SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        ensure!(
            base == 0
                && self.head().revision() == 0
                && scene::entities(&self.head()).next().is_none(),
            "initialize a fresh graph store or use ba_core::SceneStore for live revisions"
        );
        *self = Self::new(snapshot);
        Ok(self.head())
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}
impl BlendStore for SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        let revision = self.publish(base, "blend.load", snapshot)?.revision;
        self.pin(revision).context("missing imported revision")
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}

pub fn load_blend_to_store(
    path: impl AsRef<Path>,
    store: &mut impl BlendStore,
) -> Result<LoadedBlend> {
    let base = store.base_revision();
    let path = path.as_ref();
    let blend = Blend::from_reader(File::open(path)?, 2 << 30)?;
    // BHead addresses are local to a particular import. Reloading the same
    // file after deleting an object must not resurrect its tombstoned ID.
    let document_id = blake3::hash(blend.as_bytes()).as_bytes()[..16]
        .try_into()
        .unwrap();
    let namespace = key(document_id, b"import", base);
    let snapshot = lower(
        &blend,
        document_id,
        namespace,
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .build()?;
    let original = store.install(base, snapshot)?;
    Ok(LoadedBlend {
        revision: original.revision(),
        sidecar: BlendSidecar {
            blend,
            namespace,
            original,
        },
    })
}

fn key(namespace: Id, domain: &[u8], address: u64) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(&namespace)
        .update(domain)
        .update(&address.to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

fn camera(entity: Id, c: &Camera) -> graph::Camera {
    let near = c.clip_start.max(1e-6);
    graph::Camera {
        entity,
        projection: if c.is_ortho() { 2 } else { 1 },
        fit: match c.sensor_fit {
            SensorFit::Auto => 0,
            SensorFit::Horizontal => 1,
            SensorFit::Vertical => 2,
        },
        lens_mm: c.lens.max(1e-6),
        sensor_x_mm: c.sensor_x.max(1e-6),
        sensor_y_mm: c.sensor_y.max(1e-6),
        shift_x: c.shift_x,
        shift_y: c.shift_y,
        ortho_scale: c.ortho_scale.max(1e-6),
        near,
        far: c.clip_end.max(near.next_up()),
        focus_m: c.focus_distance.max(0.),
        fstop: if c.use_dof { c.aperture_fstop } else { 0. },
        aperture_ratio: c.aperture_ratio.max(1e-6),
        blade_rotation: c.aperture_rotation,
        blades: c.aperture_blades.max(0) as u32,
        options: NULL,
    }
}
fn light(entity: Id, l: &Light) -> graph::Light {
    graph::Light {
        entity,
        kind: match l.ty {
            LightType::Sun => 2,
            LightType::Spot => 3,
            LightType::Area => 4,
            _ => 1,
        },
        flags: 0,
        rgb: l.rgb,
        energy: l.energy.max(0.) * l.exposure.exp2(),
        size_x: l.area_size_x,
        size_y: if matches!(l.area_shape_id, 1 | 5) {
            l.area_size_y
        } else {
            l.area_size_x
        },
        radius: l.radius,
        spot_angle: l.spot_size.clamp(0., std::f32::consts::PI),
        blend: l.spot_blend.clamp(0., 1.),
        sun_angle: l.sun_angle.clamp(0., std::f32::consts::PI),
        shader: NULL,
        options: NULL,
    }
}
fn world_transform(o: &Object) -> graph::Affine {
    std::array::from_fn(|i| o.matrix_world[i % 4][i / 4])
}

fn visibility(o: &Object) -> u32 {
    let v = o.visibility;
    if v.hide_render {
        return 0;
    }
    [
        v.hide_camera,
        v.hide_diffuse,
        v.hide_glossy,
        v.hide_transmission,
        v.hide_volume_scatter,
        v.hide_shadow,
    ]
    .into_iter()
    .enumerate()
    .fold(0, |mask, (bit, hide)| mask | (u32::from(!hide) << bit))
}

fn background(blend: &Blend<'_>, world: &ba_blend::scene::World, scene: &mut Scene) -> Result<()> {
    use graph::shader::{Link, Node, Value};
    // The typed World view only carries viewport color. Resolve the linked
    // Background on the embedded tree for actual render color and strength.
    let Some(tree) = blend
        .get(world.old)
        .and_then(|w| w.follow("nodetree"))
        .map(ba_blend::material::NodeTree::from_value)
    else {
        return surface::world(world, scene);
    };
    let source = tree
        .nodes_of("ShaderNodeOutputWorld")
        .max_by_key(|n| n.flag & 0x40)
        .and_then(|out| {
            tree.links
                .iter()
                .find(|l| !l.muted && l.to_node == out.old && l.to_socket_name == "Surface")
        })
        .and_then(|link| {
            tree.nodes
                .iter()
                .find(|n| n.old == link.from_node && n.idname == "ShaderNodeBackground")
        });
    let Some(node) = source else {
        return surface::world(world, scene);
    };
    if tree.links.iter().any(|l| !l.muted && l.to_node == node.old) {
        return surface::world(world, scene);
    }
    let [r, g, b, _] = node
        .input("Color")
        .context("missing background color")?
        .color();
    let strength = node
        .input("Strength")
        .context("missing background strength")?
        .float();
    let graph = MaterialGraph {
        nodes: BTreeMap::from([(
            1,
            Node {
                ty: "background_shader",
                params: BTreeMap::from([
                    ("color", Value::F3([r, g, b])),
                    ("strength", Value::F32(strength)),
                ]),
            },
        )]),
        links: vec![Link {
            src: 1,
            out: "background",
            dst: 0,
            inlet: "surface",
        }],
    };
    scene.world.shader = scene.resources.material(&graph)?;
    Ok(())
}
fn lower(blend: &Blend<'_>, document_id: Id, namespace: Id, dir: &Path) -> Result<Scene> {
    let key = |domain: &[u8], address| key(namespace, domain, address);
    let mut scene = Scene {
        document_id,
        provenance: format!("ba-blend {}", blend.header().version),
        ..Scene::default()
    };
    scene.color.view = scene.resources.string("AgX")?;
    let source = blend.ids("SC").next();
    let mut active = 0;
    let mut world = 0;
    if let Some(sc) = source {
        scene.scene_id = key(b"SC", sc.old());
        active = sc.ptr("camera");
        world = sc.ptr("world");
        if let Some(r) = sc.field("r") {
            scene.frame = r.int("cfra") as i32;
            let size = r.int("size").max(1);
            let dim = |k| (r.int(k) * size / 100).clamp(1, i64::from(u32::MAX)) as u32;
            scene.render.width = dim("xsch");
            scene.render.height = dim("ysch");
            if r.int("frs_sec") > 0 {
                scene.fps = [
                    r.int("frs_sec") as u32 * 1000,
                    (r.float("frs_sec_base") * 1000.).max(1.) as u32,
                ];
            }
        }
    }
    if let Some(w) = blend.worlds().find(|w| w.old == world || source.is_none()) {
        background(blend, &w, &mut scene)?;
    }
    for m in blend.materials() {
        let graph = surface::lower(blend, &m, &mut scene, dir)
            .with_context(|| format!("material {}", m.name))?;
        scene.materials.insert(key(b"MA", m.old), graph);
    }
    let meshes = blend
        .meshes()
        .map(|m| m.map(|m| (m.old, m)))
        .collect::<ba_blend::Result<HashMap<_, _>>>()?;
    let cameras: HashMap<_, _> = blend.cameras().map(|c| (c.old, c)).collect();
    let lights: HashMap<_, _> = blend.lights().map(|l| (l.old, l)).collect();
    for o in blend.objects() {
        let id = key(b"OB", o.old);
        let mut entity = Entity::new(id);
        if !o.name.is_empty() {
            entity.name = scene.resources.string(&o.name)?;
        }
        entity.visibility = visibility(&o);
        // BSG1 transforms are evaluated world matrices. Keep parent links in
        // the authoring sidecar: Cycles consumes flattened instances.
        entity.transform = world_transform(&o);
        if matrix(entity.transform).determinant() == 0. {
            // A zero-scale helper has no renderable volume. Preserve its
            // original authored transform in the sidecar.
            entity.visibility = 0;
            entity.transform = graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = o.matrix_world[3][i];
            }
        }
        match o.ty {
            ObjectType::Mesh if meshes.contains_key(&o.data) => {
                let m = &meshes[&o.data];
                let mut slots: Vec<Id> = o
                    .material_slots
                    .iter()
                    .map(|slot| key(b"MA", slot.material))
                    .collect();
                if slots.is_empty() {
                    slots.push(key(b"MA", 0));
                }
                for &slot in &slots {
                    scene
                        .materials
                        .entry(slot)
                        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
                }
                // Object-linked slots can differ for users of the same mesh.
                entity.geometry = if o.material_slots.iter().any(|s| s.linked_to_object) {
                    key(b"override", o.old)
                } else {
                    key(b"ME", o.data)
                };
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    scene.meshes.entry(entity.geometry)
                {
                    entry.insert(
                        geometry::lower(m, slots).with_context(|| format!("mesh {}", m.name))?,
                    );
                }
            }
            ObjectType::Camera if cameras.contains_key(&o.data) => {
                scene.cameras.insert(id, camera(id, &cameras[&o.data]));
                if o.old == active || scene.render.camera == [0; 16] {
                    scene.render.camera = id;
                }
            }
            ObjectType::Light if lights.contains_key(&o.data) => {
                scene.lights.insert(id, light(id, &lights[&o.data]));
            }
            _ => {}
        }
        scene.entities.insert(id, entity);
    }
    Ok(scene)
}

/// Pass `None` to construct a fresh 5.3 file. Edits to a supplied sidecar
/// are staged on a copy and installed by rename only after encoding succeeds.
pub fn save_store_to_blend<'a>(
    store: &impl BlendStore,
    revision: u64,
    sidecar: impl Into<Option<&'a BlendSidecar>>,
    out_path: impl AsRef<Path>,
) -> Result<()> {
    let snapshot = store.snapshot(revision).context("unknown revision")?;
    let bytes = if let Some(original) = sidecar.into() {
        patch(&snapshot, original)?
    } else {
        fresh(&snapshot)?
    };
    let path = out_path.as_ref();
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.persist(path)?;
    Ok(())
}

fn matrix(t: graph::Affine) -> Mat4 {
    Mat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}
fn decompose(m: Mat4) -> Result<writer::Transform> {
    let (scale, q, p) = m.to_scale_rotation_translation();
    let (z, y, x) = q.to_euler(EulerRot::ZYX);
    let t = writer::Transform {
        location: p.to_array(),
        rotation: [x, y, z],
        scale: scale.to_array(),
    };
    let actual = ba_blend::scene::mat4_from_trs(t.location, t.rotation, t.scale);
    ensure!(
        m.to_cols_array()
            .into_iter()
            .zip(actual.into_iter().flatten())
            .all(|(a, b)| (a - b).abs() <= 2e-5 * a.abs().max(1.)),
        "transform cannot be represented as Blender TRS"
    );
    Ok(t)
}

fn patch(s: &Snapshot, sidecar: &BlendSidecar) -> Result<Vec<u8>> {
    let original = &sidecar.original;
    let key = |domain: &[u8], address| key(sidecar.namespace, domain, address);
    ensure!(
        s.root_record().document_id == original.root_record().document_id,
        "wrong blend sidecar"
    );
    let mut blend = Blend::parse(sidecar.blend.as_bytes())?;
    if s.root() == original.root() {
        return Ok(blend.as_bytes().to_vec());
    }
    ensure!(
        scene::entities(s).count() == scene::entities(original).count(),
        "object list changed: realize instances or use a fresh export"
    );
    let root = s.root_record();
    let prior = original.root_record();
    ensure!(
        graph::Root {
            pages: prior.pages,
            geometry: prior.geometry,
            materials: prior.materials,
            ..root.clone()
        } == prior,
        "unsupported scene settings edit in sidecar"
    );
    ensure!(
        scene::ids(s, root.materials).eq(scene::ids(original, prior.materials)),
        "material list changed: use a fresh export"
    );
    let material_ids: HashSet<_> = sidecar
        .blend
        .ids("MA")
        .map(|m| key(b"MA", m.old()))
        .collect();
    for id in scene::ids(s, root.materials).filter(|id| !material_ids.contains(id)) {
        ensure!(
            original.material(id) == s.material(id),
            "edited synthetic material requires a fresh export"
        );
    }
    let mut meshes = BTreeMap::new();
    for o in sidecar.blend.objects() {
        let id = key(b"OB", o.old);
        let old = original.entity(id).context("unknown original object")?;
        let entity = s.entity(id).context("deleted object: use a fresh export")?;
        ensure!(
            (old.geometry == [0; 16]) == (entity.geometry == [0; 16])
                && Entity {
                    transform: old.transform,
                    geometry: old.geometry,
                    ..entity.clone()
                } == old,
            "unsupported object edit on {}",
            o.name
        );
        let parent = key(b"OB", o.parent_old);
        let parent_pose = |snapshot: &Snapshot| snapshot.entity(parent).map(|e| e.transform);
        // Never write the non-singular display proxy into an unedited
        // zero-scale child just because its authored parent moved.
        if matrix(world_transform(&o)).determinant() == 0. {
            ensure!(
                old.transform == entity.transform,
                "cannot edit a singular transform proxy"
            );
        } else if old.transform != entity.transform || parent_pose(s) != parent_pose(original) {
            let mut local = matrix(entity.transform);
            if let Some(pose) = parent_pose(s) {
                let inv = blend.get(o.old).unwrap().floats::<16>("parentinv");
                let inverse = if inv == [0.; 16] {
                    Mat4::IDENTITY
                } else {
                    Mat4::from_cols_array(&inv)
                };
                local = (matrix(pose) * inverse).inverse() * local;
            }
            let t = decompose(local)?;
            blend.set_transform(o.old, t.location, t.rotation, t.scale)?;
            blend.set_rotation_mode(o.old, 1)?;
        }
        if old.geometry != [0; 16] {
            let view = s
                .mesh_view(entity.geometry)
                .context("missing replacement mesh")?;
            ensure!(
                original.mesh(old.geometry).unwrap().slots == view.record.slots,
                "material slot rebinding requires a fresh export"
            );
            if let Some(&(_, other)) = meshes.get(&o.data) {
                let a = s.mesh(other).context("missing shared mesh")?;
                ensure!(
                    graph::MeshRecord {
                        slots: view.record.slots,
                        ..a
                    } == view.record,
                    "divergent shared mesh users: use a fresh export"
                );
            } else {
                meshes.insert(o.data, (old.geometry, entity.geometry));
            }
        }
    }
    for o in blend.objects() {
        let id = key(b"OB", o.old);
        let expected = s.entity(id).unwrap().transform;
        if expected == original.entity(id).unwrap().transform
            && matrix(world_transform(&o)).determinant() == 0.
        {
            continue;
        }
        ensure!(
            expected
                .iter()
                .enumerate()
                .all(|(i, x)| (o.matrix_world[i % 4][i / 4] - x).abs() <= 5e-5 * x.abs().max(1.)),
            "unsupported delta transform on {}",
            o.name
        );
    }
    for m in sidecar.blend.materials() {
        let id = key(b"MA", m.old);
        let before = original.material(id).context("unknown material")?;
        let after = s.material(id).context("removed material")?;
        if before != after {
            surface::patch(&mut blend, m.old, &before, &after)?;
        }
    }
    let mut replacements = Vec::new();
    for (address, (old, new)) in meshes {
        let before = original.mesh(old).unwrap();
        let after = s.mesh_view(new).unwrap();
        let current = &after.record;
        if before == *current {
            continue;
        }
        ensure!(
            before.attrs == current.attrs && before.deform == current.deform,
            "unsupported mesh attribute or motion edit"
        );
        ensure!(
            before.positions != current.positions
                || before.indices != current.indices
                || before.uv != current.uv
                || before.tri_flags != current.tri_flags
                || before.tri_material != current.tri_material,
            "unsupported normals-only edit"
        );
        ensure!(
            current.tri_flags == before.tri_flags || after.tri_flags.iter().all(|f| *f <= 1),
            "unsupported triangle flag edit"
        );
        if before.positions != current.positions
            && before.normals == current.normals
            && before.flags == current.flags
            && before.vertices == current.vertices
            && before.indices == current.indices
            && before.tri_material == current.tri_material
            && before.tri_flags == current.tri_flags
            && before.uv == current.uv
        {
            ensure!(
                sidecar
                    .blend
                    .meshes()
                    .find_map(|m| match m {
                        Ok(m) if m.old == address => Some(Ok(m)),
                        Err(e) => Some(Err(e)),
                        _ => None,
                    })
                    .context("missing authored mesh")??
                    .custom_normals
                    .is_none(),
                "custom normals require explicit re-evaluation"
            );
            let positions: Vec<_> = (0..after.positions.len())
                .map(|i| after.position(i).unwrap())
                .collect();
            blend.set_positions(address, &positions)?;
        } else {
            replacements.push((address, after));
        }
    }
    let mut bytes = blend.as_bytes().to_vec();
    for (address, mesh) in replacements {
        bytes = topology::replace(bytes, address, &mesh)?;
        bytes = smooth::add_sharp_faces(bytes, address, mesh.tri_flags)?;
    }
    Ok(bytes)
}

fn fresh(s: &Snapshot) -> Result<Vec<u8>> {
    let mut out = writer::Scene::default();
    out.world_color = out.world_color.map(|c| c * s.world().strength);
    if let Some(bytes) = s.bytes(s.world().shader) {
        let strings = s
            .bytes(bytes[32..64].try_into()?)
            .context("missing background strings")?;
        let graph = MaterialGraph::decode(bytes, strings)?;
        if let Some(node) = graph.nodes.values().find(|n| n.ty == "background_shader")
            && let Some(graph::shader::Value::F3(color)) = node.params.get("color")
            && let Some(graph::shader::Value::F32(strength)) = node.params.get("strength")
        {
            out.world_color = color.map(|c| c * strength * s.world().strength);
        }
    }
    let mut slots = BTreeMap::new();
    for (index, id) in scene::ids(s, s.root_record().materials).enumerate() {
        slots.insert(id, i32::try_from(index)?);
        out.materials.push(surface::fresh(
            format!("Material.{index:03}"),
            &s.material(id).unwrap(),
        )?);
    }
    if let Some(c) = s.camera(s.render_settings().camera).or_else(|| {
        scene::ids(s, s.root_record().cameras)
            .next()
            .and_then(|id| s.camera(id))
    }) {
        out.camera = decompose(matrix(s.entity(c.entity).unwrap().transform))?;
        out.lens = c.lens_mm;
    }
    if let Some(id) = scene::ids(s, s.root_record().lights).next() {
        let light = s.light(id).unwrap();
        out.light = decompose(matrix(s.entity(light.entity).unwrap().transform))?;
        out.light_color = light.rgb;
        out.energy = light.energy;
    } else {
        out.energy = 0.;
    }
    let mut shading = Vec::new();
    let mut names = HashSet::from(["Camera".to_string(), "Light".to_string()]);
    for e in scene::entities(s).filter(|e| e.geometry != [0; 16] && e.visibility != 0) {
        shading.push(s.mesh_view(e.geometry).unwrap().tri_flags);
        let m = s.mesh_view(e.geometry).unwrap();
        let effective = s
            .bytes(e.override_slots)
            .map_or(m.slots, |b| b.as_chunks::<16>().0);
        let slot_map: Vec<_> = effective.iter().map(|id| slots[id]).collect();
        let mut name = s
            .bytes(e.name)
            .and_then(|b| std::str::from_utf8(b.get(8..)?).ok())
            .filter(|n| !n.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Mesh.{:032x}", u128::from_be_bytes(e.id)));
        name.truncate(name.floor_char_boundary(63));
        if !names.insert(name.clone()) {
            let base = format!("Mesh.{:032x}", u128::from_be_bytes(e.id));
            name = base.clone();
            let mut i = 1;
            while !names.insert(name.clone()) {
                name = format!("{base}.{i}");
                i += 1;
            }
        }
        out.meshes.push(writer::MeshObject {
            name,
            transform: decompose(matrix(e.transform))?,
            geometry: geometry::fresh(&m, &slot_map)?,
        });
    }
    let mut bytes = out.encode(Compression::Raw)?;
    let addresses = Blend::parse(&bytes)?
        .ids("ME")
        .map(|v| v.old())
        .collect::<Vec<_>>();
    for (address, flags) in addresses.into_iter().zip(shading) {
        bytes = smooth::add_sharp_faces(bytes, address, flags)?;
    }
    Ok(bytes)
}

/// Rendering overrides for the studio writer, whose template otherwise has
/// fixed resolution and frame rate. Only patch these fields on a freshly
/// generated document; arbitrary input SDNA never supplies write offsets.
pub fn studio_bytes(
    path: &Path,
    settings: &serde_json::Value,
    compressed: bool,
) -> Result<Vec<u8>> {
    let mut file = Blend::from_reader(File::open(path)?, 2 << 30)?;
    for (key, field) in [
        ("width", "r.xsch"),
        ("height", "r.ysch"),
        ("fps", "r.frs_sec"),
        ("samples", "eevee.taa_render_samples"),
    ] {
        let Some(number) = settings[key].as_u64() else {
            continue;
        };
        let (id, start, len) = {
            let scene = file.ids("SC").next().context("missing studio scene")?;
            let value = scene
                .field(field)
                .context("missing studio render setting")?;
            (scene.old(), value.offset(), value.bytes().len())
        };
        ensure!(
            matches!(len, 2 | 4) && number < (1u64 << (len * 8 - 1)),
            "invalid {key}"
        );
        file.data_mut(id)?[start..start + len].copy_from_slice(&number.to_le_bytes()[..len]);
    }
    // The schema template requires camera and light IDs. Keep absent
    // devices hidden and unselectable; importing this exact template
    // restores their absence instead of fabricating two authored objects.
    for name in settings["placeholders"].as_array().into_iter().flatten() {
        let id = file
            .objects()
            .find(|o| name == &o.name)
            .context("missing studio device")?
            .old;
        let (offset, len) = {
            let field = file
                .get(id)
                .and_then(|v| {
                    v.field("visibility_flag")
                        .or_else(|| v.field("restrictflag"))
                })
                .context("missing visibility")?;
            (field.offset(), field.bytes().len())
        };
        ensure!(matches!(len, 1 | 2 | 4), "unexpected visibility size");
        file.data_mut(id)?[offset..offset + len].copy_from_slice(&7u32.to_le_bytes()[..len]);
    }
    Ok(file.to_bytes(if compressed {
        Compression::Zstd
    } else {
        Compression::Raw
    })?)
}

pub fn studio_settings(path: &Path) -> Result<serde_json::Value> {
    let file = Blend::from_reader(File::open(path)?, 2 << 30)?;
    let sc = file.ids("SC").next().context("no scene")?;
    let placeholders: Vec<_> = file
        .objects()
        .filter(|o| {
            matches!(o.name.as_str(), "Camera" | "Light")
                && o.hide_render
                && o.hide_viewport
                && o.hide_select
        })
        .map(|o| o.name)
        .collect();
    Ok(
        serde_json::json!({"placeholders":placeholders,"width":sc.int("r.xsch"),"height":sc.int("r.ysch"),"fps":sc.int("r.frs_sec"),"samples":sc.int("eevee.taa_render_samples")}),
    )
}
