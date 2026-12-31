//! The evaluated surfaces of the scene as a render shows them to the camera: which objects
//! camera rays see, and which faces are haze rather than surface.

use crate::native_core_ops::geom::author::object_handle;
use crate::native_core_ops::geom::capture;
use crate::native_core_ops::geom::{Surface, TriBvh};
use ba_data_abi::blend::Blend;
use ba_data_abi::blend::scene::Object;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use ba_data_abi::scene_graph::{Entity, Id, NULL, Snapshot};
use std::collections::{HashMap, HashSet};

const NODE_DO_OUTPUT: i64 = 1 << 6;
const NODE_MUTED: i64 = 1 << 9;
const NODE_LINK_MUTED: i64 = 1 << 4;

/// One object's evaluated surface in a render.
pub(crate) struct Shown {
    pub(crate) surface: Surface,
    /// Whether camera rays see the object in a render: it renders and is not hidden from
    /// the camera.
    pub(crate) camera: bool,
    /// Per material slot of the evaluated mesh: the material renders only as a volume.
    haze: Vec<bool>,
}

impl Shown {
    /// Whether triangle `t` is a surface: its material slot is not one that renders only
    /// as a volume. A slot the mesh does not have gets the default material, a surface.
    pub(crate) fn solid(&self, t: usize) -> bool {
        let slot = self.surface.tri_material.get(t).copied().unwrap_or(0);
        !usize::try_from(slot)
            .ok()
            .and_then(|slot| self.haze.get(slot))
            .copied()
            .unwrap_or(false)
    }

    /// A hierarchy over the triangles that are surfaces.
    pub(crate) fn bvh(&self) -> TriBvh {
        if !self.haze.contains(&true) {
            return self.surface.bvh();
        }
        let solid: Vec<[u32; 3]> = self
            .surface
            .triangles
            .iter()
            .enumerate()
            .filter(|(t, _)| self.solid(*t))
            .map(|(_, tri)| *tri)
            .collect();
        TriBvh::build(&self.surface.positions, &solid)
    }
}

/// A material that renders only as a volume: its active, unmuted Material Output has Volume
/// linked and no Surface (a haze box). Its faces neither occlude nor count.
fn volume_only(file: &Blend<'_>, material: u64) -> bool {
    let Some(tree) = file.get(material).and_then(|ma| ma.follow("nodetree")) else {
        return false;
    };
    let mut outputs = tree
        .list("nodes")
        .filter(|node| node.string("idname") == "ShaderNodeOutputMaterial");
    let first = outputs.next();
    let active = first
        .into_iter()
        .chain(outputs)
        .find(|node| node.int("flag") & NODE_DO_OUTPUT != 0);
    let Some(out) = active.or(first).filter(|n| n.int("flag") & NODE_MUTED == 0) else {
        return false;
    };
    let mut volume = false;
    for link in tree.list("links") {
        if link.int("flag") & NODE_LINK_MUTED != 0 || link.ptr("tonode") != out.old() {
            continue;
        }
        match link
            .follow("tosock")
            .map(|socket| socket.string("identifier"))
        {
            Some("Surface") => return false,
            Some("Volume") => volume = true,
            _ => {}
        }
    }
    volume
}

/// The id evaluation gives the block at `address` in `domain`: the leading bytes of a keyed
/// hash, as the engine names what it lowers from a file.
fn evaluated_id(namespace: &Id, domain: &[u8], address: u64) -> Id {
    let mut hasher = blake3::Hasher::new();
    hasher
        .update(namespace)
        .update(domain)
        .update(&address.to_le_bytes());
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    id
}

/// Which evaluated materials render only as a volume.
enum Haze {
    /// By the evaluated material's id.
    ById(HashSet<Id>),
    /// The evaluated ids could not be traced to the file's materials: by the object's own
    /// slots, for a surface that has exactly those.
    ByObject(HashMap<String, Vec<bool>>),
}

/// The object each name stands for, as the file holds it: among several of one name, the
/// one the scene's surface of that name belongs to.
fn named_objects(engine: &NativeEngine) -> HashMap<String, Object> {
    let file = engine.document();
    let mut out: HashMap<String, Object> = HashMap::new();
    let mut shared = HashSet::new();
    for object in file.objects() {
        if out.contains_key(&object.name) {
            shared.insert(object.name);
        } else {
            out.insert(object.name.clone(), object);
        }
    }
    for name in shared {
        if let Some(object) = object_handle(engine, &name)
            .ok()
            .and_then(|handle| file.object(handle.old()))
        {
            out.insert(name, object);
        }
    }
    out
}

impl Haze {
    fn of(engine: &NativeEngine, snapshot: &Snapshot, named: &HashMap<String, Object>) -> Self {
        let file = engine.document();
        let hazy: Vec<u64> = file
            .ids("MA")
            .map(|material| material.old())
            .filter(|material| volume_only(file, *material))
            .collect();
        if hazy.is_empty() {
            return Haze::ById(HashSet::new());
        }
        // Ids are keyed by the lowered document; an object that became an entity proves
        // the key.
        let namespace = evaluated_id(&snapshot.root_record().document_id, b"import", 0);
        let proven = file.ids("OB").any(|object| {
            snapshot
                .entity(evaluated_id(&namespace, b"OB", object.old()))
                .is_some()
        });
        if proven {
            return Haze::ById(
                hazy.iter()
                    .map(|material| evaluated_id(&namespace, b"MA", *material))
                    .collect(),
            );
        }
        Haze::ByObject(
            named
                .iter()
                .map(|(name, object)| {
                    let slots = object
                        .material_slots
                        .iter()
                        .map(|slot| hazy.contains(&slot.material))
                        .collect();
                    (name.clone(), slots)
                })
                .collect(),
        )
    }

    fn slots(&self, name: &str, evaluated: &[Id]) -> Vec<bool> {
        match self {
            Haze::ById(hazy) => evaluated.iter().map(|id| hazy.contains(id)).collect(),
            Haze::ByObject(by_name) => by_name
                .get(name)
                .filter(|slots| slots.len() == evaluated.len())
                .cloned()
                .unwrap_or_default(),
        }
    }
}

/// Entity names are stored as one length-prefixed string.
fn entity_name<'a>(snapshot: &'a Snapshot, entity: &Entity) -> Option<&'a str> {
    let bytes = snapshot.bytes(entity.name)?;
    let length = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
    let text = bytes.get(8..)?;
    (usize::try_from(length).ok()? == text.len())
        .then(|| std::str::from_utf8(text).ok())
        .flatten()
}

/// The material of each slot of every evaluated surface, by object name: the entity's own
/// when it overrides its mesh's. As surfaces are read, the first entity of a name with
/// triangles is the object's.
fn evaluated_slots(snapshot: &Snapshot) -> HashMap<String, Vec<Id>> {
    let mut out = HashMap::new();
    for entity in ba_core::scene::entities(snapshot) {
        let Some(view) = snapshot.mesh_view(entity.geometry) else {
            continue;
        };
        let Some(name) = entity_name(snapshot, &entity) else {
            continue;
        };
        if view.indices.is_empty() || out.contains_key(name) {
            continue;
        }
        let overridden = (entity.override_slots != NULL)
            .then(|| snapshot.bytes(entity.override_slots))
            .flatten();
        let slots = match overridden {
            Some(bytes) => bytes.as_chunks::<16>().0.to_vec(),
            None => view.slots.to_vec(),
        };
        out.insert(name.to_string(), slots);
    }
    out
}

/// Every object's evaluated surface, in name order, with how a render shows it.
pub(crate) fn shown(engine: &NativeEngine) -> Result<Vec<Shown>, CommandError> {
    let surfaces = capture::surfaces(engine)?;
    let renders: HashSet<String> = capture::objects_by_name(engine)?
        .into_iter()
        .filter(|object| object.renders)
        .map(|object| object.name)
        .collect();
    let named = named_objects(engine);
    let unseen = |name: &str| named.get(name).is_some_and(|object| object.hide_camera);
    let snapshot = engine.snapshot();
    let haze = Haze::of(engine, &snapshot, &named);
    let slots = evaluated_slots(&snapshot);
    Ok(surfaces
        .into_iter()
        .map(|surface| Shown {
            camera: renders.contains(&surface.name) && !unseen(&surface.name),
            haze: haze.slots(
                &surface.name,
                slots.get(&surface.name).map_or(&[], Vec::as_slice),
            ),
            surface,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::volume_only_material;
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::geom::math::identity;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use serde_json::json;

    fn sheet(tri_material: Vec<u32>, haze: Vec<bool>) -> Shown {
        let positions: Vec<[f64; 3]> = (0..tri_material.len() * 3)
            .map(|i| {
                [
                    (i / 3) as f64 * 2.0 + (i % 3 == 1) as u8 as f64,
                    (i % 3 == 2) as u8 as f64,
                    0.0,
                ]
            })
            .collect();
        Shown {
            surface: Surface {
                name: "Sheet".into(),
                matrix_world: identity(),
                local_positions: positions.clone(),
                triangles: (0..tri_material.len() as u32)
                    .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
                    .collect(),
                positions,
                normals: Vec::new(),
                corner_normals: false,
                uvs: Vec::new(),
                tri_material,
            },
            camera: true,
            haze,
        }
    }

    #[test]
    fn a_slot_past_the_evaluated_ones_is_a_surface() {
        // Slot 0 is haze; nothing is known of slots 1 and 7, which are not folded onto it.
        let shown = sheet(vec![0, 1, 7, 0, u32::MAX], vec![true]);
        let solid: Vec<bool> = (0..6).map(|t| shown.solid(t)).collect();
        assert_eq!(solid, [false, true, true, false, true, false]);
        assert_eq!(shown.bvh().len(), 3);
        assert_eq!(sheet(vec![0, 0], vec![true]).bvh().len(), 0);
        assert_eq!(sheet(vec![0, 3], Vec::new()).bvh().len(), 2);
        assert_eq!(sheet(vec![1, 1, 0], vec![false, true]).bvh().len(), 1);
    }

    #[test]
    fn evaluated_materials_are_traced_to_the_files_through_edits_and_seeks() {
        let mut h = Harness::factory();
        let fog = h.engine.create(Kind::Material, "Fog").unwrap();
        h.engine.enable_nodes(fog).unwrap();
        let plain = h.engine.create(Kind::Material, "Plain").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Cube").unwrap();
        h.engine.append_material(mesh, plain).unwrap();
        h.engine.append_material(mesh, fog).unwrap();
        let cube = |engine: &NativeEngine| {
            let shown = shown(engine).unwrap();
            let cube = shown
                .into_iter()
                .find(|s| s.surface.name == "Cube")
                .unwrap();
            assert!(cube.camera);
            cube.haze
        };
        assert_eq!(cube(&h.engine), [false, false]);
        volume_only_material(&mut h.engine, fog);
        assert_eq!(cube(&h.engine), [false, true]);
        assert!(matches!(
            Haze::of(&h.engine, &h.engine.snapshot(), &named_objects(&h.engine)),
            Haze::ById(ids) if ids.len() == 1
        ));
        // The ids follow the document as it is lowered again.
        let object = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.frame_set(h.engine.frame() + 7).unwrap();
        h.engine
            .set_json(object, "location", json!([1.0, 2.0, 3.0]))
            .unwrap();
        h.engine.driver_add(object, "scale", 0).unwrap();
        assert_eq!(cube(&h.engine), [false, true]);
        h.engine
            .set_json(object, "hide_render", json!(true))
            .unwrap();
        assert!(!shown(&h.engine).unwrap()[0].camera);
    }

    #[test]
    fn untraced_materials_fall_back_to_an_objects_own_slots() {
        let by_object = Haze::ByObject(HashMap::from([("A".to_string(), vec![false, true])]));
        let ids = [[1u8; 16], [2; 16], [3; 16]];
        assert_eq!(by_object.slots("A", &ids[..2]), [false, true]);
        // Other slots than the object's own say nothing of which is which.
        assert!(by_object.slots("A", &ids).is_empty());
        assert!(by_object.slots("A", &ids[..1]).is_empty());
        assert!(by_object.slots("B", &ids[..2]).is_empty());
        let by_id = Haze::ById(HashSet::from([ids[1]]));
        assert_eq!(by_id.slots("B", &ids), [false, true, false]);
    }
}
