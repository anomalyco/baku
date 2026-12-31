//! Resolve render visibility from the active view layer's nested
//! LayerCollection tree. Excluded layer collections and collection render
//! restrictions hide objects only for rendering; authored flags and the
//! stored SDNA stay untouched.
use ba_data_abi::blend::{Blend, Value};
use std::collections::{HashMap, HashSet};

const COLLECTION_HIDE_VIEWPORT: i64 = 1;
const LAYER_COLLECTION_HIDE: i64 = 1 << 7;
const COLLECTION_HIDE_RENDER: i64 = 1 << 3;
const LAYER_COLLECTION_EXCLUDE: i64 = 1 << 4;

#[derive(Default)]
struct Membership {
    visible: HashSet<u64>,
    hidden: HashSet<u64>,
    indirect: HashSet<u64>,
    holdout: HashSet<u64>,
}

impl Membership {
    fn visit(&mut self, roots: Vec<Value<'_>>) -> Option<()> {
        enum Task<'a> {
            Enter(Value<'a>, i64),
            Exit(u64),
        }
        let mut pending: Vec<Task<'_>> = Vec::new();
        for root in roots.into_iter().rev() {
            pending.push(Task::Enter(root, 0));
        }
        let mut active = HashSet::new();
        while let Some(task) = pending.pop() {
            let (layer, inherited) = match task {
                Task::Exit(old) => {
                    active.remove(&old);
                    continue;
                }
                Task::Enter(layer, inherited) => (layer, inherited),
            };
            if layer.ty() != "LayerCollection" {
                return None;
            }
            if !active.insert(layer.old()) {
                continue;
            }
            let collection = layer.follow("collection")?;
            if collection.ty() != "Collection" {
                return None;
            }
            let mut flags = inherited | layer.int("flag");
            let restricted = match layer.file().evaluation() {
                ba_data_abi::blend::scene::InstanceMode::Render => {
                    collection.int("flag") & COLLECTION_HIDE_RENDER != 0
                }
                ba_data_abi::blend::scene::InstanceMode::Viewport => {
                    collection.int("flag") & COLLECTION_HIDE_VIEWPORT != 0
                        || flags & LAYER_COLLECTION_HIDE != 0
                }
            };
            if restricted {
                flags |= LAYER_COLLECTION_EXCLUDE;
            }
            for member in collection.list("gobject") {
                let id = member.ptr("ob");
                if flags & LAYER_COLLECTION_EXCLUDE != 0 {
                    self.hidden.insert(id);
                } else {
                    self.visible.insert(id);
                    if flags & (1 << 5) != 0 {
                        self.holdout.insert(id);
                    }
                    if flags & (1 << 6) != 0 {
                        self.indirect.insert(id);
                    }
                }
            }
            let children: Vec<_> = layer.list("layer_collections").collect();
            pending.push(Task::Exit(layer.old()));
            for child in children.into_iter().rev() {
                pending.push(Task::Enter(child, flags));
            }
        }
        Some(())
    }
}

pub(super) fn apply(file: &Blend<'_>, objects: &mut [ba_data_abi::blend::scene::Object]) {
    let glob = file.ids("GLOB").next();
    let Some(scene) = glob
        .and_then(|g| g.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
    else {
        return;
    };
    let active = glob.map(|g| g.ptr("cur_view_layer")).unwrap_or(0);
    let view_layer = scene
        .list("view_layers")
        .find(|layer| active != 0 && layer.old() == active)
        .or_else(|| scene.list("view_layers").next());
    if scene.field("view_layers").is_none() {
        legacy_layers(file, &scene, objects);
        return;
    }
    let Some(view_layer) = view_layer else {
        return;
    };
    let roots: Vec<_> = view_layer.list("layer_collections").collect();
    if roots.is_empty() {
        return;
    }
    let mut members = Membership::default();
    if members.visit(roots).is_none() {
        return;
    }
    for object in objects {
        // A collection instance can use objects outside the active scene.
        // Layer exclusion never disables the original prototype.
        let id = object.old;
        let excluded = members.hidden.contains(&id) && !members.visible.contains(&id);
        if file.evaluation() == ba_data_abi::blend::scene::InstanceMode::Viewport {
            object.visibility.hide_render = excluded || object.hide_viewport;
            object.visible = !object.visibility.hide_render;
            continue;
        }
        if excluded {
            object.visibility.hide_render = true;
            object.visible = false;
        }
        if members.indirect.contains(&id) {
            object.visibility.hide_camera = true;
        }
        if members.holdout.contains(&id) {
            object.visibility.holdout = true;
        }
    }
}

/// Pre-2.80 files store visibility as twenty scene layers on each legacy
/// `Base` and a render-layer bitmask. `do_version_layers_to_collections`
/// creates one collection per used layer (hidden when the scene layer mask
/// clears it), then marks render layers excluded, holdout or indirect-only.
fn legacy_layers(file: &Blend<'_>, scene: &Value<'_>, objects: &mut [ba_data_abi::blend::scene::Object]) {
    if scene.field("base").is_none() || scene.field("lay").is_none() {
        return;
    }
    let mut bases: HashMap<u64, Vec<i64>> = HashMap::new();
    for base in scene.list("base") {
        let object = base.ptr("object");
        if object != 0 {
            bases.entry(object).or_default().push(base.int("lay"));
        }
    }
    let scene_lay = scene.int("lay");
    let layers: Vec<_> = scene.list("r.layers").collect();
    let active = usize::try_from(scene.int("r.actlay"))
        .ok()
        .and_then(|index| layers.get(index))
        .or_else(|| layers.first());
    let (layer_lay, layer_exclude, layer_mask) = active.map_or(((1i64 << 20) - 1, 0, 0), |layer| {
        (
            layer.int("lay"),
            layer.int("lay_exclude"),
            layer.int("lay_zmask"),
        )
    });
    for object in objects {
        let mut visible = false;
        let mut direct = false;
        let mut holdout = false;
        for &base_lay in bases.get(&object.old).map(Vec::as_slice).unwrap_or(&[]) {
            let mut bits = base_lay & scene_lay & !layer_exclude & ((1i64 << 20) - 1);
            while bits != 0 {
                let bit = bits.isolate_lowest_one();
                bits &= bits - 1;
                visible = true;
                direct |= layer_lay & bit != 0;
                holdout |= layer_mask & bit != 0;
            }
        }
        let excluded = !visible;
        if file.evaluation() == ba_data_abi::blend::scene::InstanceMode::Viewport {
            object.visibility.hide_render = excluded || object.hide_viewport;
            object.visible = !object.visibility.hide_render;
            continue;
        }
        if excluded {
            object.visibility.hide_render = true;
            object.visible = false;
        } else if !direct {
            object.visibility.hide_camera = true;
        }
        if holdout {
            object.visibility.holdout = true;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::{
        Block, Compression, Dna, Header,
        scene::Object,
        writer::{MeshObject, Scene as WriterScene},
    };
    use std::collections::HashMap;

    fn field_offset(dna: &Dna, ty: &str, path: &str) -> usize {
        let parts: Vec<_> = path.split('.').collect();
        let mut index = dna.find(ty).unwrap();
        let mut offset = 0;
        for (i, part) in parts.iter().enumerate() {
            let field = dna.field(index, part).unwrap();
            offset += field.offset;
            if i + 1 < parts.len() {
                index = dna.find(dna.type_name(field.ty)).unwrap();
            }
        }
        offset
    }

    fn field_size(dna: &Dna, ty: &str, path: &str) -> usize {
        let parts: Vec<_> = path.split('.').collect();
        let mut index = dna.find(ty).unwrap();
        for (i, part) in parts.iter().enumerate() {
            let field = dna.field(index, part).unwrap();
            if i + 1 == parts.len() {
                return field.size;
            }
            index = dna.find(dna.type_name(field.ty)).unwrap();
        }
        0
    }

    fn put_int(bytes: &mut [u8], offset: usize, size: usize, value: i64) {
        let raw = value.to_le_bytes();
        bytes[offset..offset + size].copy_from_slice(&raw[..size]);
    }

    fn put_ptr(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn emit(out: &mut Vec<u8>, header: Header, old: u64, sdna: usize, payload: Vec<u8>) {
        let block = Block {
            code: *b"DATA",
            old,
            sdna,
            count: 1,
            len: payload.len(),
            start: 0,
        };
        out.extend(block.encode(header).unwrap());
        out.extend(payload);
    }

    fn nested_visibility_fixture() -> Vec<u8> {
        let names = [
            "Visible",
            "AuthorHidden",
            "ViewportHidden",
            "Excluded",
            "ExcludedDescendant",
            "RenderHidden",
            "RenderHiddenDescendant",
            "Multi",
            "Shared",
            "LayerHidden",
            "ViewportCollection",
            "Unlinked",
        ];
        let base_bytes = WriterScene {
            meshes: names
                .iter()
                .map(|name| MeshObject {
                    name: (*name).into(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap();
        let base = Blend::parse(&base_bytes).unwrap();
        let dna = base.dna();
        let header = base.header();
        let mut raw = base_bytes.clone();
        let obj_old: HashMap<String, u64> =
            base.objects().map(|o| (o.name.clone(), o.old)).collect();
        let template = |name: &str| {
            *base
                .blocks()
                .iter()
                .find(|b| dna.structure(b.sdna).is_some_and(|s| s.name == name))
                .unwrap()
        };
        let master = template("Collection");
        let root_lc = template("LayerCollection");

        // Collections: (flag, direct object members).
        let collections: Vec<(i64, Vec<&str>)> = vec![
            (
                0,
                vec!["Visible", "Multi", "AuthorHidden", "ViewportHidden"],
            ),
            (0, vec!["Excluded"]),
            (0, vec!["ExcludedDescendant"]),
            (1 << 3, vec!["RenderHidden", "Multi"]),
            (0, vec!["RenderHiddenDescendant"]),
            (0, vec!["Shared"]),
            (1 << 3, vec![]),
            (0, vec![]),
            (0, vec!["LayerHidden"]),
            (1 << 0, vec!["ViewportCollection"]),
        ];
        // LayerCollection tree nodes: (collection index, flag, children).
        let nodes: Vec<(usize, i64, Vec<usize>)> = vec![
            (0, 0, vec![1, 3, 5, 7, 8, 9]),
            (1, 1 << 4, vec![2]),
            (2, 0, vec![]),
            (3, 0, vec![4]),
            (4, 0, vec![]),
            (6, 0, vec![6]),
            (5, 0, vec![]),
            (7, 0, vec![10]),
            (8, 1 << 7, vec![]),
            (9, 0, vec![]),
            (5, 0, vec![]),
        ];

        let mut next_old = 0x6000_0000u64;
        let mut allocate = || {
            let old = next_old;
            next_old += 0x100;
            old
        };
        let collection_olds: Vec<u64> = collections.iter().map(|_| allocate()).collect();
        let node_olds: Vec<u64> = nodes.iter().map(|_| allocate()).collect();
        let membership_lists: Vec<Vec<u64>> = collections
            .iter()
            .map(|(_, members)| members.iter().map(|_| allocate()).collect())
            .collect();
        let mut appended = Vec::new();

        let collection_size = dna.structure(dna.find("Collection").unwrap()).unwrap().size;
        let member_size = dna
            .structure(dna.find("CollectionObject").unwrap())
            .unwrap()
            .size;
        let node_size = dna
            .structure(dna.find("LayerCollection").unwrap())
            .unwrap()
            .size;
        let collection_flag = field_offset(dna, "Collection", "flag");
        let collection_flag_size = field_size(dna, "Collection", "flag");
        let member_next = field_offset(dna, "CollectionObject", "next");
        let member_prev = field_offset(dna, "CollectionObject", "prev");
        let member_ob = field_offset(dna, "CollectionObject", "ob");
        let node_flag = field_offset(dna, "LayerCollection", "flag");
        let node_flag_size = field_size(dna, "LayerCollection", "flag");

        for (index, (flag, members)) in collections.iter().enumerate() {
            let mut payload = vec![0u8; collection_size];
            put_int(&mut payload, collection_flag, collection_flag_size, *flag);
            let links = &membership_lists[index];
            put_ptr(
                &mut payload,
                field_offset(dna, "Collection", "gobject.first"),
                links.first().copied().unwrap_or(0),
            );
            put_ptr(
                &mut payload,
                field_offset(dna, "Collection", "gobject.last"),
                links.last().copied().unwrap_or(0),
            );
            emit(
                &mut appended,
                header,
                collection_olds[index],
                dna.find("Collection").unwrap(),
                payload,
            );
            for (member_index, &member_old) in links.iter().enumerate() {
                let mut member = vec![0u8; member_size];
                put_ptr(
                    &mut member,
                    member_next,
                    links.get(member_index + 1).copied().unwrap_or(0),
                );
                put_ptr(
                    &mut member,
                    member_prev,
                    links
                        .get(member_index.wrapping_sub(1))
                        .copied()
                        .unwrap_or(0),
                );
                put_ptr(&mut member, member_ob, obj_old[members[member_index]]);
                emit(
                    &mut appended,
                    header,
                    member_old,
                    dna.find("CollectionObject").unwrap(),
                    member,
                );
            }
        }

        let mut links = vec![(0u64, 0u64); nodes.len()];
        for (_, _, children) in &nodes {
            for (i, &child) in children.iter().enumerate() {
                links[child] = (
                    children.get(i + 1).map(|&j| node_olds[j]).unwrap_or(0),
                    i.checked_sub(1)
                        .map(|j| node_olds[children[j]])
                        .unwrap_or(0),
                );
            }
        }
        for (index, (collection, flag, children)) in nodes.iter().enumerate() {
            let mut payload = vec![0u8; node_size];
            put_ptr(
                &mut payload,
                field_offset(dna, "LayerCollection", "next"),
                links[index].0,
            );
            put_ptr(
                &mut payload,
                field_offset(dna, "LayerCollection", "prev"),
                links[index].1,
            );
            put_ptr(
                &mut payload,
                field_offset(dna, "LayerCollection", "collection"),
                collection_olds[*collection],
            );
            put_int(&mut payload, node_flag, node_flag_size, *flag);
            put_ptr(
                &mut payload,
                field_offset(dna, "LayerCollection", "layer_collections.first"),
                children.first().map(|&j| node_olds[j]).unwrap_or(0),
            );
            put_ptr(
                &mut payload,
                field_offset(dna, "LayerCollection", "layer_collections.last"),
                children.last().map(|&j| node_olds[j]).unwrap_or(0),
            );
            emit(
                &mut appended,
                header,
                node_olds[index],
                dna.find("LayerCollection").unwrap(),
                payload,
            );
        }

        // The root LayerCollection owns the child tree; the master collection
        // itself has no members so exclusions are meaningful.
        let root_children =
            root_lc.start + field_offset(dna, "LayerCollection", "layer_collections.first");
        put_ptr(&mut raw, root_children, node_olds[0]);
        put_ptr(&mut raw, root_children + 8, node_olds[0]);
        let master_gobject = master.start + field_offset(dna, "Collection", "gobject.first");
        put_ptr(&mut raw, master_gobject, 0);
        put_ptr(&mut raw, master_gobject + 8, 0);

        let object_index = dna.find("Object").unwrap();
        let visibility = if dna.field(object_index, "visibility_flag").is_some() {
            "visibility_flag"
        } else {
            "restrictflag"
        };
        let visibility_offset = field_offset(dna, "Object", visibility);
        let visibility_size = field_size(dna, "Object", visibility);
        for (name, bits) in [("AuthorHidden", 1 << 2), ("ViewportHidden", 1 << 0)] {
            let block = base.block(obj_old[name]).unwrap();
            let offset = block.start + visibility_offset;
            let mut current = 0u64;
            for (i, &byte) in raw[offset..offset + visibility_size].iter().enumerate() {
                current |= u64::from(byte) << (i * 8);
            }
            put_int(&mut raw, offset, visibility_size, (current | bits) as i64);
        }

        let insert_at = root_lc.start + root_lc.len;
        raw.splice(insert_at..insert_at, appended);
        raw
    }

    fn is_render_hidden(object: &Object) -> bool {
        object.visibility.hide_render && !object.visible
    }

    #[test]
    fn nested_layer_collections_and_multi_membership_control_render_visibility() {
        let bytes = nested_visibility_fixture();
        let file = Blend::parse(&bytes).unwrap();
        let mut objects: Vec<_> = file.objects().collect();
        apply(&file, &mut objects);
        let by_name = |name: &str| objects.iter().find(|o| o.name == name).unwrap();

        for name in [
            "Visible",
            "Multi",
            "Shared",
            "LayerHidden",
            "ViewportCollection",
            "Unlinked",
        ] {
            let object = by_name(name);
            assert!(
                !object.hide_render && !object.visibility.hide_render,
                "{name} should render"
            );
        }
        for name in [
            "Excluded",
            "ExcludedDescendant",
            "RenderHidden",
            "RenderHiddenDescendant",
        ] {
            assert!(
                is_render_hidden(by_name(name)),
                "{name} should be hidden from render"
            );
        }
        // Authored render hiding is preserved, while viewport-only hiding does
        // not suppress rendering and is left untouched for authoring.
        assert!(is_render_hidden(by_name("AuthorHidden")));
        let viewport_hidden = by_name("ViewportHidden");
        assert!(viewport_hidden.hide_viewport);
        assert!(viewport_hidden.visibility.hide_viewport);
        assert!(!viewport_hidden.hide_render);
        assert!(!viewport_hidden.visibility.hide_render);
    }

    #[test]
    fn ordinary_scene_collection_keeps_objects_visible() {
        let bytes = WriterScene {
            meshes: vec![MeshObject {
                name: "Cube".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap();
        let file = Blend::parse(&bytes).unwrap();
        let mut objects: Vec<_> = file.objects().collect();
        apply(&file, &mut objects);
        for object in &objects {
            assert!(
                !object.hide_render && !object.visibility.hide_render,
                "{} should render",
                object.name
            );
            assert!(object.visible, "{} should remain visible", object.name);
        }
    }
}
