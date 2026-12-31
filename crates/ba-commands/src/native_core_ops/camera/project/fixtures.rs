//! Scenes the engine cannot author, patched into a document's bytes.

use ba_data_abi::blend::{Blend, Block, Dna};
use ba_core::dom::{Handle, NativeEngine};

fn field(dna: &Dna, ty: &str, path: &str) -> (usize, usize) {
    let mut index = dna.find(ty).unwrap_or_else(|| panic!("no struct {ty}"));
    let (mut offset, mut size) = (0, 0);
    for part in path.split('.') {
        let field = dna
            .field(index, part)
            .unwrap_or_else(|| panic!("no field {ty}.{path}"));
        offset += field.offset;
        size = field.size;
        index = dna.find(dna.type_name(field.ty)).unwrap_or(index);
    }
    (offset, size)
}

fn put(bytes: &mut [u8], at: usize, size: usize, value: u64) {
    bytes[at..at + size].copy_from_slice(&value.to_le_bytes()[..size]);
}

/// The document with `markers` (frame, name, bound camera object) as the scene's timeline
/// markers, in that list order.
pub(crate) fn with_markers(
    engine: &NativeEngine,
    markers: &[(i32, &str, Option<&str>)],
) -> NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let base = Blend::parse(&raw).expect("document");
    let (dna, header) = (base.dna(), base.header());
    let pointer = header.pointer_size;
    let scene = base.ids("SC").next().expect("scene");
    let scene_block = *base.block(scene.old()).expect("scene block");
    let sdna = dna.find("TimeMarker").expect("TimeMarker");
    let size = dna.structure(sdna).expect("TimeMarker layout").size;
    // Addresses past every block's, so that markers already there are not met again.
    let free = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x1000;
    let old = |i: usize| free + 0x100 * i as u64;
    let link = |i: Option<usize>| i.filter(|i| *i < markers.len()).map_or(0, old);
    let mut appended = Vec::new();
    for (i, (frame, name, camera)) in markers.iter().enumerate() {
        let mut payload = vec![0u8; size];
        put(
            &mut payload,
            field(dna, "TimeMarker", "next").0,
            pointer,
            link(Some(i + 1)),
        );
        put(
            &mut payload,
            field(dna, "TimeMarker", "prev").0,
            pointer,
            link(i.checked_sub(1)),
        );
        let (at, width) = field(dna, "TimeMarker", "frame");
        put(&mut payload, at, width, i64::from(*frame) as u64);
        let (at, width) = field(dna, "TimeMarker", "name");
        payload[at..at + name.len().min(width - 1)]
            .copy_from_slice(&name.as_bytes()[..name.len().min(width - 1)]);
        let bound = camera.map_or(0, |camera| {
            base.objects()
                .find(|o| o.name == camera)
                .unwrap_or_else(|| panic!("no object {camera}"))
                .old
        });
        put(
            &mut payload,
            field(dna, "TimeMarker", "camera").0,
            pointer,
            bound,
        );
        let block = Block {
            code: *b"DATA",
            old: old(i),
            sdna,
            count: 1,
            len: size,
            start: 0,
        };
        appended.extend(block.encode(header).expect("block header"));
        appended.extend(payload);
    }
    let first = scene_block.start + field(dna, "Scene", "markers.first").0;
    put(&mut raw, first, pointer, link(Some(0)));
    put(
        &mut raw,
        first + pointer,
        pointer,
        link(markers.len().checked_sub(1)),
    );
    let at = scene_block.start + scene_block.len;
    raw.splice(at..at, appended);
    NativeEngine::from_bytes(&raw).expect("patched document")
}

/// The document with integer `path` of the object named `object` set to `value`.
pub(crate) fn with_object_int(
    engine: &NativeEngine,
    object: &str,
    path: &str,
    value: i64,
) -> NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let base = Blend::parse(&raw).expect("document");
    let found = base
        .objects()
        .find(|o| o.name == object)
        .unwrap_or_else(|| panic!("no object {object}"));
    let block = *base.block(found.old).expect("object block");
    let (at, size) = field(base.dna(), "Object", path);
    put(&mut raw, block.start + at, size, value as u64);
    NativeEngine::from_bytes(&raw).expect("patched document")
}

/// Unlinks the Surface of `material`'s output and links its Volume: what the material
/// covers is haze.
pub(crate) fn volume_only_material(engine: &mut NativeEngine, material: Handle) {
    let tree = engine.node_tree(material).unwrap().unwrap();
    for link in engine.links(tree).unwrap() {
        engine.remove_link(tree, link).unwrap();
    }
    let is_output = |engine: &NativeEngine, node: Handle| {
        engine.value(node).unwrap().string("idname") == "ShaderNodeOutputMaterial"
    };
    let nodes = engine.nodes(tree).unwrap();
    let output = *nodes.iter().find(|node| is_output(engine, **node)).unwrap();
    let shader = *nodes
        .iter()
        .find(|node| !is_output(engine, **node))
        .unwrap();
    let from = engine.outputs(shader).unwrap()[0];
    let to = engine
        .inputs(output)
        .unwrap()
        .into_iter()
        .find(|socket| engine.value(*socket).unwrap().string("identifier") == "Volume")
        .unwrap();
    engine.create_link(tree, shader, from, output, to).unwrap();
}

/// The document with the floats at `path` of the datablock named `name` (of the two-letter
/// ID `code`) set to `values`, whatever a property would accept.
pub(crate) fn with_id_floats(
    engine: &NativeEngine,
    code: &str,
    name: &str,
    path: &str,
    values: &[f32],
) -> NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let base = Blend::parse(&raw).expect("document");
    let id = base
        .ids(code)
        .find(|id| id.id_name() == name)
        .unwrap_or_else(|| panic!("no {code} {name}"));
    let block = *base.block(id.old()).expect("datablock");
    let (at, size) = field(base.dna(), id.ty(), path);
    assert!(4 * values.len() <= size, "{path} holds {size} bytes");
    for (i, value) in values.iter().enumerate() {
        let start = block.start + at + 4 * i;
        raw[start..start + 4].copy_from_slice(&value.to_le_bytes());
    }
    NativeEngine::from_bytes(&raw).expect("patched document")
}

/// The document with every stored float equal to `from` replaced by `to`: a way to a mesh
/// coordinate the engine would not take.
pub(crate) fn with_float_replaced(engine: &NativeEngine, from: f32, to: f32) -> NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let (needle, value) = (from.to_le_bytes(), to.to_le_bytes());
    let found: Vec<usize> = raw
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == needle)
        .map(|(at, _)| at)
        .collect();
    assert!(!found.is_empty(), "{from} is not stored");
    for at in found {
        raw[at..at + 4].copy_from_slice(&value);
    }
    NativeEngine::from_bytes(&raw).expect("patched document")
}

/// The document with the object `from` renamed `to`, which must not be the longer name. A
/// file can hold several objects of one name; the engine itself never writes one.
pub(crate) fn with_object_renamed(engine: &NativeEngine, from: &str, to: &str) -> NativeEngine {
    assert!(to.len() <= from.len());
    let mut raw = engine.document().as_bytes().to_vec();
    let old = format!("OB{from}\0").into_bytes();
    let mut new = format!("OB{to}").into_bytes();
    new.resize(old.len(), 0);
    let at: Vec<usize> = raw
        .windows(old.len())
        .enumerate()
        .filter(|(_, window)| *window == old.as_slice())
        .map(|(at, _)| at)
        .collect();
    assert_eq!(at.len(), 1, "{from} is named in {} places", at.len());
    raw[at[0]..at[0] + old.len()].copy_from_slice(&new);
    NativeEngine::from_bytes(&raw).expect("renamed document")
}
