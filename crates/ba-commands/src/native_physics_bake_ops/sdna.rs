//! Regression checks for command-side SDNA field edits.
use super::testing;
use ba_core::dom::Kind;

#[test]
fn patches_change_only_their_bytes_and_keep_the_document_path() {
    let mut engine = testing::factory();
    let before = engine.document().as_bytes().to_vec();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let modifier = engine.create_modifier(cube, "MESH_CACHE", "Cache").unwrap();
    let grown = engine.document().as_bytes().to_vec();
    assert_ne!(before, grown);
    let mut patches = engine.field_edits();
    let value = engine.value(modifier).unwrap();
    patches
        .text(value.field("filepath").unwrap(), "//cache/cube.pc2")
        .unwrap();
    patches.int(value.field("type").unwrap(), 2).unwrap();
    assert!(patches.int(value.field("type").unwrap(), 4096).is_err());
    assert!(patches.int(value.field("type").unwrap(), -129).is_err());
    // A byte field reads back unsigned; both readings of 0xff are accepted.
    patches.int(value.field("flip_axis").unwrap(), 255).unwrap();
    patches.int(value.field("flip_axis").unwrap(), -1).unwrap();
    patches.int(value.field("flip_axis").unwrap(), 0).unwrap();
    assert!(
        patches
            .text(value.field("filepath").unwrap(), &"x".repeat(2048))
            .is_err()
    );
    engine.apply_fields(patches).unwrap();
    assert_eq!(engine.file_path(), "");
    let after = engine.document().as_bytes();
    assert_eq!(after.len(), grown.len());
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let modifier = engine.find_modifier(cube, "Cache").unwrap();
    let value = engine.value(modifier).unwrap();
    assert_eq!(value.string("filepath"), "//cache/cube.pc2");
    assert_eq!(value.int("type"), 2);
    let changed = after.iter().zip(&grown).filter(|(a, b)| a != b).count();
    assert!(changed > 0 && changed <= 16 + 1, "{changed}");
}

#[test]
fn a_stale_patch_set_is_refused() {
    let mut engine = testing::factory();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let modifier = engine.create_modifier(cube, "MESH_CACHE", "Cache").unwrap();
    let mut patches = engine.field_edits();
    patches
        .int(engine.value(modifier).unwrap().field("type").unwrap(), 2)
        .unwrap();
    engine.set_vec(cube, "location", &[1.0, 2.0, 3.0]).unwrap();
    assert!(engine.apply_fields(patches).is_err());
}
