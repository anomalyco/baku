//! `BEV2` version 3 as the C writers pack it and the host reads it.
use ba_ext::eval_v3::{
    ApplyResult, ChannelKind, ChannelValue, EvalDomain, EvalNormals, SimKind, channel_hash,
    decode_apply, decode_eval, decode_library, encode_inputs,
};
use ba_ext::native_v2::NativeExtRegistry;
use std::path::Path;
use std::process::Command;

fn wire(dir: &Path) -> NativeExtRegistry {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib = dir.join(format!(
        "{}wire.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new("cc")
        .args([
            "-std=c11", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-I",
        ])
        .arg(root.join("include"))
        .arg(root.join("testdata/wire_ext.c"))
        .arg("-o")
        .arg(&lib)
        .status()
        .unwrap();
    assert!(status.success());
    let registry = NativeExtRegistry::new();
    unsafe { registry.load_path(&lib, std::ptr::null()) }.unwrap();
    registry
}

#[test]
fn every_field_survives_and_an_older_descriptor_loads() {
    let dir = tempfile::tempdir().unwrap();
    let registry = wire(dir.path());
    let out = decode_eval(&registry.eval("wire.eval", &[], 0., &[]).unwrap()).unwrap();
    assert_eq!((out.eval_ns, &out.export_blob[..]), (42, &b"blob"[..]));
    assert_eq!(out.metrics, [("vertices".to_owned(), 5.)]);
    assert_eq!(
        (out.bones[0].name.as_str(), out.bones[0].parent_idx),
        ("root", -1)
    );

    let mesh = &out.meshes[0];
    assert_eq!((mesh.name.as_str(), mesh.topology_hash), ("Sheet", 7));
    assert!(mesh.collider && !mesh.flat && !mesh.hidden);
    assert_eq!(mesh.materials, ["Outer", ""]);
    assert_eq!((mesh.subdiv_viewport, mesh.subdiv_render), (1, 2));
    assert_eq!(mesh.color_rgba, [1, 2, 3, 4]);
    let topology = mesh.topology.as_ref().unwrap();
    assert_eq!(topology.face_sizes, [4, 3]);
    assert_eq!(topology.corner_verts, [0, 1, 2, 3, 1, 4, 2]);
    assert_eq!(topology.face_slots, [0, 1]);
    assert_eq!(topology.uv_layers[0].0, "Main");
    assert_eq!(topology.uv_layers[0].1[6], [0.25, 1.]);
    assert!(topology.kept.is_none());
    assert!(matches!(&mesh.normals, Some(EvalNormals::Corner(n)) if n.len() == 7));
    let sim = mesh.sim.as_ref().unwrap();
    assert_eq!(
        (sim.kind, sim.self_collide, sim.substeps),
        (SimKind::Cloth, true, 4)
    );
    assert_eq!((sim.pins.as_str(), sim.mass), ("weight", 0.2));

    let curves = &out.curves[0];
    assert_eq!(
        (curves.name.as_str(), curves.material.as_str()),
        ("Fibres", "Fibre")
    );
    assert_eq!(curves.radii.as_deref(), Some(&[0.1, 0., 0.2, 0.1, 0.][..]));
    let topology = curves.topology.as_ref().unwrap();
    assert_eq!(topology.offsets, [0, 2, 5]);
    assert_eq!(topology.surface_uv.as_ref().unwrap()[1], [0.3, 0.4]);
    assert_eq!(curves.attributes[0].domain, EvalDomain::Strand);
    assert_eq!(curves.attributes[0].values, [0.6, 0.9]);
}

#[test]
fn a_mask_drops_a_face_and_everything_on_its_corners() {
    let dir = tempfile::tempdir().unwrap();
    let registry = wire(dir.path());
    let out = decode_eval(&registry.eval("wire.eval", &[], 1., &[]).unwrap()).unwrap();
    let mesh = &out.meshes[0];
    let topology = mesh.topology.as_ref().unwrap();
    assert_eq!(topology.face_sizes, [3]);
    assert_eq!(topology.corner_verts, [1, 4, 2]);
    assert_eq!(topology.face_slots, [1]);
    assert_eq!(topology.uv_layers[0].1, [[0.5, 0.], [0.5, 1.], [0.25, 1.]]);
    assert_eq!(
        mesh.normals,
        Some(EvalNormals::Corner(vec![
            [0., 1., 0.],
            [0., 1., 0.],
            [1., 0., 0.]
        ]))
    );
    assert_eq!(mesh.attributes[0].values.len(), 5);
    assert_eq!(mesh.attributes[1].values[..4], [0.1, 0.2, 0.3, 1.]);
    assert_eq!(mesh.attributes[2].values, [11.]);
}

#[test]
fn a_resident_topology_is_not_sent_again() {
    let dir = tempfile::tempdir().unwrap();
    let registry = wire(dir.path());
    let channel = ChannelValue {
        name_hash: channel_hash("turn"),
        kind: ChannelKind::Quat,
        v: [0., 0., 0., 1.],
        id: 0,
        previous_id: u32::MAX,
    };
    for (resident, sent) in [(&[][..], true), (&[3, 7][..], false)] {
        let inputs = encode_inputs(1.5, 24., &[channel], resident);
        let out = decode_eval(&registry.eval("wire.eval", &[], 0., &inputs).unwrap()).unwrap();
        assert_eq!(out.meshes[0].topology.is_some(), sent);
        assert_eq!(out.meshes[0].positions.len(), 5);
    }
}

#[test]
fn damaged_output_is_an_error_at_every_length() {
    let dir = tempfile::tempdir().unwrap();
    let registry = wire(dir.path());
    let good = registry.eval("wire.eval", &[], 1., &[]).unwrap();
    for end in 0..good.len() {
        assert!(decode_eval(&good[..end]).is_err(), "accepted {end} bytes");
    }
    // No single corrupted word may panic or allocate from a made-up count.
    for at in (0..good.len() - 4).step_by(4) {
        let mut bad = good.clone();
        bad[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let _ = decode_eval(&bad);
    }
    let mut trailing = good;
    trailing.extend([0; 4]);
    assert!(decode_eval(&trailing).is_err());
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u32).to_le_bytes());
    out.extend(s.as_bytes());
    out.resize(out.len().next_multiple_of(4), 0);
}

fn record(out: &mut Vec<u8>, body: &[u8]) {
    out.extend((body.len() as u32 + 4).to_le_bytes());
    out.extend(body);
}

#[test]
fn listings_and_apply_results_decode() {
    let item = |id: &str, pixels: usize| {
        let mut body = Vec::new();
        text(&mut body, id);
        text(&mut body, "Label");
        text(&mut body, "Shapes");
        body.extend(2u32.to_le_bytes());
        text(&mut body, "soft");
        text(&mut body, "round");
        for v in [2u32, 1, 2, pixels as u32] {
            body.extend(v.to_le_bytes());
        }
        body.extend(vec![9; pixels]);
        body
    };
    let listing = |items: &[Vec<u8>]| {
        let mut out = b"BLB1".to_vec();
        out.extend([1, 0, 0, 0]);
        out.extend((items.len() as u32).to_le_bytes());
        items.iter().for_each(|i| record(&mut out, i));
        out
    };
    let items = decode_library(&listing(&[item("a", 8), item("b", 8)])).unwrap();
    assert_eq!(
        (items[1].id.as_str(), items[1].category.as_str()),
        ("b", "Shapes")
    );
    assert_eq!(items[0].tags, ["soft", "round"]);
    assert_eq!((items[0].thumb_size, items[0].thumb.len()), ([1, 2], 8));
    assert!(decode_library(&listing(&[item("a", 8), item("a", 8)])).is_err());
    assert!(decode_library(&listing(&[item("a", 4)])).is_err());

    let mut apply = b"BLA1".to_vec();
    apply.extend([1, 0, 1, 0]);
    apply.extend(3u32.to_le_bytes());
    apply.extend(1u32.to_le_bytes());
    apply.extend([7, 8, 9, 0]);
    let mut channel = Vec::new();
    text(&mut channel, "motion");
    channel.extend(4u32.to_le_bytes());
    for v in [0f32, 1., 0.25, 0.] {
        channel.extend(v.to_le_bytes());
    }
    channel.extend(12u32.to_le_bytes());
    record(&mut apply, &channel);
    let ApplyResult { state, channels } = decode_apply(&apply).unwrap();
    assert_eq!(state.as_deref(), Some(&[7, 8, 9][..]));
    assert_eq!((channels[0].kind, channels[0].id), (ChannelKind::Clip, 12));
}
