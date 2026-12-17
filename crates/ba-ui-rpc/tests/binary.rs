use ba_ui_rpc::binary::*;

fn decode(b: &[u8]) -> std::io::Result<Frame> {
    Frame::read(&mut { b }, 0x1020304)
}
#[test]
fn golden_frames() {
    let id = 0x1020304;
    let req = Call::SetFrame {
        session: "s".into(),
        frame: -2,
    }
    .request(id, None, None)
    .unwrap();
    assert_eq!(
        req,
        b"BKU1\x05\0\0\0\x04\x03\x02\x01\x09\0\0\0\x01\0\0\0s\xfe\xff\xff\xff"
    );
    let hb = Response::Heartbeat {}.prefix(id, 0).unwrap();
    assert_eq!(hb, b"\x81\0\0\0\x04\x03\x02\x01\0\0\0\0");
    for i in 0..hb.len() {
        assert!(decode(&hb[..i]).is_err());
    }
    for i in 4..req.len() {
        assert!(Request::read(&mut &req[4..i], 100).is_err());
    }
    for i in 0..12 {
        let mut bad = hb.clone();
        bad[i] ^= 0xff;
        assert!(decode(&bad).is_err());
    }
    for (prefix, expected) in [
        (&b"BKU1"[..], Preface::Binary),
        (&b"BAKU\x01"[..], Preface::Binary),
        (&b"\0\0\x01\0"[..], Preface::Legacy([0, 0, 1, 0])),
    ] {
        assert_eq!(detect(&mut { prefix }).unwrap(), expected);
    }
    assert!(detect(&mut &b"BAKU\x02"[..]).is_err());
}
#[test]
fn closed_values() {
    let frame = |v: &[u8]| {
        let mut b = vec![0x89, 0, 0, 0, 4, 3, 2, 1];
        b.extend((9 + v.len() as u32).to_le_bytes());
        b.extend([1, 0, 0, 0, 0, 0, 0, 0, 0]);
        b.extend(v);
        decode(&b)
    };
    for bad in [
        &b"\0\0"[..], // trailing
        &[1, 2],
        &[8],
        &[4, 1, 0, 0, 0, 0xff],
        &[5, 0xff, 0xff, 0xff, 0xff],
        &[6, 0, 0, 1, 1],
        &[7, 2, 0, 0, 0, 1, 0, 0, 0, b'x', 0, 1, 0, 0, 0, b'x', 0],
        &[3, 0, 0, 0, 0, 0, 0, 0xf0, 0x7f],
    ] {
        assert!(frame(bad).is_err());
    }
    let mut nested = [6, 1, 0, 0, 0].repeat(MAX_DEPTH - 1);
    nested.push(0);
    assert!(frame(&nested).is_ok());
    nested.splice(0..0, [6, 1, 0, 0, 0]);
    assert!(frame(&nested).is_err());
    let mut large = vec![6];
    large.extend(65537u32.to_le_bytes());
    large.resize(65537 + 5, 0);
    assert!(frame(&large).is_err());
}
#[test]
fn length_and_index_checks() {
    let mut b = Response::Preview { mime: 0 }.prefix(0x1020304, 3).unwrap();
    b.extend([1, 2]);
    assert!(decode(&b).is_err());
    b.push(3);
    assert_eq!(decode(&b).unwrap().buffers[0], [1, 2, 3]);
    b[8..12].copy_from_slice(&((MAX_FRAME_BYTES + 1) as u32).to_le_bytes());
    assert!(decode(&b).is_err());

    let mut b = Response::Lint {
        errors: 1,
        warnings: 0,
        strings: vec!["x".into()],
        findings: vec![Finding {
            severity: 0,
            code: 0,
            message: 0,
            triangle: -1,
            objects: vec![0],
        }],
    }
    .prefix(0x1020304, 0)
    .unwrap();
    assert!(decode(&b).is_ok());
    *b.last_mut().unwrap() = 1;
    assert!(decode(&b).is_err());

    let pack = Pack {
        revision: 0,
        start: 1,
        end: 1,
        fps: 24.,
        frames: 1,
        strings: vec![],
        objects: vec![],
        cameras: vec![],
        rigs: vec![],
        skins: vec![],
        include_skin: false,
    };
    let mut b = Response::PlaybackPack { pack }
        .prefix(0x1020304, 0)
        .unwrap();
    assert!(b.len().is_multiple_of(4));
    assert_eq!(decode(&b).unwrap().buffers, vec![Vec::<u8>::new()]);
    *b.last_mut().unwrap() = 1; // padding
    assert!(decode(&b).is_err());
}

#[test]
fn edit_chooser_and_conditional_golden_frames() {
    let id = 0x01020304;
    let chooser = Call::EditListProjects {}
        .request(id, None, Some("desk"))
        .unwrap();
    assert_eq!(
        chooser,
        b"BKU1\x21\x02\0\0\x04\x03\x02\x01\x08\0\0\0\x04\0\0\0desk"
    );
    let no_change = Response::EditSnapshot { snapshot: None }
        .prefix(id, 0)
        .unwrap();
    assert_eq!(no_change, b"\xa2\0\0\0\x04\x03\x02\x01\x01\0\0\0\0");
    let pixels = Frame {
        response: Response::EditFrame {
            width: 1,
            height: 1,
            format: 0,
            source_frame: -2,
            slot: 1,
            generation: 7,
            byte_len: 3,
        },
        meshes: vec![],
        buffers: vec![vec![1, 2, 3]],
    };
    let mut wire = vec![];
    pixels.write(&mut wire, id).unwrap();
    assert_eq!(wire,b"\xa3\0\0\0\x04\x03\x02\x01\x1d\0\0\0\x01\0\0\0\x01\0\0\0\0\xfe\xff\xff\xff\x01\x07\0\0\0\0\0\0\0\x03\0\0\0\x01\x02\x03");
    assert_eq!(decode(&wire).unwrap(), pixels);
}
