//! BKU1 edit codec properties and in-process models. No daemon, GPU or movie build.
use ba_edit::Project;
use ba_remote_edit::{Cache, Key, Registry, Slots};
use ba_ui_rpc::binary::*;
use image::{Rgb, RgbImage};
use serde_json::json;
use std::{fs, path::Path, sync::Arc};
use tear_pbt::prelude::*;
use tokio::runtime::Runtime;

fn card(revision: u64, poster: Vec<u8>) -> EditCard {
    EditCard {
        project_id: format!("{revision:032x}"),
        display_name: "Cut 🎬".into(),
        host_label: "host".into(),
        revision,
        fps_num: 24000,
        fps_den: 1001,
        total_frames: 2,
        shot_count: 1,
        upgraded_count: 0,
        editable: revision & 1 != 0,
        last_modified_unix: revision.rotate_left(8),
        poster,
    }
}

fn frame_header(width: u32, height: u32, format: u8, byte_len: u32, generation: u64) -> Response {
    Response::EditFrame {
        width,
        height,
        format,
        byte_len,
        generation,
        slot: generation as u8 & 1,
        source_frame: generation as i32,
    }
}

/// P-REMOTE-WIRE: independently check opcodes, routing, control classification,
/// typed values and exact stream boundaries, including the raw frame suffix.
#[tear_pbt::test(profile = "pr")]
fn edit_messages() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 16..=96), |_, b| {
        let id = u32::from_le_bytes(b[..4].try_into().unwrap());
        let rev = u64::from_le_bytes(b[4..12].try_into().unwrap());
        let generation = rev.max(1);
        let card = card(rev, b.clone());
        let project = || card.project_id.clone();
        let shot = || format!("光{}", b[12]);
        let take = || format!("take-{}", b[13]);
        let format = b[14] % 4;
        let slot = generation as u8 & 1;
        let start = -i32::from(b[15]);
        let job = EditJob {
            id: generation,
            revision: rev,
            state: b[13] % 4,
            progress: u32::from(b[14]),
            error: String::new(),
            hash: format!("{rev:064x}"),
        };
        let view = EditView {
            revision: rev,
            label: card.display_name.clone(),
            timeline: "main".into(),
            editable: card.editable,
            fps_num: card.fps_num,
            fps_den: card.fps_den,
            total_frames: 2,
            width: 32,
            height: 16,
            clips: vec![EditClip {
                id: "c".into(),
                shot: shot(),
                start: 0,
                end: 2,
                source_in: start,
                ramp: vec![
                    EditKnot {
                        record: 0,
                        source: start,
                    },
                    EditKnot {
                        record: 2,
                        source: start + 2,
                    },
                ],
            }],
            shots: vec![EditShot {
                id: shot(),
                pick: take(),
                retake: b[13] & 1 != 0,
                takes: vec![EditTake {
                    id: take(),
                    start,
                    end: start + 2,
                    registered: true,
                    camera: "A".into(),
                    lens: 1.0 + f32::from(b[14]),
                    objects: vec![shot(), take()],
                    ranges: vec![EditRange {
                        start,
                        end: start + 2,
                    }],
                }],
            }],
            stems: vec![EditStem {
                id: "music".into(),
                start: rev as i64,
                duration: 4004,
                gain: f32::from(b[12]) / 255.,
                peaks: b.clone(),
            }],
            job: job.clone(),
        };
        let peer = (id & 1 != 0).then_some("peer");
        let check = |tag: u8, call: Call, response: Response, buffers: Vec<Vec<u8>>| {
            assert!(call.is_edit() && call.session().is_none());
            assert_eq!(call.requires_control(), matches!(tag, 0x24 | 0x25));
            assert_eq!(
                call.edit_project(),
                ((0x22..=0x26).contains(&tag)).then_some(card.project_id.as_str())
            );
            let wire = call.request(id, None, peer).unwrap();
            assert_eq!(wire[4], tag);
            let mut input = wire.as_slice();
            assert_eq!(detect(&mut input).unwrap(), Preface::Binary);
            let request = Request::read(&mut input, 4096).unwrap();
            assert_eq!((request.id, request.peer.as_deref()), (id, peer));
            assert_eq!(request.call, call);
            assert!(input.is_empty());
            let cut = 4 + id as usize % (wire.len() - 4);
            assert!(Request::read(&mut &wire[4..cut], 4096).is_err());

            let frame = Frame {
                response,
                meshes: vec![],
                buffers,
            };
            let mut wire = vec![];
            frame.write(&mut wire, id).unwrap();
            assert_eq!(wire[0], tag | 0x80);
            let mut input = wire.as_slice();
            let meta = Metadata::read(&mut input, id).unwrap();
            assert_eq!(input, frame.buffers.first().map_or(&[][..], Vec::as_slice));
            let mut relayed = vec![];
            meta.relay(!id, &mut input, &mut relayed).unwrap();
            assert!(input.is_empty());
            assert_eq!(Frame::read(&mut relayed.as_slice(), !id).unwrap(), frame);
            assert!(Frame::read(&mut wire.as_slice(), !id).is_err());
            let cut = rev as usize % wire.len();
            assert!(Frame::read(&mut &wire[..cut], id).is_err());
        };
        check(
            0x20,
            Call::EditPeers {},
            Response::EditPeers {
                peers: vec![shot()],
            },
            vec![],
        );
        check(
            0x27,
            Call::EditPeerNames {},
            Response::EditPeerNames {
                names: vec![EditPeer {
                    peer: shot(),
                    name: take(),
                }],
            },
            vec![],
        );
        check(
            0x21,
            Call::EditListProjects {},
            Response::EditListProjects {
                projects: vec![card.clone()],
            },
            vec![],
        );
        for snapshot in [Some(view), None] {
            check(
                0x22,
                Call::EditSnapshot {
                    project_id: project(),
                    since_rev: snapshot.is_none().then_some(rev),
                },
                Response::EditSnapshot { snapshot },
                vec![],
            );
        }
        let payload = match format {
            0 => b[..12].to_vec(),
            1 => b[..16].to_vec(),
            _ => b.clone(),
        };
        check(
            0x23,
            Call::EditFrame {
                project_id: project(),
                shot: shot(),
                take: take(),
                source_frame: generation as i32,
                max_width: 2,
                max_height: 2,
                format,
                slot,
                generation,
                prefetch: b[12] & 1 != 0,
                client_id: rev,
            },
            frame_header(2, 2, format, payload.len() as u32, generation),
            vec![payload],
        );
        for op in [
            EditOp::TakePick {
                shot: shot(),
                take: take(),
            },
            EditOp::FlagRetake { shot: shot() },
            EditOp::ClearRetake { shot: shot() },
            EditOp::TakeAdd {
                shot: shot(),
                take: take(),
                from_take: "base".into(),
            },
        ] {
            check(
                0x24,
                Call::EditApply {
                    project_id: project(),
                    expected_rev: rev,
                    client_op_id: format!("op-{id}"),
                    op: op.clone(),
                },
                Response::EditApply {
                    new_rev: rev.saturating_add(1),
                    op,
                },
                vec![],
            );
        }
        check(
            0x25,
            Call::EditBuild {
                project_id: project(),
                expected_rev: rev,
            },
            Response::EditBuild { job: job.clone() },
            vec![],
        );
        check(
            0x26,
            Call::EditBuildStatus {
                project_id: project(),
            },
            Response::EditBuildStatus { job },
            vec![],
        );
    })
    .seed(0x424b_5520)
    .property_id("P-REMOTE-WIRE")
    .title("BKU1 edit messages survive typed relay; partial streams fail")
    .check();
}

/// P-REMOTE-LIMITS: exercise the decoder separately from encoder validation.
/// Large dimensions need only the prefix; never allocate a large frame here.
#[tear_pbt::test(profile = "pr")]
fn metadata_limits() {
    property(r#gen::u32_range(1..=256), |_, extra| {
        let apply = |name: String| {
            Call::EditApply {
                project_id: format!("{extra:032x}"),
                expected_rev: 0,
                client_op_id: "one".into(),
                op: EditOp::FlagRetake { shot: name },
            }
            .request(extra, None, None)
        };
        let name = "光".repeat(85) + "a";
        assert!(apply(name.clone() + &"x".repeat(extra as usize)).is_err());
        let mut wire = apply(name).unwrap();
        // Last field is a 256-byte name preceded by its length and the op tag.
        let op = wire.len() - 256 - 4 - 1;
        wire[op] = 4 + (extra % 252) as u8;
        assert!(Request::read(&mut &wire[4..], 4096).is_err());

        let list = |count, len| {
            Response::EditListProjects {
                projects: (0..count).map(|i| card(i, vec![0; len])).collect(),
            }
            .prefix(extra, 0)
        };
        assert!(list(64, 1).is_ok());
        assert!(list(64 + u64::from(extra), 1).is_err());
        assert!(list(1, 16384 + extra as usize).is_err());
        let mut wire = list(1, 16384).unwrap();
        // Grow the poster and the envelope together, so the only failing
        // condition is the per-card cap, not a truncated/trailing payload.
        let offset = wire.len() - 16384 - 4;
        wire[offset..offset + 4].copy_from_slice(&(16384 + extra).to_le_bytes());
        wire.resize(wire.len() + extra as usize, 0);
        let body = (wire.len() - 12) as u32;
        wire[8..12].copy_from_slice(&body.to_le_bytes());
        assert!(Metadata::read(&mut wire.as_slice(), extra).is_err());

        let prefix = |w, h, f, n| frame_header(w, h, f, n, 1).prefix(extra, n as usize);
        assert!(prefix(8192, 2048, 1, 64 << 20).is_ok());
        assert!(prefix(8192 + extra, 1, 2, 1).is_err());
        assert!(prefix(4096, 4096 + extra, 3, 1).is_err());
        assert!(prefix(1, 1, 2, (64 << 20) + extra).is_err());
        assert!(prefix(extra, 1, 0, 3 * extra + 1).is_err());
        let mut wire = prefix(extra, 1, 1, 4 * extra).unwrap();
        let end = wire.len();
        wire[end - 4..].copy_from_slice(&(4 * extra - 1).to_le_bytes());
        assert!(Metadata::read(&mut wire.as_slice(), extra).is_err());
    })
    .seed(0x424b_5521)
    .property_id("P-REMOTE-LIMITS")
    .title("Edit operation tags, names, card and frame budgets are enforced")
    .check();
}

/// M-REMOTE-SLOTS: after every attempt check old and new generations, even
/// on the other connection. No sleeps or scheduling assumptions.
#[tear_pbt::test(profile = "pr")]
fn preemption() {
    let step = r#gen::tuple((
        r#gen::usize_range(0..=1),
        r#gen::u8_range(0..=2),
        r#gen::u8_range(0..=16),
    ));
    property(r#gen::vec(step, 8..=64), |_, steps| {
        let connections = [Slots::default(), Slots::default()];
        let mut latest = [[0u64; 2]; 2];
        for (client, slot, n) in steps {
            let generation = if n == 16 { u64::MAX } else { u64::from(n) };
            let before = latest;
            let accepted = if let Some(high) = latest[client].get_mut(slot as usize)
                && generation > *high
            {
                *high = generation;
                true
            } else {
                false
            };
            assert_eq!(connections[client].accept(slot, generation), accepted);
            assert!(!connections[client].current(2, generation));
            for c in 0..2 {
                for s in 0..2 {
                    for g in [0, before[c][s], generation, latest[c][s]] {
                        assert_eq!(
                            connections[c].current(s as u8, g),
                            g != 0 && latest[c][s] == g
                        );
                    }
                }
            }
        }
    })
    .example(vec![
        (0, 0, 2),
        (0, 1, 2),
        (1, 0, 2),
        (0, 0, 3),
        (0, 0, 2),
        (0, 0, 3),
        (0, 0, 16),
        (0, 0, 1),
    ])
    .seed(0x424b_5522)
    .property_id("M-REMOTE-SLOTS")
    .title("Only strictly newer generations supersede one connection slot")
    .check();
}

fn key(i: u8) -> Key {
    Key {
        project_id: format!("{:032x}", i & 1),
        revision: u64::from((i >> 1) & 1),
        path: format!("{}.png", (i >> 2) & 1),
        width: 32 + u32::from((i >> 3) & 1),
        height: 16 + u32::from((i >> 4) & 1),
        format: (i >> 5) & 1,
    }
}

/// M-REMOTE-LRU: a plain list of ids (oldest first), recomputing the byte
/// count rather than modeling the cache's counter or recency index.
#[tear_pbt::test(profile = "pr")]
fn frame_cache() {
    // Roughly one lookup for every two writes (lengths 1..=24).
    let action = r#gen::tuple((r#gen::usize_range(0..=6), r#gen::usize_range(0..=35)))
        .map(|(id, n)| (id, n.saturating_sub(11)));
    let traces = r#gen::tuple((r#gen::usize_range(0..=32), r#gen::vec(action, 8..=64)));
    property(traces, |_, (budget, steps)| {
        let mut cache = Cache::new(budget);
        let mut lru: Vec<(usize, Vec<u8>)> = vec![];
        let size = |lru: &[(usize, Vec<u8>)]| lru.iter().map(|(_, v)| v.len()).sum::<usize>();
        // Each neighbor differs from the first key in exactly one field.
        let keys = [0, 1, 2, 4, 8, 16, 32].map(key);
        for (step, (i, n)) in steps.into_iter().enumerate() {
            let k = &keys[i];
            if n == 0 {
                let expected = lru.iter().position(|(id, _)| *id == i).map(|pos| {
                    let entry = lru.remove(pos);
                    let value = entry.1.clone();
                    lru.push(entry);
                    value
                });
                assert_eq!(cache.get(k).map(|(_, _, v)| v.to_vec()), expected);
            } else {
                let data = vec![step as u8; n];
                cache.insert(k.clone(), (k.width, k.height, data.clone().into()));
                if n <= budget {
                    lru.retain(|(id, _)| *id != i);
                    lru.push((i, data));
                    while size(&lru) > budget {
                        lru.remove(0);
                    }
                }
            }
            assert_eq!(cache.bytes(), size(&lru));
        }
        for (i, k) in keys.iter().enumerate() {
            let expected = lru
                .iter()
                .find(|(id, _)| *id == i)
                .map(|(_, v)| (k.width, k.height, v.clone()));
            assert_eq!(cache.get(k).map(|(w, h, v)| (w, h, v.to_vec())), expected);
        }
    })
    .example((
        8,
        vec![
            (0, 2),
            (1, 2),
            (2, 2),
            (0, 0),
            (3, 5),
            (0, 10),
            (0, 0),
            (1, 0),
            (0, 1),
            (4, 2),
        ],
    ))
    .seed(0x424b_5523)
    .property_id("M-REMOTE-LRU")
    .title("Cache hits, replacement, eviction and oversize skips match an ordered list")
    .check();
}

const TAKES: [&str; 2] = ["a", "b"];

// Each 8x8 block identifies a project, take, source frame and position.
// Constant gray blocks also give a tight per-pixel oracle for lossy JPEG.
fn picture(project: usize, take: usize, source: i32) -> RgbImage {
    let base = 12 + 112 * project as u8 + 56 * take as u8 + 28 * (source + 1) as u8;
    RgbImage::from_fn(32, 16, |x, y| {
        Rgb([base + 3 * (x / 8) as u8 + 12 * (y / 8) as u8; 3])
    })
}

fn fixture(root: &Path, project: usize) -> anyhow::Result<Project> {
    fs::create_dir(root)?;
    let p = Project::open(root)?
        .with_gpu(false)
        .with_store(ba_frames::Store::new(root.join(".test-source")));
    for (i, name) in TAKES.iter().enumerate() {
        let dir = root.join(name);
        fs::create_dir(&dir)?;
        for source in -1..=0 {
            picture(project, i, source).save(ba_frames::path(&dir, source))?;
        }
    }
    let take = |dir: &str| json!({"available":[-1,1],"source":{"kind":"frames","directory":dir}});
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","canvas":[32,16],"rate":[24,1],
        "shots":{"s":{"pick":"a","takes":{"a":take("a"),"b":take("b")}}},
        "clips":[{"id":"c","shot":"s","at":[0,2],"source_in":-1}]
    }))?)?;
    Ok(p)
}

struct Client<'a> {
    runtime: &'a Runtime,
    server: Arc<Registry>,
    slots: Arc<Slots>,
}

impl Client<'_> {
    // Cross the actual wire boundary on each side of the in-process server.
    fn rpc(&self, call: Call, control: bool) -> Frame {
        let wire = call.request(7, None, None).unwrap();
        let req = Request::read(&mut &wire[4..], 4096).unwrap();
        let (response, data) = self.runtime.block_on(self.server.handle(
            req.call,
            self.slots.clone(),
            control,
            Arc::new(|| true),
        ));
        let mut reply = response.prefix(req.id, data.len()).unwrap();
        reply.extend_from_slice(&data);
        Frame::read(&mut reply.as_slice(), req.id).unwrap()
    }

    fn list(&self) -> Vec<EditCard> {
        let Response::EditListProjects { projects } =
            self.rpc(Call::EditListProjects {}, true).response
        else {
            panic!("M-REMOTE-EDIT: project list")
        };
        projects
    }

    fn snapshot(&self, id: &str, since_rev: Option<u64>) -> Option<EditView> {
        let reply = self.rpc(
            Call::EditSnapshot {
                project_id: id.into(),
                since_rev,
            },
            true,
        );
        let Response::EditSnapshot { snapshot } = reply.response else {
            panic!("M-REMOTE-EDIT: snapshot {:?}", reply.response)
        };
        snapshot
    }
}

fn expect_error(reply: Frame, expected: &str) {
    assert!(reply.buffers.is_empty());
    let Response::Error { code, .. } = reply.response else {
        panic!(
            "M-REMOTE-EDIT: expected {expected}, got {:?}",
            reply.response
        )
    };
    assert_eq!(code, expected);
}

#[derive(Default)]
struct Head {
    rev: u64,
    pick: usize,
    flagged: bool,
}

impl Head {
    fn check(&self, client: &Client<'_>, id: &str, p: &Project) {
        let view = client.snapshot(id, None).unwrap();
        assert!(view.editable);
        assert_eq!((view.revision, view.total_frames), (self.rev, 2));
        assert_eq!(view.clips[0].source_in, -1);
        assert_eq!(view.shots.len(), 1);
        let shot = &view.shots[0];
        assert_eq!(shot.pick, TAKES[self.pick]);
        assert_eq!(shot.retake, self.flagged);
        assert_eq!(shot.takes.len(), 2);
        for t in &shot.takes {
            assert!(t.registered);
            assert_eq!(t.ranges, [EditRange { start: -1, end: 1 }]);
        }
        assert!(client.snapshot(id, Some(self.rev)).is_none());
        // The durable project is a second oracle, independent of the registry's cached view.
        let disk = p.inspect().unwrap();
        assert_eq!(disk.revision, self.rev);
        assert_eq!(disk.shots["s"].pick, TAKES[self.pick]);
        assert_eq!(disk.notes.iter().any(|n| n.id == "retake:s"), self.flagged);
    }
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Pick,
    Retake,
    Conflict,
    ViewerPick,
    ReadOnly,
    Fetch {
        source: i32,
        format: u8,
        prefetch: bool,
    },
}

fn program() -> Gen<(usize, Action)> {
    r#gen::tuple((
        r#gen::usize_range(0..=1),
        r#gen::u8_range(0..=10),
        r#gen::u8_range(0..=15),
    ))
    .map(|(p, k, x)| {
        (
            p,
            match k {
                0..=2 => Action::Pick,
                3 => Action::Retake,
                4 => Action::Conflict,
                5 => Action::ViewerPick,
                6 => Action::ReadOnly,
                _ => Action::Fetch {
                    source: i32::from(x & 1) - 1,
                    format: (x >> 1) & 3,
                    prefetch: x >= 8,
                },
            },
        )
    })
}

fn pixels(reply: Frame, expected: RgbImage, source: i32, format: u8, slot: u8, generation: u64) {
    let [data] = reply.buffers.as_slice() else {
        panic!("M-REMOTE-EDIT: missing pixels {:?}", reply.response);
    };
    assert_eq!(
        reply.response,
        Response::EditFrame {
            width: expected.width(),
            height: expected.height(),
            format,
            slot,
            generation,
            source_frame: source,
            byte_len: data.len() as u32,
        }
    );
    match format {
        0 => assert_eq!(data, expected.as_raw()),
        1 => assert_eq!(
            data,
            image::DynamicImage::ImageRgb8(expected)
                .into_rgba8()
                .as_raw()
        ),
        2 | 3 => {
            let codec = if format == 2 {
                image::ImageFormat::Jpeg
            } else {
                image::ImageFormat::Png
            };
            let decoded = image::load_from_memory_with_format(data, codec)
                .unwrap()
                .into_rgb8();
            assert_eq!(decoded.dimensions(), expected.dimensions());
            let tolerance = if format == 2 { 3 } else { 0 };
            assert!(
                decoded
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.abs_diff(*b) <= tolerance)
            );
        }
        _ => unreachable!(),
    }
}

/// M-REMOTE-EDIT: two real journals with the same shot, take and frame names.
/// Neither the current revision nor the selected picture comes from the SUT.
#[tear_pbt::test(profile = "pr")]
fn projects() {
    use Action::*;
    let fetch = |source, format, prefetch| Fetch {
        source,
        format,
        prefetch,
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    property(r#gen::vec(program(), 8..=18), |cx, steps| {
        let dir = tempfile::tempdir().unwrap();
        let roots = [dir.path().join("left"), dir.path().join("right")];
        let projects = [0, 1].map(|i| fixture(&roots[i], i).unwrap());
        let connect = |read_only| Client {
            runtime: &runtime,
            slots: Arc::new(Slots::default()),
            server: Registry::open(&roots, read_only, "desk".into()).unwrap(),
        };
        let writer = connect(false);
        let reader = connect(true);
        let cards = writer.list();
        assert_eq!(cards.len(), 2);
        assert!(
            cards
                .iter()
                .all(|c| c.editable && c.revision == 0 && c.host_label == "desk")
        );
        let ids = ["left", "right"].map(|name| {
            cards
                .iter()
                .find(|c| c.display_name == name)
                .unwrap()
                .project_id
                .clone()
        });
        assert_ne!(ids[0], ids[1]);
        assert!(reader.list().iter().all(|c| !c.editable));
        assert!(!reader.snapshot(&ids[0], None).unwrap().editable);

        let mut heads = [Head::default(), Head::default()];
        for (step, (i, action)) in steps.into_iter().enumerate() {
            cx.collect(format!("{action:?}").split_whitespace().next().unwrap());
            let head = &mut heads[i];
            let project_id = ids[i].clone();
            match action {
                Fetch {
                    source,
                    format,
                    prefetch,
                } => {
                    let slot = i as u8;
                    // Speculative work must never claim the foreground slot.
                    let generation = if prefetch { u64::MAX } else { step as u64 + 1 };
                    // Every 2x2 area is constant, so the half-size oracle needs no resampler.
                    let original = picture(i, head.pick, source);
                    let half = source == 0 && format != 2;
                    let expected = if half {
                        RgbImage::from_fn(16, 8, |x, y| *original.get_pixel(2 * x, 2 * y))
                    } else {
                        original
                    };
                    let call = Call::EditFrame {
                        client_id: 1,
                        project_id,
                        shot: "s".into(),
                        take: TAKES[head.pick].into(),
                        source_frame: source,
                        max_width: if half { 16 } else { 0 },
                        max_height: 0,
                        format,
                        slot,
                        generation,
                        prefetch,
                    };
                    let reply = writer.rpc(call.clone(), false);
                    pixels(reply, expected, source, format, slot, generation);
                    if !prefetch {
                        expect_error(writer.rpc(call, false), "Superseded");
                    }
                }
                _ => {
                    let op = match action {
                        Retake if head.flagged => EditOp::ClearRetake { shot: "s".into() },
                        Retake => EditOp::FlagRetake { shot: "s".into() },
                        _ => EditOp::TakePick {
                            shot: "s".into(),
                            take: TAKES[1 - head.pick].into(),
                        },
                    };
                    let call = Call::EditApply {
                        project_id,
                        expected_rev: if matches!(action, Conflict) {
                            head.rev.checked_sub(1).unwrap_or(1)
                        } else {
                            head.rev
                        },
                        client_op_id: format!("step-{step}"),
                        op: op.clone(),
                    };
                    match action {
                        ReadOnly => expect_error(reader.rpc(call, true), "ReadOnly"),
                        ViewerPick => expect_error(writer.rpc(call, false), "ReadOnly"),
                        Conflict => expect_error(writer.rpc(call, true), "RevisionConflict"),
                        Pick | Retake => {
                            head.rev += 1;
                            if matches!(action, Pick) {
                                head.pick = 1 - head.pick;
                            } else {
                                head.flagged = !head.flagged;
                            }
                            let expected = Response::EditApply {
                                new_rev: head.rev,
                                op,
                            };
                            assert_eq!(writer.rpc(call.clone(), true).response, expected);
                            // Replaying the same client id returns the receipt without a second commit.
                            assert_eq!(writer.rpc(call, true).response, expected);
                        }
                        Fetch { .. } => unreachable!(),
                    }
                }
            }
            for p in 0..2 {
                heads[p].check(&writer, &ids[p], &projects[p]);
            }
        }
    })
    .example(vec![
        (0, fetch(-1, 0, true)),
        (0, fetch(-1, 0, false)),
        (1, fetch(-1, 0, false)),
        (0, Pick),
        (0, Conflict),
        (0, ReadOnly),
        (1, ViewerPick),
        (0, fetch(0, 1, false)),
        (1, Retake),
        (1, Pick),
        (1, fetch(0, 2, false)),
        (0, fetch(-1, 3, false)),
        (1, Retake),
    ])
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .seed(0x424b_5524)
    .property_id("M-REMOTE-EDIT")
    .title("Two independent remote projects agree with durable picks and source pixels")
    .check();
}

/// A registration remains rooted across independent projects with identical
/// relative layouts. Neither a shorter byte budget nor an alias is accepted.
#[tear_pbt::test(profile = "pr")]
fn scoped_reads() {
    property(r#gen::vec(r#gen::u32_range(0..=255), 1..=6), |_, parts| {
        let dir = tempfile::tempdir().unwrap();
        let left = dir.path().join("left");
        let right = dir.path().join("right");
        let nested = parts
            .iter()
            .map(|i| format!("d{i}"))
            .collect::<Vec<_>>()
            .join("/");
        let name = format!("{nested}/frame.png");
        for (root, bytes) in [(&left, b"left".as_slice()), (&right, b"right".as_slice())] {
            fs::create_dir_all(root.join(&nested)).unwrap();
            fs::write(root.join(&name), bytes).unwrap();
            let project = Project::open(root).unwrap();
            assert_eq!(project.read_scoped(&name, bytes.len()).unwrap(), bytes);
            assert!(project.read_scoped(&name, bytes.len() - 1).is_err());
            assert!(project.read_scoped(&nested, 256).is_err());
            assert!(
                project
                    .read_scoped(root.join(&name).to_str().unwrap(), 256)
                    .is_err()
            );
        }
        #[cfg(unix)]
        {
            let p = Project::open(&left).unwrap();
            let mount = left.join(&nested);
            fs::rename(&mount, left.join("saved")).unwrap();
            std::os::unix::fs::symlink(right.join(nested), mount).unwrap();
            assert!(p.read_scoped(&name, 256).is_err());
        }
    })
    .seed(0x424b_5531)
    .property_id("P-REMOTE-ROOT")
    .title("project-relative reads use only the registered directory")
    .check();
}

/// Two independent handles race on one base revision. One can commit; the
/// other must see a conflict. Retrying the winner must replay its receipt.
#[test]
fn competing_edits() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("cut");
    let p = fixture(&root, 0)?;
    let barrier = std::sync::Barrier::new(2);
    let write = |i: usize| {
        let client = Project::open(&root)?;
        barrier.wait();
        client.apply(
            0,
            TAKES[i],
            vec![ba_edit::Op::Pick {
                shot: "s".into(),
                take: TAKES[i].into(),
            }],
        )
    };
    let outcomes = std::thread::scope(|scope| {
        let other = scope.spawn(|| write(1));
        [write(0), other.join().unwrap()]
    });
    let winner = usize::from(outcomes[1].is_ok());
    assert_eq!(outcomes[winner].as_ref().unwrap().revision, 1);
    assert!(
        outcomes[1 - winner]
            .as_ref()
            .unwrap_err()
            .to_string()
            .starts_with("REV_CONFLICT")
    );
    let receipt = p.apply(
        0,
        TAKES[winner],
        vec![ba_edit::Op::Pick {
            shot: "s".into(),
            take: TAKES[winner].into(),
        }],
    )?;
    assert_eq!(receipt.revision, 1);
    assert_eq!(p.inspect()?.shots["s"].pick, TAKES[winner]);
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let result = p.apply_while(
        1,
        "revoked",
        vec![ba_edit::Op::Pick {
            shot: "s".into(),
            take: "b".into(),
        }],
        || calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0,
    );
    assert!(result.is_err());
    assert_eq!(p.snapshot()?.revision, 1);
    Ok(())
}
