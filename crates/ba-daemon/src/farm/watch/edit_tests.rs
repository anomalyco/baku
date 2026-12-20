//! BKU1 from the local IPC socket through both negotiated iroh routes.
use super::*;
use ba_edit::Project;
use ba_farm::{
    CancellationToken, Device, Recipe, Unit,
    broker::{Cohort, Home},
    endpoint::Network,
    iroh::EndpointAddr,
    trust::{Role, Trust},
    wire::{self, Reason},
    worker::{Renderer, Worker},
};
use binary::{EditOp, Frame, Response};
use serde_json::json;
use std::{fs, path::Path};

fn frame(project_id: &str, max_width: u32, format: u8, prefetch: bool) -> Call {
    Call::EditFrame {
        client_id: 1,
        project_id: project_id.into(),
        shot: "opening".into(),
        take: "A".into(),
        source_frame: 7,
        max_width,
        max_height: 0,
        format,
        slot: 1,
        generation: 42,
        prefetch,
    }
}

fn flag(project_id: &str) -> Call {
    Call::EditApply {
        project_id: project_id.into(),
        expected_rev: 0,
        client_op_id: "flag-opening".into(),
        op: EditOp::FlagRetake {
            shot: "opening".into(),
        },
    }
}

#[test]
fn edit_priorities_match_on_the_proxy_and_responder() -> Result<()> {
    use StreamClass::*;
    let id = "ab".repeat(16);
    for (call, class) in [
        (Call::EditListProjects {}, Interactive),
        (
            Call::EditSnapshot {
                project_id: id.clone(),
                since_rev: None,
            },
            Interactive,
        ),
        (frame(&id, 96, 1, false), Interactive),
        (frame(&id, 0, 2, false), Interactive),
        (frame(&id, 0, 0, false), Bulk),
        (frame(&id, 0, 1, false), Bulk),
        (frame(&id, 0, 3, false), Bulk),
        (frame(&id, 0, 1, true), Output),
        (frame(&id, 96, 2, true), Output),
        (flag(&id), Control),
        (
            Call::EditBuild {
                project_id: id.clone(),
                expected_rev: 0,
            },
            Control,
        ),
        (
            Call::EditBuildStatus {
                project_id: id.clone(),
            },
            Control,
        ),
    ] {
        let (mut client, socket) = transport::pair()?;
        client.write_all(&call.request(9, None, Some("host"))?)?;
        let (peer, local) = Routed::local(&mut Reply::new(&socket))?;
        assert_eq!(peer.as_deref(), Some("host"));
        assert_eq!(local.class(), class, "{call:?}");
        let remote = Routed::remote(&local.request()?)?;
        assert_eq!(remote.class(), class, "{call:?}");
    }
    assert!(Control.priority() > Interactive.priority());
    assert!(Interactive.priority() > Output.priority());
    assert!(Output.priority() > Bulk.priority());
    Ok(())
}

// Exercise real worker negotiation without needing a render job or a scene.
struct Idle;
impl Renderer for Idle {
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        _: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        unreachable!("no render submitted")
    }
}

fn project(root: &Path, pixels: image::RgbaImage) -> Result<Vec<u8>> {
    fs::create_dir_all(root.join("plates"))?;
    pixels.save(root.join("plates/frame_0007.png"))?;
    Project::open(root)?.init(serde_json::from_value(json!({
        "schema":"baku.edit/1", "rate":[24,1], "canvas":[pixels.width(),pixels.height()],
        "shots":{"opening":{"pick":"A","takes":{"A":{
            "available":[7,8], "source":{"kind":"frames","directory":"plates"}
        }}}},
        "clips":[{"id":"first","shot":"opening","at":[0,1],"source_in":7}]
    }))?)?;
    Ok(pixels.into_raw())
}

fn loopback() -> (Network, Cohort) {
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let cohort = Cohort {
        abi: [4; 32],
        profile: [6; 32],
        device: Device::Cpu,
    };
    (net, cohort)
}

struct Proxy {
    service: Arc<Service>,
    endpoint: Endpoint,
}

impl Proxy {
    fn new(root: &Path, worker: &Worker<Idle>) -> Self {
        let peers = worker.session_peers();
        let service = Arc::new(Service::new(root.into(), peers.clone()));
        peers.register(service.clone());
        Self {
            service,
            endpoint: worker.endpoint(),
        }
    }

    async fn exchange<T: Send + 'static>(
        &self,
        peer: Option<&str>,
        call: &Call,
        read: impl FnOnce(&mut Stream, u32) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (mut client, mut socket) = transport::pair()?;
        client.write_all(&call.request(17, None, peer)?)?;
        let service = self.service.clone();
        let endpoint = self.endpoint.clone();
        let rt = Handle::current();
        let control = call.requires_control();
        let answer = tokio::task::spawn_blocking(move || {
            let mut names = BTreeMap::from([("offline".into(), "00".repeat(32))]);
            if let Some(id) = service.peers.paired_ids().into_iter().next() {
                names.insert("desk".into(), id);
            }
            service.answer(&mut socket, endpoint, &rt, &names, control)
        });
        // Drain concurrently: a native frame can exceed the IPC socket buffer.
        let read = tokio::task::spawn_blocking(move || read(&mut client, 17));
        let ((), result) = timeout(OPEN, async { tokio::try_join!(answer, read) }).await??;
        result
    }

    async fn request(&self, peer: Option<&str>, call: Call) -> Result<Frame> {
        let frame = self
            .exchange(peer, &call, |r, id| Ok(Frame::read(r, id)?))
            .await?;
        assert!(call.accepts(frame.response.op()), "{:?}", frame.response);
        Ok(frame)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paired_inspect_over_watch() -> Result<()> {
    paired_edit(false).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_only_over_multiplexed_render() -> Result<()> {
    paired_edit(true).await
}

async fn paired_edit(render: bool) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let film = root.join("film");
    // More than 64 KiB of pixel data, with distinguishable rows and columns.
    let pixels =
        image::RgbaImage::from_fn(192, 128, |x, y| image::Rgba([x as u8, y as u8, 34, 255]));
    let pixels = project(&film, pixels)?;
    let (net, cohort) = loopback();
    let mut trust = Trust::open(&root.join("home"), Role::Home)?;
    let mut worker_trust = Trust::open(&root.join("worker"), Role::Worker)?;
    let id = worker_trust.id();
    let invite = trust
        .host(id, [7; 16], EndpointAddr::new(trust.id()))?
        .context("invite")?;
    trust.redeem(id, invite.id, invite.token)?;
    let home = Home::new(trust, root.join("jobs"), vec![cohort])?;
    let peers = Peers::home(home.clone());
    // Watch: no control grant. Render: a full grant overridden by read_only.
    let mut service =
        Service::new(root.into(), peers.clone()).with_edits(std::slice::from_ref(&film), render)?;
    if render {
        service = service.with_control(serde_json::from_value(json!([id.to_string()]))?);
    }
    let server = home.listen_with(net, 0, |r| service.register(r)).await?;
    let addr = server.address()?;
    worker_trust.pin(addr.clone())?;
    worker_trust.paired(addr.id)?;
    let worker = Worker::bind(worker_trust, net, root.join("cache"), cohort, Idle).await?;
    let client = worker.session_peers();
    let proxy = Proxy::new(root, &worker);
    let channels = client.channels(addr.id)?;
    let session = if render {
        Some(timeout(OPEN, worker.connect(None)).await??)
    } else {
        None
    };
    // Negotiation completes asynchronously after Caps. Do not count a fallback
    // dial as a successful render-route test.
    let route = timeout(OPEN, async {
        loop {
            let conn = client
                .connect(&proxy.endpoint, addr.clone(), &channels)
                .await?;
            if !render || conn.alpn() == wire::ALPN {
                break Ok::<_, anyhow::Error>(conn);
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    assert_eq!(route.alpn(), if render { wire::ALPN } else { ALPN });

    let Response::EditPeers { peers: paired } =
        proxy.request(None, Call::EditPeers {}).await?.response
    else {
        anyhow::bail!("missing local peer list");
    };
    assert_eq!(paired, [addr.id.to_string()]);
    let peer = Some(paired[0].as_str());
    assert_eq!(
        proxy.request(None, Call::EditPeerNames {}).await?.response,
        Response::EditPeerNames {
            names: vec![binary::EditPeer {
                peer: paired[0].clone(),
                name: "desk".into()
            }]
        }
    );
    assert!(matches!(
        proxy.request(peer, Call::EditPeerNames {}).await?.response,
        Response::Error { .. }
    ));
    assert!(matches!(
        proxy.request(peer, Call::EditPeers {}).await?.response,
        Response::Error { .. }
    ));
    // The remote endpoint itself must also keep its peer list local.
    let (mut send, mut recv) = route.open_bi().await?;
    send.write_all(&Call::EditPeers {}.request(5, None, None)?)
        .await?;
    send.finish()?;
    let bytes = timeout(OPEN, recv.read_to_end(HEADER)).await??;
    assert!(matches!(
        Frame::read(&mut bytes.as_slice(), 5)?.response,
        Response::Error { .. }
    ));

    let Response::EditListProjects { projects } = proxy
        .request(peer, Call::EditListProjects {})
        .await?
        .response
    else {
        anyhow::bail!("missing chooser");
    };
    let [card] = projects.as_slice() else {
        anyhow::bail!("expected just the registered film")
    };
    assert_eq!(card.display_name, "film");
    assert_eq!(
        (card.revision, card.shot_count, card.total_frames),
        (0, 1, 1)
    );
    assert!(!card.editable);
    assert_eq!(image::guess_format(&card.poster)?, image::ImageFormat::Jpeg);
    let project_id = &card.project_id;
    // Inspect application bytes at both ends of a real QUIC request,
    // independently of the client decoder and the local IPC proxy.
    let (mut tx, mut rx) = route.open_bi().await?;
    let conditional = Call::EditSnapshot {
        project_id: project_id.clone(),
        since_rev: Some(0),
    };
    let request = conditional.request(9, None, None)?;
    assert_eq!(&request[..16], b"BKU1\x22\0\0\0\x09\0\0\0\x2d\0\0\0");
    assert_eq!(&request[16..20], &32u32.to_le_bytes());
    assert_eq!(&request[20..52], project_id.as_bytes());
    assert_eq!(&request[52..], &[1, 0, 0, 0, 0, 0, 0, 0, 0]);
    tx.write_all(&request).await?;
    tx.finish()?;
    assert_eq!(
        timeout(OPEN, rx.read_to_end(13)).await??,
        b"\xa2\0\0\0\x09\0\0\0\x01\0\0\0\0"
    );
    let snapshot = Call::EditSnapshot {
        project_id: project_id.clone(),
        since_rev: None,
    };
    let Response::EditSnapshot {
        snapshot: Some(view),
    } = proxy.request(peer, snapshot).await?.response
    else {
        anyhow::bail!("missing snapshot");
    };
    assert_eq!(view.revision, card.revision);
    assert!(!view.editable);
    assert_eq!(view.shots[0].pick, "A");
    assert_eq!(view.clips[0].source_in, 7);
    // A native prefetch uses Output on both sides, even when Bulk is full.
    // It must not advance the foreground generation in the same slot.
    let mut bulk = Vec::new();
    for limiter in [channels.clone(), peers.channels(id)?] {
        for _ in 0..StreamClass::Bulk.limit() {
            bulk.push(limiter.acquire(StreamClass::Bulk)?);
        }
    }
    let prefetched = proxy.request(peer, frame(project_id, 0, 1, true)).await?;
    drop(bulk);
    let native = proxy.request(peer, frame(project_id, 0, 1, false)).await?;
    assert_eq!(prefetched, native);
    assert_eq!(
        native.response,
        Response::EditFrame {
            width: 192,
            height: 128,
            format: 1,
            source_frame: 7,
            slot: 1,
            generation: 42,
            byte_len: pixels.len() as u32,
        }
    );
    assert_eq!(native.buffers, [pixels]);

    // Each live link owns one Control permit and keeps a second for a
    // reconnect. Saturate both ends before checking the independent UI lane.
    let mut reconnect = Vec::new();
    if render {
        for limiter in [channels.clone(), peers.channels(id)?] {
            reconnect.push(limiter.acquire(StreamClass::Control)?);
            assert!(limiter.acquire(StreamClass::Control).is_err());
        }
    }
    let response = proxy.request(peer, flag(project_id)).await?.response;
    assert!(
        matches!(&response, Response::Error { code, .. } if code == "ReadOnly"),
        "{response:?}"
    );
    assert_eq!(Project::open(&film)?.inspect()?.revision, 0);
    drop(session);
    worker.shutdown().await?;
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paired_control_revoke_interrupts_frame_and_denies_further_edits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let film = root.join("film");
    // 8 MiB of raw RGBA exceeds both the IPC buffer and the 2 MiB QUIC stream window.
    let mut pixels = image::RgbaImage::new(2048, 1024);
    for block in pixels.as_chunks_mut::<4096>().0 {
        block.copy_from_slice(&ba_farm::random::<4096>());
    }
    let pixels = project(&film, pixels)?;
    let (net, cohort) = loopback();
    let home = Home::new(
        Trust::open(&root.join("home"), Role::Home)?,
        root.join("jobs"),
        vec![cohort],
    )?;
    let worker = Worker::bind(
        Trust::open(&root.join("worker"), Role::Worker)?,
        net,
        root.join("cache"),
        cohort,
        Idle,
    )
    .await?;
    let id = worker.id();
    let peers = Peers::home(home.clone());
    let service = Service::new(root.into(), peers.clone())
        .with_edits(std::slice::from_ref(&film), false)?
        .with_control(serde_json::from_value(json!([id.to_string()]))?);
    let server = home.listen_with(net, 0, |r| service.register(r)).await?;
    let proxy = Proxy::new(root, &worker);
    let invite = home
        .host(id, [7; 16], server.address()?)?
        .context("invite")?;
    let session = timeout(OPEN, worker.connect(Some(&invite.encode()))).await??;
    assert!(worker.is_paired());
    let channels = peers.channels(id)?;
    let host = home.id().to_string();
    let peer = Some(host.as_str());

    let Response::EditListProjects { projects } = proxy
        .request(peer, Call::EditListProjects {})
        .await?
        .response
    else {
        anyhow::bail!("missing chooser");
    };
    let [card] = projects.as_slice() else {
        anyhow::bail!("expected just the registered film");
    };
    assert!(card.editable);
    let project_id = &card.project_id;
    assert_eq!(
        proxy.request(peer, flag(project_id)).await?.response,
        Response::EditApply {
            new_rev: 1,
            op: EditOp::FlagRetake {
                shot: "opening".into()
            },
        }
    );
    let project = Project::open(&film)?;
    assert_eq!(project.inspect()?.revision, 1);

    proxy
        .exchange(
            peer,
            &frame(project_id, 0, 1, false),
            move |r, request_id| {
                let Response::EditFrame {
                    byte_len,
                    format: 1,
                    ..
                } = binary::Metadata::read(r, request_id)?.response
                else {
                    anyhow::bail!("expected a raw frame");
                };
                assert_eq!(byte_len as usize, pixels.len());
                let mut first = [0; 4096];
                r.read_exact(&mut first)?;
                assert_eq!(first, pixels[..first.len()]);
                // Stop draining until the home has withdrawn this live pairing.
                assert!(home.revoke(&id.to_string())?);
                assert!(channels.revoked());
                let rest = std::io::copy(r, &mut std::io::sink())?;
                assert!(first.len() as u64 + rest < u64::from(byte_len));
                Ok(())
            },
        )
        .await?;

    // Use a fresh operation at the current revision so neither deduplication
    // nor a revision conflict can account for the unchanged project.
    let clear = Call::EditApply {
        project_id: project_id.clone(),
        expected_rev: 1,
        client_op_id: "clear-opening".into(),
        op: EditOp::ClearRetake {
            shot: "opening".into(),
        },
    };
    assert!(!peers.admitted(id));
    let response = proxy.request(peer, clear).await?.response;
    assert!(
        matches!(&response, Response::Error { code, .. } if code == "SESSION_ERROR"),
        "{response:?}"
    );
    let cut = project.inspect()?;
    assert_eq!(cut.revision, 1);
    assert!(cut.notes.iter().any(|note| note.id == "retake:opening"));
    drop(session);
    worker.shutdown().await?;
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn farm_watch_requires_owner_cap_and_strips_local_credentials() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let (net, cohort) = loopback();
    let home = Home::new(
        Trust::open(&root.join("home"), Role::Home)?,
        root.join("jobs"),
        vec![cohort],
    )?;
    let server = home.listen(net).await?;
    let service = Service::new(root.to_owned(), Peers::home(home));
    let ep = server.endpoint();
    farm::prepare_endpoints(root)?;
    let path = farm::watch_path(root);
    let listener = ipc::Listener::bind(path.clone(), [9; 32])?;
    let rt = Handle::current();
    let task = tokio::task::spawn_blocking(move || -> Result<()> {
        ensure!(listener.accept().is_err(), "bad capability accepted");
        let mut socket = listener.accept()?;
        service.answer(&mut socket, ep, &rt, &BTreeMap::new(), false);
        Ok(())
    });
    let call = Call::FarmWatch {};
    let request = call.request(42, None, None)?;
    assert!(Routed::remote(&request).is_ok());
    assert!(Routed::remote(&call.request(42, None, Some("peer"))?).is_err());
    assert!(Routed::remote(&call.request(42, Some("token"), None)?).is_err());
    let mut wrong = transport::connect(&path)?;
    wrong.write_all(&[1; 32])?;
    drop(wrong);
    let mut stream = ipc::connect(&path)?;
    stream.write_all(&request)?;
    for seq in 0..2u64 {
        let frame = Frame::read(&mut stream, 42)?;
        assert_eq!(frame.response, Response::FarmWatch {});
        let b = &frame.buffers[0];
        assert_eq!(b[..4], 2u32.to_le_bytes());
        assert_eq!(b[4..12], seq.to_le_bytes());
        assert_eq!(b[12], if seq == 0 { 7 } else { 0 });
        assert!(!b.windows(5).any(|w| w == b"bkt1_"));
    }
    drop(stream);
    timeout(OPEN, task).await???;
    server.shutdown().await
}
