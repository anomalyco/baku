//! A real home router and a scripted worker. The worker owns both ends of
//! the measurement clock; application RTT includes codec and dispatch.
use super::*;
use ba_farm::{
    Device,
    broker::{Cohort, Home},
    endpoint::Network,
    home::Server,
    iroh::SecretKey,
    trust::{Role, Trust},
    wire::{self, Message, Reader, Writer},
};
use binary::{Call, Response};
use std::time::Instant;

struct Pair {
    _dir: tempfile::TempDir,
    home: Home,
    server: Server,
    worker: Endpoint,
    render: Connection,
    reverse: Connection,
    tx: SendStream,
    rx: RecvStream,
    writer: Writer,
    reader: Reader,
}

impl Pair {
    async fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let worker = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
        let cohort = Cohort {
            abi: [4; 32],
            profile: [6; 32],
            device: Device::Cpu,
        };
        let home = Home::new(
            Trust::open(&dir.path().join("trust"), Role::Home)?,
            dir.path().join("jobs"),
            vec![cohort],
        )?;
        let peers = Peers::home(home.clone());
        let service = Service::new(dir.path().to_owned(), peers.clone());
        let server = home.listen_with(net, 0, |r| service.register(r)).await?;
        let grant = farm::grant(dir.path(), "shot")?;
        let ticket = home
            .host(worker.id(), grant, server.address()?)?
            .context("invite")?;
        let render = worker.connect(server.address()?, wire::ALPN).await?;
        let (mut tx, mut rx) = render.open_bi().await?;
        StreamClass::Control.apply(&tx)?;
        let mut writer = Writer::new();
        let mut reader = Reader::new();
        writer
            .send(
                &mut tx,
                &Message::Pair {
                    invite_id: ticket.id,
                    token: ticket.token,
                },
            )
            .await?;
        ensure!(matches!(
            reader.recv(&mut rx).await?.1,
            Message::Paired { .. }
        ));
        writer.set_epoch(reader.epoch());
        writer
            .send(
                &mut tx,
                &Message::Caps {
                    names: None,
                    ext_caps: None,
                    abi: cohort.abi,
                    profile: cohort.profile,
                    device: cohort.device,
                    caps_rev: 1,
                    credit: 0,
                },
            )
            .await?;
        let (mut offer, mut ack) = render.accept_bi().await?;
        StreamClass::Interactive.apply(&offer)?;
        assert_eq!(ack.read_to_end(8).await?, b"BKM1BKU1");
        offer.write_all(b"BKM1BKU1").await?;
        offer.finish()?;
        list(&render, 0).await?;
        let channels = peers.channels(worker.id())?;
        let reverse = peers
            .connect(&server.endpoint(), net.address(&worker)?, &channels)
            .await?;
        assert_eq!(reverse.alpn(), wire::ALPN);
        Ok(Self {
            _dir: dir,
            home,
            server,
            worker,
            render,
            reverse,
            tx,
            rx,
            writer,
            reader,
        })
    }

    async fn ping(&mut self, nonce: u64) -> Result<()> {
        self.writer
            .send(
                &mut self.tx,
                &Message::Ping {
                    nonce,
                    active: vec![],
                },
            )
            .await?;
        loop {
            match self.reader.recv(&mut self.rx).await?.1 {
                Message::Pong { nonce: n, .. } if n == nonce => return Ok(()),
                Message::Ping { nonce, .. } => {
                    self.writer
                        .send(
                            &mut self.tx,
                            &Message::Pong {
                                nonce,
                                active: vec![],
                            },
                        )
                        .await?;
                }
                _ => anyhow::bail!("unexpected control frame"),
            }
        }
    }
}

async fn rpc(conn: &Connection, id: u32, call: Call) -> Result<Response> {
    let (mut tx, mut rx) = conn.open_bi().await?;
    StreamClass::Interactive.apply(&tx)?;
    tx.write_all(&call.request(id, None, None)?).await?;
    tx.finish()?;
    let bytes = rx.read_to_end(HEADER).await?;
    let mut input = bytes.as_slice();
    let frame = binary::Frame::read(&mut input, id)?;
    ensure!(input.is_empty() && call.accepts(frame.response.op()));
    Ok(frame.response)
}

async fn list(conn: &Connection, id: u32) -> Result<()> {
    ensure!(matches!(
        rpc(conn, id, Call::List {}).await?,
        Response::List { .. }
    ));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multiplexed_inspect_denies_both_edits() -> Result<()> {
    let mut p = timeout(OPEN, Pair::new()).await??;
    let session = || "shot".to_string();
    for call in [
        Call::SetFrame {
            session: session(),
            frame: 17,
        },
        Call::ExtInvoke {
            session: session(),
            id: "test".into(),
            operation: "go".into(),
            input: binary::BinVal::Null,
        },
    ] {
        assert!(
            matches!(rpc(&p.render, 1, call).await?,Response::Error{code,..} if code=="PERMISSION_DENIED")
        );
    }
    p.ping(1).await?;
    p.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn revoke_during_transfer_closes_all_routes() -> Result<()> {
    let mut p = timeout(OPEN, Pair::new()).await??;
    let fallback = p.worker.connect(p.server.address()?, ALPN).await?;
    list(&fallback, 1).await?;
    let channels = Peers::home(p.home.clone()).channels(p.worker.id())?;
    let (mut watch, _rx) = p.render.open_bi().await?;
    StreamClass::Interactive.apply(&watch)?;
    watch.write_all(&binary::MAGIC).await?;
    let mut writers = vec![];
    let mut readers = vec![];
    for class in [StreamClass::Bulk, StreamClass::Output] {
        let slot = channels.acquire(class)?;
        let mut tx = p.reverse.open_uni().await?;
        class.apply(&tx)?;
        writers.push(tokio::spawn(async move {
            let _slot = slot;
            tx.write_all(&vec![42; 8 << 20]).await
        }));
        let mut rx = p.render.accept_uni().await?;
        rx.read_exact(&mut [0; 4096]).await?;
        readers.push(rx);
    }
    // Both 2 MiB stream windows are blocked, one bidi is still incomplete.
    p.ping(2).await?;
    assert!(writers.iter().all(|w| !w.is_finished()));
    assert!(p.home.revoke(&p.worker.id().to_string())?);
    assert!(channels.revoked());
    timeout(Duration::from_secs(2), async {
        tokio::join!(p.render.closed(), p.reverse.closed(), fallback.closed());
        for writer in writers {
            assert!(writer.await.unwrap().is_err());
        }
        assert!(watch.write_all(b"x").await.is_err());
        assert!(p.tx.write_all(b"x").await.is_err());
    })
    .await?;
    p.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn excess_calls_end_only_their_stream_on_either_route() -> Result<()> {
    let mut p = timeout(OPEN, Pair::new()).await??;
    let fallback = p.worker.connect(p.server.address()?, ALPN).await?;
    let channels = Peers::home(p.home.clone()).channels(p.worker.id())?;
    let mut held = vec![];
    // The warmup reply may still be awaiting its transport ACK.
    timeout(OPEN, async {
        while held.len() < StreamClass::Interactive.limit() {
            if let Ok(slot) = channels.acquire(StreamClass::Interactive) {
                held.push(slot);
            } else {
                tokio::task::yield_now().await;
            }
        }
    })
    .await?;
    for conn in [&p.render, &fallback] {
        assert!(timeout(OPEN, list(conn, 2)).await?.is_err());
    }
    p.ping(3).await?;
    drop(held);
    for conn in [&p.render, &fallback] {
        timeout(OPEN, list(conn, 3)).await??;
    }
    p.server.shutdown().await
}

#[test]
fn remote_requires_a_single_unrouted_binary_request() -> Result<()> {
    let q = Call::List {};
    for bytes in [
        serde_json::to_vec(&Query::List {})?,
        q.request(7, Some("local"), None)?,
        q.request(7, None, Some("forward"))?,
        q.request(7, None, None)?.repeat(2),
        b"BKU2".to_vec(),
    ] {
        assert!(Routed::remote(&bytes).is_err());
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "loopback contention benchmark; run alone with --ignored --nocapture"]
async fn saturated_render_connection() -> Result<()> {
    const N: usize = 64 << 20;
    let mut p = timeout(OPEN, Pair::new()).await??;
    let client = p.render.clone();
    let mut tx = p.reverse.open_uni().await?;
    StreamClass::Bulk.apply(&tx)?;
    let bytes = vec![42; N];
    let start = Instant::now();
    let writer = tokio::spawn(async move {
        tx.write_all(&bytes).await?;
        tx.finish()?;
        Ok::<_, anyhow::Error>(Instant::now())
    });
    let mut rx = client.accept_uni().await?;
    let mut buf = vec![0; 65536];
    rx.read_exact(&mut buf).await?;
    let drain = tokio::spawn(async move {
        let mut total = buf.len();
        while let Some(n) = rx.read(&mut buf).await? {
            total += n;
        }
        ensure!(total == N);
        Ok::<_, anyhow::Error>(start.elapsed())
    });
    let control = async {
        let mut times = vec![];
        for nonce in 1..=50 {
            let t = Instant::now();
            p.ping(nonce).await?;
            times.push(t.elapsed());
        }
        Ok::<_, anyhow::Error>(times)
    };
    let interactive = async {
        let mut times = vec![];
        for id in 1..=50 {
            let t = Instant::now();
            list(&client, id).await?;
            times.push(t.elapsed());
        }
        Ok::<_, anyhow::Error>(times)
    };
    let (c, i) = timeout(OPEN, async { tokio::try_join!(control, interactive) }).await??;
    let last = Instant::now();
    ensure!(
        last < writer.await??,
        "not all RTTs overlapped the bulk write"
    );
    for (label, mut times) in [("Control", c), ("Interactive", i)] {
        times.sort();
        println!(
            "{label} n=50 p50={:.3} ms p99={:.3} ms",
            times[24].as_secs_f64() * 1000.,
            times[49].as_secs_f64() * 1000.
        );
    }
    println!(
        "64 MiB {:.3} MB/s",
        N as f64 / 1e6 / drain.await??.as_secs_f64()
    );
    p.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn denied_watch_still_renders_on_the_same_link() -> Result<()> {
    denied_render(false).await?;
    denied_render(true).await
}
async fn denied_render(metered: bool) -> Result<()> {
    use ba_farm::iroh::endpoint::{ReadError, ReadToEndError};
    use ba_farm::{
        CancellationToken, Product, Recipe, Unit,
        broker::Event,
        wire::Reason,
        worker::{Renderer, Worker},
    };
    use ba_protocol::farm::RunSpec;

    struct Cpu(Vec<u8>);
    impl Renderer for Cpu {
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
            Ok(self.0.clone())
        }
    }
    // Capture the worker's negotiated render connection, never a fallback dial.
    #[derive(Debug)]
    struct Capture(tokio::sync::mpsc::Sender<Connection>);
    impl ProtocolHandler for Capture {
        async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
            self.0.try_send(conn).unwrap();
            Ok(())
        }
    }

    let dir = tempfile::tempdir()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let cohort = Cohort {
        abi: [4; 32],
        profile: [6; 32],
        device: Device::Cpu,
    };
    let trust = |name: &str, role| Trust::open(&dir.path().join(name), role);
    let home = Home::new(
        trust("home", Role::Home)?,
        dir.path().join("jobs"),
        vec![cohort],
    )?;
    // Model a service with a narrower allowlist than the render broker.
    let restricted = Peers::worker(
        Arc::new(std::sync::Mutex::new(trust("watch", Role::Worker)?)),
        net,
    );
    let service = Arc::new(Service::new(dir.path().into(), restricted));
    Peers::home(home.clone()).register(service.clone());
    let server = home.listen(net).await?;
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbaImage::new(16, 16).write_to(&mut png, image::ImageFormat::Png)?;
    let png = png.into_inner();
    let worker = Arc::new(
        Worker::bind(
            trust("worker", Role::Worker)?,
            net,
            dir.path().join("cache"),
            cohort,
            Cpu(png.clone()),
        )
        .await?,
    );
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let router = metered.then(|| worker.seed_router().spawn());
    let capture = Arc::new(Capture(tx));
    worker.session_peers().register(capture.clone());
    let generation = [7; 16];
    let ticket = home
        .host(worker.id(), generation, server.address()?)?
        .context("invite")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let peer = worker.clone();
    let task = tokio::spawn(async move { peer.serve(session).await });
    timeout(OPEN, async {
        let conn = rx.recv().await.context("no multiplexed link")?;
        if metered {
            assert_eq!(conn.alpn(), ba_farm::wire::METERED_ALPN);
        }
        let (mut send, mut recv) = conn.open_bi().await?;
        StreamClass::Interactive.apply(&send)?;
        send.write_all(&Call::List {}.request(1, None, None)?)
            .await?;
        send.finish()?;
        assert_eq!(
            recv.read_to_end(HEADER).await,
            Err(ReadToEndError::Read(ReadError::Reset(2u32.into())))
        );
        while !home.ready(generation, Device::Cpu) {
            tokio::task::yield_now().await;
        }
        let spec = RunSpec {
            worker: None,
            calibration: Default::default(),
            session: "shot".into(),
            job: None,
            // A two-frame run stays local: a cold lane costs a warm-up plus one frame.
            frames: vec![1, 2, 3, 4],
            chunk_size: 1,
            recipe: Recipe {
                device: Device::Cpu,
                product: Product::Sequence,
                width: 16,
                height: 16,
                percentage: 100,
                samples: 8,
            },
            extensions: Default::default(),
        };
        let mut run = home
            .start(spec, generation, b"BLENDER scene")?
            .context("no worker")?;
        // The home already owns frame one. Wait for the worker's verified
        // contribution before consuming the rest locally.
        while run.home_only().is_some() {
            tokio::task::yield_now().await;
        }
        let mut verified = 0;
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    run.rendered(attempt, unit, png.clone(), 1).await?
                }
                Event::Verified { .. } => verified += 1,
                Event::Complete => break,
            }
        }
        assert_eq!(verified, 4);
        assert!(conn.close_reason().is_none());
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    task.abort();
    let _ = task.await;
    if let Some(router) = router {
        router.shutdown().await?;
    }
    worker.shutdown().await?;
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncated_local_bridge_resets_only_the_reply() -> Result<()> {
    use ba_farm::iroh::endpoint::{ReadError, ReadToEndError};
    use std::io::{ErrorKind, Write};
    let mut p = timeout(OPEN, Pair::new()).await??;
    let (mut source, input) = transport::pair()?;
    let header = serde_json::json!({"png_bytes":12});
    ba_protocol::write_frame(&mut source, &header)?;
    source.write_all(b"short")?;
    drop(source);
    let (mut send, _back) = p.reverse.open_bi().await?;
    StreamClass::Output.apply(&send)?;
    let error = timeout(
        OPEN,
        forward(&mut send, LocalSource(Arc::new(input)), true, || true),
    )
    .await?
    .unwrap_err();
    assert_eq!(
        error.downcast_ref::<std::io::Error>().unwrap().kind(),
        ErrorKind::UnexpectedEof
    );
    let (_reply, mut recv) = timeout(OPEN, p.render.accept_bi()).await??;
    assert_eq!(
        timeout(OPEN, recv.read_to_end(HEADER)).await?,
        Err(ReadToEndError::Read(ReadError::Reset(1u32.into())))
    );
    p.ping(4).await?;

    // A short FIN from an older peer must fail the IPC relay as well.
    let mut bytes = binary::bridge::prefix(&header)?;
    bytes.extend_from_slice(b"short");
    let (out, _client) = transport::pair()?;
    let err =
        Service::relay(&mut Reply::new(&out), &mut bytes.as_slice(), false, true).unwrap_err();
    assert_eq!(
        err.downcast_ref::<std::io::Error>().unwrap().kind(),
        ErrorKind::UnexpectedEof
    );
    p.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bku2_quic_priority_mapping_inspect_denial_and_cancel_req_id() -> Result<()> {
    use ba_ui_rpc::bku2::{
        self, ActionCall, BlobPayload, BlobSliceReq, ChunkAssembler, Control, Frame, GetBlobs,
        Hello, PRIO_BULK, PRIO_CONTROL, PRIO_INTERACTIVE, PRIO_OUTPUT, PriorityScheduler,
        ReplyStatus, Topic,
    };

    // 1. Exact priority -> StreamClass mapping check
    assert_eq!(bku2_prio_to_stream_class(PRIO_CONTROL), StreamClass::Control);
    assert_eq!(
        bku2_prio_to_stream_class(PRIO_INTERACTIVE),
        StreamClass::Interactive
    );
    assert_eq!(bku2_prio_to_stream_class(PRIO_OUTPUT), StreamClass::Output);
    assert_eq!(bku2_prio_to_stream_class(PRIO_BULK), StreamClass::Bulk);

    // 2. Open a persistent multiplexed BKU2 stream over the paired Home <-> Worker Iroh QUIC link
    let mut p = timeout(OPEN, Pair::new()).await??;
    let (mut tx, mut rx) = p.render.open_bi().await?;
    StreamClass::Interactive.apply(&tx)?;
    tx.write_all(&bku2::MAGIC).await?;

    let send_frame = |frame: Frame, prio: u8| {
        let mut sched = PriorityScheduler::new();
        sched.enqueue_with_prio(&frame, prio, None).unwrap();
        let mut out = Vec::new();
        while let Some(ch) = sched.pop_next_chunk().unwrap() {
            ch.write_to(&mut out).unwrap();
        }
        out
    };

    tx.write_all(&send_frame(
        Frame::Hello(Hello::new(bku2::ALL_LOCAL_CAPS, b"shot".to_vec())),
        PRIO_CONTROL,
    ))
    .await?;

    let mut asm = ChunkAssembler::new();
    let server_hello = timeout(OPEN, read_bku2_frame_quic(&mut rx, &mut asm))
        .await??
        .context("missing server BKU2 Hello")?;
    match server_hello.frame {
        Frame::Hello(h) => {
            h.validate_version_and_schema()?;
            // Remote QUIC MUST strip local Unix FD capabilities!
            assert_eq!(h.caps & (bku2::CAP_REGION_FD | bku2::CAP_POOL_SLOT), 0);
        }
        other => anyhow::bail!("expected Hello, got {other:?}"),
    }

    // 3. SessionList (ActionOp = 13) succeeds on inspect-only peer
    let list_act = ActionCall::SessionList.into_action(1, 0xaaaa, Topic::Scene, 0, None)?;
    tx.write_all(&send_frame(Frame::Action(list_act), PRIO_INTERACTIVE))
        .await?;
    let list_rep = timeout(OPEN, read_bku2_frame_quic(&mut rx, &mut asm))
        .await??
        .context("missing SessionList reply")?;
    assert!(matches!(
        list_rep.frame,
        Frame::Reply(ref r) if r.seq == 1 && r.status == ReplyStatus::Ok && r.value.is_some()
    ));

    // 4. Mutating SetFrame & DragHandle are denied (`PERMISSION_DENIED`) for inspect-only peer
    for (seq, call) in [
        (2u64, ActionCall::SetFrame { frame: 10 }),
        (
            3u64,
            ActionCall::DragHandle {
                ext_id: "baku.humanoid".into(),
                handle_id: "l_wrist".into(),
                phase: 1,
                mode: 0,
                pos: [0.0, 0.0, 1.0],
                rot: [0.0, 0.0, 0.0, 1.0],
            },
        ),
    ] {
        let act = call.into_action(seq, 0xbbbb + seq, Topic::Scene, 0, None)?;
        tx.write_all(&send_frame(Frame::Action(act), PRIO_INTERACTIVE))
            .await?;
        let rep = timeout(OPEN, read_bku2_frame_quic(&mut rx, &mut asm))
            .await??
            .context("missing denied reply")?;
        assert!(matches!(
            rep.frame,
            Frame::Reply(ref r)
                if r.seq == seq
                    && r.status == ReplyStatus::Err
                    && r.error.as_ref().is_some_and(|(code, _)| code == "PERMISSION_DENIED")
        ));
    }

    // 5. `Control::Cancel(req_id)` before/during `GetBlobs(req_id)` suppresses cancelled items cleanly
    let cancel_req_id = 777u64;
    let mut batch = send_frame(
        Frame::Control(Control::Cancel {
            req_id: cancel_req_id,
        }),
        PRIO_CONTROL,
    );
    batch.extend_from_slice(&send_frame(
        Frame::GetBlobs(GetBlobs {
            req_id: cancel_req_id,
            prio: PRIO_BULK,
            items: vec![
                BlobSliceReq {
                    hash: [0x11; 32],
                    offset: 0,
                    len: 0,
                },
                BlobSliceReq {
                    hash: [0x22; 32],
                    offset: 0,
                    len: 0,
                },
            ],
        }),
        PRIO_INTERACTIVE,
    ));
    // Uncancelled GetBlobs right after proves the stream stays healthy and frame-aligned!
    batch.extend_from_slice(&send_frame(
        Frame::GetBlobs(GetBlobs {
            req_id: 778,
            prio: PRIO_BULK,
            items: vec![BlobSliceReq {
                hash: [0x33; 32],
                offset: 0,
                len: 0,
            }],
        }),
        PRIO_INTERACTIVE,
    ));
    tx.write_all(&batch).await?;

    let follow = timeout(OPEN, read_bku2_frame_quic(&mut rx, &mut asm))
        .await??
        .context("missing uncancelled BlobData")?;
    assert!(matches!(
        follow.frame,
        Frame::BlobData(ref b) if b.req_id == 778 && b.payload == BlobPayload::Missing
    ));

    let _ = tx.finish();
    p.ping(5).await?;
    p.server.shutdown().await
}
