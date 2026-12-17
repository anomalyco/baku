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
