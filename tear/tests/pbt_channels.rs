//! Overlapping stream lifetimes across two identities, including cancellation
//! and out-of-order completion. Keep real permits, compare with a count model.
use ba_farm::{channels::ChannelLimiter, wire::StreamClass::*};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn interleaved_channels() {
    property(
        r#gen::vec(r#gen::u8_range(0..=255), 64..=512),
        |_, trace| {
            let peers = [ChannelLimiter::default(), ChannelLimiter::default()];
            let mut held = Vec::new();
            let mut counts = [[0; 4]; 2];
            for b in trace {
                let p = usize::from(b & 1);
                let i = usize::from((b >> 1) & 3);
                if b >= 176 && !held.is_empty() {
                    let (peer, class, permit): (usize, usize, _) =
                        held.swap_remove(usize::from(b) % held.len());
                    drop(permit);
                    counts[peer][class] -= 1;
                } else {
                    let permit = peers[p].acquire([Control, Interactive, Output, Bulk][i]);
                    // A replacement render connection may overlap its predecessor.
                    assert_eq!(permit.is_ok(), counts[p][i] < [2, 8, 4, 4][i]);
                    if let Ok(slot) = permit {
                        counts[p][i] += 1;
                        held.push((p, i, slot));
                    }
                }
            }
            drop(held);
            for peer in peers {
                let mut full = Vec::new();
                for (class, max) in [(Bulk, 4), (Output, 4), (Interactive, 8), (Control, 2)] {
                    for _ in 0..max {
                        full.push(peer.acquire(class).unwrap());
                    }
                    assert!(peer.acquire(class).is_err());
                }
            }
        },
    )
    .seed(0x424b4d31)
    .property_id("P-MUX-1")
    .title("mixed concurrent channel lifetimes never borrow another class or peer's slots")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn bridge_preserves_authority_and_lengths() {
    use ba_ui_rpc::{
        Query,
        binary::{MAGIC, bridge},
    };
    use serde_json::json;
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=64), |_, b| {
        let session = || format!("shot{}", b[0]);
        for q in [
            Query::List {},
            Query::Watch {
                session: session(),
                interval_ms: 100,
                once: b[0] & 1 == 1,
            },
            Query::Preview {
                session: session(),
                samples: 1 + b[1] % 16,
            },
            Query::SetFrame {
                session: session(),
                frame: b[2].into(),
            },
            Query::ExtList { session: session() },
            Query::ExtPanel {
                session: session(),
                id: "ex".into(),
                selection: Some(vec![session()]),
            },
            Query::ExtInvoke {
                session: session(),
                id: "ex".into(),
                operation: "go".into(),
                input: json!({"args":b}),
            },
            Query::PlaybackPack {
                session: session(),
                frame_start: Some(1),
                frame_end: None,
                include_skin: None,
            },
        ] {
            let wire = bridge::request(&q).unwrap();
            assert!(wire.starts_with(&MAGIC));
            let mut body = wire[4..].to_vec();
            let decoded = bridge::decode(&body).unwrap().unwrap();
            assert_eq!(decoded.requires_control(), q.requires_control());
            assert_eq!(json!(decoded), json!(q));
            body[1] = 1 + b[3] % 254;
            assert!(bridge::decode(&body).is_err());
        }
        let header = json!({"png_bytes":b.len(),"camera":session()});
        let mut prefix = bridge::prefix(&header).unwrap();
        assert_eq!(bridge::read(&mut prefix.as_slice()).unwrap(), header);
        prefix[8] ^= 1;
        assert!(bridge::read(&mut prefix.as_slice()).is_err());
    })
    .seed(0x424b5531)
    .property_id("P-MUX-2")
    .title("BKU1 bridge preserves query semantics, routing restrictions and raw lengths")
    .check();
}

/// Exercise QUIC's actual send and receive queues. Keep the request halves
/// open until the generated ordering has been enqueued; complete streams in
/// reverse and check the payload against its stream id, not completion order.
#[tear_pbt::test(profile = "pr")]
fn interleaved_quic_streams() {
    use ba_farm::{endpoint::Network, iroh::SecretKey, wire::ALPN};
    use std::time::Duration;
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (_a, _b, client, server) = runtime.block_on(async {
        let network = Network {
            loopback: true,
            ..Default::default()
        };
        let a = network.bind(SecretKey::generate()).await.unwrap();
        let b = network.bind(SecretKey::generate()).await.unwrap();
        b.set_alpns(vec![ALPN.to_vec()]);
        let (c, s) = tokio::join!(a.connect(network.address(&b).unwrap(), ALPN), async {
            b.accept().await.unwrap().await
        });
        (a, b, c.unwrap(), s.unwrap())
    });
    property(r#gen::vec(r#gen::u8_range(0..=255), 8..=32), |_, trace| {
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let limiter = ChannelLimiter::default();
                let mut held = Vec::new();
                for &b in &trace {
                    let class = [Control, Interactive, Output, Bulk][usize::from(b % 4)];
                    let Ok(slot) = limiter.acquire(class) else {
                        continue;
                    };
                    let mut tx = if matches!(class, Control | Interactive | Output) {
                        client.open_bi().await.unwrap().0
                    } else {
                        client.open_uni().await.unwrap()
                    };
                    class.apply(&tx).unwrap();
                    assert_eq!(tx.priority().unwrap(), class.priority());
                    tx.write_all(&[b]).await.unwrap();
                    let rx = if matches!(class, Control | Interactive | Output) {
                        server.accept_bi().await.unwrap().1
                    } else {
                        server.accept_uni().await.unwrap()
                    };
                    assert_eq!(tx.id(), rx.id());
                    held.push((tx, rx, b, slot));
                }
                for (mut tx, mut rx, b, _slot) in held.into_iter().rev() {
                    tx.write_all(&trace).await.unwrap();
                    tx.finish().unwrap();
                    let bytes = rx.read_to_end(trace.len() + 1).await.unwrap();
                    assert_eq!(bytes[0], b);
                    assert_eq!(&bytes[1..], trace.as_slice());
                }
            })
            .await
            .unwrap();
        });
    })
    .seed(0x51554943)
    .property_id("P-MUX-3")
    .title("interleaved live QUIC streams retain class priority and isolate payloads")
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}
