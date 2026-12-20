//! Canonical BKU1 0xb0 farm watch payload (version 2).
//!
//! Field order and packed encoding match
//! `crates/ba-farm/src/broker/telemetry.rs` byte for byte. Documentation for
//! the complete wire layout lives in `binary.rs`.
use super::*;

pub const VERSION: u32 = 2;
pub const SECTION_NODES: u8 = 1;
pub const SECTION_LINKS: u8 = 2;
pub const SECTION_JOBS: u8 = 4;
pub const ALL_SECTIONS: u8 = SECTION_NODES | SECTION_LINKS | SECTION_JOBS;
pub const NO_NODE: u8 = u8::MAX;
pub const MAX_NODES: usize = 255;
pub const UNKNOWN_HEADROOM: u64 = u64::MAX;

record!(Node {
    id: String,
    label: String,
    role: String,
    cycles: String,
    state: String,
    path: String,
    congestion: String,
    active_job_session: String,
    provider: String,
    preset: String,
    last_error: String,
    leased_frames: Vec<i32>,
    verified_frames: u32,
    frame_ms_ema: u64,
    rtt_us: u64,
    rtt_baseline_us: u64,
    tx_bps: u64,
    rx_bps: u64,
    peer_tx_bps: u64,
    peer_rx_bps: u64,
    cache_used_bytes: u64,
    cache_budget_bytes: u64,
    cache_hit_bytes: u64,
    warm_remaining_s: u64,
    rate_micro_hr: u64,
    relay_peer_id: String,
    health_status: String,
    outbox_frames: u32,
    grace_remaining_s: u64
});
record!(Edge {
    from: u8,
    to: u8,
    kind: String,
    path: String,
    bytes_per_sec: u64,
    bytes_transferred: u64,
    bytes_total: u64,
    rtt_us: u64,
    congested: bool,
    active: bool
});
record!(Calibration {
    owner: u8,
    mae_milli: u32,
    max: u8,
    ok: bool
});
record!(Frame {
    number: i32,
    state: u8,
    owner: u8,
    ms: u32
});
record!(Job {
    session: String,
    scene_label: String,
    stage: String,
    verified: u32,
    total: u32,
    in_flight: u32,
    retries: u32,
    eta_s: u64,
    elapsed_s: u64,
    home_bytes_sent: u64,
    peer_bytes_transferred: u64,
    p2p_saved_bytes: u64,
    cache_hit_bytes: u64,
    fluid_sample_bytes: u64,
    output_bytes: u64,
    relay_bytes: u64,
    calibration: Vec<Calibration>,
    frames: Vec<Frame>
});

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Snapshot {
    pub active_pods: u32,
    pub hourly_micro: u64,
    pub spent_micro: u64,
    pub headroom_micro: Option<u64>,
    pub nodes: Vec<Node>,
    pub links: Vec<Edge>,
    pub jobs: Vec<Job>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Update {
    pub sequence: u64,
    pub active_pods: u32,
    pub hourly_micro: u64,
    pub spent_micro: u64,
    pub headroom_micro: Option<u64>,
    pub nodes: Option<Vec<Node>>,
    pub links: Option<Vec<Edge>>,
    pub jobs: Option<Vec<Job>>,
}

fn hash_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_node(node: &Node) -> Result<()> {
    check(hash_hex(&node.id))?;
    check(node.relay_peer_id.is_empty() || hash_hex(&node.relay_peer_id))?;
    check(matches!(
        node.health_status.as_str(),
        "healthy" | "unhealthy" | "terminated" | "unknown"
    ))
}

fn validate_owner(owner: u8, nodes: Option<&[Node]>) -> Result<()> {
    if owner != NO_NODE
        && let Some(nodes) = nodes
    {
        check((owner as usize) < nodes.len())?;
    }
    Ok(())
}

fn validate_links(nodes: Option<&[Node]>, links: &[Edge]) -> Result<()> {
    for edge in links {
        check(edge.from != NO_NODE && edge.to != NO_NODE)?;
        if let Some(nodes) = nodes {
            check((edge.from as usize) < nodes.len() && (edge.to as usize) < nodes.len())?;
        }
    }
    Ok(())
}

fn validate_jobs(nodes: Option<&[Node]>, jobs: &[Job]) -> Result<()> {
    for job in jobs {
        check(job.frames.iter().all(|frame| frame.state <= 3))?;
        for calibration in &job.calibration {
            validate_owner(calibration.owner, nodes)?;
        }
        for frame in &job.frames {
            validate_owner(frame.owner, nodes)?;
        }
    }
    Ok(())
}

fn validate_nodes(nodes: &[Node]) -> Result<()> {
    check(nodes.len() <= MAX_NODES)?;
    for node in nodes {
        validate_node(node)?;
    }
    Ok(())
}

impl Update {
    fn mask(&self) -> u8 {
        (u8::from(self.nodes.is_some()) * SECTION_NODES)
            | (u8::from(self.links.is_some()) * SECTION_LINKS)
            | (u8::from(self.jobs.is_some()) * SECTION_JOBS)
    }

    fn validate(&self) -> Result<()> {
        check(self.headroom_micro != Some(UNKNOWN_HEADROOM))?;
        let nodes = self.nodes.as_deref();
        if let Some(nodes) = nodes {
            validate_nodes(nodes)?;
        }
        validate_links(nodes, self.links.as_deref().unwrap_or_default())?;
        validate_jobs(nodes, self.jobs.as_deref().unwrap_or_default())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut e = super::Encoder::default();
        e.put(&VERSION)?;
        e.put(&self.sequence)?;
        e.put(&u32::from(self.mask()))?;
        e.put(&self.active_pods)?;
        e.put(&self.hourly_micro)?;
        e.put(&self.spent_micro)?;
        e.put(&self.headroom_micro.unwrap_or(UNKNOWN_HEADROOM))?;
        if let Some(nodes) = &self.nodes {
            e.put(nodes)?;
        }
        if let Some(links) = &self.links {
            e.put(links)?;
        }
        if let Some(jobs) = &self.jobs {
            e.put(jobs)?;
        }
        Ok(e.bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        check(bytes.len() <= HEADER)?;
        let mut input = bytes;
        let mut d = Decoder {
            input: &mut input,
            left: bytes.len(),
            items: MAX_ITEMS,
        };
        let version: u32 = d.get()?;
        check(version == VERSION)?;
        let sequence: u64 = d.get()?;
        let mask: u32 = d.get()?;
        check(mask <= u32::from(ALL_SECTIONS))?;
        let active_pods: u32 = d.get()?;
        let hourly_micro: u64 = d.get()?;
        let spent_micro: u64 = d.get()?;
        let headroom_micro = match d.get::<u64>()? {
            UNKNOWN_HEADROOM => None,
            value => Some(value),
        };
        let nodes = if mask & u32::from(SECTION_NODES) != 0 {
            Some(d.get::<Vec<Node>>()?)
        } else {
            None
        };
        let links = if mask & u32::from(SECTION_LINKS) != 0 {
            Some(d.get::<Vec<Edge>>()?)
        } else {
            None
        };
        let jobs = if mask & u32::from(SECTION_JOBS) != 0 {
            Some(d.get::<Vec<Job>>()?)
        } else {
            None
        };
        check(d.left == 0)?;
        let update = Self {
            sequence,
            active_pods,
            hourly_micro,
            spent_micro,
            headroom_micro,
            nodes,
            links,
            jobs,
        };
        update.validate()?;
        Ok(update)
    }
}

/// Accumulated state for one farm watch subscription. The first frame must
/// have sequence 0 and mask 7; later frames increment sequence by one and
/// replace only the sections present in their mask.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Watch {
    snapshot: Snapshot,
    sequence: Option<u64>,
}

impl Watch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    pub fn into_snapshot(self) -> Snapshot {
        self.snapshot
    }

    pub fn sequence(&self) -> Option<u64> {
        self.sequence
    }

    pub fn apply(&mut self, bytes: &[u8]) -> Result<&Snapshot> {
        let update = Update::decode(bytes)?;
        let sequence = update.sequence;
        match self.sequence {
            None => check(sequence == 0 && update.mask() == ALL_SECTIONS)?,
            Some(last) => check(last.checked_add(1) == Some(sequence))?,
        }
        // A replaced palette must also be valid for any retained indices.
        // Check before mutating; a heartbeat never copies the frame strip.
        let nodes = update.nodes.as_deref().unwrap_or(&self.snapshot.nodes);
        if update.nodes.is_some() != update.links.is_some() {
            validate_links(
                Some(nodes),
                update.links.as_deref().unwrap_or(&self.snapshot.links),
            )?;
        }
        if update.nodes.is_some() != update.jobs.is_some() {
            validate_jobs(
                Some(nodes),
                update.jobs.as_deref().unwrap_or(&self.snapshot.jobs),
            )?;
        }
        self.snapshot.active_pods = update.active_pods;
        self.snapshot.hourly_micro = update.hourly_micro;
        self.snapshot.spent_micro = update.spent_micro;
        self.snapshot.headroom_micro = update.headroom_micro;
        if let Some(nodes) = update.nodes {
            self.snapshot.nodes = nodes;
        }
        if let Some(links) = update.links {
            self.snapshot.links = links;
        }
        if let Some(jobs) = update.jobs {
            self.snapshot.jobs = jobs;
        }
        self.sequence = Some(sequence);
        Ok(&self.snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{Call, Request, Response};

    const GOLDEN_HEX: &str = concat!(
        "02000000000000000000000007000000",
        "02000000d012130000000000d8b80500",
        "00000000ffffffffffffffff02000000",
        "40000000303132333435363738396162",
        "63646566303132333435363738396162",
        "63646566303132333435363738396162",
        "63646566303132333435363738396162",
        "6364656604000000486f6d6504000000",
        "686f6d65050000004f50544958040000",
        "0069646c65050000006c6f63616c0200",
        "00006f6b000000000000000000000000",
        "00000000000000000000000065000000",
        "00000000660000000000000067000000",
        "00000000680000000000000069000000",
        "000000006a000000000000006b000000",
        "000000006c000000000000006d000000",
        "000000006e000000000000006f000000",
        "00000000700000000000000000000000",
        "070000006865616c7468790000000000",
        "00000000000000400000006665646362",
        "61393837363534333231306665646362",
        "61393837363534333231306665646362",
        "61393837363534333231306665646362",
        "6139383736353433323130060000006d",
        "352e6c616e05000000636c6f75640500",
        "00004d4554414c0c0000007265636f6e",
        "6e656374696e67080000006d6573685f",
        "686f7008000000656c6576617465640a",
        "0000006368616f7338302d6c31060000",
        "0073747564696f070000007274783530",
        "39300e000000776f726b65725f6f6666",
        "6c696e650200000007000000feffffff",
        "04000000c900000000000000ca000000",
        "00000000cb00000000000000cc000000",
        "00000000cd00000000000000ce000000",
        "00000000cf00000000000000d0000000",
        "00000000d100000000000000d2000000",
        "00000000d300000000000000d4000000",
        "00000000400000006161616161616161",
        "61616161616161616161616161616161",
        "61616161616161616161616161616161",
        "61616161616161616161616161616161",
        "616161616161616107000000756e6b6e",
        "6f776e030000003b0000000000000002",
        "0000000100080000007032705f736565",
        "64060000006469726563740010000000",
        "00000000040000000000000020000000",
        "000000b0040000000000000101000108",
        "0000006d6573685f686f70080000006d",
        "6573685f686f70000000000000000000",
        "00000000000000000000000000000000",
        "000000000000000000010000000a0000",
        "006368616f7338302d6c31020000006c",
        "310600000072656e6465720100000018",
        "00000001000000020000000500000000",
        "0000000c00000000000000e78a000000",
        "00000000100000000000000010000000",
        "000000919d1300000000004000000000",
        "00000070110100000000000002000000",
        "00000002000000017b0000002001ff00",
        "000000ff000200000007000000010119",
        "030000feffffff02ff00000000",
    );

    fn from_hex(s: &str) -> Vec<u8> {
        fn digit(b: u8) -> u8 {
            match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                _ => panic!("not hex"),
            }
        }
        assert!(s.len().is_multiple_of(2));
        s.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| digit(p[0]) << 4 | digit(p[1]))
            .collect()
    }

    fn golden() -> Vec<u8> {
        let bytes = from_hex(GOLDEN_HEX);
        assert_eq!(bytes.len(), 989);
        bytes
    }

    fn snapshot() -> Snapshot {
        Snapshot {
            active_pods: 2,
            hourly_micro: 1_250_000,
            spent_micro: 375_000,
            headroom_micro: None,
            nodes: vec![
                Node {
                    id: "0123456789abcdef".repeat(4),
                    label: "Home".into(),
                    role: "home".into(),
                    cycles: "OPTIX".into(),
                    state: "idle".into(),
                    path: "local".into(),
                    congestion: "ok".into(),
                    active_job_session: String::new(),
                    provider: String::new(),
                    preset: String::new(),
                    last_error: String::new(),
                    leased_frames: vec![],
                    verified_frames: 0,
                    frame_ms_ema: 101,
                    rtt_us: 102,
                    rtt_baseline_us: 103,
                    tx_bps: 104,
                    rx_bps: 105,
                    peer_tx_bps: 106,
                    peer_rx_bps: 107,
                    cache_used_bytes: 108,
                    cache_budget_bytes: 109,
                    cache_hit_bytes: 110,
                    warm_remaining_s: 111,
                    rate_micro_hr: 112,
                    relay_peer_id: String::new(),
                    health_status: "healthy".into(),
                    outbox_frames: 0,
                    grace_remaining_s: 0,
                },
                Node {
                    id: "fedcba9876543210".repeat(4),
                    label: "m5.lan".into(),
                    role: "cloud".into(),
                    cycles: "METAL".into(),
                    state: "reconnecting".into(),
                    path: "mesh_hop".into(),
                    congestion: "elevated".into(),
                    active_job_session: "chaos80-l1".into(),
                    provider: "studio".into(),
                    preset: "rtx5090".into(),
                    last_error: "worker_offline".into(),
                    leased_frames: vec![7, -2],
                    verified_frames: 4,
                    frame_ms_ema: 201,
                    rtt_us: 202,
                    rtt_baseline_us: 203,
                    tx_bps: 204,
                    rx_bps: 205,
                    peer_tx_bps: 206,
                    peer_rx_bps: 207,
                    cache_used_bytes: 208,
                    cache_budget_bytes: 209,
                    cache_hit_bytes: 210,
                    warm_remaining_s: 211,
                    rate_micro_hr: 212,
                    relay_peer_id: "a".repeat(64),
                    health_status: "unknown".into(),
                    outbox_frames: 3,
                    grace_remaining_s: 59,
                },
            ],
            links: vec![
                Edge {
                    from: 1,
                    to: 0,
                    kind: "p2p_seed".into(),
                    path: "direct".into(),
                    bytes_per_sec: 4096,
                    bytes_transferred: 1024,
                    bytes_total: 8192,
                    rtt_us: 1200,
                    congested: true,
                    active: true,
                },
                Edge {
                    from: 0,
                    to: 1,
                    kind: "mesh_hop".into(),
                    path: "mesh_hop".into(),
                    bytes_per_sec: 0,
                    bytes_transferred: 0,
                    bytes_total: 0,
                    rtt_us: 0,
                    congested: false,
                    active: false,
                },
            ],
            jobs: vec![Job {
                session: "chaos80-l1".into(),
                scene_label: "l1".into(),
                stage: "render".into(),
                verified: 1,
                total: 24,
                in_flight: 1,
                retries: 2,
                eta_s: 5,
                elapsed_s: 12,
                home_bytes_sent: 35559,
                peer_bytes_transferred: 4096,
                p2p_saved_bytes: 4096,
                cache_hit_bytes: 1285521,
                fluid_sample_bytes: 64,
                output_bytes: 70000,
                relay_bytes: 512,
                calibration: vec![
                    Calibration {
                        owner: 1,
                        mae_milli: 123,
                        max: 32,
                        ok: true,
                    },
                    Calibration {
                        owner: NO_NODE,
                        mae_milli: 0,
                        max: 255,
                        ok: false,
                    },
                ],
                frames: vec![
                    Frame {
                        number: 7,
                        state: 1,
                        owner: 1,
                        ms: 793,
                    },
                    Frame {
                        number: -2,
                        state: 2,
                        owner: NO_NODE,
                        ms: 0,
                    },
                ],
            }],
        }
    }

    fn full(sequence: u64, snapshot: &Snapshot) -> Update {
        Update {
            sequence,
            active_pods: snapshot.active_pods,
            hourly_micro: snapshot.hourly_micro,
            spent_micro: snapshot.spent_micro,
            headroom_micro: snapshot.headroom_micro,
            nodes: Some(snapshot.nodes.clone()),
            links: Some(snapshot.links.clone()),
            jobs: Some(snapshot.jobs.clone()),
        }
    }

    #[test]
    fn golden_v2_full_frame_roundtrip() {
        let bytes = golden();
        let expected = snapshot();
        let update = full(0, &expected);
        assert_eq!(update.mask(), ALL_SECTIONS);
        assert_eq!(update.encode().unwrap(), bytes);
        assert_eq!(Update::decode(&bytes).unwrap(), update);

        let mut watch = Watch::new();
        assert_eq!(watch.apply(&bytes).unwrap(), &expected);
        assert_eq!(watch.sequence(), Some(0));
        assert_eq!(watch.snapshot(), &expected);
    }

    #[test]
    fn golden_v2_delta_preserves_unchanged_sections() {
        let delta = from_hex(concat!(
            "02000000010000000000000000000000",
            "010000000000000000000000d9b80500",
            "00000000e703000000000000",
        ));
        assert_eq!(delta.len(), 44);
        let update = Update::decode(&delta).unwrap();
        assert_eq!(update.sequence, 1);
        assert_eq!(update.mask(), 0);
        assert_eq!(update.active_pods, 1);
        assert_eq!(update.hourly_micro, 0);
        assert_eq!(update.spent_micro, 375_001);
        assert_eq!(update.headroom_micro, Some(999));
        assert!(update.nodes.is_none() && update.links.is_none() && update.jobs.is_none());
        assert_eq!(update.encode().unwrap(), delta);

        let expected = snapshot();
        let mut watch = Watch::new();
        watch.apply(&golden()).unwrap();
        let snap = watch.apply(&delta).unwrap();
        assert_eq!(snap.active_pods, 1);
        assert_eq!(snap.hourly_micro, 0);
        assert_eq!(snap.spent_micro, 375_001);
        assert_eq!(snap.headroom_micro, Some(999));
        assert_eq!(snap.nodes, expected.nodes);
        assert_eq!(snap.links, expected.links);
        assert_eq!(snap.jobs, expected.jobs);

        let links = Update {
            sequence: 2,
            active_pods: 1,
            spent_micro: 375_001,
            headroom_micro: Some(999),
            links: Some(expected.links.clone()),
            ..Update::default()
        };
        let encoded = links.encode().unwrap();
        assert_eq!(u32::from_le_bytes(encoded[12..16].try_into().unwrap()), 2);
        assert_eq!(Update::decode(&encoded).unwrap(), links);
        assert_eq!(
            watch.apply(&encoded).unwrap(),
            &Snapshot {
                active_pods: 1,
                hourly_micro: 0,
                spent_micro: 375_001,
                headroom_micro: Some(999),
                ..expected
            }
        );
    }

    #[test]
    fn malformed_frames_are_rejected() {
        let bytes = golden();
        for cut in 0..bytes.len() {
            assert!(Update::decode(&bytes[..cut]).is_err(), "cut {cut}");
        }
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(Update::decode(&bad).is_err());

        let mut bad = bytes.clone();
        bad[..4].copy_from_slice(&1u32.to_le_bytes());
        assert!(Update::decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[12..16].copy_from_slice(&8u32.to_le_bytes());
        assert!(Update::decode(&bad).is_err());
        let mut bad = bytes.clone();
        let pos = bad.windows(7).position(|w| w == b"healthy").unwrap();
        bad[pos + 6] = b'x';
        assert!(Update::decode(&bad).is_err());
        let mut bad = bytes.clone();
        let pos = bad
            .windows(16)
            .position(|w| w == b"0123456789abcdef")
            .unwrap();
        bad[pos] = b'g';
        assert!(Update::decode(&bad).is_err());
        let mut bad = bytes.clone();
        let pos = bad.windows(8).position(|w| w == b"p2p_seed").unwrap();
        bad[pos - 6 + 56] = 2; // congested bool
        assert!(Update::decode(&bad).is_err());
        let mut bad = bytes.clone();
        let marker = [7, 0, 0, 0, 1, 1, 0x19, 0x03, 0, 0];
        let pos = bad.windows(marker.len()).position(|w| w == marker).unwrap();
        bad[pos + 4] = 4; // frame state
        assert!(Update::decode(&bad).is_err());

        let expected = snapshot();
        let mut watch = Watch::new();
        watch.apply(&bytes).unwrap();
        let only_nodes = Update {
            sequence: 0,
            nodes: Some(expected.nodes.clone()),
            ..Update::default()
        };
        assert!(Watch::new().apply(&only_nodes.encode().unwrap()).is_err());
        let not_zero = full(1, &expected);
        assert!(Watch::new().apply(&not_zero.encode().unwrap()).is_err());
        let gap = Update {
            sequence: 2,
            ..Update::default()
        };
        assert!(watch.apply(&gap.encode().unwrap()).is_err());
        let drop_nodes = Update {
            sequence: 1,
            nodes: Some(Vec::new()),
            ..Update::default()
        };
        assert!(watch.apply(&drop_nodes.encode().unwrap()).is_err());
        assert_eq!(watch.snapshot(), &expected);
        assert_eq!(watch.sequence(), Some(0));

        let mut bad = full(0, &expected);
        bad.nodes.as_mut().unwrap()[0].id = "bad".into();
        assert!(bad.encode().is_err());
        let mut bad = full(0, &expected);
        bad.links.as_mut().unwrap()[0].from = NO_NODE;
        assert!(bad.encode().is_err());
        let mut bad = full(0, &expected);
        bad.jobs.as_mut().unwrap()[0].frames[0].state = 4;
        assert!(bad.encode().is_err());
        let mut bad = full(0, &expected);
        bad.headroom_micro = Some(UNKNOWN_HEADROOM);
        assert!(bad.encode().is_err());
    }

    #[test]
    fn farm_watch_call_accepts_peer_and_typed_payload() {
        let call = Call::FarmWatch {};
        let bytes = call.request(42, None, Some("m5.lan")).unwrap();
        assert_eq!(&bytes[..4], b"BKU1");
        assert_eq!(bytes[4], 0x30);
        assert_eq!(bytes[5], 2);
        let mut input = &bytes[4..];
        let request = Request::read(&mut input, 1024).unwrap();
        assert_eq!(request.id, 42);
        assert_eq!(request.peer.as_deref(), Some("m5.lan"));
        assert!(request.token.is_none());
        assert_eq!(request.call, call);
        assert!(call.accepts(0xb0));
        assert!(call.accepts(0x80));
        assert!(call.accepts(0x81));
        assert!(!call.accepts(0x82));

        let golden = golden();
        let frame = crate::binary::Frame {
            response: Response::FarmWatch {},
            meshes: vec![],
            buffers: vec![golden.clone()],
        };
        let mut wire = Vec::new();
        frame.write(&mut wire, 42).unwrap();
        let mut input = &wire[..];
        let decoded = crate::binary::Frame::read(&mut input, 42).unwrap();
        assert_eq!(decoded.response, Response::FarmWatch {});
        assert_eq!(decoded.buffers, vec![golden]);
    }
}
