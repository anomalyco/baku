//! Authenticated 1-hop peer-to-peer mesh relay fallback.
//!
//! Security & anti-DoS guarantees:
//! * Strictly 1 hop: `hop_count` MUST equal `1`. Relay peers NEVER dial another
//!   peer; they ONLY forward to Home on dedicated `MESH_UPSTREAM_ALPN`.
//! * Authorization: requires a live, non-revoked, Home-signed `SwarmGrant`
//!   naming both the relay peer and the source peer for the exact `run`.
//! * End-to-end cryptographic integrity: Worker B sends a fresh 32-byte
//!   `worker_hello_nonce` first (preventing offline challenge replay), Home and
//!   Worker B complete mutual Ed25519 authentication, and every control/chunk
//!   frame is signed with Ed25519 over `blake3(payload)` bound to
//!   `(session_id, direction, seq)`.
//! * Cancellation-safe framing: `MeshChannel::recv_msg` buffers partial reads
//!   internally so `tokio::select!` against heartbeats/cancel never loses bytes.
//! * Bounded resources: per-peer dedup, global semaphore (`MAX_PEERS`), O(1)
//!   64 KiB pipe buffer, authoritative `MAX_MESH_SESSION_BYTES` enforced on BOTH
//!   `MeshChannel` and `pump_1hop`, idle timeout, and instant stream reset on
//!   `SwarmGrant` revocation.
use crate::{
    Hash, Id, Unit, random, sha256,
    wire::{MAX_RESULT_BYTES, Reason},
};
use anyhow::{Context, Result, ensure};
use iroh::{
    EndpointId, SecretKey, Signature,
    endpoint::{RecvStream, SendStream},
};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    time::timeout,
};

/// Dedicated ALPN exposed by workers on `seed_router()` for 1-hop mesh bridging.
pub const MESH_ALPN: &[u8] = b"baku/mesh-relay/1";

/// Dedicated ALPN exposed by Home's `Router` for 1-hop mesh upstream tunnels
/// (completely isolated from control & `BKU1` watch/edit multiplexing!).
pub const MESH_UPSTREAM_ALPN: &[u8] = b"baku/mesh-upstream/1";

/// Magic prefix on a 1-hop mesh upstream stream to Home.
pub const MESH_UPSTREAM_TAG: &[u8; 5] = b"BKMH1";

/// Strictly 1 hop: any other value is rejected at both relay and Home.
pub const MESH_HOP_COUNT: u8 = 1;
pub const MESH_VERSION: u8 = 1;

/// Maximum serialized payload per signed mesh frame (fits 512 KiB PNG chunk + metadata).
pub const MAX_MESH_FRAME_BYTES: usize = (1 << 20) + 8192;

/// Maximum PNG chunk slice size per `MeshMsg::Chunk`.
pub const MESH_CHUNK_BYTES: usize = 512 << 10;

/// Maximum aggregate bytes forwarded per 1-hop mesh tunnel (anti-amplification bound).
pub const MAX_MESH_SESSION_BYTES: u64 = 2 << 30;

/// Bounded forwarding buffer size (O(1) RAM per relayed peer).
pub const MESH_PIPE_BUF: usize = 64 << 10;

pub const MESH_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
pub const MESH_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

const DOMAIN_HOME_CHALLENGE: &[u8] = b"baku/mesh-home-challenge/v1\0";
const DOMAIN_WORKER_AUTH: &[u8] = b"baku/mesh-worker-auth/v1\0";
const DOMAIN_SESSION_ID: &[u8] = b"baku/mesh-session/v1\0";
const DOMAIN_FRAME: &[u8] = b"baku/mesh-frame/v1\0";
const FRAME_HDR_LEN: usize = 4 + 8 + 64;
const FRAME_SIGN_LEN: usize = DOMAIN_FRAME.len() + 32 + 1 + 8 + 32;

const DIR_HOME_TO_WORKER: u8 = 1;
const DIR_WORKER_TO_HOME: u8 = 2;

/// First fixed header written by partitioned Worker B to sibling Relay Peer A.
/// Fixed size: 1 (version) + 1 (hop_count) + 16 (run) + 64 (grant_sig) = 82 bytes.
pub const MESH_HELLO_LEN: usize = 82;

/// Fixed upstream header written by Relay Peer A to Home on `MESH_UPSTREAM_ALPN`.
/// Fixed size: 5 (tag) + 1 (version) + 1 (hop_count) + 16 (run) + 32 (source) + 64 (grant_sig) = 119 bytes.
pub const MESH_UPSTREAM_LEN: usize = 119;

#[derive(Clone, Copy, Debug)]
pub struct MeshHello {
    pub version: u8,
    pub hop_count: u8,
    pub run: Id,
    pub grant_sig: [u8; 64],
}

impl MeshHello {
    pub fn encode(&self) -> [u8; MESH_HELLO_LEN] {
        let mut out = [0u8; MESH_HELLO_LEN];
        out[0] = self.version;
        out[1] = self.hop_count;
        out[2..18].copy_from_slice(&self.run);
        out[18..82].copy_from_slice(&self.grant_sig);
        out
    }

    pub fn decode(bytes: &[u8; MESH_HELLO_LEN]) -> Result<Self> {
        let version = bytes[0];
        let hop_count = bytes[1];
        ensure!(version == MESH_VERSION, "unsupported mesh version");
        ensure!(hop_count == MESH_HOP_COUNT, "invalid mesh hop count");
        let mut run = [0u8; 16];
        run.copy_from_slice(&bytes[2..18]);
        let mut grant_sig = [0u8; 64];
        grant_sig.copy_from_slice(&bytes[18..82]);
        Ok(Self {
            version,
            hop_count,
            run,
            grant_sig,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeshUpstreamHeader {
    pub version: u8,
    pub hop_count: u8,
    pub run: Id,
    pub source: EndpointId,
    pub grant_sig: [u8; 64],
}

impl MeshUpstreamHeader {
    pub fn encode(&self) -> [u8; MESH_UPSTREAM_LEN] {
        let mut out = [0u8; MESH_UPSTREAM_LEN];
        out[0..5].copy_from_slice(MESH_UPSTREAM_TAG);
        out[5] = self.version;
        out[6] = self.hop_count;
        out[7..23].copy_from_slice(&self.run);
        out[23..55].copy_from_slice(self.source.as_bytes());
        out[55..119].copy_from_slice(&self.grant_sig);
        out
    }

    pub fn decode(bytes: &[u8; MESH_UPSTREAM_LEN]) -> Result<Self> {
        ensure!(&bytes[0..5] == MESH_UPSTREAM_TAG, "invalid mesh upstream tag");
        let version = bytes[5];
        let hop_count = bytes[6];
        ensure!(version == MESH_VERSION, "unsupported mesh version");
        ensure!(hop_count == MESH_HOP_COUNT, "invalid mesh hop count");
        let mut run = [0u8; 16];
        run.copy_from_slice(&bytes[7..23]);
        let mut peer_bytes = [0u8; 32];
        peer_bytes.copy_from_slice(&bytes[23..55]);
        let source = EndpointId::from_bytes(&peer_bytes).context("invalid source peer id")?;
        let mut grant_sig = [0u8; 64];
        grant_sig.copy_from_slice(&bytes[55..119]);
        Ok(Self {
            version,
            hop_count,
            run,
            source,
            grant_sig,
        })
    }
}

/// Application messages carried end-to-end signed over a 1-hop mesh tunnel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshMsg {
    Ping {
        nonce: u64,
    },
    Pong {
        nonce: u64,
    },
    FlushFrame {
        run: Id,
        offer: Id,
        attempt: Id,
        ordinal: u32,
        frame: i32,
        profile: Hash,
        w: u32,
        h: u32,
        len: u64,
        sha256: Hash,
        timing_ms: u64,
        outbox_remaining: u32,
    },
    NeedChunks {
        attempt: Id,
        ordinal: u32,
    },
    Chunk {
        attempt: Id,
        ordinal: u32,
        offset: u64,
        data: Vec<u8>,
    },
    Committed {
        attempt: Id,
        ordinal: u32,
        sha256: Hash,
    },
    FlushDiscard {
        attempt: Id,
        ordinal: u32,
        reason_code: u8,
    },
    RequestWork {
        offer: Id,
        outbox_frames: u32,
    },
    Lease {
        run: Id,
        offer: Id,
        attempt: Id,
        units: Vec<MeshUnit>,
        ttl_ms: u32,
    },
    Started {
        attempt: Id,
        profile: Hash,
    },
    Renew {
        attempt: Id,
        ttl_ms: u32,
    },
    Yield {
        attempt: Id,
        reason_code: u8,
    },
    Failed {
        attempt: Id,
        reason_code: u8,
    },
    Cancel {
        run: Id,
        attempt: Option<Id>,
    },
    Release {
        offer: Id,
    },
    UpgradeDirect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshUnit {
    pub ordinal: u32,
    pub frame: i32,
    pub recipe_index: u32,
}

impl From<Unit> for MeshUnit {
    fn from(u: Unit) -> Self {
        Self {
            ordinal: u.ordinal,
            frame: u.frame,
            recipe_index: u.recipe_index,
        }
    }
}

impl From<MeshUnit> for Unit {
    fn from(u: MeshUnit) -> Self {
        Self {
            ordinal: u.ordinal,
            frame: u.frame,
            recipe_index: u.recipe_index,
        }
    }
}

impl MeshMsg {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::FlushFrame {
                w, h, len, timing_ms, ..
            } => {
                ensure!(
                    *w > 0
                        && *h > 0
                        && *w <= ba_protocol::farm::MAX_SIDE
                        && *h <= ba_protocol::farm::MAX_SIDE
                        && u64::from(*w) * u64::from(*h) <= crate::wire::MAX_PIXELS
                        && (1..=MAX_RESULT_BYTES).contains(len)
                        && *timing_ms <= 600_000,
                    "invalid mesh flush frame metadata"
                );
            }
            Self::Chunk { data, .. } => {
                ensure!(
                    !data.is_empty() && data.len() <= MESH_CHUNK_BYTES,
                    "invalid mesh chunk size"
                );
            }
            Self::Lease { units, ttl_ms, .. } => {
                ensure!(
                    (1..=crate::wire::MAX_UNITS).contains(&units.len()) && *ttl_ms > 0,
                    "invalid mesh lease"
                );
                for pair in units.windows(2) {
                    ensure!(
                        pair[0].ordinal.checked_add(1) == Some(pair[1].ordinal),
                        "non-contiguous mesh lease"
                    );
                }
            }
            Self::FlushDiscard { reason_code, .. }
            | Self::Yield { reason_code, .. }
            | Self::Failed { reason_code, .. } => {
                ensure!(
                    Reason::from_code(*reason_code).is_some(),
                    "unknown mesh reason code"
                );
            }
            _ => {}
        }
        Ok(())
    }
}

fn home_challenge_msg(
    run: Id,
    source: EndpointId,
    relay: EndpointId,
    epoch: u64,
    worker_hello_nonce: &[u8; 32],
    home_nonce: &[u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(DOMAIN_HOME_CHALLENGE.len() + 16 + 32 + 32 + 8 + 32 + 32);
    out.extend_from_slice(DOMAIN_HOME_CHALLENGE);
    out.extend_from_slice(&run);
    out.extend_from_slice(source.as_bytes());
    out.extend_from_slice(relay.as_bytes());
    out.extend_from_slice(&epoch.to_be_bytes());
    out.extend_from_slice(worker_hello_nonce);
    out.extend_from_slice(home_nonce);
    out
}

#[allow(clippy::too_many_arguments)]
fn compute_session_id(
    run: Id,
    home: EndpointId,
    source: EndpointId,
    relay: EndpointId,
    epoch: u64,
    worker_hello_nonce: &[u8; 32],
    home_nonce: &[u8; 32],
    worker_nonce: &[u8; 32],
) -> Hash {
    let mut buf = Vec::with_capacity(DOMAIN_SESSION_ID.len() + 16 + 32 * 6 + 8);
    buf.extend_from_slice(DOMAIN_SESSION_ID);
    buf.extend_from_slice(&run);
    buf.extend_from_slice(home.as_bytes());
    buf.extend_from_slice(source.as_bytes());
    buf.extend_from_slice(relay.as_bytes());
    buf.extend_from_slice(&epoch.to_be_bytes());
    buf.extend_from_slice(worker_hello_nonce);
    buf.extend_from_slice(home_nonce);
    buf.extend_from_slice(worker_nonce);
    sha256(&buf)
}

fn worker_auth_msg(session_id: &Hash, profile: &Hash) -> Vec<u8> {
    let mut out = Vec::with_capacity(DOMAIN_WORKER_AUTH.len() + 64);
    out.extend_from_slice(DOMAIN_WORKER_AUTH);
    out.extend_from_slice(session_id);
    out.extend_from_slice(profile);
    out
}

fn frame_signing_input(
    session_id: &Hash,
    direction: u8,
    seq: u64,
    payload: &[u8],
) -> [u8; FRAME_SIGN_LEN] {
    let payload_hash = blake3::hash(payload);
    let mut buf = [0u8; FRAME_SIGN_LEN];
    let dlen = DOMAIN_FRAME.len();
    buf[..dlen].copy_from_slice(DOMAIN_FRAME);
    buf[dlen..dlen + 32].copy_from_slice(session_id);
    buf[dlen + 32] = direction;
    buf[dlen + 33..dlen + 41].copy_from_slice(&seq.to_be_bytes());
    buf[dlen + 41..dlen + 73].copy_from_slice(payload_hash.as_bytes());
    buf
}

/// End-to-end Ed25519-authenticated, cancellation-safe bidirectional message
/// channel over an untrusted 1-hop peer relay pipe.
pub struct MeshChannel<R, W> {
    recv: R,
    send: W,
    recv_buf: Vec<u8>,
    local_key: SecretKey,
    remote_id: EndpointId,
    session_id: Hash,
    send_dir: u8,
    recv_dir: u8,
    send_seq: u64,
    recv_seq: u64,
    bytes_transferred: u64,
    pub epoch: u64,
    pub remote_profile: Hash,
}

impl<R: AsyncRead + Unpin, W: AsyncWrite + Unpin> MeshChannel<R, W> {
    /// Home-side end-to-end handshake over the 1-hop pipe opened by `relay`.
    /// Reads Worker B's fresh `worker_hello_nonce` first to prevent offline
    /// challenge replay by a compromised relay peer.
    pub async fn accept_home(
        mut recv: R,
        mut send: W,
        home_key: SecretKey,
        run: Id,
        source: EndpointId,
        relay: EndpointId,
        epoch: u64,
    ) -> Result<Self> {
        ensure!(epoch >= 1, "mesh epoch must be nonzero");
        let home_id = home_key.public();

        let mut worker_hello_nonce = [0u8; 32];
        timeout(
            MESH_HANDSHAKE_TIMEOUT,
            recv.read_exact(&mut worker_hello_nonce),
        )
        .await
        .context("mesh worker nonce timeout")??;

        let home_nonce: [u8; 32] = random();
        let challenge = home_challenge_msg(
            run,
            source,
            relay,
            epoch,
            &worker_hello_nonce,
            &home_nonce,
        );
        let sig = home_key.sign(&challenge).to_bytes();

        let mut out = [0u8; 105];
        out[0] = MESH_VERSION;
        out[1..9].copy_from_slice(&epoch.to_be_bytes());
        out[9..41].copy_from_slice(&home_nonce);
        out[41..105].copy_from_slice(&sig);
        timeout(MESH_HANDSHAKE_TIMEOUT, async {
            send.write_all(&out).await?;
            send.flush().await
        })
        .await
        .context("mesh challenge write timeout")??;

        let mut reply = [0u8; 128];
        timeout(MESH_HANDSHAKE_TIMEOUT, recv.read_exact(&mut reply))
            .await
            .context("mesh auth read timeout")??;
        let mut worker_nonce = [0u8; 32];
        worker_nonce.copy_from_slice(&reply[0..32]);
        let mut remote_profile = [0u8; 32];
        remote_profile.copy_from_slice(&reply[32..64]);
        let mut worker_sig = [0u8; 64];
        worker_sig.copy_from_slice(&reply[64..128]);

        let session_id = compute_session_id(
            run,
            home_id,
            source,
            relay,
            epoch,
            &worker_hello_nonce,
            &home_nonce,
            &worker_nonce,
        );
        let auth_input = worker_auth_msg(&session_id, &remote_profile);
        source
            .verify(&auth_input, &Signature::from_bytes(&worker_sig))
            .context("invalid worker mesh authentication signature")?;

        Ok(Self {
            recv,
            send,
            recv_buf: Vec::new(),
            local_key: home_key,
            remote_id: source,
            session_id,
            send_dir: DIR_HOME_TO_WORKER,
            recv_dir: DIR_WORKER_TO_HOME,
            send_seq: 1,
            recv_seq: 1,
            bytes_transferred: 0,
            epoch,
            remote_profile,
        })
    }

    /// Worker-side end-to-end handshake through sibling `relay` to pinned `home_id`.
    pub async fn connect_worker(
        mut recv: R,
        mut send: W,
        worker_key: SecretKey,
        home_id: EndpointId,
        relay: EndpointId,
        run: Id,
        profile: Hash,
    ) -> Result<Self> {
        let source = worker_key.public();

        let worker_hello_nonce: [u8; 32] = random();
        timeout(MESH_HANDSHAKE_TIMEOUT, async {
            send.write_all(&worker_hello_nonce).await?;
            send.flush().await
        })
        .await
        .context("mesh worker nonce write timeout")??;

        let mut incoming = [0u8; 105];
        timeout(MESH_HANDSHAKE_TIMEOUT, recv.read_exact(&mut incoming))
            .await
            .context("mesh challenge read timeout")??;
        ensure!(incoming[0] == MESH_VERSION, "unsupported mesh version");
        let epoch = u64::from_be_bytes(incoming[1..9].try_into().unwrap());
        ensure!(epoch >= 1, "zero mesh epoch");
        let mut home_nonce = [0u8; 32];
        home_nonce.copy_from_slice(&incoming[9..41]);
        let mut home_sig = [0u8; 64];
        home_sig.copy_from_slice(&incoming[41..105]);

        let challenge = home_challenge_msg(
            run,
            source,
            relay,
            epoch,
            &worker_hello_nonce,
            &home_nonce,
        );
        home_id
            .verify(&challenge, &Signature::from_bytes(&home_sig))
            .context("invalid home mesh challenge signature")?;

        let worker_nonce: [u8; 32] = random();
        let session_id = compute_session_id(
            run,
            home_id,
            source,
            relay,
            epoch,
            &worker_hello_nonce,
            &home_nonce,
            &worker_nonce,
        );
        let auth_input = worker_auth_msg(&session_id, &profile);
        let worker_sig = worker_key.sign(&auth_input).to_bytes();

        let mut reply = [0u8; 128];
        reply[0..32].copy_from_slice(&worker_nonce);
        reply[32..64].copy_from_slice(&profile);
        reply[64..128].copy_from_slice(&worker_sig);
        timeout(MESH_HANDSHAKE_TIMEOUT, async {
            send.write_all(&reply).await?;
            send.flush().await
        })
        .await
        .context("mesh auth write timeout")??;

        Ok(Self {
            recv,
            send,
            recv_buf: Vec::new(),
            local_key: worker_key,
            remote_id: home_id,
            session_id,
            send_dir: DIR_WORKER_TO_HOME,
            recv_dir: DIR_HOME_TO_WORKER,
            send_seq: 1,
            recv_seq: 1,
            bytes_transferred: 0,
            epoch,
            remote_profile: [0; 32],
        })
    }

    fn charge_session(&mut self, bytes: u64) -> Result<()> {
        let next = self
            .bytes_transferred
            .checked_add(bytes)
            .filter(|&n| n <= MAX_MESH_SESSION_BYTES)
            .context("mesh session byte cap exceeded")?;
        self.bytes_transferred = next;
        Ok(())
    }

    /// Sign and write one framed message.
    pub async fn send_msg(&mut self, msg: &MeshMsg) -> Result<()> {
        msg.validate()?;
        let payload = postcard::to_allocvec(msg)?;
        ensure!(
            (1..=MAX_MESH_FRAME_BYTES).contains(&payload.len()),
            "mesh frame exceeds limit"
        );
        self.charge_session((FRAME_HDR_LEN + payload.len()) as u64)?;
        let seq = self.send_seq;
        let sign_input = frame_signing_input(&self.session_id, self.send_dir, seq, &payload);
        let sig = self.local_key.sign(&sign_input).to_bytes();

        let mut header = [0u8; FRAME_HDR_LEN];
        header[0..4].copy_from_slice(&u32::try_from(payload.len())?.to_be_bytes());
        header[4..12].copy_from_slice(&seq.to_be_bytes());
        header[12..FRAME_HDR_LEN].copy_from_slice(&sig);

        timeout(MESH_IDLE_TIMEOUT, async {
            self.send.write_all(&header).await?;
            self.send.write_all(&payload).await?;
            self.send.flush().await
        })
        .await
        .context("mesh send timeout")??;

        self.send_seq = seq.checked_add(1).context("mesh send seq overflow")?;
        Ok(())
    }

    /// Cancellation-safe read and cryptographic verification of one framed message.
    /// Safe to use directly inside `tokio::select!` alongside heartbeats/cancel.
    pub async fn recv_msg(&mut self) -> Result<MeshMsg> {
        let mut scratch = [0u8; 16 << 10];
        loop {
            if self.recv_buf.len() >= FRAME_HDR_LEN {
                let len = u32::from_be_bytes(self.recv_buf[0..4].try_into().unwrap()) as usize;
                ensure!(
                    (1..=MAX_MESH_FRAME_BYTES).contains(&len),
                    "invalid mesh frame length {len}"
                );
                let total = FRAME_HDR_LEN + len;
                if self.recv_buf.len() >= total {
                    let seq = u64::from_be_bytes(self.recv_buf[4..12].try_into().unwrap());
                    ensure!(
                        seq == self.recv_seq,
                        "mesh sequence mismatch: got {seq}, expected {}",
                        self.recv_seq
                    );
                    let mut sig = [0u8; 64];
                    sig.copy_from_slice(&self.recv_buf[12..FRAME_HDR_LEN]);
                    let payload = &self.recv_buf[FRAME_HDR_LEN..total];
                    let sign_input =
                        frame_signing_input(&self.session_id, self.recv_dir, seq, payload);
                    self.remote_id
                        .verify(&sign_input, &Signature::from_bytes(&sig))
                        .context("mesh frame signature verification failed")?;
                    let msg: MeshMsg =
                        postcard::from_bytes(payload).context("invalid mesh message")?;
                    msg.validate()?;
                    self.recv_buf.drain(..total);
                    if self.recv_buf.is_empty() && self.recv_buf.capacity() > (256 << 10) {
                        self.recv_buf = Vec::new();
                    }
                    self.charge_session(total as u64)?;
                    self.recv_seq = seq.checked_add(1).context("mesh recv seq overflow")?;
                    return Ok(msg);
                }
            }
            let n = timeout(MESH_IDLE_TIMEOUT, self.recv.read(&mut scratch))
                .await
                .context("mesh recv timeout")??;
            ensure!(n > 0, "mesh stream closed");
            self.recv_buf.extend_from_slice(&scratch[..n]);
            ensure!(
                self.recv_buf.len() <= FRAME_HDR_LEN + MAX_MESH_FRAME_BYTES,
                "mesh receive buffer overflow"
            );
        }
    }
}

/// Bounded O(1)-memory bidirectional byte pump used by a 1-hop relay peer.
/// Enforces `MAX_MESH_SESSION_BYTES`, `MESH_IDLE_TIMEOUT`, exits immediately
/// when either direction finishes/errors OR `stop` resolves (revocation), and
/// resets both QUIC streams immediately on abort.
pub(crate) async fn pump_1hop(
    mut peer_rx: RecvStream,
    mut peer_tx: SendStream,
    mut home_rx: RecvStream,
    mut home_tx: SendStream,
    stop: impl std::future::Future<Output = ()>,
) {
    let half_budget = MAX_MESH_SESSION_BYTES / 2;
    let up = copy_bounded(&mut peer_rx, &mut home_tx, half_budget);
    let down = copy_bounded(&mut home_rx, &mut peer_tx, half_budget);
    let aborted = tokio::select! {
        biased;
        _ = stop => true,
        res = async { tokio::try_join!(up, down) } => res.is_err(),
    };
    if aborted {
        let _ = peer_tx.reset(1u32.into());
        let _ = peer_rx.stop(1u32.into());
        let _ = home_tx.reset(1u32.into());
        let _ = home_rx.stop(1u32.into());
    } else {
        let _ = peer_tx.finish();
        let _ = home_tx.finish();
    }
}

async fn copy_bounded(rx: &mut RecvStream, tx: &mut SendStream, limit: u64) -> Result<()> {
    let mut buf = vec![0u8; MESH_PIPE_BUF];
    let mut total = 0u64;
    loop {
        let read = timeout(MESH_IDLE_TIMEOUT, rx.read(&mut buf)).await??;
        let Some(n) = read else {
            let _ = tx.finish();
            return Ok(());
        };
        total = total
            .checked_add(n as u64)
            .filter(|&v| v <= limit)
            .context("mesh relay byte limit exceeded")?;
        timeout(MESH_IDLE_TIMEOUT, tx.write_all(&buf[..n])).await??;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    #[test]
    fn mesh_hello_and_upstream_reject_multi_hop() -> Result<()> {
        let run = [7; 16];
        let sig = [9; 64];
        let hello = MeshHello {
            version: MESH_VERSION,
            hop_count: 1,
            run,
            grant_sig: sig,
        };
        let mut raw = hello.encode();
        assert_eq!(MeshHello::decode(&raw)?.hop_count, 1);
        raw[1] = 2;
        assert!(MeshHello::decode(&raw).is_err());
        raw[1] = 0;
        assert!(MeshHello::decode(&raw).is_err());

        let source = SecretKey::generate().public();
        let up = MeshUpstreamHeader {
            version: MESH_VERSION,
            hop_count: 1,
            run,
            source,
            grant_sig: sig,
        };
        let mut uraw = up.encode();
        assert_eq!(MeshUpstreamHeader::decode(&uraw)?.source, source);
        uraw[6] = 2;
        assert!(MeshUpstreamHeader::decode(&uraw).is_err());
        uraw[6] = 1;
        uraw[0] ^= 1;
        assert!(MeshUpstreamHeader::decode(&uraw).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn end_to_end_mesh_channel_rejects_tampered_bytes_and_survives_select_cancel() -> Result<()> {
        let home_key = SecretKey::generate();
        let worker_key = SecretKey::generate();
        let relay_id = SecretKey::generate().public();
        let run = [3; 16];
        let profile = [5; 32];

        let (home_io, worker_io) = duplex(128 << 10);
        let (home_r, home_w) = tokio::io::split(home_io);
        let (worker_r, worker_w) = tokio::io::split(worker_io);

        let (mut h_ch, mut w_ch) = tokio::try_join!(
            MeshChannel::accept_home(
                home_r,
                home_w,
                home_key.clone(),
                run,
                worker_key.public(),
                relay_id,
                42,
            ),
            MeshChannel::connect_worker(
                worker_r,
                worker_w,
                worker_key.clone(),
                home_key.public(),
                relay_id,
                run,
                profile,
            )
        )?;
        assert_eq!(h_ch.epoch, 42);
        assert_eq!(w_ch.epoch, 42);
        assert_eq!(h_ch.remote_profile, profile);

        // Regression test: cancelling `recv_msg` mid-frame inside `tokio::select!`
        // MUST NOT corrupt framing!
        let chunk = MeshMsg::Chunk {
            attempt: [8; 16],
            ordinal: 2,
            offset: 0,
            data: vec![11; 2048],
        };
        let mut tick = tokio::time::interval(Duration::from_millis(5));
        tick.tick().await;
        let send_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            w_ch.send_msg(&chunk).await?;
            Ok::<_, anyhow::Error>((w_ch, chunk))
        });
        let received = loop {
            tokio::select! {
                biased;
                _ = tick.tick() => continue,
                msg = h_ch.recv_msg() => break msg?,
            }
        };
        let (_w_ch, expected) = send_task.await??;
        assert_eq!(received, expected);

        // Malicious relay flipping 1 byte of payload in flight MUST be rejected!
        let (h2_io, mut mitm_w_side) = duplex(128 << 10);
        let (mut mitm_h_side, w2_io) = duplex(128 << 10);
        let (h2_r, h2_w) = tokio::io::split(h2_io);
        let (w2_r, w2_w) = tokio::io::split(w2_io);

        let mitm = tokio::spawn(async move {
            let mut w_hello = [0u8; 32];
            mitm_h_side.read_exact(&mut w_hello).await?;
            mitm_w_side.write_all(&w_hello).await?;
            let mut h_chal = [0u8; 105];
            mitm_w_side.read_exact(&mut h_chal).await?;
            mitm_h_side.write_all(&h_chal).await?;
            let mut w_auth = [0u8; 128];
            mitm_h_side.read_exact(&mut w_auth).await?;
            mitm_w_side.write_all(&w_auth).await?;

            let mut hdr = [0u8; FRAME_HDR_LEN];
            mitm_h_side.read_exact(&mut hdr).await?;
            let len = u32::from_be_bytes(hdr[0..4].try_into().unwrap()) as usize;
            let mut body = vec![0u8; len];
            mitm_h_side.read_exact(&mut body).await?;
            let last = body.len() - 1;
            body[last] ^= 0x01;
            mitm_w_side.write_all(&hdr).await?;
            mitm_w_side.write_all(&body).await?;
            Ok::<_, anyhow::Error>(())
        });

        let (mut h2, mut w2) = tokio::try_join!(
            MeshChannel::accept_home(
                h2_r,
                h2_w,
                home_key.clone(),
                run,
                worker_key.public(),
                relay_id,
                43,
            ),
            MeshChannel::connect_worker(
                w2_r,
                w2_w,
                worker_key.clone(),
                home_key.public(),
                relay_id,
                run,
                profile,
            )
        )?;
        w2.send_msg(&expected).await?;
        mitm.await??;
        assert!(
            h2.recv_msg().await.is_err(),
            "tampered chunk over mesh hop MUST be rejected by Ed25519 signature"
        );
        Ok(())
    }
}