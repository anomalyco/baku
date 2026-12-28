//! An input or return stream is useful only for the outstanding request on
//! this particular connection. A hash is never a read capability.
use crate::{
    Hash, Id, endpoint,
    link::Link,
    manifest::Chunk,
    wire::{self, Bulk, Kind, Message},
};
use anyhow::{Context, Result, ensure};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::time::timeout;

pub const MAX_SCENE: usize = crate::manifest::MAX_DATA as usize;

/// Hard offer ceiling (including disk work and peer fallback). Independent
/// progress deadlines below keep a trickle from pinning a window forever.
pub(crate) fn staging_ms(bytes: u64) -> u32 {
    180_000u64
        .saturating_add(bytes.div_ceil(1 << 20).saturating_mul(2500))
        .min(u32::MAX as u64) as u32
}
/// Per-block / per-ACK idle silence watchdog. Generous enough to survive a
/// transient 10–30 s network hiccup or router blip without aborting an active
/// transfer, while still expiring a genuinely dead or wedged peer.
const IDLE: Duration = Duration::from_secs(90);
const BLOCK: usize = 64 << 10;
const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
const MIN_COMPRESS_BYTES: usize = 256;
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// Maximum zstd window size accepted for a single bulk leaf (`MAX_BULK_LEAF` is 4 MiB).
const MAX_ZSTD_WINDOW: u64 = 8 << 20;

/// Compress a bulk payload with fast zstd when it strictly shrinks the wire
/// representation (including the 5-byte `[CODEC_ZSTD, wire_len: u32 LE]` prefix).
/// Returns `Some(compressed)` when zstd is worthwhile, or `None` to send raw.
fn maybe_compress_zstd(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < MIN_COMPRESS_BYTES || data.starts_with(&ZSTD_MAGIC) {
        return None;
    }
    let compressed = std::panic::catch_unwind(|| {
        ruzstd::encoding::compress_to_vec(data, ruzstd::encoding::CompressionLevel::Fastest)
    })
    .ok()?;
    if !compressed.is_empty() && compressed.len().saturating_add(5) < data.len() {
        Some(compressed)
    } else {
        None
    }
}

/// Decompress a zstd-framed bulk payload, strictly bounded to `expected_len`.
fn decompress_zstd(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let decoder = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(
        compressed,
        MAX_ZSTD_WINDOW,
    )
    .map_err(|e| anyhow::anyhow!("invalid zstd bulk payload: {e}"))?;
    let mut out = Vec::with_capacity(expected_len);
    decoder
        .take(expected_len as u64 + 1)
        .read_to_end(&mut out)
        .context("zstd bulk decode failed")?;
    ensure!(
        out.len() == expected_len,
        "zstd bulk decoded {} bytes, expected {expected_len}",
        out.len()
    );
    Ok(out)
}

/// Up to sixteen leaves (up to 64 MiB) per Need control round-trip so high-RTT
/// links keep the 4-stream bulk concurrency limit full without per-batch stalls.
pub(crate) const INPUT_WINDOW: usize = 16;
/// Application payload per run, shared by all relay lanes, offers and retries.
/// Unknown paths are charged as relay. Control frames and QUIC overhead are
/// not part of the bulk byte counter.
const MAX_RELAY_BYTES: u64 = 8 << 30;

#[derive(Debug)]
pub(crate) struct RelayBudget;

impl std::fmt::Display for RelayBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("relay budget exhausted")
    }
}

impl std::error::Error for RelayBudget {}

#[derive(Clone, Copy)]
pub(crate) struct Scope {
    pub run: Id,
    pub offer: Id,
    pub attempt: Option<Id>,
    pub ordinal: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct Credit {
    pub scope: Scope,
    pub kind: Kind,
    pub index: u32,
    pub request: u64,
}

impl Scope {
    pub fn at(self, kind: Kind, index: u32, request: u64) -> Credit {
        Credit {
            scope: self,
            kind,
            index,
            request,
        }
    }

    pub fn result(self, attempt: Id, ordinal: u32) -> Scope {
        Self {
            attempt: Some(attempt),
            ordinal: Some(ordinal),
            ..self
        }
    }
}

impl Credit {
    fn id(self) -> Id {
        let mut id = [0; 16];
        id[..8].copy_from_slice(&self.request.to_be_bytes());
        id[8..12].copy_from_slice(&self.index.to_be_bytes());
        id[12] = u8::from(self.scope.attempt.is_some());
        id
    }

    fn header(self, epoch: u64, chunk: Chunk) -> Bulk {
        let Scope {
            run,
            offer,
            attempt,
            ordinal,
        } = self.scope;
        Bulk {
            epoch,
            run,
            offer,
            attempt,
            ordinal,
            transfer_id: self.id(),
            kind: self.kind,
            index: self.index,
            len: chunk.len,
            sha256: chunk.sha256,
            blake3: chunk.blake3,
        }
    }
}

/// One window per direction. Home shares the run's relay counter across
/// offers; input and output counters describe only this offer.
#[derive(Default)]
pub(crate) struct Traffic {
    pub relay_bytes: Arc<AtomicU64>,
    /// Monotonic counter bumped on every payload block, header, or ACK so
    /// callers can enforce progress-based liveness with no wall-clock cap.
    pub progress: Arc<AtomicU64>,
    pub input: u64,
    pub output: u64,
    pub wire_input: u64,
    pub wire_output: u64,
    #[cfg(feature = "test-hooks")]
    pub uplink: Option<crate::home::testing::Uplink>,
}

impl Traffic {
    pub(crate) fn charge_mesh_relay(&self, len: u64) -> Result<()> {
        let mut used = self.relay_bytes.load(Relaxed);
        loop {
            let next = used
                .checked_add(len)
                .filter(|&n| n <= MAX_RELAY_BYTES)
                .ok_or(RelayBudget)?;
            match self
                .relay_bytes
                .compare_exchange_weak(used, next, Relaxed, Relaxed)
            {
                Ok(_) => return Ok(()),
                Err(actual) => used = actual,
            }
        }
    }

    fn reserve(&self, path: &str, len: u32) -> Result<u32> {
        if path == "direct" {
            return Ok(0);
        }
        let mut used = self.relay_bytes.load(Relaxed);
        loop {
            let next = used
                .checked_add(u64::from(len))
                .filter(|&n| n <= MAX_RELAY_BYTES)
                .ok_or(RelayBudget)?;
            match self
                .relay_bytes
                .compare_exchange_weak(used, next, Relaxed, Relaxed)
            {
                Ok(_) => return Ok(len),
                Err(actual) => used = actual,
            }
        }
    }

    fn bump_progress(&self) {
        self.progress.fetch_add(1, Relaxed);
    }

    #[cfg(test)]
    fn charge(&mut self, path: &str, kind: Kind, len: u32, reserved: u32) -> Result<()> {
        self.charge_wire(path, kind, len, len, reserved)
    }

    fn charge_wire(
        &mut self,
        path: &str,
        kind: Kind,
        logical_len: u32,
        wire_len: u32,
        reserved: u32,
    ) -> Result<()> {
        if reserved == 0 {
            // Also catches a direct connection switching to relay after Receive.
            self.reserve(path, wire_len)?;
        } else if reserved != wire_len {
            // Only a validated header/codec prefix can release excess credit.
            // Failed transfers still consume the bytes authorized for this stream.
            ensure!(wire_len <= reserved, "transfer exceeds reservation");
            self.relay_bytes
                .fetch_sub(u64::from(reserved - wire_len), Relaxed);
        }
        let logical = u64::from(logical_len);
        let wire = u64::from(wire_len);
        match kind {
            Kind::Manifest | Kind::Input => {
                self.input = self.input.saturating_add(logical);
                self.wire_input = self.wire_input.saturating_add(wire);
            }
            Kind::Table | Kind::Output => {
                self.output = self.output.saturating_add(logical);
                self.wire_output = self.wire_output.saturating_add(wire);
            }
        }
        Ok(())
    }

    pub async fn send(&mut self, link: &mut Link, credit: Credit, data: &[u8]) -> Result<()> {
        self.send_window(
            link,
            credit.scope,
            credit.kind,
            credit.request,
            &[credit.index],
            |_| Ok((data, None)),
        )
        .await
    }

    /// Open streams in request order, then drain their individual receipts in
    /// that order. Never wait for another shared slot while holding one: UI
    /// traffic can reduce the effective window down to a single stream.
    pub async fn send_window<'a>(
        &mut self,
        link: &mut Link,
        scope: Scope,
        kind: Kind,
        request: u64,
        mut indices: &[u32],
        mut payload: impl FnMut(u32) -> Result<(&'a [u8], Option<crate::broker::telemetry::Transfer>)>,
    ) -> Result<()> {
        ensure!(
            (1..=INPUT_WINDOW).contains(&indices.len()),
            "invalid credit window"
        );
        while !indices.is_empty() {
            let mut pending = Vec::with_capacity(indices.len());
            for &index in indices {
                let slot = if pending.is_empty() {
                    timeout(IDLE, link.peer_limiter.credited(kind)).await??
                } else if let Ok(slot) = link.peer_limiter.acquire(kind.class()) {
                    slot
                } else {
                    break;
                };
                let mut stream = timeout(IDLE, link.conn.open_uni()).await??;
                kind.class().apply(&stream)?;
                // Recheck offer authority after any wait for capacity.
                let (data, transfer) = payload(index)?;
                let chunk = Chunk::new(data);
                let framed = wire::compressed_bulk(link.conn.alpn());
                let compressed = if framed {
                    maybe_compress_zstd(data)
                } else {
                    None
                };
                let wire_body: &[u8] = compressed.as_deref().unwrap_or(data);
                let wire_len = u32::try_from(wire_body.len())?;
                self.charge_wire(endpoint::path(&link.conn).0, kind, chunk.len, wire_len, 0)?;
                let header = scope.at(kind, index, request).header(link.epoch, chunk);
                timeout(IDLE, wire::write_bulk_header(&mut stream, &header)).await??;
                if framed {
                    if compressed.is_some() {
                        let mut prefix = [0u8; 5];
                        prefix[0] = CODEC_ZSTD;
                        prefix[1..].copy_from_slice(&wire_len.to_le_bytes());
                        timeout(IDLE, stream.write_all(&prefix)).await??;
                    } else {
                        timeout(IDLE, stream.write_all(&[CODEC_RAW])).await??;
                    }
                }
                self.bump_progress();
                // Renew only for payload progress, never for heartbeats.
                for block in wire_body.chunks(BLOCK) {
                    #[cfg(feature = "test-hooks")]
                    if let Some(limit) = &self.uplink {
                        limit.pace(block.len()).await;
                    }
                    timeout(IDLE, stream.write_all(block)).await??;
                    self.bump_progress();
                }
                stream.finish()?;
                pending.push((slot, header.transfer_id, chunk.sha256, transfer));
            }
            let sent = pending.len();
            for (_slot, id, digest, transfer) in pending {
                let deadline = tokio::time::Instant::now() + IDLE;
                loop {
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    let (_, msg) = timeout(remaining, link.recv()).await??;
                    match msg {
                        Message::DataAck {
                            transfer,
                            hash,
                            status: 0,
                        } if transfer == id && hash == digest => break,
                        Message::Progress { attempt, .. }
                            if attempt == scope.offer || scope.attempt == Some(attempt) =>
                        {
                            // Tolerate benign in-scope liveness heartbeats interleaved on
                            // the control stream without extending the IDLE deadline.
                            continue;
                        }
                        _ => anyhow::bail!("missing transfer acknowledgement"),
                    }
                }
                self.bump_progress();
                if let Some(mut meter) = transfer {
                    meter.complete();
                }
            }
            indices = &indices[sent..];
        }
        Ok(())
    }

    /// Stream a credited window of bulk chunks in exact request order on fresh
    /// uni streams without reading from the control stream; the caller matches
    /// each `Message::DataAck` on its own select loop and signals each oneshot
    /// so channel permits stay held until acknowledged (or bounded by `IDLE`).
    /// Relay bytes are reserved inside the sending task right before sending
    /// and rechecked on path migration before every 64 KiB block.
    #[allow(clippy::type_complexity)]
    pub fn send_window_async(
        &mut self,
        link: &Link,
        scope: Scope,
        kind: Kind,
        request: u64,
        data: std::sync::Arc<Vec<u8>>,
        items: &[(u32, std::ops::Range<usize>)],
    ) -> Result<(
        Vec<(Id, Hash, tokio::sync::oneshot::Sender<()>)>,
        tokio::task::JoinHandle<Result<()>>,
    )> {
        ensure!(
            (1..=INPUT_WINDOW).contains(&items.len()),
            "invalid async credit window"
        );
        let mut acks = Vec::with_capacity(items.len());
        let mut plan = Vec::with_capacity(items.len());
        for (index, range) in items {
            let slice = data.get(range.clone()).context("invalid chunk range")?;
            let chunk = Chunk::new(slice);
            let len = u64::from(chunk.len);
            match kind {
                Kind::Manifest | Kind::Input => self.input = self.input.saturating_add(len),
                Kind::Table | Kind::Output => self.output = self.output.saturating_add(len),
            }
            let header = scope.at(kind, *index, request).header(link.epoch, chunk);
            let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
            acks.push((header.transfer_id, chunk.sha256, ack_tx));
            plan.push((header, range.clone(), ack_rx));
        }
        let conn = link.conn.clone();
        let framed = wire::compressed_bulk(conn.alpn());
        let limiter = link.peer_limiter.clone();
        let relay_bytes = self.relay_bytes.clone();
        let progress = self.progress.clone();
        #[cfg(feature = "test-hooks")]
        let uplink = self.uplink.clone();
        let handle = tokio::spawn(async move {
            let charge_relay = |bytes: u64| -> Result<()> {
                let mut used = relay_bytes.load(Relaxed);
                loop {
                    let next = used
                        .checked_add(bytes)
                        .filter(|&n| n <= MAX_RELAY_BYTES)
                        .ok_or(RelayBudget)?;
                    match relay_bytes.compare_exchange_weak(used, next, Relaxed, Relaxed) {
                        Ok(_) => return Ok(()),
                        Err(actual) => used = actual,
                    }
                }
            };
            let mut held = Vec::with_capacity(plan.len());
            for (header, range, ack_rx) in plan {
                // Never wait for a second permit while holding one (UI traffic
                // may shrink the effective window to 1); drain prior ACKs first.
                let slot = if held.is_empty() {
                    timeout(IDLE, limiter.credited(kind)).await??
                } else if let Ok(slot) = limiter.acquire(kind.class()) {
                    slot
                } else {
                    for (_slot, rx) in held.drain(..) {
                        timeout(IDLE, rx).await.context("transfer ack timeout")??;
                    }
                    timeout(IDLE, limiter.credited(kind)).await??
                };
                let mut stream = timeout(IDLE, conn.open_uni()).await??;
                kind.class().apply(&stream)?;
                let slice = &data[range];
                let compressed = if framed {
                    maybe_compress_zstd(slice)
                } else {
                    None
                };
                let wire_body: &[u8] = compressed.as_deref().unwrap_or(slice);
                let wire_len = u32::try_from(wire_body.len())?;
                // Charge relay budget at actual send time (after permit wait).
                let mut relay_charged = if endpoint::path(&conn).0 != "direct" {
                    charge_relay(u64::from(wire_len))?;
                    true
                } else {
                    false
                };
                timeout(IDLE, wire::write_bulk_header(&mut stream, &header)).await??;
                if framed {
                    if compressed.is_some() {
                        let mut prefix = [0u8; 5];
                        prefix[0] = CODEC_ZSTD;
                        prefix[1..].copy_from_slice(&wire_len.to_le_bytes());
                        timeout(IDLE, stream.write_all(&prefix)).await??;
                    } else {
                        timeout(IDLE, stream.write_all(&[CODEC_RAW])).await??;
                    }
                }
                progress.fetch_add(1, Relaxed);
                let mut sent_bytes = 0usize;
                for block in wire_body.chunks(BLOCK) {
                    // Recheck direct->relay migration before each block.
                    if !relay_charged && endpoint::path(&conn).0 != "direct" {
                        let remaining = (wire_body.len().saturating_sub(sent_bytes)) as u64;
                        charge_relay(remaining)?;
                        relay_charged = true;
                    }
                    #[cfg(feature = "test-hooks")]
                    if let Some(limit) = &uplink {
                        limit.pace(block.len()).await;
                    }
                    timeout(IDLE, stream.write_all(block)).await??;
                    progress.fetch_add(1, Relaxed);
                    sent_bytes += block.len();
                }
                stream.finish()?;
                held.push((slot, ack_rx));
            }
            for (_slot, rx) in held {
                timeout(IDLE, rx).await.context("transfer ack timeout")??;
                progress.fetch_add(1, Relaxed);
            }
            Ok(())
        });
        Ok((acks, handle))
    }

    /// Reserve return traffic *before* granting credit, even when multiple
    /// workers finish at once. The table size is unknown until its header.
    pub async fn receive_result(
        &mut self,
        link: &Link,
        scope: Scope,
        index: u32,
        expected: Expected,
    ) -> Result<Vec<u8>> {
        let (kind, limit) = match &expected {
            Expected::Descriptor(..) => (Kind::Table, wire::MAX_BULK_NODE),
            Expected::Chunk(chunk) => (Kind::Output, chunk.len),
        };
        let attempt = scope.attempt.context("missing result attempt")?;
        let ordinal = scope.ordinal.context("missing result ordinal")?;
        let reserved = self.reserve(endpoint::path(&link.conn).0, limit)?;
        let seq = link
            .send(Message::Receive {
                attempt,
                ordinal,
                kind,
                indices: vec![index],
            })
            .await?;
        self.receive_reserved(link, scope.at(kind, index, seq), expected, reserved)
            .await
    }

    /// Windowed return receive for multi-chunk output frames (up to
    /// `INPUT_WINDOW` chunks per `Receive` control round trip).
    pub async fn receive_result_chunks(
        &mut self,
        link: &Link,
        scope: Scope,
        start_index: u32,
        chunks: &[Chunk],
    ) -> Result<Vec<Vec<u8>>> {
        ensure!(
            (1..=INPUT_WINDOW).contains(&chunks.len()),
            "invalid output credit window"
        );
        let attempt = scope.attempt.context("missing result attempt")?;
        let ordinal = scope.ordinal.context("missing result ordinal")?;
        let path = endpoint::path(&link.conn).0;
        let mut reserved = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            reserved.push(self.reserve(path, chunk.len)?);
        }
        let indices: Vec<u32> = (0..chunks.len() as u32)
            .map(|offset| start_index + offset)
            .collect();
        let seq = link
            .send(Message::Receive {
                attempt,
                ordinal,
                kind: Kind::Output,
                indices: indices.clone(),
            })
            .await?;
        let mut out = Vec::with_capacity(chunks.len());
        for ((index, &chunk), res) in indices.into_iter().zip(chunks.iter()).zip(reserved) {
            let data = self
                .receive_reserved(
                    link,
                    scope.at(Kind::Output, index, seq),
                    Expected::Chunk(chunk),
                    res,
                )
                .await?;
            out.push(data);
        }
        Ok(out)
    }

    pub async fn receive(
        &mut self,
        link: &Link,
        credit: Credit,
        expected: Expected,
    ) -> Result<Vec<u8>> {
        self.receive_reserved(link, credit, expected, 0).await
    }

    async fn receive_reserved(
        &mut self,
        link: &Link,
        credit: Credit,
        expected: Expected,
        reserved: u32,
    ) -> Result<Vec<u8>> {
        let framed = wire::compressed_bulk(link.conn.alpn());
        let (mut stream, chunk, zstd_len, _slot) = timeout(IDLE, async {
            let _slot = link.peer_limiter.credited(credit.kind).await?;
            let mut stream = link.conn.accept_uni().await?;
            let header = wire::read_bulk_header(&mut stream).await?;
            let chunk = match expected {
                Expected::Chunk(c) => c,
                Expected::Descriptor(sha256, len) => {
                    ensure!(
                        matches!(credit.kind, Kind::Manifest | Kind::Table)
                            && (1..=wire::MAX_BULK_NODE).contains(&header.len)
                            && len.is_none_or(|n| n == u64::from(header.len)),
                        "invalid descriptor size"
                    );
                    Chunk {
                        sha256,
                        blake3: header.blake3,
                        len: header.len,
                    }
                }
            };
            ensure!(
                header == credit.header(link.epoch, chunk),
                "unsolicited transfer"
            );
            let zstd_len = if framed {
                let mut tag = [0u8; 1];
                stream.read_exact(&mut tag).await?;
                match tag[0] {
                    CODEC_RAW => None,
                    CODEC_ZSTD => {
                        let mut lenb = [0u8; 4];
                        stream.read_exact(&mut lenb).await?;
                        let wire_len = u32::from_le_bytes(lenb);
                        ensure!(
                            wire_len > 0 && wire_len < chunk.len,
                            "invalid compressed bulk length {wire_len} for {}",
                            chunk.len
                        );
                        Some(wire_len)
                    }
                    other => anyhow::bail!("unknown bulk codec {other}"),
                }
            } else {
                None
            };
            let wire_len = zstd_len.unwrap_or(chunk.len);
            self.charge_wire(
                endpoint::path(&link.conn).0,
                credit.kind,
                chunk.len,
                wire_len,
                reserved,
            )?;
            Ok::<_, anyhow::Error>((stream, chunk, zstd_len, _slot))
        })
        .await??;
        self.bump_progress();
        let read_len = zstd_len.unwrap_or(chunk.len) as usize;
        let mut raw = vec![0; read_len];
        for block in raw.chunks_mut(BLOCK) {
            timeout(IDLE, stream.read_exact(block)).await??;
            self.bump_progress();
        }
        ensure!(
            timeout(IDLE, stream.read(&mut [0])).await??.is_none(),
            "trailing bulk data"
        );
        let data = if zstd_len.is_some() {
            decompress_zstd(&raw, chunk.len as usize)?
        } else {
            raw
        };
        chunk.check(&data)?;
        link.send(Message::DataAck {
            transfer: credit.id(),
            hash: chunk.sha256,
            status: 0,
        })
        .await?;
        self.bump_progress();
        Ok(data)
    }
}

pub(crate) enum Expected {
    Descriptor(Hash, Option<u64>),
    Chunk(Chunk),
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn links() -> Result<(iroh::Endpoint, iroh::Endpoint, Link, Link)> {
        links_with(crate::wire::ALPN).await
    }
    async fn links_with(
        alpn: &'static [u8],
    ) -> Result<(iroh::Endpoint, iroh::Endpoint, Link, Link)> {
        use crate::{
            channels::{ChannelLimiter, loopback_with},
            link::Hello,
        };
        let (local, remote, client, server) = loopback_with(alpn).await?;
        let left = Arc::new(ChannelLimiter::default());
        let right = Arc::new(ChannelLimiter::default());
        let mut a = Hello::new(client.clone(), true, left.render(&client)?).await?;
        a.writer
            .send(
                &mut a.send,
                &Message::Resume {
                    client_nonce: [7; 16],
                },
            )
            .await?;
        let mut b = Hello::new(server.clone(), false, right.render(&server)?).await?;
        b.reader.recv(&mut b.recv).await?;
        Ok((local, remote, a.finish(1), b.finish(1)))
    }

    #[tokio::test]
    async fn seed_credit_is_fenced_and_charged_against_home_traffic() -> Result<()> {
        let (_a, _b, mut worker, home) = links_with(crate::wire::METERED_ALPN).await?;
        let counter = Arc::new(AtomicU64::new(MAX_RELAY_BYTES - 12));
        let scope = crate::swarm::RelayScope {
            members: vec![*home.conn.remote_id().as_bytes(), [2; 32]],
            leaves: std::sync::Mutex::new([([3; 32], (8, 0)), ([4; 32], (5, 0))].into()),
        };
        let grant = home.grant([1; 16], vec![1], counter.clone(), Arc::new(scope))?;
        worker.recv().await?;
        let fence = worker.fence([1; 16])?;
        fence.install(Duration::from_secs(20));
        assert!(fence.reserve_relay([7; 32], [3; 32]).await.is_err());
        assert!(fence.reserve_relay([2; 32], [7; 32]).await.is_err());
        fence.reserve_relay([2; 32], [3; 32]).await?;
        assert!(fence.reserve_relay([2; 32], [3; 32]).await.is_err());
        assert!(fence.reserve_relay([2; 32], [4; 32]).await.is_err());
        assert_eq!(counter.load(Relaxed), MAX_RELAY_BYTES - 4);
        drop(grant);
        timeout(crate::link::HELLO, fence.cancel.cancelled()).await?;
        assert!(fence.reserve_relay([2; 32], [3; 32]).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn metered_burst_survives_a_paused_consumer() -> Result<()> {
        let (_a, _b, tx, mut rx) = links_with(crate::wire::METERED_ALPN).await?;
        let receipt = |index| Message::Seeded {
            offer: [1; 16],
            source: [2; 32],
            index,
            rtt_us: 300,
        };
        // Fill more than the eight-entry receive queue before draining.
        for i in 0..100 {
            tx.send(receipt(i)).await?;
        }
        let end = Message::Cache {
            offer: [1; 16],
            used: 123,
            budget: 4096,
        };
        tx.send(end.clone()).await?;
        for i in 0..100 {
            assert_eq!(rx.recv().await?.1, receipt(i));
        }
        assert_eq!(rx.recv().await?.1, end);
        Ok(())
    }

    #[tokio::test]
    async fn revocation_is_bound_to_the_installed_run_even_while_staging() -> Result<()> {
        let (_a, _b, tx, mut rx) = links().await?;
        let old = tx.grant([1; 16], vec![1], Default::default(), Default::default())?;
        rx.recv().await?;
        assert!(rx.fence([2; 16]).is_err());
        let first = rx.fence([1; 16])?.cancel;
        let new = tx.grant([2; 16], vec![2], Default::default(), Default::default())?;
        rx.recv().await?;
        assert!(first.is_cancelled());
        let second = rx.fence([2; 16])?.cancel;
        drop(old);
        // A control round trip orders the stale revoke before the assertion.
        tx.send(Message::Routes {
            route_hints: vec![],
        })
        .await?;
        rx.recv().await?;
        assert!(!second.is_cancelled());
        drop(new);
        timeout(crate::link::HELLO, second.cancelled()).await?;
        Ok(())
    }

    #[tokio::test]
    async fn credited_transfers_wait_for_preview_and_playback_slots() -> Result<()> {
        use futures_lite::future::poll_once;
        let (_a, _b, mut tx, rx) = links().await?;
        let (client, server) = (tx.conn.clone(), rx.conn.clone());
        let (left, right) = (tx.peer_limiter.clone(), rx.peer_limiter.clone());
        let mut sender = Traffic::default();
        let mut receiver = Traffic::default();
        let scope = Scope {
            run: [1; 16],
            offer: [2; 16],
            attempt: None,
            ordinal: None,
        };
        let data = b"credited payload";
        for credit in [
            scope.at(Kind::Input, 0, 1),
            scope.result([3; 16], 0).at(Kind::Output, 0, 2),
        ] {
            // Hold four uncompleted UI streams and their matching permits on both ends.
            let class = credit.kind.class();
            let mut calls = Vec::new();
            for _ in 0..4 {
                let (mut send, recv) = client.open_bi().await?;
                class.apply(&send)?;
                send.write_all(b"BKU1").await?;
                let (reply, request) = server.accept_bi().await?;
                class.apply(&reply)?;
                calls.push((
                    left.acquire(class)?,
                    right.acquire(class)?,
                    send,
                    recv,
                    reply,
                    request,
                ));
            }
            let send = sender.send(&mut tx, credit, data);
            let receive = receiver.receive(&rx, credit, Expected::Chunk(Chunk::new(data)));
            tokio::pin!(send, receive);
            assert!(poll_once(&mut send).await.is_none());
            assert!(poll_once(&mut receive).await.is_none());
            drop(calls.pop());
            let ((), received) = timeout(crate::link::HELLO, async {
                tokio::try_join!(send, receive)
            })
            .await??;
            assert_eq!(received, data);
            assert!(client.close_reason().is_none() && server.close_reason().is_none());
        }
        Ok(())
    }

    #[tokio::test]
    async fn send_window_tolerates_interleaved_in_scope_progress_and_rejects_bad_frames() -> Result<()> {
        let (_a, _b, mut tx, rx) = links().await?;
        let mut sender = Traffic::default();
        let scope = Scope {
            run: [1; 16],
            offer: [2; 16],
            attempt: None,
            ordinal: None,
        };
        let indices = [0, 1, 2, 3, 4, 5];
        let data: &[u8] = b"multi-batch payload with heartbeats";

        // 1. Interleaved in-scope Message::Progress frames between DataAcks succeed.
        let send = sender.send_window(&mut tx, scope, Kind::Input, 10, &indices, |_| {
            Ok((data, None))
        });
        let receive = async {
            for (pos, &index) in indices.iter().enumerate() {
                let mut stream = rx.conn.accept_uni().await?;
                let header = wire::read_bulk_header(&mut stream).await?;
                let credit = scope.at(Kind::Input, index, 10);
                assert_eq!(header, credit.header(rx.epoch, Chunk::new(data)));
                assert_eq!(stream.read_to_end(data.len()).await?, data);
                if pos % 2 == 0 {
                    rx.send(Message::Progress {
                        attempt: scope.offer,
                        stage: 0,
                        ordinal: 0,
                        elapsed_ms: (pos as u64 + 1) * 3000,
                    })
                    .await?;
                }
                rx.send(Message::DataAck {
                    transfer: header.transfer_id,
                    hash: header.sha256,
                    status: 0,
                })
                .await?;
            }
            Ok::<_, anyhow::Error>(())
        };
        let (sent, received) =
            timeout(crate::link::HELLO, async { tokio::join!(send, receive) }).await?;
        received?;
        sent?;

        // 2. Wrong-offer Progress frame still fails with missing transfer acknowledgement.
        let send_bad = sender.send_window(&mut tx, scope, Kind::Input, 11, &[0], |_| {
            Ok((data, None))
        });
        let recv_bad = async {
            let mut stream = rx.conn.accept_uni().await?;
            let _header = wire::read_bulk_header(&mut stream).await?;
            let _ = stream.read_to_end(data.len()).await?;
            rx.send(Message::Progress {
                attempt: [9; 16],
                stage: 0,
                ordinal: 0,
                elapsed_ms: 3000,
            })
            .await?;
            Ok::<_, anyhow::Error>(())
        };
        let (sent_bad, received_bad) =
            timeout(crate::link::HELLO, async { tokio::join!(send_bad, recv_bad) }).await?;
        received_bad?;
        let err = sent_bad.unwrap_err().to_string();
        assert!(
            err.contains("missing transfer acknowledgement"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn sparse_window_pipelines_streams_but_requires_each_receipt() -> Result<()> {
        let (_a, _b, mut tx, rx) = links().await?;
        let mut sender = Traffic::default();
        let scope = Scope {
            run: [1; 16],
            offer: [2; 16],
            attempt: None,
            ordinal: None,
        };
        let indices = [2, 4, 5, 8];
        let data: &[u8] = b"same hash, different credits";
        for request in [1, 2] {
            let send = sender.send_window(&mut tx, scope, Kind::Input, request, &indices, |_| {
                Ok((data, None))
            });
            let receive = async {
                // Withhold every ACK until the full window has arrived.
                let mut pending = Vec::new();
                for index in indices {
                    let mut stream = rx.conn.accept_uni().await?;
                    let header = wire::read_bulk_header(&mut stream).await?;
                    let credit = scope.at(Kind::Input, index, request);
                    assert_eq!(header, credit.header(rx.epoch, Chunk::new(data)));
                    assert_eq!(stream.read_to_end(data.len()).await?, data);
                    pending.push(header);
                }
                if request == 2 {
                    pending.swap(0, 1);
                    pending.truncate(1);
                }
                for header in pending {
                    rx.send(Message::DataAck {
                        transfer: header.transfer_id,
                        hash: header.sha256,
                        status: 0,
                    })
                    .await?;
                }
                Ok::<_, anyhow::Error>(())
            };
            let (sent, received) =
                timeout(crate::link::HELLO, async { tokio::join!(send, receive) }).await?;
            received?;
            if request == 1 {
                sent?;
            } else {
                assert!(sent.is_err());
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn metered_bulk_compresses_compressible_payloads_and_keeps_random_raw() -> Result<()> {
        let (_a, _b, mut tx, rx) = links_with(crate::wire::METERED_ALPN).await?;
        let mut sender = Traffic::default();
        let mut receiver = Traffic::default();
        let scope = Scope {
            run: [4; 16],
            offer: [5; 16],
            attempt: None,
            ordinal: None,
        };
        // 512 KiB highly compressible `.blend`-like block.
        let mut compressible = vec![0u8; 512 << 10];
        compressible[..7].copy_from_slice(b"BLENDER");
        for (i, slot) in compressible.chunks_mut(64).enumerate() {
            slot[..8].copy_from_slice(&(i as u64 % 17).to_le_bytes());
        }
        let chunk = Chunk::new(&compressible);
        let credit = scope.at(Kind::Input, 0, 1);
        let (sent, got) = tokio::join!(
            sender.send(&mut tx, credit, &compressible),
            receiver.receive(&rx, credit, Expected::Chunk(chunk)),
        );
        sent?;
        assert_eq!(got?, compressible);
        assert_eq!(sender.input, compressible.len() as u64);
        assert!(
            sender.wire_input < (compressible.len() as u64) / 8,
            "expected >8x zstd shrink, got {} -> {}",
            sender.input,
            sender.wire_input
        );
        assert_eq!(receiver.wire_input, sender.wire_input);

        // 64 KiB incompressible pseudorandom block stays raw.
        let mut random = vec![0u8; 64 << 10];
        blake3::Hasher::new()
            .update(b"incompressible")
            .finalize_xof()
            .fill(&mut random);
        let rchunk = Chunk::new(&random);
        let rcredit = scope.at(Kind::Input, 1, 2);
        let before_wire = sender.wire_input;
        let (sent, got) = tokio::join!(
            sender.send(&mut tx, rcredit, &random),
            receiver.receive(&rx, rcredit, Expected::Chunk(rchunk)),
        );
        sent?;
        assert_eq!(got?, random);
        assert_eq!(sender.wire_input - before_wire, random.len() as u64);
        Ok(())
    }

    #[test]
    fn relay_credit_is_shared_by_staging_and_returns_and_survives_retries() -> Result<()> {
        let counter = Arc::new(AtomicU64::new(MAX_RELAY_BYTES - 128));
        let lane = || Traffic {
            relay_bytes: counter.clone(),
            ..Default::default()
        };
        let mut staging = lane();
        let mut returning = lane();
        staging.charge("relay", Kind::Manifest, 8, 0)?;
        staging.charge("unknown", Kind::Input, 24, 0)?;
        let table = returning.reserve("relay", 64)?;
        assert!(staging.charge("relay", Kind::Input, 33, 0).is_err());
        returning.charge("relay", Kind::Table, 16, table)?;
        let output = returning.reserve("relay", 80)?;
        returning.charge("relay", Kind::Output, 80, output)?;
        assert_eq!((staging.input, returning.output), (32, 96));
        let retry = lane();
        assert!(retry.reserve("relay", 1).unwrap_err().is::<RelayBudget>());
        assert_eq!(retry.reserve("direct", 100)?, 0);
        assert_eq!(counter.load(Relaxed), MAX_RELAY_BYTES);
        Ok(())
    }

    #[test]
    fn transfer_scope_is_part_of_the_receipt() {
        let input = Scope {
            run: [1; 16],
            offer: [2; 16],
            attempt: None,
            ordinal: None,
        };
        let chunk = Chunk::new(b"verified bytes");
        let a = input.at(Kind::Input, 1, 7).header(2, chunk);
        for invalid in [
            input.at(Kind::Input, 1, 7).header(3, chunk),
            input.at(Kind::Input, 1, 6).header(2, chunk),
            input.at(Kind::Input, 2, 7).header(2, chunk),
            input
                .result([3; 16], 1)
                .at(Kind::Output, 1, 7)
                .header(2, chunk),
        ] {
            assert_ne!(a, invalid);
        }
    }
}
