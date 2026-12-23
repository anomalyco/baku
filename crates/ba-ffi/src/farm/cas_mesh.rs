//! Authenticated, prioritized QUIC/Iroh mesh blob staging (`baku/cas-raw/1`)
//! over `ba_farm::store::Store` with end-to-end BLAKE3 verification and zero
//! arbitrary payload-size caps.
use anyhow::{Context, Result, bail, ensure};
use ba_farm::{
    Hash,
    iroh::{
        Endpoint, EndpointAddr, EndpointId,
        endpoint::Connection,
        protocol::{AcceptError, ProtocolHandler},
    },
    store::Store,
    wire::StreamClass,
};
use std::{sync::Arc, time::Duration};
use tokio::{io::AsyncReadExt, time::timeout};

pub(crate) const CAS_RAW_ALPN: &[u8] = b"baku/cas-raw/1";
const OP_HAS: u8 = 1;
const OP_GET: u8 = 2;
const HANDSHAKE_WAIT: Duration = Duration::from_secs(10);

type AdmitCheck = Arc<dyn Fn(EndpointId) -> bool + Send + Sync>;

#[derive(Clone)]
pub(crate) struct CasMeshHandler {
    store: Arc<Store>,
    admitted: AdmitCheck,
}

impl std::fmt::Debug for CasMeshHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CasMeshHandler")
    }
}

impl CasMeshHandler {
    pub(crate) fn new(
        store: Arc<Store>,
        admitted: impl Fn(EndpointId) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self {
            store,
            admitted: Arc::new(admitted),
        }
    }
}

impl ProtocolHandler for CasMeshHandler {
    async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
        let peer = conn.remote_id();
        if !(self.admitted)(peer) {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        }
        while let Ok((mut send, mut recv)) = conn.accept_bi().await {
            if !(self.admitted)(peer) {
                conn.close(2u32.into(), b"denied");
                return Ok(());
            }
            let _ = StreamClass::Bulk.apply(&send);
            let mut req = [0u8; 33];
            if recv.read_exact(&mut req).await.is_err() {
                break;
            }
            let op = req[0];
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&req[1..33]);
            match op {
                OP_HAS => {
                    let present = self.store.has_raw(&hash).await.unwrap_or(false);
                    if send.write_all(&[u8::from(present)]).await.is_err() {
                        break;
                    }
                    let _ = send.finish();
                }
                OP_GET => match self.store.get_raw(&hash).await {
                    Ok(Some(bytes)) => {
                        let mut hdr = [0u8; 9];
                        hdr[0] = 1;
                        hdr[1..9].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                        if send.write_all(&hdr).await.is_err() {
                            break;
                        }
                        for chunk in bytes.chunks(1 << 20) {
                            if send.write_all(chunk).await.is_err() {
                                break;
                            }
                        }
                        let _ = send.finish();
                    }
                    _ => {
                        let _ = send.write_all(&[0u8]).await;
                        let _ = send.finish();
                    }
                },
                _ => {
                    conn.close(1u32.into(), b"invalid");
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

pub(crate) async fn remote_has(endpoint: &Endpoint, peers: &[EndpointAddr], hash: &Hash) -> bool {
    for addr in peers {
        if addr.id == endpoint.id() {
            continue;
        }
        if let Ok(Ok(conn)) =
            timeout(HANDSHAKE_WAIT, endpoint.connect(addr.clone(), CAS_RAW_ALPN)).await
        {
            if let Ok((mut send, mut recv)) = conn.open_bi().await {
                let _ = StreamClass::Bulk.apply(&send);
                let mut req = [0u8; 33];
                req[0] = OP_HAS;
                req[1..33].copy_from_slice(hash);
                if send.write_all(&req).await.is_ok() && send.finish().is_ok() {
                    let mut reply = [0u8; 1];
                    if recv.read_exact(&mut reply).await.is_ok() && reply[0] == 1 {
                        conn.close(0u32.into(), b"done");
                        return true;
                    }
                }
            }
            conn.close(0u32.into(), b"done");
        }
    }
    false
}

pub(crate) async fn remote_get_and_promote(
    store: &Store,
    endpoint: &Endpoint,
    peers: &[EndpointAddr],
    hash: &Hash,
) -> Result<Option<Vec<u8>>> {
    for addr in peers {
        if addr.id == endpoint.id() {
            continue;
        }
        let Ok(Ok(conn)) =
            timeout(HANDSHAKE_WAIT, endpoint.connect(addr.clone(), CAS_RAW_ALPN)).await
        else {
            continue;
        };
        let fetched = pull_one(&conn, hash).await;
        conn.close(0u32.into(), b"done");
        if let Ok(Some(bytes)) = fetched {
            // Promote verified payload into local CAS so subsequent reads are O(1) local hits.
            let _ = store.put_raw(&bytes).await;
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

async fn pull_one(conn: &Connection, hash: &Hash) -> Result<Option<Vec<u8>>> {
    let (mut send, mut recv) = conn.open_bi().await.context("open CAS stream")?;
    let _ = StreamClass::Bulk.apply(&send);
    let mut req = [0u8; 33];
    req[0] = OP_GET;
    req[1..33].copy_from_slice(hash);
    send.write_all(&req).await?;
    send.finish()?;

    let mut status = [0u8; 1];
    recv.read_exact(&mut status).await?;
    if status[0] == 0 {
        return Ok(None);
    }
    ensure!(status[0] == 1, "invalid CAS status byte");
    let mut len_bytes = [0u8; 8];
    recv.read_exact(&mut len_bytes).await?;
    let total_len = u64::from_le_bytes(len_bytes);
    let cap = usize::try_from(total_len).context("CAS payload exceeds host address space")?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).context("allocate CAS buffer")?;
    let mut limited = (&mut recv).take(total_len.saturating_add(1));
    limited.read_to_end(&mut buf).await?;
    if buf.len() != cap {
        bail!("truncated CAS payload");
    }
    if blake3::hash(&buf).as_bytes() != hash {
        bail!("CAS payload BLAKE3 verification failed");
    }
    Ok(Some(buf))
}
