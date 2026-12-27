//! QUIC transport. Discovery only supplies routes for an already pinned key.
//! Session control requires an additional explicit grant. The CAS is never an iroh service.
use anyhow::{Result, ensure};
use iroh::{
    Endpoint, EndpointAddr, RelayMode, SecretKey, TransportAddr,
    address_lookup::AddrFilter,
    endpoint::{BindOpts, Connection, QuicTransportConfig, presets},
};
use iroh_mdns_address_lookup::MdnsAddressLookup;
use std::{borrow::Cow, net::IpAddr, time::Duration};

pub use crate::wire::ALPN;

/// Per-stream QUIC receive window (6 MiB > `MAX_BULK_LEAF` + header), preventing
/// mid-leaf `MAX_STREAM_DATA` flow-control stalls on 350-500 ms RTT links while
/// bounding unconsumed single-stream writes below 8 MiB.
pub const STREAM_RECEIVE_WINDOW_BYTES: u32 = 6 << 20;

/// Per-connection QUIC send/receive BDP window (64 MiB), sustaining >160 MB/s
/// across concurrent bulk streams even at 400 ms RTT.
pub const CONNECTION_WINDOW_BYTES: u32 = 64 << 20;

/// Maximum concurrent unidirectional bulk streams per QUIC connection.
pub const MAX_UNI_STREAMS: u32 = 32;

#[cfg(feature = "test-hooks")]
static BLOCKED_LINKS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::BTreeSet<(iroh::EndpointId, iroh::EndpointId)>>,
> = std::sync::OnceLock::new();

/// Test-only asymmetric network partition fault injector (blocks direct/relay
/// QUIC connects between two endpoints while leaving peer-to-peer mesh routes
/// intact). Never compiled into production builds.
#[cfg(feature = "test-hooks")]
pub fn block_direct_link(a: iroh::EndpointId, b: iroh::EndpointId) {
    let mut map = BLOCKED_LINKS.get_or_init(Default::default).lock().unwrap();
    map.insert((a, b));
    map.insert((b, a));
}

#[cfg(feature = "test-hooks")]
pub fn unblock_direct_link(a: iroh::EndpointId, b: iroh::EndpointId) {
    let mut map = BLOCKED_LINKS.get_or_init(Default::default).lock().unwrap();
    map.remove(&(a, b));
    map.remove(&(b, a));
}

#[cfg(feature = "test-hooks")]
pub(crate) fn is_direct_blocked(a: iroh::EndpointId, b: iroh::EndpointId) -> bool {
    BLOCKED_LINKS
        .get()
        .is_some_and(|m| m.lock().unwrap().contains(&(a, b)))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Network {
    pub relay: bool,
    pub mdns: bool,
    /// Isolated test domains can constrain *both* bind and dial to loopback.
    pub loopback: bool,
}

fn lan(a: &TransportAddr) -> bool {
    match a {
        TransportAddr::Ip(s) => match s.ip() {
            IpAddr::V4(v) => v.is_private() || v.is_link_local(),
            IpAddr::V6(v) => v.is_unique_local() || v.is_unicast_link_local(),
        },
        _ => false,
    }
}

/// Prefer observed NAT mappings and relay rendezvous over a long list of
/// interface addresses. The dialler still applies its own route policy.
pub(crate) fn seed_routes(addr: &mut EndpointAddr, observed: Option<TransportAddr>) {
    let mut all = std::mem::take(&mut addr.addrs);
    if let Some(addr) = &observed {
        all.remove(addr);
    }
    addr.addrs = observed
        .into_iter()
        .chain(
            all.iter()
                .filter(|a| matches!(a, TransportAddr::Relay(_)))
                .cloned(),
        )
        .chain(
            all.iter()
                .filter(|a| matches!(a, TransportAddr::Ip(_)))
                .cloned(),
        )
        .take(16)
        .collect();
}

/// Merge the live QUIC connection's selected IP mapping and any observed relay
/// rendezvous URLs into a peer's advertised seed route. Preserves relay
/// reachability for NAT'd/containerized workers whose initial `Message::Routes`
/// was sent before relay discovery settled.
pub(crate) fn merge_observed_paths(addr: &mut EndpointAddr, conn: &Connection) {
    let paths = conn.paths();
    let mut observed_ip = None;
    for p in paths.iter() {
        let remote = p.remote_addr();
        if matches!(remote, TransportAddr::Relay(_)) {
            addr.addrs.insert(remote.clone());
        } else if observed_ip.is_none() && p.is_selected() && p.is_ip() {
            observed_ip = Some(remote.clone());
        }
    }
    seed_routes(addr, observed_ip);
}

// Tear can run the same invite protocol against an isolated iroh-relay
// process with all IP transports removed. Never accept an arbitrary URL.
#[cfg(feature = "test-hooks")]
static LOCAL_RELAY: std::sync::OnceLock<iroh::RelayUrl> = std::sync::OnceLock::new();

#[cfg(feature = "test-hooks")]
pub fn relay_only(port: u16) {
    assert_ne!(port, 0);
    let url: iroh::RelayUrl = format!("http://127.0.0.1:{port}/").parse().unwrap();
    assert_eq!(LOCAL_RELAY.get_or_init(|| url.clone()), &url);
}

impl Network {
    fn relay_mode(self) -> RelayMode {
        if !self.relay {
            return RelayMode::Disabled;
        }
        #[cfg(feature = "test-hooks")]
        if let Some(url) = LOCAL_RELAY.get() {
            return RelayMode::custom([url.clone()]);
        }
        RelayMode::Default
    }

    pub async fn bind(self, key: SecretKey) -> Result<Endpoint> {
        self.bind_on(key, 0).await
    }

    pub(crate) async fn bind_on(self, key: SecretKey, port: u16) -> Result<Endpoint> {
        ensure!(
            !self.loopback || !(self.relay || self.mdns),
            "invalid route policy"
        );
        let mut builder = Endpoint::builder(presets::Minimal)
            .secret_key(key)
            .transport_config(
                QuicTransportConfig::builder()
                    // Keep both NAT bindings and the connection alive while
                    // the other lanes supply a window or the CAS verifies it.
                    .keep_alive_interval(crate::link::BEAT)
                    .default_path_keep_alive_interval(crate::link::BEAT)
                    .max_idle_timeout(Some(Duration::from_secs(60).try_into()?))
                    // Independent room for the persistent watch roster plus the
                    // existing control, interactive and output budget and churn
                    // overlap. Per-class and per-peer admission stays unchanged.
                    .max_concurrent_bidi_streams((crate::channels::MAX_BIDI_STREAMS as u32).into())
                    .max_concurrent_uni_streams(MAX_UNI_STREAMS.into())
                    .stream_receive_window(STREAM_RECEIVE_WINDOW_BYTES.into())
                    .receive_window(CONNECTION_WINDOW_BYTES.into())
                    .send_window(u64::from(CONNECTION_WINDOW_BYTES))
                    .datagram_receive_buffer_size(None)
                    .build(),
            )
            .relay_mode(self.relay_mode());
        #[cfg(feature = "test-hooks")]
        if self.relay && LOCAL_RELAY.get().is_some() {
            builder = builder.clear_ip_transports();
        }
        if self.loopback {
            builder = builder
                .clear_ip_transports()
                .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], port)))?;
        } else if port != 0 {
            builder = builder
                .clear_ip_transports()
                .bind_addr(std::net::SocketAddr::from(([0; 4], port)))?
                .bind_addr_with_opts(
                    std::net::SocketAddr::from(([0; 8], port)),
                    BindOpts::default().set_is_required(false),
                )?;
        }
        if self.mdns {
            builder = builder.address_lookup(MdnsAddressLookup::builder().addr_filter(
                AddrFilter::new(|all| Cow::Owned(all.iter().filter(|a| lan(a)).cloned().collect())),
            ));
        }
        let endpoint = builder.bind().await?;
        if self.relay {
            let _ = tokio::time::timeout(Duration::from_secs(2), endpoint.online()).await;
        }
        Ok(endpoint)
    }

    pub fn address(self, ep: &Endpoint) -> Result<EndpointAddr> {
        let mut addr = ep.addr();
        if self.loopback {
            addr = EndpointAddr::from_parts(
                ep.id(),
                ep.bound_sockets().into_iter().map(TransportAddr::Ip),
            );
        }
        addr.addrs.retain(|a| self.permitted(a));
        seed_routes(&mut addr, None);
        ensure!(!addr.is_empty(), "no permitted route");
        Ok(addr)
    }

    pub(crate) fn permitted(self, a: &TransportAddr) -> bool {
        match a {
            TransportAddr::Relay(r) => self.relay && self.relay_mode().relay_map().contains(r),
            TransportAddr::Ip(s) => {
                let ip = s.ip().to_canonical();
                s.port() != 0
                    && ip.is_loopback() == self.loopback
                    && !ip.is_unspecified()
                    && !ip.is_multicast()
                    && !matches!(ip, IpAddr::V4(v) if v.is_broadcast() || v.is_link_local())
            }
            _ => false,
        }
    }

    pub(crate) async fn connect_timeout(
        self,
        ep: &Endpoint,
        mut addr: EndpointAddr,
        swarm: bool,
        native: bool,
        wait: Duration,
    ) -> Result<Connection> {
        ensure!(addr.addrs.len() <= 16 && ep.id() != addr.id, "invalid home");
        #[cfg(feature = "test-hooks")]
        ensure!(
            !is_direct_blocked(ep.id(), addr.id),
            "direct link partitioned"
        );
        addr.addrs.retain(|a| self.permitted(a));
        ensure!(!addr.is_empty() || self.mdns, "no permitted route");
        let expected = addr.id;
        // Only a completed handshake yields a Connection. No 0-RTT application data.
        let conn = tokio::time::timeout(wait, async {
            if native {
                let mut fallback = Vec::new();
                if swarm {
                    fallback.push(crate::wire::METERED_ALPN.to_vec());
                }
                fallback.push(ALPN.to_vec());
                let opts = iroh::endpoint::ConnectOptions::new().with_additional_alpns(fallback);
                Ok::<_, anyhow::Error>(
                    ep.connect_with_opts(addr, crate::wire::BSG1_ALPN, opts)
                        .await?
                        .await?,
                )
            } else if swarm {
                let opts = iroh::endpoint::ConnectOptions::new()
                    .with_additional_alpns(vec![ALPN.to_vec()]);
                Ok::<_, anyhow::Error>(
                    ep.connect_with_opts(addr, crate::wire::METERED_ALPN, opts)
                        .await?
                        .await?,
                )
            } else {
                Ok(ep.connect(addr, ALPN).await?)
            }
        })
        .await??;
        ensure!(
            conn.remote_id() == expected
                && matches!(
                    conn.alpn(),
                    ALPN | crate::wire::METERED_ALPN | crate::wire::BSG1_ALPN
                ),
            "wrong home"
        );
        Ok(conn)
    }
}

/// Sample the selected path once: its transport and both displayed RTT
/// units must describe the same path even during a relay handoff.
pub(crate) fn path(conn: &Connection) -> (&'static str, Option<Duration>) {
    conn.paths()
        .iter()
        .find(|p| p.is_selected())
        .map(|p| (if p.is_ip() { "direct" } else { "relay" }, Some(p.rtt())))
        .unwrap_or(("unknown", None))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn chosen(
        server: &Endpoint,
        client: &Endpoint,
        net: Network,
        swarm: bool,
        native: bool,
    ) -> Result<Vec<u8>> {
        let addr = net.address(server)?;
        let (client, server) = tokio::join!(
            net.connect_timeout(client, addr, swarm, native, Duration::from_secs(5)),
            async {
                let incoming = server
                    .accept()
                    .await
                    .ok_or_else(|| anyhow::anyhow!("closed"))?;
                Ok::<_, anyhow::Error>(incoming.await?)
            }
        );
        let client = client?;
        let server = server?;
        assert_eq!(client.alpn(), server.alpn());
        let alpn = client.alpn().to_vec();
        client.close(0u32.into(), b"end");
        Ok(alpn)
    }

    #[test]
    fn mapped_socket_and_relay_survive_interface_limit() {
        let mut addr = EndpointAddr::from_parts(
            SecretKey::generate().public(),
            (1..=16).map(|p| TransportAddr::Ip(([10, 0, 0, 1], p).into())),
        );
        let relay = TransportAddr::Relay("https://relay.example.org/".parse().unwrap());
        let observed = TransportAddr::Ip(([192, 0, 2, 3], 4242).into());
        addr.addrs.insert(relay.clone());
        seed_routes(&mut addr, Some(observed.clone()));
        assert_eq!(addr.addrs.len(), 16);
        assert!(addr.addrs.contains(&relay) && addr.addrs.contains(&observed));
    }

    #[tokio::test]
    async fn native_negotiates_bsg1_with_legacy_fallback() -> Result<()> {
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let client = net.bind(SecretKey::generate()).await?;
        let modern = net.bind(SecretKey::generate()).await?;
        modern.set_alpns(vec![
            crate::wire::BSG1_ALPN.to_vec(),
            crate::wire::METERED_ALPN.to_vec(),
            ALPN.to_vec(),
        ]);
        assert_eq!(
            chosen(&modern, &client, net, true, true).await?,
            crate::wire::BSG1_ALPN
        );
        assert_eq!(
            chosen(&modern, &client, net, true, false).await?,
            crate::wire::METERED_ALPN
        );

        // A legacy home only selects a legacy ALPN; the worker rejects it
        // itself instead of sending BSG1 frames on that connection.
        let legacy = net.bind(SecretKey::generate()).await?;
        legacy.set_alpns(vec![ALPN.to_vec()]);
        assert_eq!(chosen(&legacy, &client, net, false, true).await?, ALPN);
        assert_eq!(chosen(&legacy, &client, net, true, false).await?, ALPN);

        // Legacy workers never offer BSG1, even to a modern home.
        let legacy_worker = net.bind(SecretKey::generate()).await?;
        assert_eq!(
            chosen(&modern, &legacy_worker, net, false, false).await?,
            ALPN
        );
        Ok(())
    }
    #[test]
    fn quic_bdp_windows_cover_multi_chunk_high_rtt_links() {
        const {
            assert!(
                STREAM_RECEIVE_WINDOW_BYTES
                    >= crate::wire::MAX_BULK_LEAF + crate::wire::MAX_BULK_HEADER as u32
            );
            assert!(STREAM_RECEIVE_WINDOW_BYTES < (8 << 20));
            assert!(CONNECTION_WINDOW_BYTES >= 4 * STREAM_RECEIVE_WINDOW_BYTES);
            assert!(CONNECTION_WINDOW_BYTES >= 64 << 20);
            assert!(MAX_UNI_STREAMS >= crate::transfer::INPUT_WINDOW as u32);
        }
    }
}
