//! Bounded watch admission, prompt disconnect reclaim and typed busy errors.
use super::*;
use ba_farm::{
    Device,
    broker::{Cohort, Home},
    endpoint::Network,
    home::Server,
    iroh::EndpointAddr,
    trust::{Role, Trust},
    watch::{PEER_DENIED, Peers, WATCH_BUSY},
};
use ba_supervisor::farm;
use binary::{Call, Frame, Response};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
};

struct Fixture {
    _dir: tempfile::TempDir,
    home_root: PathBuf,
    worker_root: PathBuf,
    address: EndpointAddr,
    home_service: Arc<Service>,
    worker_service: Arc<Service>,
    worker_endpoint: Endpoint,
    server: Server,
}

impl Fixture {
    async fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home_root = root.join("h");
        let worker_root = root.join("w");
        for root in [&home_root, &worker_root] {
            std::fs::create_dir_all(root)?;
            farm::prepare_endpoints(root)?;
        }
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let mut owner = Trust::open(&root.join("owner"), Role::Home)?;
        let mut viewer = Trust::open(&root.join("viewer"), Role::Worker)?;
        let viewer_id = viewer.id();
        let invite = owner
            .host(viewer_id, [7; 16], EndpointAddr::new(owner.id()))?
            .context("invite")?;
        owner.redeem(viewer_id, invite.id, invite.token)?;
        let home = Home::new(
            owner,
            root.join("jobs"),
            vec![Cohort {
                device: Device::Cpu,
                abi: [4; 32],
                profile: [6; 32],
            }],
        )?;
        let home_service = Arc::new(
            Service::new(home_root.clone(), Peers::home(home.clone())).with_farm_grants(
                serde_json::from_value(json!({viewer_id.to_string(): "watch"}))?,
            ),
        );
        let server = home
            .listen_with(net, 0, |r| {
                Service::clone(home_service.as_ref()).register(r)
            })
            .await?;
        home_service.proxy(server.endpoint(), BTreeMap::new())?;
        let address = server.address()?;
        viewer.pin(address.clone())?;
        viewer.paired(address.id)?;
        let worker_endpoint = net.bind(viewer.key()).await?;
        let worker_service = Arc::new(Service::new(
            worker_root.clone(),
            Peers::worker(Arc::new(Mutex::new(viewer)), net),
        ));
        worker_service.proxy(
            worker_endpoint.clone(),
            BTreeMap::from([("home".into(), address.id.to_string())]),
        )?;
        Ok(Self {
            _dir: dir,
            home_root,
            worker_root,
            address,
            home_service,
            worker_service,
            worker_endpoint,
            server,
        })
    }

    async fn shutdown(self) -> Result<()> {
        timeout(OPEN, self.worker_service.as_ref().shutdown()).await??;
        timeout(OPEN, self.home_service.as_ref().shutdown()).await??;
        self.worker_endpoint.close().await;
        self.server.shutdown().await
    }
}

fn open_local(root: &std::path::Path, id: u32) -> Result<Frame> {
    let stream = binary::connect(root, None, id, &Call::FarmWatch {})?;
    stream.set_read_timeout(Some(Duration::from_secs(4)))?;
    Ok(Frame::read(&mut std::io::BufReader::new(stream), id)?)
}

fn open_routed(root: &std::path::Path, peer: &str, id: u32) -> Result<Response> {
    let mut stream = binary::connect(root, Some(peer), id, &Call::FarmWatch {})?;
    stream.set_read_timeout(Some(Duration::from_secs(4)))?;
    Ok(Frame::read(&mut stream, id)?.response)
}

async fn wait_permits(service: &Service, want: usize) -> Result<()> {
    timeout(Duration::from_secs(1), async {
        while service.subscribers.available_permits() != want {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_watch_churn_scales_and_busy_is_distinct() -> Result<()> {
    let fixture = Fixture::new().await?;
    let service = fixture.home_service.clone();
    let root = fixture.home_root.clone();

    // Saturating active subscriptions must return a typed retryable error,
    // not masquerade as a peer permission failure.
    let held: Vec<_> = (0..ROSTERS)
        .map(|_| service.subscribers.clone().try_acquire_owned().unwrap())
        .collect();
    let busy = tokio::task::spawn_blocking(move || open_local(&root, 7)).await??;
    assert!(
        matches!(
            &busy.response,
            Response::Error { code, message, .. }
                if code == WATCH_BUSY && message == "farm watch busy"
        ),
        "{:?}",
        busy.response
    );
    drop(held);
    wait_permits(&service, ROSTERS).await?;

    // More than thirty live clients with closing/reopening waves must all
    // receive independent cursors, and all permits must return promptly.
    let root = fixture.home_root.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let open = |id: u32| -> Result<std::io::BufReader<Stream>> {
            let stream = binary::connect(&root, None, id, &Call::FarmWatch {})?;
            stream.set_read_timeout(Some(Duration::from_secs(4)))?;
            let mut reader = std::io::BufReader::new(stream);
            let frame = Frame::read(&mut reader, id)?;
            assert_eq!(frame.response, Response::FarmWatch {});
            assert_eq!(&frame.buffers[0][..4], &2u32.to_le_bytes());
            assert_eq!(&frame.buffers[0][4..12], &0u64.to_le_bytes());
            assert_eq!(frame.buffers[0][12], 7);
            Ok(reader)
        };
        let mut clients = Vec::new();
        for id in 1..=36u32 {
            clients.push(open(id)?);
        }
        for wave in 0..4u32 {
            for slot in 0..5u32 {
                clients.remove(0);
                let id = 1000 + wave * 10 + slot;
                clients.push(open(id)?);
            }
        }
        drop(clients);
        Ok(())
    })
    .await??;
    wait_permits(&service, ROSTERS).await?;
    fixture.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn routed_watch_churn_scales_over_thirty_and_reclaims() -> Result<()> {
    let fixture = Fixture::new().await?;
    let root = fixture.worker_root.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let open = |id: u32| -> Result<std::io::BufReader<Stream>> {
            let stream = binary::connect(&root, Some("home"), id, &Call::FarmWatch {})?;
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut reader = std::io::BufReader::new(stream);
            let frame = Frame::read(&mut reader, id)?;
            assert_eq!(frame.response, Response::FarmWatch {});
            assert_eq!(frame.buffers[0][12], 7);
            Ok(reader)
        };
        let mut clients = Vec::new();
        for id in 1..=32u32 {
            clients.push(open(id)?);
        }
        for wave in 0..3u32 {
            for slot in 0..5u32 {
                clients.remove(0);
                let id = 2000 + wave * 10 + slot;
                clients.push(open(id)?);
            }
        }
        drop(clients);
        Ok(())
    })
    .await??;
    wait_permits(&fixture.home_service, ROSTERS).await?;
    fixture.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn proxy_and_iroh_reclaim_and_reject_compatibly() -> Result<()> {
    let fixture = Fixture::new().await?;
    let root = fixture.worker_root.clone();

    // A routed watch through the local proxy and its QUIC stream returns its
    // feed promptly when the local subscriber disconnects.
    tokio::task::spawn_blocking(move || -> Result<()> {
        let response = open_routed(&root, "home", 11)?;
        assert_eq!(response, Response::FarmWatch {});
        Ok(())
    })
    .await??;
    wait_permits(&fixture.home_service, ROSTERS).await?;

    // A direct iroh subscriber likewise reclaims on stream drop without
    // waiting for a heartbeat or write timeout.
    let conn = fixture
        .worker_endpoint
        .connect(fixture.address.clone(), ALPN)
        .await?;
    let (mut tx, rx) = conn.open_bi().await?;
    tx.write_all(&Call::FarmWatch {}.request(21, None, None)?)
        .await?;
    tx.finish()?;
    timeout(Duration::from_secs(2), async {
        while fixture.home_service.subscribers.available_permits() == ROSTERS {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    drop(rx);
    drop(tx);
    drop(conn);
    wait_permits(&fixture.home_service, ROSTERS).await?;

    // Unknown/unavailable peers expose PEER_DENIED with admission detail,
    // distinct from the retryable WATCH_BUSY capacity code.
    let root = fixture.worker_root.clone();
    let denied = tokio::task::spawn_blocking(move || open_routed(&root, "missing", 31)).await??;
    assert!(
        matches!(
            &denied,
            Response::Error { code, message, .. }
                if code == PEER_DENIED && message == "invalid peer"
        ),
        "{:?}",
        denied
    );

    // Remote admission saturation crosses the proxy as WATCH_BUSY, and
    // clearing it admits a fresh subscription immediately.
    let held: Vec<_> = (0..ROSTERS)
        .map(|_| {
            fixture
                .home_service
                .subscribers
                .clone()
                .try_acquire_owned()
                .unwrap()
        })
        .collect();
    let root = fixture.worker_root.clone();
    let busy = tokio::task::spawn_blocking(move || open_routed(&root, "home", 41)).await??;
    assert!(
        matches!(&busy, Response::Error { code, .. } if code == WATCH_BUSY),
        "{:?}",
        busy
    );
    drop(held);
    let root = fixture.worker_root.clone();
    let resumed = tokio::task::spawn_blocking(move || open_routed(&root, "home", 42)).await??;
    assert_eq!(resumed, Response::FarmWatch {});
    wait_permits(&fixture.home_service, ROSTERS).await?;
    fixture.shutdown().await
}
