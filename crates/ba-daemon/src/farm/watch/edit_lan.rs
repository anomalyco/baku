//! Run `farm::watch::edit_lan::fixture` alone with `--exact --ignored --nocapture`.
//! Start BA_EDIT_LAN=client first. Pass its BA_EDIT_ADDR value to the server as
//! BA_EDIT_PEER. Write the server's value to the client's printed BA_EDIT_PEER_FILE.
//! Use `BAKU_RUNTIME_DIR=<printed path> edit_probe lan [PROJECT_ID]` repeatedly.
//! BA_EDIT_PROJECTS is a colon-separated allowlist (empty by default). Set
//! BA_EDIT_CONTROL=1 to grant control, BA_EDIT_READ_ONLY=1 to veto writes, and
//! BA_EDIT_TIMEOUT to bound the entire run in seconds (default 900).
//! The broker proxy has process-lifetime listener threads, so use a fresh test
//! process for each pairing. Only public endpoint IDs and LAN routes cross hosts.
#![cfg(unix)]

use super::Service;
use anyhow::{Context, Result, ensure};
use ba_farm::{
    endpoint::Network,
    iroh::{Endpoint, EndpointAddr, Watcher, protocol::Router},
    trust::{Role, Trust},
    watch::Peers,
};
use ba_supervisor::farm;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    net::{IpAddr, SocketAddr},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::time::{sleep, timeout};

static STOP: AtomicBool = AtomicBool::new(false);

struct Signal(libc::c_int, libc::sighandler_t);

impl Signal {
    fn install(sig: libc::c_int) -> io::Result<Self> {
        extern "C" fn stop(_: libc::c_int) {
            STOP.store(true, Ordering::Relaxed);
        }
        // SAFETY: this standalone test's handler only sets a static, lock-free flag.
        let old = unsafe { libc::signal(sig, stop as *const () as libc::sighandler_t) };
        if old == libc::SIG_ERR {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(sig, old))
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        // SAFETY: restore the disposition returned for this signal by signal().
        unsafe { libc::signal(self.0, self.1) };
    }
}

fn lan(addr: &SocketAddr) -> bool {
    addr.port() != 0
        && match addr.ip() {
            IpAddr::V4(ip) => ip.is_private(),
            IpAddr::V6(ip) => ip.is_unique_local(),
        }
}

async fn public_address(endpoint: &Endpoint) -> Result<String> {
    let mut watch = endpoint.watch_addr();
    let mut addr = watch.get();
    loop {
        let routes: Vec<_> = addr
            .ip_addrs()
            .copied()
            .filter(lan)
            .take(ba_farm::invite::MAX_ADDRS)
            .map(|s| s.to_string())
            .collect();
        if !routes.is_empty() {
            return Ok(format!("{} {}", addr.id, routes.join(" ")));
        }
        addr = watch.updated().await?;
    }
}

fn parse_peer(text: &str) -> Result<EndpointAddr> {
    let mut fields = text.split_whitespace();
    let id = fields.next().context("missing peer ID")?;
    ensure!(id.len() == 64, "expected full endpoint ID");
    let mut addr = EndpointAddr::new(id.parse()?);
    for route in fields {
        let socket = route.parse()?;
        ensure!(lan(&socket), "expected a private LAN address and port");
        addr = addr.with_ip_addr(socket);
    }
    ensure!(!addr.is_empty(), "missing peer LAN address");
    Ok(addr)
}

async fn wait_for_peer(file: &Path) -> Result<EndpointAddr> {
    loop {
        match fs::read_to_string(file) {
            Ok(text) if !text.trim().is_empty() => return parse_peer(&text),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        sleep(Duration::from_millis(100)).await;
    }
}

fn flag(name: &str) -> Result<bool> {
    match env::var(name).as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(env::VarError::NotPresent) => Ok(false),
        _ => anyhow::bail!("{name} must be 0 or 1"),
    }
}

async fn start(
    root: &Path,
    client: bool,
    mut trust: Trust,
    net: Network,
    ep: &Endpoint,
) -> Result<Router> {
    let local = timeout(Duration::from_secs(10), public_address(ep))
        .await
        .context("no private LAN address")??;
    println!("\nBA_EDIT_PID={}", std::process::id());
    let remote = if client {
        let file = env::var_os("BA_EDIT_PEER_FILE")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("server.addr"));
        ensure!(
            !file.try_exists()? || fs::metadata(&file)?.len() == 0,
            "use a fresh BA_EDIT_PEER_FILE"
        );
        println!("BA_EDIT_PEER_FILE={}", file.display());
        println!("BA_EDIT_ADDR={local}");
        io::stdout().flush()?;
        wait_for_peer(&file).await?
    } else {
        parse_peer(
            &env::var("BA_EDIT_PEER")
                .context("set BA_EDIT_PEER to the client's BA_EDIT_ADDR value")?,
        )?
    };
    let id = remote.id;
    trust.pin(remote)?;
    trust.paired(id)?;
    let peers = Peers::worker(Arc::new(Mutex::new(trust)), net);
    let service = Service::new(root.into(), peers);
    let router = if client {
        farm::prepare_endpoints(root)?;
        let router = service
            .clone()
            .register(Router::builder(ep.clone()))
            .spawn();
        service.proxy(ep.clone(), BTreeMap::from([("lan".into(), id.to_string())]))?;
        println!("BAKU_RUNTIME_DIR={}", root.display());
        router
    } else {
        let roots = env::var_os("BA_EDIT_PROJECTS")
            .map(|p| env::split_paths(&p).collect::<Vec<_>>())
            .unwrap_or_default();
        for root in &roots {
            crate::farm::check_edit_project(root)?;
        }
        let grants = if flag("BA_EDIT_CONTROL")? {
            serde_json::from_value(serde_json::json!([id.to_string()]))?
        } else {
            Default::default()
        };
        let router = service
            .with_control(grants)
            .with_edits(&roots, flag("BA_EDIT_READ_ONLY")?)?
            .register(Router::builder(ep.clone()))
            .spawn();
        println!("BA_EDIT_ADDR={local}");
        router
    };
    io::stdout().flush()?;
    Ok(router)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "manual two-host edit_probe fixture; run alone with BA_EDIT_LAN=client or server"]
async fn fixture() -> Result<()> {
    let client = match env::var("BA_EDIT_LAN").as_deref() {
        Ok("client") => true,
        Ok("server") => false,
        _ => anyhow::bail!("set BA_EDIT_LAN=client or server"),
    };
    let seconds: u32 = env::var("BA_EDIT_TIMEOUT")
        .unwrap_or_else(|_| "900".into())
        .parse()?;
    ensure!(seconds > 0, "BA_EDIT_TIMEOUT must be positive");
    let _interrupt = Signal::install(libc::SIGINT)?;
    let _terminate = Signal::install(libc::SIGTERM)?;
    let _hangup = Signal::install(libc::SIGHUP)?;
    let dir = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()?;
    let trust = Trust::open(&dir.path().join("trust"), Role::Worker)?;
    let net = Network::default();
    let ep = net.bind(trust.key()).await?;
    let stop = async {
        while !STOP.load(Ordering::Relaxed) {
            sleep(Duration::from_millis(100)).await;
        }
    };
    let deadline = sleep(Duration::from_secs(seconds.into()));
    tokio::pin!(stop, deadline);
    let router = tokio::select! {
        result = start(dir.path(), client, trust, net, &ep) => result.map(Some),
        _ = &mut stop => Ok(None),
        _ = &mut deadline => Err(anyhow::anyhow!("timed out waiting for pairing")),
    };
    match router {
        Ok(Some(router)) => {
            tokio::select! {
                _ = stop => {}
                _ = deadline => {}
            }
            timeout(Duration::from_secs(10), router.shutdown()).await??;
        }
        result => {
            ep.close().await;
            result?;
        }
    }
    dir.close()?;
    Ok(())
}
