//! C-ABI transport layer over iroh QUIC endpoints for the Blood runtime.
//! Handles are process-global u64 ids; all async work runs on one shared Tokio runtime.
use std::{
    borrow::Cow,
    cell::RefCell,
    collections::HashMap,
    future::Future,
    net::{IpAddr, SocketAddr},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use iroh::{
    Endpoint, EndpointAddr, RelayMode, RelayUrl, SecretKey, TransportAddr,
    address_lookup::AddrFilter,
    endpoint::{
        BindOpts, ConnectOptions, ConnectWithOptsError, ConnectingError, Connection, ConnectionError,
        QuicTransportConfig, ReadError, RecvStream, SendStream, VarInt, WriteError, presets,
    },
};
use iroh_mdns_address_lookup::MdnsAddressLookup;
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use tokio::sync::{Semaphore, mpsc};

const BAI_OK: i32 = 0;
const BAI_ERR: i32 = -1;
const BAI_ERR_INVALID: i32 = -2;
const BAI_ERR_CLOSED: i32 = -3;
const BAI_ERR_TIMEOUT: i32 = -4;
const BAI_ERR_AGAIN: i32 = -5;
const BAI_ERR_BUFFER: i32 = -6;
const BAI_ERR_HANDLE: i32 = -7;
const BAI_ERR_ROUTE: i32 = -8;
const BAI_ERR_ALPN: i32 = -9;
const BAI_ERR_RESET: i32 = -10;
const BAI_ERR_PANIC: i32 = -11;

type R = Result<i32, i32>;

thread_local! {
    static LAST_ERROR: RefCell<(u64, String)> = const { RefCell::new((0, String::new())) };
}

fn set_error(code: u64, msg: impl Into<String>) {
    LAST_ERROR.with(|e| *e.borrow_mut() = (code, msg.into()));
}

fn fail(code: i32, msg: impl Into<String>) -> i32 {
    set_error(0, msg);
    code
}

fn ffi(f: impl FnOnce() -> R) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(code)) | Ok(Err(code)) => code,
        Err(_) => {
            set_error(0, "internal panic in ba_iroh");
            BAI_ERR_PANIC
        }
    }
}

unsafe fn raw_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(fail(BAI_ERR_INVALID, "null input pointer with non-zero length"));
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn raw_slice_mut<'a>(ptr: *mut u8, len: usize) -> Result<&'a mut [u8], i32> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(fail(BAI_ERR_INVALID, "null output pointer with non-zero length"));
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

unsafe fn copy_out(out: *mut u8, cap: usize, data: &[u8], out_len: *mut u64) -> R {
    if out_len.is_null() {
        return Err(fail(BAI_ERR_INVALID, "null out_len pointer"));
    }
    unsafe { *out_len = data.len() as u64 };
    if cap < data.len() {
        return Err(fail(BAI_ERR_BUFFER, "output buffer too small"));
    }
    if !data.is_empty() {
        if out.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null output pointer"));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len()) };
    }
    Ok(BAI_OK)
}

static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

fn runtime() -> &'static tokio::runtime::Runtime {
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("ba-iroh")
            .build()
            .expect("build ba-iroh runtime")
    })
}

fn enter_runtime() -> Result<(), i32> {
    if tokio::runtime::Handle::try_current().is_ok() {
        Err(fail(BAI_ERR_PANIC, "called from inside a tokio runtime thread"))
    } else {
        Ok(())
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    runtime().block_on(fut)
}

enum Wait {
    Timeout,
    Again,
}

async fn wait<T>(fut: impl Future<Output = T>, timeout_ms: i64) -> Result<T, Wait> {
    if timeout_ms == 0 {
        tokio::select! {
            biased;
            out = fut => Ok(out),
            () = std::future::ready(()) => Err(Wait::Again),
        }
    } else if timeout_ms < 0 {
        Ok(fut.await)
    } else {
        tokio::time::timeout(Duration::from_millis(u64::try_from(timeout_ms).unwrap_or(0)), fut)
            .await
            .map_err(|_| Wait::Timeout)
    }
}

fn close_code(err: &ConnectionError) -> u64 {
    match err {
        ConnectionError::ApplicationClosed(f) => f.error_code.into_inner(),
        ConnectionError::ConnectionClosed(f) => u64::from(f.error_code),
        _ => 0,
    }
}

fn map_connecting_error(err: &ConnectingError) -> i32 {
    match err {
        ConnectingError::ConnectionError { source, .. } => match source {
            ConnectionError::ConnectionClosed(f) if u64::from(f.error_code) == 0x178 => {
                fail(BAI_ERR_ALPN, "alpn mismatch")
            }
            ConnectionError::TimedOut => fail(BAI_ERR_TIMEOUT, "connect timed out"),
            ConnectionError::ApplicationClosed(_)
            | ConnectionError::ConnectionClosed(_)
            | ConnectionError::LocallyClosed
            | ConnectionError::Reset => {
                set_error(close_code(source), source.to_string());
                BAI_ERR_CLOSED
            }
            other => fail(BAI_ERR, format!("connect failed: {other}")),
        },
        other => fail(BAI_ERR, format!("handshake failed: {other}")),
    }
}

fn map_opts_error(err: &ConnectWithOptsError) -> i32 {
    match err {
        ConnectWithOptsError::EndpointClosed { .. } => fail(BAI_ERR_CLOSED, "endpoint closed"),
        ConnectWithOptsError::InvalidAlpn { .. } => fail(BAI_ERR_ALPN, "invalid alpn"),
        ConnectWithOptsError::SelfConnect { .. } => fail(BAI_ERR_INVALID, "invalid home"),
        ConnectWithOptsError::NoAddress { .. } => fail(BAI_ERR_ROUTE, "no permitted route"),
        other => fail(BAI_ERR, format!("connect failed: {other}")),
    }
}

fn fail_closed(err: &ConnectionError) -> i32 {
    set_error(close_code(err), err.to_string());
    BAI_ERR_CLOSED
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], i32> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| fail(BAI_ERR_INVALID, "config length overflow"))?;
        if end > self.buf.len() {
            return Err(fail(BAI_ERR_INVALID, "truncated config"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, i32> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, i32> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn done(&self) -> Result<(), i32> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(fail(BAI_ERR_INVALID, format!("{} trailing bytes", self.buf.len() - self.pos)))
        }
    }
}

fn read_alpns(r: &mut Reader, allow_zero: bool) -> Result<Vec<Vec<u8>>, i32> {
    let count = usize::from(r.u16()?);
    if count > 32 || (count == 0 && !allow_zero) {
        return Err(fail(BAI_ERR_INVALID, format!("invalid ALPN count {count}")));
    }
    let mut alpns = Vec::with_capacity(count);
    for _ in 0..count {
        let len = usize::from(r.u16()?);
        if len == 0 || len > 255 {
            return Err(fail(BAI_ERR_INVALID, format!("invalid ALPN length {len}")));
        }
        alpns.push(r.take(len)?.to_vec());
    }
    Ok(alpns)
}

fn parse_alpns(bytes: &[u8]) -> Result<Vec<Vec<u8>>, i32> {
    let mut r = Reader::new(bytes);
    let alpns = read_alpns(&mut r, false)?;
    r.done()?;
    Ok(alpns)
}

struct Network {
    relay: bool,
    mdns: bool,
    loopback: bool,
    relay_only: bool,
    relay_url: Option<RelayUrl>,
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

impl Network {
    fn relay_mode(&self) -> RelayMode {
        if !self.relay {
            RelayMode::Disabled
        } else if let Some(url) = &self.relay_url {
            RelayMode::custom([url.clone()])
        } else {
            RelayMode::Default
        }
    }
    fn permitted(&self, a: &TransportAddr) -> bool {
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
    fn address(&self, ep: &Endpoint) -> Result<EndpointAddr, i32> {
        let mut addr = if self.loopback {
            EndpointAddr::from_parts(ep.id(), ep.bound_sockets().into_iter().map(TransportAddr::Ip))
        } else {
            ep.addr()
        };
        addr.addrs.retain(|a| self.permitted(a));
        if addr.addrs.is_empty() && !self.mdns {
            return Err(fail(BAI_ERR_ROUTE, "no permitted route"));
        }
        Ok(addr)
    }
}

struct BindCfg {
    net: Network,
    port: u16,
    alpns: Vec<Vec<u8>>,
    key: SecretKey,
}

fn parse_bind(bytes: &[u8]) -> Result<BindCfg, i32> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != b"BAI1" {
        return Err(fail(BAI_ERR_INVALID, "bad BAI1 magic"));
    }
    let version = r.u8()?;
    if version != 1 {
        return Err(fail(BAI_ERR_INVALID, format!("unsupported BAI1 version {version}")));
    }
    let flags = r.u8()?;
    if flags & !0x1f != 0 {
        return Err(fail(BAI_ERR_INVALID, format!("unknown BAI1 flags {flags:#x}")));
    }
    let (relay, mdns, loopback, relay_only) =
        (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0, flags & 8 != 0);
    if (loopback && (relay || mdns || relay_only)) || (relay_only && !relay) {
        return Err(fail(BAI_ERR_ROUTE, "invalid route policy"));
    }
    let port = r.u16()?;
    let relay_len = usize::from(r.u16()?);
    let relay_raw = r.take(relay_len)?;
    let relay_url = if relay_raw.is_empty() {
        None
    } else {
        let text = std::str::from_utf8(relay_raw)
            .map_err(|_| fail(BAI_ERR_INVALID, "relay url is not utf-8"))?;
        let url = text
            .parse::<RelayUrl>()
            .map_err(|e| fail(BAI_ERR_ROUTE, format!("invalid relay url: {e}")))?;
        Some(url)
    };
    let alpns = read_alpns(&mut r, true)?;
    let key = if flags & 16 != 0 {
        let seed: [u8; 32] = r
            .take(32)?
            .try_into()
            .map_err(|_| fail(BAI_ERR_INVALID, "bad secret key length"))?;
        SecretKey::from_bytes(&seed)
    } else {
        SecretKey::generate()
    };
    r.done()?;
    Ok(BindCfg { net: Network { relay, mdns, loopback, relay_only, relay_url }, port, alpns, key })
}

fn transport_config() -> QuicTransportConfig {
    QuicTransportConfig::builder()
        .keep_alive_interval(Duration::from_secs(3))
        .default_path_keep_alive_interval(Duration::from_secs(3))
        .max_idle_timeout(iroh::endpoint::IdleTimeout::try_from(Duration::from_secs(60)).ok())
        .max_concurrent_bidi_streams(96u32.into())
        .max_concurrent_uni_streams(32u32.into())
        .stream_receive_window((6u32 << 20).into())
        .receive_window((64u32 << 20).into())
        .send_window(u64::from(64u32 << 20))
        .datagram_receive_buffer_size(None)
        .build()
}

struct EndpointObj {
    ep: Endpoint,
    net: Network,
    rx: tokio::sync::Mutex<mpsc::Receiver<Connection>>,
    pump: Mutex<Option<tokio::task::JoinHandle<()>>>,
    closed: AtomicBool,
    notify: tokio::sync::Notify,
}

struct StreamObj {
    send: Mutex<Option<SendStream>>,
    recv: Mutex<Option<RecvStream>>,
    finished: AtomicBool,
}

enum Object {
    Endpoint(Arc<EndpointObj>),
    Conn(Connection),
    Stream(Arc<StreamObj>),
}

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static OBJECTS: OnceLock<Mutex<HashMap<u64, Object>>> = OnceLock::new();

fn table() -> std::sync::MutexGuard<'static, HashMap<u64, Object>> {
    OBJECTS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn insert(obj: Object) -> u64 {
    let id = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    table().insert(id, obj);
    id
}

fn get_ep(handle: u64) -> Result<Arc<EndpointObj>, i32> {
    match table().get(&handle) {
        Some(Object::Endpoint(ep)) => Ok(ep.clone()),
        Some(_) => Err(fail(BAI_ERR_INVALID, "handle is not an endpoint")),
        None => Err(fail(BAI_ERR_HANDLE, "unknown endpoint handle")),
    }
}

fn get_conn(handle: u64) -> Result<Connection, i32> {
    match table().get(&handle) {
        Some(Object::Conn(conn)) => Ok(conn.clone()),
        Some(_) => Err(fail(BAI_ERR_INVALID, "handle is not a connection")),
        None => Err(fail(BAI_ERR_HANDLE, "unknown connection handle")),
    }
}

fn get_stream(handle: u64) -> Result<Arc<StreamObj>, i32> {
    match table().get(&handle) {
        Some(Object::Stream(stream)) => Ok(stream.clone()),
        Some(_) => Err(fail(BAI_ERR_INVALID, "handle is not a stream")),
        None => Err(fail(BAI_ERR_HANDLE, "unknown stream handle")),
    }
}

fn take<F>(handle: u64, f: F) -> Result<Object, i32>
where
    F: FnOnce(&Object) -> bool,
{
    let mut t = table();
    let Some(obj) = t.get(&handle) else {
        return Err(fail(BAI_ERR_HANDLE, "unknown handle"));
    };
    if !f(obj) {
        return Err(fail(BAI_ERR_INVALID, "handle has the wrong type"));
    }
    t.remove(&handle).ok_or_else(|| fail(BAI_ERR_HANDLE, "unknown handle"))
}

fn take_conn(handle: u64) -> Result<Connection, i32> {
    match take(handle, |o| matches!(o, Object::Conn(_)))? {
        Object::Conn(conn) => Ok(conn),
        _ => Err(fail(BAI_ERR_INVALID, "handle is not a connection")),
    }
}

fn take_stream(handle: u64) -> Result<Arc<StreamObj>, i32> {
    match take(handle, |o| matches!(o, Object::Stream(_)))? {
        Object::Stream(stream) => Ok(stream),
        _ => Err(fail(BAI_ERR_INVALID, "handle is not a stream")),
    }
}

async fn accept_pump(ep: Endpoint, tx: mpsc::Sender<Connection>) {
    let sem = Arc::new(Semaphore::new(32));
    while let Some(incoming) = ep.accept().await {
        let tx = tx.clone();
        let sem = sem.clone();
        tokio::spawn(async move {
            let Ok(permit) = sem.acquire_owned().await else {
                return;
            };
            let _permit = permit;
            let handshake = async move { incoming.await };
            if let Ok(Ok(conn)) = tokio::time::timeout(Duration::from_secs(5), handshake).await {
                let _ = tx.send(conn).await;
            }
        });
    }
}

fn bind_addr_builder(
    builder: iroh::endpoint::Builder,
    addr: SocketAddr,
    required: bool,
) -> Result<iroh::endpoint::Builder, i32> {
    let res = if required {
        builder.bind_addr(addr)
    } else {
        builder.bind_addr_with_opts(addr, BindOpts::default().set_is_required(false))
    };
    res.map_err(|e| fail(BAI_ERR_INVALID, format!("invalid bind address: {e}")))
}

async fn bind_endpoint(cfg: BindCfg) -> Result<Arc<EndpointObj>, i32> {
    let BindCfg { net, port, alpns, key } = cfg;
    let mut builder = Endpoint::builder(presets::Minimal)
        .secret_key(key)
        .transport_config(transport_config())
        .relay_mode(net.relay_mode())
        .alpns(alpns);
    if net.relay_only {
        builder = builder.clear_ip_transports();
    } else if net.loopback {
        builder = builder.clear_ip_transports();
        builder = bind_addr_builder(builder, SocketAddr::from(([127, 0, 0, 1], port)), true)?;
    } else if port != 0 {
        builder = builder.clear_ip_transports();
        builder = bind_addr_builder(builder, SocketAddr::from(([0, 0, 0, 0], port)), true)?;
        builder = bind_addr_builder(builder, SocketAddr::from(([0u16; 8], port)), false)?;
    }
    if net.mdns {
        builder = builder.address_lookup(MdnsAddressLookup::builder().addr_filter(AddrFilter::new(
            |all| Cow::Owned(all.iter().filter(|a| lan(a)).cloned().collect()),
        )));
    }
    let ep = builder
        .bind()
        .await
        .map_err(|e| fail(BAI_ERR, format!("bind failed: {e}")))?;
    if net.relay {
        let _ = tokio::time::timeout(Duration::from_secs(2), ep.online()).await;
    }
    let (tx, rx) = mpsc::channel(64);
    let pump = tokio::spawn(accept_pump(ep.clone(), tx));
    Ok(Arc::new(EndpointObj {
        ep,
        net,
        rx: tokio::sync::Mutex::new(rx),
        pump: Mutex::new(Some(pump)),
        closed: AtomicBool::new(false),
        notify: tokio::sync::Notify::new(),
    }))
}

async fn recv_conn(ep: Arc<EndpointObj>) -> Option<Connection> {
    let notified = ep.notify.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if ep.closed.load(Ordering::Acquire) {
        return None;
    }
    tokio::select! {
        biased;
        () = &mut notified => None,
        conn = async {
            let mut rx = ep.rx.lock().await;
            rx.recv().await
        } => conn,
    }
}

fn conn_info_bytes(conn: &Connection) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(conn.remote_id().as_bytes());
    out.extend_from_slice(&u64::try_from(conn.stable_id()).unwrap_or(0).to_le_bytes());
    let (mut path_kind, mut rtt_us) = (0u8, 0u64);
    for p in conn.paths().iter() {
        if p.is_selected() {
            path_kind = if p.is_ip() { 1 } else { 2 };
            rtt_us = u64::try_from(p.rtt().as_micros()).unwrap_or(u64::MAX);
            break;
        }
    }
    out.push(path_kind);
    out.extend_from_slice(&rtt_us.to_le_bytes());
    let alpn = conn.alpn();
    let alpn_len = alpn.len().min(255);
    out.push(alpn_len as u8);
    out.extend_from_slice(&alpn[..alpn_len]);
    match conn.close_reason() {
        None => out.push(0),
        Some(err) => {
            out.push(1);
            let (kind, code, reason) = match &err {
                ConnectionError::ApplicationClosed(f) => {
                    (0u8, f.error_code.into_inner(), f.reason.to_vec())
                }
                ConnectionError::ConnectionClosed(f) => {
                    (1u8, u64::from(f.error_code), f.reason.to_vec())
                }
                ConnectionError::TimedOut => (2, 0, err.to_string().into_bytes()),
                ConnectionError::LocallyClosed => (3, 0, err.to_string().into_bytes()),
                _ => (4, 0, err.to_string().into_bytes()),
            };
            out.push(kind);
            out.extend_from_slice(&code.to_le_bytes());
            let rlen = reason.len().min(usize::from(u16::MAX));
            out.extend_from_slice(&(rlen as u16).to_le_bytes());
            out.extend_from_slice(&reason[..rlen]);
        }
    }
    out
}

/// # Safety
/// `cfg` must point to `cfg_len` readable bytes and `out_ep` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_bind(cfg: *const u8, cfg_len: usize, out_ep: *mut u64) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_ep.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_ep pointer"));
        }
        let parsed = parse_bind(unsafe { raw_slice(cfg, cfg_len) }?)?;
        let obj = block_on(bind_endpoint(parsed))?;
        unsafe { *out_ep = insert(Object::Endpoint(obj)) };
        Ok(BAI_OK)
    })
}

/// # Safety
/// `out_id` must point to at least 32 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_peer_id(ep: u64, out_id: *mut u8, out_cap: usize) -> i32 {
    ffi(|| {
        if out_id.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_id pointer"));
        }
        let ep = get_ep(ep)?;
        if out_cap < 32 {
            return Err(fail(BAI_ERR_BUFFER, "buffer too small: need 32 bytes"));
        }
        unsafe { std::ptr::copy_nonoverlapping(ep.ep.id().as_bytes().as_slice().as_ptr(), out_id, 32) };
        Ok(BAI_OK)
    })
}

/// # Safety
/// `out` must point to `cap` writable bytes and `out_len` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_addr(
    ep: u64,
    fmt: u32,
    out: *mut u8,
    cap: usize,
    out_len: *mut u64,
) -> i32 {
    ffi(|| {
        let ep = get_ep(ep)?;
        let data: Vec<u8> = match fmt {
            0 | 1 => {
                let ticket = EndpointTicket::new(ep.net.address(&ep.ep)?).encode_bytes();
                if fmt == 0 {
                    ticket
                } else if ticket.len() < 2 {
                    return Err(fail(BAI_ERR, "empty endpoint ticket"));
                } else {
                    ticket[1..].to_vec()
                }
            }
            2 => {
                let sockets = ep.ep.bound_sockets();
                let Some(sock) = sockets.iter().find(|s| s.is_ipv4()).or_else(|| sockets.first()) else {
                    return Err(fail(BAI_ERR_ROUTE, "no bound socket"));
                };
                sock.port().to_le_bytes().to_vec()
            }
            _ => return Err(fail(BAI_ERR_INVALID, format!("unknown address format {fmt}"))),
        };
        unsafe { copy_out(out, cap, &data, out_len) }
    })
}

/// # Safety
/// `addr` and `alpns` must point to their given readable lengths; `out_conn` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_connect(
    ep: u64,
    addr: *const u8,
    addr_len: usize,
    alpns: *const u8,
    alpns_len: usize,
    timeout_ms: i64,
    out_conn: *mut u64,
) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_conn.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_conn pointer"));
        }
        let ep = get_ep(ep)?;
        let ticket = EndpointTicket::decode_bytes(unsafe { raw_slice(addr, addr_len) }?)
            .map_err(|e| fail(BAI_ERR_INVALID, format!("invalid endpoint ticket: {e}")))?;
        let mut target: EndpointAddr = ticket.into();
        if target.id == ep.ep.id() {
            return Err(fail(BAI_ERR_INVALID, "invalid home"));
        }
        target.addrs.retain(|a| ep.net.permitted(a));
        if target.addrs.is_empty() && !ep.net.mdns {
            return Err(fail(BAI_ERR_ROUTE, "no permitted route"));
        }
        let offered = parse_alpns(unsafe { raw_slice(alpns, alpns_len) }?)?;
        let primary = offered[0].clone();
        let additional = offered[1..].to_vec();
        block_on(async move {
            let opts = ConnectOptions::new().with_additional_alpns(additional);
            let expected = target.id;
            let attempt = async {
                let connecting = ep
                    .ep
                    .connect_with_opts(target, &primary, opts)
                    .await
                    .map_err(|e| map_opts_error(&e))?;
                connecting.await.map_err(|e| map_connecting_error(&e))
            };
            let conn = match wait(attempt, timeout_ms).await {
                Ok(Ok(conn)) => conn,
                Ok(Err(code)) => return Err(code),
                Err(Wait::Timeout) => return Err(fail(BAI_ERR_TIMEOUT, "connect timed out")),
                Err(Wait::Again) => return Err(fail(BAI_ERR_AGAIN, "connect would block")),
            };
            if conn.remote_id() != expected {
                conn.close(VarInt::from_u32(0), b"wrong home");
                return Err(fail(BAI_ERR, "wrong home"));
            }
            if !offered.iter().any(|a| a.as_slice() == conn.alpn()) {
                conn.close(VarInt::from_u32(0), b"wrong alpn");
                return Err(fail(BAI_ERR_ALPN, "alpn mismatch"));
            }
            unsafe { *out_conn = insert(Object::Conn(conn)) };
            Ok(BAI_OK)
        })
    })
}

/// # Safety
/// `out_conn` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_accept(ep: u64, timeout_ms: i64, out_conn: *mut u64) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_conn.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_conn pointer"));
        }
        let ep = get_ep(ep)?;
        block_on(async move {
            match wait(recv_conn(ep), timeout_ms).await {
                Ok(Some(conn)) => {
                    unsafe { *out_conn = insert(Object::Conn(conn)) };
                    Ok(BAI_OK)
                }
                Ok(None) => Err(fail(BAI_ERR_CLOSED, "endpoint closed")),
                Err(Wait::Timeout) => Err(fail(BAI_ERR_TIMEOUT, "accept timed out")),
                Err(Wait::Again) => Err(fail(BAI_ERR_AGAIN, "accept would block")),
            }
        })
    })
}

/// # Safety
/// `out` must point to `cap` writable bytes and `out_len` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_conn_info(
    conn: u64,
    out: *mut u8,
    cap: usize,
    out_len: *mut u64,
) -> i32 {
    ffi(|| {
        let conn = get_conn(conn)?;
        let data = conn_info_bytes(&conn);
        unsafe { copy_out(out, cap, &data, out_len) }
    })
}

/// # Safety
/// `out_stream` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_open_stream(
    conn: u64,
    mode: u32,
    priority: i32,
    timeout_ms: i64,
    out_stream: *mut u64,
) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_stream.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_stream pointer"));
        }
        if mode > 1 {
            return Err(fail(BAI_ERR_INVALID, format!("unknown stream mode {mode}")));
        }
        let conn = get_conn(conn)?;
        block_on(async move {
            let opened = wait(
                async {
                    if mode == 0 {
                        conn.open_bi().await.map(|(s, r)| (Some(s), Some(r)))
                    } else {
                        conn.open_uni().await.map(|s| (Some(s), None))
                    }
                },
                timeout_ms,
            )
            .await;
            let (send, recv) = match opened {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => return Err(fail_closed(&e)),
                Err(Wait::Timeout) => return Err(fail(BAI_ERR_TIMEOUT, "open_stream timed out")),
                Err(Wait::Again) => return Err(fail(BAI_ERR_AGAIN, "open_stream would block")),
            };
            if let Some(s) = &send {
                let _ = s.set_priority(priority);
            }
            let obj = StreamObj { send: Mutex::new(send), recv: Mutex::new(recv), finished: AtomicBool::new(false) };
            unsafe { *out_stream = insert(Object::Stream(Arc::new(obj))) };
            Ok(BAI_OK)
        })
    })
}

/// # Safety
/// `out_stream` and `out_is_uni` must be writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_accept_stream(
    conn: u64,
    mode: u32,
    timeout_ms: i64,
    out_stream: *mut u64,
    out_is_uni: *mut u32,
) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_stream.is_null() || out_is_uni.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null output pointer"));
        }
        if mode > 2 {
            return Err(fail(BAI_ERR_INVALID, format!("unknown accept_stream mode {mode}")));
        }
        let conn = get_conn(conn)?;
        block_on(async move {
            let accepted = wait(
                async {
                    match mode {
                        0 => conn.accept_bi().await.map(|(s, r)| (Some(s), Some(r), 0u32)),
                        1 => conn.accept_uni().await.map(|r| (None, Some(r), 1u32)),
                        _ => tokio::select! {
                            r = conn.accept_bi() => r.map(|(s, r)| (Some(s), Some(r), 0u32)),
                            r = conn.accept_uni() => r.map(|r| (None, Some(r), 1u32)),
                        },
                    }
                },
                timeout_ms,
            )
            .await;
            let (send, recv, is_uni) = match accepted {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => return Err(fail_closed(&e)),
                Err(Wait::Timeout) => return Err(fail(BAI_ERR_TIMEOUT, "accept_stream timed out")),
                Err(Wait::Again) => return Err(fail(BAI_ERR_AGAIN, "accept_stream would block")),
            };
            let obj = StreamObj { send: Mutex::new(send), recv: Mutex::new(recv), finished: AtomicBool::new(false) };
            unsafe { *out_stream = insert(Object::Stream(Arc::new(obj))) };
            unsafe { *out_is_uni = is_uni };
            Ok(BAI_OK)
        })
    })
}

/// # Safety
/// `buf` must point to `cap` writable bytes and `out_n` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_read(
    stream: u64,
    buf: *mut u8,
    cap: usize,
    timeout_ms: i64,
    out_n: *mut u64,
) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_n.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_n pointer"));
        }
        if cap == 0 {
            return Err(fail(BAI_ERR_INVALID, "read buffer is empty"));
        }
        let out = unsafe { raw_slice_mut(buf, cap) }?;
        let stream = get_stream(stream)?;
        let mut guard = stream.recv.lock().unwrap_or_else(|e| e.into_inner());
        let Some(recv) = guard.as_mut() else {
            return Err(fail(BAI_ERR_INVALID, "stream has no receive half"));
        };
        block_on(async move {
            match wait(recv.read(out), timeout_ms).await {
                Ok(Ok(None)) => {
                    unsafe { *out_n = 0 };
                    Ok(BAI_OK)
                }
                Ok(Ok(Some(n))) => {
                    unsafe { *out_n = n as u64 };
                    Ok(BAI_OK)
                }
                Ok(Err(ReadError::Reset(code))) => {
                    set_error(code.into_inner(), format!("stream reset by peer: {}", code.into_inner()));
                    Err(BAI_ERR_RESET)
                }
                Ok(Err(ReadError::ConnectionLost(e))) => {
                    set_error(close_code(&e), format!("connection lost: {e}"));
                    Err(BAI_ERR_CLOSED)
                }
                Ok(Err(ReadError::ClosedStream)) => Err(fail(BAI_ERR_CLOSED, "stream closed")),
                Ok(Err(ReadError::ZeroRttRejected)) => Err(fail(BAI_ERR_CLOSED, "0-RTT rejected")),
                Err(Wait::Timeout) => Err(fail(BAI_ERR_TIMEOUT, "read timed out")),
                Err(Wait::Again) => Err(fail(BAI_ERR_AGAIN, "read would block")),
            }
        })
    })
}

/// # Safety
/// `buf` must point to `len` readable bytes and `out_n` must be a writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_write(
    stream: u64,
    buf: *const u8,
    len: usize,
    timeout_ms: i64,
    out_n: *mut u64,
) -> i32 {
    ffi(|| {
        enter_runtime()?;
        if out_n.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null out_n pointer"));
        }
        let stream = get_stream(stream)?;
        if len == 0 {
            unsafe { *out_n = 0 };
            return Ok(BAI_OK);
        }
        let data = unsafe { raw_slice(buf, len) }?;
        let mut guard = stream.send.lock().unwrap_or_else(|e| e.into_inner());
        let Some(send) = guard.as_mut() else {
            return Err(fail(BAI_ERR_INVALID, "stream has no send half"));
        };
        block_on(async move {
            match wait(send.write(data), timeout_ms).await {
                Ok(Ok(n)) => {
                    unsafe { *out_n = n as u64 };
                    Ok(BAI_OK)
                }
                Ok(Err(WriteError::Stopped(code))) => {
                    set_error(code.into_inner(), format!("send stopped by peer: {}", code.into_inner()));
                    Err(BAI_ERR_RESET)
                }
                Ok(Err(WriteError::ConnectionLost(e))) => {
                    set_error(close_code(&e), format!("connection lost: {e}"));
                    Err(BAI_ERR_CLOSED)
                }
                Ok(Err(WriteError::ClosedStream)) => Err(fail(BAI_ERR_CLOSED, "stream closed")),
                Ok(Err(WriteError::ZeroRttRejected)) => Err(fail(BAI_ERR_CLOSED, "0-RTT rejected")),
                Err(Wait::Timeout) => Err(fail(BAI_ERR_TIMEOUT, "write timed out")),
                Err(Wait::Again) => Err(fail(BAI_ERR_AGAIN, "write would block")),
            }
        })
    })
}

/// # Safety
/// `reason` must point to `reason_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_close(
    handle: u64,
    kind: u32,
    code: u32,
    reason: *const u8,
    reason_len: usize,
) -> i32 {
    ffi(|| {
        let reason = unsafe { raw_slice(reason, reason_len) }?;
        let code_v = VarInt::from_u32(code);
        match kind {
            0 => {
                let stream = get_stream(handle)?;
                let mut guard = stream.send.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(send) = guard.as_mut()
                    && !stream.finished.swap(true, Ordering::AcqRel)
                {
                    let _ = send.finish();
                }
            }
            1 => {
                let stream = take_stream(handle)?;
                if let Some(send) = stream.send.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
                    && !stream.finished.load(Ordering::Acquire)
                {
                    let _ = send.reset(code_v);
                    stream.finished.store(true, Ordering::Release);
                }
                if let Some(recv) = stream.recv.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    let _ = recv.stop(code_v);
                }
            }
            2..=4 => {
                if kind == 4 {
                    take_conn(handle)?;
                } else {
                    let conn = if kind == 2 { take_conn(handle)? } else { get_conn(handle)? };
                    conn.close(code_v, reason);
                }
            }
            5 => {
                let stream = get_stream(handle)?;
                let mut guard = stream.recv.lock().unwrap_or_else(|e| e.into_inner());
                let Some(recv) = guard.as_mut() else {
                    return Err(fail(BAI_ERR_INVALID, "stream has no receive half"));
                };
                let _ = recv.stop(code_v);
            }
            6 => {
                let stream = get_stream(handle)?;
                let mut guard = stream.send.lock().unwrap_or_else(|e| e.into_inner());
                let Some(send) = guard.as_mut() else {
                    return Err(fail(BAI_ERR_INVALID, "stream has no send half"));
                };
                if !stream.finished.swap(true, Ordering::AcqRel) {
                    let _ = send.reset(code_v);
                }
            }
            7 => {
                take_stream(handle)?;
            }
            _ => return Err(fail(BAI_ERR_INVALID, format!("unknown close kind {kind}"))),
        }
        Ok(BAI_OK)
    })
}

/// # Safety
/// `ep` must be an endpoint handle previously returned by `ba_iroh_bind`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_shutdown(ep: u64) -> i32 {
    ffi(|| {
        enter_runtime()?;
        let Object::Endpoint(obj) = take(ep, |o| matches!(o, Object::Endpoint(_)))? else {
            return Err(fail(BAI_ERR_INVALID, "handle is not an endpoint"));
        };
        obj.closed.store(true, Ordering::Release);
        obj.notify.notify_waiters();
        if let Some(pump) = obj.pump.lock().unwrap_or_else(|e| e.into_inner()).take() {
            pump.abort();
        }
        block_on(async {
            let _ = tokio::time::timeout(Duration::from_secs(3), obj.ep.close()).await;
        });
        Ok(BAI_OK)
    })
}

/// # Safety
/// `out_code` and `out_len` must be writable pointers; `buf` must point to `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_iroh_last_error(
    out_code: *mut u64,
    buf: *mut u8,
    cap: usize,
    out_len: *mut u64,
) -> i32 {
    ffi(|| {
        if cap > 0 && buf.is_null() {
            return Err(fail(BAI_ERR_INVALID, "null output buffer"));
        }
        let (code, msg) = LAST_ERROR.with(|e| e.borrow().clone());
        if !out_code.is_null() {
            unsafe { *out_code = code };
        }
        if !out_len.is_null() {
            unsafe { *out_len = msg.len() as u64 };
        }
        let n = cap.min(msg.len());
        if n > 0 {
            unsafe { std::ptr::copy_nonoverlapping(msg.as_ptr(), buf, n) };
        }
        Ok(BAI_OK)
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(flags: u8, relay: &[u8], alpns: &[&[u8]], key: Option<[u8; 32]>) -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(b"BAI1");
        c.push(1);
        c.push(flags | if key.is_some() { 16 } else { 0 });
        c.extend_from_slice(&0u16.to_le_bytes());
        c.extend_from_slice(&(relay.len() as u16).to_le_bytes());
        c.extend_from_slice(relay);
        c.extend_from_slice(&(alpns.len() as u16).to_le_bytes());
        for a in alpns {
            c.extend_from_slice(&(a.len() as u16).to_le_bytes());
            c.extend_from_slice(a);
        }
        if let Some(k) = key {
            c.extend_from_slice(&k);
        }
        c
    }

    fn bind(flags: u8, alpns: &[&[u8]], key: Option<[u8; 32]>) -> u64 {
        let bytes = cfg(flags, b"", alpns, key);
        let mut ep = 0u64;
        assert_eq!(
            unsafe { ba_iroh_bind(bytes.as_ptr(), bytes.len(), &mut ep) },
            BAI_OK,
            "bind failed: {}",
            last_error()
        );
        ep
    }

    fn last_error() -> String {
        let (mut code, mut len) = (0u64, 0u64);
        assert_eq!(unsafe { ba_iroh_last_error(&mut code, std::ptr::null_mut(), 0, &mut len) }, BAI_OK);
        let mut buf = vec![0u8; len as usize];
        assert_eq!(
            unsafe { ba_iroh_last_error(&mut code, buf.as_mut_ptr(), buf.len(), &mut len) },
            BAI_OK
        );
        String::from_utf8_lossy(&buf).into_owned()
    }

    type ConnInfo = (Vec<u8>, u64, u8, Vec<u8>, Option<(u8, u64, Vec<u8>)>);

    fn info(conn: u64) -> ConnInfo {
        let mut len = 0u64;
        let mut buf = Vec::new();
        assert_eq!(
            unsafe { ba_iroh_conn_info(conn, buf.as_mut_ptr(), 0, &mut len) },
            BAI_ERR_BUFFER
        );
        buf.resize(len as usize, 0);
        assert_eq!(
            unsafe { ba_iroh_conn_info(conn, buf.as_mut_ptr(), buf.len(), &mut len) },
            BAI_OK
        );
        let b = &buf[..len as usize];
        let alpn_len = b[49] as usize;
        let alpn = b[50..50 + alpn_len].to_vec();
        let pos = 50 + alpn_len;
        let closure = if b[pos] == 1 {
            let code = u64::from_le_bytes(b[pos + 2..pos + 10].try_into().unwrap());
            let rlen = usize::from(u16::from_le_bytes([b[pos + 10], b[pos + 11]]));
            Some((b[pos + 1], code, b[pos + 12..pos + 12 + rlen].to_vec()))
        } else {
            None
        };
        let stable = u64::from_le_bytes(b[32..40].try_into().unwrap());
        (b[..32].to_vec(), stable, b[40], alpn, closure)
    }

    fn write_all(stream: u64, data: &[u8]) {
        let mut off = 0;
        while off < data.len() {
            let mut n = 0u64;
            let rc = unsafe { ba_iroh_write(stream, data[off..].as_ptr(), data.len() - off, 5000, &mut n) };
            assert_eq!(rc, BAI_OK, "write: {}", last_error());
            off += n as usize;
        }
    }

    fn read_to_eof(stream: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 64];
        loop {
            let mut n = 0u64;
            let rc = unsafe { ba_iroh_read(stream, buf.as_mut_ptr(), buf.len(), 5000, &mut n) };
            assert_eq!(rc, BAI_OK, "read: {}", last_error());
            if n == 0 {
                return out;
            }
            out.extend_from_slice(&buf[..n as usize]);
        }
    }

    #[test]
    fn loopback_lifecycle() {
        let mut ep = 0u64;
        let good = cfg(4, b"", &[b"a"], Some([1; 32]));
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(unsafe { ba_iroh_bind(bad.as_ptr(), bad.len(), &mut ep) }, BAI_ERR_INVALID);
        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(unsafe { ba_iroh_bind(trailing.as_ptr(), trailing.len(), &mut ep) }, BAI_ERR_INVALID);
        let lr = cfg(4 | 1, b"", &[b"a"], None);
        assert_eq!(unsafe { ba_iroh_bind(lr.as_ptr(), lr.len(), &mut ep) }, BAI_ERR_ROUTE);
        let ro = cfg(8, b"", &[b"a"], None);
        assert_eq!(unsafe { ba_iroh_bind(ro.as_ptr(), ro.len(), &mut ep) }, BAI_ERR_ROUTE);
        assert_eq!(unsafe { ba_iroh_bind(std::ptr::null(), 0, &mut ep) }, BAI_ERR_INVALID);

        let seed = [7u8; 32];
        let srv = bind(4, &[b"bai/test"], Some(seed));
        let cli = bind(4, &[], Some([9u8; 32]));
        let (mut sid, mut cid) = ([0u8; 32], [0u8; 32]);
        assert_eq!(unsafe { ba_iroh_peer_id(srv, sid.as_mut_ptr(), 32) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_peer_id(cli, cid.as_mut_ptr(), 32) }, BAI_OK);
        assert_eq!(&sid, SecretKey::from_bytes(&seed).public().as_bytes());
        assert_eq!(unsafe { ba_iroh_peer_id(srv, std::ptr::null_mut(), 32) }, BAI_ERR_INVALID);
        assert_eq!(unsafe { ba_iroh_peer_id(srv, sid.as_mut_ptr(), 16) }, BAI_ERR_BUFFER);

        let mut tlen = 0u64;
        assert_eq!(
            unsafe { ba_iroh_addr(srv, 0, std::ptr::null_mut(), 0, &mut tlen) },
            BAI_ERR_BUFFER
        );
        let mut ticket = vec![0u8; tlen as usize];
        assert_eq!(
            unsafe { ba_iroh_addr(srv, 0, ticket.as_mut_ptr(), ticket.len(), &mut tlen) },
            BAI_OK
        );
        assert_eq!(ticket[0], 0);
        let mut raw = vec![0u8; ticket.len()];
        let mut rlen = 0u64;
        assert_eq!(
            unsafe { ba_iroh_addr(srv, 1, raw.as_mut_ptr(), raw.len(), &mut rlen) },
            BAI_OK
        );
        assert_eq!(&ticket[1..], &raw[..rlen as usize]);
        let mut port = [0u8; 2];
        let mut plen = 0u64;
        assert_eq!(
            unsafe { ba_iroh_addr(srv, 2, port.as_mut_ptr(), 2, &mut plen) },
            BAI_OK
        );
        assert_eq!(plen, 2);
        assert_ne!(u16::from_le_bytes(port), 0);

        let acceptor = std::thread::spawn(move || {
            let mut conn = 0u64;
            let rc = unsafe { ba_iroh_accept(srv, 5000, &mut conn) };
            (rc, conn)
        });
        let mut alpns = Vec::new();
        alpns.extend_from_slice(&1u16.to_le_bytes());
        alpns.extend_from_slice(&(b"bai/test".len() as u16).to_le_bytes());
        alpns.extend_from_slice(b"bai/test");
        let mut cconn = 0u64;
        let rc = unsafe {
            ba_iroh_connect(cli, ticket.as_ptr(), ticket.len(), alpns.as_ptr(), alpns.len(), 5000, &mut cconn)
        };
        assert_eq!(rc, BAI_OK, "connect failed: {}", last_error());
        let (rc, sconn) = acceptor.join().unwrap();
        assert_eq!(rc, BAI_OK, "accept failed");

        let (remote, stable, mut kind, alpn, closed) = info(cconn);
        for _ in 0..100 {
            if kind != 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
            kind = info(cconn).2;
        }
        assert_eq!(remote, sid.to_vec());
        assert_ne!(stable, 0);
        assert_eq!(kind, 1);
        assert_eq!(alpn.as_slice(), &b"bai/test"[..]);
        assert!(closed.is_none());
        assert_eq!(info(sconn).0, cid.to_vec());

        let mut cs = 0u64;
        assert_eq!(unsafe { ba_iroh_open_stream(cconn, 0, 80, 5000, &mut cs) }, BAI_OK);
        // QUIC only exposes an opened stream to the peer's accept_stream after a frame is sent.
        write_all(cs, b"hello");
        let (mut ss, mut is_uni) = (0u64, 9u32);
        let rc = unsafe { ba_iroh_accept_stream(sconn, 0, 5000, &mut ss, &mut is_uni) };
        assert_eq!(rc, BAI_OK, "accept_stream: {}", last_error());
        assert_eq!(is_uni, 0);

        assert_eq!(unsafe { ba_iroh_close(cs, 0, 0, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(read_to_eof(ss), b"hello".to_vec());
        write_all(ss, b"ok");
        assert_eq!(unsafe { ba_iroh_close(ss, 0, 0, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(read_to_eof(cs), b"ok".to_vec());
        assert_eq!(unsafe { ba_iroh_close(cs, 7, 0, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_close(ss, 7, 0, std::ptr::null(), 0) }, BAI_OK);

        let (mut cs2, mut ss2, mut uni2) = (0u64, 0u64, 0u32);
        assert_eq!(unsafe { ba_iroh_open_stream(cconn, 0, 0, 5000, &mut cs2) }, BAI_OK);
        // The reset must reach the peer before QUIC makes the stream visible to accept_stream.
        assert_eq!(unsafe { ba_iroh_close(cs2, 1, 7, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(
            unsafe { ba_iroh_accept_stream(sconn, 0, 5000, &mut ss2, &mut uni2) },
            BAI_OK
        );
        let mut buf = [0u8; 8];
        let mut n = 0u64;
        assert_eq!(unsafe { ba_iroh_read(ss2, buf.as_mut_ptr(), 8, 5000, &mut n) }, BAI_ERR_RESET);
        let (mut err_code, mut err_len) = (0u64, 0u64);
        assert_eq!(
            unsafe { ba_iroh_last_error(&mut err_code, std::ptr::null_mut(), 0, &mut err_len) },
            BAI_OK
        );
        assert_eq!(err_code, 7);
        assert_eq!(unsafe { ba_iroh_close(ss2, 7, 0, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_read(ss2, buf.as_mut_ptr(), 8, 5000, &mut n) }, BAI_ERR_HANDLE);

        let reason = b"revoked";
        assert_eq!(unsafe { ba_iroh_close(cconn, 3, 2, reason.as_ptr(), reason.len()) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_close(cconn, 2, 2, reason.as_ptr(), reason.len()) }, BAI_OK);
        assert_eq!(
            unsafe { ba_iroh_conn_info(cconn, std::ptr::null_mut(), 0, &mut err_len) },
            BAI_ERR_HANDLE
        );
        let mut seen = None;
        for _ in 0..200 {
            if let Some(c) = info(sconn).4 {
                seen = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let (ck, cc, cr) = seen.expect("server missed close");
        assert_eq!((ck, cc, cr.as_slice()), (0, 2, &b"revoked"[..]));
        assert_eq!(unsafe { ba_iroh_close(sconn, 3, 0, std::ptr::null(), 0) }, BAI_OK);
        assert!(info(sconn).4.is_some());
        assert_eq!(unsafe { ba_iroh_close(sconn, 4, 0, std::ptr::null(), 0) }, BAI_OK);
        assert_eq!(
            unsafe { ba_iroh_conn_info(sconn, std::ptr::null_mut(), 0, &mut err_len) },
            BAI_ERR_HANDLE
        );

        assert_eq!(unsafe { ba_iroh_shutdown(srv) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_shutdown(cli) }, BAI_OK);
        assert_eq!(unsafe { ba_iroh_shutdown(srv) }, BAI_ERR_HANDLE);
        let mut last = 0u64;
        assert_eq!(unsafe { ba_iroh_accept(srv, 0, &mut last) }, BAI_ERR_HANDLE);
    }
}

