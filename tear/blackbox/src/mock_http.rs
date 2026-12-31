//! Loopback `127.0.0.1` HTTP/1.1 stand-in server for testing external HTTP
//! boundaries (cloud provider APIs, URL extension downloads, offline updates)
//! with zero real network calls and zero busy-wait leaks.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// One parsed incoming HTTP/1.1 request.
#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: String,
    pub target: String,
    pub path: String,
    pub query: String,
    /// Lowercased header names mapped to their trimmed values.
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Parse `body` as JSON, if valid.
    pub fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).context("request body is not valid JSON")
    }

    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }
}

/// An HTTP/1.1 response sent by [`MockHttpServer`].
#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    #[must_use]
    pub fn json(status: u16, value: &Value) -> Self {
        Self {
            status,
            reason: reason_phrase(status).to_owned(),
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: serde_json::to_vec(value).unwrap_or_default(),
        }
    }

    #[must_use]
    pub fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status,
            reason: reason_phrase(status).to_owned(),
            headers: vec![("Content-Type".into(), content_type.into())],
            body,
        }
    }

    #[must_use]
    pub fn empty(status: u16) -> Self {
        Self {
            status,
            reason: reason_phrase(status).to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    fn write_to(&self, stream: &mut TcpStream) -> std::io::Result<()> {
        write!(
            stream,
            "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.reason,
            self.body.len()
        )?;
        for (k, v) in &self.headers {
            write!(stream, "{k}: {v}\r\n")?;
        }
        stream.write_all(b"\r\n")?;
        stream.write_all(&self.body)?;
        stream.flush()
    }
}

/// What the mock server does for a received request.
#[derive(Clone, Debug)]
pub enum HttpAction {
    Reply(HttpResponse),
    /// Close the TCP socket without writing a response (simulates a committed
    /// mutation whose HTTP reply was lost in flight).
    DropConnection,
    /// Write raw bytes verbatim (for malformed-HTTP / partial-response tests).
    Raw(Vec<u8>),
    /// Wait `Duration`, then reply.
    Delay(Duration, HttpResponse),
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        302 => "Found",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

fn read_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            bail!("HTTP request headers exceeded 64 KiB");
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            bail!("EOF mid HTTP request header");
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head = std::str::from_utf8(&buf[..header_end]).context("non-UTF-8 HTTP header")?;
    let mut lines = head.split("\r\n");
    let req_line = lines.next().context("empty HTTP request line")?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().context("missing HTTP method")?.to_owned();
    let target = parts.next().context("missing HTTP target")?.to_owned();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_owned(), q.to_owned()),
        None => (target.clone(), String::new()),
    };
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    if let Some(cl) = headers.get("content-length") {
        let need: usize = cl.parse().context("invalid Content-Length")?;
        if need > 16 * 1024 * 1024 {
            bail!("HTTP request body too large: {need}");
        }
        while body.len() < need {
            let n = stream.read(&mut chunk)?;
            if n == 0 {
                bail!("EOF mid HTTP request body ({}/{need})", body.len());
            }
            body.extend_from_slice(&chunk[..n]);
        }
        body.truncate(need);
    } else if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        body = read_chunked(stream, body)?;
    }

    Ok(Some(HttpRequest {
        method,
        target,
        path,
        query,
        headers,
        body,
    }))
}

fn read_chunked(stream: &mut TcpStream, mut buf: Vec<u8>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut pos = 0usize;
    loop {
        let line_end = loop {
            if let Some(rel) = buf[pos..].windows(2).position(|w| w == b"\r\n") {
                break pos + rel;
            }
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                bail!("EOF in chunked header");
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let size_str = std::str::from_utf8(&buf[pos..line_end])?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16).context("invalid chunk size")?;
        pos = line_end + 2;
        if size == 0 {
            break;
        }
        while buf.len() < pos + size + 2 {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                bail!("EOF in chunked body");
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&buf[pos..pos + size]);
        pos += size + 2;
    }
    Ok(out)
}

/// Reusable loopback HTTP/1.1 mock server.
pub struct MockHttpServer {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<HttpRequest>>>,
    join: Option<JoinHandle<()>>,
}

impl MockHttpServer {
    /// Bind `127.0.0.1:0` and handle each request sequentially with `handler`.
    pub fn start<F>(handler: F) -> Result<Self>
    where
        F: Fn(&HttpRequest) -> HttpAction + Send + Sync + 'static,
    {
        Self::start_on(0, handler)
    }

    /// Bind `127.0.0.1:<port>` (0 picks an ephemeral port).
    pub fn start_on<F>(port: u16, handler: F) -> Result<Self>
    where
        F: Fn(&HttpRequest) -> HttpAction + Send + Sync + 'static,
    {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
            .context("bind loopback mock HTTP server")?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);

        let stop_c = Arc::clone(&stop);
        let log_c = Arc::clone(&log);
        let join = thread::spawn(move || {
            for incoming in listener.incoming() {
                if stop_c.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = incoming else {
                    continue;
                };
                let Ok(Some(req)) = read_request(&mut stream) else {
                    continue;
                };
                if let Ok(mut g) = log_c.lock() {
                    g.push(req.clone());
                }
                match handler(&req) {
                    HttpAction::Reply(resp) => {
                        let _ = resp.write_to(&mut stream);
                    }
                    HttpAction::DropConnection => {
                        drop(stream);
                    }
                    HttpAction::Raw(bytes) => {
                        let _ = stream.write_all(&bytes);
                        let _ = stream.flush();
                    }
                    HttpAction::Delay(dur, resp) => {
                        thread::sleep(dur);
                        let _ = resp.write_to(&mut stream);
                    }
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            log,
            join: Some(join),
        })
    }

    /// `http://127.0.0.1:<port>`.
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// `127.0.0.1:<port>` (exact format required by `BAKU_FARM_MOCK_HTTP`).
    #[must_use]
    pub fn host_port(&self) -> String {
        self.addr.to_string()
    }

    /// Snapshot of all recorded requests in arrival order.
    #[must_use]
    pub fn requests(&self) -> Vec<HttpRequest> {
        self.log.lock().map_or_else(|_| Vec::new(), |g| g.clone())
    }

    /// Number of requests received so far.
    #[must_use]
    pub fn request_count(&self) -> usize {
        self.log.lock().map_or(0, |g| g.len())
    }

    /// Clear the recorded request log.
    pub fn clear_requests(&self) {
        if let Ok(mut g) = self.log.lock() {
            g.clear();
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Unblock `listener.incoming()` immediately without polling.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
