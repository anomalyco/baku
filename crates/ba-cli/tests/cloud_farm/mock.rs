//! Single-origin HTTP/1.1 fixture. Only the vendor API is simulated. A committed
//! create actually boots ba; absence is distinct from killing a worker process.
use super::{
    process::{KEY, Node, Process},
    providers::{Api, Operation},
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default, Clone, Copy, Debug)]
pub struct Counts {
    pub requests: usize,
    pub quotes: usize,
    pub creates: usize,
    pub lists: usize,
    pub statuses: usize,
    pub deletes: usize,
    pub confirmed: usize,
    pub conflicts: usize,
    pub accepted: usize,
}

struct Machine {
    id: String,
    tag: String,
    gpu: String,
    token: String,
    process: Option<Process>,
    root: Node,
}

#[derive(Default)]
struct State {
    optix: bool,
    counts: Counts,
    machines: Vec<Machine>,
    lose_next: bool,
    create_status: Option<u16>,
    /// Map of GPU ID -> (HTTP code, refusal detail) for simulating stockouts.
    gpu_stockout: BTreeMap<String, (u16, String)>,
    /// Ordered history of GPU IDs attempted in POST create.
    attempted_gpus: Vec<String>,
    hidden: bool,
    missing_detail: bool,
    delayed_delete: bool,
    conflict: bool,
    failure: Option<String>,
}

pub struct Server {
    pub addr: SocketAddr,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Server {
    pub fn start(api: Api, port: u16) -> Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let state = Arc::new(Mutex::new(State::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let shared = state.clone();
        let done = stop.clone();
        let join = thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                let mut socket = match listener.accept() {
                    Ok((s, _)) => s,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => {
                        shared.lock().unwrap().failure = Some("mock accept failed".into());
                        break;
                    }
                };
                let result = request(&mut socket, api, addr)
                    .and_then(|op| shared.lock().unwrap().handle(api, op));
                let reply = match result {
                    Ok(Some(reply)) => reply,
                    Ok(None) => continue, // committed, lost HTTP response
                    Err(e) => {
                        shared
                            .lock()
                            .unwrap()
                            .failure
                            .get_or_insert_with(|| e.to_string());
                        (400, Value::Null)
                    }
                };
                let _ = respond(&mut socket, reply);
            }
        });
        Ok(Self {
            addr,
            state,
            stop,
            join: Some(join),
        })
    }

    fn state(&self) -> Result<MutexGuard<'_, State>> {
        let state = self.state.lock().unwrap();
        if let Some(e) = &state.failure {
            bail!("mock contract: {e}");
        }
        Ok(state)
    }

    pub fn counts(&self) -> Result<Counts> {
        Ok(self.state()?.counts)
    }

    pub fn use_optix(&self) -> Result<()> {
        self.state()?.optix = true;
        Ok(())
    }

    pub fn lose_response(&self) -> Result<()> {
        self.state()?.lose_next = true;
        Ok(())
    }

    pub fn create_status(&self, code: u16) -> Result<()> {
        self.state()?.create_status = Some(code);
        Ok(())
    }

    pub fn stockout_gpu(&self, gpu: &str, code: u16, detail: &str) -> Result<()> {
        self.state()?
            .gpu_stockout
            .insert(gpu.to_owned(), (code, detail.to_owned()));
        Ok(())
    }

    pub fn attempted_gpus(&self) -> Result<Vec<String>> {
        Ok(self.state()?.attempted_gpus.clone())
    }

    pub fn publish(&self) -> Result<()> {
        self.state()?.hidden = false;
        Ok(())
    }

    pub fn conflict(&self, on: bool) -> Result<()> {
        self.state()?.conflict = on;
        Ok(())
    }

    pub fn missing_detail(&self, on: bool) -> Result<()> {
        self.state()?.missing_detail = on;
        Ok(())
    }

    // Hide only from list until DELETE. Then return 404 from detail, but
    // continue to list the live instance while deletion is merely queued.
    pub fn delay_delete(&self) -> Result<()> {
        let mut s = self.state()?;
        s.hidden = true;
        s.delayed_delete = true;
        Ok(())
    }

    pub fn first_token(&self) -> Result<String> {
        Ok(self
            .state()?
            .machines
            .first()
            .context("missing instance")?
            .token
            .clone())
    }

    pub fn check_instances(&self, instances: &[Value]) -> Result<()> {
        let state = self.state()?;
        ensure!(
            instances.len()
                == state
                    .machines
                    .iter()
                    .filter(|m| m.process.is_some())
                    .count(),
            "unexpected active instance count"
        );
        for m in state.machines.iter().filter(|m| m.process.is_some()) {
            ensure!(
                instances
                    .iter()
                    .any(|row| row["id"] == m.id && row["tag"] == m.tag),
                "unmatched provider identity"
            );
        }
        Ok(())
    }

    pub fn interrupt_lease(&self) -> Result<bool> {
        for machine in &mut self.state()?.machines {
            if let Some(process) = &mut machine.process
                && machine.root.rendering()
            {
                process.kill()?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        // Dropping the table reaps any remaining owned workers before their
        // temporary state is removed, even on a failed assertion.
    }
}

impl State {
    fn handle(&mut self, api: Api, op: Operation) -> Result<Option<(u16, Value)>> {
        self.counts.requests += 1;
        let result = match op {
            Operation::Quote(gpu) => {
                self.counts.quotes += 1;
                api.quote_for(&gpu)
            }
            Operation::Create { tag, token, gpu } => {
                self.attempted_gpus.push(gpu.clone());
                if let Some((code, detail)) = self.gpu_stockout.get(&gpu).cloned() {
                    return Ok(Some((code, serde_json::json!({"error": detail}))));
                }
                if let Some(code) = self.create_status.take() {
                    return Ok(Some((code, serde_json::json!({"detail":token}))));
                }
                ensure!(self.machines.len() < 32, "mock instance limit reached");
                ensure!(
                    self.machines
                        .iter()
                        .all(|m| m.tag != tag && m.token != token),
                    "repeated create tag or shared invitation"
                );
                let id = api.id(self.machines.len() + 1);
                let mut root = Node::new()?;
                if self.optix {
                    root.use_optix()?;
                }
                let process = Some(root.worker(&token)?);
                let reply = api.created_gpu(&id, &tag, &gpu);
                self.machines.push(Machine {
                    id,
                    tag,
                    gpu,
                    token,
                    root,
                    process,
                });
                self.counts.creates += 1;
                if std::mem::take(&mut self.lose_next) {
                    self.hidden = true;
                    return Ok(None);
                }
                reply
            }
            Operation::List(tag) => {
                self.counts.lists += 1;
                let mut rows = Vec::new();
                if tag.is_none()
                    && let Some(m) = self.machines.first()
                {
                    // A different machine sharing the launch prefix is not ours.
                    rows.push(api.row(&api.id(999), &format!("{}0", m.tag)));
                }
                for m in &self.machines {
                    if !self.hidden
                        && m.process.is_some()
                        && tag.as_ref().is_none_or(|t| t == &m.tag)
                    {
                        rows.push(api.row_gpu(&m.id, &m.tag, &m.gpu));
                    }
                }
                api.list(rows)
            }
            Operation::Status(id) => {
                self.counts.statuses += 1;
                if self.missing_detail {
                    return Ok(Some((404, Value::Null)));
                }
                let machine = self
                    .machines
                    .iter()
                    .find(|m| m.id == id)
                    .context("status for foreign id")?;
                if machine.process.is_none() {
                    self.counts.confirmed += 1;
                    return Ok(Some((404, Value::Null)));
                }
                api.row_gpu(&id, &machine.tag, &machine.gpu)
            }
            Operation::Delete(id) => {
                let machine = self
                    .machines
                    .iter_mut()
                    .find(|m| m.id == id)
                    .context("delete for foreign id")?;
                if self.conflict {
                    self.counts.conflicts += 1;
                    return Ok(Some((409, json!({"detail":"still creating"}))));
                }
                if std::mem::take(&mut self.delayed_delete) {
                    self.hidden = false;
                    self.missing_detail = true;
                    self.counts.accepted += 1;
                    return Ok(Some((202, json!({"status":"queued"}))));
                }
                ensure!(machine.process.take().is_some(), "duplicate delete");
                self.counts.deletes += 1;
                return Ok(Some((204, Value::Null)));
            }
        };
        Ok(Some((200, result)))
    }
}

fn request(socket: &mut TcpStream, api: Api, addr: SocketAddr) -> Result<Operation> {
    let deadline = Instant::now() + Duration::from_secs(3);
    socket.set_nonblocking(false)?;
    socket.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut raw = [0u8; 32 << 10];
    let mut used = 0;
    let mut receive = |buf: &mut [u8]| -> Result<usize> {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .context("HTTP timeout")?;
        socket.set_read_timeout(Some(remaining))?;
        let n = socket.read(buf)?;
        ensure!(n != 0, "short HTTP request");
        Ok(n)
    };
    let end = loop {
        used += receive(&mut raw[used..])?;
        if let Some(i) = raw[..used].windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        ensure!(used < 16 << 10, "headers too long");
    };
    let (head, payload) = raw.split_at_mut(end);
    let text = std::str::from_utf8(head).context("bad HTTP headers")?;
    let mut lines = text.split("\r\n");
    let mut first = lines.next().context("no request line")?.split(' ');
    let method = first.next().context("no method")?;
    let path = first.next().context("no path")?;
    ensure!(
        first.next() == Some("HTTP/1.1") && first.next().is_none(),
        "bad request line"
    );
    let mut headers = BTreeMap::new();
    for line in lines.take_while(|l| !l.is_empty()) {
        let (name, value) = line.split_once(':').context("bad HTTP field")?;
        let name = name.to_ascii_lowercase();
        ensure!(
            matches!(
                name.as_str(),
                "host"
                    | "authorization"
                    | "x-api-key"
                    | "accept"
                    | "content-length"
                    | "content-type"
                    | "accept-encoding"
                    | "user-agent"
                    | "connection"
            ),
            "unexpected HTTP field"
        );
        let value = value.trim();
        ensure!(
            !value.contains("bkt1_")
                && (!value.contains(KEY) || matches!(name.as_str(), "authorization" | "x-api-key")),
            "secret in unexpected header"
        );
        ensure!(headers.insert(name, value).is_none(), "duplicate header");
    }
    ensure!(
        headers.get("host").copied() == Some(addr.to_string().as_str())
            && headers.get("accept") == Some(&"application/json"),
        "incorrect Host/Accept"
    );
    let bearer = format!("Bearer {KEY}");
    let auth = (
        headers.get("authorization").copied(),
        headers.get("x-api-key").copied(),
    );
    let expected = if api == Api::Shadeform {
        (None, Some(KEY))
    } else {
        (Some(bearer.as_str()), None)
    };
    ensure!(auth == expected, "incorrect provider authorization");
    ensure!(
        method != "POST" || headers.contains_key("content-length"),
        "POST missing Content-Length"
    );
    let length = headers
        .get("content-length")
        .copied()
        .unwrap_or("0")
        .parse::<usize>()?;
    let mut read = used - end;
    ensure!(read <= length && length <= payload.len(), "bad HTTP length");
    while read < length {
        read += receive(&mut payload[read..length])?;
    }
    let body = if length == 0 {
        ensure!(
            !headers.contains_key("content-type"),
            "unexpected content type"
        );
        None
    } else {
        ensure!(
            headers.get("content-type") == Some(&"application/json"),
            "expected JSON body"
        );
        ensure!(
            !String::from_utf8_lossy(&payload[..length]).contains(KEY),
            "credential in body"
        );
        Some(serde_json::from_slice(&payload[..length]).context("bad JSON")?)
    };
    api.operation(method, path, body)
}

fn respond(socket: &mut TcpStream, (status, value): (u16, Value)) -> io::Result<()> {
    let body = if status == 204 {
        Vec::new()
    } else {
        serde_json::to_vec(&value)?
    };
    write!(
        socket,
        "HTTP/1.1 {status} Mock\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    socket.write_all(&body)
}
