//! User-space bidirectional UDP latency and uplink bandwidth shaper for
//! deterministic high-RTT (350-420 ms) QUIC BDP and active-run heartbeat tests.

use anyhow::{Context, Result};
use std::{
    collections::{HashMap, VecDeque},
    io::ErrorKind,
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const UPSTREAM_SLOTS: usize = 4;

fn enlarge_udp_buffers(sock: &UdpSocket) {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = sock.as_raw_fd();
        for size in [4 << 20i32, 2 << 20, 1 << 20] {
            // SAFETY: fd is a valid open UDP socket and size is a stack c_int.
            unsafe {
                let r1 = libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_RCVBUF,
                    (&raw const size).cast(),
                    std::mem::size_of::<i32>() as libc::socklen_t,
                );
                let r2 = libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_SNDBUF,
                    (&raw const size).cast(),
                    std::mem::size_of::<i32>() as libc::socklen_t,
                );
                if r1 == 0 && r2 == 0 {
                    break;
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = sock;
}

struct QueuedPacket {
    deliver_at: Instant,
    slot: usize,
    client: SocketAddr,
    payload: Vec<u8>,
}

#[derive(Default)]
struct Faults {
    /// Drop rate in parts per thousand (0..=1000).
    loss_permille: AtomicU64,
    /// Maximum added one-way jitter in microseconds.
    jitter_us: AtomicU64,
    /// When true, drop 100% of packets in both directions (link cut).
    cut: AtomicBool,
    dropped: AtomicU64,
}

pub struct UdpDelayProxy {
    listen_addr: SocketAddr,
    upstream_ports: [u16; UPSTREAM_SLOTS],
    stop: Arc<AtomicBool>,
    faults: Arc<Faults>,
    packets_up: Arc<AtomicU64>,
    packets_down: Arc<AtomicU64>,
    bytes_up: Arc<AtomicU64>,
    bytes_down: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl UdpDelayProxy {
    pub fn start(
        target: SocketAddr,
        one_way_delay: Duration,
        uplink_bytes_per_sec: Option<u64>,
    ) -> Result<Self> {
        let front = UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)))
            .context("bind UDP delay proxy")?;
        enlarge_udp_buffers(&front);
        front
            .set_nonblocking(true)
            .context("configure nonblocking UDP proxy")?;
        let listen_addr = front.local_addr().context("read UDP proxy address")?;

        let mut pool = Vec::with_capacity(UPSTREAM_SLOTS);
        let mut upstream_ports = [0u16; UPSTREAM_SLOTS];
        for port_slot in &mut upstream_ports {
            let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
            let sock = UdpSocket::bind(bind_addr).context("bind upstream UDP proxy socket")?;
            enlarge_udp_buffers(&sock);
            sock.set_nonblocking(true)?;
            sock.connect(target)
                .context("connect upstream UDP proxy socket")?;
            *port_slot = sock.local_addr()?.port();
            pool.push(sock);
        }

        let stop = Arc::new(AtomicBool::new(false));
        let faults = Arc::new(Faults::default());
        let packets_up = Arc::new(AtomicU64::new(0));
        let packets_down = Arc::new(AtomicU64::new(0));
        let bytes_up = Arc::new(AtomicU64::new(0));
        let bytes_down = Arc::new(AtomicU64::new(0));

        let stop_bg = Arc::clone(&stop);
        let faults_bg = Arc::clone(&faults);
        let p_up = Arc::clone(&packets_up);
        let p_down = Arc::clone(&packets_down);
        let b_up = Arc::clone(&bytes_up);
        let b_down = Arc::clone(&bytes_down);

        let worker = thread::Builder::new()
            .name("ba-chaos-udp-rtt".into())
            .spawn(move || {
                run_loop(
                    front,
                    pool,
                    one_way_delay,
                    uplink_bytes_per_sec,
                    &stop_bg,
                    &faults_bg,
                    (&p_up, &p_down, &b_up, &b_down),
                );
            })
            .context("spawn UDP delay proxy thread")?;

        Ok(Self {
            listen_addr,
            upstream_ports,
            stop,
            faults,
            packets_up,
            packets_down,
            bytes_up,
            bytes_down,
            worker: Some(worker),
        })
    }

    pub fn set_loss_permille(&self, permille: u64) {
        self.faults
            .loss_permille
            .store(permille.min(1000), Ordering::Release);
    }

    pub fn set_jitter(&self, max_jitter: Duration) {
        let us = u64::try_from(max_jitter.as_micros()).unwrap_or(u64::MAX);
        self.faults.jitter_us.store(us, Ordering::Release);
    }

    pub fn set_cut(&self, cut: bool) {
        self.faults.cut.store(cut, Ordering::Release);
    }

    pub fn packets_dropped(&self) -> u64 {
        self.faults.dropped.load(Ordering::Acquire)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    pub fn upstream_ports(&self) -> [u16; UPSTREAM_SLOTS] {
        self.upstream_ports
    }

    pub fn packets_up(&self) -> u64 {
        self.packets_up.load(Ordering::Acquire)
    }

    pub fn packets_down(&self) -> u64 {
        self.packets_down.load(Ordering::Acquire)
    }

    pub fn bytes_up(&self) -> u64 {
        self.bytes_up.load(Ordering::Acquire)
    }

    pub fn bytes_down(&self) -> u64 {
        self.bytes_down.load(Ordering::Acquire)
    }
}

impl Drop for UdpDelayProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn next_rng(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn should_drop(faults: &Faults, rng: &mut u64) -> bool {
    if faults.cut.load(Ordering::Acquire) {
        faults.dropped.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let loss = faults.loss_permille.load(Ordering::Acquire);
    if loss > 0 && (next_rng(rng) % 1000) < loss {
        faults.dropped.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

fn sample_jitter(faults: &Faults, rng: &mut u64) -> Duration {
    let max_us = faults.jitter_us.load(Ordering::Acquire);
    if max_us == 0 {
        Duration::ZERO
    } else {
        Duration::from_micros(next_rng(rng) % (max_us + 1))
    }
}

fn run_loop(
    front: UdpSocket,
    pool: Vec<UdpSocket>,
    one_way_delay: Duration,
    uplink_bps: Option<u64>,
    stop: &AtomicBool,
    faults: &Faults,
    counters: (&AtomicU64, &AtomicU64, &AtomicU64, &AtomicU64),
) {
    let (packets_up, packets_down, bytes_up, bytes_down) = counters;
    let mut client_to_slot: HashMap<SocketAddr, usize> = HashMap::new();
    let mut slot_to_client: [Option<SocketAddr>; UPSTREAM_SLOTS] = [None; UPSTREAM_SLOTS];
    let mut next_slot = 0usize;
    let mut up_queue: VecDeque<QueuedPacket> = VecDeque::new();
    let mut down_queue: VecDeque<QueuedPacket> = VecDeque::new();
    let mut next_uplink_slot = Instant::now();
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut buf = [0u8; 65536];

    while !stop.load(Ordering::Acquire) {
        let mut did_work = false;
        let now = Instant::now();

        loop {
            match front.recv_from(&mut buf) {
                Ok((len, client)) => {
                    did_work = true;
                    let slot = match client_to_slot.entry(client) {
                        std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let chosen = next_slot % pool.len();
                            next_slot = next_slot.wrapping_add(1);
                            slot_to_client[chosen] = Some(client);
                            *e.insert(chosen)
                        }
                    };
                    slot_to_client[slot] = Some(client);
                    if should_drop(faults, &mut rng) {
                        continue;
                    }
                    let base_ready = Instant::now() + one_way_delay + sample_jitter(faults, &mut rng);
                    let deliver_at = if let Some(rate) = uplink_bps.filter(|&r| r > 0) {
                        let serial_ns = ((len as u128) * 1_000_000_000u128) / u128::from(rate);
                        let serial =
                            Duration::from_nanos(u64::try_from(serial_ns).unwrap_or(u64::MAX));
                        let start = if next_uplink_slot > base_ready {
                            next_uplink_slot
                        } else {
                            base_ready
                        };
                        next_uplink_slot = start + serial;
                        next_uplink_slot
                    } else {
                        base_ready
                    };
                    up_queue.push_back(QueuedPacket {
                        deliver_at,
                        slot,
                        client,
                        payload: buf[..len].to_vec(),
                    });
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }

        for (slot, sock) in pool.iter().enumerate() {
            loop {
                match sock.recv(&mut buf) {
                    Ok(len) => {
                        did_work = true;
                        if let Some(client) = slot_to_client[slot] {
                            if should_drop(faults, &mut rng) {
                                continue;
                            }
                            down_queue.push_back(QueuedPacket {
                                deliver_at: Instant::now()
                                    + one_way_delay
                                    + sample_jitter(faults, &mut rng),
                                slot,
                                client,
                                payload: buf[..len].to_vec(),
                            });
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }

        let dispatch_now = Instant::now();
        while let Some(front_pkt) = up_queue.front() {
            if front_pkt.deliver_at > dispatch_now {
                break;
            }
            let pkt = up_queue.pop_front().expect("checked front");
            if pool[pkt.slot].send(&pkt.payload).is_ok() {
                packets_up.fetch_add(1, Ordering::Release);
                bytes_up.fetch_add(pkt.payload.len() as u64, Ordering::Release);
                did_work = true;
            }
        }

        while let Some(front_pkt) = down_queue.front() {
            if front_pkt.deliver_at > dispatch_now {
                break;
            }
            let pkt = down_queue.pop_front().expect("checked front");
            if front.send_to(&pkt.payload, pkt.client).is_ok() {
                packets_down.fetch_add(1, Ordering::Release);
                bytes_down.fetch_add(pkt.payload.len() as u64, Ordering::Release);
                did_work = true;
            }
        }

        if !did_work {
            let mut sleep_for = Duration::from_micros(250);
            for next in [up_queue.front(), down_queue.front()].into_iter().flatten() {
                if let Some(rem) = next.deliver_at.checked_duration_since(now) {
                    sleep_for = sleep_for.min(rem);
                } else {
                    sleep_for = Duration::ZERO;
                }
            }
            if !sleep_for.is_zero() {
                thread::sleep(sleep_for);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn udp_delay_proxy_preserves_payloads_and_enforces_target_rtt() {
        let server =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let server_addr = server.local_addr().unwrap();

        let echo = thread::spawn(move || {
            let mut buf = [0u8; 2048];
            let (n, peer) = server.recv_from(&mut buf).unwrap();
            server.send_to(&buf[..n], peer).unwrap();
        });

        let proxy = UdpDelayProxy::start(server_addr, Duration::from_millis(185), None).unwrap();
        assert!(proxy.upstream_ports().iter().all(|&p| p != 0));
        let client =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();

        let start = Instant::now();
        client
            .send_to(b"ping-high-rtt", proxy.local_addr())
            .unwrap();
        let mut reply = [0u8; 64];
        let (n, _) = client.recv_from(&mut reply).unwrap();
        let rtt = start.elapsed();
        echo.join().unwrap();

        assert_eq!(&reply[..n], b"ping-high-rtt");
        assert!(
            rtt >= Duration::from_millis(350) && rtt <= Duration::from_millis(600),
            "unexpected simulated RTT {rtt:?}"
        );
        assert_eq!(proxy.packets_up(), 1);
        assert_eq!(proxy.packets_down(), 1);
        assert_eq!(proxy.bytes_up(), 13);
        assert_eq!(proxy.bytes_down(), 13);
    }
}
