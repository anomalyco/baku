//! End-to-end Rust FFI verification of the raw `ba_farm_*` C ABI in `baku.h`:
//! - Null/alignment/invalid-handle safety & `ba_last_error()` diagnostics
//! - Raw BLAKE3 CAS `put`/`has`/`get` round-trip including 12.5 MiB multi-chunk payloads across QUIC mesh
//! - Local broker IPC attachment via `ba_farm_connect` (`watch.sock`/`control.sock` + `.cap`)
//! - Raw peer roster (`ba_farm_peers`) & kernel-waitable watch FD (`ba_farm_watch_fd` + `poll`)
//! - Multi-worker local farm sequence render (.blend & BSG1, PNG/EXR/RGBA8, C frame callback, cancel, zero leaked children)
//! - Cloud provider pod control (`ba_farm_cloud_scale`, `ba_farm_cloud_list_pods`, `ba_farm_cloud_terminate`)

use ba_ffi::*;
use std::{
    collections::HashMap,
    env,
    ffi::{CStr, CString, c_char, c_void},
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const FALLBACK_WORKER_RS: &str = r#"
use std::{env, fs, io::{BufRead, Write}, path::PathBuf, thread, time::Duration};

fn extract_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let rest = &line[line.find(&needle)? + needle.len()..];
    Some(rest[..rest.find('"')?].replace("\\\\", "\\"))
}

fn extract_u64(line: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let rest = line[line.find(&needle)? + needle.len()..].trim_start();
    let rest = rest.strip_prefix('[').unwrap_or(rest);
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut seq = 0u64;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() { continue; }
        let rev = extract_u64(&line, "revision").unwrap_or(1);
        let w = extract_u64(&line, "width").unwrap_or(64) as u32;
        let h = extract_u64(&line, "height").unwrap_or(64) as u32;
        let samples = extract_u64(&line, "progressive_samples").unwrap_or(1) as u32;
        let denoise_start = extract_u64(&line, "denoise_start_sample").unwrap_or(0);
        let denoised = line.contains("\"denoise\":true") && denoise_start > 0;
        let bsg = PathBuf::from(extract_str(&line, "bsg_path").expect("bsg_path"));
        let arena = PathBuf::from(extract_str(&line, "arena_path").expect("arena_path"));
        assert!(bsg.is_file() && arena.is_file());
        if samples >= 512 {
            thread::sleep(Duration::from_millis(250));
        }
        seq += 1;
        let slot_path = env::current_dir().unwrap().join(format!("slot-{seq}.bin"));
        let pixels = (w as usize) * (h as usize);
        let mut slot = Vec::with_capacity(64 + 20 * pixels);
        let mut hdr = [0u8; 64];
        hdr[..8].copy_from_slice(&seq.to_le_bytes());
        hdr[8..16].copy_from_slice(&rev.to_le_bytes());
        hdr[16..20].copy_from_slice(&samples.to_le_bytes());
        hdr[20..24].copy_from_slice(&w.to_le_bytes());
        hdr[24..28].copy_from_slice(&h.to_le_bytes());
        hdr[28..32].copy_from_slice(&u32::from(denoised).to_le_bytes());
        slot.extend_from_slice(&hdr);
        for y in 0..h {
            for x in 0..w {
                slot.extend_from_slice(&[
                    ((x * 7 + 19) & 0xff) as u8,
                    ((y * 11 + 23) & 0xff) as u8,
                    (((x ^ y) * 5 + 90) & 0xff) as u8,
                    255,
                ]);
            }
        }
        slot.resize(64 + 20 * pixels, 0);
        fs::write(&slot_path, &slot).unwrap();
        let escaped = slot_path.to_str().unwrap().replace('\\', "\\\\");
        writeln!(
            stdout,
            "{{\"revision\":{rev},\"width\":{w},\"height\":{h},\"samples_done\":{samples},\"denoised\":{denoised},\"frame_seq\":{seq},\"shm_path\":\"{escaped}\"}}"
        ).unwrap();
        stdout.flush().unwrap();
    }
}
"#;

fn find_real_or_fallback_worker(scratch: &Path, bsg_file: &Path, arena_file: &Path) -> CString {
    for key in ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"] {
        if let Some(val) = env::var_os(key) {
            let c = PathBuf::from(val);
            if c.is_file()
                && std::process::Command::new(&c)
                    .args([
                        "--scene",
                        bsg_file.to_str().unwrap(),
                        "--arena",
                        arena_file.to_str().unwrap(),
                        "--device",
                        "CPU",
                        "--validate",
                    ])
                    .output()
                    .is_ok_and(|o| o.status.success())
            {
                return CString::new(c.to_str().unwrap()).unwrap();
            }
        }
    }

    let src = scratch.join("fallback_worker.rs");
    let bin = scratch.join(format!("fallback-cycles-worker{}", env::consts::EXE_SUFFIX));
    fs::write(&src, FALLBACK_WORKER_RS).unwrap();
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let status = std::process::Command::new(rustc)
        .args(["--edition=2021", "-O"])
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("invoke rustc for fallback worker");
    assert!(status.success(), "rustc failed building fallback worker");
    CString::new(bin.to_str().unwrap()).unwrap()
}

fn last_err() -> String {
    unsafe { CStr::from_ptr(ba_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn pid_is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            // Check not a zombie on Linux.
            #[cfg(target_os = "linux")]
            if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
                && stat.contains(") Z ")
            {
                return false;
            }
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        const STILL_ACTIVE: u32 = 259;
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return false;
            }
            let mut code = 0u32;
            let ok = GetExitCodeProcess(h, &raw mut code);
            CloseHandle(h);
            ok != 0 && code == STILL_ACTIVE
        }
    }
}

fn default_home_cfg() -> BaFarmHomeConfig {
    BaFarmHomeConfig {
        runtime_dir: ptr::null(),
        bind_port: 0,
        loopback_only: 1,
        enable_relay: 0,
        enable_mdns: 0,
        local_worker: 0,
        reserved: 0,
        device: BA_FARM_DEVICE_CPU,
        cpu_threads: 0,
        cache_budget_bytes: 0,
        shared_cache_dir: ptr::null(),
        worker_binary: ptr::null(),
        cloud_providers: ptr::null(),
        cloud_provider_count: 0,
    }
}

fn default_worker_cfg(home: BaFarm) -> BaFarmWorkerConfig {
    BaFarmWorkerConfig {
        runtime_dir: ptr::null(),
        hostname: ptr::null(),
        invite_ticket: ptr::null(),
        home_farm: home,
        loopback_only: 1,
        enable_relay: 0,
        enable_mdns: 0,
        reserved: 0,
        device: BA_FARM_DEVICE_CPU,
        cpu_threads: 0,
        reserved2: 0,
        cache_budget_bytes: 0,
        shared_cache_dir: ptr::null(),
        worker_binary: ptr::null(),
    }
}

fn default_scene_desc() -> BaFarmSceneDesc {
    BaFarmSceneDesc {
        blend_path: ptr::null(),
        blend_data: ptr::null(),
        blend_len: 0,
        bsg_descriptor_path: ptr::null(),
        bsg_arena_path: ptr::null(),
        bsg_descriptor: ptr::null(),
        bsg_descriptor_len: 0,
        bsg_arena: ptr::null(),
        bsg_arena_len: 0,
        bsg_frames: ptr::null(),
        bsg_frame_count: 0,
        frames: ptr::null(),
        frame_count: 0,
        frame_start: 1,
        frame_end: 1,
        frame_step: 1,
        width: 64,
        height: 64,
        samples: 4,
        device: BA_FARM_DEVICE_CPU,
        calibration_mode: BA_FARM_CALIBRATION_DEFAULT,
        cloud_only: 0,
        force_cloud: 0,
        denoise: 0,
        output_format: BA_FARM_OUTPUT_PNG,
        chunk_size: 0,
        reserved: 0,
        output_dir: ptr::null(),
    }
}

#[test]
fn null_invalid_handle_and_error_contracts() {
    unsafe {
        assert_eq!(ba_bytes_free(ptr::null_mut()), BaStatus::InvalidArgument);
        assert!(!last_err().is_empty());

        let mut empty = BaBytes::default();
        assert_eq!(ba_bytes_free(&raw mut empty), BaStatus::Ok);
        assert_eq!(ba_bytes_free(&raw mut empty), BaStatus::Ok);

        let mut farm: BaFarm = 0;
        assert_eq!(
            ba_farm_start_home(ptr::null(), &raw mut farm),
            BaStatus::InvalidArgument
        );
        let hcfg = default_home_cfg();
        assert_eq!(
            ba_farm_start_home(&raw const hcfg, ptr::null_mut()),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            ba_farm_connect(
                c"/definitely/nonexistent/baku-farm-dir".as_ptr(),
                ptr::null(),
                &raw mut farm
            ),
            BaStatus::Io
        );

        assert_eq!(ba_farm_shutdown(999_999), BaStatus::InvalidHandle);
        assert_eq!(ba_farm_free(999_999), BaStatus::InvalidHandle);
        assert_eq!(ba_farm_watch_fd(999_999), -1);
        assert!(!last_err().is_empty());

        let mut ev = BaFarmWatchEvent::default();
        assert_eq!(
            ba_farm_watch_poll(999_999, 0, &raw mut ev),
            BaStatus::InvalidHandle
        );
        assert_eq!(ba_farm_watch_close(999_999), BaStatus::InvalidHandle);

        let hash = BaHash32::default();
        let mut present = 0u32;
        assert_eq!(
            ba_farm_cas_has(999_999, &raw const hash, &raw mut present),
            BaStatus::InvalidHandle
        );
    }
}

#[test]
fn cas_multi_megabyte_mesh_round_trip_and_broker_attach() {
    unsafe {
        let mut home: BaFarm = 0;
        let hcfg = default_home_cfg();
        assert_eq!(
            ba_farm_start_home(&raw const hcfg, &raw mut home),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        let mut info = BaFarmEndpointInfo::default();
        assert_eq!(
            ba_farm_endpoint_info(home, &raw mut info),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert!(!info.node_id_hex.is_null());
        assert_eq!(CStr::from_ptr(info.node_id_hex).to_bytes().len(), 64);
        assert!(info.bound_port > 0);
        assert!(!CStr::from_ptr(info.invite_ticket).to_bytes().is_empty());

        // Worker 1 joins via direct `home_farm` LAN pairing (`bakuwrk...`).
        let mut w1_cfg = default_worker_cfg(home);
        w1_cfg.hostname = c"mesh-lan-worker".as_ptr();
        let mut worker1: BaFarmWorker = 0;
        assert_eq!(
            ba_farm_start_worker(&raw const w1_cfg, &raw mut worker1),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        // Worker 2 joins via the single-use bootstrap `invite_ticket` (`bkt1_...`) from endpoint_info!
        let mut w2_cfg = default_worker_cfg(0);
        w2_cfg.invite_ticket = info.invite_ticket;
        w2_cfg.hostname = c"mesh-bootstrap-worker".as_ptr();
        let mut worker2: BaFarmWorker = 0;
        assert_eq!(
            ba_farm_start_worker(&raw const w2_cfg, &raw mut worker2),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        // Attach a separate client handle via `ba_farm_connect(runtime_dir, cap_path)`!
        let mut attached: BaFarm = 0;
        assert_eq!(
            ba_farm_connect(info.runtime_dir, info.cap_path, &raw mut attached),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        // 1. Empty 0-byte CAS blob.
        let mut empty_hash = BaHash32::default();
        assert_eq!(
            ba_farm_cas_put(home, ptr::null(), 0, &raw mut empty_hash),
            BaStatus::Ok
        );
        assert_eq!(empty_hash.bytes, *blake3::hash(&[]).as_bytes());
        let mut empty_out = BaBytes::default();
        assert_eq!(
            ba_farm_cas_get(worker1, &raw const empty_hash, &raw mut empty_out),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(empty_out.len, 0);
        assert_eq!(ba_bytes_free(&raw mut empty_out), BaStatus::Ok);

        // 2. 12.5 MiB (> 3 x 4 MiB chunks!) binary payload staged on Home, read on Worker1, Worker2, and Attached IPC client!
        let huge_len: usize = 12 * 1024 * 1024 + 524_307;
        let huge: Vec<u8> = (0..huge_len)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xff) as u8)
            .collect();
        let expected_blake3 = *blake3::hash(&huge).as_bytes();

        let mut huge_hash = BaHash32::default();
        let mut present = 99u32;
        assert_eq!(
            ba_farm_cas_has(
                home,
                &BaHash32 {
                    bytes: [0xabu8; 32]
                },
                &raw mut present
            ),
            BaStatus::Ok
        );
        assert_eq!(present, 0);

        assert_eq!(
            ba_farm_cas_put(home, huge.as_ptr(), huge.len(), &raw mut huge_hash),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(huge_hash.bytes, expected_blake3);

        for target in [home, worker1, worker2, attached] {
            let mut has = 0u32;
            assert_eq!(
                ba_farm_cas_has(target, &raw const huge_hash, &raw mut has),
                BaStatus::Ok,
                "{}",
                last_err()
            );
            assert_eq!(has, 1);

            let mut got = BaBytes::default();
            assert_eq!(
                ba_farm_cas_get(target, &raw const huge_hash, &raw mut got),
                BaStatus::Ok,
                "{}",
                last_err()
            );
            assert_eq!(got.len, huge.len());
            let got_slice = std::slice::from_raw_parts(got.data, got.len);
            assert_eq!(got_slice, huge.as_slice());
            assert_eq!(ba_bytes_free(&raw mut got), BaStatus::Ok);
        }

        // 3. 6 MiB payload staged on Worker 1 and pulled on Home over `baku/cas-raw/1`!
        let w_blob: Vec<u8> = (0usize..(6 * 1024 * 1024 + 111))
            .map(|i| ((i.wrapping_mul(41) ^ 0x5a) & 0xff) as u8)
            .collect();
        let mut w_hash = BaHash32::default();
        assert_eq!(
            ba_farm_cas_put(worker1, w_blob.as_ptr(), w_blob.len(), &raw mut w_hash),
            BaStatus::Ok
        );
        let mut home_got = BaBytes::default();
        assert_eq!(
            ba_farm_cas_get(home, &raw const w_hash, &raw mut home_got),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(
            std::slice::from_raw_parts(home_got.data, home_got.len),
            w_blob.as_slice()
        );
        assert_eq!(ba_bytes_free(&raw mut home_got), BaStatus::Ok);

        assert_eq!(ba_farm_endpoint_info_free(&raw mut info), BaStatus::Ok);
        assert_eq!(ba_farm_free(attached), BaStatus::Ok);
        assert_eq!(ba_farm_free(worker2), BaStatus::Ok);
        assert_eq!(ba_farm_free(worker1), BaStatus::Ok);
        assert_eq!(ba_farm_free(home), BaStatus::Ok);
    }
}

#[test]
fn peer_roster_and_kernel_waitable_watch_events() {
    unsafe {
        let mut home: BaFarm = 0;
        let hcfg = default_home_cfg();
        assert_eq!(
            ba_farm_start_home(&raw const hcfg, &raw mut home),
            BaStatus::Ok
        );

        let mut watch: BaFarmWatch = 0;
        assert_eq!(ba_farm_watch_open(home, &raw mut watch), BaStatus::Ok);
        let fd = ba_farm_watch_fd(watch);
        assert!(fd >= 0, "expected valid OS descriptor, got {fd}");

        // Non-blocking poll when idle returns BA_FARM_EVENT_NONE.
        let mut ev = BaFarmWatchEvent::default();
        assert_eq!(ba_farm_watch_poll(watch, 0, &raw mut ev), BaStatus::Ok);
        assert_eq!(ev.kind, BA_FARM_EVENT_NONE);

        #[cfg(unix)]
        {
            let mut pfd = libc::pollfd {
                fd: fd as libc::c_int,
                events: libc::POLLIN,
                revents: 0,
            };
            assert_eq!(libc::poll(&raw mut pfd, 1, 0), 0);
        }

        let mut wcfg = default_worker_cfg(home);
        wcfg.hostname = c"watch-peer-alpha".as_ptr();
        let mut worker: BaFarmWorker = 0;
        assert_eq!(
            ba_farm_start_worker(&raw const wcfg, &raw mut worker),
            BaStatus::Ok
        );

        // Wait on the real kernel FD via `poll(2)` on Unix!
        #[cfg(unix)]
        {
            let mut pfd = libc::pollfd {
                fd: fd as libc::c_int,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = libc::poll(&raw mut pfd, 1, 5000);
            assert!(ready > 0 && (pfd.revents & libc::POLLIN) != 0);
        }

        assert_eq!(ba_farm_watch_poll(watch, 5000, &raw mut ev), BaStatus::Ok);
        assert!(
            ev.kind == BA_FARM_EVENT_PEER_JOINED || ev.kind == BA_FARM_EVENT_PEER_STATE_CHANGED,
            "unexpected event kind {}",
            ev.kind
        );

        let mut winfo = BaFarmEndpointInfo::default();
        assert_eq!(ba_farm_endpoint_info(worker, &raw mut winfo), BaStatus::Ok);
        assert_eq!(ev.peer_id.bytes, winfo.node_id.bytes);
        assert_eq!(ba_farm_endpoint_info_free(&raw mut winfo), BaStatus::Ok);

        // Check `ba_farm_peers` roster!
        let mut peers: *mut BaFarmPeer = ptr::null_mut();
        let mut count: usize = 0;
        assert_eq!(
            ba_farm_peers(home, &raw mut peers, &raw mut count),
            BaStatus::Ok
        );
        assert_eq!(count, 2);
        let slice = std::slice::from_raw_parts(peers, count);
        assert_eq!(slice[0].role, BA_FARM_ROLE_HOME);
        assert_eq!(slice[1].role, BA_FARM_ROLE_LAN_WORKER);
        assert_eq!(
            CStr::from_ptr(slice[1].hostname).to_str().unwrap(),
            "watch-peer-alpha"
        );
        assert_ne!(slice[1].abi_tag.bytes, [0; 32]);
        assert_eq!(ba_farm_peers_free(peers, count), BaStatus::Ok);

        // Shut down worker and verify PEER_LEFT arrives on watch stream!
        assert_eq!(ba_farm_free(worker), BaStatus::Ok);
        let mut saw_left = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            assert_eq!(ba_farm_watch_poll(watch, 250, &raw mut ev), BaStatus::Ok);
            if ev.kind == BA_FARM_EVENT_PEER_LEFT {
                saw_left = true;
                break;
            }
        }
        assert!(
            saw_left,
            "expected BA_FARM_EVENT_PEER_LEFT on worker teardown"
        );

        assert_eq!(ba_farm_watch_close(watch), BaStatus::Ok);
        assert_eq!(ba_farm_watch_close(watch), BaStatus::InvalidHandle);
        assert_eq!(ba_farm_free(home), BaStatus::Ok);
    }
}

#[derive(Default)]
struct CallbackTracker {
    frames: Vec<i32>,
}

unsafe extern "C" fn record_frame_cb(event: *const BaFarmFrameEvent, user_data: *mut c_void) {
    let ev = unsafe { &*event };
    let tracker = unsafe { &*(user_data as *const Mutex<CallbackTracker>) };
    tracker.lock().unwrap().frames.push(ev.frame);
}

#[test]
fn multi_worker_sequence_render_formats_callbacks_cancel_and_zero_leaked_children() {
    let tmp = tempfile::tempdir().unwrap();

    // Author a 3D scene via `ba_scene_*` C ABI and export both `.blend` and `BSG1`.
    let blend_file = tmp.path().join("farm_seq.blend");
    let bsg_file = tmp.path().join("farm_seq.bsg");
    let arena_file = tmp.path().join("farm_seq.bin");
    let c_blend = CString::new(blend_file.to_str().unwrap()).unwrap();
    let c_bsg = CString::new(bsg_file.to_str().unwrap()).unwrap();
    let c_arena = CString::new(arena_file.to_str().unwrap()).unwrap();

    unsafe {
        let mut scene: u64 = 0;
        assert_eq!(ba_scene_new(&raw mut scene), BaStatus::Ok);
        let verts: [f32; 9] = [-0.9, -0.9, 0.0, 0.9, -0.9, 0.0, 0.0, 0.9, 0.0];
        let tris: [u32; 3] = [0, 1, 2];
        let mut mesh_id = 0u32;
        assert_eq!(
            ba_scene_add_mesh(
                scene,
                c"HeroTri".as_ptr(),
                verts.as_ptr(),
                3,
                tris.as_ptr(),
                1,
                &raw mut mesh_id
            ),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_save_blend(scene, c_blend.as_ptr()), BaStatus::Ok);
        assert_eq!(
            ba_scene_export_bsg1(scene, c_bsg.as_ptr(), c_arena.as_ptr(), 64, 64, 4),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_free(scene), BaStatus::Ok);
    }
    let worker_bin = find_real_or_fallback_worker(tmp.path(), &bsg_file, &arena_file);

    unsafe {
        let mut hcfg = default_home_cfg();
        hcfg.worker_binary = worker_bin.as_ptr();
        let mut home: BaFarm = 0;
        assert_eq!(
            ba_farm_start_home(&raw const hcfg, &raw mut home),
            BaStatus::Ok
        );

        // Start TWO workers in the local farm mesh!
        let mut w1_cfg = default_worker_cfg(home);
        w1_cfg.hostname = c"render-worker-1".as_ptr();
        w1_cfg.worker_binary = worker_bin.as_ptr();
        let mut worker1: BaFarmWorker = 0;
        assert_eq!(
            ba_farm_start_worker(&raw const w1_cfg, &raw mut worker1),
            BaStatus::Ok
        );

        let mut w2_cfg = default_worker_cfg(home);
        w2_cfg.hostname = c"render-worker-2".as_ptr();
        w2_cfg.worker_binary = worker_bin.as_ptr();
        let mut worker2: BaFarmWorker = 0;
        assert_eq!(
            ba_farm_start_worker(&raw const w2_cfg, &raw mut worker2),
            BaStatus::Ok
        );

        // Wait briefly for both workers to advertise Ready (`IDLE`) on Home.
        let ready_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut peers: *mut BaFarmPeer = ptr::null_mut();
            let mut count = 0usize;
            assert_eq!(
                ba_farm_peers(home, &raw mut peers, &raw mut count),
                BaStatus::Ok
            );
            let idle_workers = std::slice::from_raw_parts(peers, count)
                .iter()
                .filter(|p| p.role != BA_FARM_ROLE_HOME && p.state == BA_FARM_PEER_IDLE)
                .count();
            assert_eq!(ba_farm_peers_free(peers, count), BaStatus::Ok);
            if idle_workers == 2 || Instant::now() >= ready_deadline {
                assert_eq!(idle_workers, 2, "both farm workers should reach IDLE");
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        // 1. Multi-worker `.blend` sequence render with explicit non-contiguous frames `[1, 4, 7, 10]`!
        let out_dir_png = tmp.path().join("out_png");
        let c_out_png = CString::new(out_dir_png.to_str().unwrap()).unwrap();
        let explicit_frames: [i32; 4] = [1, 4, 7, 10];
        let mut desc = default_scene_desc();
        desc.blend_path = c_blend.as_ptr();
        desc.frames = explicit_frames.as_ptr();
        desc.frame_count = explicit_frames.len();
        desc.width = 64;
        desc.height = 64;
        desc.samples = 4;
        desc.output_format = BA_FARM_OUTPUT_PNG;
        desc.output_dir = c_out_png.as_ptr();

        let mut job_png: BaFarmJob = 0;
        assert_eq!(
            ba_farm_submit_scene(home, &raw const desc, &raw mut job_png),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        let tracker = Mutex::new(CallbackTracker::default());
        let mut st = BaFarmJobStatus::default();
        assert_eq!(
            ba_farm_job_wait(
                home,
                job_png,
                60_000,
                Some(record_frame_cb),
                (&raw const tracker).cast_mut().cast(),
                &raw mut st
            ),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(st.state, BA_FARM_JOB_COMPLETED);
        assert_eq!(st.total_frames, 4);
        assert_eq!(st.verified_frames, 4);
        assert_eq!(st.completed_frames, 4);
        assert_eq!(st.failed_frames, 0);

        let mut cb_frames = tracker.lock().unwrap().frames.clone();
        cb_frames.sort_unstable();
        assert_eq!(cb_frames, vec![1, 4, 7, 10]);

        for &f in &explicit_frames {
            let mut raw = BaBytes::default();
            assert_eq!(
                ba_farm_job_read_frame(home, job_png, f, &raw mut raw),
                BaStatus::Ok,
                "{}",
                last_err()
            );
            assert!(raw.len > 64);
            let slice = std::slice::from_raw_parts(raw.data, raw.len);
            let decoded = image::load_from_memory(slice)
                .expect("valid PNG")
                .to_rgba8();
            assert_eq!(decoded.dimensions(), (64, 64));
            assert_eq!(ba_bytes_free(&raw mut raw), BaStatus::Ok);
            assert!(out_dir_png.join(format!("frame_{f:04}.png")).is_file());
        }

        // 2. Raw in-memory `BSG1` sequence render in `BA_FARM_OUTPUT_EXR` and `BA_FARM_OUTPUT_RAW_RGBA8`!
        let bsg_bytes = fs::read(&bsg_file).unwrap();
        let arena_bytes = fs::read(&arena_file).unwrap();

        let mut exr_desc = default_scene_desc();
        exr_desc.bsg_descriptor = bsg_bytes.as_ptr();
        exr_desc.bsg_descriptor_len = bsg_bytes.len();
        exr_desc.bsg_arena = arena_bytes.as_ptr();
        exr_desc.bsg_arena_len = arena_bytes.len();
        exr_desc.frame_start = 1;
        exr_desc.frame_end = 2;
        exr_desc.frame_step = 1;
        exr_desc.width = 64;
        exr_desc.height = 64;
        exr_desc.samples = 4;
        exr_desc.output_format = BA_FARM_OUTPUT_EXR;

        let mut job_exr: BaFarmJob = 0;
        assert_eq!(
            ba_farm_submit_scene(home, &raw const exr_desc, &raw mut job_exr),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(
            ba_farm_job_wait(home, job_exr, 60_000, None, ptr::null_mut(), &raw mut st),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(st.state, BA_FARM_JOB_COMPLETED);
        assert_eq!(st.verified_frames, 2);
        let mut exr_buf = BaBytes::default();
        assert_eq!(
            ba_farm_job_read_frame(home, job_exr, 1, &raw mut exr_buf),
            BaStatus::Ok
        );
        let exr_slice = std::slice::from_raw_parts(exr_buf.data, exr_buf.len);
        assert_eq!(&exr_slice[..4], &0x0131_2f76u32.to_le_bytes());
        let exr_check_path = tmp.path().join("verified_frame.exr");
        fs::write(&exr_check_path, exr_slice).unwrap();
        let exr_img = exr::prelude::read_first_rgba_layer_from_file(
            &exr_check_path,
            |res, _| vec![vec![[0.0f32; 4]; res.width()]; res.height()],
            |buf, pos, (r, g, b, a): (f32, f32, f32, f32)| {
                buf[pos.y()][pos.x()] = [r, g, b, a];
            },
        )
        .expect("valid OpenEXR 2.0 frame");
        assert_eq!(exr_img.layer_data.size.0, 64);
        assert_eq!(exr_img.layer_data.size.1, 64);
        assert_eq!(ba_bytes_free(&raw mut exr_buf), BaStatus::Ok);

        let mut rgba_desc = exr_desc;
        rgba_desc.frame_end = 1;
        rgba_desc.output_format = BA_FARM_OUTPUT_RAW_RGBA8;
        let mut job_rgba: BaFarmJob = 0;
        assert_eq!(
            ba_farm_submit_scene(home, &raw const rgba_desc, &raw mut job_rgba),
            BaStatus::Ok
        );
        assert_eq!(
            ba_farm_job_wait(home, job_rgba, 60_000, None, ptr::null_mut(), &raw mut st),
            BaStatus::Ok
        );
        let mut rgba_buf = BaBytes::default();
        assert_eq!(
            ba_farm_job_read_frame(home, job_rgba, 1, &raw mut rgba_buf),
            BaStatus::Ok
        );
        assert_eq!(rgba_buf.len, 64 * 64 * 4);
        assert_eq!(ba_bytes_free(&raw mut rgba_buf), BaStatus::Ok);

        // Capture active child worker PIDs spawned by Worker1 & Worker2 before cancellation & teardown!
        let mut observed_pids = active_child_pids(worker1);
        observed_pids.extend(active_child_pids(worker2));
        assert!(
            !observed_pids.is_empty(),
            "workers should have spawned real child renderer processes"
        );

        // 3. Submit a heavy multi-frame job and cancel it mid-flight via `ba_farm_job_cancel`!
        let mut cancel_desc = exr_desc;
        cancel_desc.frame_start = 1;
        cancel_desc.frame_end = 48;
        cancel_desc.samples = 1024;
        cancel_desc.output_format = BA_FARM_OUTPUT_PNG;
        let mut job_cancel: BaFarmJob = 0;
        assert_eq!(
            ba_farm_submit_scene(home, &raw const cancel_desc, &raw mut job_cancel),
            BaStatus::Ok
        );
        thread::sleep(Duration::from_millis(40));
        observed_pids.extend(active_child_pids(worker1));
        observed_pids.extend(active_child_pids(worker2));

        assert_eq!(ba_farm_job_cancel(home, job_cancel), BaStatus::Ok);
        assert_eq!(
            ba_farm_job_wait(home, job_cancel, 5_000, None, ptr::null_mut(), &raw mut st),
            BaStatus::Ok
        );
        assert!(
            matches!(st.state, BA_FARM_JOB_CANCELLED | BA_FARM_JOB_COMPLETED),
            "unexpected post-cancel state {}",
            st.state
        );

        // Shut down and free all handles, then verify ZERO surviving child processes!
        assert_eq!(ba_farm_shutdown(worker2), BaStatus::Ok);
        assert_eq!(ba_farm_shutdown(worker1), BaStatus::Ok);
        assert_eq!(ba_farm_shutdown(home), BaStatus::Ok);

        assert!(active_child_pids(worker1).is_empty());
        assert!(active_child_pids(worker2).is_empty());
        assert!(active_child_pids(home).is_empty());

        assert_eq!(ba_farm_free(worker2), BaStatus::Ok);
        assert_eq!(ba_farm_free(worker1), BaStatus::Ok);
        assert_eq!(ba_farm_free(home), BaStatus::Ok);

        observed_pids.sort_unstable();
        observed_pids.dedup();
        for pid in observed_pids {
            assert!(
                !pid_is_alive(pid),
                "child renderer process PID {pid} survived farm teardown"
            );
        }
    }
}

#[test]
fn cloud_pod_control_scale_list_and_terminate() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let pods_db: Arc<Mutex<HashMap<String, serde_json::Value>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let seq = Arc::new(AtomicUsize::new(1));

    let stop_bg = stop_srv.clone();
    let db_bg = pods_db.clone();
    let seq_bg = seq.clone();
    let srv_thread = thread::spawn(move || {
        while !stop_bg.load(Ordering::SeqCst) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_bg.load(Ordering::SeqCst) {
                break;
            }
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            let (method, path) = (parts[0], parts[1]);
            let mut content_len = 0usize;
            let mut auth_ok = false;
            loop {
                let mut hdr = String::new();
                if reader.read_line(&mut hdr).is_err() || hdr.trim().is_empty() {
                    break;
                }
                let lower = hdr.to_ascii_lowercase();
                if let Some(rest) = lower.strip_prefix("content-length:") {
                    content_len = rest.trim().parse().unwrap_or(0);
                }
                if lower.starts_with("authorization: bearer test-cloud-secret") {
                    auth_ok = true;
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                let _ = reader.read_exact(&mut body);
            }

            let (code, resp_json) = if !auth_ok {
                (403, serde_json::json!({"error": "unauthorized"}))
            } else if method == "POST" && path == "/v2/pods" {
                let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let token = payload["env"]["BAKU_JOIN_TOKEN"].as_str().unwrap_or("");
                assert!(token.starts_with("bkt1_"), "expected signed bkt1_ invite");
                let n = seq_bg.fetch_add(1, Ordering::Relaxed);
                let id = format!("pod_mock_{n:04}");
                let dc = payload["dataCenterIds"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                    .unwrap_or("US-TX-3");
                let pod = serde_json::json!({
                    "id": id,
                    "name": payload["name"],
                    "status": "RUNNING",
                    "image": payload["image"],
                    "gpu": payload["gpu"],
                    "cloud": "SECURE",
                    "dataCenterId": dc,
                    "networkVolumeId": payload["networkVolumeId"],
                    "cost": 1.75
                });
                db_bg.lock().unwrap().insert(id, pod.clone());
                (200, pod)
            } else if method == "GET" && path == "/v2/pods" {
                let rows: Vec<_> = db_bg.lock().unwrap().values().cloned().collect();
                (200, serde_json::json!({ "pods": rows }))
            } else if method == "DELETE" && path.starts_with("/v2/pods/") {
                let id = path.trim_start_matches("/v2/pods/");
                db_bg.lock().unwrap().remove(id);
                (200, serde_json::json!({ "deleted": id }))
            } else {
                (404, serde_json::json!({ "error": "not found" }))
            };

            let encoded = serde_json::to_vec(&resp_json).unwrap();
            let header = format!(
                "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                encoded.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&encoded);
            let _ = stream.flush();
        }
    });

    let origin = CString::new(format!("http://127.0.0.1:{port}")).unwrap();
    unsafe {
        let prov = BaFarmCloudProviderConfig {
            name: c"runpod".as_ptr(),
            kind: c"runpod".as_ptr(),
            api_origin: origin.as_ptr(),
            api_key: c"test-cloud-secret".as_ptr(),
            api_key_env: ptr::null(),
            worker_image: c"ghcr.io/anomalyco/baku-worker:dev".as_ptr(),
            network_volume_id: c"vol_default_01".as_ptr(),
            volume_mount_path: c"/runpod-volume".as_ptr(),
            budget_cap_micro_usd: 50_000_000,
        };
        let mut hcfg = default_home_cfg();
        hcfg.cloud_providers = &raw const prov;
        hcfg.cloud_provider_count = 1;

        let mut home: BaFarm = 0;
        assert_eq!(
            ba_farm_start_home(&raw const hcfg, &raw mut home),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        let regions: [*const c_char; 2] = [c"EU-RO-1".as_ptr(), c"EU-NL-1".as_ptr()];
        let scale = BaFarmCloudScaleDesc {
            provider: c"runpod".as_ptr(),
            gpu_sku: c"NVIDIA B200 SXM 192GB".as_ptr(),
            count: 3,
            gpus_per_pod: 2,
            regions: regions.as_ptr(),
            region_count: regions.len(),
            network_volume_id: c"vol_eu_cas_77".as_ptr(),
            volume_mount_path: c"/runpod-volume".as_ptr(),
            worker_image: ptr::null(),
            disk_gb: 80,
            max_lifetime_s: 1800,
            budget_cap_micro_usd: 20_000_000,
        };
        assert_eq!(
            ba_farm_cloud_scale(home, &raw const scale),
            BaStatus::Ok,
            "{}",
            last_err()
        );

        let mut pods: *mut BaFarmCloudPod = ptr::null_mut();
        let mut count = 0usize;
        assert_eq!(
            ba_farm_cloud_list_pods(home, c"runpod".as_ptr(), &raw mut pods, &raw mut count),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(count, 3);
        let slice = std::slice::from_raw_parts(pods, count);
        let first_id = CString::new(CStr::from_ptr(slice[0].pod_id).to_str().unwrap()).unwrap();
        for item in slice {
            assert_eq!(
                CStr::from_ptr(item.gpu_sku).to_str().unwrap(),
                "NVIDIA B200 SXM 192GB"
            );
            assert_eq!(CStr::from_ptr(item.region).to_str().unwrap(), "EU-RO-1");
            assert_eq!(
                CStr::from_ptr(item.network_volume_id).to_str().unwrap(),
                "vol_eu_cas_77"
            );
            assert_eq!(item.gpu_count, 2);
            assert_eq!(item.rate_micro_usd_hr, 1_750_000);
        }
        assert_eq!(ba_farm_cloud_pods_free(pods, count), BaStatus::Ok);

        // Terminate 1 pod by explicit ID.
        assert_eq!(
            ba_farm_cloud_terminate(home, c"runpod".as_ptr(), first_id.as_ptr()),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(
            ba_farm_cloud_list_pods(home, c"runpod".as_ptr(), &raw mut pods, &raw mut count),
            BaStatus::Ok
        );
        assert_eq!(count, 2);
        assert_eq!(ba_farm_cloud_pods_free(pods, count), BaStatus::Ok);

        // Terminate all remaining pods by passing NULL pod_id!
        assert_eq!(
            ba_farm_cloud_terminate(home, c"runpod".as_ptr(), ptr::null()),
            BaStatus::Ok,
            "{}",
            last_err()
        );
        assert_eq!(
            ba_farm_cloud_list_pods(home, c"runpod".as_ptr(), &raw mut pods, &raw mut count),
            BaStatus::Ok
        );
        assert_eq!(count, 0);
        assert!(pods.is_null());
        assert_eq!(ba_farm_cloud_pods_free(pods, count), BaStatus::Ok);

        assert_eq!(ba_farm_free(home), BaStatus::Ok);
    }

    stop_srv.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(("127.0.0.1", port));
    let _ = srv_thread.join();
}
