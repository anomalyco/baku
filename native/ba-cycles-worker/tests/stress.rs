//! Linux RTX gate. Prewrite immutable descriptors so timings include the
//! transport, verification and sync, but exclude generating the test scene.
use super::{Live, fixture};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

const SAMPLES: [u32; 4] = [1, 4, 16, 64];
const N: u64 = 30;
const BURST: u64 = 20;
const LAST: u64 = 3 * N + BURST;

#[derive(Debug)]
struct Usage {
    rss_kib: u64,
    vram_mib: u64,
    fds: usize,
}

fn usage(pid: u32) -> Usage {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let vram_mib = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_once(','))
        .filter(|(id, _)| id.trim().parse() == Ok(pid))
        .map(|(_, memory)| memory.trim().parse::<u64>().unwrap())
        .sum();
    assert!(vram_mib > 0, "no GPU allocation for pid {pid}");
    let status = fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
    let rss_kib = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let fds = fs::read_dir(format!("/proc/{pid}/fd")).unwrap().count();
    Usage {
        rss_kib,
        vram_mib,
        fds,
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    assert_eq!(values.len(), N as usize);
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    (values[mid - 1] + values[mid]) / 2.
}

fn measure(results: &Path, inputs: &[PathBuf], width: u32, height: u32) {
    let mut live = Live::new("OPTIX");
    let send = |s: &mut Live, rev: u64| s.send(&inputs[rev as usize], rev, width, height, &SAMPLES);
    send(&mut live, 0);
    for spp in SAMPLES {
        let f = live.next();
        assert_eq!(f["samples_done"], spp);
        assert_eq!(f["blas_builds"], 1000);
        assert_eq!(f["vertex_bytes"], 3_432_000);
    }
    let mut report = String::new();
    for (phase, name) in ["orbit", "transform", "mesh"].into_iter().enumerate() {
        let mut first = Vec::new();
        let mut fourth = Vec::new();
        let start = Instant::now();
        for i in 1..=N {
            let rev = phase as u64 * N + i;
            let sent = Instant::now();
            send(&mut live, rev);
            for (spp, times) in [(1, &mut first), (4, &mut fourth)] {
                let f = live.next();
                times.push(sent.elapsed().as_secs_f64() * 1000.);
                assert_eq!(f["revision"], rev, "stale output: {f}");
                assert_eq!(f["samples_done"], spp);
                assert_eq!(f["denoised"], true);
                for (key, expected) in [
                    ("camera", u32::from(phase == 0)),
                    ("objects", u32::from(phase == 1)),
                    ("meshes", u32::from(phase == 2)),
                    ("shaders", 0),
                    ("tlas_refits", u32::from(phase == 1)),
                    ("tlas_builds", u32::from(phase == 2)),
                    ("blas_builds", u32::from(phase == 2)),
                    ("vertex_bytes", if phase == 2 { 3432 } else { 0 }),
                ] {
                    assert_eq!(f[key], expected, "{key}: {f}");
                }
            }
        }
        let fps = N as f64 / start.elapsed().as_secs_f64();
        report += &format!(
            "{width}x{height} {name} n={N} median 1/4 spp {:.3}/{:.3} ms; {:.2} revisions/s through 4 spp\n",
            median(first),
            median(fourth),
            fps
        );
    }
    // Establish an idle baseline with the same render size and both slots hot.
    for spp in [16, 64] {
        assert_eq!(live.next()["samples_done"], spp);
    }
    let before = usage(live.pid());
    let start = Instant::now();
    for i in 1..=BURST {
        let target = start + Duration::from_secs_f64((i - 1) as f64 / 30.);
        thread::sleep(target.saturating_duration_since(Instant::now()));
        send(&mut live, 3 * N + i);
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_millis(680),
        "missed 30Hz cadence: {elapsed:?}"
    );
    let mut previous = (3 * N, 64);
    let mut latest = Vec::new();
    let mut previews = 0;
    loop {
        let f = live.next();
        let rev = f["revision"].as_u64().unwrap();
        let spp = f["samples_done"].as_u64().unwrap();
        assert!((rev, spp) > previous && rev <= LAST, "out of order {f}");
        previous = (rev, spp);
        if rev < LAST {
            assert!(spp < 64, "superseded scene converged: {f}");
            previews += u32::from(spp == 1);
        } else {
            latest.push(spp as u32);
            if spp == 64 {
                break;
            }
        }
    }
    assert_eq!(latest, SAMPLES);
    let after = usage(live.pid());
    report += &format!(
        "{width}x{height} {BURST} edits/30Hz {elapsed:?}, {previews} superseded previews, latest={latest:?}; {before:?} -> {after:?}\n"
    );
    eprint!("{report}");
    fs::write(results.join(format!("stress-{width}x{height}.txt")), report).unwrap();
    assert_eq!(after.fds, before.fds);
    assert!(after.vram_mib <= before.vram_mib);
    assert!(after.rss_kib <= before.rss_kib + 16 * 1024);

    send(&mut live, LAST + 1);
    for spp in SAMPLES {
        let f = live.next();
        assert_eq!(f["revision"], LAST + 1);
        assert_eq!(f["samples_done"], spp);
        if matches!(spp, 1 | 64) {
            live.save(&f, &results.join(format!("{width}x{height}-{spp}.png")));
        }
    }
}

#[test]
fn full_rtx() {
    let Some(path) = env::var_os("BA_CCL_STRESS") else {
        return;
    };
    let results = PathBuf::from(path);
    fs::create_dir_all(&results).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let inputs = (0..=LAST + 1)
        .map(|rev| {
            let dir = temp.path().join(rev.to_string());
            fs::create_dir(&dir).unwrap();
            let orbit = rev.min(N) as f32 * 0.015 + rev.saturating_sub(3 * N) as f32 * 0.01;
            let shift = rev.saturating_sub(N).min(N) as f32 * 0.0125;
            let deformation = rev.saturating_sub(2 * N).min(N) as f32 * 0.01;
            fixture::stress(&dir, rev, orbit, shift, deformation);
            dir
        })
        .collect::<Vec<_>>();
    for (width, height) in [(1280, 720), (1200, 1200)] {
        measure(&results, &inputs, width, height);
    }
}
