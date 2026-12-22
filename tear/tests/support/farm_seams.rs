//! Shared fault boundaries for P-FARM-10..14 and M-FARM-5.
#[path = "farm_fixture.rs"]
pub mod farm_fixture;
pub use farm_fixture::address;

use ba_farm::{
    Device,
    broker::{Cohort, Event, RunHandle},
    home::testing::{Driver, Envelope, Participant},
    leases::Lease,
    trust::{Role, Trust},
};
use ba_imaging::{PngChannels, encode_png_rgba8};
use ba_supervisor::{OwnedDir, farm::publication::publish, liveness::remove_unowned_dir};
use farm_fixture::{COHORT, GENERATION, broker, peer, sequence};
use std::{
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn png(tag: u8, frame: u8) -> Vec<u8> {
    encode_png_rgba8(8, 8, &[tag, frame, 0, 255].repeat(64), PngChannels::Rgba).unwrap()
}

type Files = Vec<(PathBuf, PathBuf)>;

fn files(root: &Path, n: usize) -> Files {
    (0..n)
        .map(|i| {
            (
                root.join(format!("src-{i}.png")),
                root.join(format!("frame_{i:04}.png")),
            )
        })
        .collect()
}

// Exit without unwinding: dropping TempPath/TempDir would hide leaks. The first n
// callbacks are inside staging (areas durable); the next n follow full intent persist.
#[test]
fn crash_writer() {
    let Some(root) = std::env::var_os("TEAR_PUBLISH_CHILD") else {
        return;
    };
    let root = PathBuf::from(root);
    let (n, stop): (usize, usize) =
        serde_json::from_str(&std::env::var("TEAR_PUBLISH_STOP").unwrap()).unwrap();
    let job = OwnedDir::create(&root.join("job")).unwrap();
    fs::write(job.path().join("partial"), b"unfinished").unwrap();
    let calls = Cell::new(0);
    publish(&root, &files(&root, n), || {
        if calls.get() == stop {
            std::process::exit(42)
        }
        calls.set(calls.get() + 1);
        false
    })
    .unwrap();
    panic!("missed publication fault {stop}");
}

pub struct Take {
    root: PathBuf,
    files: Files,
    expected: Vec<Option<Vec<u8>>>,
}

impl Take {
    // No callback separates the last rename from commit and cleanup.
    // Complete that rename in the child's actual journal, optionally
    // recording the commit marker, to replay both sides of that boundary.
    pub fn last_rename(&mut self, commit: Option<u8>) {
        let path = self.root.join("farm/finish.journal");
        let data = fs::read(&path).unwrap();
        let (payload, checksum) = data.split_at(data.len() - 32);
        assert_eq!(blake3::hash(payload).as_bytes(), checksum);
        let mut journal: serde_json::Value = serde_json::from_slice(payload).unwrap();
        let last = &journal["files"][self.files.len() - 1];
        let staged = Path::new(last["staged"].as_str().unwrap());
        ba_protocol::platform::replace_file(staged, &self.files.last().unwrap().1).unwrap();
        if let Some(tag) = commit {
            journal["committed"] = true.into();
            let mut bytes = serde_json::to_vec(&journal).unwrap();
            bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
            fs::write(path, bytes).unwrap();
            self.expect(tag);
        }
    }

    pub fn cancel(&self, stop: usize) {
        let calls = Cell::new(0);
        let err = publish(&self.root, &self.files, || {
            let i = calls.get();
            calls.set(i + 1);
            i == stop
        })
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
        // An early return during staging leaves an areas-only journal.
        publish(&self.root, &[], || false).unwrap();
        self.check();
    }

    pub fn new(root: &Path, previous: &[Option<u8>]) -> Self {
        let files = files(root, previous.len());
        let expected = previous
            .iter()
            .enumerate()
            .map(|(i, old)| {
                old.map(|tag| {
                    let bytes = png(tag, i as u8);
                    fs::write(&files[i].1, &bytes).unwrap();
                    bytes
                })
            })
            .collect();
        Self {
            root: root.to_owned(),
            files,
            expected,
        }
    }

    pub fn stage(&self, tag: u8) {
        for (i, (src, _)) in self.files.iter().enumerate() {
            fs::write(src, png(tag, i as u8)).unwrap();
        }
    }

    pub fn crash(&self, stop: usize) {
        let n = self.files.len();
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "seams::crash_writer"])
            .env("TEAR_PUBLISH_CHILD", &self.root)
            .env("TEAR_PUBLISH_STOP", format!("[{n},{stop}]"))
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(42), "{result:?}");
        assert!(self.root.join("farm/finish.journal").is_file());
        // Prove a mid-rename crash actually exposed the intended prefix.
        for (i, (src, dest)) in self.files.iter().enumerate() {
            if i < stop.saturating_sub(n) {
                assert_eq!(fs::read(dest).unwrap(), fs::read(src).unwrap());
            } else {
                self.check_frame(i);
            }
        }
    }

    pub fn recover(&self) {
        // An empty transaction invokes the production replay before doing any new work.
        publish(&self.root, &[], || false).unwrap();
        let job = self.root.join("job");
        assert!(job.join("partial").is_file());
        assert!(remove_unowned_dir(&job));
        assert!(!job.exists());
        self.check();
    }

    pub fn commit(&mut self, tag: u8) {
        self.stage(tag);
        publish(&self.root, &self.files, || false).unwrap();
        self.expect(tag);
        self.check();
    }

    fn expect(&mut self, tag: u8) {
        self.expected = (0..self.files.len())
            .map(|i| Some(png(tag, i as u8)))
            .collect();
    }

    fn check_frame(&self, i: usize) {
        let path = &self.files[i].1;
        match &self.expected[i] {
            Some(bytes) => assert_eq!(fs::read(path).unwrap(), *bytes),
            None => assert!(!path.try_exists().unwrap()),
        }
    }

    pub fn check(&self) {
        for i in 0..self.files.len() {
            self.check_frame(i);
        }
        assert!(!self.root.join("farm/finish.journal").try_exists().unwrap());
        for entry in fs::read_dir(&self.root).unwrap() {
            assert!(
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".baku-publish-")
            );
        }
    }
}

#[cfg(unix)]
pub mod install {
    use ba_supervisor::{
        FileLock,
        farm::{
            private_dir,
            upgrade::{self, Broker},
        },
    };
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
        path::{Path, PathBuf},
    };

    pub const OLD: &str = "0.7.1";
    pub const NEXT: &str = "0.7.2";
    pub const REPAIR: &str = "0.7.1-repair-7";

    pub struct Install {
        root: PathBuf,
        pub running: Broker,
        _lock: FileLock,
    }

    impl Install {
        pub fn new(dir: &Path) -> Self {
            let root = dir.canonicalize().unwrap();
            let farm = private_dir(&root).unwrap();
            let lock = FileLock::acquire(&farm.join("broker.lock")).unwrap();
            fs::write(root.join("install.json"), "{}").unwrap();
            for generation in [OLD, NEXT, REPAIR] {
                let bin = root.join("versions").join(generation).join("bin");
                fs::create_dir_all(&bin).unwrap();
                fs::set_permissions(&bin, fs::Permissions::from_mode(0o700)).unwrap();
                let exe = bin.join("ba-daemon");
                fs::write(&exe, generation).unwrap();
                fs::set_permissions(exe, fs::Permissions::from_mode(0o700)).unwrap();
            }
            let running = Self::receipt(&root, OLD);
            running.publish(&root, false).unwrap();
            let install = Self {
                root,
                running: upgrade::watch(dir).unwrap().unwrap(),
                _lock: lock,
            };
            install.flip(OLD);
            install
        }

        fn receipt(root: &Path, generation: &str) -> Broker {
            serde_json::from_value(serde_json::json!({
                "exe": root.join("versions").join(generation).join("bin/ba-daemon"),
                "draining": false
            }))
            .unwrap()
        }

        pub fn flip(&self, generation: &str) {
            let temp = self.root.join("switch");
            symlink(self.root.join("versions").join(generation), &temp).unwrap();
            fs::rename(temp, self.root.join("current")).unwrap();
        }

        pub fn check(&self, generation: &str, busy: bool) {
            let target = self
                .root
                .join("versions")
                .join(generation)
                .join("bin/ba-daemon");
            assert_eq!(
                self.running.replacement(),
                (generation != OLD).then_some(target)
            );
            self.running.publish(&self.root, busy).unwrap();
            if generation == OLD || busy {
                assert_eq!(
                    self.running.wait_for_update(&self.root, &self.root),
                    if generation == OLD {
                        Ok(false)
                    } else {
                        Err("draining active render")
                    }
                );
            } else {
                let next = Self::receipt(&self.root, generation);
                next.publish(&self.root, false).unwrap();
                assert_eq!(
                    self.running.wait_for_update(&self.root, &self.root),
                    Ok(true)
                );
                let live = upgrade::watch(&self.root).unwrap().unwrap();
                assert_eq!(live.replacement(), None);
                assert_eq!(live.wait_for_update(&self.root, &self.root), Ok(false));
            }
        }
    }
}

pub struct Lane {
    pub driver: Driver,
    pub worker: Participant,
    pub device: Device,
    receipts: PathBuf,
    seen: std::cell::RefCell<std::collections::BTreeSet<i32>>,
}

impl Lane {
    pub fn new(
        root: &Path,
        device: Device,
        upgrade: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Self {
        let cohort = Cohort { device, ..COHORT };
        let receipts = root.join("receipts");
        let mut driver = if device == Device::Cpu {
            broker(root)
        } else {
            let trust = Trust::fixture(&root.join("home"), Role::Home, [10; 32]).unwrap();
            Driver::new(trust, receipts.clone(), cohort).unwrap()
        };
        driver.home = driver.home.with_upgrade_check(upgrade);
        Self {
            driver,
            worker: peer(1, cohort),
            device,
            receipts,
            seen: std::cell::RefCell::new(std::collections::BTreeSet::new()),
        }
    }

    pub fn invite(&self) -> String {
        let home = &self.driver.home;
        home.host(self.worker.id, GENERATION, address(home.id()))
            .unwrap()
            .unwrap()
            .encode()
    }

    pub fn join(&mut self, ticket: &str) {
        assert!(self.driver.connect(&mut self.worker, Some(ticket)).unwrap());
        self.check("idle");
    }

    pub fn start(&self) -> Option<RunHandle> {
        let mut spec = sequence((1..=8).collect());
        spec.recipe.device = self.device;
        self.driver
            .home
            .start(spec, GENERATION, b"sealed scene")
            .unwrap()
    }

    #[allow(dead_code)]
    pub async fn drain_one_local(&self, run: &mut RunHandle) {
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(10), run.next())
                .await
                .expect("stuck draining Home-reserved retry")
                .unwrap()
            {
                Event::Render { attempt, unit } => {
                    run.rendered(attempt, unit, png(1, unit.frame as u8), 1000)
                        .await
                        .unwrap();
                }
                Event::Verified { unit, .. } => {
                    assert!(self.seen.borrow_mut().insert(unit.frame));
                    break;
                }
                Event::Complete => panic!("run completed before remote claim"),
            }
        }
    }

    pub fn claim(&self) -> (Envelope, Lease) {
        let offer = self.driver.offer(self.worker).unwrap().unwrap();
        assert_eq!(self.driver.fetch(&offer).unwrap(), b"sealed scene");
        let lease = self.driver.take(&offer).unwrap().unwrap();
        assert_eq!(lease.units.len(), 1);
        self.held(&offer, &lease);
        (offer, lease)
    }

    #[allow(dead_code)]
    pub fn claim_with(&self, rt: &tokio::runtime::Runtime, run: &mut RunHandle) -> (Envelope, Lease) {
        let offer = loop {
            if let Some(offer) = self.driver.offer(self.worker).unwrap() {
                break offer;
            }
            rt.block_on(self.drain_one_local(run));
        };
        assert_eq!(self.driver.fetch(&offer).unwrap(), b"sealed scene");
        let lease = self.driver.take(&offer).unwrap().unwrap();
        assert_eq!(lease.units.len(), 1);
        self.held(&offer, &lease);
        (offer, lease)
    }

    pub fn held(&self, offer: &Envelope, lease: &Lease) {
        self.check("rendering");
        assert_eq!(
            self.driver.held(offer.run(), self.worker.owner).unwrap(),
            [lease.units[0].ordinal]
        );
        self.driver.heartbeat(offer, lease.attempt).unwrap();
    }

    pub fn check(&self, state: &str) {
        let snapshot = self.driver.home.snapshot();
        let lane = &snapshot["workers"][1];
        assert_eq!(lane["cycles"], self.device.backend());
        assert_eq!(lane["state"], state);
        if state == "yielded" {
            assert_eq!(lane["reason"], "local_priority");
            assert!(!self.driver.home.ready(GENERATION, self.device));
        }
        if self.device != Device::Cpu {
            assert!(!self.driver.home.ready(GENERATION, Device::Cpu));
        }
    }

    pub fn pressure(&self, offer: &Envelope, lease: &Lease) {
        self.driver.yield_to_local(offer);
        self.check("yielded");
        assert!(
            self.driver
                .held(offer.run(), self.worker.owner)
                .unwrap()
                .is_empty()
        );
        assert!(self.driver.heartbeat(offer, lease.attempt).is_err());
        assert!(self.driver.offer(self.worker).unwrap().is_none());
    }

    pub fn idle(&self) {
        self.driver.credit(self.worker, true).unwrap();
        self.check("idle");
        assert!(self.driver.home.ready(GENERATION, self.device));
    }

    pub async fn finish(&self, mut run: RunHandle, offer: Envelope, lease: Lease) {
        let remote = lease.units[0];
        self.driver
            .deliver(&offer, lease.attempt, remote, png(1, remote.frame as u8))
            .await
            .unwrap();
        let mut seen = self.seen.borrow().clone();
        for _ in 0..16 {
            match tokio::time::timeout(std::time::Duration::from_secs(10), run.next())
                .await
                .expect("stuck draining a live lease")
                .unwrap()
            {
                Event::Render { attempt, unit } => {
                    assert_ne!(unit, remote);
                    run.rendered(attempt, unit, png(1, unit.frame as u8), 1000)
                        .await
                        .unwrap();
                }
                Event::Verified { unit, .. } => {
                    assert!(seen.insert(unit.frame));
                }
                Event::Complete => {
                    assert_eq!(seen.len(), 8);
                    break;
                }
            }
        }
        assert_eq!(seen, (1..=8).collect());
        drop(run);
        assert_eq!(fs::read_dir(&self.receipts).unwrap().count(), 0);
    }
}

pub fn worker(root: &Path) -> Trust {
    Trust::fixture(&root.join("worker"), Role::Worker, [101; 32]).unwrap()
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pair {
    None,
    Pending,
    Joined,
}

impl Pair {
    pub fn check(self, worker: &Trust, home: ba_farm::iroh::EndpointId) {
        assert_eq!(
            worker.home().map(|a| a.id),
            (self != Self::None).then_some(home)
        );
        assert_eq!(worker.pending(home), self == Self::Pending);
        assert_eq!(worker.is_paired(), self == Self::Joined);
        assert_eq!(worker.admitted(home), self == Self::Joined);
        assert_eq!(worker.allowed(home, GENERATION), self == Self::Joined);
        assert_eq!(worker.peers().contains(&home), self == Self::Joined);
    }
}

pub fn gpu(tag: u8) -> Device {
    [
        Device::Optix,
        Device::Cuda,
        Device::Metal,
        Device::Hip,
        Device::Oneapi,
    ][tag as usize % 5]
}
