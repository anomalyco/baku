//! M-AUTO-TAKES: shrink whole histories against the persisted edit project.
use ba_edit::{Project, Take, Timeline, register_render, request};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Barrier};
use tear_pbt::prelude::*;

fn project(root: &Path) -> Project {
    fs::create_dir_all(root).unwrap();
    let p = Project::open(root).unwrap();
    p.init(Timeline {
        canvas: [16, 16],
        ..Default::default()
    })
    .unwrap();
    p
}

fn png(path: &Path, id: u8, frame: u8) {
    RgbImage::from_pixel(16, 16, Rgb([id, frame, 128]))
        .save(path)
        .unwrap();
}

fn sequence(dir: &Path, id: u8) {
    fs::create_dir_all(dir).unwrap();
    for f in [1, 2] {
        png(&ba_data_abi::frames::path(dir, f), id, f as u8);
    }
}

fn check_frames(p: &Project, take: &Take, dir: &Path) {
    assert_eq!(take.available, [1, 3]);
    let frames = p.take_frames(take, take.available).unwrap();
    assert_eq!(frames.len(), 2);
    for (f, pinned) in [1, 2].into_iter().zip(frames) {
        assert_eq!(
            pinned.blob.sha256,
            ba_data_abi::frames::file_hash(&ba_data_abi::frames::path(dir, f)).unwrap()
        );
        p.check_blob(&pinned.blob).unwrap();
    }
}

fn apply(p: &Project, op: Value) -> anyhow::Result<Value> {
    let rev = p.summary()?.revision;
    request(
        p.directory(),
        json!({
            "action":"apply", "rev":rev, "id":format!("edit-{rev}"), "args":{"ops":[op]}
        }),
    )
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Render,
    Set,
    Add,
    Pick(usize),
    Sync,
}

#[tear_pbt::test(profile = "pr")]
fn m_auto_takes() {
    use Step::*;
    let step =
        r#gen::tuple((r#gen::u8_range(0..=4), r#gen::usize_range(0..=16))).map(|(kind, n)| {
            match kind {
                0 => Render,
                1 => Set,
                2 => Add,
                3 => Sync,
                _ => Pick(n),
            }
        });
    property(r#gen::vec(step, 1..=16), |cx, program| {
        let tmp = tempfile::tempdir().unwrap();
        let p = project(tmp.path());
        let mut digests = Vec::<(String, String)>::new();
        let mut pick = String::new();
        let mut version = 0;
        // Seed the shot so shrinking away any prefix leaves Pick and Sync executable.
        for (i, step) in [Set].into_iter().chain(program).enumerate() {
            cx.collect(format!("{step:?}"));
            let (name, path) = if matches!(step, Set) {
                version += 1;
                (format!("v{version}"), format!("inputs/source{i}"))
            } else {
                (format!("r{i}"), format!("shots/s/frames/r{i}"))
            };
            let dir = p.directory().join(&path);
            if !matches!(step, Pick(_)) {
                sequence(&dir, i as u8);
            }
            match step {
                Render => {
                    let r = register_render(&dir, &[1, 2]).expect("render not registered");
                    assert_eq!(r["shot"], "s");
                    assert_eq!(r["take"], name);
                    assert_eq!(r["frames"], 2);
                    assert_eq!(r["active_pick"], pick);
                    assert_eq!(r["takes"].as_array().unwrap().len(), digests.len() + 1);
                }
                Set | Add => {
                    let op = if matches!(step, Set) {
                        "media.set"
                    } else {
                        "take.add"
                    };
                    apply(&p, json!({"op":op,"shot":"s","path":path})).unwrap();
                    if matches!(step, Set) {
                        pick.clone_from(&name);
                    }
                }
                Pick(n) => {
                    pick.clone_from(&digests[n % digests.len()].0);
                    apply(&p, json!({"op":"take.pick","shot":"s","take":pick})).unwrap();
                }
                Sync => {
                    let sync = || request(p.directory(), json!({"action":"sync"})).unwrap();
                    assert_eq!(sync()["changes"], 1);
                    let rev = p.summary().unwrap().revision;
                    assert_eq!(sync()["changes"], 0);
                    assert_eq!(p.summary().unwrap().revision, rev);
                }
            }
            let cut = p.snapshot().unwrap();
            assert_eq!(cut.shots.len(), 1);
            let shot = &cut.shots["s"];
            if !matches!(step, Pick(_)) {
                let take = &shot.takes[&name];
                check_frames(&p, take, &dir);
                digests.push((name, take.digest().unwrap()));
            }
            assert_eq!(shot.pick, pick, "step {i}: {step:?}");
            assert!(shot.takes.contains_key(&shot.pick));
            assert_eq!(shot.takes.len(), digests.len());
            for (name, digest) in &digests {
                assert_eq!(
                    &shot.takes[name].digest().unwrap(),
                    digest,
                    "changed {name}"
                );
            }
        }
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-AUTO-TAKES")
    .title("Render, import, pick and sync preserve every sealed take")
    .seed(0xBA_A0_70)
    .runs(32)
    .example(vec![
        Render,
        Add,
        Pick(1),
        Render,
        Sync,
        Set,
        Add,
        Pick(0),
        Sync,
    ])
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_auto_take_paths() {
    let cases = r#gen::tuple((
        r#gen::alphanumeric().min_len(1).max_len(12),
        r#gen::i32_range(3..=9999),
        r#gen::constant_from(vec!["media.set", "take.add", "take.pick"]),
    ));
    property(cases, |cx, (name, gap, op)| {
        cx.collect(op);
        let tmp = tempfile::tempdir().unwrap();
        let p = project(&tmp.path().join("project"));
        let root = p.directory();
        let outside = tmp.path().join(format!("{name}.png"));
        png(&outside, 1, 1);
        let import = |path: &Path| apply(&p, json!({"op":op,"shot":"s","path":path.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/")}));
        let reject = |path: &Path| {
            assert!(import(path).is_err(), "accepted {path:?}");
            assert_eq!(p.summary().unwrap().revision, 0, "partial commit: {path:?}");
        };
        reject(&Path::new("..").join(outside.file_name().unwrap()));
        reject(&outside);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("escape.png")).unwrap();
            reject(Path::new("escape.png"));
        }
        let rel = Path::new("inputs").join(&name);
        let dir = root.join(&rel);
        fs::create_dir_all(&dir).unwrap();
        reject(&rel);
        fs::write(dir.join("junk.txt"), b"no frames").unwrap();
        reject(&rel);
        fs::write(dir.join("frame_0001.png"), b"not a png").unwrap();
        reject(&rel);
        png(&ba_data_abi::frames::path(&dir, 1), 2, 1);
        png(&ba_data_abi::frames::path(&dir, gap), 2, 2);
        reject(&rel);
        let valid = rel.join("frame_0001.png");
        reject(&root.join(&valid));
        import(&valid).unwrap();
        assert_eq!(p.snapshot().unwrap().shots["s"].takes.len(), 1);
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-AUTO-TAKE-PATHS")
    .title("Path imports reject escapes and incomplete reels atomically")
    .example(("gap".into(), 3, "take.add"))
    .example(("sparse".into(), 1_000_000, "media.set"))
    .runs(32)
    .check();
}

#[test]
fn sixteen_simultaneous_renders() {
    const N: usize = 16;
    let tmp = tempfile::tempdir().unwrap();
    let p = project(tmp.path());
    let dirs: Vec<_> = (0..N)
        .map(|i| {
            let dir = p.directory().join(format!("shots/s/frames/v{i}"));
            sequence(&dir, i as u8);
            dir
        })
        .collect();
    let gate = Barrier::new(N);
    std::thread::scope(|scope| {
        let threads: Vec<_> = dirs
            .iter()
            .map(|dir| {
                let gate = &gate;
                scope.spawn(move || {
                    gate.wait();
                    register_render(dir, &[1, 2]).expect("lost registration")
                })
            })
            .collect();
        for (i, thread) in threads.into_iter().enumerate() {
            let r = thread.join().unwrap();
            assert_eq!(r["shot"], "s");
            assert_eq!(r["take"], format!("v{i}"));
        }
    });
    let cut = p.snapshot().unwrap();
    let shot = &cut.shots["s"];
    assert_eq!(shot.takes.len(), N);
    assert!(shot.takes.contains_key(&shot.pick));
    for (i, dir) in dirs.iter().enumerate() {
        check_frames(&p, &shot.takes[&format!("v{i}")], dir);
    }
}
