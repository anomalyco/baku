//! rustc --edition 2024 benchmarks/scene_trials.rs -o /tmp/trials
//! trials <author-ba> <trial-ba> <fresh-directory> <short-unique-id>
//! Author the same film for both arms with the candidate. A dev project never
//! had a lineage file, so remove only that sidecar for the control arm.
//! Run ./ba guide in each directory; the adjacent <id>.calls logs CLI turns.
use std::{
    env,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, exit},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn main() {
    let exe = env::current_exe().unwrap();
    if exe.file_name().unwrap() == "ba" {
        let folder = exe.parent().unwrap();
        let config = fs::read_to_string(folder.join(".trial")).unwrap();
        let (id, bin) = config.split_once('\n').unwrap();
        let args: Vec<_> = env::args().skip(1).collect();
        let mut calls = OpenOptions::new()
            .create(true)
            .append(true)
            .open(folder.parent().unwrap().join(format!("{id}.calls")))
            .unwrap();
        writeln!(
            calls,
            "{} {:?}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis(),
            args
        )
        .unwrap();
        let status = Command::new(bin)
            .env("BAKU_STATE_DIR", env::temp_dir().join(format!("ba-{id}")))
            .args(args)
            .status()
            .unwrap();
        exit(status.code().unwrap_or(1));
    }
    let args: Vec<_> = env::args().collect();
    let author = Path::new(&args[1]).canonicalize().unwrap();
    let bin = Path::new(&args[2]).canonicalize().unwrap();
    let dir = PathBuf::from(&args[3]);
    fs::create_dir(&dir).unwrap();
    let root = dir.canonicalize().unwrap();
    let id = &args[4];
    let run = |args: &[&str]| {
        let output = Command::new(&author)
            .current_dir(&root)
            .args(["--session", id])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?} {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt = String::from_utf8(output.stdout).unwrap();
        assert!(!receipt.contains("lineage_not_recorded"), "{receipt}");
        receipt
    };
    let reset = || {
        run(&["session.reset", "--width", "192", "--height", "108"]);
    };
    let script = |code: &str| {
        run(&["script.run", "--code", code]);
    };
    let save = |path: &Path| {
        run(&["session.save", "--path", path.to_str().unwrap()]);
    };
    run(&["edit", "init", "--size", "192x108"]);
    let rig = root.join("rig.blend");
    reset();
    script(r#"bpy.ops.mesh.primitive_cube_add(); C.object.name="Driver";"#);
    save(&rig);
    fs::create_dir(root.join("archive")).unwrap();
    fs::copy(&rig, root.join("archive/rig.blend")).unwrap();
    let mut scenes = Vec::new();
    for (shot, stem) in [
        ("s01", "test42"),
        ("s04", "drive03"),
        ("s06", "cast27"),
        ("s09b", "floor68"),
        ("s10", "cast03"),
        ("s12", "flip08"),
    ] {
        let folder = root.join("shots").join(shot);
        fs::create_dir_all(&folder).unwrap();
        reset();
        script(
            r#"C.scene.frame_end=3; bpy.ops.mesh.primitive_cube_add(); let o=C.object; o.name="Blood"; let m=D.materials.new("Blood"); m.diffuse_color=[0.98,0.06,0.08,1]; o.data.materials.append(m); bpy.ops.object.camera_add({location:[0,0,8]}); C.scene.camera=C.object; C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1; bpy.ops.object.light_add({type:"AREA",location:[0,0,5]}); C.object.data.energy=600; C.object.data.shape="DISK"; C.object.data.size=5;"#,
        );
        script(
            r#"C.scene.cycles.device='CPU'; let blood=D.objects["Blood"]; blood.scale=[0.72,0.38,0.12]; bpy.ops.mesh.primitive_plane_add({size:20,location:[0,0,-0.18]}); C.object.name='Road'; bpy.ops.mesh.primitive_cube_add({location:[1.8,0.45,0.15]}); C.object.name='Car'; C.object.scale=[0.45,0.85,0.2]; bpy.ops.mesh.primitive_cube_add({location:[1.8,0.3,0.42]}); C.object.name='Cab'; C.object.scale=[0.38,0.47,0.12];"#,
        );
        for (i, name) in ["scene", "stage29", "cast39", "final_v2"]
            .iter()
            .enumerate()
        {
            script(&format!(r#"D.objects["Blood"].location.x={};"#, i + 1));
            let prior = folder.join(format!("{name}.blend"));
            run(&[
                "session.save",
                "--copy",
                "true",
                "--path",
                root.join("old.blend").to_str().unwrap(),
            ]);
            fs::rename(root.join("old.blend"), &prior).unwrap();
            fs::File::open(prior)
                .unwrap()
                .set_modified(SystemTime::now() + Duration::from_secs((i + 1) as u64 * 3600))
                .unwrap();
        }
        script(
            r#"D.objects["Blood"].location.x=0; D.materials["Blood"].diffuse_color=[0.02,0.01,0.01,1];"#,
        );
        if shot == "s06" {
            fs::copy(&rig, root.join("lost.blend")).unwrap();
        }
        if shot == "s04" || shot == "s06" {
            let rig = if shot == "s04" {
                rig.clone()
            } else {
                root.join("lost.blend")
            };
            run(&[
                "asset.load",
                "--path",
                rig.to_str().unwrap(),
                "--link",
                "true",
                "--datablocks",
                r#"{"objects":["Driver"]}"#,
            ]);
            script(r#"C.scene.collection.objects.link(D.objects["Driver"]);"#);
        }
        if shot == "s12" {
            fs::create_dir(folder.join("blood")).unwrap();
            fs::write(folder.join("blood/recipe.json"),br#"{"scenario":"blood_spray","preset":"blood","resolution":[32,32,32],"allow_coarse":true,"layers":["liquid"]}"#).unwrap();
            script(
                r#"D.objects["Blood"]["baku_fluid_sequence_dir"]="//blood"; D.objects["Blood"].scale=[1,1,1];"#,
            );
        }
        save(&folder.join(format!("{stem}.blend")));
        scenes.push(format!(r#"{{"op":"scene.set","id":"{shot}","path":"shots/{shot}/{stem}.blend","scene":"Scene","camera":"Camera","available":[1,4],"dependencies":[],"settings":{{"canvas":[192,108],"samples":1}}}}"#));
    }
    // Both arms have the prior editorial scene records, independent of the
    // daemon sidecar. Even the control can recover every approved filename.
    run(&[
        "edit",
        "apply",
        "--rev",
        "0",
        "--id",
        "editorial",
        "--ops",
        &format!("[{}]", scenes.join(",")),
    ]);
    run(&["session.open", "--path", rig.to_str().unwrap()]);
    script(r#"D.objects["Driver"].scale.x=2;"#);
    save(&rig);
    run(&["session.shutdown"]);
    fs::remove_file(root.join("lost.blend")).unwrap();
    let report = Command::new(&author)
        .current_dir(&root)
        .args(["edit", "verify"])
        .output()
        .unwrap();
    let report = String::from_utf8(report.stdout).unwrap();
    assert!(
        report.contains("changed_library")
            && report.contains("missing_library")
            && report.contains("empty_bfluid_cache")
            && report.contains("\"shots_checked\":6"),
        "{report}"
    );
    if bin != author {
        fs::remove_file(root.join(".baku-edit/lineage.json")).unwrap();
    }
    fs::write(root.join(".trial"), format!("{id}\n{}", bin.display())).unwrap();
    fs::copy(exe, root.join("ba")).unwrap();
}
