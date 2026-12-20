//! P-BL-CORPUS: stock Blender versus an explicitly supplied native probe.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
    process::Command,
};

#[derive(Deserialize)]
struct Manifest {
    cases: Vec<Case>,
    files: BTreeMap<String, String>,
    min_psnr_db: f64,
    max_error: f64,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    tier: String,
    source: String,
}

fn portable(path: &str) -> bool {
    path.split('/')
        .all(|c| !matches!(c, "" | "." | "..") && !c.contains(['\\', ':']))
}

fn manifest() -> Result<Manifest> {
    let m: Manifest =
        serde_json::from_str(include_str!("../../tools/parity-corpus-manifest.json"))?;
    ensure!(m.min_psnr_db >= 60.0 && (0.0..=1e-4).contains(&m.max_error));
    ensure!(m.files.contains_key("assets.json"));
    let mut seen = BTreeSet::new();
    for case in &m.cases {
        let id = &case.id;
        ensure!(!id.is_empty() && seen.insert(id));
        ensure!(
            id.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        );
        ensure!(match case.tier.as_str() {
            "A" => case.source.starts_with("https://"),
            "B" => !case.source.is_empty(),
            "C" => case.source == "local-only",
            _ => false,
        });
        ensure!(m.files.contains_key(&format!("blends/{id}.blend")));
        for file in [
            "oracle_meta.json",
            "oracle_agx.png",
            "oracle_linear.exr",
            "oracle.glb",
            "geometry.json",
            "verts.f32",
        ] {
            ensure!(
                m.files.contains_key(&format!("golden/{id}/{file}")),
                "{id}: {file}"
            );
        }
    }
    for (tier, min) in [("A", 8), ("B", 20), ("C", 2)] {
        ensure!(m.cases.iter().filter(|c| c.tier == tier).count() >= min);
    }
    for (path, hash) in &m.files {
        ensure!(portable(path));
        ensure!(hash.len() == 64 && hash.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
    }
    Ok(m)
}

#[test]
fn corpus_contract() -> Result<()> {
    manifest().map(drop)
}

fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn verified() -> Result<(PathBuf, Manifest)> {
    let root = PathBuf::from(env::var_os("BA_PARITY_CORPUS").context("set BA_PARITY_CORPUS")?);
    let m = manifest()?;
    for (path, expected) in &m.files {
        ensure!(
            digest(&root.join(path)).with_context(|| path.clone())? == *expected,
            "SHA-256: {path}"
        );
    }
    // The private asset index keeps studio texture names out of git.
    let assets: BTreeMap<String, String> =
        serde_json::from_slice(&fs::read(root.join("assets.json"))?)?;
    for (path, expected) in &assets {
        let asset = Path::new(path);
        ensure!(
            portable(path)
                && asset.starts_with("blends")
                && asset
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
        );
        ensure!(
            digest(&root.join(asset))? == *expected,
            "auxiliary asset SHA-256 mismatch"
        );
    }
    let mut pending = vec![root.join("blends"), root.join("golden")];
    while let Some(dir) = pending.pop() {
        ensure!(fs::symlink_metadata(&dir)?.is_dir());
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                pending.push(path);
            } else {
                let rel = path
                    .strip_prefix(&root)?
                    .to_str()
                    .context("non-UTF8 path")?
                    .replace('\\', "/");
                ensure!(
                    entry.file_type()?.is_file()
                        && (assets.contains_key(&rel) || m.files.contains_key(&rel)),
                    "unexpected corpus file: {rel}"
                );
            }
        }
    }
    Ok((root, m))
}

#[test]
#[ignore = "requires the private golden corpus"]
fn corpus_integrity() -> Result<()> {
    verified().map(drop)
}

#[derive(Deserialize)]
struct Mesh {
    name: String,
    offset: u64,
    vertices: u64,
    triangles: u64,
}

#[derive(Deserialize)]
struct Rig {
    bones: BTreeMap<String, [f32; 16]>,
}

#[derive(Deserialize)]
struct Geometry {
    meshes: Vec<Mesh>,
    rigs: BTreeMap<String, Rig>,
}

fn vertices(dir: &Path, file: &str) -> Result<(Geometry, BufReader<fs::File>)> {
    let data = serde_json::from_slice(&fs::read(dir.join(file))?)?;
    Ok((data, BufReader::new(fs::File::open(dir.join("verts.f32"))?)))
}

fn geometry(gold: &Path, actual: &Path, tolerance: f64) -> Result<()> {
    let (reference, mut a) = vertices(gold, "geometry.json")?;
    let (candidate, mut b) = vertices(actual, "result.json")?;
    let mut meshes = BTreeMap::new();
    for mesh in candidate.meshes {
        ensure!(
            meshes.insert(mesh.name.clone(), mesh).is_none(),
            "ambiguous object"
        );
    }
    for mesh in reference.meshes {
        let name = mesh.name;
        let other = meshes.remove(&name).with_context(|| name.clone())?;
        ensure!(
            mesh.vertices == other.vertices && mesh.triangles == other.triangles,
            "{name}: topology counts"
        );
        a.seek(SeekFrom::Start(
            mesh.offset
                .checked_mul(12)
                .context("vertex offset overflow")?,
        ))?;
        b.seek(SeekFrom::Start(
            other
                .offset
                .checked_mul(12)
                .context("vertex offset overflow")?,
        ))?;
        for _ in 0..mesh.vertices {
            let mut delta = 0.0;
            for _ in 0..3 {
                let (mut x, mut y) = ([0; 4], [0; 4]);
                a.read_exact(&mut x)?;
                b.read_exact(&mut y)?;
                delta += f64::from(f32::from_le_bytes(x) - f32::from_le_bytes(y)).powi(2);
            }
            ensure!(
                delta <= tolerance * tolerance,
                "{name}: vertex error {}",
                delta.sqrt()
            );
        }
    }
    ensure!(meshes.is_empty(), "extra meshes");
    ensure!(reference.rigs.keys().eq(candidate.rigs.keys()), "armatures");
    for (name, rig) in reference.rigs {
        let bones = &candidate.rigs[&name].bones;
        ensure!(rig.bones.keys().eq(bones.keys()), "{name}: bone names");
        for (bone, matrix) in rig.bones {
            for (a, b) in matrix.into_iter().zip(bones[&bone]) {
                ensure!(f64::from((a - b).abs()) <= tolerance, "{name}/{bone}: pose");
            }
        }
    }
    Ok(())
}

fn psnr(reference: &Path, actual: &Path) -> Result<f64> {
    let a = image::open(reference)?;
    let b = image::open(actual)?;
    ensure!(
        a.color() == b.color() && a.color().has_alpha(),
        "expected matching RGBA formats"
    );
    let (a, b) = (a.into_rgba32f(), b.into_rgba32f());
    ensure!(a.dimensions() == (512, 512) && b.dimensions() == a.dimensions());
    // Fixed unit peak even for HDR. Do not let bright highlights mask dark-region errors.
    let mut rgb = 0.0;
    let mut alpha = 0.0;
    for (x, y) in a.pixels().zip(b.pixels()) {
        for i in 0..4 {
            let error = (f64::from(x[i]) - f64::from(y[i])).powi(2);
            ensure!(error.is_finite());
            if i == 3 {
                alpha += error;
            } else {
                rgb += error;
            }
        }
    }
    Ok(-10.0 * ((rgb / 3.0).max(alpha) / (512.0 * 512.0)).log10())
}

fn compare(root: &Path, probe: &Path, id: &str, m: &Manifest) -> Result<()> {
    let temp = tempfile::tempdir()?;
    let out = temp.path();
    let gold = root.join("golden").join(id);
    let status = Command::new(probe)
        .arg(root.join("blends").join(format!("{id}.blend")))
        .arg(out)
        .status()?;
    ensure!(status.success(), "probe: {status}");
    let report: serde_json::Value = serde_json::from_slice(&fs::read(out.join("result.json"))?)?;
    ensure!(
        report["open"] == true && report["error"].is_null(),
        "{}",
        report["error"]
    );
    let geo = geometry(&gold, out, m.max_error);
    let linear = psnr(&gold.join("oracle_linear.exr"), &out.join("native.exr"));
    let agx = psnr(&gold.join("oracle_agx.png"), &out.join("native.png"));
    let glb = (|| -> Result<bool> {
        Ok(report["glb_error"].is_null()
            && digest(&out.join("native.glb"))? == digest(&gold.join("oracle.glb"))?)
    })();
    eprintln!("{id} geometry={geo:?} linear={linear:?} AgX={agx:?} exact_glb={glb:?}");
    geo?;
    ensure!(
        linear? >= m.min_psnr_db && agx? >= m.min_psnr_db,
        "render threshold"
    );
    ensure!(glb?, "full GLB parity");
    Ok(())
}

#[test]
#[ignore = "strict differential: requires corpus, native probe and worker; known failures"]
fn stock_vs_native() -> Result<()> {
    let (root, m) = verified()?;
    let probe = PathBuf::from(env::var_os("BA_PARITY_PROBE").context("set BA_PARITY_PROBE")?);
    let mut failed = 0;
    for c in &m.cases {
        if let Err(error) = compare(&root, &probe, &c.id, &m) {
            eprintln!("P-BL-CORPUS@{}: {error:#}", c.id);
            failed += 1;
        }
    }
    ensure!(failed == 0, "{failed}/{} scenes failed", m.cases.len());
    Ok(())
}
