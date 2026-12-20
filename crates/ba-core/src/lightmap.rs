//! Bake an immutable projection. UV generation is opt-in and applies only
//! to the worker's copy; authored per-corner coordinates always win.
use crate::{SceneStore, blend_bridge, cycles_live::StagedInput, scene};
use anyhow::{Context, Result, ensure};
use ba_scene_graph::Scene;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

pub fn bake(binary: &Path, blend: &Path, p: &Value) -> Result<Value> {
    let object = p["object"].as_str().context("missing bake object")?;
    let path = std::path::absolute(p["path"].as_str().context("missing bake path")?)?;
    let exr = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("exr"));
    ensure!(
        exr || path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "expected .png or .exr output"
    );
    let resolution = u32::try_from(p["resolution"].as_u64().unwrap_or(1024))?;
    ensure!(
        (1..=4096).contains(&resolution),
        "bake resolution exceeds 16,777,216 pixels"
    );
    let samples = u32::try_from(p["samples"].as_u64().unwrap_or(16))?;
    let device = p["device"].as_str().unwrap_or("CPU");
    let pass = p["type"].as_str().unwrap_or("COMBINED");
    let margin = p["margin"].as_u64().unwrap_or(0);
    let mut store = SceneStore::new(Scene::default().build()?);
    let loaded = blend_bridge::load_blend_to_store(blend, &mut store)?;
    let id = loaded
        .sidecar
        .object_id(object)
        .with_context(|| format!("unknown bake target {object:?}"))?;
    let mut scene = scene::rebuild(&store.head())?;
    let geometry = scene
        .entities
        .get(&id)
        .context("missing bake entity")?
        .geometry;
    let mesh = scene
        .meshes
        .get_mut(&geometry)
        .context("bake target is not a mesh")?;
    ensure!(!mesh.indices.is_empty(), "bake wrote 0 texels: empty mesh");
    if let Some(uv) = p.get("uv") {
        ensure!(
            p["unwrap"] != true && mesh.uv.is_empty(),
            "cannot replace authored UVs or combine --uv and --unwrap"
        );
        mesh.uv = serde_json::from_value(uv.clone())?;
        ensure!(
            mesh.uv.len() == mesh.indices.len() * 3,
            "expected one UV pair per triangle corner"
        );
    }
    let generated = mesh.uv.is_empty();
    if generated {
        ensure!(
            p["unwrap"] == true,
            "object {object:?} has no UV map; pass --unwrap true to generate an atlas"
        );
        mesh.uv = atlas_uvs(mesh.indices.len());
    }
    scene.render.width = resolution;
    scene.render.height = resolution;
    scene.render.samples = samples;
    scene.render.shutter = [0.; 2];
    let input = StagedInput::create(&scene.build()?)?;
    let entity = id.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let parent = path.parent().context("missing parent directory")?;
    fs::create_dir_all(parent)?;
    let output = tempfile::Builder::new()
        .suffix(if exr { ".exr" } else { ".png" })
        .tempfile_in(parent)?
        .into_temp_path();
    let result = Command::new(binary)
        .arg("--scene")
        .arg(&input.bsg)
        .arg("--arena")
        .arg(&input.arena)
        .args([
            "--device",
            device,
            "--bake-object",
            &entity,
            "--bake-type",
            pass,
            "--bake-margin",
            &margin.to_string(),
        ])
        .arg(if exr { "--out-exr" } else { "--out-png" })
        .arg(&output)
        .output()?;
    ensure!(
        result.status.success(),
        "ba-cycles-worker: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    let texels = String::from_utf8_lossy(&result.stdout)
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find_map(|v| v["texels"].as_u64())
        .context("missing bake coverage")?;
    ensure!(texels > 0, "bake wrote 0 texels");
    let image = image::open(&output)?;
    ensure!(
        image.width() == resolution && image.height() == resolution,
        "wrong lightmap dimensions"
    );
    if exr {
        ensure!(
            image
                .as_rgba32f()
                .is_some_and(|pixels| pixels.as_raw().iter().all(|x| x.is_finite())),
            "invalid float lightmap"
        );
    } else {
        ensure!(image.as_rgba16().is_some(), "expected raw RGBA16 lightmap");
    }
    let bytes = fs::metadata(&output)?.len();
    output.persist(&path)?;
    Ok(
        json!({"path":path,"object":object,"type":pass,"texels":texels,"bytes":bytes,
        "width":resolution,"height":resolution,"resolution":resolution,"device":device,
        "samples":samples,"margin":margin,"uv":if generated {"generated"} else {"mesh"}}),
    )
}

fn atlas_uvs(count: usize) -> Vec<[f32; 2]> {
    let side = (count as f64).sqrt().ceil() as usize;
    let mut uv = Vec::with_capacity(3 * count);
    for i in 0..count {
        let x = (i % side) as f32;
        let y = (i / side) as f32;
        let n = side as f32;
        uv.extend([
            [x / n, y / n],
            [(x + 1.) / n, y / n],
            [(x + 0.5) / n, (y + 1.) / n],
        ]);
    }
    uv
}
