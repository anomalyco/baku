//! One-shot, frame-local Cycles jobs. Diagnostics never edit the film.
use super::*;
use ba_scene_graph::{MaterialGraph, shader::Value};

pub(super) fn override_materials(g: &mut ba_scene_graph::Scene, pass: &str) -> anyhow::Result<()> {
    let mut mat = MaterialGraph::principled([0.55; 3]);
    if pass == "ao" {
        let ao = shader::add(&mut mat, "ambient_occlusion").map_err(|(_, e)| anyhow::anyhow!(e))?;
        let emit = shader::add(&mut mat, "emission").map_err(|(_, e)| anyhow::anyhow!(e))?;
        shader::link(&mut mat, ao, "ao", emit, "color").map_err(|(_, e)| anyhow::anyhow!(e))?;
        shader::link(&mut mat, emit, "emission", 0, "surface")
            .map_err(|(_, e)| anyhow::anyhow!(e))?;
    } else {
        mat.nodes
            .get_mut(&1)
            .unwrap()
            .params
            .insert("roughness", Value::F32(0.85));
    }
    let id = scene::id(9, 0);
    g.materials.insert(id, shader::reachable(&mat));
    for mesh in g.meshes.values_mut() {
        mesh.slots = vec![id];
        mesh.tri_material.fill(0);
    }
    Ok(())
}

fn job(
    scene: u64,
    cfg: BaFilm,
    device: String,
    frame: u32,
    path: String,
    pass: String,
    bake: Option<(u32, u32, String)>,
) -> Result {
    let diagnostic = if bake.is_none() && matches!(pass.as_str(), "clay" | "ao") {
        Some(pass.as_str())
    } else {
        None
    };
    let png = path.ends_with(".png");
    if !png && !path.ends_with(".exr")
        || cfg.columns != 0
        || !matches!(device.as_str(), "CPU" | "OPTIX" | "METAL")
        || png && bake.is_none() && diagnostic.is_none()
    {
        return Err(invalid("expected single frame; named AOVs require EXR"));
    }
    let mut command = Command::new(worker::resolve(None)?);
    let (desc, data) = with(&SCENES, scene, |d| {
        let shutter = if let Some((id, margin, filter)) = bake {
            if film::mesh(d, id)?.geometry.uvs.is_empty() {
                return Err(invalid("bake target has no UVs"));
            }
            let hex: String = scene::id(3, id as usize)
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect();
            command.args([
                "--bake-object",
                &hex,
                "--bake-type",
                &pass,
                "--bake-margin",
                &margin.to_string(),
            ]);
            if !filter.is_empty() {
                command.args(["--bake-pass-filter", &filter]);
            }
            Some([0.; 2])
        } else {
            if diagnostic.is_none() {
                command.args(["--aovs", &pass]);
                // The worker only populates its holdout plane when this
                // option is present. BALIT002 marks any additional holdouts.
                if pass.split(',').any(|p| p == "holdout")
                    && let Some(id) = d
                        .film
                        .objects
                        .holdouts()
                        .find(|i| !d.film.hidden.contains(i))
                {
                    let hex: String = scene::id(3, id as usize)
                        .iter()
                        .map(|v| format!("{v:02x}"))
                        .collect();
                    command.args(["--holdout-object", &hex]);
                }
            }
            cfg.interval()?
        };
        d.export_with(
            frame,
            cfg.width,
            cfg.height,
            cfg.samples,
            shutter,
            diagnostic,
        )
    })?;
    let dir = worker::scratch()?;
    let file = dir.path().join("scene.bsg");
    let arena = dir.path().join("scene.bin");
    fs::write(&file, desc).map_err(io)?;
    fs::write(&arena, data).map_err(io)?;
    let result = command
        .arg("--scene")
        .arg(file)
        .arg("--arena")
        .arg(arena)
        .arg("--device")
        .arg(device)
        .arg(if png { "--out-png" } else { "--out-exr" })
        .arg(path)
        .output()
        .map_err(io)?;
    if !result.status.success() {
        return Err(engine(format!(
            "worker {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    Ok(())
}

/// # Safety
/// See baku.h. filter is nullable; other strings and film are required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_bake(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    id: u32,
    kind: *const c_char,
    margin: u32,
    filter: *const c_char,
    path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        let kind = text(kind)?;
        if !matches!(
            kind.as_str(),
            "COMBINED"
                | "DIFFUSE"
                | "GLOSSY"
                | "TRANSMISSION"
                | "EMIT"
                | "NORMAL"
                | "AO"
                | "ROUGHNESS"
                | "SHADOW"
                | "UV"
                | "ENVIRONMENT"
        ) {
            return Err(invalid("bake type"));
        }
        job(
            scene,
            pointer(film.cast_mut())?.read(),
            worker::normalize_device(&text(device)?)?,
            frame,
            path_text(path)?,
            kind,
            Some((id, margin, worker::requested(filter)?.unwrap_or_default())),
        )
    })
}
/// # Safety
/// See baku.h. All strings and film are required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_aovs(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    passes: *const c_char,
    path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        let pass = text(passes)?;
        if !matches!(pass.as_str(), "ao" | "clay")
            && !pass.split(',').all(|p| {
                matches!(
                    p,
                    "beauty"
                        | "alpha"
                        | "normal"
                        | "depth"
                        | "albedo"
                        | "emission"
                        | "diffuse_direct"
                        | "glossy_direct"
                        | "transmittance"
                        | "holdout"
                )
            })
        {
            return Err(invalid("unknown AOV or mixed diagnostic"));
        }
        job(
            scene,
            pointer(film.cast_mut())?.read(),
            worker::normalize_device(&text(device)?)?,
            frame,
            path_text(path)?,
            pass,
            None,
        )
    })
}
