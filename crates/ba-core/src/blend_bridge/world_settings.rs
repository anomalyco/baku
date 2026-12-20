//! Scene-level settings associated with the active Blender world.
use anyhow::Result;
use ba_blend::{Blend, Value};
use ba_scene_graph::Scene;
use std::fmt::Write;

// Add-on settings moved from ID.properties to ID.system_properties in 5.x.
// Keep lookup bounded independently of malformed cyclic IDProperty lists.
fn group<'a>(id: Value<'a>, name: &str) -> Option<Value<'a>> {
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| id.follow(field))
        .filter(|root| root.ty() == "IDProperty" && root.int("type") == 6)
        .find_map(|root| {
            root.list("data.group")
                .take(256)
                .find(|p| p.ty() == "IDProperty" && p.int("type") == 6 && p.string("name") == name)
        })
}

fn property(group: Option<Value<'_>>, name: &str) -> Option<f32> {
    let p = group?
        .list("data.group")
        .take(256)
        .find(|p| p.ty() == "IDProperty" && p.string("name") == name)?;
    let v = match p.int("type") {
        1 | 10 => p.int("data.val") as f32,
        2 => p.float("data.val"),
        8 => {
            let a = p.field("data.val")?.bytes();
            let b = p.field("data.val2")?.bytes();
            let bytes: [u8; 8] = [a, b].concat().try_into().ok()?;
            f64::from_bits(p.header().endian.u64(bytes)) as f32
        }
        _ => return None,
    };
    v.is_finite().then_some(v)
}

fn view(scene: &mut Scene, settings: Value<'_>) -> Result<()> {
    let transform = match settings.string("view_transform") {
        "Default" => "Standard",
        s @ ("AgX" | "Standard" | "Filmic" | "Khronos PBR Neutral") => s,
        _ => return Ok(()),
    };
    let look = settings.string("look");
    let suffix = match transform {
        "AgX" => look.strip_prefix("AgX - "),
        "Filmic" => Some(look),
        _ => None,
    };
    let valid = matches!(
        suffix,
        Some(
            "Very High Contrast"
                | "High Contrast"
                | "Medium High Contrast"
                | "Medium Low Contrast"
                | "Low Contrast"
                | "Very Low Contrast"
        )
    ) || matches!(
        look,
        "AgX - Punchy" | "AgX - Base Contrast" | "AgX - Greyscale"
    ) && transform == "AgX"
        || look == "Medium Contrast" && transform == "Filmic";
    scene.color.view = scene.resources.string(transform)?;
    scene.color.look = if valid {
        scene.resources.string(look)?
    } else {
        ba_scene_graph::NULL
    };
    let exposure = settings.float("exposure");
    let gamma = settings.float("gamma");
    if (-32.0..=32.0).contains(&exposure) {
        scene.color.exposure = exposure;
    }
    if gamma > 0. && gamma <= 5. {
        scene.color.gamma = gamma;
    }
    Ok(())
}

pub(super) fn interval(enabled: bool, width: f32, position: i64) -> [f32; 2] {
    if !enabled || !(0.0..=1024.).contains(&width) {
        return [0.; 2];
    }
    match position {
        1 => [0., width],
        2 => [-width, 0.],
        _ => [-0.5 * width, 0.5 * width],
    }
}

pub(super) fn apply(file: &Blend<'_>, scene: &mut Scene) -> Result<()> {
    if scene.provenance.contains("\ncycles-v1 ") {
        return Ok(());
    }
    let Some(source) = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
    else {
        return Ok(());
    };
    if let Some(settings) = source.field("view_settings") {
        view(scene, settings)?;
    }
    let world = source.follow("world");
    let visibility = world.and_then(|w| group(w, "cycles_visibility"));
    for (i, key) in ["camera", "diffuse", "glossy", "transmission", "scatter"]
        .iter()
        .enumerate()
    {
        if property(visibility, key) == Some(0.) {
            scene.world.visibility &= !(1 << i);
        }
    }
    // `blurfac` is the serialized name, even in 5.3 (dna_rename_defs.h).
    scene.render.shutter = interval(
        source.int("r.mode") & (1 << 14) != 0,
        source.float("r.blurfac"),
        source.int("r.motion_blur_position"),
    );

    // Record the numeric Cycles source profile with the Blender version.
    // BSG1 has no integrator fields. The worker accepts only this bounded,
    // versioned profile; sampling budgets, seed and display remain job-owned.
    let cycles = group(source, "cycles");
    let get = |name, default, max| {
        property(cycles, name)
            .filter(|v| (0.0..=max).contains(v))
            .unwrap_or(default)
    };
    let bounces = |name, default| get(name, default, 1024.) as u32;
    let w = world.and_then(|w| group(w, "cycles"));
    let sampling = property(w, "sampling_method").unwrap_or(1.);
    let resolution = if sampling == 2. {
        property(w, "sample_map_resolution")
            .filter(|v| (4.0..=8192.).contains(v))
            .unwrap_or(1024.) as u32
    } else {
        0
    };
    let tree_default = if file.header().version < 306 { 0. } else { 1. };
    write!(
        scene.provenance,
        "\ncycles-v1 {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
        bounces("max_bounces", 12.),
        bounces("diffuse_bounces", 4.),
        bounces("glossy_bounces", 4.),
        bounces("transmission_bounces", 12.),
        bounces("transparent_max_bounces", 8.),
        bounces("volume_bounces", 0.),
        get("sample_clamp_direct", 0., 1e8),
        get("sample_clamp_indirect", 10., 1e8),
        get("blur_glossy", 1., 100.),
        get("film_exposure", 1., 1e6),
        get("use_light_tree", tree_default, 1.) as u32,
        source.int("r.alphamode") & 1,
        u32::from(sampling != 0.),
        resolution
    )?;
    Ok(())
}
