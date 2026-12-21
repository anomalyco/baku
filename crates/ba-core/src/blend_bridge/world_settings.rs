//! Scene-level settings associated with the active Blender world.
use anyhow::Result;
use ba_blend::{Blend, Value};
use ba_scene_graph::Scene;
use std::fmt::Write;

// Add-on settings moved from ID.properties to ID.system_properties in 5.x.
// Value::list() detects malformed cyclic IDProperty lists.
fn group<'a>(id: Value<'a>, name: &str) -> Option<Value<'a>> {
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| id.follow(field))
        .filter(|root| root.ty() == "IDProperty" && root.int("type") == 6)
        .find_map(|root| {
            root.list("data.group")
                .find(|p| p.ty() == "IDProperty" && p.int("type") == 6 && p.string("name") == name)
        })
}

fn property(group: Option<Value<'_>>, name: &str) -> Option<f32> {
    let p = group?
        .list("data.group")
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

pub(in crate::blend_bridge) struct IntegratorProfile {
    pub total: u32,
    pub diffuse: u32,
    pub glossy: u32,
    pub transmission: u32,
    pub transparent: u32,
    pub volume: u32,
    pub direct: f32,
    pub indirect: f32,
    pub blur: f32,
    pub exposure: f32,
    pub light_tree: u32,
    pub alphamode: u32,
    pub world_mis: u32,
    pub map_resolution: u32,
    pub fast_gi: u32,
    pub ao_bounces: u32,
    pub fast_gi_method: u32,
    pub ao_energy: f32,
    pub ao_distance: f32,
}

pub(in crate::blend_bridge) fn integrator_profile(
    version: (u16, i64),
    simplify: bool,
    cycles: &dyn Fn(&str) -> Option<f32>,
    world_cycles: &dyn Fn(&str) -> Option<f32>,
    world_ao: Option<(Option<f32>, Option<f32>)>,
    alphamode: i64,
) -> IntegratorProfile {
    let get = |name: &str, default: f32, max: f32| {
        cycles(name)
            .filter(|v| (0.0..=max).contains(v))
            .unwrap_or(default)
    };
    let bounces = |name: &str, default: f32| get(name, default, 1024.) as u32;
    let sampling = match world_cycles("sampling_method") {
        Some(v) if (0.0..=2.0).contains(&v) => v,
        _ if version <= (279, 4) || ((280, 0)..=(280, 18)).contains(&version) => {
            if world_cycles("sample_as_light") != Some(0.) {
                2.
            } else {
                0.
            }
        }
        _ => 1.,
    };
    let map_default = if version <= (276, 9) { 256. } else { 1024. };
    let map_resolution = if sampling == 2. {
        world_cycles("sample_map_resolution")
            .filter(|v| (4.0..=8192.).contains(v))
            .unwrap_or(map_default) as u32
    } else {
        0
    };
    let tree_default = if version <= (305, 3) { 0. } else { 1. };
    let mut clamp_direct = cycles("sample_clamp_direct");
    let mut clamp_indirect = cycles("sample_clamp_indirect");
    if version <= (270, 0)
        && clamp_direct.is_none()
        && clamp_indirect.is_none()
        && let Some(v) = cycles("sample_clamp").filter(|v| *v != 0.)
    {
        clamp_direct = Some(v);
        clamp_indirect = Some(v);
    }
    let clamp =
        |v: Option<f32>, default: f32| v.filter(|v| (0.0..=1e8).contains(v)).unwrap_or(default);
    let direct = clamp(clamp_direct, 0.);
    let indirect = clamp(clamp_indirect, if version <= (279, 0) { 0. } else { 10. });
    let blur = get(
        "blur_glossy",
        if version <= (279, 0) { 0. } else { 1. },
        100.,
    );
    let volume = bounces("volume_bounces", if version <= (271, 0) { 1. } else { 0. });
    let mut fast_gi = cycles("use_fast_gi").is_some_and(|v| v != 0.);
    let legacy_ao_bounces = cycles("ao_bounces")
        .filter(|v| (0.0..=1024.).contains(v))
        .map_or(0, |v| v as u32);
    let legacy_ao_render = cycles("ao_bounces_render")
        .filter(|v| (0.0..=1024.).contains(v))
        .map_or(0, |v| v as u32);
    let ao_bounces = if version <= (293, 16) {
        if simplify && (legacy_ao_bounces != 0 || legacy_ao_render != 0) {
            fast_gi = true;
            legacy_ao_render
        } else {
            1
        }
    } else {
        cycles("ao_bounces_render")
            .filter(|v| (0.0..=1024.).contains(v))
            .map_or(1, |v| v as u32)
    };
    let fast_gi_method = cycles("fast_gi_method")
        .filter(|v| matches!(v, 0. | 1.))
        .unwrap_or(0.) as u32;
    let (mut ao_energy, mut ao_distance) = match world_ao {
        Some((energy, distance)) => (
            energy
                .filter(|v| v.is_finite() && (0.0..=2_147_483_647.).contains(v))
                .unwrap_or(1.),
            distance
                .filter(|v| v.is_finite() && *v >= 0.)
                .unwrap_or(10.),
        ),
        None => (0., 10.),
    };
    if world_ao.is_some() && version.0 <= 232 {
        if ao_distance == 0. {
            ao_distance = 10.;
        }
        if ao_energy == 0. {
            ao_energy = 1.;
        }
    }
    IntegratorProfile {
        total: bounces("max_bounces", 12.),
        diffuse: bounces("diffuse_bounces", 4.),
        glossy: bounces("glossy_bounces", 4.),
        transmission: bounces("transmission_bounces", 12.),
        transparent: bounces("transparent_max_bounces", 8.),
        volume,
        direct,
        indirect,
        blur,
        exposure: get("film_exposure", 1., 1e6),
        light_tree: get("use_light_tree", tree_default, 1.) as u32,
        alphamode: (alphamode & 1) as u32,
        world_mis: u32::from(sampling != 0.),
        map_resolution,
        fast_gi: u32::from(fast_gi),
        ao_bounces,
        fast_gi_method,
        ao_energy,
        ao_distance,
    }
}

pub(in crate::blend_bridge) fn apply(file: &Blend<'_>, scene: &mut Scene) -> Result<()> {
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
    let version = (
        file.header().version,
        file.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    );
    let cycles = group(source, "cycles");
    let world_cycles = world.and_then(|w| group(w, "cycles"));
    let world_ao = world.map(|w| {
        (
            w.field("aoenergy").map(|_| w.float("aoenergy")),
            w.field("aodist").map(|_| w.float("aodist")),
        )
    });
    let profile = integrator_profile(
        version,
        source.int("r.mode") & (1 << 24) != 0,
        &|name| property(cycles, name),
        &|name| property(world_cycles, name),
        world_ao,
        source.int("r.alphamode"),
    );
    write!(
        scene.provenance,
        "\ncycles-v1 {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
        profile.total,
        profile.diffuse,
        profile.glossy,
        profile.transmission,
        profile.transparent,
        profile.volume,
        profile.direct,
        profile.indirect,
        profile.blur,
        profile.exposure,
        profile.light_tree,
        profile.alphamode,
        profile.world_mis,
        profile.map_resolution,
        profile.fast_gi,
        profile.ao_bounces,
        profile.fast_gi_method,
        profile.ao_energy,
        profile.ao_distance
    )?;
    Ok(())
}
