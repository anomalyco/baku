//! Scene-level settings associated with the active Blender 5.0+ world.
use anyhow::Result;
use ba_data_abi::blend::{Blend, Value};
use ba_data_abi::scene_graph::{Scene, wire};
use std::cell::Cell;
use std::fmt::Write;

thread_local! {
    static DENOISE_USE_GPU_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

pub(crate) fn with_denoise_use_gpu_override<T>(
    value: Option<bool>,
    run: impl FnOnce() -> T,
) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            DENOISE_USE_GPU_OVERRIDE.set(self.0);
        }
    }
    let prev = DENOISE_USE_GPU_OVERRIDE.replace(value);
    let _guard = Guard(prev);
    run()
}

// Add-on settings reside in ID.system_properties (or ID.properties) in 5.x.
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
            f64::from_bits(u64::from_le_bytes(bytes)) as f32
        }
        _ => return None,
    };
    v.is_finite().then_some(v)
}

/// Complete Blender 5.3 color-management view settings extracted from a scene,
/// including display device, view transform, look, exposure, gamma, white
/// balance, and baked `BAVIEW01` curve mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneColorSettings {
    pub display: String,
    pub view: String,
    pub look: String,
    pub exposure: f32,
    pub gamma: f32,
    pub use_curve_mapping: bool,
    pub use_white_balance: bool,
    pub white_balance_temperature: f32,
    pub white_balance_tint: f32,
    pub view_curves_baview01: Option<Vec<u8>>,
}

impl Default for SceneColorSettings {
    fn default() -> Self {
        Self {
            display: "sRGB".to_owned(),
            view: "AgX".to_owned(),
            look: "None".to_owned(),
            exposure: 0.0,
            gamma: 1.0,
            use_curve_mapping: false,
            use_white_balance: false,
            white_balance_temperature: 6500.0,
            white_balance_tint: 10.0,
            view_curves_baview01: None,
        }
    }
}

/// Extract full Blender 5.3 color-management settings from the active scene.
pub fn extract_color_settings(file: &Blend<'_>) -> SceneColorSettings {
    let mut out = SceneColorSettings::default();
    let Some(source) = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
    else {
        return out;
    };
    let display = source
        .field("display_settings")
        .map(|d| d.string("display_device"))
        .unwrap_or("");
    if !display.is_empty() {
        out.display = display.to_owned();
    }
    if let Some(settings) = source.field("view_settings") {
        let transform = match settings.string("view_transform") {
            "Default" => "Standard",
            s => s,
        };
        if !transform.is_empty() {
            out.view = transform.to_owned();
        }
        let look = settings.string("look");
        out.look = if look.is_empty() {
            "None".to_owned()
        } else {
            look.to_owned()
        };
        let exposure = settings.float("exposure");
        if exposure.is_finite() {
            out.exposure = exposure;
        }
        let gamma = settings.float("gamma");
        if gamma > 0.0 && gamma.is_finite() {
            out.gamma = gamma;
        }
        let flag = settings.int("flag");
        out.use_curve_mapping = flag & (1 << 0) != 0;
        out.use_white_balance = flag & (1 << 2) != 0;
        if let Some(temp_field) = settings.field("temperature") {
            let temp = temp_field.float("");
            if temp.is_finite() && temp > 0.0 {
                out.white_balance_temperature = temp;
            }
        }
        if let Some(tint_field) = settings.field("tint") {
            let tint = tint_field.float("");
            if tint.is_finite() {
                out.white_balance_tint = tint;
            }
        }
        if out.use_curve_mapping {
            out.view_curves_baview01 = super::world_view::bake_bytes(file);
        }
    }
    out
}

fn view(scene: &mut Scene, settings: Value<'_>) -> Result<()> {
    let transform = match settings.string("view_transform") {
        "Default" => "Standard",
        s => s,
    };
    if !transform.is_empty() {
        scene.color.view = scene.resources.string(transform)?;
    }
    let look = settings.string("look");
    scene.color.look = if look.is_empty() || look == "None" {
        ba_data_abi::scene_graph::NULL
    } else {
        scene.resources.string(look)?
    };
    let exposure = settings.float("exposure");
    if exposure.is_finite() {
        scene.color.exposure = exposure;
    }
    let gamma = settings.float("gamma");
    if gamma > 0.0 && gamma.is_finite() {
        scene.color.gamma = gamma;
    }
    Ok(())
}

pub(super) fn interval(enabled: bool, width: f32, position: i64) -> [f32; 2] {
    if !enabled || !(width.is_finite() && width >= 0.0) {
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
    cycles: &dyn Fn(&str) -> Option<f32>,
    world_cycles: &dyn Fn(&str) -> Option<f32>,
    world_ao: Option<(Option<f32>, Option<f32>)>,
    alphamode: i64,
) -> IntegratorProfile {
    let nonneg = |name: &str, default: f32| {
        cycles(name)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(default)
    };
    let bounces = |name: &str, default: f32| {
        cycles(name)
            .filter(|v| v.is_finite() && (0.0..i32::MAX as f32).contains(v))
            .unwrap_or(default) as u32
    };
    let sampling = match world_cycles("sampling_method") {
        Some(v) if (0.0..=2.0).contains(&v) => v,
        _ => 1.,
    };
    let map_resolution = if sampling == 2. {
        world_cycles("sample_map_resolution")
            .filter(|v| v.is_finite() && *v >= 4.0)
            .map(|v| v as u32)
            .filter(|w| {
                let w = i128::from(*w);
                (w + 1) * (w / 2) <= i128::from(i32::MAX)
            })
            .unwrap_or(1024)
    } else {
        0
    };
    let direct = nonneg("sample_clamp_direct", 0.);
    let indirect = nonneg("sample_clamp_indirect", 10.);
    let blur = nonneg("blur_glossy", 1.);
    let volume = bounces("volume_bounces", 0.);
    let fast_gi = cycles("use_fast_gi").is_some_and(|v| v != 0.);
    let ao_bounces = cycles("ao_bounces_render")
        .filter(|v| v.is_finite() && (0.0..i32::MAX as f32).contains(v))
        .map_or(1, |v| v as u32);
    let fast_gi_method = cycles("fast_gi_method")
        .filter(|v| matches!(v, 0. | 1.))
        .unwrap_or(0.) as u32;
    let (ao_energy, ao_distance) = match world_ao {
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
        exposure: nonneg("film_exposure", 1.),
        light_tree: cycles("use_light_tree").map_or(1, |v| u32::from(v != 0.0)),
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
    let display = source
        .field("display_settings")
        .map(|d| d.string("display_device"))
        .unwrap_or("");
    if !display.is_empty() {
        scene.color.display = scene.resources.string(display)?;
    }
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

    let cycles = group(source, "cycles");
    let world_cycles = world.and_then(|w| group(w, "cycles"));
    let world_ao = world.map(|w| {
        (
            w.field("aoenergy").map(|_| w.float("aoenergy")),
            w.field("aodist").map(|_| w.float("aodist")),
        )
    });
    let profile = integrator_profile(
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

    let canon = |v: f32| if v == 0.0 { 0.0f32 } else { v };
    let flag = |name: &str, default: bool, bit: u32| {
        u32::from(property(cycles, name).map_or(default, |v| v != 0.0)) << bit
    };
    let flags = flag("use_adaptive_sampling", true, 0)
        | flag("use_pixel_jitter", false, 1)
        | flag("auto_scrambling_distance", false, 2)
        | flag("film_transparent_glass", false, 3)
        | flag("use_animated_seed", false, 4);
    let adaptive_threshold = property(cycles, "adaptive_threshold")
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.01);
    let adaptive_min_samples = property(cycles, "adaptive_min_samples")
        .filter(|v| v.is_finite() && (0.0..=i32::MAX as f32).contains(v))
        .unwrap_or(0.0) as u32;
    let adaptive_min_samples = adaptive_min_samples.min(i32::MAX as u32);
    let min_bounce = property(cycles, "min_light_bounces")
        .filter(|v| v.is_finite() && (0.0..i32::MAX as f32).contains(v))
        .unwrap_or(0.0) as u32;
    let transparent_min_bounce = property(cycles, "min_transparent_bounces")
        .filter(|v| v.is_finite() && (0.0..i32::MAX as f32).contains(v))
        .unwrap_or(0.0) as u32;
    let sampling_pattern = property(cycles, "sampling_pattern")
        .filter(|v| (0.0..=5.0).contains(v))
        .map_or(5, |v| v as u32);
    let scrambling_distance = property(cycles, "scrambling_distance")
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(1.0);
    let film_transparent_roughness = property(cycles, "film_transparent_roughness")
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.1);
    let denoiser_type = property(cycles, "denoiser").map_or(0, |v| {
        let n = v as u32;
        if matches!(n, 0 | 2 | 4 | 8) { n } else { 0 }
    });
    let denoise_use_gpu = match DENOISE_USE_GPU_OVERRIDE.get() {
        Some(false) => 1u8,
        Some(true) => 2u8,
        None => match property(cycles, "denoising_use_gpu") {
            None => 0u8,
            Some(0.0) => 1,
            Some(_) => 2,
        },
    };
    let denoiser_prefilter = property(cycles, "denoising_prefilter")
        .filter(|v| (1.0..=3.0).contains(v))
        .map_or(3, |v| v as u8);
    let denoiser_quality = property(cycles, "denoising_quality")
        .filter(|v| (1.0..=3.0).contains(v))
        .map_or(1, |v| v as u8);
    let denoiser_input_passes = property(cycles, "denoising_input_passes")
        .filter(|v| (1.0..=3.0).contains(v))
        .map_or(3, |v| v as u8);
    let dither_intensity = source
        .field("r.dither_intensity")
        .map(|f| f.float(""))
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(1.0);
    let pixel_aspect_x = source
        .field("r.xasp")
        .map(|f| f.float(""))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let pixel_aspect_y = source
        .field("r.yasp")
        .map(|f| f.float(""))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let world_use_shadows = property(world_cycles, "use_shadows").is_none_or(|v| v != 0.0);
    let world_use_caustics = property(world_cycles, "is_caustics_light").is_some_and(|v| v != 0.0);
    let world_max_bounces = property(world_cycles, "max_bounces")
        .filter(|v| v.is_finite() && *v >= 0.0 && (*v as f64) < i32::MAX as f64)
        .map_or(1024u32, |v| v as u32);
    let cam_data = source
        .follow("camera")
        .and_then(|ob| ob.follow("data"))
        .filter(|d| d.ty() == "Camera");
    let cam_is_pano = cam_data.is_some_and(|c| c.int("type") == 2);
    let pano_type = if cam_is_pano {
        cam_data
            .and_then(|c| c.field("panorama_type"))
            .map(|f| f.int(""))
            .filter(|v| (0..=6).contains(v))
            .unwrap_or(2) as u8
    } else {
        0u8
    };
    let fisheye_fov = cam_data
        .and_then(|c| c.field("fisheye_fov"))
        .map(|f| f.float(""))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(std::f32::consts::PI);
    let fisheye_lens = cam_data
        .and_then(|c| c.field("fisheye_lens"))
        .map(|f| f.float(""))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(10.5);
    let need_v2 = canon(pixel_aspect_x) != 1.0
        || canon(pixel_aspect_y) != 1.0
        || !world_use_shadows
        || world_use_caustics
        || world_max_bounces != 1024
        || cam_is_pano;
    let display_device = if display == "sRGB" { "" } else { display };
    let defaults = !need_v2
        && flags == 0
        && canon(adaptive_threshold) == 0.01
        && adaptive_min_samples == 0
        && min_bounce == 0
        && transparent_min_bounce == 0
        && matches!(sampling_pattern, 1 | 2)
        && canon(scrambling_distance) == 1.0
        && canon(film_transparent_roughness) == 0.1
        && denoiser_type == 0
        && denoise_use_gpu == 0
        && denoiser_prefilter == 3
        && denoiser_quality == 1
        && denoiser_input_passes == 3
        && canon(dither_intensity) == 0.0
        && display_device.is_empty();
    if !defaults {
        let mut data = b"BACYC001".to_vec();
        data.extend((if need_v2 { 2u32 } else { 1u32 }).to_le_bytes());
        data.extend(flags.to_le_bytes());
        data.extend(canon(adaptive_threshold).to_le_bytes());
        data.extend(adaptive_min_samples.to_le_bytes());
        data.extend(min_bounce.to_le_bytes());
        data.extend(transparent_min_bounce.to_le_bytes());
        data.extend(sampling_pattern.to_le_bytes());
        data.extend(canon(scrambling_distance).to_le_bytes());
        data.extend(canon(film_transparent_roughness).to_le_bytes());
        data.extend(denoiser_type.to_le_bytes());
        data.push(denoise_use_gpu);
        data.push(denoiser_prefilter);
        data.push(denoiser_quality);
        data.push(denoiser_input_passes);
        data.extend(canon(dither_intensity).to_le_bytes());
        data.extend((display_device.len() as u32).to_le_bytes());
        data.extend(display_device.as_bytes());
        if need_v2 {
            data.extend(canon(pixel_aspect_x).to_le_bytes());
            data.extend(canon(pixel_aspect_y).to_le_bytes());
            let world_flags = u8::from(world_use_shadows) | (u8::from(world_use_caustics) << 1);
            data.push(world_flags);
            data.extend(world_max_bounces.to_le_bytes());
            data.push(u8::from(cam_is_pano));
            data.push(pano_type);
            data.extend(canon(fisheye_fov).to_le_bytes());
            data.extend(canon(fisheye_lens).to_le_bytes());
        }
        let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
        scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
    }
    Ok(())
}
