//! A procedural environment asset carries parameters, not a baked panorama.
//! The worker builds the Cycles sky node so its sun disc remains available
//! to background importance sampling at the original angular resolution.
use super::{BlenderNode, Definition, Value, texture_definition};
use ba_blend::Blend;
use ba_scene_graph::{Scene, wire};

pub(super) fn environment(
    file: &Blend<'_>,
    node: &BlenderNode,
    scene: &mut Scene,
) -> Option<Definition> {
    let storage = file.get(node.old)?.follow("storage")?;
    if storage.ty() != "NodeTexSky" {
        return None;
    }
    let model = storage.int("sky_model");
    let [x, y, z] = storage.floats::<3>("sun_direction");
    let read = |key, default| storage.field(key).map_or(default, |v| v.float(""));
    let params = [
        x,
        y,
        z,
        read("turbidity", 2.2),
        read("ground_albedo", 0.3),
        read("sun_size", 0.009512),
        read("sun_intensity", 1.),
        read("sun_elevation", 0.),
        read("sun_rotation", 0.),
        read("altitude", 0.),
        read("air_density", 1.),
        read("dust_density", read("aerosol_density", 1.)),
        read("ozone_density", 1.),
    ];
    asset(scene, model, storage.int("sun_disc") != 0, params)
}

pub(super) fn material(file: &Blend<'_>, node: &BlenderNode) -> Option<Definition> {
    let storage = file.get(node.old)?.follow("storage")?;
    if storage.ty() != "NodeTexSky" {
        return None;
    }
    let sky_type = match storage.int("sky_model") {
        0 => "preetham",
        1 => "hosek_wilkie",
        2 => "single_scattering",
        3 => "multiple_scattering",
        _ => return None,
    };
    let [x, y, z] = storage.floats::<3>("sun_direction");
    let length = (x * x + y * y + z * z).sqrt();
    let sun_direction = if length > 0. {
        [x / length, y / length, z / length]
    } else {
        [0., 0., 1.]
    };
    let read = |key, default| storage.field(key).map_or(default, |v| v.float(""));
    Some(
        Definition::new("sky_texture")
            .input("Vector", "vector")
            .param("sky_type", Value::Enum(sky_type.into()))
            .param("sun_direction", Value::F3(sun_direction))
            .param("sun_disc", Value::Bool(storage.int("sun_disc") != 0))
            .param("sun_size", Value::F32(read("sun_size", 0.009512)))
            .param("sun_intensity", Value::F32(read("sun_intensity", 1.)))
            .param("sun_elevation", Value::F32(read("sun_elevation", 0.)))
            .param("sun_rotation", Value::F32(read("sun_rotation", 0.)))
            .param("altitude", Value::F32(read("altitude", 0.)))
            .param("air_density", Value::F32(read("air_density", 1.)))
            .param(
                "aerosol_density",
                Value::F32(read("dust_density", read("aerosol_density", 1.))),
            )
            .param("ozone_density", Value::F32(read("ozone_density", 1.)))
            .param("turbidity", Value::F32(read("turbidity", 2.2)))
            .param("ground_albedo", Value::F32(read("ground_albedo", 0.3)))
            .out("Color", "color"),
    )
}

pub(super) fn asset(
    scene: &mut Scene,
    model: i64,
    disc: bool,
    params: [f32; 13],
) -> Option<Definition> {
    let limits = [
        (-1e6, 1e6),
        (-1e6, 1e6),
        (-1e6, 1e6),
        (1., 10.),
        (0., 1.),
        (0., std::f32::consts::TAU),
        (0., 1e8),
        (-1e6, 1e6),
        (-1e6, 1e6),
        (0., 1e5),
        (0., 1000.),
        (0., 1000.),
        (0., 1000.),
    ];
    if !(0..=3).contains(&model)
        || params
            .iter()
            .zip(limits)
            .any(|(v, (lo, hi))| !(lo..=hi).contains(v))
    {
        return None;
    }
    let mut bytes = b"BASKY001".to_vec();
    bytes.extend_from_slice(&(model as u32).to_le_bytes());
    bytes.extend_from_slice(&u32::from(disc).to_le_bytes());
    for p in params {
        bytes.extend_from_slice(&if p == 0. { 0f32 } else { p }.to_le_bytes());
    }
    let h = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    scene
        .assets
        .0
        .entry(h[..16].try_into().unwrap())
        .or_insert(bytes);
    Some(texture_definition(true, h, "Linear", None, None))
}
