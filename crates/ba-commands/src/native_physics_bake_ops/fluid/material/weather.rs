//! The RN03 pane is a single open surface. Its two interpolated POINT
//! fields are independent: a wiped path can be clear and still wet.
use super::{
    BeerLambertLiquidShader, Builder, Handle, NativeEngine, Result, mist_coverage, rain_graph,
    shadows, unit_scale,
};
use ba_fluid_gpu::precipitation::{Substrate, SurfaceDrops, SurfaceWeather};
use glam::Vec3;

#[derive(serde::Serialize)]
struct Finish {
    roughness: [f32; 2],
    wet_gain: f32,
    coat: f32,
    grain_m: f32,
    relief_m: f32,
    brush: Option<[f32; 3]>,
}

#[derive(serde::Serialize)]
struct Film {
    ior: f32,
    tint: [f32; 3],
    roughness: f32,
    height_m: f32,
}

pub(super) fn pane(
    engine: &mut NativeEngine,
    cfg: &SurfaceDrops,
    weather: &SurfaceWeather,
    look: &BeerLambertLiquidShader,
) -> Result<String> {
    let (label, finish) = match weather.substrate {
        Substrate::Glass => {
            return rain_graph(
                engine,
                7,
                "glass",
                &(cfg.mist, look.ior, cfg.roughness),
                |b| Ok((glass(b, cfg.mist, look.ior, cfg.roughness)?, None)),
            );
        }
        Substrate::Paint => (
            "paint",
            Finish {
                roughness: [0.30, 0.15],
                wet_gain: 0.76,
                coat: 1.0,
                grain_m: 0.0018,
                relief_m: 0.000004,
                brush: None,
            },
        ),
        Substrate::Porous => (
            "porous",
            Finish {
                roughness: [0.82, 0.49],
                wet_gain: 0.38,
                coat: 0.48,
                grain_m: 0.0026,
                relief_m: 0.00012,
                brush: None,
            },
        ),
        Substrate::Metal => (
            "brushed metal",
            Finish {
                roughness: [0.43, 0.25],
                wet_gain: 0.90,
                coat: 1.0,
                grain_m: 0.016,
                relief_m: 0.000005,
                brush: Some(brush_axis(cfg)),
            },
        ),
    };
    let scale = unit_scale(engine);
    let [nx, ny] = weather.resolution;
    let pitch = (cfg.width_m / (nx - 1) as f32).min(cfg.height_m / (ny - 1) as f32);
    let film = Film {
        ior: look.ior,
        tint: look.transmittance(0.0001),
        roughness: cfg.roughness.hypot(0.08).min(0.2),
        // The mesh already carries the smooth film normal. Bound extra
        // relief at the contact line below the width of the glossy lobe.
        height_m: (0.006 * pitch).min(0.000012),
    };
    rain_graph(
        engine,
        6,
        label,
        &(&finish, &film, weather.albedo, scale),
        |b| {
            let body = solid(b, &finish, &film, weather.albedo, scale)?;
            Ok((body, None))
        },
    )
}

/// V is constant on the cylinder. For a sampled surface, use a V edge
/// near the centre as the brushing reference in object space.
fn brush_axis(cfg: &SurfaceDrops) -> [f32; 3] {
    let Some(chart) = &cfg.chart else {
        return cfg.tangent_v;
    };
    let [nx, ny] = chart.resolution.map(|n| n as usize);
    let i = nx / 2 + (ny / 2 - 1) * nx;
    (Vec3::from(chart.points[i + nx]) - Vec3::from(chart.points[i]))
        .normalize()
        .to_array()
}

/// Keep the grain fixed in the mesher's metre coordinates. Generated
/// coordinates would breathe with the changing bounds of the cap layer.
fn texture(b: &mut Builder<'_>, grain_m: f32, brush: Option<[f32; 3]>, x: f32) -> Result<Handle> {
    let coords = b.tex_coord(x - 780.0, -80.0)?;
    let mut point_node = coords;
    let mut point_out = "Object";
    if let Some(axis) = brush {
        let project = b.vector_math("PROJECT", x - 530.0, -80.0)?;
        b.link_named_at(point_node, point_out, project, 0)?;
        b.vector_at(project, 1, axis)?;
        let stretch = b.vector_math("MULTIPLY_ADD", x - 270.0, -80.0)?;
        b.connect(project, 0, stretch, 0)?;
        b.vector_at(stretch, 1, [31.0; 3])?;
        b.link_named_at(point_node, point_out, stretch, 2)?;
        point_node = stretch;
        point_out = "Vector";
    }
    let noise = b.noise(grain_m.recip(), 2.0, x, -80.0)?;
    b.link_named(point_node, point_out, noise, "Vector")?;
    Ok(noise)
}

fn response(
    b: &mut Builder<'_>,
    wet: Handle,
    [dry, full]: [f32; 2],
    x: f32,
    y: f32,
) -> Result<Handle> {
    let value = b.math("MULTIPLY_ADD", x, y)?;
    b.connect(wet, 2, value, 0)?;
    b.constant(value, 1, full - dry)?;
    b.constant(value, 2, dry)?;
    Ok(value)
}

/// Add a small, centred variation to the lobe, never to the clearing
/// mask. The roughness floor keeps subpixel highlights well conditioned.
fn roughness(
    b: &mut Builder<'_>,
    wet: Handle,
    noise: Handle,
    range: [f32; 2],
    x: f32,
) -> Result<Handle> {
    let base = response(b, wet, range.map(|r| r - 0.09), x - 250.0, 340.0)?;
    let grain = b.math("MULTIPLY_ADD", x, 340.0)?;
    b.connect(noise, 0, grain, 0)?;
    b.constant(grain, 1, 0.18)?;
    b.connect(base, 0, grain, 2)?;
    Ok(grain)
}

fn glass(b: &mut Builder<'_>, mist: f32, ior: f32, roughness_floor: f32) -> Result<Handle> {
    let wet = b.attribute("rain_wet", -2250.0, 350.0)?;
    let noise = texture(b, 0.008, None, -2090.0)?;
    let rough = roughness(b, wet, noise, [0.49, 0.30], -1510.0)?;
    let fog = b.principled_node("Principled BSDF", -1210.0, 110.0)?;
    b.flag(fog, "Thin Wall", true)?;
    b.scalar(fog, "IOR", 1.333)?;
    b.scalar(fog, "Transmission Weight", 1.0)?;
    b.link(rough, 0, fog, "Roughness")?;
    b.rgb(fog, "Base Color", [1.0, 0.93, 0.84])?;

    // A broad warm shoulder spreads real backlights around the forward
    // lobe. No emission or volume on the mesh shared with closed lenses.
    let halo = b.translucent_bsdf(-910.0, 190.0)?;
    b.rgb(halo, "Color", [1.0, 0.74, 0.52])?;
    let veil = b.mix_shader(fog, halo, -660.0, 240.0)?;
    b.scalar(veil, "Fac", 0.10)?;
    // A newly cleared path still reflects a narrow highlight. As the film
    // dries, return to the transparent proxy over the actual windshield.
    let air = b.transparent_bsdf(-1220.0, 790.0)?;
    let film = b.principled_node("Principled BSDF", -1220.0, 590.0)?;
    b.flag(film, "Thin Wall", true)?;
    b.scalar(film, "IOR", ior)?;
    b.scalar(film, "Roughness", roughness_floor.hypot(0.055).min(0.22))?;
    b.scalar(film, "Transmission Weight", 1.0)?;
    b.rgb(film, "Base Color", [1.0; 3])?;
    let clear = b.mix_shader(air, film, -660.0, 550.0)?;
    b.link(wet, 2, clear, "Fac")?;
    let coverage = mist_coverage(b, mist, -900.0, 900.0)?;
    let pane = b.mix_shader(clear, veil, -390.0, 400.0)?;
    b.link(coverage, 0, pane, "Fac")?;
    shadows(b, pane, [1.0; 3])
}

fn bump(b: &mut Builder<'_>, source: Handle, distance: f32, y: f32) -> Result<Handle> {
    let bump = b.bump(-310.0, y)?;
    b.scalar(bump, "Distance", distance)?;
    b.scalar(bump, "Filter Width", 1.0)?;
    b.link(source, 0, bump, "Height")?;
    Ok(bump)
}

fn solid(
    b: &mut Builder<'_>,
    finish: &Finish,
    film: &Film,
    albedo: [f32; 3],
    scale: f32,
) -> Result<Handle> {
    let wet = b.attribute("rain_wet", -1510.0, 810.0)?;
    let body = b.principled_node("Principled BSDF", 60.0, 520.0)?;
    let tint = b.mix_rgb("MIX", -310.0, 890.0)?;
    b.rgb(tint, "Color1", albedo)?;
    b.rgb(tint, "Color2", albedo.map(|c| c * finish.wet_gain))?;
    b.link(wet, 2, tint, "Fac")?;
    b.link(tint, 0, body, "Base Color")?;
    let noise = texture(b, finish.grain_m, finish.brush, -1300.0)?;
    let rough = roughness(b, wet, noise, finish.roughness, -680.0)?;
    b.link(rough, 0, body, "Roughness")?;
    let base = bump(b, noise, finish.relief_m / scale, 10.0)?;
    b.link(base, 0, body, "Normal")?;
    if let Some(axis) = finish.brush {
        b.scalar(body, "Metallic", 1.0)?;
        b.scalar(body, "Anisotropic", 0.78)?;
        let tangent = b.vector_transform("VECTOR", "OBJECT", "WORLD", -310.0, -340.0)?;
        b.vector(tangent, "Vector", axis)?;
        b.link(tangent, 0, body, "Tangent")?;
    } else {
        // As the air/liquid coat grows, the buried dielectric sees liquid
        // instead of air. Avoid adding two full air-interface reflections.
        let ior = response(b, wet, [1.50, 1.50 / film.ior], -310.0, 340.0)?;
        b.link(ior, 0, body, "IOR")?;
    }
    b.scalar(body, "Coat IOR", film.ior)?;
    b.rgb(body, "Coat Tint", film.tint)?;
    let coat = response(b, wet, [0.0, finish.coat], -630.0, -540.0)?;
    let gloss = response(b, wet, [0.28, film.roughness], -310.0, -770.0)?;
    b.link(coat, 0, body, "Coat Weight")?;
    b.link(gloss, 0, body, "Coat Roughness")?;

    // A rounded meniscus: zero slope on both plateaus, with a changing
    // normal only where the film thins. Leave the base relief underneath.
    let profile = b.map_range("SMOOTHERSTEP", true, [0.0, 1.0, 0.0, 1.0], -690.0, -1060.0)?;
    b.link(wet, 2, profile, "Value")?;
    let meniscus = bump(b, profile, film.height_m / scale, -1060.0)?;
    b.link(meniscus, 0, body, "Coat Normal")?;
    Ok(body)
}
