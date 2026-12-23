//! Direct geometry entry points for hosts without a script VM.
use super::*;
use crate::{Document, boolean, modifiers};

pub fn lathe(profile: &[[f32; 2]], segments: usize, closed: bool) -> Result<Geometry> {
    ensure!(segments >= 3 && profile.len() >= 2, "invalid revolution");
    solids::build(
        "revolve",
        &[json!(profile)],
        &json!({"segs":segments,"closed":closed}),
    )
}

pub fn sweep(profile: &[[f32; 2]], path: &[[f32; 3]]) -> Result<Geometry> {
    sweep::build("sweep", &[json!(profile), json!(path)], &Value::Null)
}

pub fn bevel(g: &Geometry, width: f32, segments: usize) -> Result<Geometry> {
    ensure!(
        width.is_finite() && width > 0. && segments > 0,
        "invalid bevel"
    );
    if round::is_box(g) {
        let n = segments as u128;
        ensure!(
            4 * (n + 1) * (n + 2) <= u32::MAX as u128,
            "bevel vertex indices exceed u32"
        );
        round::rounded(g, width, segments)
    } else {
        edges::apply(g, "all", width, segments)
    }
}

pub fn mirror(g: &Geometry, axis: &str, about: f32) -> Result<Geometry> {
    modify::mirror_pair(g, &[json!(axis)], &json!({"about":about}))
}

pub fn boolean(a: &Geometry, b: &Geometry, op: &str) -> Result<Geometry> {
    boolean::combine(
        a,
        b,
        match op {
            "union" => "add",
            "difference" => "cut",
            "intersect" => "intersect",
            _ => anyhow::bail!("expected union, difference or intersect"),
        },
    )
}

pub fn subsurf(g: &Geometry, levels: u32) -> Result<Geometry> {
    modifiers::subdivide(g, levels)
}

pub fn displace(g: Geometry, strength: f32, scale: f32, depth: u32) -> Result<Geometry> {
    ensure!(
        strength.is_finite() && scale.is_finite() && scale > 0.,
        "invalid displacement"
    );
    let mut doc = Document {
        meshes: vec![Object {
            name: "Surface".into(),
            geometry: g,
            ..Default::default()
        }],
        ..Default::default()
    };
    modifiers::apply(
        &mut doc,
        "Surface",
        &json!({
            "type":"DISPLACE", "strength":strength, "direction":"Z", "mid_level":0.5,
            "texture":{"type":"CLOUDS", "noise_scale":scale, "noise_depth":depth}
        }),
    )?;
    Ok(doc.meshes.remove(0).geometry)
}

pub fn clearance(a: &Geometry, b: &Geometry) -> f32 {
    let (a0, a1) = bounds(a);
    let (b0, b1) = bounds(b);
    qa::aabb_gap(a0, a1, b0, b1)
}
