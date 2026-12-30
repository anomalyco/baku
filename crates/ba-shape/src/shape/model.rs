//! Direct geometry entry points for hosts without a script VM.
use super::*;
use crate::{Document, boolean, modifiers};

pub fn lathe(profile: &[[f32; 2]], segments: usize, closed: bool) -> Result<Geometry> {
    ensure!(segments >= 3, "segments is {segments} | fix: pass 3 or more");
    solids::revolve(profile.to_vec(), segments, closed, 0, 0.)
}

pub fn sweep(profile: &[[f32; 2]], path: &[[f32; 3]]) -> Result<Geometry> {
    sweep::build("sweep", &[json!(profile), json!(path)], &Value::Null)
}

pub fn bevel(g: &Geometry, width: f32, segments: usize) -> Result<Geometry> {
    ensure!(
        width.is_finite() && width > 0. && segments > 0,
        "the bevel has width {width} and {segments} segments | fix: pass a width above 0 and 1 or more segments"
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
            _ => anyhow::bail!("boolean \"{op}\" does not exist | fix: use baku.UNION, baku.DIFFERENCE or baku.INTERSECT"),
        },
    )
}

pub fn subsurf(g: &Geometry, levels: u32) -> Result<Geometry> {
    modifiers::subdivide(g, levels)
}

pub fn displace(g: Geometry, strength: f32, scale: f32, depth: u32) -> Result<Geometry> {
    ensure!(
        strength.is_finite() && scale.is_finite() && scale > 0.,
        "the displacement has strength {strength} and scale {scale} | fix: pass a finite strength and a scale above 0"
    );
    let mut doc = Document {
        meshes: vec![Object {
            name: "Surface".into(),
            geometry: g,
            ..Default::default()
        }],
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
    aabb_gap(a0, a1, b0, b1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_outline_points_make_the_same_mesh() {
        let turned = lathe(&[[0.1, 0.], [0.2, 0.1], [0.1, 0.4]], 24, false).unwrap();
        let repeated = lathe(&[[0.1, 0.], [0.2, 0.1], [0.2, 0.1], [0.1, 0.4]], 24, false).unwrap();
        assert_eq!(turned.positions, repeated.positions);
        assert_eq!(turned.indices, repeated.indices);

        let path = [[0., 0., 0.], [0., 0.1, 0.5]];
        let swept = sweep(&[[0., 0.], [0.05, 0.], [0.05, 0.05]], &path).unwrap();
        let repeated = sweep(&[[0., 0.], [0.05, 0.], [0.05, 0.], [0.05, 0.05], [0., 0.]], &path).unwrap();
        assert_eq!(swept.positions, repeated.positions);
        assert_eq!(swept.indices, repeated.indices);
    }
}
