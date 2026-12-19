use ba_geonodes_gpu::{Armature, Engine, Mat4, Mesh, Result, Topology, Vec3};

pub fn rig(e: &Engine, large: bool, dqs: bool) -> Result<(Mesh, Armature)> {
    let (n, m) = if large { (500, 400) } else { (250, 200) };
    let mut p = Vec::with_capacity(n * m);
    let mut weights = Vec::with_capacity(n * m);
    let mut topology = Topology::default();
    for k in 0..m {
        let v = std::f64::consts::TAU * k as f64 / m as f64;
        for j in 0..n {
            let u = std::f64::consts::TAU * j as f64 / n as f64;
            let radius = 1. + 0.25 * v.cos();
            p.push(Vec3::new(
                (radius * u.cos()) as f32,
                (radius * u.sin()) as f32,
                (0.25 * v.sin()) as f32,
            ));
            let w = 0.5 + 0.5 * u.cos();
            weights.push(vec![(0, w as f32), (1, (1. - w) as f32)]);
            let index = |row: usize, col: usize| ((row % m) * n + col % n) as u32;
            topology.push(&[
                index(k, j),
                index(k, j + 1),
                index(k + 1, j + 1),
                index(k + 1, j),
            ]);
        }
    }
    let base = Mesh::new(e, &p, topology, &[])?;
    let armature = Armature {
        bones: vec![Mat4::from_rotation_y(-0.35), Mat4::from_rotation_y(0.35)],
        weights,
        dual_quaternion: dqs,
    };
    Ok((base, armature))
}
