//! Static, face-attached parent hairs. A stored HairKey is in the
//! particle face frame, not in object or world space. Do not synthesize
//! child particles, procedural paths, or simulation caches.
use super::{Builder, Mesh, Value, add, add_tube, cross, dot, mul, normalize, sub};

fn points(pa: Value<'_>, mesh: &Mesh) -> Option<Vec<[f32; 3]>> {
    let face = match pa.int("num_dmcache") {
        -1 | -2 => pa.int("num"),
        i => i,
    };
    let verts = mesh.face_verts(usize::try_from(face).ok()?)?;
    let co = |i: usize| mesh.positions.get(verts[i] as usize).copied();
    let a = co(0)?;
    let y = normalize(sub(co(1)?, a))?;
    let z = normalize(cross(y, sub(co(2)?, a)))?;
    let x = cross(y, z);
    let weights = pa.floats::<4>("fuv");
    let mut origin = [0.; 3];
    for (i, &w) in weights.iter().enumerate().take(verts.len()) {
        origin = add(origin, mul(co(i)?, w));
    }
    let count = usize::try_from(pa.int("totkey")).ok()?;
    if count < 2 {
        return None;
    }
    let mut path = Vec::with_capacity(count);
    for key in pa.array("hair").take(count) {
        if key.ty() != "HairKey" {
            return None;
        }
        let [u, v, w] = key.floats::<3>("co");
        let p = add(origin, add(add(mul(x, u), mul(y, v)), mul(z, w)));
        if !p.into_iter().all(f32::is_finite) {
            return None;
        }
        path.push(p);
    }
    (path.len() == count).then_some(path)
}

/// Tessellate stored parent paths of a single unmodified emitter. The
/// returned surface is a mesh approximation, like native Curves tubes.
/// `budget` counts output triangle corners across the whole import.
pub fn particle_paths(modifier: Value<'_>, mesh: &Mesh, budget: &mut usize) -> Option<Mesh> {
    let system = modifier.follow("psys")?;
    let part = system.follow("part")?;
    if modifier.ty() != "ParticleSystemModifierData"
        || system.ty() != "ParticleSystem"
        || part.ty() != "ParticleSettings"
        || part.int("type") != 2
        || part.int("ren_as") != 6
        || part.int("from") != 1
        || part.int("childtype") != 0
        || system.int("flag") & ((1 << 1) | (1 << 13)) != 0
        || mesh
            .face_offsets
            .windows(2)
            .any(|w| !(3..=4).contains(&(w[1] - w[0])))
    {
        return None;
    }
    let scale = part.field("rad_scale")?.float("") * 0.5;
    let root = part.float("rad_root") * scale;
    let tip = part.float("rad_tip") * scale;
    let shape = part.float("shape");
    if ![root, tip, shape].into_iter().all(f32::is_finite)
        || root <= 0.
        || tip < 0.
        || !(-1.0..1.0).contains(&shape)
    {
        return None;
    }
    let exponent = if shape < 0. {
        1. + shape
    } else {
        1. / (1. - shape)
    };
    let count = usize::try_from(system.int("totpart")).ok()?;
    if count == 0 || count > *budget {
        return None;
    }
    let mut builder = Builder::new();
    let mut particles = system.array("particles");
    for _ in 0..count {
        let pa = particles.next()?;
        if pa.ty() != "ParticleData" {
            return None;
        }
        if pa.int("flag") & 1 != 0 {
            continue;
        }
        let path = points(pa, mesh)?;
        let cost = (path.len() - 1)
            .checked_mul(super::TUBE_SIDES)?
            .checked_mul(6)?;
        *budget = budget.checked_sub(cost)?;
        let mut radii = vec![0.; path.len()];
        for (i, pair) in path.windows(2).enumerate() {
            let delta = sub(pair[1], pair[0]);
            radii[i + 1] = radii[i] + dot(delta, delta).sqrt();
        }
        let length = *radii.last()?;
        if !length.is_finite() || length <= 0. {
            continue;
        }
        for value in &mut radii {
            *value = (1. - *value / length).powf(exponent) * (root - tip) + tip;
        }
        if part.int("shape_flag") & 1 != 0 {
            *radii.last_mut()? = 0.;
        }
        add_tube(&mut builder, &path, &radii, false)?;
    }
    let mut result = builder.finish()?;
    result
        .material_indices
        .fill(i32::try_from(part.int("omat").max(1) - 1).ok()?);
    Some(result)
}
