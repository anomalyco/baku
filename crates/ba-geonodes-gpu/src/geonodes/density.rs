//! Blender Random mode: round per triangle, then use the same local random
//! stream for barycentric coordinates. Unlike a fixed-count CDF scatter, the
//! number generated varies with surface area.
use super::scatter::point_mesh;
use crate::{Buf, Engine, Mesh, Result, Vec2, Vec4, check_size, ensure, noise};

pub struct DensityBatch {
    /// Capacity-sized point buffer. Only the generated prefix is valid.
    pub points: Mesh,
    generated: Buf<u32>,
}

impl DensityBatch {
    /// Check a fixed-count consumer's assumption at the output boundary.
    pub fn check_count(&self, e: &Engine) -> Result<()> {
        let actual = e.download(&self.generated)?[0] as usize;
        ensure!(
            actual == self.points.vertex_count(),
            "generated {actual} points for capacity {}",
            self.points.vertex_count()
        );
        Ok(())
    }
}

/// Evaluate a density on triangles or convex polygons with a fixed budget.
/// The count is retained on device. Check it after the last fixed-count node.
pub fn scatter_density(
    e: &Engine,
    m: &Mesh,
    density: f32,
    seed: u32,
    capacity: u32,
) -> Result<DensityBatch> {
    m.validate()?;
    ensure!(density.is_finite() && density >= 0., "invalid density");
    let n = capacity as usize;
    check_size(n)?;
    let mut tris = Vec::new();
    let seed = seed.wrapping_mul(5383843);
    for face in m.topology.faces() {
        for pair in face[1..].windows(2) {
            let init = 0xdeadbf04_u32;
            let hash = noise::finalize(
                init.wrapping_add(tris.len() as u32),
                init.wrapping_add(seed),
                init,
            );
            tris.push([face[0], pair[0], pair[1], hash]);
        }
    }
    check_size(tris.len())?;
    ensure!(
        n > 0 && !tris.is_empty(),
        "density scatter requires faces and a positive capacity"
    );
    let (pos, normal, generated) = if e.is_gpu() {
        let tri = e.upload(&tris)?;
        let offsets = e.alloc::<u32>(tris.len() + 1)?;
        let count = e.alloc::<u32>(1)?;
        let params = e.upload(&[density.to_bits(), capacity])?;
        let pos = e.alloc(n)?;
        let normals = e.alloc(n)?;
        let common = include_str!("density.wgsl");
        e.dispatch(
            "density counts",
            &format!("{common}\n{COUNTS}"),
            1,
            &[&m.positions, &tri, &offsets, &params, &count],
        )?;
        e.dispatch(
            "density samples",
            &format!("{common}\n{SAMPLES}"),
            tris.len(),
            &[&m.positions, &tri, &offsets, &m.normals, &pos, &normals],
        )?;
        (pos, normals, count)
    } else {
        let src = m.positions.cpu()?;
        let normals = m.normals.cpu()?;
        let mut p = vec![Vec4::ZERO; n];
        let mut normal = vec![Vec4::ZERO; n];
        let mut total = 0usize;
        for [a, b, c, hash] in tris {
            let mut state = ((hash as u64) << 16) | 0x330e;
            let mut next = || {
                state = state.wrapping_mul(0x5deece66d).wrapping_add(11) & 0xffff_ffff_ffff;
                (state >> 17) as f32 / 2147483648.
            };
            let [a, b, c] = [a, b, c].map(|i| i as usize);
            let area = (src[a] - src[b])
                .truncate()
                .cross((src[b] - src[c]).truncate())
                .length()
                * 0.5;
            let expected = area * density;
            let amount = (expected as usize).saturating_add(usize::from(expected.fract() > next()));
            let end = total.saturating_add(amount).min(n + 1);
            for i in total..end.min(n) {
                let (mut x, mut y) = (next(), next());
                if x + y > 1. {
                    x = 1. - x;
                    y = 1. - y;
                }
                let z = 1. - x - y;
                p[i] = (src[a] * x + src[b] * y + src[c] * z).truncate().extend(1.);
                normal[i] = (normals[a] * x + normals[b] * y + normals[c] * z).normalize_or_zero();
            }
            total = end;
        }
        (
            e.upload(&p)?,
            e.upload(&normal)?,
            e.upload(&[total as u32])?,
        )
    };
    let uv = if e.is_gpu() {
        e.alloc(n)?
    } else {
        e.upload(&vec![Vec2::ZERO; n])?
    };
    Ok(DensityBatch {
        points: point_mesh(e, pos, normal, uv)?,
        generated,
    })
}

const COUNTS: &str = r#"
@group(0) @binding(3) var<storage,read> params:vec2u;
@group(0) @binding(4) var<storage,read_write> count:u32;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3u){
    if gid.x!=0u{return;}
    var total=0u;
    offsets[0]=0u;
    for(var i=0u;i<arrayLength(&tris);i++){
        let t=tris[i];
        let ab=p[t.x].xyz-p[t.y].xyz;
        let bc=p[t.y].xyz-p[t.z].xyz;
        let expected=min(length(cross(ab,bc))*0.5*bitcast<f32>(params.x),f32(params.y+1u));
        var rng=initial(t.w);
        let more=select(0u,1u,fract(expected)>draw(&rng));
        total=min(total+u32(expected)+more,params.y+1u);
        offsets[i+1u]=min(total,params.y);
    }
    count=total;
}
"#;

const SAMPLES: &str = r#"
@group(0) @binding(3) var<storage,read> normals:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> out_p:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> out_n:array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=arrayLength(&tris){return;}
    let t=tris[i];
    var rng=initial(t.w);
    _=draw(&rng);
    for(var j=offsets[i];j<offsets[i+1u];j++){
        var x=draw(&rng);
        var y=draw(&rng);
        if x+y>1.{x=1.-x;y=1.-y;}
        let z=1.-x-y;
        out_p[j]=vec4f(p[t.x].xyz*x+p[t.y].xyz*y+p[t.z].xyz*z,1.);
        let normal=normals[t.x]*x+normals[t.y]*y+normals[t.z]*z;
        out_n[j]=select(vec4f(0),normalize(normal),dot(normal,normal)>0.);
    }
}
"#;
