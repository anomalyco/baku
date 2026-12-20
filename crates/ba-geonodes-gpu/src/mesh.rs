use std::sync::Arc;

use bytemuck::Pod;

use crate::{Binding, Buf, Engine, Result, Vec2, Vec3, Vec4, bail, ensure};

const MAX_ELEMENTS: usize = 4_000_000;
const MAX_INDICES: usize = 32_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub indices: Vec<u32>,
    pub face_offsets: Vec<u32>,
}

impl Default for Topology {
    fn default() -> Self {
        Self {
            indices: Vec::new(),
            face_offsets: vec![0],
        }
    }
}

impl Topology {
    pub fn faces(&self) -> impl Iterator<Item = &[u32]> + '_ {
        self.face_offsets.windows(2).map(|pair| {
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            self.indices.get(start..end).unwrap_or(&[])
        })
    }

    pub fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    pub fn push(&mut self, face: &[u32]) {
        if self.face_offsets.is_empty() {
            self.face_offsets.push(0);
        }
        self.indices.extend_from_slice(face);
        let end = self.indices.len().min(u32::MAX as usize) as u32;
        self.face_offsets.push(end);
    }
}

#[derive(Clone)]
pub struct Mesh {
    pub positions: Buf<Vec4>,
    pub normals: Buf<Vec4>,
    pub uvs: Buf<Vec2>,
    pub topology: Arc<Topology>,
    pub indices: Buf<u32>,
    pub face_offsets: Buf<u32>,
    pub materials: Buf<u32>,
    pub smooth: Buf<u32>,
}

pub fn check_size(n: usize) -> Result<()> {
    if n > MAX_ELEMENTS {
        bail!("element count {} exceeds maximum {}", n, MAX_ELEMENTS);
    }
    Ok(())
}

fn validate_topology(topology: &Topology, vertex_count: usize) -> Result<()> {
    ensure!(
        topology.indices.len() <= MAX_INDICES,
        "topology index count {} exceeds maximum {}",
        topology.indices.len(),
        MAX_INDICES
    );
    ensure!(
        !topology.face_offsets.is_empty(),
        "topology face offsets must not be empty"
    );
    ensure!(
        topology.face_offsets[0] == 0,
        "topology face offsets must start at 0"
    );
    check_size(topology.face_count())?;

    let last = topology.face_offsets[topology.face_offsets.len() - 1];
    ensure!(
        last as usize == topology.indices.len(),
        "topology final face offset {} must equal index count {}",
        last,
        topology.indices.len()
    );

    for pair in topology.face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        ensure!(start <= end, "topology face offsets must be nondecreasing");
        ensure!(
            end <= topology.indices.len(),
            "topology face offset out of range"
        );
        ensure!(
            end - start >= 3,
            "topology faces must have at least 3 vertices"
        );
    }

    for &index in &topology.indices {
        ensure!(
            (index as usize) < vertex_count,
            "topology index {} out of range for {} vertices",
            index,
            vertex_count
        );
    }
    Ok(())
}

impl Mesh {
    pub fn new(e: &Engine, positions: &[Vec3], topology: Topology, uvs: &[Vec2]) -> Result<Mesh> {
        let vertex_count = positions.len();
        ensure!(
            positions.iter().all(|p| p.is_finite()) && uvs.iter().all(|v| v.is_finite()),
            "non-finite mesh data"
        );
        check_size(vertex_count)?;
        ensure!(
            uvs.is_empty() || uvs.len() == vertex_count,
            "uv count {} must be 0 or match vertex count {}",
            uvs.len(),
            vertex_count
        );
        validate_topology(&topology, vertex_count)?;

        let position_data: Vec<Vec4> = positions
            .iter()
            .map(|p| Vec4::new(p.x, p.y, p.z, 1.0))
            .collect();
        let uv_data: Vec<Vec2> = if uvs.is_empty() {
            vec![Vec2::ZERO; vertex_count]
        } else {
            uvs.to_vec()
        };

        let topology = Arc::new(topology);
        let positions_buf = e.upload_owned(position_data)?;
        let uvs_buf = e.upload_owned(uv_data)?;
        let indices_buf = e.upload(&topology.indices)?;
        let face_offsets_buf = e.upload(&topology.face_offsets)?;
        let normals_buf = compute_normals(
            e,
            &positions_buf,
            &indices_buf,
            &face_offsets_buf,
            topology.as_ref(),
        )?;

        let face_count = topology.face_count();
        let materials = e.upload_owned(vec![0u32; face_count])?;
        let smooth = e.upload_owned(vec![1u32; face_count])?;

        Ok(Mesh {
            positions: positions_buf,
            normals: normals_buf,
            uvs: uvs_buf,
            topology,
            indices: indices_buf,
            face_offsets: face_offsets_buf,
            materials,
            smooth,
        })
    }

    pub fn from_parts(
        e: &Engine,
        positions: Buf<Vec4>,
        uvs: Buf<Vec2>,
        topology: impl Into<Arc<Topology>>,
        materials: Buf<u32>,
        smooth: Buf<u32>,
    ) -> Result<Mesh> {
        let topology: Arc<Topology> = topology.into();
        let vertex_count = positions.len();
        check_size(vertex_count)?;
        validate_topology(topology.as_ref(), vertex_count)?;

        let uvs = if vertex_count > 0 && uvs.is_empty() {
            e.upload_owned(vec![Vec2::ZERO; vertex_count])?
        } else {
            ensure!(
                uvs.len() == vertex_count,
                "uv count {} must match vertex count {}",
                uvs.len(),
                vertex_count
            );
            uvs
        };

        let face_count = topology.face_count();
        ensure!(
            materials.len() == face_count,
            "material count {} must match face count {}",
            materials.len(),
            face_count
        );
        ensure!(
            smooth.len() == face_count,
            "smooth count {} must match face count {}",
            smooth.len(),
            face_count
        );

        let indices_buf = e.upload(&topology.indices)?;
        let face_offsets_buf = e.upload(&topology.face_offsets)?;
        let normals_buf = compute_normals(
            e,
            &positions,
            &indices_buf,
            &face_offsets_buf,
            topology.as_ref(),
        )?;

        Ok(Mesh {
            positions,
            normals: normals_buf,
            uvs,
            topology,
            indices: indices_buf,
            face_offsets: face_offsets_buf,
            materials,
            smooth,
        })
    }

    pub fn with_positions(&self, e: &Engine, positions: Buf<Vec4>) -> Result<Mesh> {
        self.validate()?;
        let vertex_count = self.vertex_count();
        ensure!(
            positions.len() == vertex_count,
            "positions length {} must match vertex count {}",
            positions.len(),
            vertex_count
        );

        let normals = compute_normals(
            e,
            &positions,
            &self.indices,
            &self.face_offsets,
            self.topology.as_ref(),
        )?;

        Ok(Mesh {
            positions,
            normals,
            uvs: self.uvs.clone(),
            topology: Arc::clone(&self.topology),
            indices: self.indices.clone(),
            face_offsets: self.face_offsets.clone(),
            materials: self.materials.clone(),
            smooth: self.smooth.clone(),
        })
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn validate(&self) -> Result<()> {
        let vertex_count = self.vertex_count();
        check_size(vertex_count)?;
        validate_topology(self.topology.as_ref(), vertex_count)?;

        ensure!(
            self.normals.len() == vertex_count,
            "normal count {} must match vertex count {}",
            self.normals.len(),
            vertex_count
        );
        ensure!(
            self.uvs.len() == vertex_count,
            "uv count {} must match vertex count {}",
            self.uvs.len(),
            vertex_count
        );
        ensure!(
            self.indices.len() == self.topology.indices.len(),
            "index buffer length {} must match topology index count {}",
            self.indices.len(),
            self.topology.indices.len()
        );
        ensure!(
            self.face_offsets.len() == self.topology.face_offsets.len(),
            "face offset buffer length {} must match topology offset count {}",
            self.face_offsets.len(),
            self.topology.face_offsets.len()
        );

        let face_count = self.topology.face_count();
        ensure!(
            self.materials.len() == face_count,
            "material count {} must match face count {}",
            self.materials.len(),
            face_count
        );
        ensure!(
            self.smooth.len() == face_count,
            "smooth count {} must match face count {}",
            self.smooth.len(),
            face_count
        );
        Ok(())
    }
}

pub fn gather<T: Pod>(e: &Engine, src: &Buf<T>, ids: &[u32]) -> Result<Buf<T>> {
    check_size(ids.len())?;
    let source_len = src.len();
    for &id in ids {
        ensure!(
            (id as usize) < source_len,
            "gather index {} out of range for length {}",
            id,
            source_len
        );
    }

    if ids.is_empty() {
        return e.upload::<T>(&[]);
    }

    if !e.is_gpu() {
        let data = src.cpu()?;
        let mut output = Vec::with_capacity(ids.len());
        for &id in ids {
            output.push(data[id as usize]);
        }
        return e.upload_owned(output);
    }

    let element_size = std::mem::size_of::<T>();
    ensure!(
        element_size != 0 && element_size.is_multiple_of(4),
        "gather element size {} must be a nonzero multiple of 4 bytes",
        element_size
    );
    let word_count = element_size / 4;

    let output = e.alloc::<T>(ids.len())?;
    let ids_buf = e.upload(ids)?;
    let shader = GATHER_WGSL.replace("__GATHER_WORD_COUNT__", &word_count.to_string());
    let bindings: [&dyn Binding; 3] = [src, &ids_buf, &output];
    e.dispatch("gather", &shader, ids.len(), &bindings)?;
    Ok(output)
}

// Store actual corner neighbors, not just incident face IDs. This keeps
// normals linear in corner count even on large n-gons.
// Rescale before squaring: an otherwise normalizable vector can have a
// squared length of zero or infinity. Keep the usual path for unit meshes.
fn unit_normal(v: Vec3) -> Vec3 {
    let max = v.abs().max_element();
    if max == 0.0 {
        return Vec3::ZERO;
    }
    if !(1e-8..=1e8).contains(&max) {
        (v / max).normalize_or_zero()
    } else {
        v.normalize_or_zero()
    }
}

fn compute_normals(
    e: &Engine,
    positions: &Buf<Vec4>,
    indices: &Buf<u32>,
    face_offsets: &Buf<u32>,
    topology: &Topology,
) -> Result<Buf<Vec4>> {
    let n = positions.len();
    let f = topology.face_count();
    check_size(f)?;
    if !e.is_gpu() {
        let p = positions.cpu()?;
        let mut out = vec![Vec4::ZERO; n];
        let mut incidence = vec![0u32; n];
        for &id in &topology.indices {
            incidence[id as usize] += 1;
        }
        for face in topology.faces() {
            // Halve both endpoints before subtraction, even at opposite f32 limits.
            let point = |index: u32| p[index as usize].truncate() * 0.5;
            let origin = point(face[0]);
            // A common scale keeps cross products finite without changing
            // the relative areas of a polygon's fan triangles.
            let extent = face
                .iter()
                .map(|&j| (point(j) - origin).abs().max_element())
                .fold(0f32, f32::max);
            let factor = if extent > 1e30 {
                1e-30
            } else if extent > 1e8 {
                1e6 / extent
            } else if extent > 0. && extent < 1e-8 {
                1.0 / extent.max(f32::MIN_POSITIVE)
            } else {
                1.
            };
            let normal = unit_normal(face[1..].windows(2).fold(Vec3::ZERO, |acc, edge| {
                let a = point(edge[0]) - origin;
                let b = point(edge[1]) - origin;
                acc + (a * factor).cross(b * factor)
            }));
            for (i, &id) in face.iter().enumerate() {
                let v = id as usize;
                // A single face determines its own vertex normal even if the
                // angle at an extremely narrow corner underflows to zero.
                if incidence[v] == 1 {
                    out[v] = normal.extend(0.);
                    continue;
                }
                let direction = |j: usize| unit_normal(point(face[j % face.len()]) - point(id));
                let u = direction(i + face.len() - 1);
                let v_next = direction(i + 1);
                let dot = u.dot(v_next);
                let m = 1. - (1. - dot.abs().min(1.));
                // For nearly parallel unit vectors subtracting their dot
                // from one destroys precision. The half-chord is stable.
                let half_chord = if m > 0.9 {
                    let d = u - v_next * dot.signum();
                    let max = d.abs().max_element();
                    let len = if max > 0. && max < 1e-8 {
                        (d / max).length() * max
                    } else {
                        d.length()
                    };
                    len * std::f32::consts::FRAC_1_SQRT_2
                } else {
                    (1. - m).sqrt()
                };
                let a = half_chord
                    * (std::f32::consts::FRAC_PI_2
                        + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
                let angle = if dot < 0. {
                    std::f32::consts::PI - a
                } else {
                    a
                };
                out[v] += (normal * angle).extend(0.);
            }
        }
        for (i, v) in out.iter_mut().enumerate() {
            if incidence[i] == 0 {
                *v = p[i].truncate().extend(0.);
            }
            *v = unit_normal(v.truncate()).extend(0.);
        }
        return e.upload_owned(out);
    }
    let face_normals = e.alloc::<Vec4>(f)?;
    e.dispatch(
        "face normals",
        FACE_NORMALS,
        f,
        &[positions, indices, face_offsets, &face_normals],
    )?;
    let mut offsets = vec![0u32; n + 1];
    for &v in &topology.indices {
        offsets[v as usize + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets[..n].to_vec();
    let mut corners = vec![[0u32; 3]; topology.indices.len()];
    for (fi, face) in topology.faces().enumerate() {
        for (i, &v) in face.iter().enumerate() {
            let dst = &mut cursor[v as usize];
            corners[*dst as usize] = [
                fi as u32,
                face[(i + face.len() - 1) % face.len()],
                face[(i + 1) % face.len()],
            ];
            *dst += 1;
        }
    }
    let offsets = e.upload(&offsets)?;
    let corners = e.upload(&corners)?;
    let out = e.alloc::<Vec4>(n)?;
    e.dispatch(
        "vertex normals",
        VERTEX_NORMALS,
        n,
        &[positions, &face_normals, &offsets, &corners, &out],
    )?;
    Ok(out)
}

const FACE_NORMALS: &str = r#"
// Halve each endpoint before subtraction. Adjust the
// exponent of large components explicitly: DX12 fast math can factor
// ordinary products out of subtraction, overflowing the unscaled edge.
fn shrink(v:vec3f)->vec3f {
    let bits=bitcast<vec3u>(v);
    return select(v*0.5,bitcast<vec3f>(bits-vec3u(0x00800000u)),abs(v)>vec3f(1e30));
}

@group(0) @binding(0) var<storage,read> p:array<vec4f>;
@group(0) @binding(1) var<storage,read> idx:array<u32>;
@group(0) @binding(2) var<storage,read> offsets:array<u32>;
@group(0) @binding(3) var<storage,read_write> out_n:array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let f=id.x;
    if f>=arrayLength(&out_n){return;}
    let start=offsets[f];
    let origin=shrink(p[idx[start]].xyz);
    // Scale using the face extent, not the distance to the world origin.
    var extent=vec3f(0);
    for(var j=start+1u;j<offsets[f+1u];j++){
        extent=max(extent,abs(shrink(p[idx[j]].xyz)-origin));
    }
    let size=max(extent.x,max(extent.y,extent.z));
    var factor=1.;
    if size>1e30 {factor=1e-30;}
    else if size>1e8 {factor=1e6/size;}
    else if size>0. && size<1e-8 {factor=1./max(size,1.17549435e-38);}
    var normal=vec3f(0);
    for(var j=start+1u;j+1u<offsets[f+1u];j++){
        let a=shrink(p[idx[j]].xyz)-origin;
        let b=shrink(p[idx[j+1u]].xyz)-origin;
        normal+=cross(a*factor,b*factor);
    }
    let peak=max(abs(normal.x),max(abs(normal.y),abs(normal.z)));
    if peak>0. && (peak<1e-8 || peak>1e8){normal=normal/peak;}
    out_n[f]=vec4f(select(vec3f(0),normalize(normal),dot(normal,normal)>0.),0.);
}
"#;
const VERTEX_NORMALS: &str = r#"
// Halve each endpoint before subtraction. Adjust the
// exponent of large components explicitly: DX12 fast math can factor
// ordinary products out of subtraction, overflowing the unscaled edge.
fn shrink(v:vec3f)->vec3f {
    let bits=bitcast<vec3u>(v);
    return select(v*0.5,bitcast<vec3f>(bits-vec3u(0x00800000u)),abs(v)>vec3f(1e30));
}

@group(0) @binding(0) var<storage,read> p:array<vec4f>;
@group(0) @binding(1) var<storage,read> face:array<vec4f>;
@group(0) @binding(2) var<storage,read> offsets:array<u32>;
@group(0) @binding(3) var<storage,read> corner:array<u32>;
@group(0) @binding(4) var<storage,read_write> out_n:array<vec4f>;

fn unit(d:vec3f)->vec3f{
    let a=select(d,d*1e-20,any(abs(d)>vec3f(1e30)));
    let size=max(abs(a.x),max(abs(a.y),abs(a.z)));
    if size==0. {return vec3f(0);}
    let v=select(a,a/size,size>1e8 || size<1e-8);
    return select(vec3f(0),normalize(v),dot(v,v)>0.);
}
fn edge(a:vec3f,b:vec3f)->vec3f{
    if any(max(abs(a),abs(b))>vec3f(1e30)) {return unit(shrink(a)-shrink(b));}
    return unit(a-b);
}
fn angle(u:vec3f,v:vec3f)->f32{
    let x=dot(u,v);
    let m=1.-(1.-min(abs(x),1.));
    let d=u-v*sign(x);
    let peak=max(abs(d.x),max(abs(d.y),abs(d.z)));
    var len=length(d);
    if peak>0. && peak<1e-8 {len=length(d/peak)*peak;}
    let half_chord=select(sqrt(1.-m),len*0.70710678,m>0.9);
    let a=half_chord*(1.5707963267+m*(-0.213300989+m*(0.077980478-m*0.02164095)));
    return select(a,3.141592654-a,x<0.);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i>=arrayLength(&out_n){return;}
    let start=offsets[i];
    let end=offsets[i+1u];
    if end==start+1u {out_n[i]=face[corner[3u*start]];return;}
    let origin=p[i].xyz;
    var normal=select(vec3f(0),origin,start==end);
    for(var k=start;k<end;k++){
        let a=edge(p[corner[3u*k+1u]].xyz,origin);
        let b=edge(p[corner[3u*k+2u]].xyz,origin);
        normal+=face[corner[3u*k]].xyz*angle(a,b);
    }
    out_n[i]=vec4f(unit(normal),0.);
}
"#;
const GATHER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> gather_src_words: array<u32>;
@group(0) @binding(1) var<storage, read> gather_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> gather_out_words: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let output_index = invocation_id.x;
    if (output_index >= arrayLength(&gather_ids)) {
        return;
    }

    let source_index = gather_ids[output_index];
    let out_base = output_index * __GATHER_WORD_COUNT__u;
    let src_base = source_index * __GATHER_WORD_COUNT__u;

    for (var w = 0u; w < __GATHER_WORD_COUNT__u; w = w + 1u) {
        gather_out_words[out_base + w] = gather_src_words[src_base + w];
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_push_and_faces() {
        let mut topology = Topology::default();
        assert_eq!(topology.face_count(), 0);
        assert_eq!(topology.faces().count(), 0);

        topology.push(&[0, 1, 2]);
        topology.push(&[2, 1, 3]);
        assert_eq!(topology.face_count(), 2);
        assert_eq!(topology.face_offsets, vec![0, 3, 6]);

        let faces: Vec<&[u32]> = topology.faces().collect();
        assert_eq!(faces.len(), 2);
        assert_eq!(faces[0], &[0u32, 1, 2][..]);
        assert_eq!(faces[1], &[2u32, 1, 3][..]);
    }

    #[test]
    fn check_size_boundary() {
        assert!(check_size(MAX_ELEMENTS).is_ok());
        assert!(check_size(MAX_ELEMENTS + 1).is_err());
    }
}
