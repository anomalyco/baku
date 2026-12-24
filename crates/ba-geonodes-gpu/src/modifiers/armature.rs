use crate::{Buf, Engine, Mat4, Mesh, Program, Result, Vec3, Vec4, anyhow, check_size, ensure};

mod deform;
pub use deform::DeformProgram;

#[derive(Clone, Debug)]
pub struct Armature {
    pub bones: Vec<Mat4>,
    pub weights: Vec<Vec<(u32, f32)>>,
    pub dual_quaternion: bool,
}

#[derive(Clone)]
pub struct ArmatureWeights {
    indices: Buf<u32>,
    weights: Buf<f32>,
    counts: Buf<u32>,
    stride: usize,
    vertex_count: usize,
    required_bones: usize,
}

/// Resident bone palette bound to a prepared skinning program.
pub struct ArmaturePalette {
    bones: Buf<Mat4>,
    bone_count: usize,
    required_bones: usize,
}

impl ArmaturePalette {
    pub fn update(&mut self, e: &Engine, bones: &[Mat4]) -> Result<()> {
        ensure!(
            bones.len() == self.bone_count,
            "armature: palette expects {} bone matrices, got {}",
            self.bone_count,
            bones.len()
        );
        validate_bones(bones, self.required_bones)?;
        e.update(&self.bones, bones)
    }
}

fn validate_bones(bones: &[Mat4], required_bones: usize) -> Result<()> {
    ensure!(
        bones.len() >= required_bones,
        "armature: {} bone matrices supplied but {} required",
        bones.len(),
        required_bones
    );
    for (i, bone) in bones.iter().enumerate() {
        ensure!(bone.is_finite(), "armature: bone {i} matrix is not finite");
    }
    Ok(())
}

impl Armature {
    pub fn prepare_weights(&self, e: &Engine, vertex_count: usize) -> Result<ArmatureWeights> {
        ensure!(
            self.weights.len() == vertex_count,
            "armature: weights length {} does not match vertex count {vertex_count}",
            self.weights.len()
        );
        check_size(vertex_count)?;

        let mut stride = 0usize;
        let mut required_bones = 0usize;
        for (vi, influences) in self.weights.iter().enumerate() {
            let mut positive = 0usize;
            let mut sum = 0.0f32;
            for &(bone, weight) in influences {
                ensure!(
                    weight.is_finite() && weight >= 0.0,
                    "armature: weight at vertex {vi} must be finite and non-negative"
                );
                let bi = bone as usize;
                ensure!(
                    bi < self.bones.len(),
                    "armature: bone index {bone} at vertex {vi} out of range ({} bones)",
                    self.bones.len()
                );
                if weight > 0.0 {
                    positive += 1;
                    sum += weight;
                    required_bones = required_bones.max(bi + 1);
                }
            }
            ensure!(sum.is_finite(), "armature: weight sum overflow");
            if sum > 1e-4 && positive > 0 {
                stride = stride.max(positive);
            }
        }

        let flat = vertex_count
            .checked_mul(stride)
            .ok_or_else(|| anyhow!("armature: weight buffer size overflow"))?;
        if flat > 0 {
            check_size(flat)?;
        }

        let mut indices = vec![0u32; flat];
        let mut flat_weights = vec![0.0f32; flat];
        let mut counts = vec![0u32; vertex_count];
        for (vi, influences) in self.weights.iter().enumerate() {
            let sum: f32 = influences
                .iter()
                .filter(|(_, weight)| *weight > 0.0)
                .map(|(_, weight)| *weight)
                .sum();
            if sum <= 1e-4 {
                continue;
            }
            let inv_sum = 1.0 / sum;
            let base = vi * stride;
            let mut slot = 0usize;
            for &(bone, weight) in influences {
                if weight > 0.0 {
                    indices[base + slot] = bone;
                    flat_weights[base + slot] = weight * inv_sum;
                    slot += 1;
                }
            }
            counts[vi] = slot as u32;
        }

        Ok(ArmatureWeights {
            indices: e.upload(&indices)?,
            weights: e.upload(&flat_weights)?,
            counts: e.upload(&counts)?,
            stride,
            vertex_count,
            required_bones,
        })
    }

    fn validate(&self, m: &Mesh, weights: &ArmatureWeights) -> Result<usize> {
        let n = m.vertex_count();
        ensure!(
            weights.vertex_count == n,
            "armature: prepared weights vertex count {} does not match mesh count {n}",
            weights.vertex_count
        );
        ensure!(
            m.positions.len() == n && m.normals.len() == n,
            "armature: mesh position/normal length mismatch"
        );
        validate_bones(&self.bones, weights.required_bones)?;
        check_size(n)?;
        Ok(n)
    }

    pub fn apply_with_weights(
        &self,
        e: &Engine,
        m: &Mesh,
        weights: &ArmatureWeights,
    ) -> Result<Mesh> {
        let n = self.validate(m, weights)?;
        if n == 0 || weights.stride == 0 {
            return Ok(m.clone());
        }

        if e.is_gpu() {
            let bones = e.upload(&self.bones)?;
            self.skin_gpu(e, m, weights, &bones)
        } else {
            self.apply_cpu(e, m, weights)
        }
    }

    /// Prepare a resident skinning program and mutable bone palette. Each frame
    /// only updates the palette and submits the recorded graph.
    pub fn prepare_animated(
        &self,
        e: &Engine,
        m: &Mesh,
    ) -> Result<(Program<Mesh>, ArmaturePalette)> {
        ensure!(e.is_gpu(), "armature: streaming palette requires GPU");
        let weights = self.prepare_weights(e, m.vertex_count())?;
        let n = self.validate(m, &weights)?;
        let bones = e.upload(&self.bones)?;
        let palette = ArmaturePalette {
            bones: bones.clone(),
            bone_count: self.bones.len(),
            required_bones: weights.required_bones,
        };
        let program = e.prepare(|recorder| {
            if n == 0 || weights.stride == 0 {
                return Ok(m.clone());
            }
            self.skin_gpu(recorder, m, &weights, &bones)
        })?;
        Ok((program, palette))
    }

    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        let weights = self.prepare_weights(e, m.vertex_count())?;
        self.apply_with_weights(e, m, &weights)
    }

    fn skin_gpu(
        &self,
        e: &Engine,
        m: &Mesh,
        weights: &ArmatureWeights,
        bones: &Buf<Mat4>,
    ) -> Result<Mesh> {
        let n = weights.vertex_count;
        let out_positions = e.alloc::<Vec4>(n)?;
        let out_normals = e.alloc::<Vec4>(n)?;
        let shader = SKIN_WGSL
            .replace("__STRIDE__", &weights.stride.to_string())
            .replace(
                "__USE_DQS__",
                if self.dual_quaternion {
                    "true"
                } else {
                    "false"
                },
            );
        let bindings: [&dyn crate::Binding; 8] = [
            &m.positions,
            &m.normals,
            &out_positions,
            &out_normals,
            bones,
            &weights.indices,
            &weights.weights,
            &weights.counts,
        ];
        e.dispatch("armature_skin", &shader, n, &bindings)?;
        Ok(Mesh {
            positions: out_positions,
            normals: out_normals,
            uvs: m.uvs.clone(),
            topology: m.topology.clone(),
            indices: m.indices.clone(),
            face_offsets: m.face_offsets.clone(),
            materials: m.materials.clone(),
            smooth: m.smooth.clone(),
        })
    }

    fn apply_cpu(&self, e: &Engine, m: &Mesh, weights: &ArmatureWeights) -> Result<Mesh> {
        let n = weights.vertex_count;
        let positions = m.positions.cpu()?;
        let normals = m.normals.cpu()?;
        let indices = weights.indices.cpu()?;
        let flat_weights = weights.weights.cpu()?;
        let counts = weights.counts.cpu()?;
        ensure!(
            positions.len() == n && normals.len() == n,
            "armature: mesh attribute length mismatch"
        );

        let normal_mats: Vec<NormalMat> = self.bones.iter().map(normal_matrix_precomp).collect();
        let dual_quats: Vec<(Vec4, Vec4)> = if self.dual_quaternion {
            self.bones
                .iter()
                .map(|bone| {
                    let q = quat_from_mat(bone);
                    let t = Vec3::new(bone.w_axis.x, bone.w_axis.y, bone.w_axis.z);
                    let d = qmul(Vec4::new(t.x * 0.5, t.y * 0.5, t.z * 0.5, 0.0), q);
                    (q, d)
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut out_positions = Vec::with_capacity(n);
        let mut out_normals = Vec::with_capacity(n);
        for i in 0..n {
            let p = positions[i].truncate();
            let nrm = normals[i].truncate();
            let cnt = (counts[i] as usize).min(weights.stride);
            if cnt == 0 {
                out_positions.push(Vec4::new(p.x, p.y, p.z, 1.0));
                out_normals.push(Vec4::new(nrm.x, nrm.y, nrm.z, 0.0));
                continue;
            }

            let base = i * weights.stride;
            let mut lbs_p = Vec3::ZERO;
            let mut lbs_n = Vec3::ZERO;
            let mut dq_real = Vec4::ZERO;
            let mut dq_dual = Vec4::ZERO;
            let mut q_reference = Vec4::new(0.0, 0.0, 0.0, 1.0);
            let mut has_reference = false;

            for k in 0..cnt {
                let offset = base + k;
                let bi = indices[offset] as usize;
                let weight = flat_weights[offset];
                ensure!(
                    bi < self.bones.len(),
                    "armature: bone index {bi} out of range during apply"
                );
                let bone = self.bones[bi];
                let transformed = bone * Vec4::new(p.x, p.y, p.z, 1.0);
                lbs_p += transformed.truncate() * weight;
                lbs_n += normal_apply(&normal_mats[bi], nrm) * weight;

                if self.dual_quaternion {
                    let (qq, _) = dual_quats[bi];
                    // Fold bone scale/shear into the dual translation at this vertex,
                    // matching DeformProgram and Blender's preserve-volume skinning.
                    let t = transformed.truncate() - qrot(qq, p);
                    let dd = qmul((0.5 * t).extend(0.0), qq);
                    if !has_reference {
                        q_reference = qq;
                        has_reference = true;
                    }
                    let mut aligned_q = qq;
                    let mut aligned_d = dd;
                    if q_reference.dot(aligned_q) < 0.0 {
                        aligned_q = -aligned_q;
                        aligned_d = -aligned_d;
                    }
                    dq_real += aligned_q * weight;
                    dq_dual += aligned_d * weight;
                }
            }

            let out_p;
            let out_n;
            let lbs_norm = safe_normalize(lbs_n);
            let fallback_n = if lbs_norm.length_squared() > 0.5 {
                lbs_norm
            } else {
                nrm
            };

            if self.dual_quaternion {
                let real_len2 = dq_real.length_squared();
                if real_len2 > 1e-12 {
                    let inv_len = real_len2.sqrt().recip();
                    let real_part = dq_real * inv_len;
                    let dual_orth = dq_dual - dq_real * (dq_real.dot(dq_dual) / real_len2);
                    let dual_part = dual_orth * inv_len;
                    let trans_q = qmul(dual_part, qconj(real_part));
                    out_p = qrot(real_part, p) + trans_q.truncate() * 2.0;
                    let rotated_n = safe_normalize(qrot(real_part, nrm));
                    out_n = if rotated_n.length_squared() > 0.5 {
                        rotated_n
                    } else {
                        fallback_n
                    };
                } else {
                    out_p = lbs_p;
                    out_n = fallback_n;
                }
            } else {
                out_p = lbs_p;
                out_n = fallback_n;
            }

            out_positions.push(Vec4::new(out_p.x, out_p.y, out_p.z, 1.0));
            out_normals.push(Vec4::new(out_n.x, out_n.y, out_n.z, 0.0));
        }

        let positions = e.upload(&out_positions)?;
        let normals = e.upload(&out_normals)?;
        Ok(Mesh {
            positions,
            normals,
            uvs: m.uvs.clone(),
            topology: m.topology.clone(),
            indices: m.indices.clone(),
            face_offsets: m.face_offsets.clone(),
            materials: m.materials.clone(),
            smooth: m.smooth.clone(),
        })
    }
}

struct NormalMat {
    c0: Vec3,
    c1: Vec3,
    c2: Vec3,
    inv_det: f32,
    valid: bool,
}

fn normal_matrix_precomp(m: &Mat4) -> NormalMat {
    let a0 = Vec3::new(m.x_axis.x, m.x_axis.y, m.x_axis.z);
    let a1 = Vec3::new(m.y_axis.x, m.y_axis.y, m.y_axis.z);
    let a2 = Vec3::new(m.z_axis.x, m.z_axis.y, m.z_axis.z);
    let c0 = a1.cross(a2);
    let c1 = a2.cross(a0);
    let c2 = a0.cross(a1);
    let det = a0.dot(c0);
    if det.abs() > 1e-8 {
        NormalMat {
            c0,
            c1,
            c2,
            inv_det: 1.0 / det,
            valid: true,
        }
    } else {
        NormalMat {
            c0: Vec3::ZERO,
            c1: Vec3::ZERO,
            c2: Vec3::ZERO,
            inv_det: 0.0,
            valid: false,
        }
    }
}

fn normal_apply(nm: &NormalMat, n: Vec3) -> Vec3 {
    if nm.valid {
        let r = (nm.c0 * n.x + nm.c1 * n.y + nm.c2 * n.z) * nm.inv_det;
        let unit = safe_normalize(r);
        if unit.length_squared() > 0.5 {
            return unit;
        }
    }
    n
}

fn safe_normalize(v: Vec3) -> Vec3 {
    let l2 = v.length_squared();
    if l2 > 1e-16 {
        v * l2.sqrt().recip()
    } else {
        Vec3::ZERO
    }
}

fn qmul(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::new(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

fn qconj(q: Vec4) -> Vec4 {
    Vec4::new(-q.x, -q.y, -q.z, q.w)
}

fn qrot(q: Vec4, v: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    v + 2.0 * u.cross(u.cross(v) + v * q.w)
}

fn quat_from_mat(m: &Mat4) -> Vec4 {
    let raw_x = Vec3::new(m.x_axis.x, m.x_axis.y, m.x_axis.z);
    let raw_y = Vec3::new(m.y_axis.x, m.y_axis.y, m.y_axis.z);
    let raw_z = Vec3::new(m.z_axis.x, m.z_axis.y, m.z_axis.z);
    let x = safe_normalize(raw_x);
    if x.length_squared() < 0.5 {
        return Vec4::new(0.0, 0.0, 0.0, 1.0);
    }
    let y = safe_normalize(raw_y - x * x.dot(raw_y));
    if y.length_squared() < 0.5 {
        return Vec4::new(0.0, 0.0, 0.0, 1.0);
    }
    let mut z = safe_normalize(raw_z - x * x.dot(raw_z) - y * y.dot(raw_z));
    if z.length_squared() < 0.5 {
        return Vec4::new(0.0, 0.0, 0.0, 1.0);
    }
    if x.cross(y).dot(z) < 0.0 {
        z = -z;
    }

    let tr = x.x + y.y + z.z;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).max(1e-8).sqrt() * 2.0;
        Vec4::new((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25 * s)
    } else if x.x > y.y && x.x > z.z {
        let s = (1.0 + x.x - y.y - z.z).max(1e-8).sqrt() * 2.0;
        Vec4::new(0.25 * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s)
    } else if y.y > z.z {
        let s = (1.0 + y.y - x.x - z.z).max(1e-8).sqrt() * 2.0;
        Vec4::new((y.x + x.y) / s, 0.25 * s, (z.y + y.z) / s, (z.x - x.z) / s)
    } else {
        let s = (1.0 + z.z - x.x - y.y).max(1e-8).sqrt() * 2.0;
        Vec4::new((z.x + x.z) / s, (z.y + y.z) / s, 0.25 * s, (x.y - y.x) / s)
    };
    let l = q.length();
    if l > 1e-8 {
        q / l
    } else {
        Vec4::new(0.0, 0.0, 0.0, 1.0)
    }
}

const SKIN_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> in_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> in_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_normals: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> skin_indices: array<u32>;
@group(0) @binding(6) var<storage, read> skin_weights: array<f32>;
@group(0) @binding(7) var<storage, read> skin_counts: array<u32>;

const STRIDE: u32 = __STRIDE__u;
const USE_DQS: bool = __USE_DQS__;

fn safe_normalize3(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1.0e-16) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + v * q.w);
}

fn quat_from_matrix(m: mat4x4<f32>) -> vec4<f32> {
    let x = safe_normalize3(m[0].xyz);
    if (dot(x, x) < 0.5) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let y_raw = m[1].xyz - x * dot(x, m[1].xyz);
    let y = safe_normalize3(y_raw);
    if (dot(y, y) < 0.5) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let z_raw = m[2].xyz - x * dot(x, m[2].xyz) - y * dot(y, m[2].xyz);
    var z = safe_normalize3(z_raw);
    if (dot(z, z) < 0.5) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if (dot(cross(x, y), z) < 0.0) { z = -z; }

    let tr = x.x + y.y + z.z;
    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (tr > 0.0) {
        let s = sqrt(max(tr + 1.0, 1.0e-8)) * 2.0;
        q = vec4<f32>((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25 * s);
    } else if (x.x > y.y && x.x > z.z) {
        let s = sqrt(max(1.0 + x.x - y.y - z.z, 1.0e-8)) * 2.0;
        q = vec4<f32>(0.25 * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s);
    } else if (y.y > z.z) {
        let s = sqrt(max(1.0 + y.y - x.x - z.z, 1.0e-8)) * 2.0;
        q = vec4<f32>((y.x + x.y) / s, 0.25 * s, (z.y + y.z) / s, (z.x - x.z) / s);
    } else {
        let s = sqrt(max(1.0 + z.z - x.x - y.y, 1.0e-8)) * 2.0;
        q = vec4<f32>((z.x + x.z) / s, (z.y + y.z) / s, 0.25 * s, (x.y - y.x) / s);
    }
    let l = length(q);
    if (l > 1.0e-8) { return q / l; }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn apply_normal_matrix(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
    let a0 = m[0].xyz;
    let a1 = m[1].xyz;
    let a2 = m[2].xyz;
    let c0 = cross(a1, a2);
    let c1 = cross(a2, a0);
    let c2 = cross(a0, a1);
    let det = dot(a0, c0);
    if (abs(det) > 1.0e-8) {
        let r = (c0*n.x+c1*n.y+c2*n.z) / det;
        let l = length(r);
        if (l > 1.0e-8) { return r / l; }
    }
    return n;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let vertex_total = arrayLength(&in_positions);
    if (i >= vertex_total) { return; }

    let p = in_positions[i].xyz;
    let nrm = in_normals[i].xyz;
    let cnt = min(skin_counts[i], STRIDE);

    var lbs_p = vec3<f32>(0.0, 0.0, 0.0);
    var lbs_n = vec3<f32>(0.0, 0.0, 0.0);
    var dq_real = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var dq_dual = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var q_reference = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var has_reference = false;

    for (var k = 0u; k < cnt; k = k + 1u) {
        let offset = i * STRIDE + k;
        let bone_index = skin_indices[offset];
        let weight = skin_weights[offset];
        let bone_m = bone_matrices[bone_index];

        lbs_p += weight * (bone_m * vec4<f32>(p, 1.0)).xyz;
        lbs_n += weight * apply_normal_matrix(bone_m, nrm);

        if (USE_DQS) {
            let q = quat_from_matrix(bone_m);
            if (!has_reference) {
                q_reference = q;
                has_reference = true;
            }
            let t = bone_m[3].xyz;
            let half_t = vec4<f32>(t.x, t.y, t.z, 0.0) * 0.5;
            var dual = quat_mul(half_t, q);
            var aligned_q = q;
            if (dot(q_reference, aligned_q) < 0.0) {
                aligned_q = -aligned_q;
                dual = -dual;
            }
            dq_real += weight * aligned_q;
            dq_dual += weight * dual;
        }
    }

    var final_p = p;
    var final_n = nrm;
    if (cnt > 0u) {
        let lbs_norm = safe_normalize3(lbs_n);
        var fallback_n = nrm;
        if (dot(lbs_norm, lbs_norm) > 0.5) {
            fallback_n = lbs_norm;
        }

        if (USE_DQS) {
            let real_len2 = dot(dq_real, dq_real);
            if (real_len2 > 1.0e-12) {
                let inv_len = inverseSqrt(real_len2);
                let real_part = dq_real * inv_len;
                let dual_orth = dq_dual - dq_real * (dot(dq_real, dq_dual) / real_len2);
                let dual_part = dual_orth * inv_len;
                let trans_q = quat_mul(dual_part, quat_conj(real_part));
                final_p = quat_rotate(real_part, p) + 2.0 * trans_q.xyz;
                let rotated_n = safe_normalize3(quat_rotate(real_part, nrm));
                final_n = fallback_n;
                if (dot(rotated_n, rotated_n) > 0.5) {
                    final_n = rotated_n;
                }
            } else {
                final_p = lbs_p;
                final_n = fallback_n;
            }
        } else {
            final_p = lbs_p;
            final_n = fallback_n;
        }
    }

    out_positions[i] = vec4<f32>(final_p, 1.0);
    out_normals[i] = vec4<f32>(final_n, 0.0);
}
"#;
