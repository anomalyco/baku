// Fused shape-key evaluation and armature skinning (positions only).
// Normals are recomputed afterwards from the deformed topology by the normal
// kernels recorded into the same prepared program.
@group(0) @binding(0) var<storage, read> basis_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> shape_deltas: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shape_coefficients: array<f32>;
@group(0) @binding(3) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> skin_indices: array<u32>;
@group(0) @binding(5) var<storage, read> skin_weights: array<f32>;
@group(0) @binding(6) var<storage, read> skin_counts: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_positions: array<vec4<f32>>;
const MASKED: bool = __MASKED__;

const VERTEX_COUNT: u32 = __VERTEX_COUNT__u;
const SHAPE_COUNT: u32 = __SHAPE_COUNT__u;
const STRIDE: u32 = __STRIDE__u;
const USE_DQS: bool = __USE_DQS__;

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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= VERTEX_COUNT) { return; }

    var p = basis_positions[i].xyz;
    for (var key = 0u; key < SHAPE_COUNT; key = key + 1u) {
        p += shape_deltas[key * VERTEX_COUNT + i].xyz * shape_coefficients[key];
    }
    let rest_p = p;

    let cnt = min(skin_counts[i], STRIDE);
    var armature_weight = 1.0;
    if MASKED { armature_weight = shape_deltas[SHAPE_COUNT * VERTEX_COUNT + i].w; }
    if (cnt > 0u && armature_weight != 0.0) {
        var lbs_p = vec3<f32>(0.0, 0.0, 0.0);
        var dq_real = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var dq_dual = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if USE_DQS {
            p = (bone_matrices[arrayLength(&bone_matrices)-2u] * vec4f(p,1)).xyz;
        }
        for (var k = 0u; k < cnt; k = k + 1u) {
            let offset = i * STRIDE + k;
            let bone_index = skin_indices[offset];
            let weight = skin_weights[offset];
            let bone_m = bone_matrices[bone_index];

            let affine = (bone_m * vec4f(p,1)).xyz;
            lbs_p += weight * affine;
            if USE_DQS {
                let q = vec4f(bone_m[0].w,bone_m[1].w,bone_m[2].w,bone_m[3].w);
                let t = affine - quat_rotate(q,p);
                let d = quat_mul(vec4f(0.5*t,0),q);
                let w = select(weight,-weight,dot(dq_real,q)<0.);
                dq_real += w*q;
                dq_dual += w*d;
            }
        }

        if (USE_DQS) {
            let real_len2 = dot(dq_real, dq_real);
            if (real_len2 > 1.0e-12) {
                let inv_len = inverseSqrt(real_len2);
                let real_part = dq_real * inv_len;
                let dual_orth = dq_dual - dq_real * (dot(dq_real, dq_dual) / real_len2);
                let dual_part = dual_orth * inv_len;
                let trans_q = quat_mul(dual_part, quat_conj(real_part));
                p = quat_rotate(real_part, p) + 2.0 * trans_q.xyz;
            } else {
                p = lbs_p;
            }
            p = (bone_matrices[arrayLength(&bone_matrices)-1u] * vec4f(p,1)).xyz;
        } else {
            p = lbs_p;
        }
        if (armature_weight != 1.0) { p = rest_p + (p - rest_p) * armature_weight; }
    }

    out_positions[i] = vec4<f32>(p, 1.0);
}
