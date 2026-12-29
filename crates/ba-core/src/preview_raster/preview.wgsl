// Hardware-accelerated Workbench + Wireframe preview rasterizer and 2x2 SSAA
// resolve. Mirrors the CPU preview_raster 1:1 (reverse-Z Depth32Float, straight
// sRGB Rgba8Unorm, two-sided shading, barycentric edge-masked wireframe).

struct Uniforms {
    // xy = scale, zw = shift_ndc
    scale_shift: vec4<f32>,
    // x = near, y = far, z = wire_width (in sample pixels), w = unused
    clip_wire: vec4<f32>,
    // xyz = clay (0..255), w = unused
    clay: vec4<f32>,
    // xyz = ink (0..255), w = unused
    ink: vec4<f32>,
    // x = perspective (0/1), y = preset (0=Workbench, 1=Wireframe),
    // z = shading (0=Clay, 1=Flat, 2=Smooth, 3=Matcap), w = unused
    mode: vec4<u32>,
    // rgba = background (0..255)
    background: vec4<u32>,
    // xy = resolved output dimensions (width, height), zw = unused
    out_size: vec4<u32>,
}

struct GpuInstance {
    model_to_view: mat4x4<f32>,
    normal_to_view: mat4x4<f32>,
    // Linear RGBA override; w == 0 selects uniforms.clay.xyz.
    color: vec4<f32>,
}

struct CloudMeta {
    parent_to_view: mat4x4<f32>,
}

struct CloudInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    color: vec4<f32>,
}

// Group 0 (render): per-frame uniforms + instance transforms.
// Bindings 2..5 are used exclusively by the SSAA resolve compute entry points
// so every global in this module has a unique (group, binding) pair.
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstance>;

@group(0) @binding(2) var src_color: texture_2d<f32>;
@group(0) @binding(3) var src_depth: texture_depth_2d;
@group(0) @binding(4) var dst_color: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var dst_depth: texture_storage_2d<r32float, write>;

// Group 0 (cloud render): per-cloud meta + GPU-culled visible instance list.
@group(0) @binding(6) var<uniform> cloud_meta: CloudMeta;
@group(0) @binding(7) var<storage, read> cloud_instances: array<CloudInstance>;
@group(0) @binding(8) var<storage, read> cloud_visible_ids: array<u32>;

// Group 1 (render): per-mesh cached buffers (zero-deindexing vertex pulling).
@group(1) @binding(0) var<storage, read> positions: array<f32>;
@group(1) @binding(1) var<storage, read> indices: array<u32>;
@group(1) @binding(2) var<storage, read> tri_flags: array<u32>;
@group(1) @binding(3) var<storage, read> smooth_normals: array<f32>;
@group(1) @binding(4) var<storage, read> face_normals: array<f32>;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) @interpolate(linear) bary: vec3<f32>,
    @location(2) @interpolate(flat) flags: u32,
    @location(3) @interpolate(flat) color: vec4<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let tri = vertex_index / 3u;
    let k = vertex_index % 3u;
    let vi = indices[tri * 3u + k];

    let p_base = vi * 3u;
    let local_pos = vec3<f32>(positions[p_base], positions[p_base + 1u], positions[p_base + 2u]);

    let word = tri_flags[tri >> 2u];
    let flags = (word >> ((tri & 3u) * 8u)) & 0xffu;

    let shading = uniforms.mode.z;
    let use_smooth = (shading == 2u) || (shading != 1u && (flags & 8u) != 0u);
    var local_n: vec3<f32>;
    if (use_smooth) {
        local_n = vec3<f32>(
            smooth_normals[p_base],
            smooth_normals[p_base + 1u],
            smooth_normals[p_base + 2u],
        );
    } else {
        let f_base = tri * 3u;
        local_n = vec3<f32>(
            face_normals[f_base],
            face_normals[f_base + 1u],
            face_normals[f_base + 2u],
        );
    }

    let inst = instances[instance_index];
    let v = (inst.model_to_view * vec4<f32>(local_pos, 1.0)).xyz;
    let z = -v.z;
    let near = uniforms.clip_wire.x;
    let far = uniforms.clip_wire.y;
    let is_persp = uniforms.mode.x != 0u;
    let w = select(1.0, z, is_persp);
    let x_c = v.x * uniforms.scale_shift.x - uniforms.scale_shift.z * w;
    let y_c = v.y * uniforms.scale_shift.y - uniforms.scale_shift.w * w;
    let depth_span = far - near;
    let z_c = select((far - z) / depth_span, near * (far - z) / depth_span, is_persp);

    let raw_n = (inst.normal_to_view * vec4<f32>(local_n, 0.0)).xyz;
    let nl = length(raw_n);
    var view_n = vec3<f32>(0.0);
    if (nl > 0.0) {
        view_n = raw_n / nl;
    }

    var out: VertexOutput;
    out.clip_pos = vec4<f32>(x_c, y_c, z_c, w);
    out.normal = view_n;
    out.bary = vec3<f32>(
        select(0.0, 1.0, k == 0u),
        select(0.0, 1.0, k == 1u),
        select(0.0, 1.0, k == 2u),
    );
    out.flags = flags;
    out.color = inst.color;
    return out;
}

@vertex
fn vs_cloud(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let tri = vertex_index / 3u;
    let k = vertex_index % 3u;
    let vi = indices[tri * 3u + k];

    let p_base = vi * 3u;
    let local_pos = vec3<f32>(positions[p_base], positions[p_base + 1u], positions[p_base + 2u]);

    let word = tri_flags[tri >> 2u];
    let flags = (word >> ((tri & 3u) * 8u)) & 0xffu;

    let shading = uniforms.mode.z;
    let use_smooth = (shading == 2u) || (shading != 1u && (flags & 8u) != 0u);
    var local_n: vec3<f32>;
    if (use_smooth) {
        local_n = vec3<f32>(
            smooth_normals[p_base],
            smooth_normals[p_base + 1u],
            smooth_normals[p_base + 2u],
        );
    } else {
        let f_base = tri * 3u;
        local_n = vec3<f32>(
            face_normals[f_base],
            face_normals[f_base + 1u],
            face_normals[f_base + 2u],
        );
    }

    let inst = cloud_instances[cloud_visible_ids[instance_index]];
    let local_mat = mat4x4<f32>(
        vec4<f32>(inst.row0.x, inst.row1.x, inst.row2.x, 0.0),
        vec4<f32>(inst.row0.y, inst.row1.y, inst.row2.y, 0.0),
        vec4<f32>(inst.row0.z, inst.row1.z, inst.row2.z, 0.0),
        vec4<f32>(inst.row0.w, inst.row1.w, inst.row2.w, 1.0),
    );
    let model_to_view = cloud_meta.parent_to_view * local_mat;
    let v = (model_to_view * vec4<f32>(local_pos, 1.0)).xyz;
    let z = -v.z;
    let near = uniforms.clip_wire.x;
    let far = uniforms.clip_wire.y;
    let is_persp = uniforms.mode.x != 0u;
    let w = select(1.0, z, is_persp);
    let x_c = v.x * uniforms.scale_shift.x - uniforms.scale_shift.z * w;
    let y_c = v.y * uniforms.scale_shift.y - uniforms.scale_shift.w * w;
    let depth_span = far - near;
    let z_c = select((far - z) / depth_span, near * (far - z) / depth_span, is_persp);

    let m0 = model_to_view[0].xyz;
    let m1 = model_to_view[1].xyz;
    let m2 = model_to_view[2].xyz;
    let c0 = cross(m1, m2);
    let c1 = cross(m2, m0);
    let c2 = cross(m0, m1);
    var nm: mat3x3<f32>;
    if (abs(dot(m0, c0)) > 1e-12) {
        nm = mat3x3<f32>(c0, c1, c2);
    } else {
        nm = mat3x3<f32>(m0, m1, m2);
    }
    let raw_n = nm * local_n;
    let nl = length(raw_n);
    var view_n = vec3<f32>(0.0);
    if (nl > 0.0) {
        view_n = raw_n / nl;
    }

    var out: VertexOutput;
    out.clip_pos = vec4<f32>(x_c, y_c, z_c, w);
    out.normal = view_n;
    out.bary = vec3<f32>(
        select(0.0, 1.0, k == 0u),
        select(0.0, 1.0, k == 1u),
        select(0.0, 1.0, k == 2u),
    );
    out.flags = flags;
    out.color = inst.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow.
    let dx = dpdx(in.bary);
    let dy = dpdy(in.bary);

    if (uniforms.mode.y == 1u) {
        let grad_len = sqrt(dx * dx + dy * dy);
        let thresh = grad_len * uniforms.clip_wire.z;
        let on_edge = ((in.flags & 1u) != 0u && in.bary.x < thresh.x)
            || ((in.flags & 2u) != 0u && in.bary.y < thresh.y)
            || ((in.flags & 4u) != 0u && in.bary.z < thresh.z);
        if (on_edge) {
            return vec4<f32>(uniforms.ink.xyz / 255.0, 1.0);
        }
    }

    let len = length(in.normal);
    var n = vec3<f32>(0.0);
    if (len > 0.0) {
        n = in.normal / len;
    }
    if (n.z < 0.0) {
        n = -n;
    }

    let light = max(dot(n, vec3<f32>(-0.39, 0.62, 0.68)), 0.0);
    var value = 0.43 + 0.51 * light + 0.06 * n.y;
    if (uniforms.mode.z == 3u) {
        let gloss = max(dot(n, vec3<f32>(-0.21, 0.32, 0.923)), 0.0);
        let g2 = gloss * gloss;
        let g4 = g2 * g2;
        let g8 = g4 * g4;
        let g16 = g8 * g8;
        let g32 = g16 * g16;
        let rim = 1.0 - n.z;
        value += 0.36 * g32 + 0.25 * rim * rim * rim;
    }

    let base = select(
        uniforms.clay.xyz,
        clamp(in.color.xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0,
        in.color.w > 0.0,
    );
    let rgb = clamp(floor(base * value + 0.5), vec3<f32>(0.0), vec3<f32>(255.0));
    return vec4<f32>(rgb / 255.0, 1.0);
}

fn resolve_pixel_color(base: vec2<i32>) -> vec4<f32> {
    var alpha = 0u;
    var rgb = vec3<u32>(0u);
    for (var dy = 0; dy < 2; dy = dy + 1) {
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let s = textureLoad(src_color, base + vec2<i32>(dx, dy), 0);
            let q = vec4<u32>(round(s * 255.0));
            alpha += q.a;
            rgb += q.rgb * q.a;
        }
    }
    if (alpha > 0u) {
        let out_rgb = (rgb + vec3<u32>(alpha / 2u)) / vec3<u32>(alpha);
        let out_a = (alpha + 2u) / 4u;
        return vec4<f32>(vec3<f32>(out_rgb), f32(out_a)) / 255.0;
    }
    return vec4<f32>(uniforms.background) / 255.0;
}

@compute @workgroup_size(8, 8)
fn resolve_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.out_size.x || gid.y >= uniforms.out_size.y) {
        return;
    }
    let base = vec2<i32>(gid.xy * 2u);
    textureStore(dst_color, vec2<i32>(gid.xy), resolve_pixel_color(base));
}

@compute @workgroup_size(8, 8)
fn resolve_color_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.out_size.x || gid.y >= uniforms.out_size.y) {
        return;
    }
    let base = vec2<i32>(gid.xy * 2u);
    let coord = vec2<i32>(gid.xy);
    textureStore(dst_color, coord, resolve_pixel_color(base));

    let z0 = textureLoad(src_depth, base, 0);
    let z1 = textureLoad(src_depth, base + vec2<i32>(1, 0), 0);
    let z2 = textureLoad(src_depth, base + vec2<i32>(0, 1), 0);
    let z3 = textureLoad(src_depth, base + vec2<i32>(1, 1), 0);
    let best = max(max(z0, z1), max(z2, z3));
    textureStore(dst_depth, coord, vec4<f32>(best, 0.0, 0.0, 1.0));
}
