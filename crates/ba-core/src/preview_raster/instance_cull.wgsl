// GPU-driven compute AABB frustum culling for bulk instance clouds.

struct CloudCullParams {
    parent_to_view: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    aabb_center: vec4<f32>,
    aabb_extents: vec4<f32>,
    // x = count, y = grid_x, z = bounds_finite, w = unused
    counts: vec4<u32>,
}

struct CloudInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    color: vec4<f32>,
}

struct CloudIndirect {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> params: CloudCullParams;
@group(0) @binding(1) var<storage, read> instances: array<CloudInstance>;
@group(0) @binding(2) var<storage, read_write> visible_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: CloudIndirect;

var<workgroup> wg_cnt: atomic<u32>;
var<workgroup> wg_base: u32;

fn finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn finite4(v: vec4<f32>) -> bool {
    return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z) && finite_f32(v.w);
}

@compute @workgroup_size(256)
fn cs_cull_instances(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let wg_idx = wid.y * params.counts.y + wid.x;
    let idx = wg_idx * 256u + lid.x;
    let in_bounds = idx < params.counts.x;
    var visible = false;
    if (in_bounds) {
        let inst = instances[idx];
        visible = true;
        if (params.counts.z != 0u
            && finite4(inst.row0)
            && finite4(inst.row1)
            && finite4(inst.row2)) {
            let local_mat = mat4x4<f32>(
                vec4<f32>(inst.row0.x, inst.row1.x, inst.row2.x, 0.0),
                vec4<f32>(inst.row0.y, inst.row1.y, inst.row2.y, 0.0),
                vec4<f32>(inst.row0.z, inst.row1.z, inst.row2.z, 0.0),
                vec4<f32>(inst.row0.w, inst.row1.w, inst.row2.w, 1.0),
            );
            let m = params.parent_to_view * local_mat;
            let c = (m * vec4<f32>(params.aabb_center.xyz, 1.0)).xyz;
            let ax = m[0].xyz * params.aabb_extents.x;
            let ay = m[1].xyz * params.aabb_extents.y;
            let az = m[2].xyz * params.aabb_extents.z;
            for (var i = 0u; i < 6u; i = i + 1u) {
                let pl = params.planes[i];
                let radius = abs(dot(pl.xyz, ax))
                    + abs(dot(pl.xyz, ay))
                    + abs(dot(pl.xyz, az));
                if (dot(pl.xyz, c) + pl.w < -radius) {
                    visible = false;
                    break;
                }
            }
        }
    }

    if (lid.x == 0u) {
        atomicStore(&wg_cnt, 0u);
    }
    workgroupBarrier();
    var slot = 0u;
    if (visible) {
        slot = atomicAdd(&wg_cnt, 1u);
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        let n = atomicLoad(&wg_cnt);
        var base = 0u;
        if (n > 0u) {
            base = atomicAdd(&indirect.instance_count, n);
        }
        wg_base = base;
    }
    workgroupBarrier();
    if (visible) {
        visible_ids[wg_base + slot] = idx;
    }
}
