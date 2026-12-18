// Thin-film cells and the condensation pane both keep their mask in w.
// Write scene-linear, premultiplied float4 texels in Blender row order.
@group(0) @binding(0) var<storage, read> samples: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> rgba: array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = arrayLength(&rgba);
    if id.x >= n { return; }
    let mask = clamp(samples[arrayLength(&samples) - n + id.x].w, 0., 1.);
    rgba[id.x] = vec4f(mask, mask, mask, 1.);
}
