// Check the first visible pose without advancing the live sweep. Share the
// sticky word with all Shrinkwrap passes in the take.
@group(0) @binding(0) var<storage,read> positions:array<vec4f>;
@group(0) @binding(1) var<storage,read> expected:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> rejected:atomic<u32>;
@group(0) @binding(3) var<uniform> world:mat4x4f;
@compute @workgroup_size(128)
fn verify(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=arrayLength(&expected) {return;}
    let p=(world*vec4f(positions[id.x].xyz,1.)).xyz;
    if !(all(abs(p)<=vec3f(1e6)) && distance(p,expected[id.x].xyz)<=1e-6) {
        atomicStore(&rejected,1u);
    }
}
