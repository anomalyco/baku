// Leaves the other edges out of their tree, and corners where none is sharp.
@group(1) @binding(5) var<storage, read> ridges: array<Ridge>;
@group(1) @binding(6) var<storage, read> spokes: array<u32>;
@group(1) @binding(7) var<storage, read> sharp: array<u32>;

fn kept(primitive: u32) -> bool {
    let r = ridges[primitive];
    if r.b != NONE { return sharp[primitive] == 1u; }
    for (var k = r.left; k < r.left + r.right; k++) {
        if sharp[spokes[k]] == 1u { return true; }
    }
    return false;
}
