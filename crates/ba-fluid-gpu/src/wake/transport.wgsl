// Linearized shallow-water characteristics and material-space surfactant
// transport. Reference implementation in transport.rs.
fn shallow(x:f32, y:f32, v:f32, beam:f32, length_m:f32, depth:f32) -> f32 {
    let c2 = 9.81 * depth;
    let excess = v * v - c2;
    if (excess <= 0.0 || y <= 0.0) { return 0.0; }
    let slope = sqrt(c2 / excess);
    let width = 0.18 * beam + 0.035 * y;
    let r = (abs(x) - 0.4 * beam - y * slope) / width;
    if (abs(r) >= 6.0) { return 0.0; }
    let pulse = (1.0 - 2.0 * r * r) * exp(-r * r);
    return 0.035 * beam * pulse * (excess / (v*v)) *
           (1.0 - exp(-y / beam)) * exp(-y / (3.0 * length_m));
}

fn film_edge(x:f32, y:f32, t:f32, v:f32, beam:f32) -> f32 {
    let travel = 2.0 * max(v, 0.1);
    let rows = clamp(floor(travel / max(0.23 * beam, 0.2) + 0.5), 2.0, 2048.0);
    let a = y / travel - t / 2.0;
    let phase = 6.283185307179586 * a;
    let u = x / max(0.13 * beam, 0.12) + 0.36 * sin(3.0 * phase + 1.2 * x)
            + 0.14 * sin(7.0 * phase - 2.5 * x);
    let w = a * rows + 0.26 * sin(4.2 * x + 2.0 * phase);
    var first = 10.0;
    var second = 10.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let ix = i32(floor(u)) + i;
            let iy = i32(floor(w)) + j;
            let line = ((iy % i32(rows)) + i32(rows)) % i32(rows);
            var h = (bitcast<u32>(ix) * 0x9e3779b9u) ^ (u32(line) * 0x85ebca6bu);
            h = (h ^ (h >> 16u)) * 0x7feb352du;
            h ^= h >> 15u;
            let dx = (f32(ix) - u) + 0.16 + f32(h & 255u) * (0.68 / 255.0);
            let dy = (f32(iy) - w) + 0.16 + f32((h >> 8u) & 255u) * (0.68 / 255.0);
            let d = dx * dx + dy * dy;
            second = min(second, max(d, first));
            first = min(d, first);
        }
    }
    return sqrt(second) - sqrt(first);
}
