// Shared by surface dynamics and mesh generation. Bead UV is in metres.
struct Bead {
    body: vec4<f32>,
    motion: vec4<f32>,
    trail: vec4<f32>,
    history: vec4<f32>,
}

struct Basis {
    origin: vec3<f32>,
    u: vec3<f32>,
    v: vec3<f32>,
    normal: vec3<f32>,
    // dWorld/du = u * uv_scale.x; dWorld/dv = u * skew + v * uv_scale.y.
    uv_scale: vec2<f32>,
    skew: f32,
}

struct ChartParams {
    origin: vec4<f32>, // xyz, signed inverse cylinder radius
    u: vec4<f32>,      // tangent, width
    v: vec4<f32>,      // tangent, height
    normal: vec4<f32>,
    grid: vec4<f32>,   // sample counts xy, cells per metre zw; zero for analytic charts
}
@group(0) @binding(0) var<uniform> chart_params: ChartParams;
@group(0) @binding(1) var<storage, read> chart_points: array<vec4<f32>>;

fn chart(uv: vec2<f32>) -> Basis {
    let grid = chart_params.grid;
    if (grid.x > 0.0) {
        // Clamp the cell, not the footprint: extrapolate the edge triangle
        // for a cap crossing a boundary. The contact BVH uses the same 00-11 split.
        let q = uv * grid.zw;
        let cell = floor(clamp(q, vec2<f32>(0.0), grid.xy - vec2<f32>(2.0)));
        let f = q - cell;
        let stride = u32(grid.x);
        let i = u32(cell.y) * stride + u32(cell.x);
        let lower = f.y <= f.x;
        let p00 = chart_points[i].xyz;
        let p11 = chart_points[i + stride + 1u].xyz;
        let corner = chart_points[i + select(stride, 1u, lower)].xyz;
        let dx = select(p11 - corner, corner - p00, lower);
        let dy = select(corner - p00, p11 - corner, lower);
        let pos = p00 + dx * f.x + dy * f.y;

        // Gram-Schmidt via cross products, retaining the shear of the UV chart.
        let u = normalize(dx);
        let n = normalize(cross(u, dy));
        let v = cross(n, u);
        let scale = vec2<f32>(length(dx), dot(dy, v)) * grid.zw;
        return Basis(pos, u, v, n, scale, dot(dy, u) * grid.w);
    }

    let u = chart_params.u.xyz;
    let v = chart_params.v.xyz;
    let n = chart_params.normal.xyz;
    let base = chart_params.origin.xyz + uv.y * v;
    let k = chart_params.origin.w;
    if (k == 0.0) {
        return Basis(base + uv.x * u, u, v, n, vec2<f32>(1.0), 0.0);
    }

    // Half-angle chord avoids cancellation in (1 - cos(k*u)) / k.
    let half_angle = 0.5 * k * uv.x;
    let s = sin(half_angle);
    let c = cos(half_angle);
    let pos = base + (2.0 * s / k) * (c * u + s * n);
    let ca = 1.0 - 2.0 * s * s;
    let sa = 2.0 * s * c;
    return Basis(pos, ca * u + sa * n, v, ca * n - sa * u, vec2<f32>(1.0), 0.0);
}

