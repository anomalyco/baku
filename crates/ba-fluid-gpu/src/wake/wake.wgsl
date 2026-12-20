// Hull-locked shallow-water Kelvin wake, draining surfactant webs,
// depth-stratified bubbles and breaking spray. Pure function of (config, t).

struct Params {
    dims: vec4<u32>,
    boat: vec4<f32>,
    transom: vec4<f32>,
    aux: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> props: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fields_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> normals_out: array<vec4<f32>>;

const G: f32 = 9.81;
const PI: f32 = 3.141592653589793;
const OMEGA: f32 = 3.141592653589793; // 2*pi / 2 s periodic clock
const PROP_OMEGA: f32 = 56.548667764616276; // 2*pi * 9 Hz, integer cycles / period
const BREAK_OMEGA: f32 = 9.42477796076938; // 2*pi * 1.5 Hz

fn wake_wedge(x: f32, y: f32) -> vec2<f32> {
    if (y <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let disc = y * y - 8.0 * x * x;
    if (disc <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let rel = disc / max(y * y, 1e-4);
    return vec2<f32>(smoothstep(0.0, 0.22, rel), rel);
}

fn wave_amplitude(v: f32, beam: f32, length_m: f32) -> f32 {
    let fr = v / sqrt(G * length_m);
    return clamp(0.16 * fr * pow(beam / 2.4, 0.35), 0.0, 0.45);
}

fn wave_base(x: f32, y: f32, v: f32, beam: f32, length_m: f32) -> f32 {
    if (y <= 0.0) {
        return 0.0;
    }
    let disc = y * y - 8.0 * x * x;
    if (disc <= 0.0) {
        return 0.0;
    }
    let rel = disc / max(y * y, 1e-4);
    let wedge = smoothstep(0.0, 0.22, rel);
    if (wedge <= 0.0) {
        return 0.0;
    }
    let theta = G / max(v * v, 0.0625);
    let ax = max(abs(x), 1e-4);
    let s = sqrt(max(disc, 0.0));
    let q1 = (-y + s) / (4.0 * ax);
    let q2 = (-y - s) / (4.0 * ax);
    let r1 = sqrt(1.0 + q1 * q1);
    let r2 = sqrt(1.0 + q2 * q2);
    let phi1 = theta * (y + q1 * ax) * r1;
    let phi2 = theta * (y + q2 * ax) * r2;
    let a1 = 1.0 / (1.0 + q1 * q1);
    let a2 = 1.0 / (1.0 + q2 * q2);
    let wave = (a1 * sin(phi1) + a2 * sin(phi2)) / 1.6;
    let amp = wave_amplitude(v, beam, length_m);
    let l0 = 0.75 * length_m;
    let rdecay = sqrt(l0 / (l0 + y));
    let onset = smoothstep(0.0, 0.35 * length_m, y);
    return amp * wave * rdecay * wedge * onset;
}

fn cell_fields(col: u32, row: u32) -> vec4<f32> {
    let width = params.dims.x;
    let height = params.dims.y;
    let count = params.dims.z;
    let v = params.boat.x;
    let beam = params.boat.y;
    let length_m = params.boat.z;
    let mpp = params.boat.w;
    let t = params.transom.z;

    let x = (f32(col) + 0.5 - params.transom.x) * mpp;
    let y = (f32(row) + 0.5 - params.transom.y) * mpp;

    let speed_gate = smoothstep(0.0, 1.0, v);
    let speed_spray = clamp(v / 4.0, 0.0, 1.0);
    let ypos = max(y, 0.0);
    let wedge_rel = wake_wedge(x, y);
    let wedge = wedge_rel.x;
    let rel = wedge_rel.y;
    let onset = smoothstep(0.0, 0.35 * length_m, ypos);
    let wake_region = select(0.0, wedge * onset, y > 0.0);

    let amp = wave_amplitude(v, beam, length_m);
    let h_wave = wave_base(x, y, v, beam, length_m) + shallow(x,y,v,beam,length_m,0.5*beam);
    let strain = clamp(abs(h_wave) / (amp + 1e-4), 0.0, 1.0);

    var h_prop: f32 = 0.0;
    var prop_env: f32 = 0.0;
    var bn_prop: f32 = 0.0;
    var bm_prop: f32 = 0.0;
    var bd_prop: f32 = 0.0;
    var prop_spray: f32 = 0.0;

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let p = props[i];
        let px = p.x;
        let py = p.y;
        let rad = p.z;
        let imm = clamp(p.w, 0.0, 1.0);
        let dxp = x - px;
        let dyp = y - py;
        let s = max(dyp, 0.0);
        let onset_p = smoothstep(-0.8 * rad, 0.7 * rad, dyp);
        let dir = select(-1.0, 1.0, px >= 0.0);
        let seed = f32(i) * 1.7 + 0.9 * dir;
        let pulse = 0.5 + 0.5 * sin(PROP_OMEGA * t * dir - 18.0 * s + seed);
        let pulse2 = 0.5 + 0.5 * sin(PROP_OMEGA * t * dir - 24.0 * s + seed * 1.3 + 0.7);

        let spread = rad * (1.05 + 0.14 * s);
        let cxn = dxp / spread;
        let core = exp(-cxn * cxn);
        let decay = exp(-s / (1.6 * length_m));
        let wash = imm * core * onset_p * decay;

        let kp = 17.5;
        let ph = kp * s - PROP_OMEGA * t * dir + seed + 0.8 * sin(2.2 * dxp / rad + 1.1 * s);
        h_prop = h_prop + wash * 0.025 * clamp(v / 8.0, 0.0, 1.0) * sin(ph) * (0.55 + 0.45 * pulse);

        prop_env = max(prop_env, imm * core * onset_p * exp(-s / (2.4 * length_m)));

        let spread_n = rad * (0.85 + 0.10 * s);
        let cxn_n = dxp / spread_n;
        bn_prop = bn_prop + imm * exp(-cxn_n * cxn_n) * onset_p
            * exp(-s / (0.45 * length_m)) * (0.35 + 0.65 * pulse);

        let spread_m = rad * (1.25 + 0.15 * s);
        let cxm = dxp / spread_m;
        bm_prop = bm_prop + imm * exp(-cxm * cxm) * onset_p
            * exp(-s / (1.3 * length_m)) * (0.75 + 0.25 * pulse2);

        let spread_d = rad * (1.6 + 0.18 * s);
        let cxd = dxp / spread_d;
        bd_prop = bd_prop + imm * exp(-cxd * cxd) * smoothstep(-rad, 1.5 * rad, dyp)
            * exp(-s / (3.2 * length_m));

        let spread_s = rad * (0.75 + 0.30 * s);
        let cxs = dxp / spread_s;
        let rooster = imm * exp(-cxs * cxs) * smoothstep(0.0, 0.5 * rad, dyp)
            * exp(-s / (0.45 * length_m)) * (0.2 + 0.8 * pulse * pulse);
        prop_spray = prop_spray + rooster;
    }

    // Coupled draining surfactant web: high on filigree strands, clear at cell
    // centres and inside the centre window between twin outboards.
    let edge_prox = film_edge(x, y, t, v, beam);
    let drain = 0.5 + 0.5 * sin(2.0 * OMEGA * t - 0.9 * y
        + 1.7 * sin(0.8 * x + OMEGA * t) + 2.0 * strain);
    let web_width = 0.025 + 0.055 * drain;
    let web_cells = 1.0 - smoothstep(web_width, 0.16 + 0.06 * drain, edge_prox);

    let absx = abs(x);
    let centre_window = (1.0 - smoothstep(0.08 * beam, 0.20 * beam, absx))
        * smoothstep(0.0, 0.05 * length_m, ypos)
        * (1.0 - smoothstep(1.0 * length_m, 2.2 * length_m, ypos));
    let surf_env = max(
        wake_region * exp(-ypos / (2.0 * length_m)) * (0.45 + 0.55 * speed_spray),
        0.75 * prop_env
    );
    let drain_keep = (0.72 + 0.28 * drain) * (1.0 - 0.35 * strain);
    let coverage = clamp(
        surf_env * web_cells * drain_keep * (1.0 - centre_window) * speed_gate,
        0.0, 1.0
    );

    // Breaking spray: pulsed crest breakup inside the Kelvin wedge, prop
    // rooster tails and the transom sheet.
    let bp = 0.5 + 0.5 * sin(BREAK_OMEGA * t - 2.0 * ypos / max(0.25 * length_m, 0.1)
        + 1.3 * x / max(beam, 0.1));
    let wn = clamp(h_wave / (amp + 1e-4), -1.5, 1.5);
    let crest = max(wn, 0.0);
    let crest4 = crest * crest * crest * crest;
    let rdec_spray = 0.75 / (1.0 + ypos / (1.1 * length_m));
    let edge_break = 1.0 - 0.55 * rel;
    let break_spray = crest4 * wake_region * rdec_spray * (0.35 + 0.65 * bp)
        * edge_break * 0.80 * speed_spray;

    let transom_pulse = 0.5 + 0.5 * sin(2.0 * OMEGA * t + 0.6);
    let transom_band = exp(-((absx - 0.35 * beam) / max(0.22 * beam, 0.05)) * ((absx - 0.35 * beam) / max(0.22 * beam, 0.05)));
    let transom_spray = select(0.0,
        transom_band * exp(-ypos / (0.22 * length_m)) * smoothstep(0.0, 0.08 * length_m, ypos)
            * (0.35 + 0.65 * transom_pulse) * 0.45 * speed_spray,
        y > 0.0);
    let spray = clamp(
        (prop_spray * clamp(v / 3.0, 0.0, 1.0) * 0.9 + break_spray + transom_spray) * speed_gate,
        0.0, 1.0
    );

    // Depth-stratified bubble opacity: near-surface (short, tight, pulsed),
    // mid-depth prop-wash (spreading lanes) and deep hull-entrained (broad,
    // long-lived). Never multiplied by (1 - coverage) or (1 - spray): bubbles
    // stay visible underneath foam webs and breaking spray.
    let hull_deep = exp(-(x / max(0.55 * beam + 0.12 * ypos, 0.1)) * (x / max(0.55 * beam + 0.12 * ypos, 0.1)))
        * exp(-ypos / (3.5 * length_m)) * smoothstep(0.0, 0.25 * length_m, ypos)
        * clamp(v / 5.0, 0.0, 1.0) * select(0.0, 1.0, y > 0.0);

    let transom_aerate = select(0.0, transom_band *
        exp(-ypos / (0.30 * length_m)) * smoothstep(0.0, 0.06 * length_m, ypos)
            * (0.45 + 0.55 * transom_pulse) * 0.35,
        y > 0.0);
    let wake_mid = wake_region * exp(-ypos / (1.2 * length_m)) * 0.22 * speed_spray;

    let b_near = clamp((bn_prop + 0.55 * break_spray + transom_aerate) * speed_gate, 0.0, 1.0);
    let b_mid = clamp((bm_prop + wake_mid) * speed_gate, 0.0, 1.0);
    let b_deep = clamp((0.75 * bd_prop + 0.55 * hull_deep) * speed_gate, 0.0, 1.0);
    let bubble = clamp(1.0 - (1.0 - 0.60 * b_near) * (1.0 - 0.45 * b_mid) * (1.0 - 0.35 * b_deep), 0.0, 1.0);

    let height_m = h_wave * (1.0 - 0.30 * coverage) + h_prop;
    return vec4<f32>(coverage, max(bubble, 0.02 * coverage), spray, height_m);
}

@compute @workgroup_size(8, 8, 1)
fn wake_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    fields_out[gid.y * w + gid.x] = cell_fields(gid.x, gid.y);
}

@compute @workgroup_size(8, 8, 1)
fn wake_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let xm = select(gid.x, gid.x - 1u, gid.x > 0u);
    let xp = select(gid.x, gid.x + 1u, gid.x + 1u < w);
    let ym = select(gid.y, gid.y - 1u, gid.y > 0u);
    let yp = select(gid.y, gid.y + 1u, gid.y + 1u < h);
    let hm = fields_out[gid.y * w + xm].w;
    let hp = fields_out[gid.y * w + xp].w;
    let hu = fields_out[ym * w + gid.x].w;
    let hd = fields_out[yp * w + gid.x].w;
    let mpp = params.boat.w;
    var dhdx: f32 = 0.0;
    if (xp != xm) {
        dhdx = (hp - hm) / (f32(xp - xm) * mpp);
    }
    var dhdy: f32 = 0.0;
    if (yp != ym) {
        dhdy = (hd - hu) / (f32(yp - ym) * mpp);
    }
    let nx = -dhdx;
    let ny = -dhdy;
    let inv = 1.0 / sqrt(nx * nx + ny * ny + 1.0);
    normals_out[idx] = vec4<f32>(nx * inv, ny * inv, inv, 0.0);
}
