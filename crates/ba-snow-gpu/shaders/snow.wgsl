// Cohesive granular solid in Hencky strain. The state is the elastic log
// strain itself, rotated with the material, so no decomposition is needed.
struct Sym {
  d: vec3<f32>, // xx yy zz
  o: vec3<f32>, // xy xz yz
};

fn sym_mul(s: Sym, v: vec3<f32>) -> vec3<f32> {
  return vec3(
    s.d.x * v.x + s.o.x * v.y + s.o.y * v.z,
    s.o.x * v.x + s.d.y * v.y + s.o.z * v.z,
    s.o.y * v.x + s.o.z * v.y + s.d.z * v.z,
  );
}

// `c` is the velocity gradient times the substep.
fn strain_step(e: Sym, c: mat3x3<f32>) -> Sym {
  let w = 0.5 * vec3(c[1].z - c[2].y, c[2].x - c[0].z, c[0].y - c[1].x);
  let half2 = 0.5 * dot(w, w);
  // Second-order rotation of the strain with the material spin.
  let r0 = vec3(1.0 - half2 + 0.5 * w.x * w.x, w.z + 0.5 * w.x * w.y, -w.y + 0.5 * w.x * w.z);
  let r1 = vec3(-w.z + 0.5 * w.x * w.y, 1.0 - half2 + 0.5 * w.y * w.y, w.x + 0.5 * w.y * w.z);
  let r2 = vec3(w.y + 0.5 * w.x * w.z, -w.x + 0.5 * w.y * w.z, 1.0 - half2 + 0.5 * w.z * w.z);
  let r = mat3x3<f32>(r0, r1, r2);
  let m = r * mat3x3<f32>(vec3(e.d.x, e.o.x, e.o.y), vec3(e.o.x, e.d.y, e.o.z), vec3(e.o.y, e.o.z, e.d.z));
  let rows = transpose(r);
  // m * r^T
  let q0 = m[0] * rows[0].x + m[1] * rows[1].x + m[2] * rows[2].x;
  let q1 = m[0] * rows[0].y + m[1] * rows[1].y + m[2] * rows[2].y;
  let q2 = m[0] * rows[0].z + m[1] * rows[1].z + m[2] * rows[2].z;
  let trace = c[0].x + c[1].y + c[2].z;
  let j = determinant(mat3x3<f32>(c[0] + vec3(1.0, 0.0, 0.0), c[1] + vec3(0.0, 1.0, 0.0), c[2] + vec3(0.0, 0.0, 1.0)));
  let fix = (log(max(j, 0.05)) - trace) / 3.0;
  var n: Sym;
  n.d = vec3(q0.x + c[0].x, q1.y + c[1].y, q2.z + c[2].z) + fix;
  n.o = vec3(q1.x + 0.5 * (c[1].x + c[0].y), q2.x + 0.5 * (c[2].x + c[0].z), q2.y + 0.5 * (c[2].y + c[1].z));
  return n;
}

struct Flow {
  strain: Sym,
  stress: Sym, // Kirchhoff, pascal
  compaction: f32,
  damage: f32,
};

fn snow_flow_wet(m: Material, spread: f32, strain: Sym, compaction: f32, damage: f32, extra_wet: f32, melt: f32, glaze: f32) -> Flow {
  var a = compaction;
  var broken = damage;
  // Funicular-regime wet-snow bond collapse (Colbeck 1982; Marshall et al. 1999):
  // once S_w exceeds the pendular threshold (~0.06), liquid films dissolve grain
  // necks, sharply lowering crush cap & cohesion so wetted snow settles into
  // dense granular slush. Refrozen ice glaze locks the crust without raising
  // elastic moduli above 1.0x (preserving the explicit MPM CFL bound).
  let g_lock = smoothstep(0.04, 0.55, glaze);
  let funic = smoothstep(0.06, 0.55, extra_wet) * (1.0 - g_lock);
  let melt_keep = (1.0 - melt) * (1.0 - 0.78 * melt);
  let wet_soft = mix(mix(1.0, 0.08, funic) * melt_keep, 3.0, g_lock);
  let fric_scale = mix(mix(1.0, 0.40, max(funic, melt)), 1.15, g_lock);
  let crush_scale = mix(mix(1.0, 0.08, max(funic, melt)), 3.2, g_lock);
  let swell_scale = (1.0 - max(funic, melt)) * (1.0 - 0.8 * g_lock);
  let stiff_soft = mix(mix(1.0, 0.30, max(funic * 0.72, melt)), 1.0, g_lock);
  var volume = strain.d.x + strain.d.y + strain.d.z;
  var dev = strain.d - volume / 3.0;
  var off = strain.o;
  // Irreversible first-wetting capillary densification: relax compressive
  // elastic strain into plastic compaction until the skeleton reaches dense
  // wet-snow packing (~400-450 kg/m^3 equivalent). Strictly stable (no spike).
  if (funic > 0.0 && volume < 0.0) {
    let target_a = min(m.elastic.w * 0.46, 0.58);
    if (a < target_a) {
      let settle = min(min(-volume * (0.22 * funic), target_a - a), 0.04);
      volume += settle;
      a += settle;
    }
  }
  let dense = clamp(a, -0.7, m.elastic.w);
  let stiff = exp(m.elastic.z * min(dense, m.limits.x));
  let bulk = m.elastic.x * stiff * stiff_soft;
  let shear2 = m.elastic.y * stiff * stiff_soft;
  let strength = (1.0 + m.extra.z * (2.0 * spread - 1.0)) * exp(m.bond.x * dense);

  // Crushing: pores collapse and the snow hardens towards ice. Separated
  // grains carry no pressure until they have closed up again.
  let closed = clamp(1.0 + a * 12.0, 0.0, 1.0);
  let pores = 1.0 + 0.5 * m.extra.z * (2.0 * spread - 1.0);
  let friction = m.flow.x * fric_scale;
  let bond = 1.0 - broken * (1.0 - m.extra.w);
  let tensile = m.strength.z * strength * bond * wet_soft;
  let glue = m.strength.w * strength * bond * wet_soft;
  var p = -bulk * volume;
  let size = sqrt(dot(dev, dev) + 2.0 * dot(off, off));
  var q = shear2 * size;
  // The cap is an ellipse in pressure and shear: snow under a boot gives way
  // by losing pore space, not by flowing out sideways.
  let first = a;
  for (var i = 0; i < 4; i++) {
    let now = clamp(a, -0.7, m.elastic.w);
    let open = 1.0 - exp(now - m.elastic.w);
    let half_crush = 0.5 * max(m.strength.x * crush_scale * pores * exp(m.strength.y * now) * closed / max(open, 0.02), 1.0);
    // Growth of the cap with log compaction, including the closing pores.
    let growth = m.strength.y + select(0.0, 12.0 / max(closed, 0.05), closed > 0.0 && closed < 1.0)
      + select(0.0, (1.0 - open) / max(open, 0.02), open > 0.02);
    if (p <= half_crush) { break; }
    let height = friction * half_crush + glue;
    let u = p / half_crush - 1.0;
    let w = q / height;
    let r = sqrt(u * u + w * w);
    if (r <= 1.001) { break; }
    let fp = u / (r * half_crush);
    let gp = fp * select(m.extra.x, 1.0, w < 0.05); // collapse is not fully associated
    let fq = w / (r * height);
    let harden = gp * growth * (u * (1.0 + u) + w * w * friction * half_crush / height) / r;
    let step = (r - 1.0) / (bulk * fp * gp + shear2 * fq * fq + harden);
    a += step * gp;
    p -= bulk * step * gp;
    q = max(q - shear2 * step * fq, 0.0);
  }
  a = min(a, m.elastic.w);
  if (a > first) {
    broken = max(broken - m.flow.w * (a - first), 0.0);
    volume = -p / bulk;
  }
  if (p < -tensile) {
    let d = (-tensile - p) / bulk;
    volume -= d;
    a = max(a - d, -4.0);
    broken = min(broken + d * m.flow.y, 1.0);
    p = -tensile;
  }
  let limit = friction * max(p, 0.0) + glue * clamp(1.0 + p / max(tensile, 1.0), 0.0, 1.0);
  if (q > limit) {
    let slip = (q - limit) / shear2;
    broken = min(broken + slip * m.flow.z, 1.0);
    q = limit;
    if (p > 0.0) {
      // Grains climb over each other as loaded snow shears: it swells and
      // lifts the rim of a print.
      let swell = min(m.limits.z * swell_scale * slip, max(a + 0.35, 0.0));
      a -= swell;
      volume -= swell;
      p = -bulk * volume;
    }
  }
  let keep = min(q / max(shear2 * size, 1e-12), 1.0);
  dev *= keep;
  off *= keep;
  broken *= select(1.0, 1.0 - m.bond.y, p > 0.0);
  var f: Flow;
  f.strain = Sym(dev + volume / 3.0, off);
  f.stress = Sym(shear2 * dev + bulk * volume, shear2 * off);
  f.compaction = a;
  f.damage = broken;
  return f;
}

fn snow_flow(m: Material, spread: f32, strain: Sym, compaction: f32, damage: f32, support: f32) -> Flow {
  // In dry snow residual interlock requires confinement. On an opening
  // crack, remove residual tension and shear; compression still sees the cap.
  var dry = m;
  let opening = 1.0 - smoothstep(0.15, 0.45, support);
  let loose = smoothstep(0.5, 1.0, damage) * (1.0 - smoothstep(0.0, 0.25, m.limits.y));
  dry.extra.w *= 1.0 - loose * opening;
  dry.limits.z *= 1.0 - loose * opening;
  return snow_flow_wet(dry, spread, strain, compaction, damage, 0.0, 0.0, 0.0);
}