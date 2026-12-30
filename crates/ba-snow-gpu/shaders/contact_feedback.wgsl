// ---------------------------------------------------------------------------
// Per-vertex snow/wetness/stain contact feedback onto solid / actor meshes
// ---------------------------------------------------------------------------

struct ContactParams {
  counts: vec4<u32>, // vertex_count, has_wet_stain, 0, 0
  timing: vec4<f32>, // frame_dt, radius_cells (1.75), 0, 0
};

struct VertexContact {
  pack_wet: vec4<f32>, // snow_pack, snow_wet, 0, 0
  stain: vec4<f32>,    // r, g, b, a
};

@group(0) @binding(0) var<uniform> c_frame: Frame;
@group(0) @binding(1) var<uniform> c_params: ContactParams;
@group(0) @binding(2) var<storage, read> c_place: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> c_strain_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> c_pages: array<u32>;
@group(0) @binding(5) var<storage, read> c_cells: array<u32>;
@group(0) @binding(6) var<storage, read> c_materials: array<Material>;
@group(0) @binding(7) var<storage, read> c_counters: array<u32>;
@group(0) @binding(8) var<storage, read> c_wet_stain: array<vec4<f32>>;
// World-space vertex position (xyz) and collider adhesion (w) for each tracked vertex.
@group(0) @binding(9) var<storage, read> c_verts: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> c_out: array<VertexContact>;
// World-space vertex normal (xyz) and acceleration magnitude (w) for each tracked vertex.
@group(0) @binding(11) var<storage, read> c_kinematics: array<vec4<f32>>;

@compute @workgroup_size(64)
fn accumulate_contact(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let vi = gid.x + gid.y * (nwg.x * 64u);
  if (vi >= c_params.counts.x) { return; }
  // If full_sort overflowed its block table, the host will grow, re-sort and
  // re-dispatch this pass with valid FullPages/Cells.
  if ((c_counters[7] & 2u) != 0u) { return; }

  let v_in = c_verts[vi];
  let kin = c_kinematics[vi];
  let n_z = clamp(kin.z, -1.0, 1.0);
  let accel = max(kin.w, 0.0);
  let adhesion = max(v_in.w, 0.0);
  let dt_f = c_params.timing.x;

  let dx = c_frame.origin_dx.w;
  let r_cells = c_params.timing.y;
  let x_cells = (v_in.xyz - c_frame.origin_dx.xyz) / dx;
  let max_cell = vec3<i32>(c_frame.pages.xyz * 4u) - vec3<i32>(1);
  // Particles are binned by floor(x_cells - 0.5).
  let g = x_cells - vec3(0.5);
  let lo = max(vec3<i32>(floor(g - vec3(r_cells))), vec3<i32>(0));
  let hi = min(vec3<i32>(floor(g + vec3(r_cells))), max_cell);

  let r2 = r_cells * r_cells;
  let inv_r = 1.0 / max(r_cells, 1e-6);
  let has_ws = c_params.counts.y != 0u;
  let p_limit = c_counters[0];

  var w_sum = 0.0;
  var pack_sum = 0.0;
  var wet_sum = 0.0;
  var stain_rgb = vec3(0.0);
  var stain_a = 0.0;

  if (all(lo <= hi)) {
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let cu = vec3<u32>(u32(cx), u32(cy), u32(cz));
          let b = cu >> vec3(2u);
          let slot = c_pages[page_of(b, c_frame.pages.xyz)];
          if (slot == 0u) { continue; }
          let l = cu & vec3(3u);
          let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
          let start = c_cells[bin];
          let end = min(c_cells[bin + 1u], p_limit);
          for (var n = start; n < end; n++) {
            let raw = c_place[n];
            let pc = vec3<f32>(raw.xyz) / FX;
            let d = pc - x_cells;
            let d2 = dot(d, d);
            if (d2 >= r2) { continue; }
            let attr = bitcast<u32>(c_strain_b[n].w);
            let fill = fill_of(attr);
            let k = 1.0 - sqrt(d2) * inv_r;
            let w = k * k * fill;
            if (w <= 0.0) { continue; }
            let comp = clamp(bitcast<f32>(raw.w), 0.0, 1.0);
            let mat = c_materials[attr & 255u];
            var wet = mat.limits.y;
            if (has_ws) {
              let ws = c_wet_stain[n];
              let sw = unpack2x16unorm(bitcast<u32>(ws.x)).x;
              wet = max(wet, sw);
              let amt = unpack2x16unorm(bitcast<u32>(ws.y)).x;
              if (amt > 0.0) {
                let rg = unpack2x16unorm(bitcast<u32>(ws.z));
                let bm = unpack2x16unorm(bitcast<u32>(ws.w));
                stain_rgb += vec3(rg.x, rg.y, bm.x) * (w * amt);
                stain_a += w * amt;
              }
            }
            w_sum += w;
            pack_sum += w * (0.35 + 0.65 * clamp(comp * 2.0, 0.0, 1.0));
            wet_sum += w * wet;
          }
        }
      }
    }
  }

  // The contact attribute is an apparent coverage fraction. Local supply
  // sets an equilibrium; repeated contact with a trace cannot saturate it.
  // Use the exact constant-rate update so kicks also shed during contact.
  if (!has_ws && wet_sum <= 0.06 * w_sum && c_out[vi].pack_wet.y <= 0.06) {
    var coat = c_out[vi];
    let supply = 1.0 - exp(-w_sum);
    let wet = wet_sum / max(w_sum, 1e-6);
    let facing = 0.65 + 0.35 * smoothstep(-0.8, 0.6, n_z);
    let capacity = facing * supply * (0.55 + 0.45 * pack_sum / max(w_sum, 1e-6));
    let gain = supply * (6.0 + 0.06 * adhesion) * (1.0 + wet);
    let release = 9.81 + adhesion / (130.0 * c_frame.origin_dx.w);
    let loss = 4.5 * max(accel / release - 1.0, 0.0) * (1.0 - 0.8 * coat.pack_wet.y);
    let rate = gain + loss;
    if (rate > 0.0) {
      let equilibrium = capacity * gain / rate;
      coat.pack_wet.x = mix(equilibrium, coat.pack_wet.x, exp(-rate * dt_f));
    }
    coat.pack_wet.y = mix(max(wet, coat.pack_wet.y), coat.pack_wet.y, exp(-9.0 * supply * dt_f)) * exp(-0.12 * loss * dt_f);
    c_out[vi] = coat;
    return;
  }
  if (w_sum <= 1e-6) {
    // Foot lifted clear of snow or outside the domain: keep accumulated snow
    // and shed only under high acceleration / vigorous shake.
    let shed_thresh = 85.0 + 0.25 * min(adhesion, 500.0);
    if (accel > shed_thresh) {
      var cur = c_out[vi];
      let excess = (accel - shed_thresh) / max(shed_thresh, 1.0);
      let shed_rate = min(excess * 4.5, 18.0);
      cur.pack_wet.x = cur.pack_wet.x * exp(-shed_rate * dt_f);
      // Wetness clings much longer than loose packed snow; leave damp trace.
      cur.pack_wet.y = cur.pack_wet.y * exp(-shed_rate * 0.12 * dt_f);
      c_out[vi] = cur;
    }
    return;
  }

  let orient = 0.60 + 0.40 * smoothstep(-0.8, 0.6, n_z);
  let wet_inst = clamp(wet_sum / w_sum, 0.0, 1.0);
  let cov = clamp(w_sum * 0.55, 0.0, 1.0);
  var cur = c_out[vi];

  let pack_target = clamp(pack_sum / w_sum, 0.0, 1.0);
  let pack_rate = (6.0 + 0.06 * min(adhesion, 500.0)) * (1.0 + 0.8 * wet_inst) * orient;
  let pack_gain = 1.0 - exp(-cov * pack_rate * dt_f);
  cur.pack_wet.x = clamp(cur.pack_wet.x + (1.0 - cur.pack_wet.x) * pack_gain * pack_target, 0.0, 1.0);

  if (wet_inst > cur.pack_wet.y) {
    let wet_gain = 1.0 - exp(-cov * 9.0 * dt_f);
    cur.pack_wet.y = clamp(cur.pack_wet.y + (wet_inst - cur.pack_wet.y) * wet_gain, 0.0, 1.0);
  }

  if (stain_a > 1e-6) {
    let s_rgb = clamp(stain_rgb / stain_a, vec3(0.0), vec3(1.0));
    let s_amt = clamp(stain_a / w_sum, 0.0, 1.0);
    let s_gain = (1.0 - exp(-cov * 10.0 * dt_f)) * s_amt;
    let out_a = clamp(cur.stain.w + (1.0 - cur.stain.w) * s_gain, 0.0, 1.0);
    let out_rgb = (cur.stain.xyz * cur.stain.w * (1.0 - s_gain) + s_rgb * s_gain) / max(out_a, 1e-6);
    cur.stain = vec4(clamp(out_rgb, vec3(0.0), vec3(1.0)), out_a);
  }

  c_out[vi] = cur;
}
