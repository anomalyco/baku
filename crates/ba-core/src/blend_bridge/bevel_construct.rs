//! Per-vertex setup, offset clamping and the `BM_mesh_bevel` driver with the
//! modifier's edge tagging.
use super::*;

#[derive(Clone, Copy)]
struct ProfilePt {
    x: f32,
    y: f32,
    h1: u8,
    h2: u8,
    h1_loc: [f32; 2],
    h2_loc: [f32; 2],
}

fn forward_diff_bezier(q0: f32, q1: f32, q2: f32, q3: f32, it: usize) -> Vec<f32> {
    let f1 = it as f32;
    let rt0 = q0;
    let rt1 = 3.0 * (q1 - q0) / f1;
    let f2 = f1 * f1;
    let rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f2;
    let f3 = f2 * f1;
    let rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f3;
    let mut a0 = rt0;
    let mut a1 = rt1 + rt2 + rt3;
    let mut a2 = 2.0 * rt2 + 6.0 * rt3;
    let a3 = 6.0 * rt3;
    let mut out = Vec::with_capacity(it + 1);
    for _ in 0..=it {
        out.push(a0);
        a0 += a1;
        a1 += a2;
        a2 += a3;
    }
    out
}

fn calc_path_handles(path: &mut [ProfilePt]) {
    let n = path.len();
    for i in 0..n {
        let p = path[i];
        if p.h1 == 0 && p.h2 == 0 {
            continue;
        }
        let pt = [p.x, p.y];
        let prev = if i == 0 {
            [2.0 * pt[0] - path[1].x, 2.0 * pt[1] - path[1].y]
        } else {
            [path[i - 1].x, path[i - 1].y]
        };
        let next = if i + 1 == n {
            [2.0 * pt[0] - path[n - 2].x, 2.0 * pt[1] - path[n - 2].y]
        } else {
            [path[i + 1].x, path[i + 1].y]
        };
        let da = [pt[0] - prev[0], pt[1] - prev[1]];
        let db = [next[0] - pt[0], next[1] - pt[1]];
        let mut len_a = (da[0] * da[0] + da[1] * da[1]).sqrt();
        let mut len_b = (db[0] * db[0] + db[1] * db[1]).sqrt();
        if len_a == 0.0 {
            len_a = 1.0;
        }
        if len_b == 0.0 {
            len_b = 1.0;
        }
        if p.h1 == 1 || p.h2 == 1 {
            let tvec = [db[0] / len_b + da[0] / len_a, db[1] / len_b + da[1] / len_a];
            let len = (tvec[0] * tvec[0] + tvec[1] * tvec[1]).sqrt() * 2.5614;
            if len != 0.0 {
                if p.h1 == 1 {
                    let la = len_a / len;
                    path[i].h1_loc = [pt[0] - la * tvec[0], pt[1] - la * tvec[1]];
                }
                if p.h2 == 1 {
                    let lb = len_b / len;
                    path[i].h2_loc = [pt[0] + lb * tvec[0], pt[1] + lb * tvec[1]];
                }
            }
        }
        if p.h1 == 2 {
            path[i].h1_loc = [pt[0] - da[0] / 3.0, pt[1] - da[1] / 3.0];
        }
        if p.h2 == 2 {
            path[i].h2_loc = [pt[0] + db[0] / 3.0, pt[1] + db[1] / 3.0];
        }
    }
}

fn create_profile_samples(
    path: &mut [ProfilePt],
    n_segments: usize,
    sample_straight: bool,
) -> Vec<[f32; 2]> {
    let totedges = path.len() - 1;
    calc_path_handles(path);
    let angle_v2 = |a: [f32; 2], b: [f32; 2]| -> f32 {
        let la = (a[0] * a[0] + a[1] * a[1]).sqrt();
        let lb = (b[0] * b[0] + b[1] * b[1]).sqrt();
        if la == 0.0 || lb == 0.0 {
            return 0.0;
        }
        let na = [a[0] / la, a[1] / la];
        let nb = [b[0] / lb, b[1] / lb];
        (na[0] * nb[0] + na[1] * nb[1]).clamp(-1.0, 1.0).acos()
    };
    let mut curve_sorted: Vec<(usize, f32)> = (0..totedges)
        .map(|i| {
            let s = [path[i].h2_loc[0] - path[i].x, path[i].h2_loc[1] - path[i].y];
            let e = [
                path[i + 1].x - path[i + 1].h1_loc[0],
                path[i + 1].y - path[i + 1].h1_loc[1],
            ];
            (i, angle_v2(s, e))
        })
        .collect();
    curve_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));

    let is_curved = |p: &[ProfilePt], i: usize| p[i].h2 != 2 || p[i + 1].h1 != 2;
    let mut n_samples = vec![0usize; totedges];
    let n_left = if n_segments >= totedges {
        if sample_straight {
            let n_common = n_segments / totedges;
            n_samples.fill(n_common);
            n_segments % totedges
        } else {
            let mut n_curved = (0..totedges).filter(|&i| is_curved(path, i)).count();
            if n_curved == 0 {
                n_curved = totedges;
            }
            let left = n_segments - (totedges - n_curved);
            let n_common = left / n_curved;
            if n_common > 0 {
                for (i, s) in n_samples.iter_mut().enumerate() {
                    if is_curved(path, i) || n_curved == totedges {
                        *s += n_common;
                    } else {
                        *s = 1;
                    }
                }
            }
            left - n_common * n_curved
        }
    } else {
        n_segments
    };
    for &(edge_idx, _) in curve_sorted.iter().take(n_left) {
        n_samples[edge_idx] += 1;
    }

    let mut out = vec![[0.0f32; 2]; n_segments + 1];
    let mut i_sample = 0usize;
    for i in 0..totedges {
        let ns = n_samples[i];
        if ns > 0 {
            let xs = forward_diff_bezier(
                path[i].x,
                path[i].h2_loc[0],
                path[i + 1].h1_loc[0],
                path[i + 1].x,
                ns,
            );
            let ys = forward_diff_bezier(
                path[i].y,
                path[i].h2_loc[1],
                path[i + 1].h1_loc[1],
                path[i + 1].y,
                ns,
            );
            for k in 0..=ns {
                out[i_sample + k] = [xs[k], ys[k]];
            }
            i_sample += ns;
        }
    }
    out
}

fn sample_curve_profile(
    cp: ba_data_abi::blend::Value<'_>,
    n_segments: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let path_len = usize::try_from(cp.int("path_len")).ok()?;
    if path_len < 2 || n_segments == 0 {
        return None;
    }
    let pts_raw: Vec<_> = cp.array("path").take(path_len).collect();
    if pts_raw.len() != path_len {
        return None;
    }
    let mut path = Vec::with_capacity(path_len);
    for pt in pts_raw {
        let x = pt.float("x");
        let y = pt.float("y");
        let h1 = pt.int("h1") as u8;
        let h2 = pt.int("h2") as u8;
        let h1_loc = pt.floats::<2>("h1_loc");
        let h2_loc = pt.floats::<2>("h2_loc");
        if !x.is_finite()
            || !y.is_finite()
            || !h1_loc[0].is_finite()
            || !h1_loc[1].is_finite()
            || !h2_loc[0].is_finite()
            || !h2_loc[1].is_finite()
        {
            return None;
        }
        path.push(ProfilePt {
            x,
            y,
            h1,
            h2,
            h1_loc,
            h2_loc,
        });
    }
    let flag = cp.int("flag");
    let even_lengths = flag & (1 << 3) != 0;
    let straight_edges = flag & (1 << 2) != 0;
    let pts = if even_lengths {
        // PROF_TABLE_MAX = 512 in curveprofile.cc:29.
        let n_table = ((path_len - 1) * 16 + 1).clamp(1, 512);
        let mut table = if n_table > 1 {
            create_profile_samples(&mut path, n_table - 1, false)
        } else {
            vec![[0.0, 1.0]; 2]
        };
        table[n_table - 1] = [0.0, 1.0];
        let dist =
            |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let total_len: f32 = (0..n_table - 1).map(|i| dist(table[i], table[i + 1])).sum();
        let seg_len = total_len / n_segments as f32;
        let mut out = vec![[0.0f32; 2]; n_segments + 1];
        out[0] = table[0];
        out[n_segments] = table[n_table - 1];
        if total_len > 0.0 {
            let mut d_next = dist(table[0], table[1]);
            let mut d_prev = 0.0f32;
            let mut i_tab = 0usize;
            let mut seg_left = seg_len;
            for item in out.iter_mut().take(n_segments).skip(1) {
                while d_next < seg_left && i_tab + 2 < n_table {
                    seg_left -= d_next;
                    i_tab += 1;
                    d_next = dist(table[i_tab], table[i_tab + 1]);
                    d_prev = 0.0;
                }
                let denom = d_prev + d_next;
                let fac = if denom > 0.0 {
                    ((d_prev + seg_left) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                *item = [
                    table[i_tab][0] + (table[i_tab + 1][0] - table[i_tab][0]) * fac,
                    table[i_tab][1] + (table[i_tab + 1][1] - table[i_tab][1]) * fac,
                ];
                d_next -= seg_left;
                d_prev += seg_left;
                seg_left = seg_len;
            }
        }
        out
    } else {
        create_profile_samples(&mut path, n_segments, straight_edges)
    };
    let mut xvals = Vec::with_capacity(n_segments + 1);
    let mut yvals = Vec::with_capacity(n_segments + 1);
    for p in pts {
        xvals.push(p[1] as f64);
        yvals.push(p[0] as f64);
    }
    Some((xvals, yvals))
}

impl Params {
    /// The saved BevelModifierData settings this port covers.
    pub(in crate::blend_bridge::eval) fn decode_with_extra(
        raw: ba_data_abi::blend::Value<'_>,
        material_slots: usize,
    ) -> Option<(Self, ExtraParams)> {
        let flags = raw.int("flags") as u16;
        let miter_outer = match raw.int("miter_outer") {
            0 => Miter::Sharp,
            1 => Miter::Patch,
            2 => Miter::Arc,
            _ => return None,
        };
        let miter_inner = match raw.int("miter_inner") {
            0 => Miter::Sharp,
            2 => Miter::Arc,
            _ => return None,
        };
        let profile_type = raw.int("profile_type");
        let affect_type = if raw.field("affect_type").is_some() {
            raw.int("affect_type")
        } else {
            1
        };
        let spread = if raw.field("spread").is_some() {
            raw.float("spread")
        } else {
            0.1
        };
        let face_str_mode = raw.int("face_str_mode");
        if !matches!(affect_type, 0 | 1)
            || !matches!(profile_type, 0 | 1)
            || raw.int("vmesh_method") != 0
            || !(0..=3).contains(&face_str_mode)
            || raw.int("edge_flags") != 0
        {
            return None;
        }
        let (offset, profile, segments) =
            (raw.float("value"), raw.float("profile"), raw.int("res"));
        if !(offset > 0.
            && offset.is_finite()
            && (profile_type == 1 || (0.0..=1.0).contains(&profile)))
            // RNA hard range of BevelModifier.segments (rna_modifier.cc).
            || segments > 1000
            || !spread.is_finite()
            || !raw.float("bevel_angle").is_finite()
        {
            return None;
        }
        let lim_flags = raw.int("lim_flags");
        let use_vgroup = lim_flags == 32;
        let affect_vertices = affect_type == 0;
        let limit = match lim_flags {
            0 => Limit::None,
            // In Blender 5.3, ANGLE limit only applies to edge bevels; for
            // vertex-only bevels it behaves as NONE.
            8 => {
                if affect_vertices {
                    Limit::None
                } else {
                    Limit::Angle(raw.float("bevel_angle"))
                }
            }
            16 | 32 => Limit::Weight,
            _ => return None,
        };
        let seg = usize::try_from(segments).ok()?.max(1);
        let custom_profile = if profile_type == 1 {
            let cp = raw
                .follow("custom_profile")
                .filter(|v| v.ty() == "CurveProfile")?;
            if seg <= 1 {
                Some(CustomSpacing {
                    xvals: Vec::new(),
                    yvals: Vec::new(),
                    xvals_2: Vec::new(),
                    yvals_2: Vec::new(),
                })
            } else {
                let seg_2 = seg.next_power_of_two().max(4);
                let (xvals, yvals) = sample_curve_profile(cp, seg)?;
                let (xvals_2, yvals_2) = if seg_2 == seg {
                    (xvals.clone(), yvals.clone())
                } else {
                    sample_curve_profile(cp, seg_2)?
                };
                Some(CustomSpacing {
                    xvals,
                    yvals,
                    xvals_2,
                    yvals_2,
                })
            }
        } else {
            None
        };
        Some((
            Self {
                offset: raw.float("value"),
                offset_type: match raw.int("val_flags") {
                    0 => OffsetType::Offset,
                    1 => OffsetType::Width,
                    2 => OffsetType::Depth,
                    _ => return None,
                },
                seg,
                profile: raw.float("profile"),
                limit,
                limit_offset: flags & (1 << 13) == 0,
                loop_slide: flags & (1 << 14) == 0,
                mat_nr: (raw.int("mat") as i32).clamp(-1, i32::try_from(material_slots).ok()? - 1),
                miter_outer,
                miter_inner,
                spread,
            },
            ExtraParams {
                custom_profile,
                harden_normals: flags & (1 << 15) != 0,
                affect_vertices,
                face_str_mode: face_str_mode as u8,
                use_vgroup,
                vgroup_name: if use_vgroup {
                    raw.string("defgrp_name").to_owned()
                } else {
                    String::new()
                },
                invert_vgroup: flags & (1 << 2) != 0,
                vert_weights: None,
            },
        ))
    }
}

impl Bevel {
    fn edge_face_angle(&self, e: &EdgeHalf) -> f32 {
        if e.fprev != NIL && e.fnext != NIL {
            PI - angle_normalized(self.fno(e.fprev), self.fno(e.fnext))
        } else {
            0.
        }
    }

    /// contig_ldata_across_edge for the float2 corner layers.
    fn contig_ldata_across_edge(&self, e: u32, f1: u32, f2: u32) -> bool {
        if self.bm.uv.is_empty() {
            return true;
        }
        let loops = self.bm.loops_of_edge(e);
        if loops.len() != 2 {
            return false;
        }
        let (mut lef1, mut lef2) = (loops[0], loops[1]);
        let l = &self.bm.loops.items;
        if l[lef1 as usize].f == f2 {
            std::mem::swap(&mut lef1, &mut lef2);
        }
        if l[lef1 as usize].f != f1 || l[lef2 as usize].f != f2 {
            return false;
        }
        if l[lef1 as usize].v == l[lef2 as usize].v {
            return false;
        }
        let pairs = [(lef1, l[lef2 as usize].next), (l[lef1 as usize].next, lef2)];
        self.bm.uv.iter().all(|layer| {
            pairs.iter().all(|&(a, b)| {
                let (a, b) = (layer[a as usize], layer[b as usize]);
                let d = [a[0] - b[0], a[1] - b[1]];
                d[0] * d[0] + d[1] * d[1] < 0.00001
            })
        })
    }

    /// math_layer_info_init: UV-connected face components for odd segment
    /// counts, the topmost as 0 and the bottom-most as 1.
    fn math_layer_info_init(&mut self) {
        if self.bm.uv.is_empty() || self.p.seg.is_multiple_of(2) {
            return;
        }
        let totface = self.bm.faces.len();
        let mut face_component = vec![u32::MAX; totface];
        let mut in_stack = vec![false; totface];
        let mut current = 0u32;
        for f in 0..totface {
            if face_component[f] != u32::MAX || in_stack[f] {
                continue;
            }
            let mut stack = vec![f as u32];
            in_stack[f] = true;
            while let Some(bmf) = stack.pop() {
                in_stack[bmf as usize] = false;
                if face_component[bmf as usize] != u32::MAX {
                    continue;
                }
                face_component[bmf as usize] = current;
                for l in self.bm.loops_of_face(bmf) {
                    let bme = self.bm.loops.items[l as usize].e;
                    for lo in self.bm.loops_of_edge(bme) {
                        let other = self.bm.loops.items[lo as usize].f;
                        if other == bmf
                            || face_component[other as usize] != u32::MAX
                            || in_stack[other as usize]
                        {
                            continue;
                        }
                        if self.contig_ldata_across_edge(bme, bmf, other) {
                            stack.push(other);
                            in_stack[other as usize] = true;
                        }
                    }
                }
            }
            current += 1;
        }
        if current > 1 {
            let (mut top_z, mut top) = (-1e30f32, 0);
            let (mut bot_z, mut bot) = (1e30f32, 0);
            for (f, &component) in face_component.iter().enumerate() {
                let fz = self.face_center_bounds(f as u32)[2];
                if fz > top_z {
                    top_z = fz;
                    top = component;
                }
                if fz < bot_z {
                    bot_z = fz;
                    bot = component;
                }
            }
            let swap = |fc: &mut [u32], c1: u32, c2: u32| {
                if c1 != c2 {
                    for c in fc.iter_mut() {
                        if *c == c1 {
                            *c = c2;
                        } else if *c == c2 {
                            *c = c1;
                        }
                    }
                }
            };
            let first = face_component[0];
            swap(&mut face_component, first, top);
            if bot != top {
                if bot == 0 {
                    bot = top;
                }
                let second = face_component[1];
                swap(&mut face_component, second, bot);
            }
        }
        self.face_component = face_component;
    }

    fn edges_face_connected_at_vert(&self, bme1: u32, bme2: u32) -> bool {
        self.bm.loops_of_edge(bme1).into_iter().any(|l| {
            let lp = &self.bm.loops.items[l as usize];
            self.bm.loops.items[lp.prev as usize].e == bme2
                || self.bm.loops.items[lp.next as usize].e == bme2
        })
    }

    /// Charge work to what the caller paid for this bevel, then to the
    /// modifier budget.
    fn spend(&mut self, cost: usize) -> Result<(), ()> {
        let paid = cost.min(self.paid);
        self.paid -= paid;
        super::super::charge(&mut self.remaining, cost - paid).map_err(drop)
    }

    /// bevel_edge_order_extend. Blender's search is exponential in the
    /// faces bridging a vertex fan and recurses once per edge; here the
    /// recursion is a stack and every step is charged.
    fn bevel_edge_order_extend(
        &mut self,
        v: u32,
        edges: &mut [u32],
        tag: &mut HashMap<u32, bool>,
        i: usize,
    ) -> Result<usize, ()> {
        struct Call {
            j: usize,
            sucs: std::vec::IntoIter<u32>,
            bestj: usize,
            save_path: Vec<u32>,
        }
        let mut calls: Vec<Call> = Vec::new();
        let mut enter = Some(i);
        loop {
            if let Some(j) = enter.take() {
                self.spend(1)?;
                let bme = edges[j];
                let mut sucs = Vec::new();
                for l in self.bm.loops_of_edge(bme) {
                    let lp = &self.bm.loops.items[l as usize];
                    let bme2 = if lp.v == v {
                        self.bm.loops.items[lp.prev as usize].e
                    } else {
                        self.bm.loops.items[lp.next as usize].e
                    };
                    if !tag.get(&bme2).copied().unwrap_or(false) {
                        sucs.push(bme2);
                    }
                }
                calls.push(Call {
                    j,
                    sucs: sucs.into_iter(),
                    bestj: j,
                    save_path: Vec::new(),
                });
            }
            let call = calls.last_mut().ok_or(())?;
            let j = call.j;
            if j + 1 < edges.len()
                && let Some(nextbme) = call.sucs.next()
            {
                edges[j + 1] = nextbme;
                tag.insert(nextbme, true);
                enter = Some(j + 1);
                continue;
            }
            let Some(done) = calls.pop() else {
                return Err(());
            };
            for (e, &saved) in edges[j + 1..=done.bestj].iter_mut().zip(&done.save_path) {
                *e = saved;
                tag.insert(saved, true);
            }
            let tryj = done.bestj;
            let Some(call) = calls.last_mut() else {
                return Ok(tryj);
            };
            let j = call.j;
            if tryj > call.bestj
                || (tryj == call.bestj && self.edges_face_connected_at_vert(edges[tryj], edges[0]))
            {
                call.bestj = tryj;
                call.save_path = edges[j + 1..=tryj].to_vec();
            }
            for e in &mut edges[j + 1..=tryj] {
                tag.insert(*e, false);
                *e = NIL;
            }
            self.spend(tryj - j)?;
        }
    }

    fn fast_bevel_edge_order(
        &self,
        v: u32,
        edges: &mut [u32],
        tag: &mut HashMap<u32, bool>,
        disk: &[u32],
    ) -> bool {
        let mut bme = edges[0];
        if self.bm.edges.items[bme as usize].l == NIL {
            return false;
        }
        let _ = v;
        for i in 1..edges.len() {
            let mut num_shared_face = 0;
            let mut first_suc = NIL;
            for &bme2 in disk {
                if tag.get(&bme2).copied().unwrap_or(false) {
                    continue;
                }
                for l in self.bm.loops_of_edge(bme2) {
                    let f = self.bm.loops.items[l as usize].f;
                    if self.bm.face_edge_share_loop(f, bme) != NIL {
                        num_shared_face += 1;
                        if first_suc == NIL {
                            first_suc = bme2;
                        }
                    }
                }
                if num_shared_face >= 3 {
                    break;
                }
            }
            if num_shared_face == 1 || (i == 1 && num_shared_face == 2) {
                bme = first_suc;
                edges[i] = bme;
                tag.insert(bme, true);
            } else {
                for e in &mut edges[1..i] {
                    tag.insert(*e, false);
                    *e = NIL;
                }
                return false;
            }
        }
        true
    }

    /// bevel_vert_construct: the CCW-ordered EdgeHalfs around a tagged vert
    /// with their offset specs. None when the vertex is not beveled; Err
    /// for layouts this port does not cover.
    fn bevel_vert_construct(&mut self, v: u32) -> Result<Option<usize>, ()> {
        let disk = self.bm.edges_of_vert(v);
        let mut tag: HashMap<u32, bool> = HashMap::new();
        let mut nsel = 0;
        let mut tot_edges = 0;
        let mut first_bme = NIL;
        for &bme in &disk {
            let face_count = self.bm.edge_face_count(bme);
            if self.bm.edges.items[bme as usize].tag {
                nsel += 1;
                if first_bme == NIL {
                    first_bme = bme;
                }
            }
            if face_count == 1 {
                first_bme = bme;
            }
            if face_count > 0 {
                tot_edges += 1;
            } else {
                // Wire edges need bevel_reattach_wires.
                return Err(());
            }
        }
        if first_bme == NIL {
            first_bme = self.bm.verts.items[v as usize].e;
        }
        if nsel == 0 && !self.extra.affect_vertices {
            self.bm.verts.items[v as usize].tag = false;
            return Ok(None);
        }
        let ntot = tot_edges;
        if ntot < 2 {
            return Err(());
        }
        let mut edges = vec![NIL; ntot];
        let mut i = 0;
        loop {
            edges[i] = first_bme;
            tag.insert(first_bme, true);
            if i == 0 && self.fast_bevel_edge_order(v, &mut edges, &mut tag, &disk) {
                break;
            }
            i = self.bevel_edge_order_extend(v, &mut edges, &mut tag, i)? + 1;
            if i >= ntot {
                break;
            }
            first_bme = NIL;
            for &bme in &disk {
                if tag.get(&bme).copied().unwrap_or(false) {
                    continue;
                }
                if first_bme == NIL {
                    first_bme = bme;
                }
                if self.bm.edge_face_count(bme) == 1 {
                    first_bme = bme;
                    break;
                }
            }
            if first_bme == NIL {
                return Err(());
            }
        }
        let mut fprev = vec![NIL; ntot];
        let mut fnext = vec![NIL; ntot];
        for i in 0..ntot {
            let i2 = if i == ntot - 1 { 0 } else { i + 1 };
            if fnext[i] != NIL || fprev[i2] != NIL {
                continue;
            }
            let (bme, bme2) = (edges[i], edges[i2]);
            let mut bestf = NIL;
            for l in self.bm.loops_of_edge(bme) {
                let lp = &self.bm.loops.items[l as usize];
                if (self.bm.loops.items[lp.prev as usize].e == bme2
                    || self.bm.loops.items[lp.next as usize].e == bme2)
                    && (bestf == NIL || lp.v == v)
                {
                    bestf = lp.f;
                }
                if bestf != NIL {
                    fnext[i] = bestf;
                    fprev[i2] = bestf;
                }
            }
        }
        let first = self.eh.len();
        for i in 0..ntot {
            let bme = edges[i];
            let is_bev = self.bm.edges.items[bme as usize].tag;
            self.eh.push(EdgeHalf {
                e: bme,
                fprev: fprev[i],
                fnext: fnext[i],
                leftv: NONE,
                rightv: NONE,
                seg: if is_bev { self.p.seg } else { 0 },
                is_bev,
                is_rev: self.ends(bme)[1] == v,
                ..EdgeHalf::default()
            });
        }
        if ntot > 1 {
            let mut ccw_test_sum = 0;
            for i in 0..ntot {
                let f = self.eh[first + i].fnext;
                if f == NIL {
                    continue;
                }
                let la = self.bm.face_edge_share_loop(f, self.eh[first + i].e);
                let lb = self
                    .bm
                    .face_edge_share_loop(f, self.eh[first + (i + 1) % ntot].e);
                if la != NIL && lb != NIL {
                    ccw_test_sum += if self.bm.loops.items[lb as usize].next == la {
                        1
                    } else {
                        -1
                    };
                }
            }
            if ccw_test_sum < 0 {
                let flip = |e: &mut EdgeHalf| std::mem::swap(&mut e.fprev, &mut e.fnext);
                for i in 0..ntot / 2 {
                    self.eh.swap(first + i, first + ntot - i - 1);
                    flip(&mut self.eh[first + i]);
                    flip(&mut self.eh[first + ntot - i - 1]);
                }
                if ntot % 2 == 1 {
                    flip(&mut self.eh[first + ntot / 2]);
                }
            }
        }
        for i in 0..ntot {
            let at = first + i;
            self.eh[at].next = first + (i + 1) % ntot;
            self.eh[at].prev = first + (i + ntot - 1) % ntot;
            let e = self.eh[at].clone();
            let mut spec = 0.;
            if e.is_bev {
                spec = match self.p.offset_type {
                    OffsetType::Offset => self.p.offset,
                    OffsetType::Width => {
                        let z = (2. * (self.edge_face_angle(&e) / 2.).sin()).abs();
                        if z < EPSILON {
                            0.01 * self.p.offset
                        } else {
                            self.p.offset / z
                        }
                    }
                    OffsetType::Depth => {
                        let z = (self.edge_face_angle(&e) / 2.).cos().abs();
                        if z < EPSILON {
                            0.01 * self.p.offset
                        } else {
                            self.p.offset / z
                        }
                    }
                };
                if self.p.limit == Limit::Weight {
                    spec *= self.bm.edges.items[e.e as usize].weight;
                }
            }
            let is_seam = if e.fprev != NIL && e.fnext != NIL {
                !self.contig_ldata_across_edge(e.e, e.fprev, e.fnext)
            } else {
                true
            };
            let eh = &mut self.eh[at];
            eh.offset_l_spec = spec;
            eh.offset_r_spec = spec;
            eh.offset_l = spec;
            eh.offset_r = spec;
            eh.is_seam = is_seam;
        }
        let bv = self.bvs.len();
        self.bvs.push(BevVert {
            v,
            edgecount: ntot,
            selcount: nsel,
            any_seam: false,
            edges: first,
            vmesh: VMesh {
                mesh: Vec::new(),
                boundstart: NONE,
                count: 0,
                seg: self.p.seg,
                kind: MeshKind::None,
            },
        });
        self.vert_hash.insert(v, bv);
        Ok(Some(bv))
    }

    fn angle3(&self, a: u32, b: u32, c: u32) -> f32 {
        let vec1 = normalized(sub(self.co(b), self.co(a)));
        let vec2 = normalized(sub(self.co(b), self.co(c)));
        angle_normalized(vec1, vec2)
    }

    fn edge_length(&self, e: u32) -> f32 {
        let [a, b] = self.ends(e);
        dist(self.co(a), self.co(b))
    }

    /// geometry_collide_offset: the offset at which the clone of edge B
    /// collapses or slides off its unbeveled neighbours.
    fn geometry_collide_offset(&self, eb: EH) -> f32 {
        let no_collide_offset = (self.p.offset as f64 + 1e6) as f32;
        let mut limit = no_collide_offset;
        if self.p.offset == 0. {
            return no_collide_offset;
        }
        let ebh = &self.eh[eb];
        let mut kb = ebh.offset_l_spec;
        let ea = ebh.next;
        let eah = &self.eh[ea];
        let ka = eah.offset_r_spec;
        let [b1, b2] = self.ends(ebh.e);
        let (vb, mut vc) = if ebh.is_rev { (b2, b1) } else { (b1, b2) };
        let [a1, a2] = self.ends(eah.e);
        let va = if eah.is_rev { a1 } else { a2 };
        let l = &self.bm.loops.items;
        let (kc, vd, ec_edge);
        if let Some((ebother, bvc)) = self.find_other_end_edge_half(eb) {
            let ec = &self.eh[self.eh[ebother].prev];
            vc = self.bvs[bvc].v;
            kc = ec.offset_l_spec;
            let [c1, c2] = self.ends(ec.e);
            vd = if ec.is_rev { c1 } else { c2 };
            ec_edge = ec.e;
        } else {
            kc = 0.;
            ec_edge = NIL;
            if ebh.fnext == NIL {
                return no_collide_offset;
            }
            let lb = self.bm.face_edge_share_loop(ebh.fnext, ebh.e);
            if lb == NIL {
                return no_collide_offset;
            }
            let lbn = l[lb as usize].next;
            if l[lbn as usize].v == vc {
                vd = l[l[lbn as usize].next as usize].v;
            } else if l[lb as usize].v == vc {
                vd = l[l[lb as usize].prev as usize].v;
            } else {
                return no_collide_offset;
            }
        }
        if eah.e == ebh.e || ec_edge == ebh.e {
            return no_collide_offset;
        }
        let th1 = self.angle3(va, vb, vc);
        let th2 = self.angle3(vb, vc, vd);
        let (sin1, sin2, cos1, cos2) = (th1.sin(), th2.sin(), th1.cos(), th2.cos());
        let safe_divide = |a: f32, b: f32| if b != 0. { a / b } else { 0. };
        let mut projected = safe_divide(ka + cos1 * kb, sin1) + safe_divide(kc + cos2 * kb, sin2);
        if projected > EPSILON {
            projected = self.p.offset * (dist(self.co(vb), self.co(vc)) / projected);
            if projected > EPSILON {
                limit = projected;
            }
        }
        if kb > f32::EPSILON && (ka == 0. || kc == 0.) {
            kb = self.p.offset / kb;
            let slide = |mut lp: u32, th: f32, forward: bool| {
                let mut side_slide = 0f32;
                let mut exterior_angle = 0f32;
                let mut first = true;
                while exterior_angle < 0.0001 {
                    if first {
                        exterior_angle = PI - th;
                        first = false;
                    } else if forward {
                        lp = l[lp as usize].next;
                        let (p, n) = (l[lp as usize].prev, l[lp as usize].next);
                        exterior_angle +=
                            PI - self.angle3(l[p as usize].v, l[lp as usize].v, l[n as usize].v);
                    } else {
                        lp = l[lp as usize].prev;
                        let n = l[lp as usize].next;
                        let nn = l[n as usize].next;
                        exterior_angle +=
                            PI - self.angle3(l[lp as usize].v, l[n as usize].v, l[nn as usize].v);
                    }
                    side_slide += self.edge_length(l[lp as usize].e) * exterior_angle.sin();
                }
                side_slide
            };
            if ka == 0. {
                let la = self.bm.face_edge_share_loop(ebh.fnext, eah.e);
                if la != NIL {
                    limit = limit.min(slide(la, th1, false) * kb);
                }
            }
            if kc == 0. {
                let lc = self.bm.face_edge_share_loop(ebh.fnext, ebh.e);
                if lc != NIL {
                    limit = limit.min(slide(l[lc as usize].next, th2, true) * kb);
                }
            }
        }
        limit
    }

    fn tagged_bevverts(&self) -> Vec<(u32, usize)> {
        (0..self.bm.verts.len() as u32)
            .filter(|&v| self.bm.verts.alive[v as usize] && self.bm.verts.items[v as usize].tag)
            .filter_map(|v| self.vert_hash.get(&v).map(|&bv| (v, bv)))
            .collect()
    }

    fn bevel_limit_offset(&mut self) {
        let mut limited_offset = self.p.offset;
        let bvs = self.tagged_bevverts();
        if self.extra.affect_vertices {
            let vw = |v: u32| -> f32 {
                if !self.bm.verts.items[v as usize].tag {
                    return 0.0;
                }
                self.extra
                    .vert_weights
                    .as_ref()
                    .and_then(|w| w.get(v as usize).copied())
                    .unwrap_or(1.0)
            };
            for &(v, bv) in &bvs {
                let b = &self.bvs[bv];
                let w1 = vw(v);
                for eh in b.edges..b.edges + b.edgecount {
                    let bme = self.eh[eh].e;
                    let [a, c] = self.ends(bme);
                    let other = if a == v { c } else { a };
                    let w2 = vw(other);
                    let denom = w1 + w2;
                    if denom > EPSILON {
                        let len = self.edge_length(bme);
                        limited_offset = limited_offset.min(len / denom);
                    }
                }
            }
        } else {
            for &(_, bv) in &bvs {
                let b = &self.bvs[bv];
                for eh in b.edges..b.edges + b.edgecount {
                    limited_offset = limited_offset.min(self.geometry_collide_offset(eh));
                }
            }
        }
        if limited_offset < self.p.offset {
            let offset_factor = limited_offset / self.p.offset;
            for &(_, bv) in &bvs {
                let (first, count) = (self.bvs[bv].edges, self.bvs[bv].edgecount);
                for e in &mut self.eh[first..first + count] {
                    e.offset_l_spec *= offset_factor;
                    e.offset_r_spec *= offset_factor;
                    e.offset_l *= offset_factor;
                    e.offset_r *= offset_factor;
                }
            }
            self.p.offset = limited_offset;
        }
    }

    /// BM_mesh_bevel on tagged edges and verts.
    fn run(&mut self) -> Result<(), ()> {
        self.set_profile_spacing();
        self.math_layer_info_init();
        let original_verts = self.bm.verts.len() as u32;
        for v in 0..original_verts {
            if !self.bm.verts.items[v as usize].tag {
                continue;
            }
            let bv = self.bevel_vert_construct(v)?;
            if !self.p.limit_offset
                && let Some(bv) = bv
            {
                self.build_boundary(bv, true);
                self.determine_uv_vert_connectivity(v);
            }
        }
        if self.p.limit_offset {
            self.bevel_limit_offset();
            for (v, bv) in self.tagged_bevverts() {
                self.build_boundary(bv, true);
                self.determine_uv_vert_connectivity(v);
            }
        }
        if self.offset_adjust && !self.extra.affect_vertices {
            self.adjust_offsets();
        }
        let bvs = self.tagged_bevverts();
        for &(_, bv) in &bvs {
            // A vertex mesh is a grid of (seg / 2 + 1) by (seg + 1) points
            // per boundary vertex; it grows with the square of the segments.
            let vm = &self.bvs[bv].vmesh;
            let grid = (vm.seg / 2 + 1)
                .checked_mul(vm.seg + 1)
                .and_then(|ring| ring.checked_mul(vm.count))
                .ok_or(())?;
            self.spend(grid)?;
            self.build_vmesh(bv);
        }
        for e in 0..self.bm.edges.len() as u32 {
            if self.bm.edges.alive[e as usize] && self.bm.edges.items[e as usize].tag {
                self.bevel_build_edge_polygons(e);
            }
        }
        let mut rebuilt = Vec::new();
        let mut is_rebuilt = vec![false; self.bm.faces.len()];
        for &(v, _) in &bvs {
            let faces: Vec<u32> = self
                .bm
                .loops_of_vert(v)
                .into_iter()
                .map(|l| self.bm.loops.items[l as usize].f)
                .collect();
            for f in faces {
                if !is_rebuilt[f as usize] && self.bev_rebuild_polygon(f) {
                    is_rebuilt[f as usize] = true;
                    rebuilt.push(f);
                }
            }
        }
        for f in rebuilt {
            self.bm.face_kill(f);
        }
        for &(v, _) in &bvs {
            for map in &mut self.uv_vert_maps {
                map.remove(&v);
            }
            self.bm.vert_kill(v);
        }
        self.bevel_merge_uvs();
        Ok(())
    }
}

/// MOD_bevel.cc modify_mesh for edge bevels: tag by the limit method, bevel,
/// and convert back. None leaves the modifier to the other kernels.
#[cfg(test)]
pub(in crate::blend_bridge::eval) fn apply(
    mesh: &Mesh,
    params: &Params,
    edge_weights: Option<&[f32]>,
    selected: Option<&[bool]>,
    paid: usize,
    remaining: &mut usize,
) -> Option<Mesh> {
    apply_with_extra(
        mesh,
        params,
        &ExtraParams::default(),
        edge_weights,
        selected,
        paid,
        remaining,
    )
}

#[allow(dead_code)]
pub(in crate::blend_bridge::eval) fn apply_with_extra(
    mesh: &Mesh,
    params: &Params,
    extra: &ExtraParams,
    edge_weights: Option<&[f32]>,
    selected: Option<&[bool]>,
    paid: usize,
    remaining: &mut usize,
) -> Option<Mesh> {
    apply_with_extra_and_strength(
        mesh,
        params,
        extra,
        edge_weights,
        selected,
        None,
        paid,
        remaining,
    )
    .map(|(m, _)| m)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::blend_bridge::eval) fn apply_with_extra_and_strength(
    mesh: &Mesh,
    params: &Params,
    extra: &ExtraParams,
    edge_weights: Option<&[f32]>,
    selected: Option<&[bool]>,
    prior_strength: Option<&[i32]>,
    paid: usize,
    remaining: &mut usize,
) -> Option<(Mesh, Option<Vec<i32>>)> {
    let p = params.clone();
    let extra = extra.clone();
    if mesh.positions.is_empty()
        || mesh.edges.is_empty()
        || p.seg == 0
        || p.seg > 1000
        || !(p.offset > 0. && p.offset.is_finite())
        || !(extra.custom_profile.is_some() || (0.0..=1.0).contains(&p.profile))
        || p.miter_inner == Miter::Patch
        || !mesh.colors.is_empty()
        || !p.spread.is_finite()
        || matches!(p.limit, Limit::Angle(angle) if !angle.is_finite())
        || edge_weights.is_some_and(|w| w.iter().any(|x| !x.is_finite()))
        || extra
            .vert_weights
            .as_ref()
            .is_some_and(|w| w.len() != mesh.positions.len() || w.iter().any(|x| !x.is_finite()))
        || selected.is_some_and(|flags| flags.len() != mesh.face_count())
        || mesh.positions.iter().flatten().any(|x| !x.is_finite())
        || mesh.uvs.iter().flatten().any(|x| !x.is_finite())
        || mesh
            .uv_maps
            .iter()
            .any(|layer| layer.values.iter().flatten().any(|x| !x.is_finite()))
    {
        return None;
    }
    let mut pro_super_r = if p.profile <= 0.0 {
        PRO_SQUARE_IN_R
    } else if p.profile >= 0.9999 {
        PRO_SQUARE_R
    } else {
        let r = -(2f32.ln()) / p.profile.sqrt().ln();
        if !r.is_finite() || r > PRO_SQUARE_R {
            PRO_SQUARE_R
        } else if r < 1e-4 {
            PRO_SQUARE_IN_R
        } else {
            r
        }
    };
    if (pro_super_r - PRO_CIRCLE_R).abs() < 1e-4 {
        pro_super_r = PRO_CIRCLE_R;
    } else if (pro_super_r - PRO_LINE_R).abs() < 1e-4 {
        pro_super_r = PRO_LINE_R;
    }
    let layers: Vec<usize> = mesh
        .uv_maps
        .iter()
        .enumerate()
        .filter(|(_, layer)| layer.values.len() == mesh.corner_verts.len())
        .map(|(i, _)| i)
        .collect();
    if layers.len() != mesh.uv_maps.len()
        || mesh.float2_attributes.len() != mesh.uv_maps.len()
        || mesh
            .float2_attributes
            .iter()
            .zip(&mesh.uv_maps)
            .any(|(a, b)| a.name != b.name)
    {
        return None;
    }
    let mut values: Vec<&[[f32; 2]]> = layers.iter().map(|&i| &*mesh.uv_maps[i].values).collect();
    // A generated cage carries the active map alone, without a named layer.
    if values.is_empty() && !mesh.uvs.is_empty() {
        if mesh.uvs.len() != mesh.corner_verts.len() {
            return None;
        }
        values.push(&mesh.uvs);
    }
    let vert_normals = weighted_geometry::vertex_normals(mesh)?;
    let mut bm = BMesh::from_mesh(mesh, &vert_normals, &values)?;
    if let Some(weights) = edge_weights {
        if weights.len() != mesh.edges.len() {
            return None;
        }
        for (e, &w) in bm.edges.items.iter_mut().zip(weights) {
            e.weight = w;
        }
    }
    let threshold = match p.limit {
        Limit::Angle(angle) => (angle + 0.000000175).cos(),
        _ => 0.,
    };
    if extra.affect_vertices {
        for v in 0..bm.verts.len() {
            let tagged = match p.limit {
                Limit::Weight => extra
                    .vert_weights
                    .as_ref()
                    .is_some_and(|w| w[v] > 0.0),
                Limit::None | Limit::Angle(_) => true,
            };
            if tagged {
                bm.verts.items[v].tag = true;
            }
        }
    } else {
        for e in 0..bm.edges.len() {
            let loops = bm.loops_of_edge(e as u32);
            if loops.len() != 2 {
                continue;
            }
            let tagged = match p.limit {
                Limit::Angle(_) => {
                    let no = |l: u32| bm.faces.items[bm.loops.items[l as usize].f as usize].no;
                    dot(no(loops[0]), no(loops[1])) < threshold
                }
                Limit::Weight => edge_weights.is_some() && bm.edges.items[e].weight != 0.,
                Limit::None => true,
            };
            if tagged {
                bm.edges.items[e].tag = true;
                for v in bm.edges.items[e].v {
                    bm.verts.items[v as usize].tag = true;
                }
            }
        }
    }
    // A face with a nonzero normal whose boundary folds back along one of
    // its edges (a zero corner angle) is declined; zero-normal faces and
    // tiny positive angles follow the offset_meet epsilon rules directly.
    for f in 0..bm.faces.len() as u32 {
        let verts: Vec<u32> = bm
            .loops_of_face(f)
            .into_iter()
            .map(|l| bm.loops.items[l as usize].v)
            .collect();
        if !verts.iter().any(|&v| bm.verts.items[v as usize].tag)
            || bm.faces.items[f as usize].no == [0.; 3]
        {
            continue;
        }
        let co: Vec<V3> = verts
            .iter()
            .map(|&v| bm.verts.items[v as usize].co)
            .collect();
        let folded = co
            .iter()
            .zip(co.iter().cycle().skip(1))
            .zip(co.iter().cycle().skip(2))
            .any(|((&p, &v), &q)| angle(sub(p, v), sub(q, v)) < f32::EPSILON);
        if folded {
            return None;
        }
    }
    let uv_layers = bm.uv.len();
    let mut bevel = Bevel {
        bm,
        offset_adjust: true,
        pro_super_r,
        p,
        extra,
        eh: Vec::new(),
        bnd: Vec::new(),
        bvs: Vec::new(),
        vert_hash: HashMap::new(),
        spacing: ProfileSpacing::default(),
        face_component: Vec::new(),
        uv_faces: HashMap::new(),
        uv_vert_maps: vec![HashMap::new(); uv_layers],
        selected: selected.map(<[bool]>::to_vec).unwrap_or_default(),
        paid,
        remaining: *remaining,
    };
    let done = bevel.run();
    // The work stays charged when the bevel declines.
    *remaining = bevel.remaining;
    done.ok()?;
    let had_custom_normals = mesh.custom_normals.as_ref().is_some_and(|c| {
        !matches!(c, ba_data_abi::blend::mesh::CustomNormals::Encoded(_, v) if v.iter().all(|p| *p == [0, 0]))
    });
    bevel.harden_normals(had_custom_normals);
    let face_str_mode = bevel.extra.face_str_mode;
    let out_strength = (face_str_mode != 0).then(|| {
        use weighted_geometry::{
            FACE_STRENGTH_MEDIUM, FACE_STRENGTH_STRONG, FACE_STRENGTH_WEAK,
        };
        bevel
            .bm
            .faces
            .items
            .iter()
            .enumerate()
            .filter(|&(slot, _)| bevel.bm.faces.alive[slot])
            .map(|(_, f)| {
                let prev = prior_strength
                    .and_then(|s| s.get(f.index as usize).copied())
                    .unwrap_or(FACE_STRENGTH_MEDIUM);
                match f.fkind {
                    // F_VERT
                    3 => FACE_STRENGTH_WEAK,
                    // F_EDGE
                    2 => FACE_STRENGTH_MEDIUM,
                    // F_RECON
                    1 if face_str_mode >= 2 => FACE_STRENGTH_STRONG,
                    // F_ORIG
                    0 if face_str_mode == 3 => FACE_STRENGTH_STRONG,
                    _ => prev,
                }
            })
            .collect::<Vec<i32>>()
    });
    let mut out = bevel.bm.to_mesh(mesh, &layers);
    if bevel.extra.harden_normals && bevel.p.offset != 0.0 {
        let mut custom = Vec::with_capacity(out.corner_verts.len());
        for (slot, f) in bevel.bm.faces.items.iter().enumerate() {
            if !bevel.bm.faces.alive[slot] {
                continue;
            }
            let mut l = f.l_first;
            for _ in 0..f.len {
                let lp = &bevel.bm.loops.items[l as usize];
                custom.push(lp.custom_no);
                l = lp.next;
            }
        }
        if let Ok(resolved) =
            super::super::super::geometry::roundtrip_fan_normals(&out, &custom)
        {
            out.custom_normals = Some(ba_data_abi::blend::mesh::CustomNormals::Float(
                ba_data_abi::blend::mesh::MeshDomain::Corner,
                resolved,
            ));
        }
    }
    (out.positions
        .iter()
        .flatten()
        .chain(out.uvs.iter().flatten())
        .chain(
            out.uv_maps
                .iter()
                .flat_map(|layer| layer.values.iter().flatten()),
        )
        .all(|x| x.is_finite()))
    .then_some((out, out_strength))
}
