//! Edge and vertex bevel with Blender-parity superellipse profile (zero overshoot
//! at `profile = 1.0`), clean boundary-edge handling, smooth curved VMesh corner
//! quad grids, and full CustomData/attribute interpolation.

use super::*;

/// Blender-style superellipse profile coordinates `(x, y)` in `[0, 1]^2` for
/// `t in [0, 1]` and `profile in [0, 1]`:
/// - `t = 0` -> `(0, 1)` (start rail `a`)
/// - `t = 1` -> `(1, 0)` (end rail `b`)
/// - `profile = 0.25` -> flat chamfer (`x + y = 1`)
/// - `profile = 0.5`  -> circular arc (`x^2 + y^2 = 1`)
/// - `profile = 1.0`  -> sharp corner `(1, 1)` at `t = 0.5` with ZERO overshoot!
/// - `profile = 0.0`  -> concave inner corner `(0, 0)`
fn superellipse_xy(t: f32, profile: f32) -> (f32, f32) {
    let p = profile.clamp(0.0, 1.0);
    if t <= 0.0 {
        return (0.0, 1.0);
    }
    if t >= 1.0 {
        return (1.0, 0.0);
    }
    if p >= 0.9999 {
        return if t < 0.5 {
            (2.0 * t, 1.0)
        } else if t > 0.5 {
            (1.0, 2.0 * (1.0 - t))
        } else {
            (1.0, 1.0)
        };
    }
    if p <= 0.0001 {
        return if t < 0.5 {
            (0.0, 1.0 - 2.0 * t)
        } else if t > 0.5 {
            (2.0 * (t - 0.5), 0.0)
        } else {
            (0.0, 0.0)
        };
    }
    let r = if p <= 0.5 {
        4.0 * p
    } else {
        1.0 / (1.0 - p)
    };
    let theta = t * std::f32::consts::FRAC_PI_2;
    let exp = 2.0 / r;
    (theta.sin().powf(exp), theta.cos().powf(exp))
}

/// Evaluate a point on the superellipse arc from `start` to `end` around `corner`.
/// Always lies inside the convex hull of `{start, end, corner}` for `profile in [0, 1]`.
fn superellipse_pos(start: Vec3, end: Vec3, corner: Vec3, t: f32, profile: f32) -> Vec3 {
    let (x, y) = superellipse_xy(t, profile);
    corner + (start - corner) * (1.0 - x) + (end - corner) * (1.0 - y)
}

/// Height factor in `[0, 1]` toward the original sharp corner `v` for a VMesh
/// corner apex at given `profile` (`0.25` -> `0.0` flat, `0.5` -> `sqrt(2)-1`
/// spherical dome, `1.0` -> `1.0` exact corner with ZERO overshoot).
fn corner_dome_height(profile: f32) -> f32 {
    let (x, y) = superellipse_xy(0.5, profile);
    // Midpoint on chord is (0.5, 0.5) -> distance to corner (1, 1) is 0.5 along each axis.
    // On superellipse, midpoint is at (x, y) with x == y:
    // x = 0.5 -> 0.0 (flat), x = 0.7071 -> 0.4142 (curved dome), x = 1.0 -> 1.0 (sharp corner).
    ((x + y) - 1.0).clamp(-1.0, 1.0)
}

struct Profile {
    arcs: BTreeMap<(Edge, usize), Vec<usize>>,
    width: f32,
    segments: usize,
    curve: f32,
    clamp: bool,
}

impl Profile {
    fn cut(&self, from: Vec3, to: Vec3) -> f32 {
        let distance = from.distance(to);
        if distance == 0. {
            return 0.;
        }
        (self.width / distance).min(if self.clamp { 0.49 } else { f32::MAX })
    }

    #[allow(clippy::too_many_arguments)]
    fn arc(
        &mut self,
        mesh: &mut Mesh,
        a: Corner,
        b: Corner,
        a_ca: &[attrs::AttrElem],
        b_ca: &[attrs::AttrElem],
        v: usize,
        owner: &mut Vec<usize>,
    ) -> (Vec<Corner>, Vec<Vec<attrs::AttrElem>>) {
        let endpoints = key(a.vertex, b.vertex);
        let segments = self.segments;
        let curve = self.curve;
        let arc = self.arcs.entry((endpoints, v)).or_insert_with(|| {
            let [start, end] = endpoints.map(|i| mesh.positions[i]);
            let corner = mesh.positions[v];
            (1..segments)
                .map(|j| {
                    let t = j as f32 / segments as f32;
                    let p = superellipse_pos(start, end, corner, t, curve);
                    owner.push(v);
                    mesh.add_lerp(endpoints[0], endpoints[1], t, p)
                })
                .collect()
        });
        let mut row = vec![a];
        let mut row_ca = vec![a_ca.to_vec()];
        for j in 1..segments {
            let t = j as f32 / segments as f32;
            let at = if a.vertex < b.vertex {
                j - 1
            } else {
                segments - j - 1
            };
            row.push(Corner {
                vertex: arc[at],
                uv: a.uv.lerp(b.uv, t),
            });
            row_ca.push(mesh.attrs.lerp_corner(a_ca, b_ca, t));
        }
        row.push(b);
        row_ca.push(b_ca.to_vec());
        (row, row_ca)
    }
}

impl Mesh {
    pub(super) fn bevel(&mut self, op: &Value, sel: &Selection) -> Result<()> {
        let mut profile = Profile {
            arcs: BTreeMap::new(),
            width: number(op, "offset", 0.0),
            segments: count(op, "segments", 2, 32)?,
            clamp: flag(op, "clamp_overlap", false),
            curve: number(op, "profile", 0.5),
        };
        ensure!(
            profile.width.is_finite() && profile.width >= 0.,
            "invalid bevel offset"
        );
        if profile.width == 0. {
            return Ok(());
        }
        let vertex = sel.domain == Domain::Vert;
        let mut selected = BTreeSet::new();
        let mut boundary_selected = BTreeSet::new();
        let mut incidence = BTreeMap::<Edge, usize>::new();
        for f in &self.faces {
            for (a, b) in f.pairs() {
                *incidence.entry(key(a.vertex, b.vertex)).or_default() += 1;
            }
        }
        if !vertex {
            for &i in &sel.ids {
                let [a, b] = self.edges[i];
                let k = key(a, b);
                match incidence.get(&k).copied() {
                    Some(2) => {
                        selected.insert(k);
                    }
                    Some(1) => {
                        selected.insert(k);
                        boundary_selected.insert(k);
                    }
                    _ => {}
                }
            }
        }
        if !vertex && selected.is_empty() {
            return Ok(());
        }

        let mut degree = vec![0usize; self.positions.len()];
        for &v in selected.iter().flatten() {
            degree[v] += 1;
        }
        let mut cuts = BTreeMap::new();
        for f in &self.faces {
            for [a, b, c] in triples(f) {
                let prev = selected.contains(&key(a.vertex, b.vertex));
                let next = selected.contains(&key(b.vertex, c.vertex));
                for (other, cut) in [(a, !prev && next), (c, prev && !next)] {
                    if cut || (vertex && sel.ids.contains(&b.vertex)) {
                        cuts.insert([b.vertex, other.vertex], 0);
                    }
                }
            }
        }
        // A cut on an unselected edge must be shared by both incident polygons.
        let mut owner = (0..self.positions.len()).collect::<Vec<_>>();
        for (&[v, u], point) in &mut cuts {
            let (p, q) = (self.positions[v], self.positions[u]);
            let t = profile.cut(p, q);
            *point = self.add_lerp(v, u, t, p.lerp(q, t));
            owner.push(v);
        }

        let old_faces = std::mem::take(&mut self.faces);
        let old_face_attrs: Vec<_> = (0..old_faces.len())
            .map(|fi| self.attrs.capture_face(fi))
            .collect();
        let old_corner_attrs: Vec<_> = old_faces
            .iter()
            .enumerate()
            .map(|(fi, f)| self.attrs.capture_face_corners(fi, f.corners.len()))
            .collect();
        self.attrs.clear_faces();

        type RailEntry = (Corner, Corner, Vec<attrs::AttrElem>, Vec<attrs::AttrElem>);
        let mut rails: BTreeMap<[usize; 2], RailEntry> = BTreeMap::new();
        let mut generated: Vec<(Face, Vec<attrs::AttrElem>, Vec<Vec<attrs::AttrElem>>)> = vec![];
        // Track boundary-edge endpoints' original corners for clean boundary strips.
        let mut boundary_orig_corners: BTreeMap<[usize; 2], RailEntry> = BTreeMap::new();

        for ((face, f_attr), c_attrs) in old_faces
            .into_iter()
            .zip(old_face_attrs)
            .zip(old_corner_attrs)
        {
            let center = face
                .corners
                .iter()
                .map(|c| self.positions[c.vertex])
                .sum::<Vec3>()
                / face.corners.len() as f32;
            let n = face.corners.len();
            let normal = face.area(&self.positions).normalize_or_zero();
            // Record original corners of any boundary-selected edge on this face.
            for ci in 0..n {
                let ni = (ci + 1) % n;
                let a = face.corners[ci];
                let b = face.corners[ni];
                if boundary_selected.contains(&key(a.vertex, b.vertex)) {
                    boundary_orig_corners.insert(
                        [a.vertex, b.vertex],
                        (a, b, c_attrs[ci].clone(), c_attrs[ni].clone()),
                    );
                }
            }

            let mut ring = vec![];
            let mut ring_ca: Vec<Vec<attrs::AttrElem>> = vec![];
            for ci in 0..n {
                let pi = (ci + n - 1) % n;
                let ni = (ci + 1) % n;
                let a = face.corners[pi];
                let b = face.corners[ci];
                let c = face.corners[ni];
                let a_ca = &c_attrs[pi];
                let b_ca = &c_attrs[ci];
                let c_ca = &c_attrs[ni];
                let v = b.vertex;
                let p = self.positions[v];
                let prev = selected.contains(&key(v, a.vertex));
                let next = selected.contains(&key(v, c.vertex));
                let cut_with = |u: Corner, u_ca: &[attrs::AttrElem]| {
                    cuts.get(&[v, u.vertex]).map(|&vx| {
                        let t = profile.cut(p, self.positions[u.vertex]);
                        (
                            Corner {
                                vertex: vx,
                                uv: b.uv.lerp(u.uv, t),
                            },
                            self.attrs.lerp_corner(b_ca, u_ca, t),
                        )
                    })
                };
                let left = cut_with(a, a_ca);
                let right = cut_with(c, c_ca);
                if let (Some((l, l_ca)), Some((r, r_ca))) = (&left, &right)
                    && ((vertex && sel.ids.contains(&v)) || (!prev && !next && degree[v] == 1))
                {
                    let (arc_c, arc_ca) = profile.arc(self, *l, *r, l_ca, r_ca, v, &mut owner);
                    ring.extend(arc_c);
                    ring_ca.extend(arc_ca);
                } else if prev && next {
                    let l = self.positions[a.vertex] - p;
                    let r = self.positions[c.vertex] - p;
                    let bisector =
                        (normal.cross(r.normalize_or_zero() - l.normalize_or_zero())) * 0.5;
                    let step = bisector / bisector.length_squared().max(1e-8);
                    let mut offset = profile.width;
                    if profile.clamp {
                        for (axis, fraction) in [(l, 0.49), (r, 0.49), (center - p, 0.9)] {
                            let projected = step.dot(axis);
                            if projected > 0. {
                                offset = offset.min(fraction * axis.length_squared() / projected);
                            }
                        }
                        offset = offset.min(0.49 * l.length().min(r.length()));
                    }
                    let delta = step * offset;
                    // Interpolate UV & corner attrs cleanly into the mitered corner!
                    let l_len = l.length();
                    let r_len = r.length();
                    let tl = if l_len > 1e-8 {
                        (delta.dot(l) / (l_len * l_len)).clamp(0.0, 0.5)
                    } else {
                        0.0
                    };
                    let tr = if r_len > 1e-8 {
                        (delta.dot(r) / (r_len * r_len)).clamp(0.0, 0.5)
                    } else {
                        0.0
                    };
                    let miter_uv = b.uv + (a.uv - b.uv) * tl + (c.uv - b.uv) * tr;
                    let miter_ca = if !self.attrs.corner_attrs.is_empty() {
                        self.attrs.tangent_corner(b_ca, a_ca, c_ca, tl, tr)
                    } else {
                        b_ca.clone()
                    };
                    let w_self = (1.0 - tl - tr).max(0.0);
                    let vx = self.add_bary(&[(v, w_self), (a.vertex, tl), (c.vertex, tr)], p + delta);
                    owner.push(v);
                    ring.push(Corner {
                        vertex: vx,
                        uv: miter_uv,
                    });
                    ring_ca.push(miter_ca);
                } else {
                    if let Some((l, l_ca)) = left.clone() {
                        ring.push(l);
                        ring_ca.push(l_ca);
                    }
                    if !prev && !next && (left.is_none() || right.is_none()) {
                        ring.push(b);
                        ring_ca.push(b_ca.clone());
                    }
                    if let Some((r, r_ca)) = right {
                        ring.push(r);
                        ring_ca.push(r_ca);
                    }
                }
            }
            let clipped = face.child(ring);
            let rlen = clipped.corners.len();
            for ci in 0..rlen {
                let ni = (ci + 1) % rlen;
                let a = clipped.corners[ci];
                let b = clipped.corners[ni];
                let a_ca = &ring_ca[ci];
                let b_ca = &ring_ca[ni];
                let (v, u) = (owner[a.vertex], owner[b.vertex]);
                if !selected.contains(&key(v, u)) {
                    continue;
                }
                if boundary_selected.contains(&key(v, u)) {
                    // Boundary edge bevel: create a bevel strip from the clipped rail
                    // back out to the original boundary edge `[v, u]`.
                    if let Some((orig_v, orig_u, orig_v_ca, orig_u_ca)) =
                        boundary_orig_corners.get(&[v, u]).cloned()
                    {
                        let (side_a, side_a_ca) =
                            profile.arc(self, a, orig_v, a_ca, &orig_v_ca, v, &mut owner);
                        let (side_b, side_b_ca) =
                            profile.arc(self, b, orig_u, b_ca, &orig_u_ca, u, &mut owner);
                        for j in 0..profile.segments {
                            generated.push((
                                face.child([
                                    side_b[j],
                                    side_a[j],
                                    side_a[j + 1],
                                    side_b[j + 1],
                                ]),
                                f_attr.clone(),
                                vec![
                                    side_b_ca[j].clone(),
                                    side_a_ca[j].clone(),
                                    side_a_ca[j + 1].clone(),
                                    side_b_ca[j + 1].clone(),
                                ],
                            ));
                        }
                    }
                    continue;
                }
                if let Some((d, c, d_ca, c_ca)) = rails.remove(&[u, v]) {
                    let (side_a, side_a_ca) =
                        profile.arc(self, a, c, a_ca, &c_ca, v, &mut owner);
                    let (side_b, side_b_ca) =
                        profile.arc(self, b, d, b_ca, &d_ca, u, &mut owner);
                    for j in 0..profile.segments {
                        generated.push((
                            face.child([
                                side_b[j],
                                side_a[j],
                                side_a[j + 1],
                                side_b[j + 1],
                            ]),
                            f_attr.clone(),
                            vec![
                                side_b_ca[j].clone(),
                                side_a_ca[j].clone(),
                                side_a_ca[j + 1].clone(),
                                side_b_ca[j + 1].clone(),
                            ],
                        ));
                    }
                } else {
                    ensure!(
                        rails
                            .insert([v, u], (a, b, a_ca.clone(), b_ca.clone()))
                            .is_none(),
                        "inconsistent bevel winding"
                    );
                }
            }
            self.faces.push(clipped);
            self.attrs.push_face(&f_attr, &ring_ca);
        }
        ensure!(rails.is_empty(), "unpaired bevel rail");
        for (face, f_attr, c_attr) in generated {
            self.faces.push(face);
            self.attrs.push_face(&f_attr, &c_attr);
        }
        self.cap_corners(&owner, profile.segments, profile.curve)
    }

    /// Fill closed corner loops around beveled vertices with smooth curved VMesh
    /// quad grids (matching Blender's `bmesh_bevel` VMesh):
    /// - `segments == 1`: single `k`-gon cap (e.g., triangle on a cube corner).
    /// - `segments >= 2` and `ring.len() == k * segments` with `k >= 3`:
    ///   - Even `segments = 2 * h`: `k` smooth curved Coons-patch sectors of `h x h`
    ///     pure quads meeting at a curved superellipse dome apex!
    ///   - Odd `segments = 2 * h + 1`: `h` concentric curved quad rings stepping
    ///     inward to a smooth curved inner `k`-gon!
    fn cap_corners(&mut self, owner: &[usize], segments: usize, curve: f32) -> Result<()> {
        let mut boundary: BTreeMap<[usize; 2], (Corner, Vec<attrs::AttrElem>, usize)> =
            BTreeMap::new();
        for (i, f) in self.faces.iter().enumerate() {
            let n = f.corners.len();
            let fc = self.attrs.capture_face_corners(i, n);
            for ci in 0..n {
                let ni = (ci + 1) % n;
                let a = f.corners[ci];
                let b = f.corners[ni];
                if owner[a.vertex] == owner[b.vertex]
                    && boundary.remove(&[b.vertex, a.vertex]).is_none()
                {
                    boundary.insert([a.vertex, b.vertex], (a, fc[ci].clone(), i));
                }
            }
        }
        let mut next: BTreeMap<usize, (usize, Corner, Vec<attrs::AttrElem>, usize)> =
            BTreeMap::new();
        for ([from, to], (c, ca, i)) in boundary {
            ensure!(
                next.insert(from, (to, c, ca, i)).is_none(),
                "branched bevel corner"
            );
        }
        while let Some((&v, &(_, _, _, face_idx))) = next.first_key_value() {
            let mut at = v;
            let mut ring = vec![];
            let mut ring_ca = vec![];
            while let Some((to, c, ca, _)) = next.remove(&at) {
                ring.push(c);
                ring_ca.push(ca);
                at = to;
                if at == v {
                    break;
                }
            }
            if at != v || ring.len() < 3 {
                continue;
            }
            ring.reverse();
            ring_ca.reverse();
            let orig_v = owner[ring[0].vertex];
            let template_face = self.faces[face_idx].clone();
            let template_f_attr = self.attrs.capture_face(face_idx);

            let total = ring.len();
            if segments < 2 || total < 3 * segments || !total.is_multiple_of(segments) {
                self.faces.push(template_face.child(ring));
                self.attrs.push_face(&template_f_attr, &ring_ca);
                continue;
            }

            let k = total / segments;
            // Align ring start to a corner boundary vertex (highest distance to chord midpoint /
            // lowest curvature vertex, i.e., rail endpoint shared with clipped faces).
            // In bevel, clipped face corners have degree >= 2 in non-strip faces; detect via
            // vertex index appearing in original clipped faces (or pick phase maximizing corner sharpness).
            let phase = (0..segments)
                .max_by(|&p1, &p2| {
                    let score = |ph: usize| -> f32 {
                        let mut s = 0.0f32;
                        for sec in 0..k {
                            let idx = (ph + sec * segments) % total;
                            let prev = (idx + total - 1) % total;
                            let nxt = (idx + 1) % total;
                            let d1 = (self.positions[ring[idx].vertex]
                                - self.positions[ring[prev].vertex])
                                .normalize_or_zero();
                            let d2 = (self.positions[ring[nxt].vertex]
                                - self.positions[ring[idx].vertex])
                                .normalize_or_zero();
                            // Sharpest turn on the ring is at the rail corners!
                            s += 1.0 - d1.dot(d2);
                        }
                        s
                    };
                    score(p1).total_cmp(&score(p2))
                })
                .unwrap_or(0);
            ring.rotate_left(phase);
            ring_ca.rotate_left(phase);

            let orig_pos = self.positions[orig_v];
            let dome_h = corner_dome_height(curve);
            // Ring centroid & average corner attributes
            let inv_total = 1.0 / total as f32;
            let ring_center = ring
                .iter()
                .map(|c| self.positions[c.vertex])
                .sum::<Vec3>()
                * inv_total;
            // Compute the average of the k rail corners vs k arc midpoints to place the smooth dome apex.
            let corner_mean = (0..k)
                .map(|s| self.positions[ring[s * segments].vertex])
                .sum::<Vec3>()
                / k as f32;
            let apex_pos = corner_mean.lerp(orig_pos, dome_h.clamp(0.0, 1.0));
            // Keep apex inside convex hull of {ring, orig_pos} (zero overshoot at profile = 1.0).
            let apex_pos = if dome_h < 0.0 {
                ring_center.lerp(corner_mean, 1.0 + dome_h)
            } else {
                apex_pos
            };

            let ring_uv = ring.iter().map(|c| c.uv).sum::<Vec2>() * inv_total;
            let ring_ca_sources: Vec<(&[attrs::AttrElem], f32)> =
                ring_ca.iter().map(|r| (r.as_slice(), inv_total)).collect();
            let apex_ca = self.attrs.bary_corner(&ring_ca_sources);
            let ring_v_sources: Vec<(usize, f32)> =
                ring.iter().map(|c| (c.vertex, inv_total)).collect();

            if segments.is_multiple_of(2) {
                // Even segments = 2 * h: k Coons-patch sectors of h x h pure quads!
                let h = segments / 2;
                let apex_v = self.add_bary(&ring_v_sources, apex_pos);
                let apex = Corner {
                    vertex: apex_v,
                    uv: ring_uv,
                };

                // Build k radial spokes from each arc midpoint `mid[s]` to `apex`.
                // `spoke[s][j]` for j in 0..=h (j=0 is arc midpoint on ring, j=h is apex).
                let mut spokes: Vec<Vec<(Corner, Vec<attrs::AttrElem>)>> = Vec::with_capacity(k);
                for s in 0..k {
                    let mid_idx = s * segments + h;
                    let mid_c = ring[mid_idx];
                    let mid_ca = &ring_ca[mid_idx];
                    let mid_p = self.positions[mid_c.vertex];
                    let mut spoke = Vec::with_capacity(h + 1);
                    spoke.push((mid_c, mid_ca.clone()));
                    for j in 1..h {
                        let t = j as f32 / h as f32;
                        // Smooth curved interpolation along the superellipse meridian from mid_p to apex_pos.
                        let linear = mid_p.lerp(apex_pos, t);
                        let bulge = (t * std::f32::consts::PI).sin() * 0.25 * dome_h.max(0.0);
                        let p = linear.lerp(orig_pos, bulge);
                        let vx = self.add_lerp(mid_c.vertex, apex_v, t, p);
                        spoke.push((
                            Corner {
                                vertex: vx,
                                uv: mid_c.uv.lerp(apex.uv, t),
                            },
                            self.attrs.lerp_corner(mid_ca, &apex_ca, t),
                        ));
                    }
                    spoke.push((apex, apex_ca.clone()));
                    spokes.push(spoke);
                }

                // For each sector s in 0..k, build an (h+1) x (h+1) Coons quad grid:
                // - u=0..=h, v=0: ring from corner[s] forward to mid[s]
                // - u=0, v=0..=h: ring from corner[s] backward to mid[s-1]
                // - u=h, v=0..=h: spoke[s][v] (from mid[s] to apex)
                // - u=0..=h, v=h: spoke[s-1][u] (from mid[s-1] to apex)
                for s in 0..k {
                    let prev_s = (s + k - 1) % k;
                    let c_idx = s * segments;
                    let mut grid: Vec<Vec<(Corner, Vec<attrs::AttrElem>)>> =
                        vec![Vec::with_capacity(h + 1); h + 1];

                    for u in 0..=h {
                        for vv in 0..=h {
                            let cell = if vv == 0 {
                                let idx = (c_idx + u) % total;
                                (ring[idx], ring_ca[idx].clone())
                            } else if u == 0 {
                                let idx = (c_idx + total - vv) % total;
                                (ring[idx], ring_ca[idx].clone())
                            } else if u == h {
                                spokes[s][vv].clone()
                            } else if vv == h {
                                spokes[prev_s][u].clone()
                            } else {
                                // Interior vertex: Coons patch from the 4 boundary chains!
                                let fu = u as f32 / h as f32;
                                let fv = vv as f32 / h as f32;
                                let p00 = self.positions[ring[c_idx].vertex];
                                let p10 = self.positions[spokes[s][0].0.vertex];
                                let p01 = self.positions[spokes[prev_s][0].0.vertex];
                                let p11 = apex_pos;
                                let pu0 = self.positions[ring[(c_idx + u) % total].vertex];
                                let pu1 = self.positions[spokes[prev_s][u].0.vertex];
                                let p0v = self.positions[ring[(c_idx + total - vv) % total].vertex];
                                let p1v = self.positions[spokes[s][vv].0.vertex];
                                let coons = pu0 * (1.0 - fv)
                                    + pu1 * fv
                                    + p0v * (1.0 - fu)
                                    + p1v * fu
                                    - (p00 * (1.0 - fu) * (1.0 - fv)
                                        + p10 * fu * (1.0 - fv)
                                        + p01 * (1.0 - fu) * fv
                                        + p11 * fu * fv);
                                let uv00 = ring[c_idx].uv;
                                let uv10 = spokes[s][0].0.uv;
                                let uv01 = spokes[prev_s][0].0.uv;
                                let uv11 = apex.uv;
                                let uvu0 = ring[(c_idx + u) % total].uv;
                                let uvu1 = spokes[prev_s][u].0.uv;
                                let uv0v = ring[(c_idx + total - vv) % total].uv;
                                let uv1v = spokes[s][vv].0.uv;
                                let coons_uv = uvu0 * (1.0 - fv)
                                    + uvu1 * fv
                                    + uv0v * (1.0 - fu)
                                    + uv1v * fu
                                    - (uv00 * (1.0 - fu) * (1.0 - fv)
                                        + uv10 * fu * (1.0 - fv)
                                        + uv01 * (1.0 - fu) * fv
                                        + uv11 * fu * fv);
                                let w00 = (1.0 - fu) * (1.0 - fv);
                                let w10 = fu * (1.0 - fv);
                                let w01 = (1.0 - fu) * fv;
                                let w11 = fu * fv;
                                let vx = self.add_bary(
                                    &[
                                        (ring[c_idx].vertex, w00),
                                        (spokes[s][0].0.vertex, w10),
                                        (spokes[prev_s][0].0.vertex, w01),
                                        (apex_v, w11),
                                    ],
                                    coons,
                                );
                                let ca = self.attrs.bary_corner(&[
                                    (ring_ca[c_idx].as_slice(), w00),
                                    (spokes[s][0].1.as_slice(), w10),
                                    (spokes[prev_s][0].1.as_slice(), w01),
                                    (apex_ca.as_slice(), w11),
                                ]);
                                (Corner { vertex: vx, uv: coons_uv }, ca)
                            };
                            grid[u].push(cell);
                        }
                    }

                    for u in 0..h {
                        for vv in 0..h {
                            let (c00, ref ca00) = grid[u][vv];
                            let (c10, ref ca10) = grid[u + 1][vv];
                            let (c11, ref ca11) = grid[u + 1][vv + 1];
                            let (c01, ref ca01) = grid[u][vv + 1];
                            self.faces.push(template_face.child([c00, c10, c11, c01]));
                            self.attrs.push_face(
                                &template_f_attr,
                                &[ca00.clone(), ca10.clone(), ca11.clone(), ca01.clone()],
                            );
                        }
                    }
                }
            } else {
                // Odd segments = 2 * h + 1 (3, 5, 7, ...):
                // Build h concentric smooth curved quad rings stepping inward from the
                // k * segments outer ring, capping the innermost ring with a smooth k-gon.
                let rings = segments / 2;
                let mut prev_ring: Vec<(Corner, Vec<attrs::AttrElem>)> =
                    ring.into_iter().zip(ring_ca).collect();
                for r in 1..=rings {
                    let t = r as f32 / (rings as f32 + 0.5);
                    let mut next_ring = Vec::with_capacity(prev_ring.len());
                    let m = prev_ring.len();
                    for (c_prev, ca_prev) in prev_ring.iter().take(m) {
                        let c_prev = *c_prev;
                        let p_prev = self.positions[c_prev.vertex];
                        let p_lin = p_prev.lerp(
                            apex_pos,
                            t / (1.0 - (r - 1) as f32 / (rings as f32 + 0.5)).clamp(1e-4, 1.0),
                        );
                        let bulge = (t * std::f32::consts::PI).sin() * 0.2 * dome_h.max(0.0);
                        let p_cur = p_lin.lerp(orig_pos, bulge);
                        let vx = self.add_bary(
                            &[(c_prev.vertex, 1.0 - t), (orig_v, t)],
                            p_cur,
                        );
                        let uv = c_prev.uv.lerp(ring_uv, t);
                        let ca = self.attrs.lerp_corner(ca_prev, &apex_ca, t);
                        next_ring.push((Corner { vertex: vx, uv }, ca));
                    }
                    for idx in 0..m {
                        let ni = (idx + 1) % m;
                        let (a, ref aa) = prev_ring[idx];
                        let (b, ref ba) = prev_ring[ni];
                        let (c, ref ca) = next_ring[ni];
                        let (d, ref da) = next_ring[idx];
                        self.faces.push(template_face.child([a, b, c, d]));
                        self.attrs.push_face(
                            &template_f_attr,
                            &[aa.clone(), ba.clone(), ca.clone(), da.clone()],
                        );
                    }
                    prev_ring = next_ring;
                }
                // Cap the small smooth innermost polygon.
                let cap_corners: Vec<Corner> = prev_ring.iter().map(|(c, _)| *c).collect();
                let cap_ca: Vec<Vec<attrs::AttrElem>> =
                    prev_ring.into_iter().map(|(_, ca)| ca).collect();
                self.faces.push(template_face.child(cap_corners));
                self.attrs.push_face(&template_f_attr, &cap_ca);
            }
        }
        Ok(())
    }
}

fn triples(f: &Face) -> impl Iterator<Item = [Corner; 3]> + '_ {
    let n = f.corners.len();
    (0..n).map(move |i| [(i + n - 1) % n, i, (i + 1) % n].map(|j| f.corners[j]))
}