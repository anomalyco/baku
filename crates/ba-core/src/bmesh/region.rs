use super::*;

fn inset_weights(c: &[Corner], i: usize, positions: &[Vec3], delta: Vec3) -> (f32, f32) {
    let b = c[i];
    let a = c[(i + c.len() - 1) % c.len()];
    let d = c[(i + 1) % c.len()];
    let x = positions[a.vertex] - positions[b.vertex];
    let y = positions[d.vertex] - positions[b.vertex];
    let n = x.cross(y);
    let n2 = n.length_squared();
    if n2 == 0. {
        return (0.0, 0.0);
    }
    (delta.cross(y).dot(n) / n2, x.cross(delta).dot(n) / n2)
}

fn inset_uv(c: &[Corner], i: usize, positions: &[Vec3], delta: Vec3) -> Vec2 {
    let b = c[i];
    let a = c[(i + c.len() - 1) % c.len()];
    let d = c[(i + 1) % c.len()];
    let (w1, w2) = inset_weights(c, i, positions, delta);
    b.uv + (a.uv - b.uv) * w1 + (d.uv - b.uv) * w2
}

fn miter(v: Vec3, even: bool) -> Vec3 {
    if even && v.length_squared() > 1e-8 {
        v / v.length_squared()
    } else {
        v.normalize_or_zero()
    }
}
impl Mesh {
    pub(super) fn region(&mut self, op: &Value, sel: &Selection) -> Result<()> {
        let extrude = op["op"] == "extrude";
        let delta = vector(op, "offset", Vec3::ZERO)?;
        let scale = number(op, "scale", 1.);
        if sel.domain != Domain::Face {
            let verts = if sel.domain == Domain::Vert {
                sel.ids.clone()
            } else {
                sel.ids.iter().flat_map(|&i| self.edges[i]).collect()
            };
            let center =
                verts.iter().map(|&i| self.positions[i]).sum::<Vec3>() / verts.len() as f32;
            let mut copies = BTreeMap::new();
            for v in verts {
                let new = self.add_copy(v, center + (self.positions[v] - center) * scale + delta);
                copies.insert(v, new);
                if sel.domain == Domain::Vert {
                    self.edges.push([v, new]);
                }
            }
            if sel.domain == Domain::Edge {
                let directed: BTreeSet<_> = self
                    .faces
                    .iter()
                    .flat_map(|f| f.pairs().map(|(a, b)| [a.vertex, b.vertex]))
                    .collect();
                let mut adj: BTreeMap<[usize; 2], (usize, usize, usize)> = BTreeMap::new();
                for (fi, f) in self.faces.iter().enumerate() {
                    let n = f.corners.len();
                    for ci in 0..n {
                        let ni = (ci + 1) % n;
                        adj.entry([f.corners[ci].vertex, f.corners[ni].vertex])
                            .or_insert((fi, ci, ni));
                    }
                }
                for &i in &sel.ids {
                    let [mut a, mut b] = self.edges[i];
                    let adj_info = adj.get(&[a, b]).or_else(|| adj.get(&[b, a])).copied();
                    if directed.contains(&[a, b]) && !directed.contains(&[b, a]) {
                        std::mem::swap(&mut a, &mut b);
                    }
                    if let Some((fi, ci, ni)) = adj_info {
                        let f_ref = &self.faces[fi];
                        let (ca, cb) = if f_ref.corners[ci].vertex == a {
                            (f_ref.corners[ci], f_ref.corners[ni])
                        } else {
                            (f_ref.corners[ni], f_ref.corners[ci])
                        };
                        let quad = Face {
                            corners: vec![
                                Corner { vertex: a, uv: ca.uv },
                                Corner { vertex: b, uv: cb.uv },
                                Corner { vertex: copies[&b], uv: cb.uv },
                                Corner { vertex: copies[&a], uv: ca.uv },
                            ],
                            material: f_ref.material,
                            smooth: f_ref.smooth,
                        };
                        let f_attr = self.attrs.capture_face(fi);
                        let fc = self.attrs.capture_face_corners(fi, f_ref.corners.len());
                        let (ea, eb) = if f_ref.corners[ci].vertex == a {
                            (fc[ci].clone(), fc[ni].clone())
                        } else {
                            (fc[ni].clone(), fc[ci].clone())
                        };
                        self.faces.push(quad);
                        self.attrs.push_face(&f_attr, &[ea.clone(), eb.clone(), eb, ea]);
                    } else {
                        self.faces.push(Face::new([a, b, copies[&b], copies[&a]]));
                        let df = self.attrs.default_face();
                        let dc = self.attrs.default_corner();
                        self.attrs
                            .push_face(&df, &[dc.clone(), dc.clone(), dc.clone(), dc]);
                    }
                }
            }
            return Ok(());
        }
        let individual = !extrude && flag(op, "individual", false);
        let mut all = BTreeMap::<Edge, usize>::new();
        for f in &self.faces {
            for (a, b) in f.pairs() {
                *all.entry(key(a.vertex, b.vertex)).or_default() += 1;
            }
        }
        if individual {
            for &i in &sel.ids {
                self.offset_region(op, &[i], &all)?;
            }
        } else {
            let mut incident = BTreeMap::<Edge, Vec<usize>>::new();
            for &i in &sel.ids {
                for (a, b) in self.faces[i].pairs() {
                    incident.entry(key(a.vertex, b.vertex)).or_default().push(i);
                }
            }
            let mut remaining = sel.ids.clone();
            while let Some(root) = remaining.pop_first() {
                let mut island = vec![root];
                let mut j = 0;
                while j < island.len() {
                    for (a, b) in self.faces[island[j]].pairs() {
                        for &id in &incident[&key(a.vertex, b.vertex)] {
                            if remaining.remove(&id) {
                                island.push(id);
                            }
                        }
                    }
                    j += 1;
                }
                self.offset_region(op, &island, &all)?;
            }
        }
        Ok(())
    }
    fn offset_region(
        &mut self,
        op: &Value,
        ids: &[usize],
        all: &BTreeMap<Edge, usize>,
    ) -> Result<()> {
        let extrude = op["op"] == "extrude";
        let delta = vector(op, "offset", Vec3::ZERO)?;
        let mut uses = BTreeMap::<Edge, usize>::new();
        let mut normals = BTreeMap::<usize, Vec3>::new();
        for &i in ids {
            let face = &self.faces[i];
            let n = face.area(&self.positions).normalize_or_zero();
            for (a, b) in face.pairs() {
                *uses.entry(key(a.vertex, b.vertex)).or_default() += 1;
                *normals.entry(a.vertex).or_default() += n;
            }
        }
        let mut border = vec![];
        let mut inward = BTreeMap::<usize, Vec3>::new();
        for &i in ids {
            let face = &self.faces[i];
            let n = face.area(&self.positions).normalize_or_zero();
            for (j, (a, b)) in face.pairs().enumerate() {
                if uses[&key(a.vertex, b.vertex)] != 1 {
                    continue;
                }
                let side = n
                    .cross(self.positions[b.vertex] - self.positions[a.vertex])
                    .normalize_or_zero();
                for v in [a.vertex, b.vertex] {
                    *inward.entry(v).or_default() += side * 0.5;
                }
                border.push((i, j, a, b));
            }
        }
        let cap = extrude
            && !border.is_empty()
            && border
                .iter()
                .all(|(_, _, a, b)| all[&key(a.vertex, b.vertex)] == 1);
        let center =
            normals.keys().map(|&v| self.positions[v]).sum::<Vec3>() / normals.len() as f32;
        let mut copy = BTreeMap::new();
        for (v, n) in normals {
            let p = self.positions[v];
            let q = if extrude {
                center + (p - center) * number(op, "scale", 1.) + delta
            } else {
                let dir = miter(
                    inward.get(&v).copied().unwrap_or_default(),
                    flag(op, "use_even_offset", true),
                );
                p + dir * number(op, "thickness", 0.05)
                    + n.normalize_or_zero() * number(op, "depth", 0.)
            };
            let next = if cap || inward.contains_key(&v) {
                self.add_copy(v, q)
            } else {
                self.positions[v] = q;
                v
            };
            copy.insert(v, next);
        }
        let mut orig_corners_ca: BTreeMap<usize, Vec<Vec<attrs::AttrElem>>> = BTreeMap::new();
        for &i in ids {
            let fc = self.attrs.capture_face_corners(i, self.faces[i].corners.len());
            orig_corners_ca.insert(i, fc);
        }
        for &i in ids {
            let f_attr = self.attrs.capture_face(i);
            let orig_ca = &orig_corners_ca[&i];
            if cap {
                let mut bottom = self.faces[i].clone();
                bottom.corners.reverse();
                let mut bottom_ca = orig_ca.clone();
                bottom_ca.reverse();
                self.faces.push(bottom);
                self.attrs.push_face(&f_attr, &bottom_ca);
            }
            let source = self.faces[i].corners.clone();
            let n = source.len();
            let mut updated_ca = orig_ca.clone();
            for (j, c) in self.faces[i].corners.iter_mut().enumerate() {
                let v = copy[&c.vertex];
                if !extrude && v != c.vertex {
                    let diff = self.positions[v] - self.positions[c.vertex];
                    c.uv = inset_uv(&source, j, &self.positions, diff);
                    if !self.attrs.corner_attrs.is_empty() {
                        let (w1, w2) = inset_weights(&source, j, &self.positions, diff);
                        let prev = (j + n - 1) % n;
                        let next = (j + 1) % n;
                        updated_ca[j] = self.attrs.tangent_corner(
                            &orig_ca[j],
                            &orig_ca[prev],
                            &orig_ca[next],
                            w1,
                            w2,
                        );
                    }
                }
                c.vertex = v;
            }
            for (k, attr) in self.attrs.corner_attrs.iter_mut().enumerate() {
                if let Some(row) = attr.values.get_mut(i) {
                    for (j, slot) in row.iter_mut().enumerate() {
                        *slot = updated_ca[j][k];
                    }
                }
            }
        }
        for (i, j, a, b) in border {
            let face = &self.faces[i];
            let ring = &face.corners;
            let nj = (j + 1) % ring.len();
            let quad = face.child([a, b, ring[nj], ring[j]]);
            let f_attr = self.attrs.capture_face(i);
            let orig_ca = &orig_corners_ca[&i];
            let cur_ca = self.attrs.capture_face_corners(i, ring.len());
            self.faces.push(quad);
            self.attrs.push_face(
                &f_attr,
                &[
                    orig_ca[j].clone(),
                    orig_ca[nj].clone(),
                    cur_ca[nj].clone(),
                    cur_ca[j].clone(),
                ],
            );
        }
        Ok(())
    }
}