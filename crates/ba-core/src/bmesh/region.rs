use super::*;
// Express a displaced corner in its original face's local tangent basis.
// Keep a distinct basis on each side of a UV seam.
fn inset_uv(c: &[Corner], i: usize, positions: &[Vec3], delta: Vec3) -> Vec2 {
    let b = c[i];
    let a = c[(i + c.len() - 1) % c.len()];
    let d = c[(i + 1) % c.len()];
    let x = positions[a.vertex] - positions[b.vertex];
    let y = positions[d.vertex] - positions[b.vertex];
    let n = x.cross(y);
    if n.length_squared() == 0. {
        return b.uv;
    }
    b.uv + ((a.uv - b.uv) * delta.cross(y).dot(n) + (d.uv - b.uv) * x.cross(delta).dot(n))
        / n.length_squared()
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
        let delta = vector(op, "offset", Vec3::Z)?;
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
                let new = self.add(center + (self.positions[v] - center) * scale + delta);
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
                for &i in &sel.ids {
                    let [mut a, mut b] = self.edges[i];
                    ensure!(
                        !(directed.contains(&[a, b]) && directed.contains(&[b, a])),
                        "cannot attach strip to interior edge"
                    );
                    if directed.contains(&[a, b]) {
                        std::mem::swap(&mut a, &mut b);
                    }
                    self.faces.push(Face::new([a, b, copies[&b], copies[&a]]));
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
            // Split by edge connectivity: separate islands need independent
            // pivot points and vertices even if they touch at a single point.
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
        let delta = vector(op, "offset", Vec3::Z)?;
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
                self.add(q)
            } else {
                self.positions[v] = q;
                v
            };
            copy.insert(v, next);
        }
        for &i in ids {
            if cap {
                let mut bottom = self.faces[i].clone();
                bottom.corners.reverse();
                self.faces.push(bottom);
            }
            let source = self.faces[i].corners.clone();
            for (j, c) in self.faces[i].corners.iter_mut().enumerate() {
                let v = copy[&c.vertex];
                if !extrude && v != c.vertex {
                    c.uv = inset_uv(
                        &source,
                        j,
                        &self.positions,
                        self.positions[v] - self.positions[c.vertex],
                    );
                }
                c.vertex = v;
            }
        }
        for (i, j, a, b) in border {
            let face = &self.faces[i];
            let ring = &face.corners;
            self.faces
                .push(face.child([a, b, ring[(j + 1) % ring.len()], ring[j]]));
        }
        Ok(())
    }
}
