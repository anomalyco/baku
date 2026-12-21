use super::*;

struct Profile {
    width: f32,
    segments: usize,
    curve: f32,
    clamp: bool,
}
impl Profile {
    fn cut(&self, from: Vec3, to: Vec3) -> f32 {
        (self.width / from.distance(to)).min(if self.clamp { 0.49 } else { f32::MAX })
    }
    fn arc(
        &self,
        mesh: &mut Mesh,
        a: Corner,
        b: Corner,
        v: usize,
        owner: &mut Vec<usize>,
    ) -> Vec<Corner> {
        let mut row = vec![a];
        for j in 1..self.segments {
            let t = j as f32 / self.segments as f32;
            let linear = mesh.positions[a.vertex].lerp(mesh.positions[b.vertex], t);
            let factor = 4. * t * (1. - t) * (self.curve * 1.8 - 0.5);
            let vertex = mesh.add(linear.lerp(mesh.positions[v], factor));
            owner.push(v);
            row.push(Corner {
                vertex,
                uv: a.uv.lerp(b.uv, t),
            });
        }
        row.push(b);
        row
    }
}
impl Mesh {
    pub(super) fn bevel(&mut self, op: &Value, sel: &Selection) -> Result<()> {
        let profile = Profile {
            width: number(op, "offset", 0.05),
            segments: count(op, "segments", 2, 32)?,
            clamp: flag(op, "clamp_overlap", true),
            curve: number(op, "profile", 0.5),
        };
        if profile.width == 0. {
            return Ok(());
        }
        let vertex = sel.domain == Domain::Vert;
        let mut selected = BTreeSet::new();
        if !vertex {
            for &i in &sel.ids {
                let [a, b] = self.edges[i];
                selected.insert(key(a, b));
            }
            let mut incidence = BTreeMap::<Edge, usize>::new();
            for f in &self.faces {
                for (a, b) in f.pairs() {
                    *incidence.entry(key(a.vertex, b.vertex)).or_default() += 1;
                }
            }
            // Like BMesh, only manifold edges have two rails to bevel.
            selected.retain(|k| incidence.get(k) == Some(&2));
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
        // A cut on an unselected edge must be shared by both incident
        // polygons, including a polygon with no selected edges of its own.
        let mut owner = (0..self.positions.len()).collect::<Vec<_>>();
        for (&[v, u], point) in &mut cuts {
            let (p, q) = (self.positions[v], self.positions[u]);
            *point = self.add(p.lerp(q, profile.cut(p, q)));
            owner.push(v);
        }
        let mut rails = BTreeMap::new();
        let mut generated = vec![];
        for face in std::mem::take(&mut self.faces) {
            let mut ring = vec![];
            let normal = face.area(&self.positions).normalize_or_zero();
            for [a, b, c] in triples(&face) {
                let v = b.vertex;
                let p = self.positions[v];
                let prev = selected.contains(&key(v, a.vertex));
                let next = selected.contains(&key(v, c.vertex));
                let cut = |u: Corner| {
                    cuts.get(&[v, u.vertex]).map(|&vertex| Corner {
                        vertex,
                        uv: b.uv.lerp(u.uv, profile.cut(p, self.positions[u.vertex])),
                    })
                };
                let left = cut(a);
                let right = cut(c);
                if vertex && sel.ids.contains(&v) {
                    ring.extend(profile.arc(self, left.unwrap(), right.unwrap(), v, &mut owner));
                } else if prev && next {
                    let l = self.positions[a.vertex] - p;
                    let r = self.positions[c.vertex] - p;
                    let bisector =
                        (normal.cross(r.normalize_or_zero() - l.normalize_or_zero())) * 0.5;
                    let offset = if profile.clamp {
                        profile.width.min(0.49 * l.length().min(r.length()))
                    } else {
                        profile.width
                    };
                    let vertex =
                        self.add(p + bisector * offset / bisector.length_squared().max(1e-8));
                    owner.push(v);
                    ring.push(Corner { vertex, ..b });
                } else {
                    ring.extend(left);
                    if !prev && !next && (left.is_none() || right.is_none()) {
                        ring.push(b);
                    }
                    ring.extend(right);
                }
            }
            let clipped = face.child(ring);
            for (a, b) in clipped.pairs() {
                let (v, u) = (owner[a.vertex], owner[b.vertex]);
                if !selected.contains(&key(v, u)) {
                    continue;
                }
                if let Some((d, c)) = rails.remove(&[u, v]) {
                    let side_a = profile.arc(self, a, c, v, &mut owner);
                    let side_b = profile.arc(self, b, d, u, &mut owner);
                    for j in 0..profile.segments {
                        generated.push(face.child([
                            side_b[j],
                            side_a[j],
                            side_a[j + 1],
                            side_b[j + 1],
                        ]));
                    }
                } else {
                    ensure!(
                        rails.insert([v, u], (a, b)).is_none(),
                        "inconsistent bevel winding"
                    );
                }
            }
            self.faces.push(clipped);
        }
        ensure!(rails.is_empty(), "unpaired bevel rail");
        self.faces.extend(generated);
        self.cap_corners(&owner)
    }

    // The remaining open half-edges between descendants of the same
    // vertex describe its cap. Open chains on mesh boundaries stay open.
    fn cap_corners(&mut self, owner: &[usize]) -> Result<()> {
        let mut boundary = BTreeMap::new();
        for (i, f) in self.faces.iter().enumerate() {
            for (a, b) in f.pairs() {
                if owner[a.vertex] == owner[b.vertex]
                    && boundary.remove(&[b.vertex, a.vertex]).is_none()
                {
                    boundary.insert([a.vertex, b.vertex], (a, i));
                }
            }
        }
        let mut next = BTreeMap::new();
        for ([from, to], (c, i)) in boundary {
            ensure!(
                next.insert(from, (to, c, i)).is_none(),
                "branched bevel corner"
            );
        }
        while let Some((&v, &(_, _, i))) = next.first_key_value() {
            let mut at = v;
            let mut ring = vec![];
            while let Some((to, c, _)) = next.remove(&at) {
                ring.push(c);
                at = to;
                if at == v {
                    break;
                }
            }
            if at == v && ring.len() >= 3 {
                ring.reverse();
                self.faces.push(self.faces[i].child(ring));
            }
        }
        Ok(())
    }
}
fn triples(f: &Face) -> impl Iterator<Item = [Corner; 3]> + '_ {
    let n = f.corners.len();
    (0..n).map(move |i| [(i + n - 1) % n, i, (i + 1) % n].map(|j| f.corners[j]))
}
