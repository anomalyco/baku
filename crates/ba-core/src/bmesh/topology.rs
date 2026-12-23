use super::*;

impl Mesh {
    pub(super) fn loose(&self) -> Vec<bool> {
        let mut loose = vec![true; self.positions.len()];
        for &i in self.edges.iter().flatten() {
            loose[i] = false;
        }
        loose
    }
    pub(super) fn remove_unused(&mut self, mut keep: Vec<bool>) {
        keep.resize(self.positions.len(), false);
        for &i in self.edges.iter().flatten() {
            keep[i] = true;
        }
        let mut map = vec![0; keep.len()];
        let mut n = 0;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                map[i] = n;
                self.positions[n] = self.positions[i];
                n += 1;
            }
        }
        self.positions.truncate(n);
        self.attrs.compact_verts(&keep);
        self.remap(&map);
    }
    fn remap(&mut self, map: &[usize]) {
        for i in self.edges.iter_mut().flatten() {
            *i = map[*i];
        }
        for f in &mut self.faces {
            for c in &mut f.corners {
                c.vertex = map[c.vertex];
            }
        }
        self.attrs.remap_edges(map);
    }

    // Weld only selected vertices. Search neighbouring cells in a fixed
    // order, group into clusters, and snap each cluster to its centroid
    // (blending vertex weights, shape keys, and point attributes).
    pub(super) fn weld(&mut self, ids: &BTreeSet<usize>, radius: f32) -> Result<()> {
        ensure!(radius.is_finite() && radius > 0., "invalid weld distance");
        let mut cells = BTreeMap::<[i64; 3], Vec<usize>>::new();
        let mut map = (0..self.positions.len()).collect::<Vec<_>>();
        let mut keep = self.loose();
        let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &i in ids {
            let p = self.positions[i].as_dvec3();
            let cell = (p / radius as f64).floor().as_i64vec3().to_array();
            let mut target = i;
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        let at = [
                            cell[0].saturating_add(x),
                            cell[1].saturating_add(y),
                            cell[2].saturating_add(z),
                        ];
                        if let Some(indices) = cells.get(&at) {
                            for &j in indices {
                                if p.distance(self.positions[j].as_dvec3()) <= radius as f64 {
                                    target = target.min(j);
                                }
                            }
                        }
                    }
                }
            }
            if target == i {
                cells.entry(cell).or_default().push(i);
                clusters.entry(i).or_default().push(i);
            } else {
                map[i] = target;
                keep[target] |= keep[i];
                keep[i] = false;
                clusters.entry(target).or_default().push(i);
            }
        }
        // Move each merged cluster representative to the cluster centroid & blend vertex attributes.
        for (rep, members) in clusters {
            if members.len() <= 1 {
                continue;
            }
            let inv = 1.0 / members.len() as f32;
            let centroid = members.iter().map(|&v| self.positions[v]).sum::<Vec3>() * inv;
            self.positions[rep] = centroid;
            let sources: Vec<(usize, f32)> = members.iter().map(|&v| (v, inv)).collect();
            if !self.attrs.vertex_weights.is_empty() {
                self.attrs.vertex_weights[rep] =
                    attrs::blend_weights(&sources, &self.attrs.vertex_weights);
            }
            for sk in &mut self.attrs.shape_keys {
                let d = members
                    .iter()
                    .map(|&v| sk.deltas.get(v).copied().unwrap_or(Vec3::ZERO))
                    .sum::<Vec3>()
                    * inv;
                if let Some(slot) = sk.deltas.get_mut(rep) {
                    *slot = d;
                }
            }
            for attr in &mut self.attrs.point_attrs {
                let is_normal = attr.name == "custom_normal";
                let items: Vec<(attrs::AttrElem, f32)> = members
                    .iter()
                    .filter_map(|&v| attr.values.get(v).copied().map(|el| (el, inv)))
                    .collect();
                if let Some(val) = attrs::AttrElem::bary(&items, is_normal)
                    && let Some(slot) = attr.values.get_mut(rep)
                {
                    *slot = val;
                }
            }
        }
        // Polygon edges of collapsed faces must not become loose wires.
        let old = self
            .face_edges()
            .into_iter()
            .map(|[a, b]| key(map[a], map[b]))
            .collect();
        self.remap(&map);
        self.edges.retain(|[a, b]| a != b);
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
        let mut seen = BTreeSet::new();
        for ((mut f, f_attr), c_attrs) in old_faces
            .into_iter()
            .zip(old_face_attrs)
            .zip(old_corner_attrs)
        {
            let mut verts = BTreeSet::new();
            let mut new_corners = Vec::with_capacity(f.corners.len());
            let mut new_c_attrs = Vec::with_capacity(f.corners.len());
            for (c, ca) in f.corners.into_iter().zip(c_attrs) {
                if verts.insert(c.vertex) {
                    new_corners.push(c);
                    new_c_attrs.push(ca);
                }
            }
            if verts.len() >= 3 && seen.insert(verts) {
                f.corners = new_corners;
                self.faces.push(f);
                self.attrs.push_face(&f_attr, &new_c_attrs);
            }
        }
        self.rebuild(&old);
        self.remove_unused(keep);
        Ok(())
    }

    pub(super) fn triangulate(&mut self, op: &Value, ids: &BTreeSet<usize>) -> Result<()> {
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

        let mut tris = vec![];
        for (i, ((f, f_attr), c_attrs)) in old_faces
            .into_iter()
            .zip(old_face_attrs)
            .zip(old_corner_attrs)
            .enumerate()
        {
            let c = &f.corners;
            if !ids.contains(&i) || c.len() == 3 {
                self.faces.push(f);
                self.attrs.push_face(&f_attr, &c_attrs);
                continue;
            }
            let p = |i: usize| self.positions[c[i].vertex];
            crate::triangulate::triangles(c.len(), |i| p(i).to_array(), &mut tris)?;
            if c.len() == 4 {
                let shorter = p(1).distance_squared(p(3)) < p(0).distance_squared(p(2));
                let alternate = match op["quad_method"].as_str() {
                    Some("FIXED") => false,
                    Some("ALTERNATE") => true,
                    Some("LONG_EDGE") => !shorter,
                    Some("SHORT_EDGE") => shorter,
                    _ => {
                        let area = f.area(&self.positions);
                        let convex = (0..4).all(|j| {
                            (p((j + 1) % 4) - p(j))
                                .cross(p((j + 2) % 4) - p(j))
                                .dot(area)
                                > 0.
                        });
                        if convex { shorter } else { tris[0][2] == 3 }
                    }
                };
                tris = if alternate {
                    vec![[0, 1, 3], [1, 2, 3]]
                } else {
                    vec![[0, 1, 2], [0, 2, 3]]
                };
            }
            if c.len() > 4 && op["ngon_method"] != "EAR_CLIP" {
                improve(&mut tris, p, f.area(&self.positions));
            }
            for t in &tris {
                self.faces.push(f.child(t.map(|j| c[j])));
                let tri_ca: Vec<_> = t.iter().map(|&j| c_attrs[j].clone()).collect();
                self.attrs.push_face(&f_attr, &tri_ca);
            }
        }
        Ok(())
    }

    // Transport orientation across paired half-edges. Decide "out" per
    // connected component, using local coordinates for translated meshes.
    // Reverses all CORNER attributes in lockstep with reversed face corners!
    pub(super) fn orient(&mut self, ids: &BTreeSet<usize>) -> Result<()> {
        let mut uses = BTreeMap::<Edge, Vec<(usize, bool)>>::new();
        for (i, face) in self.faces.iter().enumerate() {
            for (a, b) in face.pairs() {
                uses.entry(key(a.vertex, b.vertex))
                    .or_default()
                    .push((i, a.vertex < b.vertex));
            }
        }
        let mut flips = vec![None; self.faces.len()];
        for &root in ids {
            if flips[root].is_some() {
                continue;
            }
            let origin = self.positions[self.faces[root].corners[0].vertex].as_dvec3();
            let mut component = vec![root];
            flips[root] = Some(false);
            let mut volume = 0.;
            let mut closed = true;
            let mut anchors = 0isize;
            let mut at = 0;
            while at < component.len() {
                let i = component[at];
                at += 1;
                let f = &self.faces[i];
                let flip = flips[i].unwrap();
                let p = |c: Corner| self.positions[c.vertex].as_dvec3() - origin;
                for (a, b) in f.pairs() {
                    let incident = &uses[&key(a.vertex, b.vertex)];
                    closed &= incident.len() == 2;
                    ensure!(incident.len() <= 2, "nonmanifold edge");
                    volume += p(f.corners[0]).dot(p(a).cross(p(b))) * if flip { -1. } else { 1. };
                    for &(j, dir) in incident {
                        if i == j {
                            continue;
                        }
                        let invert = flip ^ (dir == (a.vertex < b.vertex));
                        if !ids.contains(&j) {
                            closed = false;
                            anchors += if invert { 1 } else { -1 };
                            continue;
                        }
                        match flips[j] {
                            Some(v) => ensure!(v == invert, "non-orientable surface"),
                            None => {
                                component.push(j);
                                flips[j] = Some(invert);
                            }
                        }
                    }
                }
            }
            for i in component {
                if flips[i].unwrap() ^ (if closed { volume < 0. } else { anchors > 0 }) {
                    self.faces[i].corners.reverse();
                    self.attrs.reverse_face_corners(i);
                }
            }
        }
        Ok(())
    }
}

fn improve(tris: &mut [[usize; 3]], position: impl Fn(usize) -> Vec3, normal: Vec3) {
    let mut edges = BTreeMap::<Edge, (usize, usize)>::new();
    let mut used = vec![false; tris.len()];
    for i in 0..tris.len() {
        let t = tris[i];
        for k in 0..3 {
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            if let Some(&(j, d)) = edges.get(&[b, a]) {
                if used[j] {
                    continue;
                }
                let positive = |x, y, z| {
                    (position(y) - position(x))
                        .cross(position(z) - position(x))
                        .dot(normal)
                        > 0.
                };
                if position(c).distance_squared(position(d))
                    < position(a).distance_squared(position(b))
                    && positive(c, a, d)
                    && positive(d, b, c)
                {
                    tris[i] = [c, a, d];
                    tris[j] = [d, b, c];
                    used[i] = true;
                    used[j] = true;
                    break;
                }
            } else {
                edges.insert([a, b], (i, c));
            }
        }
    }
}