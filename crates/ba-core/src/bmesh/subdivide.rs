use super::*;

impl Mesh {
    pub(super) fn subdivide(&mut self, op: &Value, ids: &BTreeSet<usize>) -> Result<()> {
        let n = count(op, "cuts", 1, 64)? + 1;
        let start = self.positions.len();
        ensure!(
            start + (n - 1) * ids.len() <= LIMIT,
            "subdivision budget exceeded"
        );
        let mut splits = BTreeMap::new();
        for (i, [a, b]) in std::mem::take(&mut self.edges).into_iter().enumerate() {
            if !ids.contains(&i) {
                self.edges.push([a, b]);
                continue;
            }
            let mut chain = vec![a];
            for j in 1..n {
                let p = self.positions[a].lerp(self.positions[b], j as f32 / n as f32);
                chain.push(self.add(p));
            }
            chain.push(b);
            self.edges.extend(chain.windows(2).map(|w| [w[0], w[1]]));
            if a > b {
                chain.reverse();
            }
            splits.insert(key(a, b), chain);
        }
        for f in std::mem::take(&mut self.faces) {
            let mut ring = vec![];
            let mut cut = 0;
            for (a, b) in f.pairs() {
                ring.push(a);
                if let Some(chain) = splits.get(&key(a.vertex, b.vertex)) {
                    cut += 1;
                    for j in 1..n {
                        let vertex = chain[if a.vertex < b.vertex { j } else { n - j }];
                        ring.push(Corner {
                            vertex,
                            uv: a.uv.lerp(b.uv, j as f32 / n as f32),
                        });
                    }
                }
            }
            let sides = f.corners.len();
            if cut == 0 {
                self.faces.push(f);
            } else if cut == sides && sides <= 4 && flag(op, "use_grid_fill", true) {
                ensure!(
                    self.positions.len() + n * n <= LIMIT && self.faces.len() + n * n <= LIMIT,
                    "grid budget exceeded"
                );
                self.grid(&f, &ring, n);
            } else {
                // Fans share the exact split chains, including partial selections.
                ensure!(
                    self.faces.len() + ring.len() <= LIMIT,
                    "fan budget exceeded"
                );
                let p = f
                    .corners
                    .iter()
                    .map(|c| self.positions[c.vertex])
                    .sum::<Vec3>()
                    / sides as f32;
                let uv = f.corners.iter().map(|c| c.uv).sum::<Vec2>() / sides as f32;
                let center = Corner {
                    vertex: self.add(p),
                    uv,
                };
                for i in 0..ring.len() {
                    self.faces
                        .push(f.child([ring[i], ring[(i + 1) % ring.len()], center]));
                }
            }
        }
        let smoothness = number(op, "smoothness", 0.);
        if smoothness != 0. {
            self.rebuild(&BTreeSet::new());
            self.relax(&(start..self.positions.len()).collect(), smoothness, 1);
        }
        let strength = number(op, "fractal", 0.);
        if strength != 0. {
            let normals = self.normals();
            let seed = op["seed"].as_i64().unwrap_or_default() as u32;
            for (p, &normal) in self.positions.iter_mut().zip(&normals).skip(start) {
                *p += normal * (strength * deform::noise(*p, seed));
            }
        }
        Ok(())
    }

    // Row j of the triangle is one cell shorter than row j-1. The quad
    // case is bilinear. In both cases corner attributes stay face-local.
    fn grid(&mut self, f: &Face, ring: &[Corner], n: usize) {
        let tri = f.corners.len() == 3;
        let mut last = ring[..=n].to_vec();
        for j in 1..=n {
            let width = if tri { n - j } else { n };
            let left = ring[ring.len() - j];
            let right = ring[n + j];
            let mut row = vec![left];
            for i in 1..width {
                if j == n {
                    row.push(ring[3 * n - i]);
                    continue;
                }
                let t = i as f32 / width as f32;
                let p = self.positions[left.vertex].lerp(self.positions[right.vertex], t);
                row.push(Corner {
                    vertex: self.add(p),
                    uv: left.uv.lerp(right.uv, t),
                });
            }
            if width > 0 {
                row.push(right);
            }
            for i in 0..width {
                if tri {
                    self.faces.push(f.child([last[i], last[i + 1], row[i]]));
                    self.faces.push(f.child([row[i], last[i + 1], row[i + 1]]));
                } else {
                    self.faces
                        .push(f.child([last[i], last[i + 1], row[i + 1], row[i]]));
                }
            }
            if tri {
                self.faces
                    .push(f.child([last[width], last[width + 1], row[width]]));
            }
            last = row;
        }
    }
}
