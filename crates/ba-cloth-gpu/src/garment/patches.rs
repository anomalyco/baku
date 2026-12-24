//! Cuts a mesh into patches small enough for the memory of one workgroup. All
//! patches of a layout are solved at the same time, each on its own copy of the
//! vertices it shares. What that leaves wrong gathers at the borders, so there
//! are two layouts, and no edge is a border in both.
//! Inside a patch the triangles are ordered in rounds that share no vertex.
use crate::{Face, Point};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::ops::Range;

/// Most triangles and vertices of a patch.
#[derive(Clone, Copy)]
pub(crate) struct Room {
    pub triangles: usize,
    pub vertices: usize,
}

pub(crate) struct Patch {
    /// Global ids. Corners of `Patches::corners` index this range.
    pub vertices: Range<u32>,
    pub triangles: Range<u32>,
    pub rounds: Range<u32>,
}

#[derive(Default)]
pub(crate) struct Patches {
    pub patches: Vec<Patch>,
    pub vertices: Vec<u32>,
    /// Global triangle ids and their corners within the patch.
    pub triangles: Vec<u32>,
    pub corners: Vec<Face>,
    /// End of every round in `triangles`.
    pub rounds: Vec<u32>,
}

/// The mesh, with what several steps look up in it.
pub(crate) struct Mesh<'a> {
    faces: &'a [Face],
    /// Middle of each triangle.
    centers: Vec<glam::Vec3>,
    /// Triangles over the edges of each triangle.
    across: Vec<Vec<u32>>,
    /// Triangles at each vertex.
    fans: Vec<Vec<u32>>,
}

/// Joined numbers, the lowest standing for all.
struct Union(Vec<u32>);

impl Union {
    fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            self.0[i as usize] = self.0[self.0[i as usize] as usize];
            i = self.0[i as usize];
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b) as usize] = a.min(b);
    }

    /// Members of each group, in order of its first.
    fn groups(mut self) -> Vec<Vec<u32>> {
        let mut index = vec![u32::MAX; self.0.len()];
        let mut out: Vec<Vec<u32>> = vec![];
        for i in 0..self.0.len() as u32 {
            let r = self.root(i) as usize;
            if index[r] == u32::MAX {
                index[r] = out.len() as u32;
                out.push(vec![]);
            }
            out[index[r] as usize].push(i);
        }
        out
    }
}

/// Distances over the surface from a triangle, within one part of the mesh.
struct Reach {
    distance: Vec<f32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

/// Rounds of triangles that share no vertex, by triangle, and how many.
/// Uses deterministic DSATUR (highest saturation, then highest vertex-degree
/// sum, then lowest index) to keep the round count near the maximum fan size.
fn rounds(corners: &[Face], vertices: usize) -> (Vec<u32>, u32) {
    let n = corners.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut deg = vec![0u32; vertices];
    for face in corners {
        for &i in face {
            deg[i as usize] += 1;
        }
    }
    // One bit per round. Only a fan of very many triangles needs a second word.
    let mut used: Vec<Vec<u64>> = vec![vec![0; vertices]];
    let mut of = vec![u32::MAX; n];
    let mut count = 0u32;
    let assign = |face: &Face, used: &mut Vec<Vec<u64>>, count: &mut u32| -> u32 {
        let mut block = 0;
        loop {
            if block == used.len() {
                used.push(vec![0; vertices]);
            }
            let words = &mut used[block];
            let bit = face
                .iter()
                .fold(0, |t, &i| t | words[i as usize])
                .trailing_ones();
            if bit < 64 {
                for &i in face {
                    words[i as usize] |= 1 << bit;
                }
                let round = 64 * block as u32 + bit;
                *count = (*count).max(round + 1);
                return round;
            }
            block += 1;
        }
    };
    if n <= 1024 {
        let weight: Vec<u32> = corners
            .iter()
            .map(|f| f.iter().map(|&i| deg[i as usize]).sum())
            .collect();
        let mut done = vec![false; n];
        for _ in 0..n {
            let mut best = usize::MAX;
            let mut best_key = (0u32, 0u32);
            for t in 0..n {
                if done[t] {
                    continue;
                }
                let f = corners[t];
                let mut sat = 0u32;
                for words in &used {
                    let mask = words[f[0] as usize] | words[f[1] as usize] | words[f[2] as usize];
                    sat += mask.count_ones();
                }
                let key = (sat, weight[t]);
                if best == usize::MAX || key > best_key {
                    best = t;
                    best_key = key;
                }
            }
            done[best] = true;
            of[best] = assign(&corners[best], &mut used, &mut count);
        }
    } else {
        // Natural-order greedy stays O(n) and preserves mesh-order locality
        // (fewer colors than degree-sorted greedy on regular border strips).
        for (t, face) in corners.iter().enumerate() {
            of[t] = assign(face, &mut used, &mut count);
        }
    }
    (of, count)
}

impl<'a> Mesh<'a> {
    pub fn new(points: &[Point], faces: &'a [Face]) -> Self {
        let mut fans: Vec<Vec<u32>> = vec![vec![]; points.len()];
        for (t, face) in (0..).zip(faces) {
            for &i in face {
                fans[i as usize].push(t);
            }
        }
        let at = |i: &u32| glam::Vec3::from(points[*i as usize]);
        let center = |f: &Face| f.iter().map(at).sum::<glam::Vec3>() / 3.;
        let mut across = vec![vec![]; faces.len()];
        for same in edges(faces).chunk_by(|a, b| a.0 == b.0) {
            for pair in same.windows(2) {
                let (t, other) = (pair[0].1, pair[1].1);
                across[t as usize].push(other);
                across[other as usize].push(t);
            }
        }
        Self {
            faces,
            centers: faces.iter().map(center).collect(),
            across,
            fans,
        }
    }

    /// Vertices of these triangles in the order they appear.
    fn vertices(&self, items: &[u32], seen: &mut [bool]) -> Vec<u32> {
        let mut ids: Vec<u32> = vec![];
        for i in items.iter().flat_map(|&t| self.faces[t as usize]) {
            if !std::mem::replace(&mut seen[i as usize], true) {
                ids.push(i);
            }
        }
        for &i in &ids {
            seen[i as usize] = false;
        }
        ids
    }

    /// Patches that are compact and full.
    pub fn patches(&self, room: Room) -> Patches {
        let mut parts: Vec<(Vec<u32>, Vec<u32>)> = vec![];
        let mut seen = vec![false; self.fans.len()];
        let mut reach = self.reach();
        let mut islands = Union::new(self.faces.len());
        for fan in &self.fans {
            for pair in fan.windows(2) {
                islands.join(pair[0], pair[1]);
            }
        }
        for mut island in islands.groups() {
            let mut open = vec![&mut island[..]];
            while let Some(part) = open.pop() {
                let ids = self.vertices(part, &mut seen);
                if part.len() > room.triangles || ids.len() > room.vertices {
                    // Full patches cost less than many half empty ones.
                    let wanted = part.len().div_ceil(room.triangles).max(2);
                    let middle = part.len() * (wanted / 2) / wanted;
                    self.sort(&mut reach, part);
                    let (a, b) = part.split_at_mut(middle);
                    open.extend([b, a]);
                    continue;
                }
                // Tiny loose parts share a patch.
                match parts.last_mut() {
                    Some((items, all))
                        if items.len() + part.len() <= room.triangles
                            && all.len() + ids.len() <= room.vertices
                            && !ids.iter().any(|i| all.contains(i)) =>
                    {
                        items.extend(&*part);
                        all.extend(ids);
                    }
                    _ => parts.push((part.to_vec(), ids)),
                }
            }
        }
        self.pack(parts)
    }

    /// Distance of the triangles of `part` from the first of `from`, along the
    /// surface, and the last one reached. What hangs together only elsewhere, or
    /// not at all, follows in order.
    fn spread(&self, reach: &mut Reach, part: &[u32], from: u32) -> u32 {
        for &t in part {
            reach.distance[t as usize] = f32::MAX;
        }
        let (mut last, mut start, mut next) = (from, from, 0);
        let mut base = 0f32;
        loop {
            reach.distance[start as usize] = base;
            reach.heap.push(Reverse((base.to_bits(), start)));
            // Bits of positive floats sort like the floats.
            while let Some(Reverse((bits, t))) = reach.heap.pop() {
                let d = f32::from_bits(bits);
                if d > reach.distance[t as usize] {
                    continue;
                }
                (last, base) = (t, d);
                for &o in &self.across[t as usize] {
                    let far = d + self.centers[t as usize].distance(self.centers[o as usize]);
                    // Triangles of other parts are marked as nearer than any.
                    if far < reach.distance[o as usize] {
                        reach.distance[o as usize] = far;
                        reach.heap.push(Reverse((far.to_bits(), o)));
                    }
                }
            }
            while next < part.len() && reach.distance[part[next] as usize] < f32::MAX {
                next += 1;
            }
            let Some(&t) = part.get(next) else {
                return last;
            };
            start = t;
        }
    }

    /// Share of the way from one end of `part` to the other, by triangle.
    fn along(&self, reach: &mut Reach, part: &[u32]) -> Vec<f32> {
        let end = self.spread(reach, part, part[0]);
        let other = self.spread(reach, part, end);
        let from: Vec<f32> = part.iter().map(|&t| reach.distance[t as usize]).collect();
        self.spread(reach, part, other);
        let share = |(&t, d): (&u32, f32)| d - reach.distance[t as usize];
        let out = part.iter().zip(from).map(share).collect();
        for &t in part {
            reach.distance[t as usize] = -1.;
        }
        out
    }

    /// Sorts triangles from one end of `part` to the other.
    fn sort(&self, reach: &mut Reach, part: &mut [u32]) {
        let mut order: Vec<(f32, u32)> = self
            .along(reach, part)
            .into_iter()
            .zip(part.iter().copied())
            .collect();
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (t, (_, sorted)) in part.iter_mut().zip(order) {
            *t = sorted;
        }
    }

    fn reach(&self) -> Reach {
        Reach {
            distance: vec![-1.; self.faces.len()],
            heap: BinaryHeap::new(),
        }
    }

    /// A second layout: its patches grow around the spots where borders of the
    /// first one meet, and the triangles on both sides of a border stay together.
    pub fn between(&self, first: &Patches, room: Room) -> Patches {
        let n = self.fans.len();
        let mut patch_of = vec![0; self.faces.len()];
        let mut place = vec![0u32; self.faces.len()];
        let mut patches_at = vec![0u32; n];
        for (p, patch) in first.patches.iter().enumerate() {
            for k in patch.triangles.clone() {
                patch_of[first.triangles[k as usize] as usize] = p;
                place[first.triangles[k as usize] as usize] = k;
            }
        }
        for &i in &first.vertices {
            patches_at[i as usize] += 1;
        }
        let mut tied = Union::new(self.faces.len());
        for same in edges(self.faces).chunk_by(|a, b| a.0 == b.0) {
            for pair in same.windows(2) {
                let (t, other) = (pair[0].1, pair[1].1);
                if patch_of[t as usize] != patch_of[other as usize] {
                    tied.join(t, other);
                }
            }
        }
        let groups = tied.groups();
        let mut group_of = vec![0u32; self.faces.len()];
        for (g, group) in (0..).zip(&groups) {
            for &t in group {
                group_of[t as usize] = g;
            }
        }

        // Nearest seed of each group, breadth first. Seeds keep apart, so that two
        // spots next to each other do not halve a patch.
        const APART: usize = 3;
        let mut order: Vec<u32> = (0..n as u32)
            .filter(|&i| patches_at[i as usize] > 2)
            .collect();
        order.sort_by_key(|&i| (u32::MAX - patches_at[i as usize], i));
        let mut near = vec![false; n];
        let mut owner = vec![u32::MAX; groups.len()];
        let mut queue = VecDeque::new();
        let mut count = 0;
        for i in order {
            if near[i as usize] {
                continue;
            }
            let mut ring = vec![i];
            near[i as usize] = true;
            for _ in 0..APART {
                let mut next = vec![];
                for &t in ring.iter().flat_map(|&j| &self.fans[j as usize]) {
                    for j in self.faces[t as usize] {
                        if !std::mem::replace(&mut near[j as usize], true) {
                            next.push(j);
                        }
                    }
                }
                ring = next;
            }
            for &t in &self.fans[i as usize] {
                let g = group_of[t as usize];
                if owner[g as usize] == u32::MAX {
                    owner[g as usize] = count;
                    queue.push_back(g);
                }
            }
            count += 1;
        }
        let mut start = 0;
        loop {
            while let Some(g) = queue.pop_front() {
                let corners = groups[g as usize]
                    .iter()
                    .flat_map(|&t| self.faces[t as usize]);
                for &t in corners.flat_map(|i| &self.fans[i as usize]) {
                    let next = group_of[t as usize];
                    if owner[next as usize] == u32::MAX {
                        owner[next as usize] = owner[g as usize];
                        queue.push_back(next);
                    }
                }
            }
            // Loose parts without such a spot stay whole as far as they fit.
            let Some(g) = (start..groups.len()).find(|&g| owner[g] == u32::MAX) else {
                break;
            };
            start = g;
            owner[g] = count;
            count += 1;
            queue.push_back(g as u32);
        }
        let mut items: Vec<Vec<u32>> = vec![vec![]; count as usize];
        for (g, &o) in (0..).zip(&owner) {
            items[o as usize].push(g);
        }

        let mut seen = vec![false; n];
        let mut parts = vec![];
        let mut reach = self.reach();
        let mut along_of = vec![0.; groups.len()];
        for mut own in items.into_iter().filter(|own| !own.is_empty()) {
            let mut open = vec![&mut own[..]];
            while let Some(part) = open.pop() {
                let of = |g: &u32| groups[*g as usize].iter().copied();
                let mut all: Vec<u32> = part.iter().flat_map(of).collect();
                let ids = self.vertices(&all, &mut seen);
                if all.len() <= room.triangles && ids.len() <= room.vertices {
                    parts.push((all, ids));
                } else if part.len() > 1 {
                    // A group goes where its first triangle goes.
                    for (t, along) in all.iter().zip(self.along(&mut reach, &all)) {
                        if groups[group_of[*t as usize] as usize][0] == *t {
                            along_of[group_of[*t as usize] as usize] = along;
                        }
                    }
                    part.sort_unstable_by(|&a, &b| {
                        let at = |g: u32| along_of[g as usize];
                        at(a).total_cmp(&at(b)).then(a.cmp(&b))
                    });
                    let (a, b) = part.split_at_mut(part.len() / 2);
                    open.extend([b, a]);
                } else {
                    // Borders of the first layout so dense that what they tie together
                    // fills a patch. It is cut all the same.
                    while !all.is_empty() {
                        let mut fit = all.len().min(room.triangles);
                        while self.vertices(&all[..fit], &mut seen).len() > room.vertices {
                            fit = fit.div_ceil(2);
                        }
                        let rest = all.split_off(fit);
                        let ids = self.vertices(&all, &mut seen);
                        parts.push((std::mem::replace(&mut all, rest), ids));
                    }
                }
            }
        }
        // Neighbours in the first layout lie near each other in memory here too.
        parts.sort_by_key(|(items, _)| items.iter().map(|&t| place[t as usize]).min());
        self.pack(parts)
    }

    /// Triangles touching a vertex shared by two or more patches of `layout`,
    /// grouped into non-overlapping color ranges that share no vertex.
    pub fn border_rounds(&self, layout: &Patches) -> (Vec<u32>, Vec<Range<u32>>) {
        let mut copies = vec![0u32; self.fans.len()];
        for &i in &layout.vertices {
            copies[i as usize] += 1;
        }
        let mut items = Vec::new();
        let mut faces = Vec::new();
        for (t, face) in (0u32..).zip(self.faces) {
            if face.iter().any(|&i| copies[i as usize] > 1) {
                items.push(t);
                faces.push(*face);
            }
        }
        if items.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let (color_of, count) = rounds(&faces, self.fans.len());
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); count as usize];
        for (&t, &c) in items.iter().zip(&color_of) {
            buckets[c as usize].push(t);
        }
        let mut out = Vec::with_capacity(items.len());
        let mut ranges = Vec::with_capacity(count as usize);
        for bucket in buckets {
            if bucket.is_empty() {
                continue;
            }
            let start = out.len() as u32;
            out.extend(bucket);
            ranges.push(start..out.len() as u32);
        }
        (out, ranges)
    }

    fn pack(&self, parts: Vec<(Vec<u32>, Vec<u32>)>) -> Patches {
        let mut slot = vec![u32::MAX; self.fans.len()];
        let mut out = Patches::default();
        for (items, ids) in parts {
            for (k, &i) in (0..).zip(&ids) {
                slot[i as usize] = k;
            }
            let corners: Vec<Face> = items
                .iter()
                .map(|&t| self.faces[t as usize].map(|i| slot[i as usize]))
                .collect();
            let (round_of, count) = rounds(&corners, ids.len());
            let [v, t, r] =
                [out.vertices.len(), out.triangles.len(), out.rounds.len()].map(|n| n as u32);
            for round in 0..count {
                for k in (0..items.len()).filter(|&k| round_of[k] == round) {
                    out.triangles.push(items[k]);
                    out.corners.push(corners[k]);
                }
                out.rounds.push(out.triangles.len() as u32);
            }
            out.vertices.extend(ids);
            out.patches.push(Patch {
                vertices: v..out.vertices.len() as u32,
                triangles: t..out.triangles.len() as u32,
                rounds: r..out.rounds.len() as u32,
            });
        }
        out
    }
}

/// Every edge with a triangle at it, sorted by edge.
fn edges(faces: &[Face]) -> Vec<([u32; 2], u32)> {
    let mut out = Vec::with_capacity(3 * faces.len());
    for (t, f) in (0..).zip(faces) {
        for k in 0..3 {
            let [a, b] = [f[k], f[(k + 1) % 3]];
            out.push(([a.min(b), a.max(b)], t));
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::super::testing::sheet;
    use super::*;

    const ROOM: Room = Room {
        triangles: 192,
        vertices: 128,
    };

    /// Patch of every triangle, after checking that the layout is sound.
    fn owners(p: &Patches, faces: &[Face]) -> Vec<usize> {
        let mut owner = vec![usize::MAX; faces.len()];
        for (n, patch) in p.patches.iter().enumerate() {
            let ids = &p.vertices[patch.vertices.start as usize..patch.vertices.end as usize];
            assert!(ids.len() <= ROOM.vertices && patch.triangles.len() <= ROOM.triangles);
            let mut start = patch.triangles.start;
            for &end in &p.rounds[patch.rounds.start as usize..patch.rounds.end as usize] {
                let mut busy = vec![false; ids.len()];
                for t in start as usize..end as usize {
                    let own = &mut owner[p.triangles[t] as usize];
                    assert_eq!(std::mem::replace(own, n), usize::MAX);
                    for (k, i) in p.corners[t].into_iter().enumerate() {
                        assert_eq!(ids[i as usize], faces[p.triangles[t] as usize][k]);
                        assert!(!std::mem::replace(&mut busy[i as usize], true));
                    }
                }
                start = end;
            }
            assert_eq!(start, patch.triangles.end);
        }
        assert!(owner.iter().all(|&o| o != usize::MAX));
        owner
    }

    fn check(name: &str, points: &[Point], faces: &[Face]) {
        let mesh = Mesh::new(points, faces);
        let first = mesh.patches(ROOM);
        let second = mesh.between(&first, ROOM);
        let of = [&first, &second].map(|p| owners(p, faces));
        for same in edges(faces).chunk_by(|a, b| a.0 == b.0) {
            for pair in same.windows(2) {
                let border = |of: &[usize]| of[pair[0].1 as usize] != of[pair[1].1 as usize];
                let [a, b] = pair[0].0;
                assert!(!(border(&of[0]) && border(&of[1])), "{name}: edge {a}-{b}");
            }
        }
    }

    /// Next number between 0 and 1.
    fn random(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    #[test]
    fn no_edge_is_a_border_in_both_layouts() {
        for (nx, ny) in [
            (1, 1),
            (1, 900),
            (2, 700),
            (7, 300),
            (50, 100),
            (90, 70),
            (224, 224),
        ] {
            let (points, faces) = sheet(nx, ny, [nx as f32, ny as f32], 0.);
            check(&format!("sheet {nx} x {ny}"), &points, &faces);
        }

        // Diagonals at random, uneven points, holes, triangles in no order.
        let mut seed = 3;
        for run in 0..12 {
            let (nx, ny) = (20 + 9 * run, 90 - 5 * run);
            let mut points: Vec<Point> = vec![];
            for j in 0..=ny {
                for i in 0..=nx {
                    let mut at = |k: usize| k as f32 + 0.8 * (random(&mut seed) - 0.5);
                    points.push([at(i), at(j), 0.]);
                }
            }
            let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
            let mut faces: Vec<Face> = vec![];
            for j in 0..ny {
                for i in 0..nx {
                    let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    let pair = match random(&mut seed) {
                        r if r < 0.03 => continue,
                        r if r < 0.5 => [[a, b, c], [a, c, d]],
                        _ => [[a, b, d], [b, c, d]],
                    };
                    faces.extend(pair);
                }
            }
            for k in (1..faces.len()).rev() {
                faces.swap(k, (random(&mut seed) * (k + 1) as f32) as usize);
            }
            check(&format!("uneven sheet {run}"), &points, &faces);
        }

        // More triangles at one vertex than fit in a patch.
        let mut points: Vec<Point> = vec![[0.; 3]];
        let mut faces: Vec<Face> = vec![];
        for k in 0..700 {
            let a = std::f32::consts::TAU * k as f32 / 700.;
            points.push([a.cos(), a.sin(), 0.]);
            faces.push([0, 1 + k, 1 + (k + 1) % 700]);
        }
        check("fan", &points, &faces);

        // Four panels sewn along one row, a closed tube, and loose bits.
        let (mut points, mut faces) = (vec![], vec![]);
        for j in 0..=60u32 {
            points.push([0., j as f32, 0.]);
        }
        for panel in 0..4 {
            let a = 1.5 * panel as f32;
            let mut last: Vec<u32> = (0..=60).collect();
            for i in 1..=30 {
                let next: Vec<u32> = (0..=60).map(|j| points.len() as u32 + j).collect();
                points.extend((0..=60).map(|j| [i as f32 * a.cos(), j as f32, i as f32 * a.sin()]));
                for j in 0..60 {
                    faces.extend([
                        [last[j], next[j], next[j + 1]],
                        [last[j], next[j + 1], last[j + 1]],
                    ]);
                }
                last = next;
            }
        }
        let base = points.len() as u32;
        for j in 0..=80 {
            for i in 0..24 {
                let a = std::f32::consts::TAU * i as f32 / 24.;
                points.push([100. + 4. * a.cos(), j as f32, 4. * a.sin()]);
            }
        }
        for j in 0..80 {
            for i in 0..24 {
                let at = |i: u32, j: u32| base + 24 * j + i % 24;
                faces.extend([
                    [at(i, j), at(i + 1, j), at(i + 1, j + 1)],
                    [at(i, j), at(i + 1, j + 1), at(i, j + 1)],
                ]);
            }
        }
        for k in 0..40 {
            let i = points.len() as u32;
            points.extend([
                [k as f32, -9., 0.],
                [k as f32, -9.1, 0.],
                [k as f32 + 0.1, -9., 0.],
            ]);
            faces.push([i, i + 1, i + 2]);
        }
        check("panels, tube and bits", &points, &faces);
    }

    #[test]
    fn border_rounds_cover_shared_vertices_without_overlap() {
        let room = super::super::membrane::ROOM;
        for (nx, ny) in [(1, 1), (12, 12), (50, 60), (7, 120)] {
            let (points, faces) = sheet(nx, ny, [nx as f32, ny as f32], 0.);
            let mesh = Mesh::new(&points, &faces);
            let first = mesh.patches(room);
            let second = mesh.between(&first, room);
            for layout in [&first, &second] {
                for patch in &layout.patches {
                    assert!(patch.vertices.len() <= room.vertices);
                    assert!(patch.triangles.len() <= room.triangles);
                }
                let mut copies = vec![0u32; points.len()];
                for &i in &layout.vertices {
                    copies[i as usize] += 1;
                }
                let (tris, ranges) = mesh.border_rounds(layout);
                let mut seen_tri = vec![false; faces.len()];
                for range in &ranges {
                    let mut busy = vec![false; points.len()];
                    for &t in &tris[range.start as usize..range.end as usize] {
                        assert!(!std::mem::replace(&mut seen_tri[t as usize], true));
                        for i in faces[t as usize] {
                            assert!(
                                !std::mem::replace(&mut busy[i as usize], true),
                                "sheet {nx}x{ny}: vertex {i} shared within one border color"
                            );
                        }
                    }
                }
                for (t, face) in faces.iter().enumerate() {
                    let is_border = face.iter().any(|&i| copies[i as usize] > 1);
                    assert_eq!(seen_tri[t], is_border, "sheet {nx}x{ny}: tri {t}");
                }
            }
        }
    }
}
