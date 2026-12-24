//! Cuts a mesh into patches small enough for the memory of one workgroup.
//! Patches of one color share no vertex, so they are solved at the same time.
//! Inside a patch the triangles are ordered in rounds that share no vertex.
use crate::Point;
use std::ops::Range;

pub(crate) struct Patch {
    /// Global ids. Corners of `Patches::corners` index this range.
    pub vertices: Range<u32>,
    pub triangles: Range<u32>,
    pub rounds: Range<u32>,
}

/// `N` vertices per item: 3 for triangles.
pub(crate) struct Patches<const N: usize = 3> {
    /// In order of color.
    pub patches: Vec<Patch>,
    pub colors: Vec<Range<u32>>,
    pub vertices: Vec<u32>,
    /// Global triangle ids and their corners within the patch.
    pub triangles: Vec<u32>,
    pub corners: Vec<[u32; N]>,
    /// End of every round in `triangles`.
    pub rounds: Vec<u32>,
}

/// Smallest color per item that no other item at the same vertices has.
fn color<'a>(items: impl Iterator<Item = &'a [u32]>, vertices: usize) -> (Vec<u32>, usize) {
    let mut used: Vec<u64> = vec![0; vertices];
    // Colors past 64 are rare: only fans with very many triangles need them.
    let mut more: Vec<Vec<u64>> = vec![];
    let mut count = 0;
    let colors = items
        .map(|ids| {
            let mut block = 0;
            let c = loop {
                if block > more.len() {
                    more.push(vec![0; vertices]);
                }
                let words = if block == 0 {
                    &mut used
                } else {
                    &mut more[block - 1]
                };
                let taken = ids.iter().fold(0, |t, &i| t | words[i as usize]);
                if taken != u64::MAX {
                    let bit = taken.trailing_ones();
                    for &i in ids {
                        words[i as usize] |= 1 << bit;
                    }
                    break block * 64 + bit as usize;
                }
                block += 1;
            };
            count = count.max(c + 1);
            c as u32
        })
        .collect();
    (colors, count)
}

fn centers<const N: usize>(points: &[Point], faces: &[[u32; N]]) -> Vec<Point> {
    let center = |f: &[u32; N]| [0, 1, 2].map(|a| f.iter().map(|&i| points[i as usize][a]).sum());
    faces.iter().map(center).collect()
}

/// Colors for patches, which are few but cost a wait per color: the patch with
/// the most colors around it goes first.
fn few_colors(parts: &[(Vec<u32>, Vec<u32>)], n: usize) -> (Vec<u32>, usize) {
    let mut patches_at: Vec<Vec<u32>> = vec![vec![]; n];
    for (p, (_, ids)) in (0..).zip(parts) {
        for &i in ids {
            patches_at[i as usize].push(p);
        }
    }
    let mut near: Vec<Vec<u32>> = vec![vec![]; parts.len()];
    for (p, (_, ids)) in parts.iter().enumerate() {
        near[p] = ids
            .iter()
            .flat_map(|&i| &patches_at[i as usize])
            .copied()
            .collect();
        near[p].sort_unstable();
        near[p].dedup();
        near[p].retain(|&q| q as usize != p);
    }
    let mut colors = vec![u32::MAX; parts.len()];
    let mut around: Vec<Vec<u32>> = vec![vec![]; parts.len()];
    let rank = |p: usize, around: &[Vec<u32>]| (around[p].len(), near[p].len(), usize::MAX - p);
    let mut heap: std::collections::BinaryHeap<_> =
        (0..parts.len()).map(|p| rank(p, &around)).collect();
    let mut count = 0;
    while let Some(top) = heap.pop() {
        let p = usize::MAX - top.2;
        if colors[p] != u32::MAX || top != rank(p, &around) {
            continue;
        }
        let own = (0..).find(|c| !around[p].contains(c)).unwrap_or(0);
        colors[p] = own;
        count = count.max(own as usize + 1);
        for &q in &near[p] {
            let q = q as usize;
            if colors[q] == u32::MAX && !around[q].contains(&own) {
                around[q].push(own);
                heap.push(rank(q, &around));
            }
        }
    }
    (colors, count)
}

/// Halves `items` along the longest side of their box until each part fits.
fn split(items: &mut [u32], centers: &[Point], target: usize, parts: &mut Vec<usize>) {
    let n = items.len().div_ceil(target);
    if n <= 1 {
        parts.push(items.len());
        return;
    }
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &t in items.iter() {
        for a in 0..3 {
            low[a] = low[a].min(centers[t as usize][a]);
            high[a] = high[a].max(centers[t as usize][a]);
        }
    }
    let size = |a: usize| high[a] - low[a];
    let axis = (1..3).fold(0, |best, a| if size(a) > size(best) { a } else { best });
    let middle = items.len() * (n / 2) / n;
    items.select_nth_unstable_by(middle, |&a, &b| {
        let at = |t: u32| centers[t as usize][axis];
        at(a).total_cmp(&at(b)).then(a.cmp(&b))
    });
    let (left, right) = items.split_at_mut(middle);
    split(left, centers, target, parts);
    split(right, centers, target, parts);
}

/// Connected parts in order of their first triangle.
fn islands<const N: usize>(faces: &[[u32; N]], vertices: usize) -> Vec<Vec<u32>> {
    let mut parent: Vec<u32> = (0..vertices as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for face in faces {
        for &other in &face[1..] {
            let (p, q) = (root(&mut parent, face[0]), root(&mut parent, other));
            parent[p.max(q) as usize] = p.min(q);
        }
    }
    let mut index = vec![u32::MAX; vertices];
    let mut out: Vec<Vec<u32>> = vec![];
    for (t, face) in faces.iter().enumerate() {
        let r = root(&mut parent, face[0]) as usize;
        if index[r] == u32::MAX {
            index[r] = out.len() as u32;
            out.push(vec![]);
        }
        out[index[r] as usize].push(t as u32);
    }
    out
}

/// Vertices of these triangles in the order they appear.
fn ids_of<const N: usize>(faces: &[[u32; N]], items: &[u32], slot: &mut [u32]) -> Vec<u32> {
    let mut ids: Vec<u32> = vec![];
    for i in items.iter().flat_map(|&t| faces[t as usize]) {
        if slot[i as usize] == u32::MAX {
            slot[i as usize] = 0;
            ids.push(i);
        }
    }
    for &i in &ids {
        slot[i as usize] = u32::MAX;
    }
    ids
}

impl<const N: usize> Patches<N> {
    /// Patches of about `target` triangles and at most `room` triangles and
    /// `room_vertices` vertices, compact in `points`.
    pub fn new(
        points: &[Point],
        faces: &[[u32; N]],
        target: usize,
        room: usize,
        room_vertices: usize,
    ) -> Self {
        let centers = centers(points, faces);
        let mut slot = vec![u32::MAX; points.len()];
        let mut ids_of = |items: &[u32]| ids_of(faces, items, &mut slot);
        // Triangles and vertices of each patch.
        let mut parts: Vec<(Vec<u32>, Vec<u32>)> = vec![];
        for mut island in islands(faces, points.len()) {
            let mut sizes = vec![];
            split(&mut island, &centers, target, &mut sizes);
            let mut rest = &mut island[..];
            for size in sizes {
                let (part, tail) = rest.split_at_mut(size);
                rest = tail;
                let mut open = vec![part];
                while let Some(part) = open.pop() {
                    let ids = ids_of(part);
                    if ids.len() > room_vertices {
                        let half = part.len().div_ceil(2);
                        let mut halves = vec![];
                        split(part, &centers, half, &mut halves);
                        let (a, b) = part.split_at_mut(halves[0]);
                        open.extend([b, a]);
                        continue;
                    }
                    // Tiny loose parts share a patch.
                    match parts.last_mut() {
                        Some((items, all))
                            if items.len() + part.len() <= target
                                && all.len() + ids.len() <= room_vertices
                                && !ids.iter().any(|i| all.contains(i)) =>
                        {
                            items.extend(&*part);
                            all.extend(ids);
                        }
                        _ => parts.push((part.to_vec(), ids)),
                    }
                }
            }
        }
        debug_assert!(parts.iter().all(|(items, _)| items.len() <= room));
        Self::color(points.len(), faces, parts)
    }

    /// Orders patches by color and their triangles by round.
    fn color(n: usize, faces: &[[u32; N]], parts: Vec<(Vec<u32>, Vec<u32>)>) -> Self {
        let mut slot = vec![u32::MAX; n];
        let (colors, count) = few_colors(&parts, n);
        let mut order: Vec<usize> = (0..parts.len()).collect();
        order.sort_by_key(|&p| colors[p]);
        let mut out = Self {
            patches: vec![],
            colors: vec![],
            vertices: vec![],
            triangles: vec![],
            corners: vec![],
            rounds: vec![],
        };
        let mut ends = vec![0; count];
        for p in order {
            let (items, ids) = &parts[p];
            for (k, &i) in ids.iter().enumerate() {
                slot[i as usize] = k as u32;
            }
            let corners: Vec<[u32; N]> = items
                .iter()
                .map(|&t| faces[t as usize].map(|i| slot[i as usize]))
                .collect();
            let (rounds, round_count) = color(corners.iter().map(|c| &c[..]), ids.len());
            let start = |list: usize| list as u32;
            let (v, t, r) = (
                start(out.vertices.len()),
                start(out.triangles.len()),
                start(out.rounds.len()),
            );
            for round in 0..round_count as u32 {
                for k in (0..items.len()).filter(|&k| rounds[k] == round) {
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
            ends[colors[p] as usize] = out.patches.len() as u32;
        }
        let mut start = 0;
        for end in ends {
            out.colors.push(start..end);
            start = end;
        }
        out
    }

    /// Other patches, each around a spot where borders of these patches meet, so
    /// that what these leave at their borders lies inside those.
    pub fn between(
        &self,
        points: &[Point],
        faces: &[[u32; N]],
        room: usize,
        room_vertices: usize,
    ) -> Self {
        let n = points.len();
        let mut patches_at = vec![0u32; n];
        for &i in &self.vertices {
            patches_at[i as usize] += 1;
        }
        let mut fans: Vec<Vec<u32>> = vec![vec![]; n];
        for (t, face) in (0..).zip(faces) {
            for &i in face {
                fans[i as usize].push(t);
            }
        }
        // Nearest seed of each triangle, breadth first. Seeds keep apart, so that
        // two spots next to each other do not halve a patch.
        let mut order: Vec<u32> = (0..n as u32)
            .filter(|&i| patches_at[i as usize] > 1)
            .collect();
        order.sort_by_key(|&i| (u32::MAX - patches_at[i as usize], i));
        let apart = 3;
        let mut near = vec![false; n];
        let mut owner = vec![u32::MAX; faces.len()];
        let mut queue = std::collections::VecDeque::new();
        let mut count = 0;
        for &i in order.iter().filter(|&&i| patches_at[i as usize] > 2) {
            if near[i as usize] {
                continue;
            }
            let mut ring = vec![i];
            near[i as usize] = true;
            for _ in 0..apart {
                let around = ring.iter().flat_map(|&j| &fans[j as usize]);
                let mut next = vec![];
                for j in around.flat_map(|&t| faces[t as usize]) {
                    if !std::mem::replace(&mut near[j as usize], true) {
                        next.push(j);
                    }
                }
                ring = next;
            }
            for &t in &fans[i as usize] {
                if owner[t as usize] == u32::MAX {
                    owner[t as usize] = count;
                    queue.push_back(t);
                }
            }
            count += 1;
        }
        let mut start = 0;
        loop {
            while let Some(t) = queue.pop_front() {
                for &next in faces[t as usize].iter().flat_map(|&i| &fans[i as usize]) {
                    if owner[next as usize] == u32::MAX {
                        owner[next as usize] = owner[t as usize];
                        queue.push_back(next);
                    }
                }
            }
            // Parts without such a spot stay whole as far as they fit.
            let Some(t) = (start..faces.len()).find(|&t| owner[t] == u32::MAX) else {
                break;
            };
            start = t;
            owner[t] = count;
            count += 1;
            queue.push_back(t as u32);
        }
        let mut items: Vec<Vec<u32>> = vec![vec![]; count as usize];
        for (t, &o) in (0..).zip(&owner) {
            items[o as usize].push(t);
        }
        let mut slot = vec![u32::MAX; n];
        let mut parts = vec![];
        for mut own in items.into_iter().filter(|own| !own.is_empty()) {
            let mut open = vec![&mut own[..]];
            while let Some(part) = open.pop() {
                let ids = ids_of(faces, part, &mut slot);
                if part.len() <= room && ids.len() <= room_vertices {
                    parts.push((part.to_vec(), ids));
                    continue;
                }
                let mut halves = vec![];
                split(
                    part,
                    &centers(points, faces),
                    part.len().div_ceil(2),
                    &mut halves,
                );
                let (a, b) = part.split_at_mut(halves[0]);
                open.extend([b, a]);
            }
        }
        Self::color(n, faces, parts)
    }
}

#[test]
fn patches_cover_the_mesh_once_and_never_race() {
    let (mut points, mut faces) = super::testing::sheet(90, 70, [1., 0.8], 0.);
    // A fan with more triangles at one vertex than a patch can hold, and loose bits.
    let hub = points.len() as u32;
    points.push([3., 0., 0.]);
    for k in 0..700 {
        let a = std::f32::consts::TAU * k as f32 / 700.;
        points.push([3. + a.cos(), a.sin(), 0.]);
        faces.push([hub, hub + 1 + k, hub + 1 + (k + 1) % 700]);
    }
    for k in 0..40 {
        let i = points.len() as u32;
        points.extend([
            [k as f32, 5., 0.],
            [k as f32, 5.1, 0.],
            [k as f32 + 0.1, 5., 0.],
        ]);
        faces.push([i, i + 1, i + 2]);
    }
    let (room, room_vertices) = (256, 160);
    let p = Patches::new(&points, &faces, 200, room, room_vertices);
    let mut seen = p.triangles.clone();
    seen.sort_unstable();
    assert!(seen.iter().copied().eq(0..faces.len() as u32));
    for color in &p.colors {
        let mut owner = vec![false; points.len()];
        for patch in &p.patches[color.start as usize..color.end as usize] {
            let ids = &p.vertices[patch.vertices.start as usize..patch.vertices.end as usize];
            assert!(ids.len() <= room_vertices && patch.triangles.len() <= room);
            for &i in ids {
                assert!(!std::mem::replace(&mut owner[i as usize], true));
            }
            let mut start = patch.triangles.start;
            for &end in &p.rounds[patch.rounds.start as usize..patch.rounds.end as usize] {
                let mut busy = vec![false; ids.len()];
                for t in start as usize..end as usize {
                    for (k, i) in p.corners[t].into_iter().enumerate() {
                        assert_eq!(ids[i as usize], faces[p.triangles[t] as usize][k]);
                        assert!(!std::mem::replace(&mut busy[i as usize], true));
                    }
                }
                start = end;
            }
            assert_eq!(start, patch.triangles.end);
        }
    }
    assert!(p.colors.len() <= 12, "{}", p.colors.len());
}
