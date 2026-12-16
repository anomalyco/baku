use glam::{Vec3, Vec4};
use rayon::prelude::*;

// RGB in xyz, support in w. Store unassociated colours at every level.
struct Level {
    w: usize,
    h: usize,
    p: Vec<Vec4>,
}
impl Level {
    fn reduce(&self) -> Self {
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let mut p = vec![Vec4::ZERO; w * h];
        p.par_chunks_mut(w)
            .with_min_len(4)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, c) in row.iter_mut().enumerate() {
                    let mut sum = Vec3::ZERO;
                    let mut weight = 0.;
                    for j in 2 * y..(2 * y + 2).min(self.h) {
                        for i in 2 * x..(2 * x + 2).min(self.w) {
                            let v = self.p[j * self.w + i];
                            sum += v.truncate() * v.w;
                            weight += v.w;
                        }
                    }
                    *c = (sum / weight.max(1e-20)).extend(weight * 0.25);
                }
            });
        Self { w, h, p }
    }
    fn up(&self, x: usize, y: usize, supported: bool) -> Vec3 {
        let axis = |i: usize, len: usize| {
            if i % 2 == 1 {
                (i / 2 + 1).min(len - 1)
            } else {
                (i / 2).saturating_sub(1)
            }
        };
        let i = axis(x, self.w);
        let j = axis(y, self.h);
        let tap = |x: usize, y: usize| {
            let v = self.p[y * self.w + x];
            if supported && v.w == 0. {
                Vec4::ZERO
            } else {
                v.truncate().extend(1.)
            }
        };
        let row = |k| tap(x / 2, k).lerp(tap(i, k), 0.25);
        let value = row(y / 2).lerp(row(j), 0.25);
        value.truncate() / value.w.max(1e-20)
    }
    fn pull(&mut self) {
        if self.p.iter().all(|v| v.w > 0.) || self.p.len() <= 1 {
            return;
        }
        let mut coarse = self.reduce();
        coarse.pull();
        self.p
            .par_chunks_mut(self.w)
            .with_min_len(4)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    if v.w == 0. {
                        *v = coarse.up(x, y, false).extend(0.);
                    }
                }
            });
    }
}

/// Push measured colours up the mip chain and pull estimates into holes.
/// Support remains zero for estimates; at least one measured texel is needed.
pub fn inpaint(width: usize, pixels: Vec<Vec4>) -> Option<Vec<Vec4>> {
    if width == 0 || !pixels.len().is_multiple_of(width) || !pixels.iter().any(|p| p.w > 0.) {
        return None;
    }
    let mut level = Level {
        w: width,
        h: pixels.len() / width,
        p: pixels,
    };
    level.pull();
    Some(level.p)
}

/// Stream one view at a time. Blend signed detail at fine resolution and
/// low frequencies with progressively wider support, never counting holes.
pub(super) struct Blend(Vec<Level>);
impl Blend {
    pub fn new() -> Self {
        Self(Vec::new())
    }
    pub fn add(&mut self, w: usize, colors: Vec<Vec4>) {
        let mut view = Level {
            w,
            h: colors.len() / w,
            p: colors,
        };
        for band in 0..=5 {
            if self.0.len() == band {
                self.0.push(Level {
                    w: view.w,
                    h: view.h,
                    p: vec![Vec4::ZERO; view.p.len()],
                });
            }
            let next = (band < 5 && view.p.len() > 1).then(|| view.reduce());
            self.0[band]
                .p
                .par_chunks_mut(view.w)
                .with_min_len(4)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, sum) in row.iter_mut().enumerate() {
                        let pixel = view.p[y * view.w + x];
                        if pixel.w <= 0. {
                            continue;
                        }
                        let mut color = pixel.truncate();
                        if let Some(coarse) = &next {
                            // Normalize bilinear taps over valid parents only.
                            color -= coarse.up(x, y, true);
                        }
                        *sum += color.extend(1.) * pixel.w;
                    }
                });
            let Some(n) = next else { break };
            view = n;
        }
    }
    pub fn finish(self) -> Vec<Vec4> {
        let mut parent: Option<Level> = None;
        for mut level in self.0.into_iter().rev() {
            level
                .p
                .par_chunks_mut(level.w)
                .with_min_len(4)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, p) in row.iter_mut().enumerate() {
                        let mut c = p.truncate() / p.w.max(1e-20);
                        if let Some(coarse) = &parent {
                            c += coarse.up(x, y, p.w > 0.)
                        }
                        *p = c.extend(p.w);
                    }
                });
            if parent.is_none() {
                level.pull()
            }
            parent = Some(level);
        }
        parent.unwrap().p
    }
}
