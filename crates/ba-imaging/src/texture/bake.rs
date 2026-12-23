use super::{Bvh, Lighting, Mesh, delight, mesh::Face, pyramid::Blend};
use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3, Vec4};
use image::{GrayImage, RgbaImage};
use rayon::prelude::*;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    image: PathBuf,
    mask: Option<PathBuf>,
    eye: [f32; 3],
    target: [f32; 3],
    up: [f32; 3],
    ortho_width: Option<f32>,
    focal: Option<[f32; 2]>,
    center: Option<[f32; 2]>,
    #[serde(default)]
    auto_bbox: bool,
}

struct View {
    img: RgbaImage,
    depth: Vec<f32>,
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    down: Vec3,
    scale: Vec2,
    center: Vec2,
    ortho: bool,
}
impl View {
    fn open(
        c: Camera,
        dir: &Path,
        mesh: &Mesh,
        lighting: Option<Lighting>,
        read: &super::Reader<'_>,
        remaining: &mut u64,
    ) -> Result<Self> {
        let path = dir.join(&c.image);
        let bytes = read(&path)?;
        let (w, h) = super::dimensions(&bytes).with_context(|| path.display().to_string())?;
        *remaining = remaining
            .checked_sub(w as u64 * h as u64 * 8)
            .context("aggregate photo and depth buffers exceed 512 MiB")?;
        let mut img = super::decode(&bytes)?;
        drop(bytes);

        if let Some(mask) = &c.mask {
            let mask = decode_mask(&read(&dir.join(mask))?, img.dimensions())?;
            ensure!(
                mask.dimensions() == img.dimensions(),
                "photo mask dimensions must match"
            );
            for (p, m) in img.pixels_mut().zip(mask.pixels()) {
                p[3] = ((p[3] as u16 * m[0] as u16) / 255) as u8
            }
        }
        if let Some(opts) = lighting {
            delight(&mut img, opts)
        }
        Self::from_pixels(c, img, mesh)
    }
    fn from_pixels(c: Camera, img: RgbaImage, mesh: &Mesh) -> Result<Self> {
        let dims = Vec2::new(img.width() as f32, img.height() as f32);
        let eye = Vec3::from_array(c.eye);
        let forward = (Vec3::from_array(c.target) - eye).normalize_or_zero();
        let right = forward.cross(Vec3::from_array(c.up)).normalize_or_zero();
        let down = forward.cross(right);
        let mut center = c.center.map(Vec2::from_array).unwrap_or(dims * 0.5);
        let ortho = c.focal.is_none();
        ensure!(
            eye.is_finite()
                && eye.abs().max_element() < 1e17
                && forward.is_normalized()
                && down.is_normalized()
                && right.is_normalized()
                && center.is_finite()
                && !(c.focal.is_some() && c.ortho_width.is_some()),
            "invalid camera basis or intrinsics"
        );
        let mut scale = if let Some(f) = c.focal {
            Vec2::from_array(f)
        } else if let Some(width) = c.ortho_width {
            Vec2::splat(dims.x / width)
        } else {
            ensure!(c.auto_bbox, "supply focal, ortho_width or auto_bbox");
            Vec2::ONE
        };
        if c.auto_bbox {
            ensure!(ortho, "auto_bbox requires orthographic camera");
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = -lo;
            for p in mesh.0.iter().flat_map(|t| t.pos) {
                let d = p - eye;
                let q = Vec2::new(d.dot(right), d.dot(down));
                lo = lo.min(q);
                hi = hi.max(q);
            }
            let mut a = dims;
            let mut b = Vec2::ZERO;
            for (x, y, p) in img.enumerate_pixels() {
                if p[3] > 0 {
                    let q = Vec2::new(x as f32, y as f32);
                    a = a.min(q);
                    b = b.max(q + 1.);
                }
            }
            ensure!(
                hi.is_finite()
                    && lo.is_finite()
                    && (hi - lo).min_element() > 0.
                    && (b - a).min_element() > 0.,
                "degenerate auto bounds"
            );
            scale = Vec2::splat(((b - a) / (hi - lo)).min_element());
            center = (a + b - (hi + lo) * scale) * 0.5;
        }
        ensure!(
            scale.is_finite()
                && scale.min_element() >= 1e-15
                && scale.max_element() < 1e18
                && center.is_finite()
                && center.abs().max_element() < 1e18,
            "invalid image extent or focal length"
        );
        let mut view = Self {
            img,
            depth: Vec::new(),
            eye,
            forward,
            right,
            down,
            scale,
            center,
            ortho,
        };
        view.raster_depth(mesh)?;
        Ok(view)
    }

    // Camera-space depth at source pixel centers. A texel ray alone
    // doesn't say which side of a silhouette its four filter taps see.
    fn raster_depth(&mut self, mesh: &Mesh) -> Result<()> {
        let w = self.img.width() as usize;
        let h = self.img.height() as usize;
        self.depth = vec![f32::INFINITY; w * h];
        for t in &mesh.0 {
            let points = t.pos.map(|p| {
                let d = p - self.eye;
                Vec3::new(d.dot(self.right), d.dot(self.down), d.dot(self.forward))
            });
            ensure!(
                points.iter().all(|p| p.is_finite()),
                "non-finite camera-space position"
            );
            // Clip straddling faces to the eye plane before perspective division.
            let mut poly = [Vec3::ZERO; 4];
            let mut len = 0;
            let near = 1e-10;
            for i in 0..3 {
                let (a, b) = (points[i], points[(i + 1) % 3]);
                if a.z >= near {
                    poly[len] = a;
                    len += 1;
                }
                if (a.z < near) != (b.z < near) {
                    let hit = a.lerp(b, (near - a.z) / (b.z - a.z));
                    poly[len] = Vec3::new(hit.x, hit.y, near);
                    len += 1;
                }
            }
            for k in 2..len {
                let tri = [poly[0], poly[k - 1], poly[k]];
                let screen = tri.map(|v| {
                    self.center + v.truncate() * self.scale / if self.ortho { 1. } else { v.z }
                });
                ensure!(
                    screen.iter().all(|v| v.is_finite()),
                    "invalid projected extent"
                );
                let depth =
                    Vec3::from_array(tri.map(|p| if self.ortho { p.z } else { p.z.recip() }));
                scan(screen, w, h, |x, y, b| {
                    let z = b.dot(depth);
                    let z = if self.ortho { z } else { z.recip() };
                    if z > 0. {
                        let at = &mut self.depth[y * w + x];
                        *at = at.min(z);
                    }
                });
            }
        }
        Ok(())
    }

    fn sample(&self, p: Vec3, face: &Face, id: usize, bvh: &Bvh) -> Vec4 {
        let normal = face.normal;
        let delta = p - self.eye;
        let z = delta.dot(self.forward);
        if !z.is_finite() || z <= 0. {
            return Vec4::ZERO;
        }
        let (dir, limit, denom) = if self.ortho {
            (-self.forward, z, 1.)
        } else {
            let length = delta.length();
            if !length.is_finite() || length == 0. {
                return Vec4::ZERO;
            }
            (-delta / length, length, z)
        };
        let cosine = normal.dot(dir);
        if !cosine.is_finite() || cosine <= 0. {
            return Vec4::ZERO;
        }
        let uv = self.center
            + Vec2::new(delta.dot(self.right), delta.dot(self.down)) * self.scale / denom;
        if !uv.is_finite() {
            return Vec4::ZERO;
        }
        let edge = uv
            .min(Vec2::new(self.img.width() as f32, self.img.height() as f32) - uv)
            .min_element();
        if edge <= 0. {
            return Vec4::ZERO;
        }
        // Bound interpolation/rounding error along the receiver normal.
        // A fixed world-space epsilon either leaks thin shells or self-hits.
        let [a, b, c] = face.pos.map(Vec3::abs);
        let bias = normal.abs().dot(a.max(b).max(c)) * 8. * f32::EPSILON;
        let origin = p + normal * bias;
        if bvh.blocked(origin, dir, limit, id) {
            return Vec4::ZERO;
        }
        let q = (uv - 0.5).max(Vec2::ZERO);
        let x = q.x as u32;
        let y = q.y as u32;
        let slopes = Vec2::new(self.right.dot(normal), self.down.dot(normal)) / self.scale;
        let forward = self.forward.dot(normal);
        let base = if self.ortho {
            forward
        } else {
            delta.dot(normal) / z
        };
        let fetch = |i: u32, j: u32| {
            let i = i.min(self.img.width() - 1);
            let j = j.min(self.img.height() - 1);
            let d = self.depth[(j * self.img.width() + i) as usize];
            if !d.is_finite() {
                return Vec4::ZERO;
            }
            // Compare with the receiver's tangent plane at this tap, not
            // with the center depth (incorrect on sloped surfaces).
            let shift = Vec2::new(i as f32 + 0.5 - uv.x, j as f32 + 0.5 - uv.y);
            let residual = (d - z) * base + shift.dot(slopes) * if self.ortho { 1. } else { d };
            let tolerance =
                32. * f32::EPSILON * z.max(d) + bias + 0.01 * denom / self.scale.min_element();
            if !residual.is_finite() || residual.abs() > tolerance {
                return Vec4::ZERO;
            }
            super::color::premul(&self.img.get_pixel(i, j).0)
        };
        let row = |j| fetch(x, j).lerp(fetch(x + 1, j), q.x.fract());
        let c = row(y).lerp(row(y + 1), q.y.fract());
        if c.w <= 0. {
            return Vec4::ZERO;
        }
        let weight = cosine.powi(4) * (edge / 12.).min(1.) * c.w;
        (c.truncate() / c.w).extend(weight)
    }
}

pub struct Projection {
    pub albedo: RgbaImage,
    pub coverage: GrayImage,
    pub coverage_pct: f64,
    pub seam_mae: Option<f64>,
}

const EMPTY: u32 = u32::MAX;

fn barycentric(t: &Face, p: Vec2) -> Vec3 {
    let [a, b, c] = t.uv;
    let inv = 1. / (b - a).perp_dot(c - a);
    let u = (p - a).perp_dot(c - a) * inv;
    let v = (b - a).perp_dot(p - a) * inv;
    Vec3::new(1. - u - v, u, v)
}

// Intersect scanlines with the three edges. Work scales with covered spans,
// not a triangle's bounding rectangle, even for a thin diagonal sliver.
fn scan(points: [Vec2; 3], width: usize, height: usize, mut visit: impl FnMut(usize, usize, Vec3)) {
    let [a, b, c] = points.map(|v| v.as_dvec2());
    let det = (b - a).perp_dot(c - a);
    if !det.is_finite() || det.abs() < 1e-14 {
        return;
    }
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    for y in (lo.y - 0.5).ceil() as usize..height.min((hi.y + 0.5).floor() as usize) {
        let row = y as f64 + 0.5;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for (p, q) in [(a, b), (b, c), (c, a)] {
            if p.y != q.y && row >= p.y.min(q.y) && row <= p.y.max(q.y) {
                let x = p.x + (row - p.y) * (q.x - p.x) / (q.y - p.y);
                left = left.min(x);
                right = right.max(x);
            }
        }
        let first = (left - 0.500001).ceil() as usize;
        let last = width.min((right + 0.500001).floor() as usize);
        for x in first..last {
            let d = glam::DVec2::new(x as f64 + 0.5, row) - a;
            let u = d.perp_dot(c - a) / det;
            let v = (b - a).perp_dot(d) / det;
            let bary = Vec3::new((1. - u - v) as f32, u as f32, v as f32);
            if bary.min_element() >= -1e-6 {
                visit(x, y, bary.max(Vec3::ZERO))
            }
        }
    }
}

fn raster(mesh: &Mesh, n: usize, mask: Option<&GrayImage>) -> Vec<u32> {
    let mut ids = vec![EMPTY; n * n];
    for (id, t) in mesh.0.iter().enumerate().filter(|(_, f)| f.selected) {
        let screen = t.uv.map(|uv| Vec2::new(uv.x, 1. - uv.y) * n as f32);
        scan(screen, n, n, |x, y, b| {
            if mask.is_none_or(|m| m.as_raw()[y * n + x] > 0)
                && b.dot(Vec3::from_array(t.weight)) > 0.
            {
                ids[y * n + x] = id as u32;
            }
        })
    }
    ids
}
fn uv(x: usize, y: usize, n: usize) -> Vec2 {
    Vec2::new(
        (x as f32 + 0.5) / n as f32,
        1. - (y as f32 + 0.5) / n as f32,
    )
}
fn neighbors(i: usize, n: usize) -> [usize; 4] {
    let x = i % n;
    [
        if x > 0 { i - 1 } else { i },
        if x + 1 < n { i + 1 } else { i },
        i.checked_sub(n).unwrap_or(i),
        if i + n < n * n { i + n } else { i },
    ]
}

// Each connected region gets its own pyramid. Neither a blurred weight nor
// extrapolated colour can cross a masked strip or an empty atlas gap.
fn islands<'a>(ids: &'a [u32], mesh: &'a Mesh, n: usize) -> impl Iterator<Item = Vec<usize>> + 'a {
    let mut seen = vec![false; ids.len()];
    (0..ids.len()).filter_map(move |i| {
        if seen[i] || ids[i] == EMPTY {
            return None;
        }
        seen[i] = true;
        let mut region = vec![i];
        let mut k = 0;
        while k < region.len() {
            for j in neighbors(region[k], n) {
                if !seen[j]
                    && ids[j] != EMPTY
                    && mesh.0[ids[i] as usize].chart == mesh.0[ids[j] as usize].chart
                {
                    region.push(j);
                    seen[j] = true
                }
            }
            k += 1;
        }
        Some(region)
    })
}
fn decode_mask(bytes: &[u8], expected: (u32, u32)) -> Result<GrayImage> {
    super::decode_luma(bytes, expected)
}

pub fn project(
    mesh: &Mesh,
    manifest: &Path,
    size: u32,
    mask: Option<&Path>,
    lighting: Option<Lighting>,
    gutter: u32,
) -> Result<Projection> {
    project_with(mesh, manifest, size, mask, lighting, gutter, &|p| {
        Ok(std::fs::read(p)?)
    })
}
pub fn project_with(
    mesh: &Mesh,
    manifest: &Path,
    size: u32,
    mask: Option<&Path>,
    lighting: Option<Lighting>,
    gutter: u32,
    read: &super::Reader<'_>,
) -> Result<Projection> {
    ensure!(
        (512..=4096).contains(&size) && gutter <= 16,
        "size must be 512..4096, gutter 0..16"
    );
    let mask = mask
        .map(|p| decode_mask(&read(p)?, (size, size)))
        .transpose()?;
    ensure!(
        mask.as_ref().is_none_or(|m| m.dimensions() == (size, size)),
        "UV mask must match target resolution"
    );
    let cameras: Vec<Camera> = serde_json::from_slice(&read(manifest)?)?;
    ensure!(!cameras.is_empty(), "empty view list");
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let mut remaining = 512 * 1024 * 1024;
    let views = cameras
        .into_iter()
        .map(|c| View::open(c, dir, mesh, lighting, read, &mut remaining))
        .collect::<Result<Vec<_>>>()?;
    bake_views(mesh, size, mask, gutter, views)
}

/// A calibrated image, in pixels (top left origin), or an orthographic photo.
pub struct Photo {
    pub image: RgbaImage,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub focal: Option<[f32; 2]>,
    pub center: Option<[f32; 2]>,
    pub ortho_width: Option<f32>,
}

pub fn project_pixels(
    mesh: &Mesh,
    photos: Vec<Photo>,
    size: u32,
    gutter: u32,
) -> Result<Projection> {
    ensure!(
        size > 0 && u64::from(size).pow(2) <= (isize::MAX as u64) / 16,
        "invalid atlas dimensions"
    );
    ensure!(!photos.is_empty(), "empty view list");
    let views = photos
        .into_iter()
        .map(|p| {
            View::from_pixels(
                Camera {
                    image: PathBuf::new(),
                    mask: None,
                    eye: p.eye,
                    target: p.target,
                    up: p.up,
                    focal: p.focal,
                    center: p.center,
                    ortho_width: p.ortho_width,
                    auto_bbox: false,
                },
                p.image,
                mesh,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    bake_views(mesh, size, None, gutter, views)
}

fn bake_views(
    mesh: &Mesh,
    size: u32,
    mask: Option<GrayImage>,
    gutter: u32,
    views: Vec<View>,
) -> Result<Projection> {
    let n = size as usize;
    let (ids, bvh) = rayon::join(
        || raster(mesh, n, mask.as_ref()),
        || Bvh::new(mesh.0.iter().map(|t| t.pos)),
    );
    let mut albedo = RgbaImage::new(size, size);
    let mut coverage = GrayImage::new(size, size);
    let mut observed = 0;
    let mut eligible = 0;
    for region in islands(&ids, mesh, n) {
        eligible += region.len();
        let (mut left, mut top, mut right, mut bottom) = (n, n, 0, 0);
        for &i in &region {
            left = left.min(i % n);
            right = right.max(i % n);
            top = top.min(i / n);
            bottom = bottom.max(i / n);
        }
        let w = right - left + 1;
        let h = bottom - top + 1;
        let index = |i: usize| (i / n - top) * w + (i % n - left);
        let sample = |i: usize, view: &View| {
            let id = ids[i] as usize;
            let t = &mesh.0[id];
            let b = barycentric(t, uv(i % n, i / n, n));
            let point = t.pos[0] * b.x + t.pos[1] * b.y + t.pos[2] * b.z;
            let mut v = view.sample(point, t, id, &bvh);
            v.w *= b.dot(Vec3::from_array(t.weight)).clamp(0., 1.)
                * mask.as_ref().map_or(1., |m| m.as_raw()[i] as f32 / 255.);
            v
        };
        let sparse = w * h > region.len() * 6;
        let pixels = if sparse {
            let mut blend = super::pyramid::SparseBlend::new(&region, n);
            for view in &views {
                blend.add(
                    region
                        .par_iter()
                        .with_min_len(256)
                        .map(|&i| sample(i, view))
                        .collect(),
                );
            }
            blend.finish()
        } else {
            let mut local = vec![usize::MAX; w * h];
            for &i in &region {
                local[index(i)] = i
            }
            let mut blend = Blend::new();
            for view in &views {
                blend.add(
                    w,
                    local
                        .par_iter()
                        .with_min_len(256)
                        .map(|&i| {
                            if i == usize::MAX {
                                Vec4::ZERO
                            } else {
                                sample(i, view)
                            }
                        })
                        .collect(),
                );
            }
            blend.finish()
        };
        if !pixels.iter().any(|v| v.w > 0.) {
            continue;
        }
        for (k, i) in region.into_iter().enumerate() {
            let v = pixels[if sparse { k } else { index(i) }];
            observed += usize::from(v.w > 0.);
            coverage.as_mut()[i] = if v.w > 0. {
                (v.w * 255.).round().max(1.) as u8
            } else {
                0
            };
            let [r, g, b] = super::color::encode(v.truncate());
            albedo.as_mut()[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }
    ensure!(
        observed > 0,
        "no visible selected texels; check UVs, winding, masks and camera"
    );
    let seam_mae = reconcile_seams(mesh, &mut albedo, &ids);
    // Transparent gutter pixels carry RGB only: alpha remains a strict selection.
    let mut filled = albedo.pixels().map(|p| p[3] != 0).collect::<Vec<_>>();
    let mut frontier: Vec<_> = (0..n * n)
        .filter(|&i| filled[i] && neighbors(i, n).iter().any(|&j| !filled[j]))
        .collect();
    for _ in 0..gutter {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for i in frontier {
            for j in neighbors(i, n) {
                if !filled[j] && ids[j] == EMPTY {
                    filled[j] = true;
                    albedo.as_mut().copy_within(i * 4..i * 4 + 3, j * 4);
                    next.push(j);
                }
            }
        }
        frontier = next;
    }
    Ok(Projection {
        albedo,
        coverage,
        coverage_pct: 100. * observed as f64 / eligible as f64,
        seam_mae,
    })
}

// Compare paired split edges in object space, not arbitrary atlas boundaries.
fn reconcile_seams(mesh: &Mesh, image: &mut RgbaImage, ids: &[u32]) -> Option<f64> {
    let mut edges = std::collections::HashMap::new();
    let mut pairs = Vec::new();
    let canonical = |v: f32| if v == 0. { 0 } else { v.to_bits() };
    let n = image.width() as f32;
    let offset = |p: [Vec2; 2], opposite: Vec2, f: f32, depth: f32| {
        let edge = p[1] - p[0];
        let normal = edge.perp().normalize_or_zero() * edge.perp_dot(opposite - p[0]).signum();
        let q = p[0].lerp(p[1], f) * n + normal * depth;
        (q.x.clamp(0., n - 1.) as usize) + (n - q.y).clamp(0., n - 1.) as usize * n as usize
    };
    for (id, t) in mesh.0.iter().enumerate().filter(|(_, t)| t.selected) {
        for i in 0..3 {
            let j = (i + 1) % 3;
            let mut key = [t.pos[i], t.pos[j]].map(|v| v.to_array().map(canonical));
            let mut pair = [t.uv[i], t.uv[j]];
            if key[0] > key[1] {
                key.swap(0, 1);
                pair.swap(0, 1)
            }
            let q = t.uv[(i + 2) % 3];
            let Some((other, third, partner)) = edges.insert(key, (pair, q, id)) else {
                continue;
            };
            if other == pair {
                continue;
            }
            // Only reconcile adjacent, smooth surfaces. Do not overwrite
            // unrelated atlas neighbours, masked-out areas or hard corners.
            let steps = (pair[0].distance(pair[1]).max(other[0].distance(other[1])) * n)
                .ceil()
                .clamp(1., n) as usize;
            let smooth = t.normal.dot(mesh.0[partner].normal) > 0.9;
            // A texel just inside a short edge may belong to the next
            // triangle of the same fan, especially near a triangulated corner.
            let belongs = |pixel: usize, face: usize, edge: [Vec2; 2]| {
                let owner = ids[pixel];
                if owner == face as u32 {
                    return true;
                }
                if owner == EMPTY {
                    return false;
                }
                let adjacent = &mesh.0[owner as usize];
                adjacent.normal.dot(mesh.0[face].normal) > 0.9
                    && (0..3).any(|k| {
                        let xyz = adjacent.pos[k].to_array().map(canonical);
                        (0..2).any(|j| xyz == key[j] && adjacent.uv[k] == edge[j])
                    })
            };
            for k in 0..steps {
                let f = (k as f32 + 0.5) / steps as f32;
                for depth in 0..3 {
                    let a = offset(pair, q, f, depth as f32 + 0.5);
                    let b = offset(other, third, f, depth as f32 + 0.5);
                    if !belongs(a, id, pair) || !belongs(b, partner, other) {
                        continue;
                    }
                    let data = image.as_mut().as_chunks_mut::<4>().0;
                    if data[a][3] == 0 || data[b][3] == 0 {
                        continue;
                    }
                    let mix = if smooth {
                        [0.48, 0.27, 0.10][depth]
                    } else {
                        0.
                    };
                    let left = super::color::rgb(&data[a]);
                    let right = super::color::rgb(&data[b]);
                    data[a][..3].copy_from_slice(&super::color::encode(left.lerp(right, mix)));
                    data[b][..3].copy_from_slice(&super::color::encode(right.lerp(left, mix)));
                    if depth == 0 {
                        pairs.push((a, b))
                    }
                }
            }
        }
    }
    if pairs.is_empty() {
        return None;
    }
    let pixels = image.as_raw().as_chunks::<4>().0;
    let sum: u64 = pairs
        .iter()
        .map(|&(a, b)| {
            (0..3)
                .map(|i| pixels[a][i].abs_diff(pixels[b][i]) as u64)
                .sum::<u64>()
        })
        .sum();
    Some(sum as f64 / (pairs.len() * 3) as f64)
}

#[test]
fn collinear_uvs_only_occlude() {
    let data = serde_json::json!({
        "positions":[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]],
        "uvs":[[0,0],[1,0],[0,1],[0,0],[0.1,0.1],[1,1]],
        "triangles":[[0,1,2],[3,4,5]]
    });
    let mesh = Mesh::load_with(Path::new("panel.json"), None, &|_| {
        Ok(data.to_string().into_bytes())
    })
    .unwrap();
    let bvh = Bvh::new(mesh.0.iter().map(|face| face.pos));
    assert!(bvh.blocked(Vec3::new(0.25, 0.25, 0.), Vec3::Z, 2., 0));
    let ids = raster(&mesh, 512, None);
    assert!(ids.contains(&0));
    for (i, &id) in ids.iter().enumerate().filter(|(_, id)| **id != EMPTY) {
        assert_eq!(id, 0);
        assert!(barycentric(&mesh.0[id as usize], uv(i % 512, i / 512, 512)).is_finite());
    }
    assert!(!mesh.0[1].selected);
}
