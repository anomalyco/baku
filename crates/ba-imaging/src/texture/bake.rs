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
    ) -> Result<Self> {
        let path = dir.join(c.image);
        let mut img = super::decode(&read(&path)?).with_context(|| path.display().to_string())?;
        let dims = Vec2::new(img.width() as f32, img.height() as f32);
        if let Some(mask) = c.mask {
            let mask = image::load_from_memory(&read(&dir.join(mask))?)?.into_luma8();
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
        let eye = Vec3::from_array(c.eye);
        let forward = (Vec3::from_array(c.target) - eye).normalize_or_zero();
        let right = forward.cross(Vec3::from_array(c.up)).normalize_or_zero();
        let down = forward.cross(right);
        let mut center = c.center.map(Vec2::from_array).unwrap_or(dims * 0.5);
        let ortho = c.focal.is_none();
        ensure!(
            right != Vec3::ZERO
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
            scale = Vec2::splat(((b - a) / (hi - lo)).min_element());
            center = (a + b - (hi + lo) * scale) * 0.5;
        }
        ensure!(
            scale.is_finite() && scale.min_element() > 0. && center.is_finite(),
            "invalid image extent or focal length"
        );
        Ok(Self {
            img,
            eye,
            forward,
            right,
            down,
            scale,
            center,
            ortho,
        })
    }

    fn sample(&self, p: Vec3, normal: Vec3, id: usize, bvh: &Bvh) -> Vec4 {
        let delta = p - self.eye;
        let z = delta.dot(self.forward);
        if z <= 0. {
            return Vec4::ZERO;
        }
        let (dir, limit, denom) = if self.ortho {
            (-self.forward, z, 1.)
        } else {
            let length = delta.length();
            (-delta / length, length, z)
        };
        let cosine = normal.dot(dir);
        if cosine <= 0. {
            return Vec4::ZERO;
        }
        let uv = self.center
            + Vec2::new(delta.dot(self.right), delta.dot(self.down)) * self.scale / denom;
        let edge = uv
            .min(Vec2::new(self.img.width() as f32, self.img.height() as f32) - uv)
            .min_element();
        if edge <= 0. || bvh.blocked(p, dir, limit, id) {
            return Vec4::ZERO;
        }
        let q = (uv - 0.5).max(Vec2::ZERO);
        let x = q.x as u32;
        let y = q.y as u32;
        let fetch = |i: u32, j: u32| {
            let rgba = Vec4::from_array(
                self.img
                    .get_pixel(i.min(self.img.width() - 1), j.min(self.img.height() - 1))
                    .0
                    .map(f32::from),
            ) / 255.;
            let c = rgba.truncate();
            (c * c * rgba.w).extend(rgba.w)
        };
        let row = |j| fetch(x, j).lerp(fetch(x + 1, j), q.x.fract());
        let color = row(y).lerp(row(y + 1), q.y.fract());
        let weight = cosine.powi(4) * (edge / 12.).min(1.) * color.w;
        (color.truncate() / color.w.max(1e-8)).extend(weight)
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

fn raster(mesh: &Mesh, n: usize, mask: Option<&GrayImage>) -> Vec<u32> {
    let mut ids = vec![EMPTY; n * n];
    for (id, t) in mesh.0.iter().enumerate().filter(|(_, f)| f.selected) {
        let [a, b, c] = t.uv.map(|uv| Vec2::new(uv.x, 1. - uv.y) * n as f32);
        if (b - a).perp_dot(c - a).abs() < 1e-10 {
            continue;
        }
        let lo = a.min(b).min(c).max(Vec2::ZERO);
        let hi = a.max(b).max(c).min(Vec2::splat(n as f32)).ceil();
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                if mask.is_some_and(|m| m.get_pixel(x as u32, y as u32)[0] == 0) {
                    continue;
                }
                let b = barycentric(t, uv(x, y, n));
                if b.min_element() >= -1e-5 && b.dot(Vec3::from_array(t.weight)) > 0. {
                    ids[y * n + x] = id as u32;
                }
            }
        }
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
fn islands(ids: &[u32], n: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; ids.len()];
    let mut result = Vec::new();
    for i in 0..ids.len() {
        if seen[i] || ids[i] == EMPTY {
            continue;
        }
        seen[i] = true;
        let mut region = vec![i];
        let mut k = 0;
        while k < region.len() {
            for j in neighbors(region[k], n) {
                if !seen[j] && ids[j] != EMPTY {
                    region.push(j);
                    seen[j] = true
                }
            }
            k += 1;
        }
        result.push(region);
    }
    result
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
    let n = size as usize;
    let mask = mask
        .map(|p| -> Result<_> { Ok(image::load_from_memory(&read(p)?)?.into_luma8()) })
        .transpose()?;
    ensure!(
        mask.as_ref().is_none_or(|m| m.dimensions() == (size, size)),
        "UV mask must match target resolution"
    );
    let cameras: Vec<Camera> = serde_json::from_slice(&read(manifest)?)?;
    ensure!(!cameras.is_empty(), "empty view list");
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let views = cameras
        .into_iter()
        .map(|c| View::open(c, dir, mesh, lighting, read))
        .collect::<Result<Vec<_>>>()?;
    let (ids, bvh) = rayon::join(
        || raster(mesh, n, mask.as_ref()),
        || Bvh::new(mesh.0.iter().map(|t| t.pos)),
    );
    let mut albedo = RgbaImage::new(size, size);
    let mut coverage = GrayImage::new(size, size);
    let mut observed = 0;
    let mut eligible = 0;
    for region in islands(&ids, n) {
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
        let mut local = vec![EMPTY; w * h];
        let index = |i: usize| (i / n - top) * w + (i % n - left);
        for &i in &region {
            local[index(i)] = ids[i]
        }
        let mut blend = Blend::new();
        for view in &views {
            let samples = local
                .par_iter()
                .enumerate()
                .map(|(k, &id)| {
                    if id == EMPTY {
                        return Vec4::ZERO;
                    }
                    let x = k % w + left;
                    let y = k / w + top;
                    let t = &mesh.0[id as usize];
                    let b = barycentric(t, uv(x, y, n));
                    let point = t.pos[0] * b.x + t.pos[1] * b.y + t.pos[2] * b.z;
                    let mut v = view.sample(point, t.normal, id as usize, &bvh);
                    v.w *= b.dot(Vec3::from_array(t.weight))
                        * mask
                            .as_ref()
                            .map_or(1., |m| m.as_raw()[y * n + x] as f32 / 255.);
                    v
                })
                .collect();
            blend.add(w, samples);
        }
        let pixels = blend.finish();
        if !pixels.iter().any(|v| v.w > 0.) {
            continue;
        }
        for i in region {
            let v = pixels[index(i)];
            observed += usize::from(v.w > 0.);
            coverage.as_mut()[i] = if v.w > 0. {
                (v.w * 255.).round().max(1.) as u8
            } else {
                0
            };
            albedo.as_mut()[i * 4..i * 4 + 4].copy_from_slice(
                &v.truncate()
                    .extend(1.)
                    .to_array()
                    .map(|c| (c.max(0.).sqrt() * 255.).round() as u8),
            );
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
    let mut sum = 0.;
    let mut count = 0;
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
            let mut key = [t.pos[i], t.pos[j]].map(|v| v.to_array().map(f32::to_bits));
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
                        let xyz = adjacent.pos[k].to_array().map(f32::to_bits);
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
                    for channel in 0..3 {
                        let delta = data[b][channel] as f32 - data[a][channel] as f32;
                        data[a][channel] = (data[a][channel] as f32 + delta * mix).round() as u8;
                        data[b][channel] = (data[b][channel] as f32 - delta * mix).round() as u8;
                        if depth == 0 {
                            sum += data[a][channel].abs_diff(data[b][channel]) as f64;
                            count += 1;
                        }
                    }
                }
            }
        }
    }
    (count > 0).then(|| sum / count as f64)
}
