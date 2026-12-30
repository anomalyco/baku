//! Renderable geometry for airborne snow.

use std::sync::OnceLock;

use glam::{Quat, Vec3};

use crate::{AirKind, AirborneSnow, SnowError, SnowResult};

const VARIANTS: usize = 12;
const LODS: usize = 3;
const KINDS: usize = 5;
const MIN_PIXEL_RADIUS: f32 = 0.55;
const LOD_FINE_PX: f32 = 10.0;
const LOD_MEDIUM_PX: f32 = 2.2;
const THINNESS: [f32; KINDS] = [0.9, 0.7, 0.15, 0.8, 0.4];

/// One frame's airborne snow baked into a single indexed triangle mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AirMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub velocities: Vec<[f32; 3]>,
    /// Per vertex: kind/4, random 0..1, age fade, thinness.
    pub shade: Vec<[f32; 4]>,
}

/// Volumetric powder cloud on a regular grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Mist {
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub cell: f32,
    /// kg/m3.
    pub density: Vec<f32>,
    pub velocity: Vec<[f32; 3]>,
}

#[derive(Clone, Default)]
struct Template {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    idx: Vec<u32>,
}

type KindTemplates = [[Template; LODS]; VARIANTS];
type AllTemplates = [KindTemplates; KINDS];

static TEMPLATES: OnceLock<AllTemplates> = OnceLock::new();

fn templates() -> &'static AllTemplates {
    TEMPLATES.get_or_init(|| {
        std::array::from_fn(|kind| {
            std::array::from_fn(|variant| {
                std::array::from_fn(|lod| build_template(kind, variant, lod))
            })
        })
    })
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn int(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

// Clods use the irregular powder template, with their own spin, radius
// and velocities. Only fine spray participates in the mist density grid.
fn template_kind(kind: u32) -> usize {
    if kind == AirKind::Fragment as u32 {
        AirKind::Powder as usize
    } else {
        kind as usize
    }
}

fn variant_seed(kind: usize, variant: usize, lod: usize) -> u64 {
    let mut x =
        0xD1B5_4A32_D192_ED03u64 ^ ((kind as u64) << 40) ^ ((variant as u64) << 16) ^ (lod as u64);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn random_quat(rng: &mut Rng) -> Quat {
    let u1 = rng.unit();
    let u2 = rng.unit();
    let u3 = rng.unit();
    let (r1, r2) = ((1.0 - u1).sqrt(), u1.sqrt());
    let (t1, t2) = (std::f32::consts::TAU * u2, std::f32::consts::TAU * u3);
    Quat::from_xyzw(r1 * t1.sin(), r1 * t1.cos(), r2 * t2.sin(), r2 * t2.cos()).normalize()
}

struct Builder {
    pos: Vec<[f32; 3]>,
    idx: Vec<u32>,
}

impl Builder {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            idx: Vec::new(),
        }
    }

    fn vertex(&mut self, p: [f32; 3]) -> u32 {
        let id = self.pos.len() as u32;
        self.pos.push(p);
        id
    }

    fn tri(&mut self, a: u32, b: u32, c: u32, inside: [f32; 3]) {
        let pa = Vec3::from(self.pos[a as usize]);
        let pb = Vec3::from(self.pos[b as usize]);
        let pc = Vec3::from(self.pos[c as usize]);
        let n = (pb - pa).cross(pc - pa);
        let center = (pa + pb + pc) / 3.0;
        if n.dot(center - Vec3::from(inside)) < 0.0 {
            self.idx.extend_from_slice(&[a, c, b]);
        } else {
            self.idx.extend_from_slice(&[a, b, c]);
        }
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32, inside: [f32; 3]) {
        self.tri(a, b, c, inside);
        self.tri(a, c, d, inside);
    }

    fn beam(&mut self, start: [f32; 2], dir: [f32; 2], length: f32, w0: f32, w1: f32, t: f32) {
        let d = Vec3::new(dir[0], dir[1], 0.0);
        let side = Vec3::new(-dir[1], dir[0], 0.0);
        let root = Vec3::new(start[0], start[1], 0.0);
        let tip = root + d * length;
        let up = Vec3::new(0.0, 0.0, t);
        let pts = [
            root + side * w0 + up,
            root - side * w0 + up,
            tip - side * w1 + up,
            tip + side * w1 + up,
            root + side * w0 - up,
            root - side * w0 - up,
            tip - side * w1 - up,
            tip + side * w1 - up,
        ];
        let inside = (pts.iter().copied().sum::<Vec3>() / 8.0).to_array();
        let ids: [u32; 8] = std::array::from_fn(|i| self.vertex(pts[i].to_array()));
        self.quad(ids[0], ids[1], ids[2], ids[3], inside);
        self.quad(ids[4], ids[5], ids[6], ids[7], inside);
        self.quad(ids[0], ids[3], ids[7], ids[4], inside);
        self.quad(ids[1], ids[5], ids[6], ids[2], inside);
        self.quad(ids[0], ids[4], ids[5], ids[1], inside);
        self.quad(ids[3], ids[2], ids[6], ids[7], inside);
    }

    fn finish(self) -> Template {
        let max_r = self
            .pos
            .iter()
            .map(|p| Vec3::from(*p).length())
            .fold(0.0f32, f32::max);
        let inv = 1.0 / max_r;
        let pos: Vec<[f32; 3]> = self
            .pos
            .iter()
            .map(|p| (Vec3::from(*p) * inv).to_array())
            .collect();
        let mut nrm = vec![Vec3::ZERO; pos.len()];
        for &[a, b, c] in self.idx.as_chunks::<3>().0 {
            let a = a as usize;
            let b = b as usize;
            let c = c as usize;
            let n = (Vec3::from(pos[b]) - Vec3::from(pos[a]))
                .cross(Vec3::from(pos[c]) - Vec3::from(pos[a]));
            nrm[a] += n;
            nrm[b] += n;
            nrm[c] += n;
        }
        let nrm = nrm
            .into_iter()
            .map(|n| {
                let l = n.length();
                debug_assert!(l > 0.0);
                if l > 0.0 {
                    (n / l).to_array()
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        Template {
            pos,
            nrm,
            idx: self.idx,
        }
    }
}

fn ring(b: &mut Builder, n: usize, radius: f32, z: f32, phase: f32) -> Vec<u32> {
    (0..n)
        .map(|k| {
            let angle = phase + std::f32::consts::TAU * k as f32 / n as f32;
            b.vertex([radius * angle.cos(), radius * angle.sin(), z])
        })
        .collect()
}

fn band(b: &mut Builder, lower: &[u32], upper: &[u32], inside: [f32; 3]) {
    let n = lower.len();
    for k in 0..n {
        let k1 = (k + 1) % n;
        b.quad(lower[k], lower[k1], upper[k1], upper[k], inside);
    }
}

fn cap(b: &mut Builder, rim: &[u32], center: [f32; 3], inside: [f32; 3]) {
    let c = b.vertex(center);
    let n = rim.len();
    for k in 0..n {
        b.tri(c, rim[k], rim[(k + 1) % n], inside);
    }
}

const DEND_RIM_T: f32 = 0.010;
const DEND_RIDGE_T: f32 = 0.015;
const DEND_ARM_T: f32 = 0.013;

fn central_hex(b: &mut Builder, radius: f32, phase: f32) {
    let top = ring(b, 6, radius, DEND_RIM_T, phase);
    let bottom = ring(b, 6, radius, -DEND_RIM_T, phase);
    let inside = [0.0, 0.0, 0.0];
    band(b, &bottom, &top, inside);
    cap(b, &top, [0.0, 0.0, DEND_RIDGE_T], inside);
    cap(b, &bottom, [0.0, 0.0, -DEND_RIDGE_T], inside);
}

fn dendrite_template(lod: usize, rng: &mut Rng) -> Builder {
    let mut b = Builder::new();
    let phase = rng.range(0.0, std::f32::consts::TAU);
    match lod {
        0 => {
            central_hex(&mut b, 0.16, phase);
            let pairs = 2 + rng.int(3);
            let mut branches = Vec::new();
            for j in 0..pairs {
                let frac = j as f32 / pairs as f32;
                let start = 0.36 + 0.42 * frac + rng.range(-0.02, 0.02);
                let length = (0.34 - 0.05 * j as f32 + rng.range(-0.02, 0.02)).max(0.12);
                branches.push((start, length));
            }
            for k in 0..6 {
                let arm = phase + k as f32 * std::f32::consts::FRAC_PI_3;
                let dir = [arm.cos(), arm.sin()];
                b.beam(
                    [dir[0] * 0.10, dir[1] * 0.10],
                    dir,
                    0.90,
                    0.055,
                    0.012,
                    DEND_ARM_T,
                );
                for &(start, length) in &branches {
                    let root = [dir[0] * start, dir[1] * start];
                    for sign in [-1.0f32, 1.0] {
                        let angle = arm + sign * std::f32::consts::FRAC_PI_3;
                        b.beam(
                            root,
                            [angle.cos(), angle.sin()],
                            length,
                            0.032,
                            0.009,
                            DEND_ARM_T,
                        );
                    }
                }
            }
        }
        1 => {
            central_hex(&mut b, 0.16, phase);
            for k in 0..6 {
                let arm = phase + k as f32 * std::f32::consts::FRAC_PI_3;
                let dir = [arm.cos(), arm.sin()];
                b.beam(
                    [dir[0] * 0.10, dir[1] * 0.10],
                    dir,
                    0.90,
                    0.055,
                    0.012,
                    DEND_ARM_T,
                );
            }
        }
        _ => {
            let rim = ring(&mut b, 6, 1.0, 0.0, phase);
            let inside = [0.0, 0.0, 0.0];
            cap(&mut b, &rim, [0.0, 0.0, DEND_RIDGE_T], inside);
            cap(&mut b, &rim, [0.0, 0.0, -DEND_RIDGE_T], inside);
        }
    }
    b
}

fn plate_template(lod: usize, rng: &mut Rng) -> Builder {
    let mut b = Builder::new();
    let phase = rng.range(0.0, std::f32::consts::TAU);
    let inside = [0.0, 0.0, 0.0];
    match lod {
        0 => {
            let rings = [
                ring(&mut b, 6, 0.40, -0.40, phase),
                ring(&mut b, 6, 0.78, -0.30, phase),
                ring(&mut b, 6, 1.00, -0.15, phase),
                ring(&mut b, 6, 1.04, 0.00, phase),
                ring(&mut b, 6, 1.00, 0.15, phase),
                ring(&mut b, 6, 0.78, 0.30, phase),
            ];
            for w in rings.windows(2) {
                band(&mut b, &w[0], &w[1], inside);
            }
            cap(&mut b, &rings[0], [0.0, 0.0, -0.43], inside);
            cap(&mut b, &rings[5], [0.0, 0.0, 0.43], inside);
        }
        1 => {
            let lo = ring(&mut b, 6, 0.80, -0.28, phase);
            let hi = ring(&mut b, 6, 0.80, 0.28, phase);
            band(&mut b, &lo, &hi, inside);
            cap(&mut b, &lo, [0.0, 0.0, -0.36], inside);
            cap(&mut b, &hi, [0.0, 0.0, 0.36], inside);
        }
        _ => {
            let rim = ring(&mut b, 6, 1.0, 0.0, phase);
            cap(&mut b, &rim, [0.0, 0.0, 0.20], inside);
            cap(&mut b, &rim, [0.0, 0.0, -0.20], inside);
        }
    }
    b
}

fn icosahedron() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let phi = (1.0 + 5.0f32.sqrt()) / 2.0;
    let raw = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let verts = raw.iter().map(|v| Vec3::from(*v).normalize()).collect();
    let faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (verts, faces)
}

fn subdivide(verts: &mut Vec<Vec3>, faces: Vec<[u32; 3]>) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(faces.len() * 4);
    let mut mids: Vec<(u32, u32, u32)> = Vec::new();
    let mid = |a: u32, b: u32, verts: &mut Vec<Vec3>, mids: &mut Vec<(u32, u32, u32)>| {
        let key = (a.min(b), a.max(b));
        if let Some(&(_, _, id)) = mids.iter().find(|&&(lo, hi, _)| (lo, hi) == key) {
            return id;
        }
        let p = (verts[a as usize] + verts[b as usize]).normalize();
        let id = verts.len() as u32;
        verts.push(p);
        mids.push((key.0, key.1, id));
        id
    };
    for f in faces {
        let ab = mid(f[0], f[1], verts, &mut mids);
        let bc = mid(f[1], f[2], verts, &mut mids);
        let ca = mid(f[2], f[0], verts, &mut mids);
        out.extend_from_slice(&[[f[0], ab, ca], [f[1], bc, ab], [f[2], ca, bc], [ab, bc, ca]]);
    }
    out
}

fn spherical_template(lod: usize, rng: &mut Rng, lump_lo: f32) -> Builder {
    let mut b = Builder::new();
    let (verts, faces) = match lod {
        0 => {
            let (mut verts, faces) = icosahedron();
            let faces = subdivide(&mut verts, faces);
            (verts, faces)
        }
        1 => icosahedron(),
        _ => {
            let verts = vec![
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Y,
                Vec3::NEG_Y,
                Vec3::Z,
                Vec3::NEG_Z,
            ];
            let mut faces = Vec::with_capacity(8);
            for xi in [0u32, 1] {
                for yi in [2u32, 3] {
                    for zi in [4u32, 5] {
                        faces.push([xi, yi, zi]);
                    }
                }
            }
            (verts, faces)
        }
    };
    let ids: Vec<u32> = verts
        .iter()
        .map(|v| {
            let s = rng.range(lump_lo, 1.0);
            b.vertex((*v * s).to_array())
        })
        .collect();
    for f in faces {
        b.tri(
            ids[f[0] as usize],
            ids[f[1] as usize],
            ids[f[2] as usize],
            [0.0; 3],
        );
    }
    b
}

fn powder_template(lod: usize, rng: &mut Rng) -> Builder {
    match lod {
        0 => spherical_template(0, rng, 0.72),
        1 => spherical_template(1, rng, 0.78),
        _ => {
            let mut b = Builder::new();
            let raw = [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ];
            let ids: Vec<u32> = raw
                .iter()
                .map(|v| {
                    let p = Vec3::from(*v).normalize();
                    let s = rng.range(0.85, 1.0);
                    b.vertex((p * s).to_array())
                })
                .collect();
            for f in [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
                b.tri(ids[f[0]], ids[f[1]], ids[f[2]], [0.0; 3]);
            }
            b
        }
    }
}

fn aggregate_template(lod: usize, rng: &mut Rng) -> Builder {
    let count = 3 + rng.int(5) as usize;
    let mut b = Builder::new();
    for _ in 0..count {
        let mut sub_rng = Rng::new(rng.next_u64());
        let sub = match lod {
            0 => {
                if rng.unit() < 0.65 {
                    dendrite_template(0, &mut sub_rng)
                } else {
                    plate_template(0, &mut sub_rng)
                }
            }
            1 => {
                if rng.unit() < 0.3 {
                    dendrite_template(1, &mut sub_rng)
                } else {
                    plate_template(1, &mut sub_rng)
                }
            }
            _ => powder_template(2, &mut sub_rng),
        };
        let scale = rng.range(0.45, 0.62);
        let q = random_quat(rng);
        let z = rng.range(-1.0, 1.0);
        let a = rng.range(0.0, std::f32::consts::TAU);
        let radial = (1.0 - z * z).max(0.0).sqrt();
        let offset = Vec3::new(radial * a.cos(), radial * a.sin(), z) * rng.range(0.0, 0.32);
        let base = b.pos.len() as u32;
        for p in &sub.pos {
            b.pos
                .push((q * (Vec3::from(*p) * scale) + offset).to_array());
        }
        b.idx.extend(sub.idx.iter().map(|i| i + base));
    }
    b
}

fn build_template(kind: usize, variant: usize, lod: usize) -> Template {
    let mut rng = Rng::new(variant_seed(kind, variant, lod));
    let builder = match kind {
        0 => dendrite_template(lod, &mut rng),
        1 => plate_template(lod, &mut rng),
        2 => spherical_template(lod, &mut rng, 0.80),
        3 => aggregate_template(lod, &mut rng),
        _ => powder_template(lod, &mut rng),
    };
    builder.finish()
}

fn mix_flake(id: u32, seed: u32) -> u32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(id.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

fn invalid(message: &'static str) -> SnowError {
    SnowError::InvalidGeometry(message.into())
}

fn geometry_overflow(kind: &'static str, needed: u64) -> SnowError {
    SnowError::Overflow {
        kind,
        needed,
        capacity: u32::MAX.into(),
    }
}

fn check_finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

struct PrepOut<'a> {
    lods: &'a mut [u8],
    variants: &'a mut [u8],
    scales: &'a mut [f32],
    randoms: &'a mut [f32],
    rotations: &'a mut [Quat],
    vcounts: &'a mut [u32],
    icounts: &'a mut [u32],
}

fn prepare_chunk(
    records: &[AirborneSnow],
    eye: Option<[f32; 3]>,
    pixel_angle: f32,
    templates: &'static AllTemplates,
    out: PrepOut<'_>,
) -> SnowResult<()> {
    for (index, record) in records.iter().enumerate() {
        let kind = template_kind(record.kind);
        if kind >= KINDS {
            return Err(invalid("unknown airborne snow kind"));
        }
        if !check_finite3(record.position)
            || !check_finite3(record.velocity)
            || !record.radius.is_finite()
            || record.radius <= 0.0
            || !record.age.is_finite()
        {
            return Err(invalid(
                "airborne snow record is not finite or has no radius",
            ));
        }
        if !record.rotation.iter().all(|x| x.is_finite()) {
            return Err(invalid("airborne snow rotation is not finite"));
        }
        let quat_len = record.rotation.iter().map(|x| x * x).sum::<f32>();
        if quat_len <= 1e-12 {
            return Err(invalid("airborne snow rotation is zero"));
        }
        let rotation = Quat::from_xyzw(
            record.rotation[0],
            record.rotation[1],
            record.rotation[2],
            record.rotation[3],
        )
        .normalize();

        let hash = mix_flake(record.id, record.seed);
        let variant = (hash % VARIANTS as u32) as usize;
        let random = ((hash >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0;

        // The collision envelope includes pore air. Filling that envelope
        // with opaque geometry makes the smallest lifted clods look like a
        // solid white curtain. Use their ice-equivalent core for shading and
        // LOD, keeping the porous radius for drag and collisions.
        let radius = if record.kind == AirKind::Fragment as u32 {
            if !record.mass.is_finite() || record.mass <= 0.0 {
                return Err(invalid("snow fragment needs positive finite mass"));
            }
            let volume = record.mass / crate::config::ICE_DENSITY;
            record
                .radius
                .min((volume * 0.75 / std::f32::consts::PI).cbrt())
        } else {
            record.radius
        };
        let (lod, rendered_radius) = match eye {
            Some(e) => {
                let distance = Vec3::from(record.position).distance(Vec3::from(e));
                let projected = if distance > 0.0 {
                    radius / (distance * pixel_angle)
                } else {
                    f32::INFINITY
                };
                let visible = projected.max(MIN_PIXEL_RADIUS);
                let lod = if visible >= LOD_FINE_PX {
                    0
                } else if visible >= LOD_MEDIUM_PX {
                    1
                } else {
                    2
                };
                let grown = (MIN_PIXEL_RADIUS * distance * pixel_angle).max(radius);
                (lod, grown)
            }
            None => (0, radius),
        };

        let template = &templates[kind][variant][lod];
        out.lods[index] = lod as u8;
        out.variants[index] = variant as u8;
        out.scales[index] = rendered_radius;
        out.randoms[index] = random;
        out.rotations[index] = rotation;
        out.vcounts[index] = u32::try_from(template.pos.len())
            .map_err(|_| geometry_overflow("air mesh vertices", u64::MAX))?;
        out.icounts[index] = u32::try_from(template.idx.len())
            .map_err(|_| geometry_overflow("air mesh indices", u64::MAX))?;
    }
    Ok(())
}

/// Bakes airborne records into one renderable triangle mesh.
pub fn mesh(air: &[AirborneSnow], eye: Option<[f32; 3]>, pixel_angle: f32) -> SnowResult<AirMesh> {
    if !pixel_angle.is_finite() || pixel_angle <= 0.0 {
        return Err(invalid("pixel angle must be positive and finite"));
    }
    if let Some(e) = eye
        && !check_finite3(e)
    {
        return Err(invalid("camera eye is not finite"));
    }
    let count = air.len();
    if count == 0 {
        return Ok(AirMesh::default());
    }

    let available = std::thread::available_parallelism().map_or(4, usize::from);
    let workers = available.min(count.div_ceil(1024)).max(1);
    let chunk = count.div_ceil(workers);
    let templates = templates();

    let mut lods = vec![0u8; count];
    let mut variants = vec![0u8; count];
    let mut scales = vec![0.0f32; count];
    let mut randoms = vec![0.0f32; count];
    let mut rotations = vec![Quat::IDENTITY; count];
    let mut vcounts = vec![0u32; count];
    let mut icounts = vec![0u32; count];

    let mut lod_rest = lods.as_mut_slice();
    let mut var_rest = variants.as_mut_slice();
    let mut scale_rest = scales.as_mut_slice();
    let mut random_rest = randoms.as_mut_slice();
    let mut rotation_rest = rotations.as_mut_slice();
    let mut vcount_rest = vcounts.as_mut_slice();
    let mut icount_rest = icounts.as_mut_slice();
    std::thread::scope(|scope| -> SnowResult<()> {
        let mut handles = Vec::with_capacity(workers);
        let mut start = 0;
        while start < count {
            let end = (start + chunk).min(count);
            let n = end - start;
            let (lod_chunk, tail) = lod_rest.split_at_mut(n);
            lod_rest = tail;
            let (var_chunk, tail) = var_rest.split_at_mut(n);
            var_rest = tail;
            let (scale_chunk, tail) = scale_rest.split_at_mut(n);
            scale_rest = tail;
            let (random_chunk, tail) = random_rest.split_at_mut(n);
            random_rest = tail;
            let (rotation_chunk, tail) = rotation_rest.split_at_mut(n);
            rotation_rest = tail;
            let (vcount_chunk, tail) = vcount_rest.split_at_mut(n);
            vcount_rest = tail;
            let (icount_chunk, tail) = icount_rest.split_at_mut(n);
            icount_rest = tail;
            let records = &air[start..end];
            handles.push(scope.spawn(move || {
                prepare_chunk(
                    records,
                    eye,
                    pixel_angle,
                    templates,
                    PrepOut {
                        lods: lod_chunk,
                        variants: var_chunk,
                        scales: scale_chunk,
                        randoms: random_chunk,
                        rotations: rotation_chunk,
                        vcounts: vcount_chunk,
                        icounts: icount_chunk,
                    },
                )
            }));
            start = end;
        }
        let mut result = Ok(());
        for handle in handles {
            let chunk_result = handle
                .join()
                .map_err(|_| invalid("air mesh worker panicked"))?;
            if result.is_ok() {
                result = chunk_result;
            }
        }
        result
    })?;

    let mut v_offsets = Vec::with_capacity(count + 1);
    let mut i_offsets = Vec::with_capacity(count + 1);
    v_offsets.push(0u32);
    i_offsets.push(0usize);
    let mut total_v = 0u64;
    let mut total_i = 0u64;
    for f in 0..count {
        total_v = total_v
            .checked_add(u64::from(vcounts[f]))
            .ok_or_else(|| geometry_overflow("air mesh vertices", u64::MAX))?;
        if total_v > u64::from(u32::MAX) {
            return Err(geometry_overflow("air mesh vertices", total_v));
        }
        total_i = total_i
            .checked_add(u64::from(icounts[f]))
            .ok_or_else(|| geometry_overflow("air mesh indices", total_i))?;
        let v_total = usize::try_from(total_v)
            .map_err(|_| geometry_overflow("air mesh vertices", total_v))?;
        let i_total =
            usize::try_from(total_i).map_err(|_| geometry_overflow("air mesh indices", total_i))?;
        v_offsets.push(v_total as u32);
        i_offsets.push(i_total);
    }

    let vertex_total =
        usize::try_from(total_v).map_err(|_| geometry_overflow("air mesh vertices", total_v))?;
    let index_total =
        usize::try_from(total_i).map_err(|_| geometry_overflow("air mesh indices", total_i))?;
    let mut positions = vec![[0.0f32; 3]; vertex_total];
    let mut normals = vec![[0.0f32; 3]; vertex_total];
    let mut velocities = vec![[0.0f32; 3]; vertex_total];
    let mut shade = vec![[0.0f32; 4]; vertex_total];
    let mut indices = vec![0u32; index_total];

    let mut pos_rest = positions.as_mut_slice();
    let mut nrm_rest = normals.as_mut_slice();
    let mut vel_rest = velocities.as_mut_slice();
    let mut shade_rest = shade.as_mut_slice();
    let mut idx_rest = indices.as_mut_slice();
    std::thread::scope(|scope| {
        let mut start = 0;
        while start < count {
            let end = (start + chunk).min(count);
            let v0 = v_offsets[start] as usize;
            let v1 = v_offsets[end] as usize;
            let i0 = i_offsets[start];
            let i1 = i_offsets[end];
            let (pos_chunk, tail) = pos_rest.split_at_mut(v1 - v0);
            pos_rest = tail;
            let (nrm_chunk, tail) = nrm_rest.split_at_mut(v1 - v0);
            nrm_rest = tail;
            let (vel_chunk, tail) = vel_rest.split_at_mut(v1 - v0);
            vel_rest = tail;
            let (shade_chunk, tail) = shade_rest.split_at_mut(v1 - v0);
            shade_rest = tail;
            let (idx_chunk, tail) = idx_rest.split_at_mut(i1 - i0);
            idx_rest = tail;
            let lods = &lods;
            let variants = &variants;
            let scales = &scales;
            let randoms = &randoms;
            let rotations = &rotations;
            let v_offsets = &v_offsets;
            let i_offsets = &i_offsets;
            scope.spawn(move || {
                for f in start..end {
                    let record = &air[f];
                    let kind = template_kind(record.kind);
                    let lod = lods[f] as usize;
                    let variant = variants[f] as usize;
                    let template = &templates[kind][variant][lod];
                    let scale = scales[f];
                    let rotation = rotations[f];
                    let fade = 1.0 / (1.0 + record.age.max(0.0) * 0.12);
                    let shade_value = [kind as f32 / 4.0, randoms[f], fade, THINNESS[kind]];
                    let base = v_offsets[f];
                    let v_off = base as usize - v0;
                    let center = Vec3::from(record.position);
                    for (k, p) in template.pos.iter().enumerate() {
                        let world = rotation * (Vec3::from(*p) * scale) + center;
                        let normal = rotation * Vec3::from(template.nrm[k]);
                        pos_chunk[v_off + k] = world.to_array();
                        nrm_chunk[v_off + k] = normal.to_array();
                        vel_chunk[v_off + k] = record.velocity;
                        shade_chunk[v_off + k] = shade_value;
                    }
                    let i_off = i_offsets[f] - i0;
                    for (k, &index) in template.idx.iter().enumerate() {
                        idx_chunk[i_off + k] = base + index;
                    }
                }
            });
            start = end;
        }
    });

    Ok(AirMesh {
        positions,
        normals,
        indices,
        velocities,
        shade,
    })
}

#[derive(Clone, Copy, Default)]
struct Splat {
    density: f32,
    momentum: [f32; 3],
}

fn blur_pass(src: &[Splat], dst: &mut [Splat], dims: [usize; 3], axis: usize) {
    let stride = match axis {
        0 => 1,
        1 => dims[0],
        _ => dims[0] * dims[1],
    };
    let len = dims[axis] as isize;
    let mut index = 0usize;
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let coord = [x, y, z][axis] as isize;
                let mut acc = Splat::default();
                for (offset, weight) in [(-1isize, 0.25f32), (0, 0.5), (1, 0.25)] {
                    let at = coord + offset;
                    if at < 0 || at >= len {
                        continue;
                    }
                    let neighbor = index.wrapping_add_signed(offset * stride as isize);
                    let s = src[neighbor];
                    acc.density += s.density * weight;
                    for a in 0..3 {
                        acc.momentum[a] += s.momentum[a] * weight;
                    }
                }
                dst[index] = acc;
                index += 1;
            }
        }
    }
}

fn blur3(grid: Vec<Splat>, dims: [usize; 3]) -> Vec<Splat> {
    let mut a = grid;
    let mut b = vec![Splat::default(); a.len()];
    for axis in 0..3 {
        blur_pass(&a, &mut b, dims, axis);
        std::mem::swap(&mut a, &mut b);
    }
    a
}

/// Splats powder mass onto a tight grid with two cells of padding, then blurs it once.
pub fn density_grid(air: &[AirborneSnow], cell: f32) -> SnowResult<Option<Mist>> {
    if !cell.is_finite() || cell <= 0.0 {
        return Err(invalid("mist cell must be positive and finite"));
    }
    let powder = AirKind::Powder as u32;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for record in air.iter().filter(|r| r.kind == powder) {
        if !check_finite3(record.position)
            || !check_finite3(record.velocity)
            || !record.mass.is_finite()
            || record.mass < 0.0
        {
            return Err(invalid("powder record is not finite or has negative mass"));
        }
        for a in 0..3 {
            lo[a] = lo[a].min(record.position[a]);
            hi[a] = hi[a].max(record.position[a]);
        }
        any = true;
    }
    if !any {
        return Ok(None);
    }

    let origin = [lo[0] - 2.0 * cell, lo[1] - 2.0 * cell, lo[2] - 2.0 * cell];
    let mut dims = [0usize; 3];
    for a in 0..3 {
        let span = f64::from(hi[a]) - f64::from(lo[a]);
        let cells = (span / f64::from(cell)).ceil();
        if !cells.is_finite() || cells < 0.0 {
            return Err(geometry_overflow("mist cells", u64::MAX));
        }
        let d = cells as u128 + 5;
        if d > u64::from(u32::MAX) as u128 {
            return Err(geometry_overflow(
                "mist cells",
                u64::try_from(d).unwrap_or(u64::MAX),
            ));
        }
        dims[a] = d as usize;
    }
    let total_cells = dims[0] as u128 * dims[1] as u128 * dims[2] as u128;
    if total_cells > u64::from(u32::MAX) as u128 {
        return Err(geometry_overflow(
            "mist cells",
            u64::try_from(total_cells).unwrap_or(u64::MAX),
        ));
    }
    let total = total_cells as usize;
    let dims_u32 = [dims[0] as u32, dims[1] as u32, dims[2] as u32];
    let stride = [1usize, dims[0], dims[0] * dims[1]];
    let mut grid = vec![Splat::default(); total];
    let inv_cell = 1.0 / cell;

    for record in air.iter().filter(|r| r.kind == powder) {
        let axes = [0usize, 1, 2];
        let mut base = [0usize; 3];
        let mut frac = [0.0f32; 3];
        for &a in &axes {
            let u = (record.position[a] - origin[a]) * inv_cell;
            let floor = u.floor();
            let i = (floor as isize).clamp(1, dims[a] as isize - 3) as usize;
            base[a] = i;
            frac[a] = (u - floor).clamp(0.0, 1.0);
        }
        let weights = [
            [1.0 - frac[0], frac[0]],
            [1.0 - frac[1], frac[1]],
            [1.0 - frac[2], frac[2]],
        ];
        let mass = record.mass;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let w = weights[0][dx] * weights[1][dy] * weights[2][dz];
                    let index =
                        base[0] + dx + (base[1] + dy) * stride[1] + (base[2] + dz) * stride[2];
                    let splat = &mut grid[index];
                    let mw = mass * w;
                    splat.density += mw;
                    for a in 0..3 {
                        splat.momentum[a] += record.velocity[a] * mw;
                    }
                }
            }
        }
    }

    let blurred = blur3(grid, dims);
    let cell_volume = f64::from(cell).powi(3);
    let inv_volume = 1.0 / cell_volume as f32;
    let mut density = Vec::with_capacity(total);
    let mut velocity = Vec::with_capacity(total);
    for s in blurred {
        density.push(s.density * inv_volume);
        if s.density > 0.0 {
            let inv = 1.0 / s.density;
            velocity.push([
                s.momentum[0] * inv,
                s.momentum[1] * inv,
                s.momentum[2] * inv,
            ]);
        } else {
            velocity.push([0.0; 3]);
        }
    }
    Ok(Some(Mist {
        dims: dims_u32,
        origin,
        cell,
        density,
        velocity,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn flake(position: [f32; 3], radius: f32, kind: u32, seed: u32) -> AirborneSnow {
        AirborneSnow {
            position,
            radius,
            velocity: [0.0, 0.0, -1.0],
            kind,
            rotation: [0.0, 0.0, 0.0, 1.0],
            mass: 1e-7,
            age: 2.0,
            id: seed,
            seed,
        }
    }

    #[test]
    fn fragment_core_tracks_mass_and_keeps_its_spin() {
        let mut a = flake([0.0; 3], 0.004, AirKind::Fragment as u32, 7);
        a.mass = 4.0 / 3.0 * std::f32::consts::PI * 0.002_f32.powi(3) * crate::config::ICE_DENSITY;
        let initial = mesh(&[a], None, 0.001).unwrap();
        let rotation = Quat::from_rotation_y(0.7);
        a.rotation = (rotation * Quat::from_array(a.rotation)).to_array();
        a.mass /= 8.0;
        let turned = mesh(&[a], None, 0.001).unwrap();
        assert!(!initial.positions.is_empty());
        assert_eq!(initial.indices, turned.indices);
        for (p, q) in initial.positions.iter().zip(&turned.positions) {
            assert!(Vec3::from(*p).length() <= 0.002001);
            assert!((rotation * Vec3::from(*p) * 0.5 - Vec3::from(*q)).length() < 1e-7);
        }
    }

    #[test]
    fn templates_are_sound() {
        for (kind, variants) in templates().iter().enumerate() {
            for (variant, lods) in variants.iter().enumerate() {
                for (lod, t) in lods.iter().enumerate() {
                    assert!(!t.pos.is_empty() && !t.idx.is_empty());
                    assert_eq!(t.idx.len() % 3, 0);
                    assert_eq!(t.pos.len(), t.nrm.len());
                    let max_r = t
                        .pos
                        .iter()
                        .map(|p| Vec3::from(*p).length())
                        .fold(0.0f32, f32::max);
                    assert!(
                        (max_r - 1.0).abs() < 1e-4,
                        "kind {kind} variant {variant} lod {lod} radius {max_r}"
                    );
                    for p in &t.pos {
                        assert!(p.iter().all(|v| v.is_finite()));
                    }
                    for n in &t.nrm {
                        assert!(n.iter().all(|v| v.is_finite()));
                        let l = Vec3::from(*n).length();
                        assert!(
                            (l - 1.0).abs() < 1e-4,
                            "kind {kind} variant {variant} lod {lod} normal {l}"
                        );
                    }
                    let mut volume = 0.0f64;
                    for &[a, b, c] in t.idx.as_chunks::<3>().0 {
                        assert!(
                            a < t.pos.len() as u32
                                && b < t.pos.len() as u32
                                && c < t.pos.len() as u32
                        );
                        assert!(a != b && b != c && a != c);
                        let pa = Vec3::from(t.pos[a as usize]);
                        let pb = Vec3::from(t.pos[b as usize]);
                        let pc = Vec3::from(t.pos[c as usize]);
                        let cross = (pb - pa).cross(pc - pa);
                        assert!(
                            cross.length() > 1e-9,
                            "kind {kind} variant {variant} lod {lod} degenerate"
                        );
                        volume += pa.dot(pb.cross(pc)) as f64 / 6.0;
                        let face = cross.normalize();
                        for v in [a, b, c] {
                            let n = Vec3::from(t.nrm[v as usize]);
                            assert!(
                                face.dot(n) > 0.0,
                                "kind {kind} variant {variant} lod {lod} normal against winding"
                            );
                        }
                    }
                    assert!(
                        volume > 0.0,
                        "kind {kind} variant {variant} lod {lod} volume {volume}"
                    );
                }
            }
        }
    }

    #[test]
    fn dendrite_and_plate_are_sixfold() {
        let (sin, cos) = std::f32::consts::FRAC_PI_3.sin_cos();
        for kind in [0usize, 1] {
            for variant in 0..VARIANTS {
                for lod in 0..LODS {
                    let t = &templates()[kind][variant][lod];
                    for p in &t.pos {
                        let r = [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos, p[2]];
                        let found = t.pos.iter().any(|q| {
                            (q[0] - r[0]).abs() < 1e-3
                                && (q[1] - r[1]).abs() < 1e-3
                                && (q[2] - r[2]).abs() < 1e-3
                        });
                        assert!(
                            found,
                            "kind {kind} variant {variant} lod {lod} vertex {p:?}"
                        );
                    }
                }
            }
        }
        for variants in templates()[0].iter() {
            for t in variants {
                let thickness = t.pos.iter().map(|p| p[2].abs()).fold(0.0f32, f32::max);
                assert!(thickness <= 0.031, "dendrite thickness {thickness}");
            }
        }
    }

    #[test]
    fn lod_choice_and_minimum_size() {
        let pa = 0.001f32;
        let r = 0.01f32;
        for kind in 0..KINDS as u32 {
            let near = r / (20.0 * pa);
            let mid = r / (5.0 * pa);
            let far = r / (0.2 * pa);
            let m0 = mesh(&[flake([0.0, 0.0, near], r, kind, 7)], Some([0.0; 3]), pa).unwrap();
            let m1 = mesh(&[flake([0.0, 0.0, mid], r, kind, 7)], Some([0.0; 3]), pa).unwrap();
            let m2 = mesh(&[flake([0.0, 0.0, far], r, kind, 7)], Some([0.0; 3]), pa).unwrap();
            assert!(
                m0.indices.len() > m1.indices.len() && m1.indices.len() > m2.indices.len(),
                "kind {kind} lods {} {} {}",
                m0.indices.len(),
                m1.indices.len(),
                m2.indices.len()
            );
            let expected = MIN_PIXEL_RADIUS * far * pa;
            let grown = m2
                .positions
                .iter()
                .map(|p| Vec3::from(*p).distance(Vec3::new(0.0, 0.0, far)))
                .fold(0.0f32, f32::max);
            assert!(
                (grown / expected - 1.0).abs() < 1e-3,
                "kind {kind} grown {grown} expected {expected}"
            );
            let air = [flake([0.0, 0.0, far], r, kind, 7)];
            let plain = mesh(&air, None, pa).unwrap();
            let plain_r = plain
                .positions
                .iter()
                .map(|p| Vec3::from(*p).distance(Vec3::new(0.0, 0.0, far)))
                .fold(0.0f32, f32::max);
            assert!(
                (plain_r / r - 1.0).abs() < 1e-3,
                "kind {kind} plain {plain_r}"
            );
            assert_eq!(plain.indices.len(), m0.indices.len());
            assert_eq!(m0.positions.len(), m0.normals.len());
            assert_eq!(m0.positions.len(), m0.velocities.len());
            assert_eq!(m0.positions.len(), m0.shade.len());
            for s in &m2.shade {
                assert_eq!(s[0], kind as f32 / 4.0);
                assert!((0.0..1.0).contains(&s[1]));
                assert!(s[2] > 0.0 && s[2] <= 1.0);
                assert!(s[3] > 0.0 && s[3] <= 1.0);
            }
        }
    }

    #[test]
    fn mesh_is_deterministic_and_validates() {
        let mut rng = Rng::new(99);
        let mut air = Vec::new();
        for i in 0..300u32 {
            let kind = i % 5;
            air.push(AirborneSnow {
                position: [
                    rng.range(-4.0, 4.0),
                    rng.range(-4.0, 4.0),
                    rng.range(1.0, 20.0),
                ],
                radius: rng.range(0.001, 0.01),
                velocity: [rng.range(-1.0, 1.0), 0.0, rng.range(-3.0, -0.5)],
                kind,
                rotation: random_quat(&mut rng).to_array(),
                mass: 1e-7,
                age: rng.range(0.0, 20.0),
                id: i,
                seed: i * 7 + 3,
            });
        }
        let eye = [0.5, -0.25, 0.0];
        let a = mesh(&air, Some(eye), 0.0009).unwrap();
        let b = mesh(&air, Some(eye), 0.0009).unwrap();
        assert_eq!(a, b);
        assert!(a.indices.iter().all(|&i| (i as usize) < a.positions.len()));
        assert!(a.positions.iter().all(|p| p.iter().all(|v| v.is_finite())));
        for n in &a.normals {
            assert!((Vec3::from(*n).length() - 1.0).abs() < 1e-3);
        }
        let mut bad = air[0];
        bad.radius = 0.0;
        assert!(mesh(&[bad], Some(eye), 0.0009).is_err());
        bad = air[0];
        bad.kind = 9;
        assert!(mesh(&[bad], Some(eye), 0.0009).is_err());
        assert!(mesh(&air, Some(eye), 0.0).is_err());
        assert!(mesh(&[], None, 0.0009).unwrap().positions.is_empty());
    }

    #[test]
    fn density_grid_conserves_mass() {
        let mut rng = Rng::new(1234);
        let mut air = Vec::new();
        let mut total = 0.0f64;
        for i in 0..500u32 {
            let kind = if i % 5 == 4 {
                AirKind::Powder as u32
            } else {
                i % 4
            };
            let mass = if kind == 4 {
                rng.range(1e-6, 1e-4)
            } else {
                rng.range(1e-5, 1e-3)
            };
            air.push(AirborneSnow {
                position: [
                    rng.range(-0.5, 0.5),
                    rng.range(-0.3, 0.4),
                    rng.range(0.1, 0.9),
                ],
                radius: 0.001,
                velocity: [
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                ],
                kind,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass,
                age: 1.0,
                id: i,
                seed: i,
            });
            if kind == 4 {
                total += f64::from(mass);
            }
        }
        let cell = 0.05f32;
        let mist = density_grid(&air, cell).unwrap().unwrap();
        let density_sum: f64 = mist.density.iter().map(|&d| f64::from(d)).sum();
        let grid_mass = density_sum * f64::from(cell).powi(3);
        assert!(
            (grid_mass - total).abs() / total < 1e-4,
            "{grid_mass} vs {total}"
        );
        let cells = mist.dims.iter().map(|&d| d as usize).product::<usize>();
        assert_eq!(mist.density.len(), cells);
        assert_eq!(mist.velocity.len(), cells);
        assert!(mist.density.iter().all(|d| d.is_finite() && *d >= 0.0));
        assert!(mist.velocity.iter().flatten().all(|v| v.is_finite()));
        assert!(density_grid(&[], cell).unwrap().is_none());
        let others: Vec<_> = air.iter().copied().filter(|r| r.kind != 4).collect();
        assert!(density_grid(&others, cell).unwrap().is_none());
        let a = density_grid(&air, cell).unwrap().unwrap();
        let b = density_grid(&air, cell).unwrap().unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn density_grid_checks_sizes() {
        let a = flake([0.0, 0.0, 0.0], 0.001, 4, 1);
        let mut b = a;
        b.position = [1.0e12, 0.0, 0.0];
        assert!(matches!(
            density_grid(&[a, b], 1.0),
            Err(SnowError::Overflow { .. })
        ));
        assert!(density_grid(&[a], 0.0).is_err());
        assert!(density_grid(&[a], f32::NAN).is_err());
    }

    #[test]
    fn speed_mixed_far() {
        let mut rng = Rng::new(42);
        let n = 200_000usize;
        let mut air = Vec::with_capacity(n);
        for i in 0..n {
            let kind = (i % 5) as u32;
            let d = rng.range(15.0, 45.0);
            let z = rng.range(-1.0, 1.0);
            let a = rng.range(0.0, std::f32::consts::TAU);
            let radial = (1.0 - z * z).sqrt();
            let pos = [
                radial * a.cos() * d * 0.5,
                radial * a.sin() * d * 0.5,
                z * d * 0.5,
            ];
            let radius = match kind {
                0 => rng.range(0.001, 0.004),
                1 => rng.range(0.0008, 0.003),
                2 => rng.range(0.0004, 0.0015),
                3 => rng.range(0.002, 0.007),
                _ => rng.range(0.0003, 0.001),
            };
            air.push(AirborneSnow {
                position: pos,
                radius,
                velocity: [0.0, 0.0, -1.0],
                kind,
                rotation: random_quat(&mut rng).to_array(),
                mass: 1e-7,
                age: rng.range(0.0, 30.0),
                id: i as u32,
                seed: i as u32,
            });
        }
        let _ = templates();
        let _ = mesh(&air[..1], Some([0.0; 3]), 0.0008).unwrap();
        let start = Instant::now();
        let m = mesh(&air, Some([0.0; 3]), 0.0008).unwrap();
        let elapsed = start.elapsed();
        println!(
            "200k mixed far flakes: {:.2} ms, {} verts, {} tris",
            elapsed.as_secs_f64() * 1e3,
            m.positions.len(),
            m.indices.len() / 3
        );
        assert!(!m.positions.is_empty());
    }
}
