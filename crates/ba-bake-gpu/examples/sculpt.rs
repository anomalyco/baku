//! Deterministic high-relief sculpt benchmark for ba-bake-gpu.
//!
//! "Tidebound Guardian": a deep-relief mask on a rounded plaque, with heavy brows,
//! carved eye sockets and iris rings, a spiral-curl cheek motif, a fanged maw, a
//! rayed third eye, flowing mane locks, and a studded frame. The high mesh is a
//! watertight 200,000-triangle solid with a heavy back so thickness and ambient
//! occlusion see real enclosed volume for subsurface scattering.
//!
//! High: 399 x 249 front cells (400 x 250 vertices, 198,702 triangles) plus a
//!       1,298-triangle triangulated underside -> exactly 200,000 triangles.
//! Low:  50 x 50 cells -> exactly 5,000 triangles, planar UVs covering 90% of
//!       the unit square with Blender-style V up.
//!
//! Usage:
//!   cargo run -p ba-bake-gpu --release --example sculpt
//!   BENT=1 cargo run -p ba-bake-gpu --release --example sculpt
//!   OBJ=1  cargo run -p ba-bake-gpu --release --example sculpt
//!
//! Outputs go to ./1024, ./2048, ./4096 as <map>.png, plus ./high.obj and
//! ./low.obj when OBJ=1.

use anyhow::{Context, Result};
use ba_bake_gpu::{Corner, Format, Map, Settings, Triangle, bake};
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::Path;
use std::time::Instant;

const HIGH_FW: usize = 399; // front grid cells along X; 400 vertices
const HIGH_FH: usize = 249; // front grid cells along Y; 250 vertices
const LOW_FW: usize = 50;
const LOW_FH: usize = 50;
const HIGH_TRIS: usize = 200_000;
const LOW_TRIS: usize = 5_000;

const HALF_H: f32 = 0.625;
const BACK_Z: f32 = -0.13;

// Planar low UV rectangle: 0.95 wide, 0.9 / 0.95 tall -> area exactly 0.9.
const UV_MARGIN: f32 = 0.025;
const UV_WIDTH: f32 = 0.95;
const UV_HEIGHT: f32 = 0.9 / UV_WIDTH;
const UV_V0: f32 = (1.0 - UV_HEIGHT) * 0.5;

const AO_DISTANCE: f32 = 0.45;
const CAGE_EXTRUSION: f32 = 0.1;
const MAX_RAY_DISTANCE: f32 = 0.1;
const COLOR: [f32; 3] = [1.0, 1.0, 1.0];

const MANE_Y: [f32; 6] = [-0.405, -0.245, -0.085, 0.075, 0.235, 0.395];
const MANE_AMP: [f32; 6] = [0.050, 0.060, 0.055, 0.062, 0.052, 0.048];

// ---------------------------------------------------------------------------
// Forward-mode dual numbers: height, gradient and analytic smooth normals.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Dual {
    v: f32,
    dx: f32,
    dy: f32,
}

impl Dual {
    const fn c(v: f32) -> Self {
        Self {
            v,
            dx: 0.0,
            dy: 0.0,
        }
    }

    const fn var(x: f32, y: f32) -> (Self, Self) {
        (
            Self {
                v: x,
                dx: 1.0,
                dy: 0.0,
            },
            Self {
                v: y,
                dx: 0.0,
                dy: 1.0,
            },
        )
    }

    fn sqrt(self) -> Self {
        let s = self.v.max(0.0).sqrt();
        if s > 1.0e-8 {
            Self {
                v: s,
                dx: self.dx / (2.0 * s),
                dy: self.dy / (2.0 * s),
            }
        } else {
            Self::c(0.0)
        }
    }

    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dx: e * self.dx,
            dy: e * self.dy,
        }
    }

    fn sin(self) -> Self {
        let (s, c) = self.v.sin_cos();
        Self {
            v: s,
            dx: c * self.dx,
            dy: c * self.dy,
        }
    }

    fn cos(self) -> Self {
        let (s, c) = self.v.sin_cos();
        Self {
            v: c,
            dx: -s * self.dx,
            dy: -s * self.dy,
        }
    }

    fn atan2(self, other: Self) -> Self {
        let denom = (other.v * other.v + self.v * self.v).max(1.0e-8);
        Self {
            v: self.v.atan2(other.v),
            dx: (other.v * self.dx - self.v * other.dx) / denom,
            dy: (other.v * self.dy - self.v * other.dy) / denom,
        }
    }

    fn abs(self) -> Self {
        if self.v > 0.0 {
            self
        } else if self.v < 0.0 {
            Self {
                v: -self.v,
                dx: -self.dx,
                dy: -self.dy,
            }
        } else {
            Self::c(0.0)
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            dx: self.dx + rhs.dx,
            dy: self.dy + rhs.dy,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            dx: self.dx - rhs.dx,
            dy: self.dy - rhs.dy,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            dx: self.dx * rhs.v + self.v * rhs.dx,
            dy: self.dy * rhs.v + self.v * rhs.dy,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.v;
        let v = self.v * inv;
        Self {
            v,
            dx: (self.dx - v * rhs.dx) * inv,
            dy: (self.dy - v * rhs.dy) * inv,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dx: -self.dx,
            dy: -self.dy,
        }
    }
}

impl Add<f32> for Dual {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        self + Self::c(rhs)
    }
}

impl Add<Dual> for f32 {
    type Output = Dual;
    fn add(self, rhs: Dual) -> Dual {
        Dual::c(self) + rhs
    }
}

impl Sub<f32> for Dual {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        self - Self::c(rhs)
    }
}

impl Sub<Dual> for f32 {
    type Output = Dual;
    fn sub(self, rhs: Dual) -> Dual {
        Dual::c(self) - rhs
    }
}

impl Mul<f32> for Dual {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        self * Self::c(rhs)
    }
}

impl Mul<Dual> for f32 {
    type Output = Dual;
    fn mul(self, rhs: Dual) -> Dual {
        Dual::c(self) * rhs
    }
}

impl Div<f32> for Dual {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        self / Self::c(rhs)
    }
}

impl Div<Dual> for f32 {
    type Output = Dual;
    fn div(self, rhs: Dual) -> Dual {
        Dual::c(self) / rhs
    }
}

// ---------------------------------------------------------------------------
// Smooth analytic shape primitives.
// ---------------------------------------------------------------------------

fn sq(a: Dual) -> Dual {
    a * a
}

fn max0(a: Dual) -> Dual {
    if a.v > 0.0 { a } else { Dual::c(0.0) }
}

fn clamp01(a: Dual) -> Dual {
    if a.v <= 0.0 {
        Dual::c(0.0)
    } else if a.v >= 1.0 {
        Dual::c(1.0)
    } else {
        a
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: Dual) -> Dual {
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

fn gauss(d: Dual, sigma: f32) -> Dual {
    (-(d * d) / (sigma * sigma)).exp()
}

/// Compact smooth ellipse bump: (1 - q)^2 inside q < 1, zero outside.
fn fb(x: Dual, y: Dual, cx: f32, cy: f32, rx: f32, ry: f32) -> Dual {
    let dx = (x - cx) / rx;
    let dy = (y - cy) / ry;
    let s = max0(1.0 - dx * dx - dy * dy);
    s * s
}

/// Quartic superellipse bump, for rounded shield masses.
fn fb4(x: Dual, y: Dual, cx: f32, cy: f32, rx: f32, ry: f32) -> Dual {
    let dx = (x - cx) / rx;
    let dy = (y - cy) / ry;
    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let s = max0(1.0 - dx2 * dx2 - dy2 * dy2);
    s * s
}

/// Rotated compact ellipse bump.
fn fb_rot(x: Dual, y: Dual, cx: f32, cy: f32, rx: f32, ry: f32, rot: f32) -> Dual {
    let (sr, cr) = rot.sin_cos();
    let dx = x - cx;
    let dy = y - cy;
    let u = dx * cr + dy * sr;
    let v = dy * cr - dx * sr;
    let s = max0(1.0 - sq(u / rx) - sq(v / ry));
    s * s
}

/// Superellipse frame coordinate: 1 on the nominal contour, ~1.16 at corners.
fn frame_radius(x: Dual, y: Dual) -> Dual {
    let ax = x.abs() / 0.945;
    let ay = y.abs() / 0.585;
    let ax2 = ax * ax;
    let ay2 = ay * ay;
    let ax4 = ax2 * ax2;
    let ay4 = ay2 * ay2;
    let d = ax4 * ax4 + ay4 * ay4;
    d.sqrt().sqrt().sqrt()
}

fn frame_radius_scalar(x: f32, y: f32) -> f32 {
    let ax = (x.abs() / 0.945).powi(4);
    let ay = (y.abs() / 0.585).powi(4);
    (ax * ax + ay * ay).sqrt().sqrt().sqrt()
}

fn brow_curve(u: Dual, sgn: f32) -> Dual {
    // Arched brow, peaking toward the inner third and sweeping down at both ends.
    0.18 + 0.060 * (1.0 - sq((u + sgn * 0.03) / 0.215))
}

fn brow_window(u: Dual) -> Dual {
    let b = max0(1.0 - sq(u / 0.225));
    b * b
}

// ---------------------------------------------------------------------------
// Sculpt height field: broad macro forms (shared with the low mesh) + detail.
// ---------------------------------------------------------------------------

fn macro_height(x: Dual, y: Dual) -> Dual {
    let mut h = Dual::c(0.020);

    // Rounded plaque with a raised rim and an incised inner border.
    let r = frame_radius(x, y);
    h = h + 0.029 * gauss(r - 0.958, 0.024);
    h = h - 0.012 * gauss(r - 0.892, 0.018);

    // Shield mass, central mask dome, and forehead boss.
    h = h + 0.032 * fb4(x, y, 0.0, -0.02, 0.50, 0.52);
    h = h + 0.034 * fb(x, y, 0.0, 0.01, 0.38, 0.36);
    h = h + 0.018 * fb(x, y, 0.0, 0.34, 0.20, 0.14);

    // Nose bridge and tip.
    h = h + 0.046 * fb(x, y, 0.0, 0.07, 0.064, 0.155);
    h = h + 0.036 * fb(x, y, 0.0, -0.04, 0.086, 0.075);

    // Mouth trench and lips.
    let ym = -0.255 + 0.025 * sq(x / 0.25);
    let mouth_env = {
        let e = max0(1.0 - sq(x / 0.285));
        e * e
    };
    h = h - 0.050 * mouth_env * gauss(y - ym, 0.040);
    h = h + 0.030 * mouth_env * gauss(y - ym - 0.050, 0.024);
    h = h + 0.026 * mouth_env * gauss(y - ym + 0.048, 0.024);

    // Muzzle, chin and jaw apron.
    h = h + 0.030 * fb(x, y, 0.0, -0.20, 0.26, 0.085);
    h = h + 0.042 * fb(x, y, 0.0, -0.405, 0.145, 0.10);
    h = h + 0.016 * fb(x, y, 0.0, -0.50, 0.27, 0.07);

    for sgn in [-1.0_f32, 1.0_f32] {
        let u = x - sgn * 0.20;
        let yb = brow_curve(u, sgn);
        let w = brow_window(u);

        // Heavy brow ridge.
        h = h + 0.052 * w * gauss(y - yb, 0.045);

        // Deep eye socket with a raised eyeball.
        h = h - 0.055 * fb_rot(x, y, sgn * 0.205, 0.075, 0.118, 0.062, -sgn * 0.16);
        h = h + 0.060 * fb(x, y, sgn * 0.205, 0.072, 0.058, 0.047);

        // Cheekbone, side mane bed and nose wing.
        h = h + 0.034 * fb_rot(x, y, sgn * 0.29, -0.105, 0.120, 0.075, sgn * 0.35);
        h = h + 0.014 * fb(x, y, sgn * 0.40, -0.12, 0.13, 0.20);
        h = h + 0.015 * fb(x, y, sgn * 0.66, 0.0, 0.26, 0.47);
        h = h + 0.038 * fb(x, y, sgn * 0.082, -0.072, 0.060, 0.048);
    }

    h
}

fn detail_height(x: Dual, y: Dual) -> Dual {
    let mut d = Dual::c(0.0);
    let pi = std::f32::consts::PI;
    let tau = std::f32::consts::TAU;

    // Fine, smooth peened-metal micro texture.
    let micro = (31.0 * x + 2.1 * (7.0 * y).sin()).sin() * (37.0 * y + 1.3 * (9.0 * x).sin()).sin();
    d = d + 0.0028 * micro;

    // Crisp frame bands and sixteen superellipse studs.
    let r = frame_radius(x, y);
    d = d + 0.008 * gauss(r - 0.956, 0.010);
    d = d - 0.008 * gauss(r - 0.892, 0.008);
    for k in 0..16 {
        let a = tau * (k as f32 + 0.5) / 16.0;
        let c = a.cos();
        let s = a.sin();
        let cx = 0.95 * 0.958 * c.abs().powf(0.25) * c.signum();
        let cy = 0.585 * 0.958 * s.abs().powf(0.25) * s.signum();
        let dx = (x - cx) / 0.016;
        let dy = (y - cy) / 0.016;
        d = d + 0.012 * (-(dx * dx + dy * dy)).exp();
    }

    // Carved contour around the shield.
    let shield_q = sq(sq(x / 0.50)) + sq(sq((y + 0.02) / 0.52));
    d = d - 0.010 * gauss(shield_q - 1.03, 0.10);

    // Eye, brow, nose, mouth, and cheek accents.
    let ym = -0.255 + 0.025 * sq(x / 0.25);
    let mouth_env = {
        let e = max0(1.0 - sq(x / 0.285));
        e * e
    };
    d = d - 0.026 * mouth_env * gauss(y - ym, 0.016);
    d = d + 0.012 * mouth_env * gauss(y - ym - 0.050, 0.011);
    d = d + 0.010 * mouth_env * gauss(y - ym + 0.048, 0.011);

    d = d + 0.014 * fb(x, y, 0.0, 0.075, 0.025, 0.125);
    d = d + 0.018 * fb(x, y, 0.0, -0.055, 0.055, 0.045);
    d = d - 0.010 * fb(x, y, 0.0, -0.165, 0.018, 0.070);
    d = d - 0.014 * fb(x, y, 0.0, -0.365, 0.018, 0.050);
    d = d + 0.012 * fb(x, y, 0.0, -0.435, 0.070, 0.050);

    // Third eye: radial sunburst, raised torus ring, lens, and vertical pupil.
    let eye_x = x;
    let eye_y = y - 0.365;
    let e_r = (sq(eye_x) + sq(eye_y) + 1.0e-8).sqrt();
    let e_a = eye_y.atan2(eye_x);
    d = d + 0.036 * gauss(e_r - 0.072, 0.014) * smoothstep(0.125, 0.100, e_r);
    let rays = gauss(e_r - 0.098, 0.007) * (0.5 + 0.5 * (8.0 * e_a).cos());
    d = d + 0.014 * rays * smoothstep(0.126, 0.112, e_r);
    d = d + 0.030 * fb(x, y, 0.0, 0.365, 0.052, 0.034);
    d = d - 0.024 * fb(x, y, 0.0, 0.365, 0.013, 0.032);

    // Forehead flame crest between the third eye and the frame.
    d = d + 0.022 * fb4(x, y, 0.0, 0.478, 0.060, 0.078);
    d = d - 0.010 * fb(x, y, 0.0, 0.482, 0.014, 0.062);

    for sgn in [-1.0_f32, 1.0_f32] {
        // Brow highlight and crease under the brow.
        let u = x - sgn * 0.20;
        let yb = brow_curve(u, sgn);
        let w = brow_window(u);
        d = d + 0.016 * w * gauss(y - yb, 0.017);
        d = d - 0.010 * w * gauss(y - yb + 0.050, 0.018);

        // Iris ring and recessed pupil.
        let ex = (x - sgn * 0.205) / 0.058;
        let ey = (y - 0.072) / 0.047;
        let rq = (sq(ex) + sq(ey)).sqrt();
        d = d + 0.012 * gauss(rq - 0.50, 0.10);
        d = d - 0.020 * gauss(rq, 0.20);

        // Spiral cloud curl on each cheek.
        let cu = sgn * (x - sgn * 0.29);
        let cv = y + 0.105;
        let cr = (sq(cu) + sq(cv) + 1.0e-8).sqrt();
        let ca = cv.atan2(cu);
        let ct = (ca + pi) / tau;
        let r_target = 0.020 + 0.068 * ct;
        let edge = smoothstep(-pi + 0.10, -pi + 0.85, ca) * smoothstep(pi - 0.10, pi - 0.85, ca);
        let env_r = smoothstep(0.004, 0.014, cr) * smoothstep(0.112, 0.086, cr);
        d = d + 0.020 * gauss(cr - r_target, 0.010) * edge * env_r;

        // Nostril, mouth corner, and fangs / incisors.
        d = d - 0.050 * fb_rot(x, y, sgn * 0.052, -0.092, 0.026, 0.015, -sgn * 0.45);
        d = d - 0.020 * fb_rot(x, y, sgn * 0.265, -0.252, 0.022, 0.040, sgn * 0.55);

        let fx = sgn * 0.115;
        d = d + 0.070 * fb_rot(x, y, fx, -0.266, 0.030, 0.060, -sgn * 0.10);
        d = d + 0.012 * fb(x, y, fx, -0.262, 0.013, 0.045);
        for wx in [0.045, 0.180] {
            d = d + 0.042 * fb(x, y, sgn * wx, -0.238, 0.018, 0.030);
        }
        for wx in [0.060, 0.200] {
            d = d + 0.054 * fb_rot(x, y, sgn * wx, -0.270, 0.024, 0.048, sgn * 0.08);
        }
        d = d + 0.036 * fb(x, y, sgn * 0.130, -0.272, 0.016, 0.026);

        // Flowing mane locks with beading and shadow grooves.
        let ax = sgn * x;
        let env_x = smoothstep(0.36, 0.46, ax) * smoothstep(0.88, 0.80, ax);
        for (k, (&y0, &amp)) in MANE_Y.iter().zip(MANE_AMP.iter()).enumerate() {
            let kf = k as f32;
            let phase = 0.7 + 1.13 * kf + 2.0 * y0;
            let wave = ((8.4 + 0.35 * kf) * (ax - 0.45) + phase).sin();
            let yc = y0 + 0.036 * wave + 0.22 * y0 * (ax - 0.64);
            let beading = 1.0 + 0.16 * ((19.0 * (ax - 0.45) + 0.6 * kf).cos());
            d = d + amp * env_x * gauss(y - yc, 0.034) * beading;
            d = d - 0.010 * env_x * gauss(y - yc + 0.052, 0.016);
        }
    }

    d
}

/// Evaluate position and analytic smooth normal at a surface point.
fn eval_surface(x: f32, y: f32, with_detail: bool) -> ([f32; 3], [f32; 3]) {
    let (xd, yd) = Dual::var(x, y);
    let h = if with_detail {
        macro_height(xd, yd) + detail_height(xd, yd)
    } else {
        macro_height(xd, yd)
    };
    let inv = 1.0 / (h.dx * h.dx + h.dy * h.dy + 1.0).sqrt();
    ([x, y, h.v], [-h.dx * inv, -h.dy * inv, inv])
}

fn material_at(x: f32, y: f32) -> u32 {
    if frame_radius_scalar(x, y) > 0.885 {
        return 5; // frame
    }
    for sgn in [-1.0_f32, 1.0_f32] {
        let ex = (x - sgn * 0.205) / 0.065;
        let ey = (y - 0.072) / 0.055;
        if ex * ex + ey * ey < 1.0 {
            return 2; // eyes
        }
    }
    if (-0.32..=-0.19).contains(&y) && x.abs() < 0.28 {
        return 3; // maw and teeth
    }
    if x.abs() > 0.43 {
        return 4; // mane
    }
    let sx = x / 0.50;
    let sy = (y + 0.02) / 0.52;
    if sx.powi(4) + sy.powi(4) < 1.0 {
        return 1; // mask
    }
    0 // field
}

// ---------------------------------------------------------------------------
// Mesh construction.
// ---------------------------------------------------------------------------

fn grid_xy(ix: usize, iy: usize, fw: usize, fh: usize) -> (f32, f32) {
    let fx = ix as f32 / fw as f32;
    let fy = iy as f32 / fh as f32;
    (-1.0 + 2.0 * fx, -HALF_H + 2.0 * HALF_H * fy)
}

fn make_corner(packed: &([f32; 3], [f32; 3], [f32; 2])) -> Corner {
    Corner {
        position: packed.0,
        normal: packed.1,
        uv: packed.2,
        color: COLOR,
    }
}

fn build_low() -> Vec<Triangle> {
    let w = LOW_FW + 1;
    let hgt = LOW_FH + 1;
    let mut verts = Vec::with_capacity(w * hgt);
    for iy in 0..hgt {
        for ix in 0..w {
            let (x, y) = grid_xy(ix, iy, LOW_FW, LOW_FH);
            let (pos, nrm) = eval_surface(x, y, false);
            let fx = ix as f32 / LOW_FW as f32;
            let fy = iy as f32 / LOW_FH as f32;
            let uv = [UV_MARGIN + fx * UV_WIDTH, UV_V0 + fy * UV_HEIGHT];
            verts.push((pos, nrm, uv));
        }
    }

    let mut tris = Vec::with_capacity(LOW_TRIS);
    for iy in 0..LOW_FH {
        for ix in 0..LOW_FW {
            let a = iy * w + ix;
            let b = a + 1;
            let c = a + w;
            let d = c + 1;
            let (cx, cy) = grid_xy(ix, iy, LOW_FW, LOW_FH);
            let mat = material_at(cx, cy);
            let corners = [
                make_corner(&verts[a]),
                make_corner(&verts[b]),
                make_corner(&verts[c]),
            ];
            tris.push(Triangle {
                corners,
                material: mat,
            });
            let corners = [
                make_corner(&verts[b]),
                make_corner(&verts[d]),
                make_corner(&verts[c]),
            ];
            tris.push(Triangle {
                corners,
                material: mat,
            });
        }
    }
    tris
}

fn build_high() -> Vec<Triangle> {
    let w = HIGH_FW + 1;
    let hgt = HIGH_FH + 1;
    let mut verts: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(w * hgt + 2);
    for iy in 0..hgt {
        for ix in 0..w {
            let (x, y) = grid_xy(ix, iy, HIGH_FW, HIGH_FH);
            verts.push(eval_surface(x, y, true));
        }
    }

    let mut tris = Vec::with_capacity(HIGH_TRIS);
    let zero_uv = [0.0, 0.0];
    for iy in 0..HIGH_FH {
        for ix in 0..HIGH_FW {
            let a = iy * w + ix;
            let b = a + 1;
            let c = a + w;
            let d = c + 1;
            let (cx, cy) = grid_xy(ix, iy, HIGH_FW, HIGH_FH);
            let mat = material_at(cx, cy);
            let pack = |i: usize| (verts[i].0, verts[i].1, zero_uv);
            let corners = [
                make_corner(&pack(a)),
                make_corner(&pack(b)),
                make_corner(&pack(c)),
            ];
            tris.push(Triangle {
                corners,
                material: mat,
            });
            let corners = [
                make_corner(&pack(b)),
                make_corner(&pack(d)),
                make_corner(&pack(c)),
            ];
            tris.push(Triangle {
                corners,
                material: mat,
            });
        }
    }

    // Front boundary loop, CCW seen from +Z.
    let mut boundary = Vec::with_capacity(2 * (HIGH_FW + HIGH_FH));
    for ix in 0..=HIGH_FW {
        boundary.push(ix);
    }
    for iy in 1..=HIGH_FH {
        boundary.push(iy * w + HIGH_FW);
    }
    for ix in (0..HIGH_FW).rev() {
        boundary.push(HIGH_FH * w + ix);
    }
    for iy in (1..HIGH_FH).rev() {
        boundary.push(iy * w);
    }
    let nb = boundary.len();
    assert_eq!(nb, 2 * (HIGH_FW + HIGH_FH));

    // Two deep interior points close the underside. A fan from P plus the
    // inserted Q wedge triangulates the back disk in exactly nb + 2 triangles.
    let p_idx = verts.len();
    verts.push(([0.0, 0.0, BACK_Z], [0.0, 0.0, -1.0]));
    let q_idx = verts.len();
    verts.push(([-0.665, -0.41666666, BACK_Z * 0.66667], [0.0, 0.0, -1.0]));

    let back = |i: usize| Corner {
        position: verts[i].0,
        normal: [0.0, 0.0, -1.0],
        uv: zero_uv,
        color: COLOR,
    };

    let b0 = boundary[0];
    let b1 = boundary[1];
    tris.push(Triangle {
        corners: [back(p_idx), back(b1), back(q_idx)],
        material: 6,
    });
    tris.push(Triangle {
        corners: [back(b1), back(b0), back(q_idx)],
        material: 6,
    });
    tris.push(Triangle {
        corners: [back(p_idx), back(q_idx), back(b0)],
        material: 6,
    });
    for k in 1..nb {
        let bk = boundary[k];
        let bn = boundary[(k + 1) % nb];
        tris.push(Triangle {
            corners: [back(p_idx), back(bn), back(bk)],
            material: 6,
        });
    }

    tris
}

// ---------------------------------------------------------------------------
// Optional Wavefront OBJ export (for Cycles comparison).
// ---------------------------------------------------------------------------

fn f32_bits3(v: [f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

fn f32_bits2(v: [f32; 2]) -> [u32; 2] {
    [v[0].to_bits(), v[1].to_bits()]
}

fn write_obj(path: &Path, tris: &[Triangle], include_uv: bool) -> io::Result<()> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut pos_ids: HashMap<[u32; 3], usize> = HashMap::new();
    let mut nrm_ids: HashMap<[u32; 3], usize> = HashMap::new();
    let mut uv_ids: HashMap<[u32; 2], usize> = HashMap::new();
    let mut face_v = Vec::with_capacity(tris.len() * 3);
    let mut face_vn = Vec::with_capacity(tris.len() * 3);
    let mut face_vt = Vec::with_capacity(if include_uv { tris.len() * 3 } else { 0 });

    for tri in tris {
        for corner in &tri.corners {
            let pk = f32_bits3(corner.position);
            let pi = *pos_ids.entry(pk).or_insert_with(|| {
                let i = positions.len();
                positions.push(corner.position);
                i
            });
            face_v.push(pi);

            let nk = f32_bits3(corner.normal);
            let ni = *nrm_ids.entry(nk).or_insert_with(|| {
                let i = normals.len();
                normals.push(corner.normal);
                i
            });
            face_vn.push(ni);

            if include_uv {
                let tk = f32_bits2(corner.uv);
                let ti = *uv_ids.entry(tk).or_insert_with(|| {
                    let i = uvs.len();
                    uvs.push(corner.uv);
                    i
                });
                face_vt.push(ti);
            }
        }
    }

    let file = File::create(path)?;
    let mut out = BufWriter::new(file);
    writeln!(out, "# ba-bake-gpu sculpt - {} triangles", tris.len())?;
    writeln!(out, "o sculpt")?;
    for p in &positions {
        let [x, y, z] = *p;
        writeln!(out, "v {x:.7} {y:.7} {z:.7}")?;
    }
    if include_uv {
        for uv in &uvs {
            let [u, v] = *uv;
            writeln!(out, "vt {u:.7} {v:.7}")?;
        }
    }
    for n in &normals {
        let [nx, ny, nz] = *n;
        writeln!(out, "vn {nx:.7} {ny:.7} {nz:.7}")?;
    }
    writeln!(out, "s 1")?;
    if include_uv {
        for ((v, n), t) in face_v
            .as_chunks::<3>()
            .0
            .iter()
            .zip(face_vn.as_chunks::<3>().0.iter())
            .zip(face_vt.as_chunks::<3>().0.iter())
        {
            writeln!(
                out,
                "f {}/{}/{} {}/{}/{} {}/{}/{}",
                v[0] + 1,
                t[0] + 1,
                n[0] + 1,
                v[1] + 1,
                t[1] + 1,
                n[1] + 1,
                v[2] + 1,
                t[2] + 1,
                n[2] + 1
            )?;
        }
    } else {
        for (v, n) in face_v
            .as_chunks::<3>()
            .0
            .iter()
            .zip(face_vn.as_chunks::<3>().0.iter())
        {
            writeln!(
                out,
                "f {}//{} {}//{} {}//{}",
                v[0] + 1,
                n[0] + 1,
                v[1] + 1,
                n[1] + 1,
                v[2] + 1,
                n[2] + 1
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Benchmark driver.
// ---------------------------------------------------------------------------

fn env_flag(name: &str) -> bool {
    env::var(name).is_ok_and(|v| v == "1")
}

fn main() -> Result<()> {
    let cwd = env::current_dir().context("current directory")?;
    let with_bent = env_flag("BENT");
    let with_obj = env_flag("OBJ");

    let mesh_start = Instant::now();
    let low = build_low();
    assert_eq!(
        low.len(),
        LOW_TRIS,
        "low mesh must have exactly {LOW_TRIS} triangles"
    );
    let high = build_high();
    assert_eq!(
        high.len(),
        HIGH_TRIS,
        "high mesh must have exactly {HIGH_TRIS} triangles"
    );

    let mesh_ms = mesh_start.elapsed().as_secs_f64() * 1000.0;

    println!("Tidebound Guardian sculpt benchmark");
    println!(
        "  high: {} triangles (front 399x249 cells + closed 1298-tri underside)",
        high.len()
    );
    println!(
        "  low:  {} triangles (50x50 cells), planar UV coverage {:.3} (Blender V up)",
        low.len(),
        UV_WIDTH * UV_HEIGHT
    );
    println!("  mesh build wall: {mesh_ms:.3} ms");

    if with_obj {
        let obj_start = Instant::now();
        let high_path = cwd.join("high.obj");
        let low_path = cwd.join("low.obj");
        write_obj(&high_path, &high, false)
            .with_context(|| format!("write {}", high_path.display()))?;
        write_obj(&low_path, &low, true)
            .with_context(|| format!("write {}", low_path.display()))?;
        println!(
            "  OBJ export wall: {:.3} ms -> {} ({} bytes), {} ({} bytes)",
            obj_start.elapsed().as_secs_f64() * 1000.0,
            high_path.display(),
            fs::metadata(&high_path)?.len(),
            low_path.display(),
            fs::metadata(&low_path)?.len()
        );
    }

    let mut maps = vec![
        Map::Normal,
        Map::Ao,
        Map::Curvature,
        Map::Thickness,
        Map::Height,
    ];
    if with_bent {
        maps.push(Map::BentNormal);
    }
    let map_names: Vec<&str> = maps.iter().map(|m| m.name()).collect();
    println!("  maps: {}", map_names.join(", "));

    for resolution in [1024_u32, 2048, 4096] {
        let out_dir = cwd.join(resolution.to_string());
        fs::create_dir_all(&out_dir).with_context(|| format!("create {}", out_dir.display()))?;

        let settings = Settings {
            resolution,
            maps: maps.clone(),
            format: Format::Png8,
            directx: false,
            aa: 1,
            ao_samples: 16,
            ao_distance: AO_DISTANCE,
            cage_extrusion: CAGE_EXTRUSION,
            max_ray_distance: MAX_RAY_DISTANCE,
            margin_px: 16,
        };
        settings
            .validate()
            .with_context(|| format!("validate {resolution} px settings"))?;

        let ext = settings.format.extension();
        let paths: Vec<_> = maps
            .iter()
            .map(|m| out_dir.join(format!("{}.{ext}", m.name())))
            .collect();

        let bake_start = Instant::now();
        let baked = bake(&low, Some(&high), None, &settings)
            .with_context(|| format!("bake {resolution} px"))?;
        let bake_wall_ms = bake_start.elapsed().as_secs_f64() * 1000.0;

        let write_start = Instant::now();
        if let Err(err) = baked.write(&paths) {
            for path in &paths {
                let _ = fs::remove_file(path);
            }
            return Err(err).with_context(|| format!("write {resolution} px maps"));
        }
        let write_wall_ms = write_start.elapsed().as_secs_f64() * 1000.0;

        let m = &baked.metrics;
        println!();
        println!("== {resolution} x {resolution} px ==");
        println!(
            "  timing: bake_wall={bake_wall_ms:.3} ms, write_wall={write_wall_ms:.3} ms, total={:.3} ms",
            bake_wall_ms + write_wall_ms
        );
        println!(
            "  metrics: adapter={:?}, covered={}, build_ms={:.3}, gpu_ms={:?}, padding_ms={:?}, readback_ms={:.3}",
            m.adapter, m.covered, m.build_ms, m.gpu_ms, m.padding_ms, m.readback_ms
        );
        println!("  metrics debug: {m:#?}");
        for (map, path) in maps.iter().zip(&paths) {
            let bytes = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
            println!(
                "  wrote {} -> {} ({bytes} bytes)",
                map.name(),
                path.display()
            );
        }
    }

    Ok(())
}
