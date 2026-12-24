//! Linear-float32 RGBA image buffers, constant-or-image values, sampling, and
//! parallel scanline helpers for the compositor evaluator.
//!
//! Pixels are stored top-left-first (`y = 0` is the top scanline) to match
//! `RenderOutput` with zero flip overhead on entry and exit. Operations whose
//! semantics depend on Blender's bottom-left-first compositor coordinate system
//! convert `by = height - 1 - y` explicitly.

use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// Rec.709 scene-linear luminance weights matching Blender's default OCIO config.
pub const LUMA_REC709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Compute Rec.709 luminance of a linear RGB(A) value.
#[inline]
pub fn luminance(c: [f32; 4]) -> f32 {
    c[0] * LUMA_REC709[0] + c[1] * LUMA_REC709[1] + c[2] * LUMA_REC709[2]
}

/// Safe division matching Blender's `math::safe_divide` (returns 0 on zero divisor).
#[inline]
pub fn safe_div(a: f32, b: f32) -> f32 {
    if b != 0.0 { a / b } else { 0.0 }
}

/// Linear interpolation matching Blender's `math::interpolate`.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

/// Component-wise linear interpolation of RGBA.
#[inline]
pub fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let inv = 1.0 - t;
    [
        a[0] * inv + b[0] * t,
        a[1] * inv + b[1] * t,
        a[2] * inv + b[2] * t,
        a[3] * inv + b[3] * t,
    ]
}

/// Convert a single sRGB-encoded channel in `[0, 1]` to scene-linear.
#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    if c <= 0.0 {
        0.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single scene-linear channel to sRGB encoding.
#[inline]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    if c <= 0.0 {
        0.0
    } else if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Boundary extension mode matching `CMPExtensionMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExtensionMode {
    #[default]
    Clip = 0,
    Extend = 1,
    Repeat = 2,
}

impl ExtensionMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Extend,
            2 => Self::Repeat,
            _ => Self::Clip,
        }
    }
}

/// Sampling interpolation mode matching `CMPNodeInterpolation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Nearest = 0,
    #[default]
    Bilinear = 1,
    Bicubic = 2,
    Anisotropic = 3,
}

impl Interpolation {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Nearest,
            2 => Self::Bicubic,
            3 => Self::Anisotropic,
            _ => Self::Bilinear,
        }
    }
}

/// Logical socket data kind used for Blender's implicit link conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SocketKind {
    Float,
    Vector,
    #[default]
    Color,
    Int,
    Bool,
    Menu,
    Other,
}

impl SocketKind {
    pub fn from_type_code(code: i32) -> Self {
        match code {
            0 => Self::Float,
            1 => Self::Vector,
            2 => Self::Color,
            4 => Self::Bool,
            5 => Self::Int,
            15 => Self::Menu,
            _ => Self::Other,
        }
    }

    pub fn from_idname(idname: &str, code: i32) -> Self {
        if idname.starts_with("NodeSocketColor") {
            Self::Color
        } else if idname.starts_with("NodeSocketVector") || idname.starts_with("NodeSocketIntVector")
        {
            Self::Vector
        } else if idname.starts_with("NodeSocketFloat") {
            Self::Float
        } else if idname.starts_with("NodeSocketBool") {
            Self::Bool
        } else if idname.starts_with("NodeSocketInt") {
            Self::Int
        } else if idname.starts_with("NodeSocketMenu") {
            Self::Menu
        } else {
            Self::from_type_code(code)
        }
    }
}

/// Convert one `[f32; 4]` pixel from `from` socket kind to `to` socket kind
/// following Blender's compositor implicit conversion rules.
#[inline]
pub fn convert_pixel(v: [f32; 4], from: SocketKind, to: SocketKind) -> [f32; 4] {
    if from == to {
        return v;
    }
    match (from, to) {
        (SocketKind::Color, SocketKind::Float | SocketKind::Int | SocketKind::Bool) => {
            let l = luminance(v);
            let out = match to {
                SocketKind::Int => l.trunc(),
                SocketKind::Bool => {
                    if l > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => l,
            };
            [out, out, out, 1.0]
        }
        (SocketKind::Vector, SocketKind::Float | SocketKind::Int | SocketKind::Bool) => {
            let avg = (v[0] + v[1] + v[2]) * (1.0 / 3.0);
            let out = match to {
                SocketKind::Int => avg.trunc(),
                SocketKind::Bool => {
                    if v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => avg,
            };
            [out, out, out, 1.0]
        }
        (SocketKind::Float | SocketKind::Int | SocketKind::Bool, SocketKind::Color) => {
            [v[0], v[0], v[0], 1.0]
        }
        (SocketKind::Float | SocketKind::Int | SocketKind::Bool, SocketKind::Vector) => {
            [v[0], v[0], v[0], 0.0]
        }
        (SocketKind::Vector, SocketKind::Color) => [v[0], v[1], v[2], 1.0],
        (SocketKind::Color, SocketKind::Vector) => [v[0], v[1], v[2], 0.0],
        (SocketKind::Float, SocketKind::Int) => {
            let x = v[0].trunc();
            [x, x, x, 1.0]
        }
        (SocketKind::Float | SocketKind::Int, SocketKind::Bool) => {
            let x = if v[0] > 0.0 { 1.0 } else { 0.0 };
            [x, x, x, 1.0]
        }
        _ => v,
    }
}

/// Top-left-first linear-float32 RGBA image buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[f32; 4]>,
}

impl FloatImage {
    /// Allocate a zero-filled image.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 4]; width * height],
        }
    }

    /// Allocate an image filled with a constant RGBA pixel.
    pub fn filled(width: usize, height: usize, value: [f32; 4]) -> Self {
        Self {
            width,
            height,
            pixels: vec![value; width * height],
        }
    }

    /// Construct from an existing pixel slice, checking length.
    pub fn from_pixels(width: usize, height: usize, pixels: Vec<[f32; 4]>) -> Self {
        debug_assert_eq!(pixels.len(), width * height);
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Construct a scalar (float) image stored as `[v, v, v, 1.0]`.
    pub fn from_scalar(width: usize, height: usize, values: &[f32]) -> Self {
        debug_assert_eq!(values.len(), width * height);
        let pixels = values.par_iter().map(|&v| [v, v, v, 1.0]).collect();
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Construct from top-left-first straight sRGB RGBA8 bytes, converting to
    /// premultiplied scene-linear RGBA32F.
    pub fn from_srgb_rgba8(width: usize, height: usize, rgba: &[u8]) -> Self {
        let count = width * height;
        let mut pixels = vec![[0.0; 4]; count];
        pixels
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                let base = i * 4;
                if base + 3 < rgba.len() {
                    let a = f32::from(rgba[base + 3]) / 255.0;
                    let r = srgb_to_linear_f32(f32::from(rgba[base]) / 255.0) * a;
                    let g = srgb_to_linear_f32(f32::from(rgba[base + 1]) / 255.0) * a;
                    let b = srgb_to_linear_f32(f32::from(rgba[base + 2]) / 255.0) * a;
                    *dst = [r, g, b, a];
                }
            });
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.pixels.is_empty()
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 4] {
        self.pixels[y * self.width + x]
    }

    #[inline]
    pub fn load_extended(&self, x: isize, y: isize) -> [f32; 4] {
        let cx = x.clamp(0, self.width as isize - 1) as usize;
        let cy = y.clamp(0, self.height as isize - 1) as usize;
        self.pixels[cy * self.width + cx]
    }

    #[inline]
    pub fn load_zero(&self, x: isize, y: isize) -> [f32; 4] {
        if x < 0 || y < 0 || x >= self.width as isize || y >= self.height as isize {
            [0.0; 4]
        } else {
            self.pixels[y as usize * self.width + x as usize]
        }
    }

    #[inline]
    pub fn load_ext(&self, x: isize, y: isize, ext_x: ExtensionMode, ext_y: ExtensionMode) -> [f32; 4] {
        let w = self.width as isize;
        let h = self.height as isize;
        if w == 0 || h == 0 {
            return [0.0; 4];
        }
        let ix = match ext_x {
            ExtensionMode::Clip => {
                if x < 0 || x >= w {
                    return [0.0; 4];
                }
                x as usize
            }
            ExtensionMode::Extend => x.clamp(0, w - 1) as usize,
            ExtensionMode::Repeat => x.rem_euclid(w) as usize,
        };
        let iy = match ext_y {
            ExtensionMode::Clip => {
                if y < 0 || y >= h {
                    return [0.0; 4];
                }
                y as usize
            }
            ExtensionMode::Extend => y.clamp(0, h - 1) as usize,
            ExtensionMode::Repeat => y.rem_euclid(h) as usize,
        };
        self.pixels[iy * self.width + ix]
    }

    /// Sample at normalized `[0, 1]` top-left-first coordinates using bilinear
    /// filtering with edge clamping.
    #[inline]
    pub fn sample_bilinear_extended(&self, u: f32, v: f32) -> [f32; 4] {
        if self.is_empty() {
            return [0.0; 4];
        }
        let fx = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let r0 = y0 * self.width;
        let r1 = y1 * self.width;
        let p00 = self.pixels[r0 + x0];
        let p10 = self.pixels[r0 + x1];
        let p01 = self.pixels[r1 + x0];
        let p11 = self.pixels[r1 + x1];
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        [
            p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
            p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
            p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
            p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
        ]
    }

    /// Sample at normalized `[0, 1]` top-left-first coordinates using bilinear
    /// filtering with zero border.
    #[inline]
    pub fn sample_bilinear_zero(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_uv(
            u,
            v,
            Interpolation::Bilinear,
            ExtensionMode::Clip,
            ExtensionMode::Clip,
        )
    }

    /// Sample at normalized `[0, 1]` top-left-first coordinates with arbitrary
    /// interpolation and per-axis extension mode.
    #[inline]
    pub fn sample_uv(
        &self,
        u: f32,
        v: f32,
        interp: Interpolation,
        ext_x: ExtensionMode,
        ext_y: ExtensionMode,
    ) -> [f32; 4] {
        if self.is_empty() {
            return [0.0; 4];
        }
        let px = u * self.width as f32 - 0.5;
        let py = v * self.height as f32 - 0.5;
        self.sample_pixel(px, py, interp, ext_x, ext_y)
    }

    /// Sample at pixel-center coordinates `(px, py)` where `(0.0, 0.0)` is the
    /// center of the top-left pixel.
    #[inline]
    pub fn sample_pixel(
        &self,
        px: f32,
        py: f32,
        interp: Interpolation,
        ext_x: ExtensionMode,
        ext_y: ExtensionMode,
    ) -> [f32; 4] {
        if self.is_empty() {
            return [0.0; 4];
        }
        match interp {
            Interpolation::Nearest => {
                self.load_ext(px.round() as isize, py.round() as isize, ext_x, ext_y)
            }
            Interpolation::Bilinear | Interpolation::Anisotropic => {
                let x0 = px.floor() as isize;
                let y0 = py.floor() as isize;
                let tx = px - x0 as f32;
                let ty = py - y0 as f32;
                let p00 = self.load_ext(x0, y0, ext_x, ext_y);
                let p10 = self.load_ext(x0 + 1, y0, ext_x, ext_y);
                let p01 = self.load_ext(x0, y0 + 1, ext_x, ext_y);
                let p11 = self.load_ext(x0 + 1, y0 + 1, ext_x, ext_y);
                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;
                [
                    p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
                    p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
                    p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
                    p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
                ]
            }
            Interpolation::Bicubic => {
                // Cubic B-spline matching Blender's sample_cubic_bspline.
                let x0 = px.floor() as isize;
                let y0 = py.floor() as isize;
                let fx = px - x0 as f32;
                let fy = py - y0 as f32;
                let wx = cubic_bspline_weights(fx);
                let wy = cubic_bspline_weights(fy);
                let mut acc = [0.0f32; 4];
                for (j, &wyj) in wy.iter().enumerate() {
                    let yy = y0 + j as isize - 1;
                    for (i, &wxi) in wx.iter().enumerate() {
                        let w = wxi * wyj;
                        let p = self.load_ext(x0 + i as isize - 1, yy, ext_x, ext_y);
                        acc[0] += p[0] * w;
                        acc[1] += p[1] * w;
                        acc[2] += p[2] * w;
                        acc[3] += p[3] * w;
                    }
                }
                acc
            }
        }
    }

    /// Center-align and realize this image into `(width, height)` with zero
    /// padding, matching Blender's compositor domain realization when two
    /// images have different sizes.
    pub fn realize_to(&self, width: usize, height: usize) -> FloatImage {
        if self.width == width && self.height == height {
            return self.clone();
        }
        let ox = (width as isize - self.width as isize) / 2;
        let oy = (height as isize - self.height as isize) / 2;
        let mut out = FloatImage::new(width, height);
        out.pixels
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                let sy = y as isize - oy;
                if sy < 0 || sy >= self.height as isize {
                    return;
                }
                for (x, dst) in row.iter_mut().enumerate() {
                    let sx = x as isize - ox;
                    if sx >= 0 && sx < self.width as isize {
                        *dst = self.pixels[sy as usize * self.width + sx as usize];
                    }
                }
            });
        out
    }

    /// Resize using bilinear interpolation.
    pub fn resize_bilinear(&self, width: usize, height: usize) -> FloatImage {
        if self.width == width && self.height == height {
            return self.clone();
        }
        let mut out = FloatImage::new(width, height);
        let inv_w = 1.0 / width.max(1) as f32;
        let inv_h = 1.0 / height.max(1) as f32;
        out.pixels
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) * inv_h;
                for (x, dst) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w;
                    *dst = self.sample_bilinear_extended(u, v);
                }
            });
        out
    }
}

#[inline]
fn cubic_bspline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (1.0 - 3.0 * t + 3.0 * t2 - t3) * (1.0 / 6.0),
        (4.0 - 6.0 * t2 + 3.0 * t3) * (1.0 / 6.0),
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) * (1.0 / 6.0),
        t3 * (1.0 / 6.0),
    ]
}

/// Either a broadcast single value (zero buffer allocation) or a shared
/// full-resolution linear RGBA32F image.
#[derive(Debug, Clone)]
pub enum CompValue {
    Single([f32; 4]),
    Image(Arc<FloatImage>),
}

impl CompValue {
    #[inline]
    pub fn scalar(v: f32) -> Self {
        Self::Single([v, v, v, 1.0])
    }

    #[inline]
    pub fn color(c: [f32; 4]) -> Self {
        Self::Single(c)
    }

    #[inline]
    pub fn vector(v: [f32; 3]) -> Self {
        Self::Single([v[0], v[1], v[2], 0.0])
    }

    #[inline]
    pub fn image(img: FloatImage) -> Self {
        Self::Image(Arc::new(img))
    }

    #[inline]
    pub fn is_single(&self) -> bool {
        matches!(self, Self::Single(_))
    }

    #[inline]
    pub fn dims(&self) -> Option<(usize, usize)> {
        match self {
            Self::Single(_) => None,
            Self::Image(img) => Some((img.width, img.height)),
        }
    }

    /// Return the single value, or the first pixel (or zero) if this is an image.
    #[inline]
    pub fn as_single(&self) -> [f32; 4] {
        match self {
            Self::Single(v) => *v,
            Self::Image(img) => img.pixels.first().copied().unwrap_or([0.0; 4]),
        }
    }

    #[inline]
    pub fn as_f32(&self) -> f32 {
        self.as_single()[0]
    }

    #[inline]
    pub fn as_i32(&self) -> i32 {
        self.as_single()[0].round() as i32
    }

    #[inline]
    pub fn as_bool(&self) -> bool {
        self.as_single()[0] > 0.5
    }

    /// Sample at pixel `(x, y)` in a domain of size `(w, h)`, center-aligning
    /// mismatched image sizes with zero border (matching Blender).
    #[inline]
    pub fn at(&self, x: usize, y: usize, w: usize, h: usize) -> [f32; 4] {
        match self {
            Self::Single(v) => *v,
            Self::Image(img) => {
                if img.width == w && img.height == h {
                    img.pixels[y * w + x]
                } else {
                    let ox = (w as isize - img.width as isize) / 2;
                    let oy = (h as isize - img.height as isize) / 2;
                    img.load_zero(x as isize - ox, y as isize - oy)
                }
            }
        }
    }

    /// Materialize into an owned `FloatImage` of size `(w, h)`.
    pub fn to_image(&self, w: usize, h: usize) -> FloatImage {
        match self {
            Self::Single(v) => FloatImage::filled(w, h, *v),
            Self::Image(img) => img.realize_to(w, h),
        }
    }

    /// Borrow or materialize as `Arc<FloatImage>` matching `(w, h)`.
    pub fn to_arc_image(&self, w: usize, h: usize) -> Arc<FloatImage> {
        match self {
            Self::Single(v) => Arc::new(FloatImage::filled(w, h, *v)),
            Self::Image(img) if img.width == w && img.height == h => Arc::clone(img),
            Self::Image(img) => Arc::new(img.realize_to(w, h)),
        }
    }

    /// Apply implicit Blender socket conversion.
    pub fn convert(&self, from: SocketKind, to: SocketKind) -> CompValue {
        if from == to {
            return self.clone();
        }
        // Check if conversion is a no-op for the stored representation.
        if matches!(
            (from, to),
            (SocketKind::Int | SocketKind::Bool, SocketKind::Float)
                | (SocketKind::Bool, SocketKind::Int)
                | (SocketKind::Other, _)
                | (_, SocketKind::Other)
        ) {
            return self.clone();
        }
        map1(self, |p| convert_pixel(p, from, to))
    }
}

/// Pick the output domain `(width, height)` from a slice of inputs, returning
/// the first image input's dimensions (matching Blender's default domain
/// priority), or `None` if all inputs are single values.
pub fn common_domain(inputs: &[&CompValue]) -> Option<(usize, usize)> {
    inputs.iter().find_map(|v| v.dims())
}

/// Parallel pointwise unary map preserving `Single` when the input is constant.
pub fn map1<F>(a: &CompValue, f: F) -> CompValue
where
    F: Fn([f32; 4]) -> [f32; 4] + Sync + Send,
{
    match a {
        CompValue::Single(v) => CompValue::Single(f(*v)),
        CompValue::Image(img) => {
            let mut out = vec![[0.0; 4]; img.pixels.len()];
            out.par_chunks_mut(img.width.max(1))
                .zip(img.pixels.par_chunks(img.width.max(1)))
                .for_each(|(dst, src)| {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = f(s);
                    }
                });
            CompValue::image(FloatImage::from_pixels(img.width, img.height, out))
        }
    }
}

/// Parallel pointwise binary map preserving `Single` when both inputs are constant.
pub fn map2<F>(a: &CompValue, b: &CompValue, f: F) -> CompValue
where
    F: Fn([f32; 4], [f32; 4]) -> [f32; 4] + Sync + Send,
{
    match (a, b) {
        (CompValue::Single(va), CompValue::Single(vb)) => CompValue::Single(f(*va, *vb)),
        (CompValue::Image(ia), CompValue::Single(vb)) => {
            let vb = *vb;
            map1(&CompValue::Image(Arc::clone(ia)), |pa| f(pa, vb))
        }
        (CompValue::Single(va), CompValue::Image(ib)) => {
            let va = *va;
            map1(&CompValue::Image(Arc::clone(ib)), |pb| f(va, pb))
        }
        (CompValue::Image(ia), CompValue::Image(ib))
            if ia.width == ib.width && ia.height == ib.height =>
        {
            let w = ia.width.max(1);
            let mut out = vec![[0.0; 4]; ia.pixels.len()];
            out.par_chunks_mut(w)
                .zip(ia.pixels.par_chunks(w))
                .zip(ib.pixels.par_chunks(w))
                .for_each(|((dst, sa), sb)| {
                    for ((d, &pa), &pb) in dst.iter_mut().zip(sa.iter()).zip(sb.iter()) {
                        *d = f(pa, pb);
                    }
                });
            CompValue::image(FloatImage::from_pixels(ia.width, ia.height, out))
        }
        (CompValue::Image(ia), _) => {
            let (w, h) = (ia.width, ia.height);
            let mut out = FloatImage::new(w, h);
            out.pixels
                .par_chunks_mut(w.max(1))
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, d) in row.iter_mut().enumerate() {
                        *d = f(ia.pixels[y * w + x], b.at(x, y, w, h));
                    }
                });
            CompValue::image(out)
        }
    }
}

/// Parallel pointwise ternary map preserving `Single` when all inputs are constant.
pub fn map3<F>(a: &CompValue, b: &CompValue, c: &CompValue, f: F) -> CompValue
where
    F: Fn([f32; 4], [f32; 4], [f32; 4]) -> [f32; 4] + Sync + Send,
{
    let Some((w, h)) = common_domain(&[a, b, c]) else {
        return CompValue::Single(f(a.as_single(), b.as_single(), c.as_single()));
    };
    if let (CompValue::Image(ia), CompValue::Image(ib), CompValue::Single(vc)) = (a, b, c)
        && ia.width == ib.width
        && ia.height == ib.height
    {
        let vc = *vc;
        let stride = w.max(1);
        let mut out = vec![[0.0; 4]; w * h];
        out.par_chunks_mut(stride)
            .zip(ia.pixels.par_chunks(stride))
            .zip(ib.pixels.par_chunks(stride))
            .for_each(|((dst, sa), sb)| {
                for ((d, &pa), &pb) in dst.iter_mut().zip(sa.iter()).zip(sb.iter()) {
                    *d = f(pa, pb, vc);
                }
            });
        return CompValue::image(FloatImage::from_pixels(w, h, out));
    }
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = f(a.at(x, y, w, h), b.at(x, y, w, h), c.at(x, y, w, h));
            }
        });
    CompValue::image(out)
}

/// Decode an encoded image (PNG/JPEG/EXR/HDR/TIFF/TGA/BMP/WEBP) into a
/// top-left-first scene-linear premultiplied `FloatImage`.
pub fn decode_image_bytes(
    bytes: &[u8],
    colorspace: &str,
    alpha_mode: i32,
) -> Result<FloatImage, String> {
    let fmt = image::guess_format(bytes).ok();
    let is_hdr_fmt = matches!(
        fmt,
        Some(image::ImageFormat::OpenExr | image::ImageFormat::Hdr)
    );
    let dyn_img = image::load_from_memory(bytes).map_err(|e| e.to_string())?;
    let w = dyn_img.width() as usize;
    let h = dyn_img.height() as usize;
    let rgba = dyn_img.to_rgba32f();
    let raw = rgba.as_raw();
    let cs_lower = colorspace.trim().to_ascii_lowercase();
    let is_linear = if cs_lower.is_empty() {
        is_hdr_fmt
    } else if cs_lower == "srgb" || cs_lower.starts_with("srgb_") || cs_lower == "display p3" {
        false
    } else {
        is_hdr_fmt
            || cs_lower.contains("linear")
            || cs_lower.contains("non-color")
            || cs_lower == "raw"
            || cs_lower.contains("aces")
            || cs_lower.contains("xyz")
    };
    // Blender IMA_ALPHA_STRAIGHT = 0, IMA_ALPHA_PREMUL = 1, IMA_ALPHA_CHANNEL_PACKED = 2, IMA_ALPHA_IGNORE = 3.
    let premul = !is_hdr_fmt && alpha_mode == 0;
    let ignore_alpha = alpha_mode == 3;
    let mut pixels = vec![[0.0f32; 4]; w * h];
    pixels.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let base = i * 4;
        let mut r = raw[base];
        let mut g = raw[base + 1];
        let mut b = raw[base + 2];
        let a = if ignore_alpha { 1.0 } else { raw[base + 3] };
        if !is_linear {
            r = srgb_to_linear_f32(r);
            g = srgb_to_linear_f32(g);
            b = srgb_to_linear_f32(b);
        }
        if premul {
            r *= a;
            g *= a;
            b *= a;
        }
        *dst = [r, g, b, a];
    });
    Ok(FloatImage::from_pixels(w, h, pixels))
}

/// Resolve a Blender `//`-prefixed path relative to `blend_dir`.
pub fn resolve_blender_path(raw: &str, blend_dir: Option<&Path>) -> std::path::PathBuf {
    if let Some(rest) = raw.strip_prefix("//") {
        let normalized = rest.replace('\\', "/");
        if let Some(dir) = blend_dir {
            return dir.join(normalized);
        }
        return std::path::PathBuf::from(normalized);
    }
    std::path::PathBuf::from(raw)
}