//! Native tessellation of built-in Bfont and packed TrueType text objects.
//!
//! Only a deliberately small subset is accepted: a single TrueType sfnt with
//! glyf/loca outlines, a Unicode cmap (format 4 or 12), horizontal metrics and
//! no bevel or complex layout. Built-in text uses the bundled Bfont
//! outlines. Neither path consults host fonts.

use crate::mesh::Mesh;
use crate::{Blend, Value};
use std::collections::HashMap;

mod bfont;
mod builtin;

const MAX_FONT_BYTES: usize = 64 << 20;
const MAX_TEXT_BYTES: usize = 64 << 10;
const MAX_CHARS: usize = 16_384;
const MAX_POINTS_PER_GLYPH: usize = 16_384;
const MAX_CONTOURS_PER_GLYPH: usize = 4_096;
const MAX_TOTAL_POINTS: usize = 200_000;
const MAX_TOTAL_CONTOURS: usize = 40_000;
const MAX_FLAT_POINTS_PER_GLYPH: usize = 65_536;
const MAX_COMPOSITE_DEPTH: usize = 8;
const MAX_COMPONENTS: usize = 512;
const MAX_VERTICES: usize = 500_000;
const MAX_FACES: usize = 1_000_000;
const MAX_WORK: usize = 20_000_000;
const FLATNESS_EM: f64 = 0.00025;

struct Budget {
    points: usize,
    contours: usize,
    components: usize,
    work: usize,
}

impl Budget {
    fn new() -> Self {
        Self {
            points: 0,
            contours: 0,
            components: 0,
            work: 0,
        }
    }

    fn work(&mut self, amount: usize) -> Option<()> {
        self.work = self.work.checked_add(amount)?;
        (self.work <= MAX_WORK).then_some(())
    }

    fn points(&mut self, amount: usize) -> Option<()> {
        self.points = self.points.checked_add(amount)?;
        (self.points <= MAX_TOTAL_POINTS).then_some(())
    }

    fn contours(&mut self, amount: usize) -> Option<()> {
        self.contours = self.contours.checked_add(amount)?;
        (self.contours <= MAX_TOTAL_CONTOURS).then_some(())
    }

    fn components(&mut self, amount: usize) -> Option<()> {
        self.components = self.components.checked_add(amount)?;
        (self.components <= 65_536).then_some(())
    }
}

#[derive(Clone, Copy)]
struct Transform {
    xx: f64,
    xy: f64,
    yx: f64,
    yy: f64,
    dx: f64,
    dy: f64,
}

impl Transform {
    const IDENTITY: Self = Self {
        xx: 1.0,
        xy: 0.0,
        yx: 0.0,
        yy: 1.0,
        dx: 0.0,
        dy: 0.0,
    };

    fn apply(self, p: [f64; 2]) -> [f64; 2] {
        [
            self.xx * p[0] + self.xy * p[1] + self.dx,
            self.yx * p[0] + self.yy * p[1] + self.dy,
        ]
    }
}

#[derive(Clone, Copy)]
struct GlyphPoint {
    x: f64,
    y: f64,
    on: bool,
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let b = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn i16_at(bytes: &[u8], offset: usize) -> Option<i16> {
    Some(u16_at(bytes, offset)? as i16)
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let b = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn f2dot14_at(bytes: &[u8], offset: usize) -> Option<f64> {
    Some(f64::from(i16_at(bytes, offset)?) / 16384.0)
}

struct Font<'a> {
    units: f64,
    height: f64,
    ascent: f64,
    descent: f64,
    num_glyphs: usize,
    loca: &'a [u8],
    loca_long: bool,
    glyf: &'a [u8],
    hmtx: &'a [u8],
    num_hmetrics: usize,
    cmap: Cmap<'a>,
}

enum Cmap<'a> {
    Format4 {
        bytes: &'a [u8],
        seg_count: usize,
        end_codes: usize,
        start_codes: usize,
        id_deltas: usize,
        id_range_offsets: usize,
    },
    Format12 {
        bytes: &'a [u8],
        groups: usize,
    },
}

impl<'a> Font<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        if data.len() < 12 || data.len() > MAX_FONT_BYTES {
            return None;
        }
        let version = u32_at(data, 0)?;
        if version != 0x0001_0000 && version != 0x7472_7565 {
            return None;
        }
        let num_tables = u16_at(data, 4)? as usize;
        if num_tables == 0 || num_tables > 4_096 {
            return None;
        }
        let dir_end = 12usize.checked_add(num_tables.checked_mul(16)?)?;
        if dir_end > data.len() {
            return None;
        }
        let mut head = None;
        let mut maxp = None;
        let mut cmap = None;
        let mut hhea = None;
        let mut hmtx = None;
        let mut loca = None;
        let mut glyf = None;
        for i in 0..num_tables {
            let at = 12 + i * 16;
            let tag = data.get(at..at + 4)?;
            let offset = usize::try_from(u32_at(data, at + 8)?).ok()?;
            let len = usize::try_from(u32_at(data, at + 12)?).ok()?;
            let end = offset.checked_add(len)?;
            if end > data.len() {
                return None;
            }
            let slice = data.get(offset..end)?;
            let slot = match tag {
                b"head" => &mut head,
                b"maxp" => &mut maxp,
                b"cmap" => &mut cmap,
                b"hhea" => &mut hhea,
                b"hmtx" => &mut hmtx,
                b"loca" => &mut loca,
                b"glyf" => &mut glyf,
                _ => continue,
            };
            if slot.replace(slice).is_some() {
                return None;
            }
        }
        let head = head?;
        let maxp = maxp?;
        let cmap = cmap?;
        let hhea = hhea?;
        let hmtx = hmtx?;
        let loca = loca?;
        let glyf = glyf?;
        if head.len() < 54
            || u32_at(head, 12)? != 0x5F0F_3CF5
            || maxp.len() < 6
            || u32_at(maxp, 0)? != 0x0001_0000
            || hhea.len() < 36
            || cmap.len() < 4
        {
            return None;
        }
        let units = u16_at(head, 18)? as f64;
        if !(16.0..=16_384.0).contains(&units) {
            return None;
        }
        // BLF_get_vfont_metrics uses the font-wide bounding box, not
        // units-per-em or the bounding box of the visible characters.
        let height = f64::from(i16_at(head, 42)?) - f64::from(i16_at(head, 38)?);
        if height <= 0. {
            return None;
        }
        let ascent = f64::from(i16_at(hhea, 4)?);
        let descent = -f64::from(i16_at(hhea, 6)?);
        let loca_long = match i16_at(head, 50)? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let num_glyphs = u16_at(maxp, 4)? as usize;
        if num_glyphs == 0 {
            return None;
        }
        let num_hmetrics = u16_at(hhea, 34)? as usize;
        if num_hmetrics == 0 || num_hmetrics > num_glyphs {
            return None;
        }
        let metrics_len = num_hmetrics
            .checked_mul(4)?
            .checked_add((num_glyphs - num_hmetrics).checked_mul(2)?)?;
        if hmtx.len() < metrics_len {
            return None;
        }
        let loca_entry = if loca_long { 4 } else { 2 };
        let loca_len = (num_glyphs + 1).checked_mul(loca_entry)?;
        if loca.len() < loca_len {
            return None;
        }
        let cmap = Cmap::parse(cmap, num_glyphs)?;
        Some(Self {
            units,
            height,
            ascent,
            descent,
            num_glyphs,
            loca,
            loca_long,
            glyf,
            hmtx,
            num_hmetrics,
            cmap,
        })
    }

    fn glyph_range(&self, gid: usize) -> Option<(usize, usize)> {
        if gid >= self.num_glyphs {
            return None;
        }
        let (start, end) = if self.loca_long {
            let s = usize::try_from(u32_at(self.loca, gid * 4)?).ok()?;
            let e = usize::try_from(u32_at(self.loca, (gid + 1) * 4)?).ok()?;
            (s, e)
        } else {
            let s = u16_at(self.loca, gid * 2)? as usize * 2;
            let e = u16_at(self.loca, (gid + 1) * 2)? as usize * 2;
            (s, e)
        };
        if start > end || end > self.glyf.len() {
            return None;
        }
        Some((start, end))
    }

    fn advance(&self, gid: usize) -> Option<u16> {
        if gid >= self.num_glyphs {
            return None;
        }
        let index = gid.min(self.num_hmetrics - 1);
        u16_at(self.hmtx, index * 4)
    }

    fn glyph(&self, gid: usize, budget: &mut Budget) -> Option<Vec<Vec<GlyphPoint>>> {
        self.glyph_at(gid, Transform::IDENTITY, 0, budget)
    }

    fn glyph_at(
        &self,
        gid: usize,
        transform: Transform,
        depth: usize,
        budget: &mut Budget,
    ) -> Option<Vec<Vec<GlyphPoint>>> {
        if depth > MAX_COMPOSITE_DEPTH {
            return None;
        }
        let (start, end) = self.glyph_range(gid)?;
        if start == end {
            return Some(Vec::new());
        }
        let bytes = self.glyf.get(start..end)?;
        if bytes.len() < 10 {
            return None;
        }
        let contour_count = i16_at(bytes, 0)?;
        if contour_count == 0 {
            return Some(Vec::new());
        }
        budget.work(bytes.len())?;
        if contour_count > 0 {
            self.simple_glyph(bytes, contour_count as usize, transform, budget)
        } else {
            self.composite_glyph(bytes, transform, depth, budget)
        }
    }

    fn simple_glyph(
        &self,
        bytes: &[u8],
        contour_count: usize,
        transform: Transform,
        budget: &mut Budget,
    ) -> Option<Vec<Vec<GlyphPoint>>> {
        if contour_count == 0 || contour_count > MAX_CONTOURS_PER_GLYPH {
            return None;
        }
        budget.contours(contour_count)?;
        let ends_at = 10usize;
        let ends_len = contour_count.checked_mul(2)?;
        let instr_at = ends_at.checked_add(ends_len)?;
        let instr_len = u16_at(bytes, instr_at)? as usize;
        let mut pos = instr_at.checked_add(2)?.checked_add(instr_len)?;
        if pos > bytes.len() {
            return None;
        }
        let mut end_pts = Vec::with_capacity(contour_count);
        let mut previous_end: Option<usize> = None;
        for i in 0..contour_count {
            let end = u16_at(bytes, ends_at + i * 2)? as usize;
            if let Some(prev) = previous_end
                && end <= prev
            {
                return None;
            }
            previous_end = Some(end);
            end_pts.push(end);
        }
        let num_points = end_pts.last().copied()?.checked_add(1)?;
        if num_points == 0 || num_points > MAX_POINTS_PER_GLYPH {
            return None;
        }
        budget.points(num_points)?;
        let mut flags = Vec::with_capacity(num_points);
        while flags.len() < num_points {
            let flag = *bytes.get(pos)?;
            pos = pos.checked_add(1)?;
            flags.push(flag);
            if flag & 0x08 != 0 {
                let repeat = *bytes.get(pos)? as usize;
                pos = pos.checked_add(1)?;
                if flags.len().checked_add(repeat)? > num_points {
                    return None;
                }
                for _ in 0..repeat {
                    flags.push(flag);
                }
            }
        }
        let mut xs = Vec::with_capacity(num_points);
        let mut x = 0i64;
        for &flag in &flags {
            let dx = if flag & 0x02 != 0 {
                let v = i64::from(*bytes.get(pos)?);
                pos = pos.checked_add(1)?;
                if flag & 0x10 != 0 { v } else { -v }
            } else if flag & 0x10 != 0 {
                0
            } else {
                let v = i64::from(i16_at(bytes, pos)?);
                pos = pos.checked_add(2)?;
                v
            };
            x = x.checked_add(dx)?;
            if !(-1_000_000..=1_000_000).contains(&x) {
                return None;
            }
            xs.push(x as f64);
        }
        let mut ys = Vec::with_capacity(num_points);
        let mut y = 0i64;
        for &flag in &flags {
            let dy = if flag & 0x04 != 0 {
                let v = i64::from(*bytes.get(pos)?);
                pos = pos.checked_add(1)?;
                if flag & 0x20 != 0 { v } else { -v }
            } else if flag & 0x20 != 0 {
                0
            } else {
                let v = i64::from(i16_at(bytes, pos)?);
                pos = pos.checked_add(2)?;
                v
            };
            y = y.checked_add(dy)?;
            if !(-1_000_000..=1_000_000).contains(&y) {
                return None;
            }
            ys.push(y as f64);
        }
        let mut contours = Vec::with_capacity(contour_count);
        let mut first = 0usize;
        for end in end_pts {
            let mut contour = Vec::with_capacity(end + 1 - first);
            for i in first..=end {
                let p = transform.apply([xs[i], ys[i]]);
                if !p[0].is_finite() || !p[1].is_finite() {
                    return None;
                }
                contour.push(GlyphPoint {
                    x: p[0],
                    y: p[1],
                    on: flags[i] & 0x01 != 0,
                });
            }
            contours.push(contour);
            first = end + 1;
        }
        Some(contours)
    }

    fn composite_glyph(
        &self,
        bytes: &[u8],
        transform: Transform,
        depth: usize,
        budget: &mut Budget,
    ) -> Option<Vec<Vec<GlyphPoint>>> {
        let mut pos = 10usize;
        let mut components = 0usize;
        let mut contours: Vec<Vec<GlyphPoint>> = Vec::new();
        loop {
            components = components.checked_add(1)?;
            if components > MAX_COMPONENTS {
                return None;
            }
            budget.components(1)?;
            let flags = u16_at(bytes, pos)?;
            let child_gid = u16_at(bytes, pos + 2)? as usize;
            pos = pos.checked_add(4)?;
            if child_gid >= self.num_glyphs {
                return None;
            }
            if flags & 0x0002 == 0 || flags & 0x0080 != 0 {
                // Point-matched placements and two-by-two transforms are not
                // needed for simple text and are rejected rather than guessed.
                return None;
            }
            if flags & 0x0008 != 0 && flags & 0x0040 != 0 {
                return None;
            }
            let (arg1, arg2) = if flags & 0x0001 != 0 {
                let a = i16_at(bytes, pos)?;
                let b = i16_at(bytes, pos + 2)?;
                pos = pos.checked_add(4)?;
                (f64::from(a), f64::from(b))
            } else {
                let a = *bytes.get(pos)? as i8;
                let b = *bytes.get(pos + 1)? as i8;
                pos = pos.checked_add(2)?;
                (f64::from(a), f64::from(b))
            };
            let mut local = Transform {
                dx: arg1,
                dy: arg2,
                ..Transform::IDENTITY
            };
            if flags & 0x0008 != 0 {
                let s = f2dot14_at(bytes, pos)?;
                pos = pos.checked_add(2)?;
                local.xx = s;
                local.yy = s;
            } else if flags & 0x0040 != 0 {
                local.xx = f2dot14_at(bytes, pos)?;
                local.yy = f2dot14_at(bytes, pos + 2)?;
                pos = pos.checked_add(4)?;
            }
            if flags & 0x0800 != 0 {
                let dx = local.xx * local.dx + local.xy * local.dy;
                let dy = local.yx * local.dx + local.yy * local.dy;
                local.dx = dx;
                local.dy = dy;
            }
            let combined = Transform {
                xx: transform.xx * local.xx + transform.xy * local.yx,
                xy: transform.xx * local.xy + transform.xy * local.yy,
                yx: transform.yx * local.xx + transform.yy * local.yx,
                yy: transform.yx * local.xy + transform.yy * local.yy,
                dx: transform.xx * local.dx + transform.xy * local.dy + transform.dx,
                dy: transform.yx * local.dx + transform.yy * local.dy + transform.dy,
            };
            let mut child = self.glyph_at(child_gid, combined, depth + 1, budget)?;
            contours.append(&mut child);
            if flags & 0x0020 == 0 {
                if flags & 0x0100 != 0 {
                    let instr_len = u16_at(bytes, pos)? as usize;
                    pos = pos.checked_add(2)?.checked_add(instr_len)?;
                    if pos > bytes.len() {
                        return None;
                    }
                }
                break;
            }
        }
        Some(contours)
    }
}

impl<'a> Cmap<'a> {
    fn parse(bytes: &'a [u8], num_glyphs: usize) -> Option<Self> {
        if u16_at(bytes, 0)? != 0 {
            return None;
        }
        let count = u16_at(bytes, 2)? as usize;
        if count == 0 || count > 512 {
            return None;
        }
        let mut best: Option<(u8, u32, u16)> = None;
        for i in 0..count {
            let at = 4 + i * 8;
            let platform = u16_at(bytes, at)?;
            let encoding = u16_at(bytes, at + 2)?;
            let offset = u32_at(bytes, at + 4)?;
            let supported = (platform == 0 && matches!(encoding, 0..=6))
                || (platform == 3 && matches!(encoding, 1 | 10));
            if !supported {
                continue;
            }
            let off = usize::try_from(offset).ok()?;
            if off.checked_add(8)? > bytes.len() {
                continue;
            }
            let format = u16_at(bytes, off)?;
            let score = match format {
                12 => 2,
                4 => 1,
                _ => continue,
            };
            let chosen = best.is_none_or(|(s, _, _)| score > s);
            if chosen {
                best = Some((score, offset, format));
            }
        }
        let (_, offset, format) = best?;
        let off = usize::try_from(offset).ok()?;
        let sub = bytes.get(off..)?;
        match format {
            4 => {
                if u16_at(sub, 6)? as usize * 2 > sub.len() {
                    return None;
                }
                let seg_count_x2 = u16_at(sub, 6)? as usize;
                if seg_count_x2 == 0 || !seg_count_x2.is_multiple_of(2) {
                    return None;
                }
                let seg_count = seg_count_x2 / 2;
                if seg_count > 16_385 {
                    return None;
                }
                let length = usize::from(u16_at(sub, 2)?);
                if length > sub.len() || length < 16 + seg_count * 8 {
                    return None;
                }
                let end_codes = 14;
                let start_codes = end_codes + seg_count * 2 + 2;
                let id_deltas = start_codes + seg_count * 2;
                let id_range_offsets = id_deltas + seg_count * 2;
                let table = sub.get(..length)?;
                for i in 0..seg_count {
                    let end = u16_at(table, end_codes + i * 2)?;
                    let start = u16_at(table, start_codes + i * 2)?;
                    if start > end {
                        return None;
                    }
                    if i > 0 {
                        let prev = u16_at(table, end_codes + (i - 1) * 2)?;
                        if start <= prev {
                            return None;
                        }
                    }
                }
                Some(Self::Format4 {
                    bytes: table,
                    seg_count,
                    end_codes,
                    start_codes,
                    id_deltas,
                    id_range_offsets,
                })
            }
            12 => {
                let length = usize::try_from(u32_at(sub, 4)?).ok()?;
                let groups = usize::try_from(u32_at(sub, 12)?).ok()?;
                if groups > 100_000
                    || length > sub.len()
                    || length < 16usize.checked_add(groups.checked_mul(12)?)?
                {
                    return None;
                }
                let table = sub.get(..length)?;
                let mut prev_end = None;
                for i in 0..groups {
                    let at = 16 + i * 12;
                    let start = u32_at(table, at)?;
                    let end = u32_at(table, at + 4)?;
                    let glyph = u32_at(table, at + 8)?;
                    if start > end || glyph.checked_add(end - start)? >= num_glyphs as u32 {
                        return None;
                    }
                    if let Some(prev) = prev_end
                        && start <= prev
                    {
                        return None;
                    }
                    prev_end = Some(end);
                }
                Some(Self::Format12 {
                    bytes: table,
                    groups,
                })
            }
            _ => None,
        }
    }

    fn lookup(&self, cp: u32) -> Option<usize> {
        match self {
            Self::Format4 {
                bytes,
                seg_count,
                end_codes,
                start_codes,
                id_deltas,
                id_range_offsets,
            } => {
                if cp > 0xFFFF {
                    return None;
                }
                let c = cp as u16;
                let mut lo = 0usize;
                let mut hi = *seg_count;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if u16_at(bytes, end_codes + mid * 2)? < c {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo >= *seg_count {
                    return None;
                }
                let start = u16_at(bytes, start_codes + lo * 2)?;
                if c < start {
                    return None;
                }
                let delta = u16_at(bytes, id_deltas + lo * 2)?;
                let range_offset = u16_at(bytes, id_range_offsets + lo * 2)?;
                let gid = if range_offset == 0 {
                    c.wrapping_add(delta)
                } else {
                    let word = id_range_offsets.checked_add(lo * 2)?;
                    let at = word
                        .checked_add(range_offset as usize)?
                        .checked_add((c - start) as usize * 2)?;
                    let gid = u16_at(bytes, at)?;
                    if gid == 0 { 0 } else { gid.wrapping_add(delta) }
                };
                (gid != 0).then_some(gid as usize)
            }
            Self::Format12 { bytes, groups } => {
                let mut lo = 0usize;
                let mut hi = *groups;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let at = 16 + mid * 12;
                    let start = u32_at(bytes, at)?;
                    let end = u32_at(bytes, at + 4)?;
                    if cp < start {
                        hi = mid;
                    } else if cp > end {
                        lo = mid + 1;
                    } else {
                        let glyph = u32_at(bytes, at + 8)?;
                        return usize::try_from(glyph.checked_add(cp - start)?).ok();
                    }
                }
                None
            }
        }
    }
}

fn flatten_quadratic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tolerance: f64,
    depth: usize,
    out: &mut Vec<[f64; 2]>,
    budget: &mut Budget,
) -> Option<()> {
    let dx = p2[0] - p0[0];
    let dy = p2[1] - p0[1];
    let len2 = dx * dx + dy * dy;
    let flat = if len2 <= 1e-24 {
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        ex * ex + ey * ey <= tolerance * tolerance
    } else {
        let cross = dx * (p1[1] - p0[1]) - dy * (p1[0] - p0[0]);
        cross * cross <= tolerance * tolerance * len2
    };
    if flat || depth >= 8 {
        if out.len() >= MAX_POINTS_PER_GLYPH {
            return None;
        }
        out.push(p2);
        return Some(());
    }
    if out.len() >= MAX_POINTS_PER_GLYPH {
        return None;
    }
    let p01 = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5];
    let p12 = [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5];
    let mid = [(p01[0] + p12[0]) * 0.5, (p01[1] + p12[1]) * 0.5];
    budget.work(1)?;
    flatten_quadratic(p0, p01, mid, tolerance, depth + 1, out, budget)?;
    flatten_quadratic(mid, p12, p2, tolerance, depth + 1, out, budget)
}

fn flatten_contour(
    points: &[GlyphPoint],
    tolerance: f64,
    budget: &mut Budget,
) -> Option<Vec<[f64; 2]>> {
    let n = points.len();
    if n == 0 {
        return None;
    }
    let mut out = Vec::new();
    let first_on = points.iter().position(|p| p.on);
    if let Some(start_index) = first_on {
        let mut seq = Vec::with_capacity(n);
        seq.push(points[start_index]);
        for k in 1..n {
            seq.push(points[(start_index + k) % n]);
        }
        let start = [seq[0].x, seq[0].y];
        let mut cur = start;
        out.push(start);
        let mut i = 1usize;
        while i < n {
            let p = seq[i];
            if p.on {
                cur = [p.x, p.y];
                out.push(cur);
                i += 1;
            } else if i + 1 < n {
                let next = seq[i + 1];
                if next.on {
                    let end = [next.x, next.y];
                    flatten_quadratic(cur, [p.x, p.y], end, tolerance, 0, &mut out, budget)?;
                    cur = end;
                    i += 2;
                } else {
                    let mid = [(p.x + next.x) * 0.5, (p.y + next.y) * 0.5];
                    flatten_quadratic(cur, [p.x, p.y], mid, tolerance, 0, &mut out, budget)?;
                    cur = mid;
                    i += 1;
                }
            } else {
                flatten_quadratic(cur, [p.x, p.y], start, tolerance, 0, &mut out, budget)?;
                cur = start;
                i += 1;
            }
        }
        if cur != start {
            out.push(start);
        }
    } else {
        let start = [
            (points[n - 1].x + points[0].x) * 0.5,
            (points[n - 1].y + points[0].y) * 0.5,
        ];
        out.push(start);
        let mut cur = start;
        for i in 0..n {
            let p = [points[i].x, points[i].y];
            let q = if i + 1 < n {
                [points[i + 1].x, points[i + 1].y]
            } else {
                [points[0].x, points[0].y]
            };
            let end = [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5];
            flatten_quadratic(cur, p, end, tolerance, 0, &mut out, budget)?;
            cur = end;
        }
    }
    if out.len() > 1 {
        let first = out[0];
        let last = out[out.len() - 1];
        if (first[0] - last[0]).abs() <= 1e-9 && (first[1] - last[1]).abs() <= 1e-9 {
            out.pop();
        }
    }
    let mut clean: Vec<[f64; 2]> = Vec::with_capacity(out.len());
    for p in out {
        if let Some(&last) = clean.last()
            && (p[0] - last[0]).abs() <= 1e-9
            && (p[1] - last[1]).abs() <= 1e-9
        {
            continue;
        }
        clean.push(p);
    }
    if clean.len() > 1 {
        let first = clean[0];
        let last = clean[clean.len() - 1];
        if (first[0] - last[0]).abs() <= 1e-9 && (first[1] - last[1]).abs() <= 1e-9 {
            clean.pop();
        }
    }
    (clean.len() >= 3).then_some(clean)
}

fn signed_area(ring: &[[f64; 2]]) -> f64 {
    let mut sum = 0.0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum * 0.5
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-24 {
        return (p[0] - a[0]).abs() <= 1e-7 && (p[1] - a[1]).abs() <= 1e-7;
    }
    let cross = dx * (p[1] - a[1]) - dy * (p[0] - a[0]);
    if cross * cross > 1e-14 * len2 {
        return false;
    }
    let dot = (p[0] - a[0]) * dx + (p[1] - a[1]) * dy;
    dot >= -1e-7 * len2.sqrt() && dot <= len2 + 1e-7 * len2.sqrt()
}

fn point_in_ring(p: [f64; 2], ring: &[[f64; 2]]) -> Option<bool> {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if point_on_segment(a, b, p) {
            return None;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if x > p[0] {
                inside = !inside;
            }
        }
    }
    Some(inside)
}

fn same_point(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 && (a[1] - b[1]).abs() <= 1e-8
}

fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    if ((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9))
        && ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))
    {
        return true;
    }
    (o1.abs() <= 1e-9 && point_on_segment(a, b, c))
        || (o2.abs() <= 1e-9 && point_on_segment(a, b, d))
        || (o3.abs() <= 1e-9 && point_on_segment(c, d, a))
        || (o4.abs() <= 1e-9 && point_on_segment(c, d, b))
}

#[derive(Clone, Copy)]
struct PolyPoint {
    p: [f64; 2],
    id: usize,
}

struct GlyphGeom {
    points: Vec<[f64; 2]>,
    rings: Vec<Vec<usize>>,
    triangles: Vec<[usize; 3]>,
}

fn build_glyph_geom(
    contours: &[Vec<GlyphPoint>],
    units: f64,
    scale: f64,
    cursor: f64,
    budget: &mut Budget,
) -> Option<GlyphGeom> {
    let tolerance = (units * FLATNESS_EM).max(0.001);
    let mut rings: Vec<Vec<[f64; 2]>> = Vec::with_capacity(contours.len());
    let mut flat_points = 0usize;
    for contour in contours {
        let ring = flatten_contour(contour, tolerance, budget)?;
        if ring.len() > MAX_POINTS_PER_GLYPH {
            return None;
        }
        flat_points = flat_points.checked_add(ring.len())?;
        if flat_points > MAX_FLAT_POINTS_PER_GLYPH {
            return None;
        }
        if signed_area(&ring).abs() <= 1e-8 {
            return None;
        }
        let mut seen: HashMap<(u64, u64), ()> = HashMap::with_capacity(ring.len());
        for p in &ring {
            let key = (
                if p[0] == 0.0 { 0.0f64 } else { p[0] }.to_bits(),
                if p[1] == 0.0 { 0.0f64 } else { p[1] }.to_bits(),
            );
            if seen.insert(key, ()).is_some() {
                return None;
            }
        }
        rings.push(ring);
    }
    let count = rings.len();
    let areas: Vec<f64> = rings.iter().map(|r| signed_area(r)).collect();
    let mut depths = vec![0usize; count];
    let mut parents: Vec<Option<usize>> = vec![None; count];
    for i in 0..count {
        let sample = rings[i][0];
        let mut parent: Option<(usize, f64)> = None;
        let mut depth = 0usize;
        for j in 0..count {
            if i == j {
                continue;
            }
            budget.work(rings[j].len())?;
            let contained = point_in_ring(sample, &rings[j])?;
            if contained {
                let area = areas[j].abs();
                if area <= areas[i].abs() {
                    return None;
                }
                depth += 1;
                if parent.is_none_or(|(_, best)| area < best) {
                    parent = Some((j, area));
                }
            }
        }
        depths[i] = depth;
        parents[i] = parent.map(|(j, _)| j);
    }
    for (i, ring) in rings.iter_mut().enumerate() {
        let want_positive = depths[i].is_multiple_of(2);
        if (areas[i] > 0.0) != want_positive {
            ring.reverse();
        }
    }
    let mut points: Vec<[f64; 2]> = Vec::new();
    let mut ring_ids: Vec<Vec<usize>> = Vec::with_capacity(count);
    for ring in &rings {
        let mut ids = Vec::with_capacity(ring.len());
        for &p in ring {
            let id = points.len();
            points.push([p[0] * scale + cursor, p[1] * scale]);
            ids.push(id);
        }
        ring_ids.push(ids);
    }
    let mut triangles = Vec::new();
    for i in 0..count {
        if !depths[i].is_multiple_of(2) {
            continue;
        }
        let mut holes: Vec<Vec<usize>> = Vec::new();
        for j in 0..count {
            if parents[j] == Some(i) {
                holes.push(ring_ids[j].clone());
            }
        }
        let tris = triangulate_group(&ring_ids[i], &holes, &points, budget)?;
        triangles.extend_from_slice(&tris);
    }
    Some(GlyphGeom {
        points,
        rings: ring_ids,
        triangles,
    })
}

fn edge_is_clear(h: [f64; 2], m: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let shares_h = same_point(a, h) || same_point(b, h);
    let shares_m = same_point(a, m) || same_point(b, m);
    if shares_h || shares_m {
        let shared = if shares_h { h } else { m };
        let other = if same_point(a, shared) { b } else { a };
        if orient(h, m, other).abs() <= 1e-8 {
            return false;
        }
        return true;
    }
    !segments_intersect(h, m, a, b)
}

fn segment_is_clear(
    h: [f64; 2],
    m: [f64; 2],
    poly: &[PolyPoint],
    holes: &[Vec<usize>],
    current_hole: &[usize],
    points: &[[f64; 2]],
    budget: &mut Budget,
) -> Option<bool> {
    let mid = [(h[0] + m[0]) * 0.5, (h[1] + m[1]) * 0.5];
    let poly_pts: Vec<[f64; 2]> = poly.iter().map(|v| v.p).collect();
    budget.work(poly.len())?;
    if point_in_ring(mid, &poly_pts) != Some(true) {
        return Some(false);
    }
    let n = poly.len();
    for i in 0..n {
        budget.work(1)?;
        if !edge_is_clear(h, m, poly[i].p, poly[(i + 1) % n].p) {
            return Some(false);
        }
    }
    for hole in holes
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(current_hole))
    {
        let len = hole.len();
        for i in 0..len {
            budget.work(1)?;
            let a = points[hole[i]];
            let b = points[hole[(i + 1) % len]];
            if !edge_is_clear(h, m, a, b) {
                return Some(false);
            }
        }
    }
    Some(true)
}

fn triangulate_group(
    outer: &[usize],
    holes: &[Vec<usize>],
    points: &[[f64; 2]],
    budget: &mut Budget,
) -> Option<Vec<[usize; 3]>> {
    if outer.len() < 3 {
        return None;
    }
    let mut poly: Vec<PolyPoint> = outer
        .iter()
        .map(|&id| PolyPoint { p: points[id], id })
        .collect();
    let mut remaining: Vec<Vec<usize>> = holes.to_vec();
    remaining.sort_by(|a, b| {
        let ax = a
            .iter()
            .map(|&id| points[id][0])
            .fold(f64::NEG_INFINITY, f64::max);
        let bx = b
            .iter()
            .map(|&id| points[id][0])
            .fold(f64::NEG_INFINITY, f64::max);
        bx.total_cmp(&ax)
    });
    while !remaining.is_empty() {
        let hole = remaining.remove(0);
        let mut hi = 0usize;
        for i in 1..hole.len() {
            let p = points[hole[i]];
            let best = points[hole[hi]];
            if p[0] > best[0] || (p[0] == best[0] && p[1] > best[1]) {
                hi = i;
            }
        }
        let h = points[hole[hi]];
        let mut candidates: Vec<usize> = (0..poly.len())
            .filter(|&i| !same_point(poly[i].p, h))
            .collect();
        candidates.sort_by(|&a, &b| {
            let da = (poly[a].p[0] - h[0]).powi(2) + (poly[a].p[1] - h[1]).powi(2);
            let db = (poly[b].p[0] - h[0]).powi(2) + (poly[b].p[1] - h[1]).powi(2);
            da.total_cmp(&db)
        });
        let mut bridge = None;
        for &mi in &candidates {
            budget.work(1)?;
            let m = poly[mi].p;
            if segment_is_clear(h, m, &poly, &remaining, &hole, points, budget)? {
                bridge = Some(mi);
                break;
            }
        }
        let mi = bridge?;
        let mut seq = Vec::with_capacity(hole.len() + 1);
        seq.extend_from_slice(&hole[hi..]);
        seq.extend_from_slice(&hole[..hi]);
        seq.push(hole[hi]);
        let mut next_poly = Vec::with_capacity(poly.len() + seq.len());
        next_poly.extend_from_slice(&poly[..=mi]);
        for &id in &seq {
            next_poly.push(PolyPoint { p: points[id], id });
        }
        next_poly.extend_from_slice(&poly[mi..]);
        poly = next_poly;
    }
    ear_clip(&poly, budget)
}

fn point_in_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let eps = 1e-9;
    orient(a, b, p) >= -eps && orient(b, c, p) >= -eps && orient(c, a, p) >= -eps
}

fn ear_clip(poly: &[PolyPoint], budget: &mut Budget) -> Option<Vec<[usize; 3]>> {
    if poly.len() < 3 {
        return None;
    }
    let mut ring: Vec<usize> = (0..poly.len()).collect();
    let mut triangles = Vec::with_capacity(poly.len() - 2);
    let mut cursor = 0usize;
    while ring.len() > 3 {
        let n = ring.len();
        let mut ear = None;
        for step in 0..n {
            budget.work(1)?;
            let j = (cursor + step) % n;
            let ia = ring[(j + n - 1) % n];
            let ib = ring[j];
            let ic = ring[(j + 1) % n];
            let a = poly[ia].p;
            let b = poly[ib].p;
            let c = poly[ic].p;
            if orient(a, b, c) <= 1e-9 {
                continue;
            }
            let mut blocked = false;
            for &q in &ring {
                budget.work(1)?;
                // Hole bridges repeat vertex IDs. Other points on the
                // diagonal block the ear to avoid leaving a T junction.
                if [ia, ib, ic].iter().any(|&j| poly[j].id == poly[q].id) {
                    continue;
                }
                if point_in_triangle(poly[q].p, a, b, c) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                ear = Some(j);
                triangles.push([poly[ia].id, poly[ib].id, poly[ic].id]);
                break;
            }
        }
        let j = ear?;
        ring.remove(j);
        cursor = j % ring.len();
    }
    let ia = ring[0];
    let ib = ring[1];
    let ic = ring[2];
    if orient(poly[ia].p, poly[ib].p, poly[ic].p) <= 1e-9 {
        return None;
    }
    triangles.push([poly[ia].id, poly[ib].id, poly[ic].id]);
    Some(triangles)
}

fn packed_font<'a>(vfont: Value<'a>) -> Option<&'a [u8]> {
    if vfont.ty() != "VFont" {
        return None;
    }
    let packed = vfont.follow("packedfile")?;
    if packed.ty() != "PackedFile" {
        return None;
    }
    let size = usize::try_from(packed.int("size")).ok()?;
    if size == 0 || size > MAX_FONT_BYTES {
        return None;
    }
    packed.data("data")?.get(..size)
}

fn curve_value<'a>(file: &'a Blend<'_>, old: u64) -> Option<Value<'a>> {
    let value = file.get(old)?;
    if value.ty() == "Curve" {
        Some(value)
    } else if value.ty() == "Object" && value.int("type") == 4 {
        let data = value.ptr("data");
        let curve = file.get(data)?;
        (curve.ty() == "Curve").then_some(curve)
    } else {
        None
    }
}

/// Tessellate a text object's packed TrueType font into a mesh.
///
/// `old` may be a `Curve` (FONT) ID block or an `Object` whose data is one.
/// Only explicitly supported simple cases produce a mesh; missing packed font
/// data, unsupported tables/features, malformed fonts and budget overflows
/// return `None`.
pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
    let curve = curve_value(file, old)?;
    let font_value = curve.follow("vfont")?;
    if font_value.ty() == "VFont" {
        let filepath = if font_value.field("filepath").is_some() {
            font_value.string("filepath")
        } else {
            font_value.string("name")
        };
        let builtin = matches!(filepath, "<builtin>" | ".Bfont");
        if builtin && packed_font(font_value).is_none() {
            let mut mesh = bfont::tessellate(curve)?;
            mesh.old = old;
            mesh.name = curve.id_name().to_owned();
            return Some(mesh);
        }
    }
    let data = packed_font(font_value)?;
    let font = Font::parse(data)?;

    let bevel = curve
        .field("ext2")
        .map_or(0.0, |_| f64::from(curve.float("ext2")));
    if !bevel.is_finite() || bevel != 0.0 {
        return None;
    }
    let extrude = curve
        .field("ext1")
        .map_or(0.0, |_| f64::from(curve.float("ext1")));
    if !extrude.is_finite() || extrude < 0.0 {
        return None;
    }
    let size = curve
        .field("fsize")
        .map_or(1.0, |_| f64::from(curve.float("fsize")));
    if !size.is_finite() || size <= 0.0 {
        return None;
    }
    let spacing = curve
        .field("spacing")
        .map_or(1.0, |_| f64::from(curve.float("spacing")));
    if !spacing.is_finite() || spacing < 0.0 {
        return None;
    }
    let wordspace = curve
        .field("wordspace")
        .map_or(1.0, |_| f64::from(curve.float("wordspace")));
    if !wordspace.is_finite() || wordspace < 0.0 {
        return None;
    }
    let spacemode = curve.int("spacemode");
    if !(0..=2).contains(&spacemode) {
        return None;
    }
    let align_y = if curve.field("align_y").is_some() {
        curve.int("align_y")
    } else {
        1
    };
    if !(0..=4).contains(&align_y) {
        return None;
    }

    let str_ptr = curve.data("str")?;
    let len = usize::try_from(curve.int("len_bytes").max(curve.int("len"))).ok()?;
    if len > MAX_TEXT_BYTES {
        return None;
    }
    let raw = if len == 0 {
        let n = str_ptr
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(str_ptr.len());
        str_ptr.get(..n)?
    } else {
        str_ptr.get(..len)?
    };
    let text_bytes = match raw.iter().position(|&b| b == 0) {
        Some(end) => raw.get(..end)?,
        None => raw,
    };
    let text = std::str::from_utf8(text_bytes).ok()?;
    if text.is_empty() || text.chars().count() > MAX_CHARS {
        return None;
    }
    for ch in text.chars() {
        if ch.is_control() || ch == '\t' || ch == '\r' || ch == '\n' {
            return None;
        }
    }

    let scale = size / font.height;
    let mut budget = Budget::new();
    let mut glyphs: Vec<GlyphGeom> = Vec::new();
    let mut cursor = 0.0f64;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    for ch in text.chars() {
        let cp = ch as u32;
        let gid = font.cmap.lookup(cp)?;
        if gid >= font.num_glyphs {
            return None;
        }
        let contours = font.glyph(gid, &mut budget)?;
        let advance = f64::from(font.advance(gid)?);
        if !contours.is_empty() {
            let geom = build_glyph_geom(&contours, font.units, scale, cursor, &mut budget)?;
            for p in &geom.points {
                if !p[0].is_finite() || !p[1].is_finite() {
                    return None;
                }
                min_x = min_x.min(p[0]);
                min_y = min_y.min(p[1]);
            }
            glyphs.push(geom);
        }
        let factor = if ch == ' ' { wordspace } else { 1.0 };
        let advance = advance * scale * factor;
        cursor += if spacing < 1. {
            advance * spacing
        } else {
            advance + 0.5 * size * (spacing - 1.)
        };
        if !cursor.is_finite() {
            return None;
        }
    }
    if glyphs.is_empty() || !min_x.is_finite() || !min_y.is_finite() {
        return None;
    }
    let shift_x = match spacemode {
        0 => 0.0,
        1 => -cursor * 0.5,
        2 => -cursor,
        _ => return None,
    };
    let shift_y = match align_y {
        0 | 3 => 0.,
        1 => -font.ascent * scale,
        2 => (font.descent - font.ascent) * scale * 0.5,
        4 => font.descent * scale,
        _ => return None,
    };
    let shift_x = shift_x + f64::from(curve.float("xof"));
    let shift_y = shift_y + f64::from(curve.float("yof"));
    if !shift_x.is_finite() || !shift_y.is_finite() {
        return None;
    }

    let extrude_f32 = extrude as f32;
    if !extrude_f32.is_finite() || extrude_f32 < 0.0 {
        return None;
    }
    let extruded = extrude_f32 > 0.0;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<([usize; 4], u8)> = Vec::new();
    for geom in &glyphs {
        let count = geom.points.len();
        let add_vertices = if extruded {
            count.checked_mul(2)?
        } else {
            count
        };
        if positions.len().checked_add(add_vertices)? > MAX_VERTICES {
            return None;
        }
        let mut front = Vec::with_capacity(count);
        let mut back = Vec::with_capacity(count);
        for p in &geom.points {
            let x = (p[0] + shift_x) as f32;
            let y = (p[1] + shift_y) as f32;
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            let fi = positions.len();
            positions.push([x, y, if extruded { extrude_f32 } else { 0.0 }]);
            front.push(fi);
            if extruded {
                let bi = positions.len();
                positions.push([x, y, -extrude_f32]);
                back.push(bi);
            }
        }
        let side_count: usize = if extruded {
            geom.rings.iter().map(|r| r.len()).sum()
        } else {
            0
        };
        let cap_count = geom.triangles.len() * if extruded { 2 } else { 1 };
        let face_add = cap_count.checked_add(side_count)?;
        if faces.len().checked_add(face_add)? > MAX_FACES {
            return None;
        }
        for tri in &geom.triangles {
            let [a, b, c] = *tri;
            if a == b || b == c || a == c {
                return None;
            }
            faces.push(([front[a], front[b], front[c], 0], 3));
            if extruded {
                faces.push(([back[a], back[c], back[b], 0], 3));
            }
        }
        if extruded {
            for ring in &geom.rings {
                for i in 0..ring.len() {
                    let a = ring[i];
                    let b = ring[(i + 1) % ring.len()];
                    if a == b {
                        continue;
                    }
                    faces.push(([front[a], back[a], back[b], front[b]], 4));
                }
            }
        }
    }
    if positions.is_empty() || faces.is_empty() {
        return None;
    }

    let face_count = faces.len();
    let mut corner_verts = Vec::new();
    let mut corner_edges = Vec::new();
    let mut face_offsets = Vec::with_capacity(face_count + 1);
    face_offsets.push(0);
    let mut edge_lookup: HashMap<(u32, u32), i32> = HashMap::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    for &(v, n) in &faces {
        for k in 0..n as usize {
            let a = v[k] as i32;
            let b = v[(k + 1) % n as usize] as i32;
            corner_verts.push(a);
            let key = if a < b {
                (a as u32, b as u32)
            } else {
                (b as u32, a as u32)
            };
            let edge = if let Some(&idx) = edge_lookup.get(&key) {
                idx
            } else {
                let idx = edges.len() as i32;
                edges.push([key.0 as i32, key.1 as i32]);
                edge_lookup.insert(key, idx);
                idx
            };
            corner_edges.push(edge);
        }
        face_offsets.push(corner_verts.len() as i32);
    }

    let mut acc = vec![[0.0f64; 3]; positions.len()];
    for &(v, n) in &faces {
        let n = n as usize;
        let base = positions[v[0]];
        let mut normal = [0.0f64; 3];
        for i in 1..n - 1 {
            let a = positions[v[i]];
            let b = positions[v[i + 1]];
            let ax = f64::from(a[0]) - f64::from(base[0]);
            let ay = f64::from(a[1]) - f64::from(base[1]);
            let az = f64::from(a[2]) - f64::from(base[2]);
            let bx = f64::from(b[0]) - f64::from(base[0]);
            let by = f64::from(b[1]) - f64::from(base[1]);
            let bz = f64::from(b[2]) - f64::from(base[2]);
            normal[0] += ay * bz - az * by;
            normal[1] += az * bx - ax * bz;
            normal[2] += ax * by - ay * bx;
        }
        for &index in &v[..n] {
            for k in 0..3 {
                acc[index][k] += normal[k];
            }
        }
    }
    let normals = acc
        .into_iter()
        .map(|v| {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len > 0.0 && len.is_finite() {
                [
                    (v[0] / len) as f32,
                    (v[1] / len) as f32,
                    (v[2] / len) as f32,
                ]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    let edge_count = edges.len();
    Some(Mesh {
        old,
        name: curve.id_name().to_owned(),
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        material_indices: vec![0; face_count],
        sharp_face: vec![false; face_count],
        sharp_edge: vec![false; edge_count],
        normals,
        ..Mesh::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_remains_open_after_outline_tessellation() {
        let points = [
            [0., 0.],
            [4., 0.],
            [4., 5.],
            [0., 5.],
            [1., 1.],
            [1., 4.],
            [3., 4.],
            [3., 1.],
        ];
        let tris = triangulate_group(
            &[0, 1, 2, 3],
            &[vec![4, 5, 6, 7]],
            &points,
            &mut Budget::new(),
        )
        .unwrap();
        let mut area = 0.;
        for [a, b, c] in tris {
            let twice = orient(points[a], points[b], points[c]);
            assert!(twice > 0.);
            area += twice * 0.5;
            assert!(!point_in_triangle(
                [2., 2.5],
                points[a],
                points[b],
                points[c]
            ));
        }
        assert_eq!(area, 14.);
    }
}
