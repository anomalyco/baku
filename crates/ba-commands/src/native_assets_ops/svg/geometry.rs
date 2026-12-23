//! SVG path data and the shape outlines, ported from `import_svg.SVGPathData`,
//! `SVGPathParser` and the geometry classes' coordinate arithmetic.
//!
//! The parser keeps the stock importer's behaviour exactly, including the cases it handles in
//! unusual ways: an implicit close on MoveTo for filled paths, the last handle rules when a path
//! returns to its first point, and the arc flattening formula's constants.

use std::f64::consts::PI;

use super::util::check_points_equal;

/// The most curve points a single path may produce. Arc flattening turns one command into
/// hundreds of points, and the tokenizer accepts any number of repeated argument groups, so a
/// small file can ask for an unbounded outline. The importer's overall point budget (including
/// `<use>` expansion) is enforced again at creation time.
pub const MAX_PATH_POINTS: usize = 2_000_000;

/// A bezier control point as the importer stores it before Blender sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct SvgPoint {
    pub x: f64,
    pub y: f64,
    pub handle_left: Option<(f64, f64)>,
    pub handle_left_type: &'static str,
    pub handle_right: Option<(f64, f64)>,
    pub handle_right_type: &'static str,
}

/// One spline's points and whether the path closes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Spline {
    pub points: Vec<SvgPoint>,
    pub closed: bool,
}

impl Spline {
    /// The closing-handle fix-up the stock importer applies to a closed spline before creating
    /// it, so a free first handle and a vector last handle meet at the seam.
    pub fn fix_up_closing_handles(&mut self) {
        if !self.closed || self.points.len() < 2 {
            return;
        }
        let first = &self.points[0];
        let last = self.points.last().unwrap();
        if first.handle_left_type == "FREE" && last.handle_right_type == "VECTOR" {
            let last = self.points.last_mut().unwrap();
            last.handle_right_type = "FREE";
            last.handle_right = Some((last.x, last.y));
        }
        let first = &self.points[0];
        let last = self.points.last().unwrap();
        if last.handle_right_type == "FREE" && first.handle_left_type == "VECTOR" {
            let first = &mut self.points[0];
            first.handle_left_type = "FREE";
            first.handle_left = Some((first.x, first.y));
        }
    }
}

/// The most tokens one path's 'd' attribute may produce.
///
/// Tokens borrow their spelling from the attribute, so the cost is the slice header, not an
/// owned string; the cap still bounds that table and is checked while scanning, before the
/// parser's point budget would reject the path much later.
const MAX_PATH_TOKENS: usize = 4_000_000;

/// `SVGPathData`: the tokens of a 'd' attribute (commands and arguments as slices of it).
///
/// The tokens borrow from the attribute: a 'd' value of a few megabytes would otherwise
/// allocate one owned `String` per number before any point-limit check ran.
struct PathData<'a> {
    tokens: Vec<&'a str>,
    index: usize,
}

fn is_command(byte: u8) -> bool {
    matches!(
        byte,
        b'm' | b'l'
            | b'h'
            | b'v'
            | b'c'
            | b's'
            | b'q'
            | b't'
            | b'a'
            | b'z'
            | b'M'
            | b'L'
            | b'H'
            | b'V'
            | b'C'
            | b'S'
            | b'Q'
            | b'T'
            | b'A'
            | b'Z'
    )
}

impl<'a> PathData<'a> {
    fn new(d: &'a str) -> Result<Self, String> {
        let bytes = d.as_bytes();
        let n = bytes.len();
        let mut tokens: Vec<&'a str> = Vec::new();
        let mut current_command = 0u8;
        let mut arg_index = 1u32;
        let mut i = 0usize;
        while i < n {
            let c = bytes[i];
            if c == b' ' || c == b',' || c == b'\t' {
                // separator
            } else if is_command(c) {
                if tokens.len() >= MAX_PATH_TOKENS {
                    return Err(format!(
                        "SVG path data has more than the {MAX_PATH_TOKENS} token limit"
                    ));
                }
                tokens.push(&d[i..i + 1]);
                current_command = c;
                arg_index = 1;
            } else if c == b'-' || c == b'.' || c.is_ascii_digit() {
                // Arc flags are single characters and may touch the next argument.
                let (token, last_char) = if current_command.eq_ignore_ascii_case(&b'a')
                    && matches!(arg_index % 7, 4 | 5)
                {
                    (&d[i..i + 1], i + 1)
                } else {
                    super::util::read_float_span(d, i)?
                };
                if tokens.len() >= MAX_PATH_TOKENS {
                    return Err(format!(
                        "SVG path data has more than the {MAX_PATH_TOKENS} token limit"
                    ));
                }
                arg_index += 1;
                tokens.push(token);
                i = last_char;
                continue;
            }
            i += 1;
        }
        Ok(Self { tokens, index: 0 })
    }

    fn eof(&self) -> bool {
        self.index >= self.tokens.len()
    }

    /// The current token, borrowed from the 'd' attribute rather than from `self`, so a caller
    /// can keep it across a mutable borrow of the parser.
    fn cur(&self) -> Option<&'a str> {
        self.tokens.get(self.index).copied()
    }

    fn lookup_next(&self) -> Option<&'a str> {
        self.tokens.get(self.index).copied()
    }

    fn next(&mut self) -> Option<&'a str> {
        let token = self.tokens.get(self.index).copied()?;
        self.index += 1;
        Some(token)
    }

    fn next_coord(&mut self) -> Result<f64, String> {
        let token = self
            .next()
            .ok_or_else(|| "SVG path data ends in the middle of a command".to_owned())?;
        let value = token
            .parse::<f64>()
            .map_err(|_| format!("Invalid path coordinate '{token}'"))?;
        if !value.is_finite() {
            return Err(format!("Non-finite path coordinate '{token}'"));
        }
        Ok(value)
    }
}

fn is_alpha(token: &str) -> bool {
    token.len() == 1 && token.as_bytes()[0].is_ascii_alphabetic()
}

/// `SVGPathParser`: turns a path's 'd' data into spline outlines.
pub struct PathParser<'a> {
    data: PathData<'a>,
    point: Option<(f64, f64)>,
    handle: Option<(f64, f64)>,
    splines: Vec<Spline>,
    spline: Option<usize>,
    points: usize,
    use_fill: bool,
}

impl<'a> PathParser<'a> {
    pub fn new(d: &'a str, use_fill: bool) -> Result<Self, String> {
        Ok(Self {
            data: PathData::new(d)?,
            point: None,
            handle: None,
            splines: Vec::new(),
            spline: None,
            points: 0,
            use_fill,
        })
    }

    /// The path's current point. Stock reads it without a check, so a path that starts with a
    /// drawing command raises `AttributeError` there; here it is a clean parse error instead of
    /// a panic (`unwrap` on `None`).
    fn current(&self, command: &str) -> Result<(f64, f64), String> {
        self.point.ok_or_else(|| {
            format!("SVG path data uses '{command}' before a moveto command establishes a point")
        })
    }

    fn coord_pair(&mut self, relative: bool) -> Result<(f64, f64), String> {
        let mut x = self.data.next_coord()?;
        let mut y = self.data.next_coord()?;
        if relative && let Some(point) = self.point {
            x += point.0;
            y += point.1;
        }
        if !x.is_finite() || !y.is_finite() {
            return Err("SVG path data has a non-finite coordinate".into());
        }
        Ok((x, y))
    }

    #[allow(clippy::too_many_arguments)]
    fn append_point(
        &mut self,
        x: f64,
        y: f64,
        handle_left: Option<(f64, f64)>,
        handle_left_type: &'static str,
        handle_right: Option<(f64, f64)>,
        handle_right_type: &'static str,
    ) -> Result<(), String> {
        let finite = |point: (f64, f64)| point.0.is_finite() && point.1.is_finite();
        if !x.is_finite()
            || !y.is_finite()
            || handle_left.is_some_and(|handle| !finite(handle))
            || handle_right.is_some_and(|handle| !finite(handle))
        {
            return Err("SVG path data has a non-finite coordinate".into());
        }
        let index = match self.spline {
            Some(index) => index,
            None => {
                self.splines.push(Spline {
                    points: Vec::new(),
                    closed: false,
                });
                self.spline = Some(self.splines.len() - 1);
                self.splines.len() - 1
            }
        };
        if let Some(first) = self.splines[index].points.first() {
            if check_points_equal((first.x, first.y), (x, y)) {
                let first = &mut self.splines[index].points[0];
                if handle_left.is_some() {
                    first.handle_left = handle_left;
                    first.handle_left_type = "FREE";
                }
                if handle_left_type != "VECTOR" {
                    first.handle_left_type = handle_left_type;
                }
                if self.data.eof()
                    || self
                        .data
                        .lookup_next()
                        .is_some_and(|token| token.eq_ignore_ascii_case("m"))
                {
                    self.splines[index].closed = true;
                }
                return Ok(());
            }
            if let Some(last) = self.splines[index].points.last_mut()
                && last.handle_right_type == "VECTOR"
                && handle_left_type == "FREE"
            {
                last.handle_right = Some((last.x, last.y));
                last.handle_right_type = "FREE";
            }
        }
        let (handle_left, handle_left_type) = if self.splines[index]
            .points
            .last()
            .is_some_and(|last| last.handle_right_type == "FREE")
            && handle_left_type == "VECTOR"
        {
            (Some((x, y)), "FREE")
        } else {
            (handle_left, handle_left_type)
        };
        if self.points >= MAX_PATH_POINTS {
            return Err(format!(
                "SVG path data has more than the {MAX_PATH_POINTS} point limit"
            ));
        }
        self.points += 1;
        self.splines[index].points.push(SvgPoint {
            x,
            y,
            handle_left,
            handle_left_type,
            handle_right,
            handle_right_type,
        });
        Ok(())
    }

    fn update_handle(
        &mut self,
        handle: Option<(f64, f64)>,
        handle_type: Option<&'static str>,
    ) -> Result<(), String> {
        let Some(spline) = self.spline else {
            return Ok(());
        };
        let Some(point) = self.splines[spline].points.last_mut() else {
            return Ok(());
        };
        if let Some(handle_type) = handle_type {
            point.handle_right_type = handle_type;
        }
        if let Some(handle) = handle {
            if !handle.0.is_finite() || !handle.1.is_finite() {
                return Err("SVG path data has a non-finite handle".into());
            }
            point.handle_right = Some(handle);
        }
        Ok(())
    }

    fn move_to(&mut self, code: &str) -> Result<(), String> {
        let relative = code.chars().next().is_some_and(char::is_lowercase);
        let (x, y) = self.coord_pair(relative)?;
        self.spline = None;
        self.point = Some((x, y));
        let mut cur = self.data.cur();
        while let Some(token) = cur {
            if is_alpha(token) {
                break;
            }
            let (x, y) = self.coord_pair(relative)?;
            if self.spline.is_none() {
                let point = self.current(code)?;
                self.append_point(point.0, point.1, None, "VECTOR", None, "VECTOR")?;
            }
            self.append_point(x, y, None, "VECTOR", None, "VECTOR")?;
            self.point = Some((x, y));
            cur = self.data.cur();
        }
        self.handle = None;
        Ok(())
    }

    fn line_to(&mut self, code: &str) -> Result<(), String> {
        let c = code.to_ascii_lowercase();
        let mut cur = self.data.cur();
        while let Some(token) = cur {
            if is_alpha(token) {
                break;
            }
            let (cx, cy) = self.current(code)?;
            let (x, y) = match c.as_str() {
                "l" => self.coord_pair(code == "l")?,
                "h" => {
                    let mut x = self.data.next_coord()?;
                    let y = cy;
                    if code == "h" {
                        x += cx;
                    }
                    (x, y)
                }
                _ => {
                    let x = cx;
                    let mut y = self.data.next_coord()?;
                    if code == "v" {
                        y += cy;
                    }
                    (x, y)
                }
            };
            if self.spline.is_none() {
                self.append_point(cx, cy, None, "VECTOR", None, "VECTOR")?;
            }
            self.append_point(x, y, None, "VECTOR", None, "VECTOR")?;
            self.point = Some((x, y));
            cur = self.data.cur();
        }
        self.handle = None;
        Ok(())
    }

    fn curve_to_cs(&mut self, code: &str) -> Result<(), String> {
        let c = code.to_ascii_lowercase();
        let relative = code.chars().next().is_some_and(char::is_lowercase);
        let mut cur = self.data.cur();
        while let Some(token) = cur {
            if is_alpha(token) {
                break;
            }
            let point = self.current(code)?;
            let (x1, y1) = if c == "c" {
                self.coord_pair(relative)?
            } else if let Some(handle) = self.handle {
                (
                    point.0 + (point.0 - handle.0),
                    point.1 + (point.1 - handle.1),
                )
            } else {
                point
            };
            let (x2, y2) = self.coord_pair(relative)?;
            let (x, y) = self.coord_pair(relative)?;
            if self.spline.is_none() {
                self.append_point(
                    point.0,
                    point.1,
                    Some(point),
                    "FREE",
                    Some((x1, y1)),
                    "FREE",
                )?;
            } else {
                self.update_handle(Some((x1, y1)), Some("FREE"))?;
            }
            self.append_point(x, y, Some((x2, y2)), "FREE", Some((x, y)), "FREE")?;
            self.point = Some((x, y));
            self.handle = Some((x2, y2));
            cur = self.data.cur();
        }
        Ok(())
    }

    fn curve_to_qt(&mut self, code: &str) -> Result<(), String> {
        let c = code.to_ascii_lowercase();
        let relative = code.chars().next().is_some_and(char::is_lowercase);
        let mut cur = self.data.cur();
        while let Some(token) = cur {
            if is_alpha(token) {
                break;
            }
            let point = self.current(code)?;
            let (x1, y1) = if c == "q" {
                self.coord_pair(relative)?
            } else if let Some(handle) = self.handle {
                (
                    point.0 + (point.0 - handle.0),
                    point.1 + (point.1 - handle.1),
                )
            } else {
                point
            };
            let (x, y) = self.coord_pair(relative)?;
            if !check_points_equal((x, y), point) {
                if self.spline.is_none() {
                    self.append_point(point.0, point.1, Some(point), "FREE", Some(point), "FREE")?;
                }
                self.append_point(x, y, Some((x1, y1)), "FREE", Some((x, y)), "FREE")?;
            }
            self.point = Some((x, y));
            self.handle = Some((x1, y1));
            cur = self.data.cur();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_arc(
        &mut self,
        rx: f64,
        ry: f64,
        ang: f64,
        fa: f64,
        fs: f64,
        x: f64,
        y: f64,
    ) -> Result<(), String> {
        let (cpx, cpy) = self.current("a")?;
        let rx = rx.abs();
        let ry = ry.abs();
        // Stock's `SVGPathData.arcTo` computes the `px` term of the endpoint-to-center
        // conversion and then accumulates only `rpy` (`rpx` is a literal 0), so the x radius
        // never takes part in the radius correction. That is the add-on's bug, not the SVG
        // spec's formula (which sums both terms); it is kept so coordinates match stock.
        let py = ((ang.cos() * (cpy - y) - ang.sin() * (cpx - x)) * 0.5)
            .abs()
            .powf(2.0);
        let mut rpy = 0.0;
        if ry.abs() > 0.0 {
            rpy = py / ry.powf(2.0);
        }
        let mut pl = rpy;
        let mut rx = rx;
        let mut ry = ry;
        if pl > 1.0 {
            pl = pl.sqrt();
            rx *= pl;
            ry *= pl;
        }
        let (mut carx, mut sarx, mut cary, mut sary) = (0.0, 0.0, 0.0, 0.0);
        if rx.abs() > 0.0 {
            carx = ang.cos() / rx;
            sarx = ang.sin() / rx;
        }
        if ry.abs() > 0.0 {
            cary = ang.cos() / ry;
            sary = ang.sin() / ry;
        }
        let x0 = carx * cpx + sarx * cpy;
        let y0 = -sary * cpx + cary * cpy;
        let x1 = carx * x + sarx * y;
        let y1 = -sary * x + cary * y;
        let d = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0);
        let mut sq = if d.abs() > 0.0 { 1.0 / d - 0.25 } else { -0.25 };
        if sq < 0.0 {
            sq = 0.0;
        }
        let mut sf = sq.sqrt();
        if fs == fa {
            sf = -sf;
        }
        let xc = 0.5 * (x0 + x1) - sf * (y1 - y0);
        let yc = 0.5 * (y0 + y1) + sf * (x1 - x0);
        let ang_0 = (y0 - yc).atan2(x0 - xc);
        let ang_1 = (y1 - yc).atan2(x1 - xc);
        let mut ang_arc = ang_1 - ang_0;
        if ang_arc < 0.0 && fs == 1.0 {
            ang_arc += 2.0 * PI;
        } else if ang_arc > 0.0 && fs == 0.0 {
            ang_arc -= 2.0 * PI;
        }
        let n_segs = (ang_arc.abs() * 2.0 / (PI * 0.5 + 0.001)).ceil() as i64;
        if n_segs < 0 {
            return Err("SVG arc produced an invalid segment count".into());
        }
        let segments = usize::try_from(n_segs).unwrap_or(usize::MAX);
        if self.points.saturating_add(segments) > MAX_PATH_POINTS {
            return Err(format!(
                "SVG path data has more than the {MAX_PATH_POINTS} point limit"
            ));
        }
        if self.spline.is_none() {
            self.append_point(cpx, cpy, Some((cpx, cpy)), "FREE", Some((cpx, cpy)), "FREE")?;
        }
        for i in 0..n_segs {
            let ang0 = ang_0 + i as f64 * ang_arc / n_segs as f64;
            let ang1 = ang_0 + (i + 1) as f64 * ang_arc / n_segs as f64;
            let ang_demi = 0.25 * (ang1 - ang0);
            let t = 2.66666 * ang_demi.sin() * ang_demi.sin() / (ang_demi * 2.0).sin();
            let x1 = xc + ang0.cos() - t * ang0.sin();
            let y1 = yc + ang0.sin() + t * ang0.cos();
            let x2 = xc + ang1.cos();
            let y2 = yc + ang1.sin();
            let x3 = x2 + t * ang1.sin();
            let y3 = y2 - t * ang1.cos();
            let coord1 = (
                (ang.cos() * rx) * x1 + (-ang.sin() * ry) * y1,
                (ang.sin() * rx) * x1 + (ang.cos() * ry) * y1,
            );
            let coord2 = (
                (ang.cos() * rx) * x3 + (-ang.sin() * ry) * y3,
                (ang.sin() * rx) * x3 + (ang.cos() * ry) * y3,
            );
            let coord3 = (
                (ang.cos() * rx) * x2 + (-ang.sin() * ry) * y2,
                (ang.sin() * rx) * x2 + (ang.cos() * ry) * y2,
            );
            self.update_handle(Some(coord1), Some("FREE"))?;
            self.append_point(
                coord3.0,
                coord3.1,
                Some(coord2),
                "FREE",
                Some(coord3),
                "FREE",
            )?;
        }
        Ok(())
    }

    fn curve_to_a(&mut self, code: &str) -> Result<(), String> {
        let relative = code.chars().next().is_some_and(char::is_lowercase);
        let mut cur = self.data.cur();
        while let Some(token) = cur {
            if is_alpha(token) {
                break;
            }
            let rx = self.next_float()?;
            let ry = self.next_float()?;
            let ang = self.next_float()? / 180.0 * PI;
            let fa = self.next_float()?;
            let fs = self.next_float()?;
            let (x, y) = self.coord_pair(relative)?;
            self.calc_arc(rx, ry, ang, fa, fs, x, y)?;
            self.point = Some((x, y));
            self.handle = None;
            cur = self.data.cur();
        }
        Ok(())
    }

    fn next_float(&mut self) -> Result<f64, String> {
        let token = self
            .data
            .next()
            .ok_or_else(|| "SVG path data ends in the middle of a command".to_owned())?;
        let value = token
            .parse::<f64>()
            .map_err(|_| format!("Invalid path number '{token}'"))?;
        if !value.is_finite() {
            return Err(format!("Non-finite path number '{token}'"));
        }
        Ok(value)
    }

    fn close(&mut self) {
        if let Some(index) = self.spline
            && let Some(first) = self.splines[index].points.first().cloned()
        {
            self.splines[index].closed = true;
            self.point = Some((first.x, first.y));
        }
    }

    fn close_implicitly(&mut self) {
        if let Some(index) = self.spline {
            self.splines[index].closed = true;
        }
    }

    pub fn parse(mut self) -> Result<Vec<Spline>, String> {
        let mut closed = false;
        while !self.data.eof() {
            let Some(code) = self.data.next() else {
                break;
            };
            let cmd = code;
            if !matches!(
                cmd,
                "M" | "m"
                    | "L"
                    | "l"
                    | "H"
                    | "h"
                    | "V"
                    | "v"
                    | "C"
                    | "c"
                    | "S"
                    | "s"
                    | "Q"
                    | "q"
                    | "T"
                    | "t"
                    | "A"
                    | "a"
                    | "Z"
                    | "z"
            ) {
                return Err(format!("Unknown path command: {code}"));
            }
            closed = matches!(cmd, "Z" | "z");
            if matches!(cmd, "M" | "m") && self.use_fill && !closed {
                self.close_implicitly();
            }
            match cmd {
                "M" | "m" => self.move_to(cmd)?,
                "L" | "l" | "H" | "h" | "V" | "v" => self.line_to(cmd)?,
                "C" | "c" | "S" | "s" => self.curve_to_cs(cmd)?,
                "Q" | "q" | "T" | "t" => self.curve_to_qt(cmd)?,
                "A" | "a" => self.curve_to_a(cmd)?,
                "Z" | "z" => self.close(),
                _ => unreachable!(),
            }
        }
        if self.use_fill && !closed {
            self.close_implicitly();
        }
        Ok(self.splines)
    }
}

/// A rectangle corner: its coordinate and, for a rounded corner, the outgoing handle.
pub type Corner = (f64, f64, Option<(f64, f64)>);

/// The stock importer's rectangle outline, with the third tuple member being the right handle
/// of a rounded corner.
pub fn rect_corners(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> (Vec<Corner>, bool) {
    if rx != 0.0 || ry != 0.0 {
        (
            vec![
                (x + rx, y, None),
                (x + w - rx, y, Some((x + w, y))),
                (x + w, y + ry, None),
                (x + w, y + h - ry, Some((x + w, y + h))),
                (x + w - rx, y + h, None),
                (x + rx, y + h, Some((x, y + h))),
                (x, y + h - ry, None),
                (x, y + ry, Some((x, y))),
            ],
            true,
        )
    } else {
        (
            vec![
                (x, y, None),
                (x + w, y, None),
                (x + w, y + h, None),
                (x, y + h, None),
            ],
            false,
        )
    }
}

/// An ellipse's four control points: coordinate, left handle, right handle.
pub fn ellipse_points(cx: f64, cy: f64, rx: f64, ry: f64) -> [[(f64, f64); 3]; 4] {
    [
        [
            (cx - rx, cy),
            (cx - rx, cy + ry * 0.552),
            (cx - rx, cy - ry * 0.552),
        ],
        [
            (cx, cy - ry),
            (cx - rx * 0.552, cy - ry),
            (cx + rx * 0.552, cy - ry),
        ],
        [
            (cx + rx, cy),
            (cx + rx, cy - ry * 0.552),
            (cx + rx, cy + ry * 0.552),
        ],
        [
            (cx, cy + ry),
            (cx + rx * 0.552, cy + ry),
            (cx - rx * 0.552, cy + ry),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(splines: &[Spline]) -> Vec<Vec<(f64, f64)>> {
        splines
            .iter()
            .map(|s| s.points.iter().map(|p| (p.x, p.y)).collect())
            .collect()
    }

    #[test]
    fn line_and_close() {
        let s = PathParser::new("M 0 0 L 10 0 L 10 10 Z", false)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(s.len(), 1);
        assert!(s[0].closed);
        assert_eq!(pts(&s)[0], vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]);
        assert_eq!(s[0].points[1].handle_left_type, "VECTOR");
    }

    #[test]
    fn implicit_close_on_move_when_filled() {
        let s = PathParser::new("M 0 0 L 10 0 M 20 20 L 30 30", true)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(s.len(), 2);
        assert!(s[0].closed);
        assert!(s[1].closed);
    }

    #[test]
    fn relative_commands_and_repeated_pairs() {
        let s = PathParser::new("m 1 2 3 4 l 5 6 h 7 v 8", false)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            pts(&s)[0],
            vec![
                (1.0, 2.0),
                (4.0, 6.0),
                (9.0, 12.0),
                (16.0, 12.0),
                (16.0, 20.0)
            ]
        );
    }

    #[test]
    fn cubic_and_smooth() {
        let s = PathParser::new("M 0 0 C 1 1 2 2 3 3 S 4 4 5 5", false)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(pts(&s)[0], vec![(0.0, 0.0), (3.0, 3.0), (5.0, 5.0)]);
        assert_eq!(s[0].points[1].handle_right, Some((4.0, 4.0)));
        assert_eq!(s[0].points[2].handle_left, Some((4.0, 4.0)));
    }

    #[test]
    fn quadratic() {
        let s = PathParser::new("M 0 0 Q 5 5 10 0 T 20 0", false)
            .unwrap()
            .parse()
            .unwrap();
        let p = pts(&s);
        assert_eq!(p[0][0], (0.0, 0.0));
        assert_eq!(p[0].last().unwrap(), &(20.0, 0.0));
    }

    #[test]
    fn arc_makes_bezier_segments() {
        let s = PathParser::new("M 0 0 A 5 5 0 0 1 10 0", false)
            .unwrap()
            .parse()
            .unwrap();
        let p = &pts(&s)[0];
        assert_eq!(p.first().unwrap(), &(0.0, 0.0));
        assert!((p.last().unwrap().0 - 10.0).abs() < 1e-12 && p.last().unwrap().1.abs() < 1e-12);
        assert!(s[0].points.len() > 2);
        assert_eq!(s[0].points[1].handle_left_type, "FREE");
    }

    #[test]
    fn unknown_command_is_an_error() {
        // A stray letter is skipped by the tokenizer (as stock's is); a leading number is a
        // command the parser does not know.
        assert!(PathParser::new("1 2", false).unwrap().parse().is_err());
        // A command with no arguments left is a no-op in stock too.
        assert!(PathParser::new("M 0 0 Q", false).unwrap().parse().is_ok());
    }

    #[test]
    fn repeated_move_does_not_append() {
        let s = PathParser::new("M 5 5 M 6 6", false)
            .unwrap()
            .parse()
            .unwrap();
        assert!(s.is_empty());
    }
}
