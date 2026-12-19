//! No session or registry lookup: these are local file transforms.
use crate::{CliError, Globals, out};
use anyhow::{Context, Result, bail, ensure};
use ba_imaging::texture::{self, Lighting, Mesh, PeriodHint, Region};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

const HELP: &str = r#"ba texture project MESH --views cameras.json --out DIR [--size 2048] [--material NAME] [--mask UV.png] [--gutter 12] [--delight] [--pbr]
ba texture delight IMAGE --out DIR [--strength 0.85] [--specular-suppress 0.6] [--pbr]
ba texture extract IMAGE (--quad x0,y0,x1,y1,x2,y2,x3,y3 | --box x0,y0,x1,y1) --out DIR [--size 1024|WxH] [--keep-aspect] [--tileable] [--period WxH|auto] [--meters-per-px F | --scale-points x1,y1,x2,y2,m] [--delight] [--pbr]
--pbr-out DIR means --out DIR --pbr. Lighting controls are in 0..1. EXIF orientation is applied on decode.
Quad: TL TR BR BL, pixel centres from top left of the oriented image. Box: TL BR.
Project: 512..4096, gutter 0..16. Static GLB (scene transforms, TEXCOORD_0), OBJ with vt or JSON:
{"positions":[[0,0,0],[1,0,0],[0,1,0]],"uvs":[[0,0],[1,0],[0,1]],"triangles":[[0,1,2]],"materials":["face"],"weights":[1,1,1]}
JSON: bottom-left UVs, zero-based CCW, optional per-face materials and per-vertex weights.
Use nonoverlapping UVs per selected material. All faces occlude. UV mask: grayscale at output size.
cameras.json: array, image and optional grayscale mask relative to JSON, mesh coordinates:
[{"image":"front.png","eye":[0,0,4],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}]
Replace ortho_width with "focal":[fx,fy] in pixels; optional "center":[cx,cy] from top-left image edge.
Or "auto_bbox":true for orthographic fit to nontransparent bounds. Supply photo masks to exclude other surfaces.
Writes albedo.png (sRGB; project alpha = bake footprint, RGB extends into gutters), project-only coverage.png
(measured confidence, zero for fills), and --pbr estimated normal (+Y), roughness, height and cavity PNGs (non-color).
Delight JSON reports source_size and exif_orientation.
Extract JSON reports source_size, exif_orientation, mean_srgb (0..1), source_px_per_texel, optional seam_mae (0..1 sRGB; --tileable) and tile_size_m.
Project JSON reports observed fraction of selected texels, split UV edge MAE (0..255 sRGB; null without pairs), and ms.
Code Mode (script.run with root): await ba.texture.delight({image:"photo.png",out:"mat",pbr:true});
See ba describe texture.project, texture.delight or texture.extract for dotted command parameters.
MCP: script_run (alias ba_script), or ba_exec {command:"texture.delight",params:{image:"/src/in.png",out:"/dst"}}.
"#;

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    if args.is_empty() || args.iter().any(|s| matches!(s.as_str(), "--help" | "-h")) {
        out::print_text(HELP);
        return 0;
    }
    match execute(args) {
        Ok(v) => {
            out::print_json(&v, globals.pretty);
            0
        }
        Err(e) => {
            let err = CliError::validation(format!("{e:#}")).with_hint("See ba texture --help.");
            out::print_error(&err, globals.pretty);
            err.exit
        }
    }
}

fn parse_size_arg(raw: &str, allow_rect: bool) -> Result<((u32, u32), bool)> {
    if let Some((w, h)) = raw.split_once(['x', 'X']) {
        ensure!(allow_rect, "project --size expects a single integer");
        let w: u32 = w.parse().context("invalid --size width")?;
        let h: u32 = h.parse().context("invalid --size height")?;
        return Ok(((w, h), true));
    }
    let n: u32 = raw.parse().context("invalid --size")?;
    Ok(((n, n), false))
}

fn parse_period_arg(raw: &str) -> Result<PeriodHint> {
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(PeriodHint::Auto);
    }
    let (px, py) = if let Some((w, h)) = raw.split_once(['x', 'X']) {
        (
            w.parse::<f64>().context("invalid --period width")?,
            h.parse::<f64>().context("invalid --period height")?,
        )
    } else {
        let n = raw.parse::<f64>().context("invalid --period")?;
        (n, n)
    };
    ensure!(
        px.is_finite() && py.is_finite() && (2.0..=4096.0).contains(&px) && (2.0..=4096.0).contains(&py),
        "--period values must be in 2..=4096"
    );
    Ok(PeriodHint::Fixed([px, py]))
}

fn execute(args: &[String]) -> Result<Value> {
    let start = Instant::now();
    let mut args = args.iter().map(String::as_str);
    let op = args.next().context("expected texture operation")?;
    ensure!(
        matches!(op, "project" | "extract" | "delight"),
        "unknown texture operation"
    );
    let mut src = None;
    let mut dir = None;
    let mut pbr = false;
    let mut lighting = op == "delight";
    let mut settings = Lighting::default();
    let mut tile = false;
    let mut period: Option<PeriodHint> = None;
    let mut keep_aspect = false;
    let mut meters_per_px: Option<f64> = None;
    let mut views = None;
    let mut material = None;
    let mut mask = None;
    let mut gutter = 12;
    let mut size = if op == "project" {
        (2048, 2048)
    } else {
        (1024, 1024)
    };
    let mut explicit_rect = false;
    let mut region = None;
    let mut flags = Vec::new();
    while let Some(flag) = args.next() {
        if !flag.starts_with('-') {
            ensure!(
                src.replace(Path::new(flag)).is_none(),
                "expected one input path"
            );
            continue;
        }
        ensure!(!flags.contains(&flag), "duplicate {flag}");
        flags.push(flag);
        let mut value = || {
            args.next()
                .filter(|s| !s.starts_with("--") && !s.is_empty())
                .with_context(|| format!("missing value for {flag}"))
        };
        match (op, flag) {
            (_, "--out" | "--pbr-out") => {
                ensure!(dir.is_none(), "supply one output directory");
                dir = Some(Path::new(value()?));
                pbr |= flag == "--pbr-out";
            }
            (_, "--pbr") => pbr = true,
            (_, "--delight") => lighting = true,
            (_, "--strength" | "--specular-suppress") => {
                let f = value()?.parse()?;
                ensure!((0.0..=1.).contains(&f), "expected {flag} in 0..1");
                if flag == "--strength" {
                    settings.strength = f
                } else {
                    settings.specular_suppress = f
                }
            }
            ("extract" | "project", "--size") => {
                let (parsed, rect) = parse_size_arg(value()?, op == "extract")?;
                size = parsed;
                explicit_rect = rect;
            }
            ("extract", "--keep-aspect") => keep_aspect = true,
            ("extract", "--tileable") => tile = true,
            ("extract", "--period") => period = Some(parse_period_arg(value()?)?),
            ("extract", "--meters-per-px") => {
                ensure!(
                    meters_per_px.is_none(),
                    "supply at most one of --meters-per-px or --scale-points"
                );
                let m: f64 = value()?.parse().context("invalid --meters-per-px")?;
                ensure!(m.is_finite() && m > 0.0, "--meters-per-px must be > 0");
                meters_per_px = Some(m);
            }
            ("extract", "--scale-points") => {
                ensure!(
                    meters_per_px.is_none(),
                    "supply at most one of --meters-per-px or --scale-points"
                );
                let vals = value()?
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .context("invalid --scale-points")?;
                let &[x1, y1, x2, y2, meters] = vals.as_slice() else {
                    bail!("expected --scale-points x1,y1,x2,y2,meters");
                };
                ensure!(
                    vals.iter().all(|v| v.is_finite()) && meters > 0.0,
                    "--scale-points values must be finite and meters > 0"
                );
                let dist = (x2 - x1).hypot(y2 - y1);
                ensure!(
                    dist.is_finite() && dist > 1e-6,
                    "--scale-points endpoints must be distinct finite points"
                );
                let mpp = meters / dist;
                ensure!(
                    mpp.is_finite() && mpp > 0.0,
                    "--scale-points physical scale out of finite range"
                );
                meters_per_px = Some(mpp);
            }
            ("extract", "--quad" | "--box") => {
                ensure!(region.is_none(), "choose one box or quad");
                let coords = value()?
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    coords.iter().all(|c| c.is_finite()),
                    "invalid {flag} coordinates"
                );
                region = Some(match (flag, coords.as_slice()) {
                    ("--quad", &[a, b, c, d, e, f, g, h]) => {
                        Region::Quad([[a, b], [c, d], [e, f], [g, h]])
                    }
                    ("--box", &[a, b, c, d]) => Region::Box([a, b, c, d]),
                    _ => bail!("invalid {flag} coordinates"),
                });
            }
            ("project", "--views") => views = Some(Path::new(value()?)),
            ("project", "--material") => material = Some(value()?),
            ("project", "--mask") => mask = Some(Path::new(value()?)),
            ("project", "--gutter") => gutter = value()?.parse()?,
            _ => bail!("unexpected texture {op} option {flag}"),
        }
    }
    ensure!(
        lighting
            || !flags
                .iter()
                .any(|s| matches!(*s, "--strength" | "--specular-suppress")),
        "lighting controls require --delight"
    );
    ensure!(
        !(keep_aspect && explicit_rect),
        "--keep-aspect cannot be combined with explicit WxH --size"
    );
    ensure!(period.is_none() || tile, "--period requires --tileable");
    let dir = dir.context("expected --out DIR or --pbr-out DIR")?;
    let src = src.context("expected input path")?;
    let mut receipt = json!({"operation":op,"output":dir});
    let mut coverage = None;
    let image = if op == "project" {
        let mesh = Mesh::load(src, material)?;
        let projected = texture::project(
            &mesh,
            views.context("expected --views")?,
            size.0,
            mask,
            lighting.then_some(settings),
            gutter,
        )?;
        receipt["coverage_pct"] = json!(projected.coverage_pct);
        receipt["seam_mae"] = json!(projected.seam_mae);
        coverage = Some(projected.coverage);
        projected.albedo
    } else {
        let decoded = texture::load_oriented(src)?;
        receipt["source_size"] = json!(decoded.image.dimensions());
        receipt["exif_orientation"] = json!(decoded.exif_orientation);
        let mut img = decoded.image;
        if op == "extract" {
            let (extracted, metrics) = texture::extract_region(
                &img,
                region.context("expected --quad or --box")?,
                size,
                keep_aspect,
            )?;
            let period_hint = period.unwrap_or_default();
            if tile {
                texture::validate_period(period_hint, extracted.dimensions())?;
            }
            img = extracted;
            if lighting {
                texture::delight(&mut img, settings);
            }
            let span_scale = if tile {
                let tm = texture::tile_with(&mut img, period_hint);
                receipt["seam_mae"] = json!(tm.seam_mae);
                tm.span_scale
            } else {
                [1.0, 1.0]
            };
            receipt["mean_srgb"] = json!(texture::mean_srgb(&img));
            receipt["source_px_per_texel"] = json!([
                metrics.source_px_per_texel[0] * span_scale[0],
                metrics.source_px_per_texel[1] * span_scale[1]
            ]);
            if let Some(mpp) = meters_per_px {
                let w_m = metrics.source_span[0] * span_scale[0] * mpp;
                let h_m = metrics.source_span[1] * span_scale[1] * mpp;
                ensure!(
                    w_m.is_finite() && w_m > 0.0 && h_m.is_finite() && h_m > 0.0,
                    "tile_size_m out of finite positive range"
                );
                receipt["tile_size_m"] = json!([w_m, h_m]);
            }
        } else if lighting {
            texture::delight(&mut img, settings);
        }
        img
    };
    receipt["size"] = json!(image.dimensions());
    let maps = texture::png_maps(&image, coverage.as_ref(), pbr, tile)?;
    publish(dir, &maps, ba_protocol::platform::replace_file)?;
    receipt["maps"] = json!(maps.iter().map(|(name, _)| name).collect::<Vec<_>>());
    receipt["wall_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    Ok(receipt)
}

// Standalone commands have no session journal. Stage the entire new pack
// and its preimages on the destination volume before replacing any leaf.
fn publish(
    dir: &Path,
    maps: &[(&str, Vec<u8>)],
    mut replace: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    use std::fs;
    fs::create_dir_all(dir)?;
    let stage = tempfile::tempdir_in(dir)?;
    let mut entries = Vec::with_capacity(maps.len());
    for (name, data) in maps {
        let dest = dir.join(name);
        let tmp = stage.path().join(name);
        fs::write(&tmp, data)?;
        let backup = match fs::symlink_metadata(&dest) {
            Ok(meta) => {
                ensure!(meta.is_file(), "{} is not a regular file", dest.display());
                let old = stage.path().join(format!("{name}.old"));
                fs::copy(&dest, &old)?;
                Some(old)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        entries.push((tmp, dest, backup));
    }
    for (i, (tmp, dest, _)) in entries.iter().enumerate() {
        if let Err(error) = replace(tmp, dest) {
            let mut failures = Vec::new();
            for (_, target, backup) in entries[..i].iter().rev() {
                let restored = match backup {
                    Some(old) => ba_protocol::platform::replace_file(old, target),
                    None => fs::remove_file(target),
                };
                if let Err(e) = restored {
                    failures.push(format!("{}: {e}", target.display()));
                }
            }
            if !failures.is_empty() {
                bail!(
                    "{error}; rollback incomplete: {failures:?}; backups in {}",
                    stage.keep().display()
                )
            }
            return Err(error.into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgba, RgbaImage};
    use std::fs;

    #[test]
    fn standalone_mid_pack_error_restores_replaced_and_new_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path();
        std::fs::write(dir.join("albedo.png"), b"before")?;
        let maps = [
            ("albedo.png", vec![1]),
            ("normal.png", vec![2]),
            ("height.png", vec![3]),
        ];
        let failed = publish(dir, &maps, |src, dest| {
            if dest.ends_with("height.png") {
                return Err(std::io::Error::other("injected write failure"));
            }
            ba_protocol::platform::replace_file(src, dest)
        });
        assert!(failed.is_err());
        assert_eq!(std::fs::read(dir.join("albedo.png"))?, b"before");
        assert_eq!(std::fs::read_dir(dir)?.count(), 1);
        Ok(())
    }

    #[test]
    fn unselected_faces_cast_shadows_without_receiving_paint() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let mesh = root.join("screen.json");
        let views = root.join("cameras.json");
        let mask = root.join("mask.png");
        // A red card behind a green occluder covering its left half. Give the
        // blocker the same UVs to expose accidental writes to the selected map.
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        for (right, z) in [(1., 0.), (0., 0.5)] {
            positions.extend([[-1., -1., z], [right, -1., z], [right, 1., z], [-1., 1., z]]);
            uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]]);
        }
        fs::write(&mesh,json!({"positions":positions,"uvs":uvs,"triangles":[[0,1,2],[0,2,3],[4,5,6],[4,6,7]],"materials":["card","card","block","block"]}).to_string())?;
        fs::write(&views,json!([{"image":"ref.png","eye":[0,0,2],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}]).to_string())?;
        RgbaImage::from_fn(512, 512, |x, _| {
            if x < 256 {
                Rgba([0, 255, 0, 255])
            } else {
                Rgba([220, 20, 30, 255])
            }
        })
        .save(root.join("ref.png"))?;
        GrayImage::from_fn(512, 512, |_, y| Luma([if y < 64 { 0 } else { 255 }])).save(&mask)?;
        let receipt = execute(
            &[
                "project",
                mesh.to_str().unwrap(),
                "--views",
                views.to_str().unwrap(),
                "--material",
                "card",
                "--mask",
                mask.to_str().unwrap(),
                "--size",
                "512",
                "--out",
                root.to_str().unwrap(),
            ]
            .map(String::from),
        )?;
        assert_eq!(receipt["coverage_pct"], 50.);
        let confidence = image::open(root.join("coverage.png"))?.into_luma8();
        let painted = image::open(root.join("albedo.png"))?.into_rgba8();
        assert_eq!(confidence[(120, 256)][0], 0);
        assert_eq!(confidence[(350, 256)][0], 255);
        assert_eq!(painted[(120, 256)].0, [220, 20, 30, 255]);
        assert_eq!(painted[(350, 60)][3], 0);
        assert_eq!(confidence[(350, 60)][0], 0);
        Ok(())
    }

    #[test]
    fn extract_cli_box_error_non_square_scale_and_metrics() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let src = tmp.path().join("src.png");
        RgbaImage::from_fn(120, 60, |x, y| {
            Rgba([(80 + (x % 20) * 6) as u8, (90 + (y % 15) * 5) as u8, 100, 255])
        })
        .save(&src)?;

        // Out-of-range --box reports "box outside source" with dimensions and offending coord.
        let err = execute(
            &[
                "extract",
                src.to_str().unwrap(),
                "--box",
                "0,0,120,30",
                "--out",
                tmp.path().join("bad").to_str().unwrap(),
                "--size",
                "32",
            ]
            .map(String::from),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("box outside source (120x60, valid x: 0..119, y: 0..59): x1=120"),
            "{err}"
        );

        // --keep-aspect + --scale-points + --tileable + --period + --pbr
        let out_dir = tmp.path().join("keep");
        let receipt = execute(
            &[
                "extract",
                src.to_str().unwrap(),
                "--box",
                "10,10,110,35",
                "--out",
                out_dir.to_str().unwrap(),
                "--size",
                "64",
                "--keep-aspect",
                "--tileable",
                "--period",
                "20x8",
                "--scale-points",
                "0,0,100,0,2.0",
                "--delight",
                "--pbr",
            ]
            .map(String::from),
        )?;
        assert_eq!(receipt["size"], json!([64, 16]));
        assert_eq!(receipt["source_size"], json!([120, 60]));
        assert_eq!(receipt["exif_orientation"], json!(1));
        assert!(receipt["seam_mae"].as_f64().is_some());
        assert_eq!(receipt["mean_srgb"].as_array().unwrap().len(), 3);
        assert_eq!(receipt["source_px_per_texel"].as_array().unwrap().len(), 2);
        let tile_m = receipt["tile_size_m"].as_array().unwrap();
        // Tiled output spans the retained periodic sub-window (< raw 2.0 x 0.5 m).
        assert!((0.8..2.0).contains(&tile_m[0].as_f64().unwrap()));
        assert!((0.2..0.5).contains(&tile_m[1].as_f64().unwrap()));
        assert_eq!(receipt["maps"].as_array().unwrap().len(), 5);

        // Period >= output dimension, NaN coords, and overflowing scale rejected.
        assert!(
            execute(
                &[
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    "10,10,110,35",
                    "--out",
                    tmp.path().join("badp").to_str().unwrap(),
                    "--size",
                    "64",
                    "--keep-aspect",
                    "--tileable",
                    "--period",
                    "20x16",
                ]
                .map(String::from)
            )
            .is_err()
        );
        assert!(
            execute(
                &[
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    "0,0,NaN,30",
                    "--out",
                    tmp.path().join("badnan").to_str().unwrap(),
                    "--size",
                    "32",
                ]
                .map(String::from)
            )
            .is_err()
        );
        assert!(
            execute(
                &[
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    "0,0,100,50",
                    "--out",
                    tmp.path().join("badscale").to_str().unwrap(),
                    "--size",
                    "32",
                    "--meters-per-px",
                    "1e308",
                ]
                .map(String::from)
            )
            .is_err()
        );

        // Explicit WxH size + --meters-per-px
        let rect_dir = tmp.path().join("rect");
        let rect = execute(
            &[
                "extract",
                src.to_str().unwrap(),
                "--box",
                "0,0,100,50",
                "--out",
                rect_dir.to_str().unwrap(),
                "--size",
                "64x32",
                "--meters-per-px",
                "0.01",
            ]
            .map(String::from),
        )?;
        assert_eq!(rect["size"], json!([64, 32]));
        assert!(rect.get("seam_mae").is_none());
        let rect_m = rect["tile_size_m"].as_array().unwrap();
        assert!((rect_m[0].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((rect_m[1].as_f64().unwrap() - 0.5).abs() < 1e-6);

        // Invalid combinations rejected
        assert!(
            execute(
                &[
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    "0,0,50,50",
                    "--out",
                    tmp.path().join("x").to_str().unwrap(),
                    "--size",
                    "64x32",
                    "--keep-aspect",
                ]
                .map(String::from)
            )
            .is_err()
        );
        assert!(
            execute(
                &[
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    "0,0,50,50",
                    "--out",
                    tmp.path().join("x").to_str().unwrap(),
                    "--period",
                    "16x16",
                ]
                .map(String::from)
            )
            .is_err()
        );
        Ok(())
    }}