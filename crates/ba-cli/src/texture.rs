//! No session or registry lookup: these are local file transforms.
use crate::{CliError, Globals, out};
use anyhow::{Context, Result, bail, ensure};
use ba_imaging::texture::{self, Lighting, Mesh};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

const HELP: &str = r#"ba texture project MESH --views cameras.json --out DIR [--size 2048] [--material NAME] [--mask UV.png] [--gutter 12] [--delight] [--pbr]
ba texture delight IMAGE --out DIR [--strength 0.85] [--specular-suppress 0.6] [--pbr]
ba texture extract IMAGE (--quad x0,y0,x1,y1,x2,y2,x3,y3 | --box x0,y0,x1,y1) --out DIR [--size 1024] [--tileable] [--delight] [--pbr]
--pbr-out DIR means --out DIR --pbr. Lighting controls are in 0..1.
Quad: TL TR BR BL, pixel centres from top left, inclusive. Box: TL BR.
Project: 512..4096, gutter 0..16. Static GLB (scene transforms, TEXCOORD_0), OBJ with vt or JSON:
{"positions":[[0,0,0],[1,0,0],[0,1,0]],"uvs":[[0,0],[1,0],[0,1]],"triangles":[[0,1,2]],"materials":["face"],"weights":[1,1,1]}
JSON: bottom-left UVs, zero-based CCW, optional per-face materials and per-vertex weights.
Use nonoverlapping UVs per selected material. All faces occlude. UV mask: grayscale at output size.
cameras.json: array, image and optional grayscale mask relative to JSON, mesh coordinates:
[{"image":"front.png","eye":[0,0,4],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}]
Replace ortho_width with "focal":[fx,fy] in pixels; optional "center":[cx,cy] from top-left image edge.
Or "auto_bbox":true for orthographic fit to nontransparent bounds. Supply photo masks to exclude other surfaces.
Writes albedo.png (sRGB; project alpha = bake footprint, RGB extends into gutters), project coverage.png
(measured confidence, zero for fills), --pbr estimated normal (+Y), roughness, height and cavity PNGs (non-color).
JSON reports observed fraction of selected texels, split UV edge MAE (0..255; null without pairs), and ms.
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
    let mut views = None;
    let mut material = None;
    let mut mask = None;
    let mut gutter = 12;
    let mut size = if op == "project" { 2048 } else { 1024 };
    let mut quad = None;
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
            ("extract" | "project", "--size") => size = value()?.parse()?,
            ("extract", "--tileable") => tile = true,
            ("extract", "--quad" | "--box") => {
                ensure!(quad.is_none(), "choose one box or quad");
                let coords = value()?
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()?;
                quad = Some(match (flag, coords.as_slice()) {
                    ("--quad", &[a, b, c, d, e, f, g, h]) => [[a, b], [c, d], [e, f], [g, h]],
                    ("--box", &[a, b, c, d]) if c > a && d > b => [[a, b], [c, b], [c, d], [a, d]],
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
    let dir = dir.context("expected --out DIR or --pbr-out DIR")?;
    let src = src.context("expected input path")?;
    let mut receipt = json!({"operation":op,"output":dir});
    let mut coverage = None;
    let image = if op == "project" {
        let mesh = Mesh::load(src, material)?;
        let projected = texture::project(
            &mesh,
            views.context("expected --views")?,
            size,
            mask,
            lighting.then_some(settings),
            gutter,
        )?;
        receipt["coverage_pct"] = json!(projected.coverage_pct);
        receipt["seam_mae"] = json!(projected.seam_mae);
        coverage = Some(projected.coverage);
        projected.albedo
    } else {
        let mut img = texture::load(src)?;
        if op == "extract" {
            img = texture::extract(&img, quad.context("expected --quad or --box")?, size)?;
        }
        if lighting {
            texture::delight(&mut img, settings)
        }
        if tile {
            texture::tile(&mut img)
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
}
