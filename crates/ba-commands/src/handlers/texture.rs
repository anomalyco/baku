//! CPU texture tools. The engine only receives bytes, never filesystem authority.
//! Capture the active script roots on the actor thread before doing any work.
use crate::{CommandContext, HandlerRegistry, file_rollback};
use ba_imaging::texture::{self, Lighting, Mesh};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("texture.project", |ctx, p| run(ctx, p, "project"));
    reg.register("texture.delight", |ctx, p| run(ctx, p, "delight"));
    reg.register("texture.extract", |ctx, p| run(ctx, p, "extract"));
}

fn invalid(message: impl ToString) -> CommandError {
    CommandError::new(ErrorCode::ValidationError,message.to_string())
        .with_hint("Check ba describe texture.project, texture.extract or texture.delight. In a script, set root and keep output paths inside it.")
}

struct Files {
    #[cfg(feature = "script")]
    roots: Option<std::sync::Arc<super::script_fs::Roots>>,
}

impl Files {
    fn current() -> Self {
        Self {
            #[cfg(feature = "script")]
            roots: super::script::active_file_roots(),
        }
    }
    fn path(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
        #[cfg(feature = "script")]
        if let Some(roots) = &self.roots {
            let raw = path.to_str().ok_or_else(|| invalid("invalid path"))?;
            let full = roots.resolve("texture", raw, write).map_err(invalid)?;
            if !write {
                return Ok(full);
            }
            // A dangling link is invisible to canonicalize. Resolve its leaf
            // explicitly and run root/store policy against the actual target.
            let target = file_rollback::resolve_link(&full).map_err(invalid)?;
            let target = roots
                .resolve(
                    "texture",
                    target
                        .to_str()
                        .ok_or_else(|| invalid("invalid link target"))?,
                    true,
                )
                .map_err(invalid)?;
            roots.check_cache_dir(raw, &full)?;
            roots.check_cache_dir(raw, &target)?;
            return Ok(target);
        }
        let absolute = std::path::absolute(path).map_err(invalid)?;
        if write {
            file_rollback::resolve_link(&absolute).map_err(invalid)
        } else {
            Ok(absolute)
        }
    }
    fn read(&self, path: &Path) -> anyhow::Result<Vec<u8>> {
        #[cfg(feature = "script")]
        if let Some(roots) = &self.roots {
            return roots
                .read_bytes(
                    path.to_str()
                        .ok_or_else(|| anyhow::anyhow!("invalid path"))?,
                    0,
                    None,
                    u64::MAX,
                    u64::MAX,
                )
                .map_err(|e| anyhow::anyhow!("{}", e.message));
        }
        Ok(std::fs::read(path)?)
    }
    fn destinations(
        &self,
        dir: &Path,
        maps: &[(&str, Vec<u8>)],
    ) -> Result<Vec<PathBuf>, CommandError> {
        let mut paths = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(maps.len());
        for (name, _data) in maps {
            #[cfg(feature = "script")]
            if let Some(roots) = &self.roots
                && _data.len() as u64 > roots.max_bytes
            {
                return Err(invalid(format!(
                    "{name} exceeds config.script_max_source_bytes"
                )));
            }
            let dest = self.path(&dir.join(name), true)?;
            let key = file_rollback::file_key(&dest).map_err(invalid)?;
            if dest.is_dir() || (dest.exists() && !dest.is_file()) {
                return Err(invalid(format!("{} is not a regular file", dest.display())));
            }
            if file_rollback::file_identity(&dest).is_some_and(|(_, _, n)| n > 1) {
                return Err(invalid("texture destination has multiple hard links"));
            }
            // Conservative case folding also catches absent aliases on
            // case-insensitive filesystems.
            if !paths.insert(key.to_string_lossy().to_lowercase()) {
                return Err(invalid("aliased texture outputs"));
            }
            out.push(dest);
        }
        Ok(out)
    }
    fn publish(
        &self,
        ctx: &mut CommandContext<'_>,
        path: &Path,
        data: &[u8],
    ) -> Result<PathBuf, CommandError> {
        let mut tracked = None;
        let mut before = |dest: &Path| {
            tracked = ctx
                .state
                .before_file_write(dest, ctx.config.file_rollback_max_bytes)?;
            Ok(())
        };
        let result = (|| {
            #[cfg(feature = "script")]
            if let Some(roots) = &self.roots {
                return roots.write_data(
                    "texture",
                    path.to_str()
                        .ok_or_else(|| invalid("invalid output path"))?,
                    data,
                    &mut before,
                );
            }
            before(path)?;
            std::fs::create_dir_all(
                path.parent()
                    .ok_or_else(|| invalid("missing output directory"))?,
            )
            .map_err(invalid)?;
            use std::io::Write;
            let mut tmp =
                tempfile::NamedTempFile::new_in(path.parent().unwrap()).map_err(invalid)?;
            tmp.write_all(data).map_err(invalid)?;
            let staging = tmp.into_temp_path();
            ba_protocol::platform::replace_file(&staging, path).map_err(invalid)?;
            Ok(path.to_owned())
        })();
        if let Some(key) = tracked {
            ctx.state.after_file_write(&key)
        }
        result
    }
}

fn run(ctx: &mut CommandContext<'_>, p: &Value, op: &str) -> Result<Value, CommandError> {
    let start = Instant::now();
    let files = Files::current();
    let path = |key: &str, write| {
        files.path(
            Path::new(
                p[key]
                    .as_str()
                    .ok_or_else(|| invalid(format!("missing {key}")))?,
            ),
            write,
        )
    };
    let out = path("out", true)?;
    let input = path(if op == "project" { "mesh" } else { "image" }, false)?;
    let read = |path: &Path| files.read(path);
    let lighting = (op == "delight" || p["delight"] == true).then(|| Lighting {
        strength: p["strength"].as_f64().unwrap_or(0.85) as f32,
        specular_suppress: p["specular_suppress"].as_f64().unwrap_or(0.6) as f32,
    });
    let tile = p["tileable"] == true;
    let mut result = json!({"operation":op,"output":out});
    let mut coverage = None;
    let img = if op == "project" {
        let mesh = Mesh::load_with(&input, p["material"].as_str(), &read).map_err(invalid)?;
        let mask = p.get("mask").map(|_| path("mask", false)).transpose()?;
        let bake = texture::project_with(
            &mesh,
            &path("views", false)?,
            integer(p, "size", 2048)?,
            mask.as_deref(),
            lighting,
            integer(p, "gutter", 12)?,
            &read,
        )
        .map_err(|e| invalid(format!("{e:#}")))?;
        result["coverage_pct"] = json!(bake.coverage_pct);
        result["seam_mae"] = json!(bake.seam_mae);
        coverage = Some(bake.coverage);
        bake.albedo
    } else {
        let mut img = texture::decode(&read(&input).map_err(invalid)?).map_err(invalid)?;
        if op == "extract" {
            let quad = match (p.get("box"), p.get("quad")) {
                (Some(coords), None) => {
                    let [x, y, r, b]: [f64; 4] =
                        serde_json::from_value(coords.clone()).map_err(invalid)?;
                    if x >= r || y >= b {
                        return Err(invalid("invalid box"));
                    }
                    [[x, y], [r, y], [r, b], [x, b]]
                }
                (None, Some(coords)) => {
                    let [a, b, c, d, e, f, g, h]: [f64; 8] =
                        serde_json::from_value(coords.clone()).map_err(invalid)?;
                    [[a, b], [c, d], [e, f], [g, h]]
                }
                _ => return Err(invalid("supply exactly one box or quad")),
            };
            img = texture::extract(&img, quad, integer(p, "size", 1024)?).map_err(invalid)?;
        }
        if let Some(settings) = lighting {
            texture::delight(&mut img, settings)
        }
        if tile {
            texture::tile(&mut img)
        }
        img
    };
    let maps =
        texture::png_maps(&img, coverage.as_ref(), p["pbr"] == true, tile).map_err(invalid)?;
    // Check every leaf before writing the first map, including existing links.
    let destinations = files.destinations(&out, &maps)?;
    let written = transaction(ctx, |ctx| {
        destinations
            .iter()
            .zip(&maps)
            .map(|(dest, (_, bytes))| files.publish(ctx, dest, bytes))
            .collect::<Result<Vec<_>, _>>()
    })?;
    result["files"] = json!(written);
    result["maps"] = json!(maps.iter().map(|(name, _)| name).collect::<Vec<_>>());
    result["size"] = json!(img.dimensions());
    result["elapsed_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    Ok(result)
}

// The validator accepts integral JSON floats as well as integer literals.
fn integer(p: &Value, key: &str, default: u32) -> Result<u32, CommandError> {
    let Some(value) = p.get(key) else {
        return Ok(default);
    };
    let n = value
        .as_f64()
        .filter(|n| (0.0..=u32::MAX as f64).contains(n) && n.fract() == 0.)
        .ok_or_else(|| invalid(format!("expected an integer for {key}")))?;
    Ok(n as u32)
}

// Even a caught exception or an atomic:false script must leave a coherent pack.
// A nested point preserves the outer script's original preimages.
fn transaction<T>(
    ctx: &mut CommandContext<'_>,
    write: impl FnOnce(&mut CommandContext<'_>) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let point = ctx.state.files.next_seq();
    let outer = ctx.state.file_run.replace(point);
    let result = write(ctx).map_err(|error| {
        match ctx
            .state
            .plan_files(point, ctx.config.file_rollback_max_bytes, true, false)
        {
            Ok(plan) => {
                let report = ctx.state.apply_files(plan);
                if report.not_restored.is_empty() && report.changed_outside.is_empty() {
                    error
                } else {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!("{}; pack rollback incomplete", error.message),
                    )
                    .with_details(report.to_json())
                }
            }
            Err(e) => e,
        }
    });
    ctx.state.file_run = outer;
    ctx.state.forget_files();
    result
}
