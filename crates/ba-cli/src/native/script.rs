//! A CLI script can reset, save and export at arbitrary points in a draft.
//! Run it once against a private copy with an empty filesystem root. Resolve
//! every destination and check project ownership before publishing anything.
use super::{document, fallback, write_atomic};
use anyhow::{Context, Result, ensure};
use ba_core::blend_bridge;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

fn source(p: &Value, root: Option<&Path>) -> Result<String> {
    let mut source = String::new();
    match (p["code"].as_str(), p["path"].as_str()) {
        (Some(code), None) => source.push_str(code),
        (None, Some(entry)) => {
            let mut path = PathBuf::from(entry);
            if path.extension().is_some_and(|e| e == "ts" || e == "mts") {
                return Err(fallback("TypeScript"));
            }
            if let Some(root) = root
                && path.is_relative()
            {
                path = root.join(path).canonicalize()?;
                ensure!(path.starts_with(root), "source outside root");
            }
            let file = fs::File::open(path)?;
            ensure!(file.metadata()?.is_file(), "expected a regular script file");
            file.take((4 << 20) + 1).read_to_string(&mut source)?;
        }
        _ => anyhow::bail!("expected exactly one of code or path"),
    }
    Ok(source)
}

pub(super) fn run(dir: &Path, p: &Value) -> Result<Value> {
    let root = p["root"].as_str().map(fs::canonicalize).transpose()?;
    let draft = tempfile::tempdir_in(dir)?;
    let outputs = tempfile::tempdir_in(dir)?;
    let head = dir.join("scene.bin");
    let staged = draft.path().join("scene.bin");
    if head.try_exists()? {
        fs::copy(&head, &staged)?;
    }
    let mut request = p.clone();
    request
        .as_object_mut()
        .context("script options")?
        .remove("path");
    let body = ba_native_script::lower_imports(&source(p, root.as_deref())?)?;
    let mut execute = |code: &str| {
        request["code"] = Value::String(format!("{}{code}\n}},ba);", include_str!("script.js")));
        ba_native_script::execute_staged(draft.path(), Some(outputs.path()), "script.run", &request)
    };
    // Psychoscript returns the value of a lone expression. An async
    // function would otherwise discard it. Only a parser rejection (before
    // any host call) can select the statement form; never retry execution.
    let expression = body.trim().trim_end_matches(';');
    let mut reply = if !expression.contains(';') && !expression.is_empty() {
        match execute(&format!("return (\n{expression}\n);")) {
            Err(e) if e.to_string().starts_with("ParseError:") => execute(&body)?,
            other => other?,
        }
    } else {
        execute(&body)?
    };
    let mut effects = reply["result"].take();
    let resets = effects["resets"]
        .as_u64()
        .context("missing script reset count")?;
    let files = effects["outputs"]
        .as_array()
        .context("missing script file effects")?;
    ensure!(files.len() <= 16, "too many script outputs");
    let previous = document::settings(dir)?;
    let mut settings = if resets == 0 {
        previous.clone()
    } else {
        json!({})
    };
    let mut destinations = HashSet::new();
    let mut pending = vec![];
    let mut latest = None;
    for (i, file) in files.iter().enumerate() {
        let kind = file["kind"].as_str().context("missing output type")?;
        ensure!(matches!(kind, "blend" | "glb"), "invalid script output");
        let raw =
            ba_protocol::platform::expand_home(file["path"].as_str().context("missing path")?);
        let dest = match &root {
            Some(root) => root.join(raw),
            None => std::path::absolute(raw)?,
        };
        ensure!(
            dest.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(kind)),
            "expected .{kind} path"
        );
        let parent = dest
            .parent()
            .context("missing output parent")?
            .canonicalize()?;
        ensure!(
            root.as_ref().is_none_or(|root| parent.starts_with(root)),
            "output escapes script root"
        );
        let dest = parent.join(dest.file_name().context("missing filename")?);
        ensure!(
            destinations.insert(dest.clone())
                && !dest.is_dir()
                && !fs::symlink_metadata(&dest).is_ok_and(|m| m.file_type().is_symlink()),
            "duplicate or invalid script destination"
        );
        let overwrite = file["overwrite"] == true;
        ensure!(
            overwrite || !dest.try_exists()?,
            "output exists: {}",
            dest.display()
        );
        let src = outputs.path().join(format!("{i}.{kind}"));
        let mut tmp = tempfile::NamedTempFile::new_in(&parent)?;
        if kind == "blend" {
            if !matches!(ba_edit::lineage::Scene::find(&dest), Ok(None)) {
                return Err(fallback(
                    "script save requires edit project checkout and lineage validation",
                ));
            }
            let mut at_save = if file["resets"] == 0 {
                previous.clone()
            } else {
                json!({})
            };
            at_save["placeholders"] = file["placeholders"].clone();
            let bytes = blend_bridge::studio_bytes(&src, &at_save, true)?;
            tmp.write_all(&bytes)?;
            if file["resets"] == resets {
                latest = Some(src);
                settings["filepath"] = json!(dest);
            }
        } else {
            std::io::copy(&mut fs::File::open(src)?, &mut tmp)?;
        }
        tmp.as_file().sync_all()?;
        pending.push((tmp, dest, overwrite));
    }
    if let Some(saved) = latest {
        let final_scene = document::raw(draft.path())?;
        settings["clean_revision"] = if ba_core::studio::equivalent(&saved, &final_scene)? {
            reply["revision"].clone()
        } else {
            Value::Null
        };
    } else if resets != 0 && reply["entities"] == 0 {
        settings["clean_revision"] = reply["revision"].clone();
    }
    for (tmp, path, overwrite) in pending {
        if overwrite {
            tmp.persist(path)?;
        } else {
            tmp.persist_noclobber(path)?;
        }
    }
    if staged.try_exists()? {
        tempfile::TempPath::try_from_path(staged)?.persist(head)?;
    }
    if settings != previous {
        write_atomic(&dir.join("settings.json"), &serde_json::to_vec(&settings)?)?;
    }
    reply["result"] = effects["result"].take();
    Ok(reply)
}
