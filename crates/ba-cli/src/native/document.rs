//! Stage opens out of view. Only publish a new authoring head after its
//! re-encoded SDNA matches the source: lowering alone may omit modifiers,
//! animation, unsupported shader inputs or Blender-only data blocks.
use super::{fallback, write_atomic};
use anyhow::{Context, Result};
use ba_core::{blend_bridge, studio};
use ba_native_script::execute;
use ba_spec::ResetSpec;
use serde_json::{Value, json};
use std::{fs, path::Path};
use tempfile::TempPath;

pub(super) fn can_open(p: &Value) -> bool {
    p["path"].as_str().is_some_and(|path| {
        Path::new(path).is_file() && path.to_ascii_lowercase().ends_with(".blend")
    }) && p.as_object().is_some_and(|m| {
        m.iter().all(|(k, v)| {
            k == "path" || (matches!(k.as_str(), "read_only" | "run_scripts") && v == false)
        })
    })
}

pub(super) fn raw(dir: &Path) -> Result<TempPath> {
    let target = tempfile::Builder::new()
        .suffix(".blend")
        .tempfile_in(dir)?
        .into_temp_path();
    execute(dir, "session.save", &json!({"path":target.to_path_buf()}))?;
    Ok(target)
}

pub(super) fn checkpoint(dir: &Path, render: bool) -> Result<TempPath> {
    let tmp = raw(dir)?;
    let state = selection(dir)?;
    if render
        && state["placeholders"]
            .as_array()
            .is_some_and(|v| v.iter().any(|s| s == "Camera"))
    {
        return Err(fallback("render requires an authored camera"));
    }
    let mut settings = state["settings"].clone();
    settings["placeholders"] = state["placeholders"].clone();
    fs::write(&tmp, blend_bridge::studio_bytes(&tmp, &settings, false)?)?;
    Ok(tmp)
}

pub(super) fn open(dir: &Path, p: &Value) -> Result<Value> {
    if !can_open(p) {
        return Err(fallback("session.open requires NativeDocument"));
    }
    let path = std::path::absolute(p["path"].as_str().context("missing path")?)?;
    let draft = tempfile::tempdir_in(dir)?;
    // Keep the revision monotone even when replacing a populated document.
    let head = dir.join("scene.bin");
    if head.try_exists()? {
        fs::copy(&head, draft.path().join("scene.bin"))?;
    }
    let load = || -> Result<(Value, Value)> {
        let params = studio::import(&path)?;
        let info = execute(
            draft.path(),
            "script.run",
            &json!({"code":studio::IMPORT_SCRIPT,"params":params}),
        )?;
        let saved = raw(draft.path())?;
        let settings = blend_bridge::studio_settings(&path)?;
        let bytes = blend_bridge::studio_bytes(&saved, &settings, false)?;
        fs::write(&saved, bytes)?;
        anyhow::ensure!(
            studio::equivalent(&path, &saved)?,
            "authoring round trip would change Blender data"
        );
        Ok((info, settings))
    };
    let (info, mut settings) = load().map_err(|e| fallback(format!("NativeDocument: {e:#}")))?;
    settings["filepath"] = json!(path);
    settings["clean_revision"] = info["revision"].clone();
    write_atomic(&head, &fs::read(draft.path().join("scene.bin"))?)?;
    write_atomic(&dir.join("settings.json"), &serde_json::to_vec(&settings)?)?;
    Ok(
        json!({"object_count":info["entities"],"path":path,"dirty":false,"revision":info["revision"]}),
    )
}

pub(super) fn save(dir: &Path, p: &Value) -> Result<Value> {
    let Some(path) = p["path"]
        .as_str()
        .filter(|path| path.to_ascii_lowercase().ends_with(".blend"))
    else {
        return Err(fallback("session.save requires a .blend file"));
    };
    let path = std::path::absolute(path)?;
    let staged = tempfile::Builder::new()
        .suffix(".blend")
        .tempfile_in(dir)?
        .into_temp_path();
    let mut result = execute(dir, "session.save", &json!({"path":staged.to_path_buf()}))?;
    let mut settings = settings(dir)?;
    settings["placeholders"] = selection(dir)?["placeholders"].clone();
    let bytes = blend_bridge::studio_bytes(&staged, &settings, p["compress"] == true)?;
    fs::create_dir_all(path.parent().context("missing parent directory")?)?;
    write_atomic(&path, &bytes)?;
    if p["copy"] != true {
        settings["filepath"] = json!(path);
        settings["clean_revision"] = result["revision"].clone();
        write_atomic(&dir.join("settings.json"), &serde_json::to_vec(&settings)?)?;
    }
    result["path"] = json!(path);
    result["bytes"] = json!(bytes.len());
    Ok(result)
}

pub(super) fn reset(dir: &Path, p: &Value) -> Result<Value> {
    let settings = ResetSpec::from_params(p);
    if settings.clear_snapshots {
        return Err(fallback("clear_snapshots requires ba-daemon"));
    }
    let info = execute(dir, "session.reset", &json!({}))?;
    let mut params = p.clone();
    params["clean_revision"] = info["revision"].clone();
    write_atomic(&dir.join("settings.json"), &serde_json::to_vec(&params)?)?;
    let mut result = settings.result();
    result["revision"] = info["revision"].clone();
    result["engine"] = json!("ba-core");
    Ok(result)
}

fn clear_settings(dir: &Path) -> Result<()> {
    let settings = dir.join("settings.json");
    if settings.try_exists()? {
        fs::remove_file(settings)?;
    }
    Ok(())
}

pub(super) fn close(dir: &Path) -> Result<()> {
    if dir.join("handoff.blend").try_exists()? {
        fs::remove_file(dir.join("handoff.blend"))?;
    }
    retire(dir)
}
pub(super) fn retire(dir: &Path) -> Result<()> {
    for file in ["scene.bin", "active"] {
        let path = dir.join(file);
        if path.try_exists()? {
            fs::remove_file(path)?;
        }
    }
    clear_settings(dir)
}

pub(super) fn settings(dir: &Path) -> Result<Value> {
    let path = dir.join("settings.json");
    if path.try_exists()? {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    } else {
        Ok(json!({}))
    }
}

pub(super) fn render_params(dir: &Path, p: &Value) -> Result<Value> {
    let mut params = p.clone();
    let settings = settings(dir)?;
    for key in ["width", "height", "samples"] {
        if params[key].is_null() && !settings[key].is_null() {
            params[key] = settings[key].clone();
        }
    }
    Ok(params)
}

pub(super) fn selection(dir: &Path) -> Result<Value> {
    let info = execute(
        dir,
        "script.run",
        &json!({"code":r#"
        return {active:C.active_object?.name ?? null,
                camera:C.scene.camera?.name ?? null,
                engine:C.scene.render.engine,
                cycles:{samples:C.scene.cycles.samples,device:C.scene.cycles.device,
                        use_denoising:C.scene.cycles.use_denoising,max_bounces:C.scene.cycles.max_bounces},
                placeholders:[["Camera","CAMERA"],["Light","LIGHT"]].filter(([,t])=>!Array.from(C.scene.objects).some(o=>o.type===t)).map(([n])=>n)};
    "#}),
    )?;
    let mut state = info["result"].clone();
    state["entities"] = info["entities"].clone();
    state["revision"] = info["revision"].clone();
    state["settings"] = settings(dir)?;
    Ok(state)
}

// The typed studio writer emits a default camera and light even when
// absent from the draft, and sets the camera active. Undo that scaffolding
// before running the first user command on the new owner.
pub(super) const RESTORE_SELECTION: &str = r#"
for (const name of params.placeholders)
    D.objects.remove(D.objects.get(name),{do_unlink:true});
if(params.engine) C.scene.render.engine=params.engine;
if(params.cycles){
    C.scene.cycles.samples=params.cycles.samples;
    C.scene.cycles.device=params.cycles.device;
    C.scene.cycles.use_denoising=params.cycles.use_denoising;
    C.scene.cycles.max_bounces=params.cycles.max_bounces;
}
if(params.camera!==undefined) C.scene.camera=params.camera===null ? null : D.objects.get(params.camera);
const target=params.active===null ? null : D.objects.get(params.active);
if(params.active!==null && !target) throw new Error("missing active object");
C.view_layer.objects.active=target;
if(target) target.select_set(true);
if(params.use_gpu) C.scene.cycles.device="GPU";
return Array.from(D.objects).length;
"#;
