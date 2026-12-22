//! Stage opens out of view. Only publish a new authoring head after its
//! re-encoded SDNA matches the source: lowering alone may omit modifiers,
//! animation, unsupported shader inputs or data blocks this host does not model.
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
            k == "path"
                || (k == "read_only" && v.is_boolean())
                || (k == "run_scripts" && v == false)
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

pub(super) fn checkpoint(dir: &Path) -> Result<TempPath> {
    let tmp = raw(dir)?;
    let state = selection(dir)?;
    let mut settings = state["settings"].clone();
    settings["placeholders"] = state["placeholders"].clone();
    fs::write(&tmp, blend_bridge::studio_bytes(&tmp, &settings, false)?)?;
    Ok(tmp)
}

pub(super) fn render_job(
    dir: &Path,
    cmd: &str,
    p: &Value,
) -> Result<(TempPath, Value, Option<super::warm::CameraMeta>)> {
    let tmp = raw(dir)?;
    let state = selection(dir)?;
    if state["placeholders"]
        .as_array()
        .is_some_and(|v| v.iter().any(|s| s == "Camera"))
    {
        return Err(fallback(
            "a render without an authored camera requires ba-daemon",
        ));
    }
    if p["engine"].is_null()
        && state["engine"]
            .as_str()
            .is_some_and(|engine| engine != "CYCLES")
    {
        return Err(fallback(format!(
            "{cmd} engine {} requires ba-daemon",
            state["engine"]
        )));
    }
    let mut settings = state["settings"].clone();
    settings["placeholders"] = state["placeholders"].clone();
    fs::write(&tmp, blend_bridge::studio_bytes(&tmp, &settings, false)?)?;
    let mut params = p.clone();
    let render = &state["render"];
    for key in ["width", "height"] {
        if params[key].is_null() {
            if settings[key].as_i64().is_some_and(|n| n > 0) {
                params[key] = settings[key].clone();
            } else if render[key].as_i64().is_some_and(|n| n > 0) {
                params[key] = render[key].clone();
            }
        }
    }
    if params["samples"].is_null() {
        if settings["samples"].as_i64().is_some_and(|n| n > 0) {
            params["samples"] = settings["samples"].clone();
        } else if render["samples"].as_i64().is_some_and(|n| n > 0) {
            params["samples"] = render["samples"].clone();
        }
    }
    if params["device"].is_null()
        && let Some(device) = settings["device"].as_str()
    {
        params["device"] = json!(device);
    }
    if params["percentage"].is_null() {
        let override_size =
            cmd == "render.frame" && (!p["width"].is_null() || !p["height"].is_null());
        if override_size {
            params["percentage"] = json!(100);
        } else if render["percentage"].as_i64().is_some_and(|n| n > 0) {
            params["percentage"] = render["percentage"].clone();
        }
    }
    if cmd == "render.frame" {
        if params["frame"].is_null() && !render["frame"].is_null() {
            params["frame"] = render["frame"].clone();
        }
    } else {
        for key in ["frame_start", "frame_end"] {
            if params[key].is_null() && !render[key].is_null() {
                params[key] = render[key].clone();
            }
        }
    }
    let camera = if let Some(name) = state["camera"].as_str() {
        Some(super::warm::CameraMeta {
            name: name.to_owned(),
            source: "scene".into(),
            auto_selected: false,
        })
    } else {
        state["cameras"]
            .as_array()
            .and_then(|list| list.first())
            .and_then(Value::as_str)
            .map(|name| super::warm::CameraMeta {
                name: name.to_owned(),
                source: "override".into(),
                auto_selected: true,
            })
    };
    Ok((tmp, params, camera))
}

pub(super) fn open(dir: &Path, p: &Value) -> Result<Value> {
    if !can_open(p) {
        return Err(fallback(
            "session.open requires ba-daemon (NativeDocument)",
        ));
    }
    let path = std::path::absolute(p["path"].as_str().context("missing path")?)?;
    // An explicit read-only open needs no editable SDNA round trip. Pin the
    // evaluated frame, including linked data, for subsequent native exports.
    if p["read_only"] == true {
        let result = execute(dir, "session.open", &json!({"path":path}))?;
        let settings =
            json!({"filepath":path,"read_only":true,"clean_revision":result["revision"]});
        write_atomic(&dir.join("settings.json"), &serde_json::to_vec(&settings)?)?;
        return Ok(result);
    }
    let draft = tempfile::tempdir_in(dir)?;
    // Keep the revision monotone even when replacing a populated document.
    let head = dir.join("scene.bin");
    if head.try_exists()? {
        fs::copy(&head, draft.path().join("scene.bin"))?;
        if settings(dir)?["read_only"] == true {
            execute(draft.path(), "session.reset", &json!({}))?;
        }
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
            "authoring round trip would change the file's data"
        );
        Ok((info, settings))
    };
    let (info, mut settings) = load().map_err(|e| {
        fallback(format!(
            "session.open requires ba-daemon (NativeDocument: {e:#})"
        ))
    })?;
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
        return Err(fallback(
            "session.save to a file other than .blend requires ba-daemon",
        ));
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

/// Ends a session served in this process.
pub(super) fn close(dir: &Path) -> Result<()> {
    retire(dir)?;
    super::store::release(dir)
}

/// Removes the in-process document; the store's owner record is not touched.
pub(super) fn retire(dir: &Path) -> Result<()> {
    let head = dir.join("scene.bin");
    if head.try_exists()? {
        fs::remove_file(head)?;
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

pub(super) fn selection(dir: &Path) -> Result<Value> {
    let info = execute(
        dir,
        "script.run",
        &json!({"code":r#"
        return {active:C.active_object?.name ?? null,
                camera:C.scene.camera?.name ?? null,
                cameras:Array.from(C.scene.objects).filter(o=>o.type==="CAMERA").map(o=>o.name).sort(),
                render:{width:C.scene.render.resolution_x,height:C.scene.render.resolution_y,
                        percentage:C.scene.render.resolution_percentage,
                        frame:C.scene.frame_current,frame_start:C.scene.frame_start,frame_end:C.scene.frame_end},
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
