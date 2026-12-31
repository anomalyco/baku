//! session.save: write the scene to a .blend, as Blender's save does, and warn about what a
//! reopen would lose.

use super::super::NativeCommandContext;
use super::super::support::{bool_param, shim, str_param};
use super::{source, unused};
use ba_data_abi::blend::{Blend, Compression};
use ba_core::dom::{NativeEngine, ShimError};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

pub(super) fn handle_save(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    // Already home-expanded by the registry.
    let path = str_param(params, "path").unwrap_or("");
    let copy = bool_param(params, "copy", false);
    let compress = bool_param(params, "compress", false);
    let relative_remap = bool_param(params, "relative_remap", true);
    let check_existing = bool_param(params, "check_existing", false);
    // Everything that can refuse the save comes before anything is written: where the file
    // goes, whether the session may write it, and the stream itself.
    let file = source::absolute(Path::new(path))?;
    let save = source::before_save(ctx, &file)?;
    // A shot is written where its project keeps it, whatever alias named it.
    let dest = match &save {
        Some((_, dest)) => source::absolute(dest)?,
        None => file,
    };
    if check_existing && dest.exists() {
        return Err(CommandError::new(
            ba_core::engine_abi::ErrorCode::InvalidState,
            format!("file already exists: {}", dest.display()),
        ));
    }
    // Flush pending background .bsnow writers, relocate/copy any auto-assigned
    // .bsnow cache into `blendcache_<stem>/snow`, and embed .bsnow / BFLUID01
    // source metadata (BASIMSRC) plus fake-user materials before encoding the
    // .blend stream (including copy and relative_remap saves).
    let prev_sim_sources = if copy {
        ba_ffi::sim_persist::read_persisted_sim_sources(ctx.engine).map_err(|err| {
            CommandError::new(
                ba_core::engine_abi::ErrorCode::InternalError,
                format!("failed to read simulation sources before copy save: {err:#}"),
            )
        })?
    } else {
        None
    };
    let persisted_for_copy = crate::handlers::blood::persist_sim_sources_for_save(
        ctx.engine, ctx.state, &dest, copy,
    )
    .map_err(|err| {
        CommandError::new(
            ba_core::engine_abi::ErrorCode::InternalError,
            format!("failed to persist simulation sources before save: {err}"),
        )
    })? && copy;

    // Blender's pre-save hooks (wm_file_write): synthesize override diff operations
    // and autopack external files when D.use_autopack (G_FILE_AUTOPACK) is enabled.
    let _ = ctx.engine.synthesize_override_operations().map_err(shim)?;
    if ctx.engine.use_autopack() {
        let _ = ctx.engine.pack_all_external().map_err(shim)?;
    }

    // BLO_WRITE_PATH_REMAP_RELATIVE: when saving to a different directory than the
    // currently open file, remap all `//` relative paths (images, volumes, fonts,
    // sounds, libraries, caches) so external links never break on Save-As or Save-Copy.
    let old_path = ctx.engine.file_path();
    let old_dir = (!old_path.is_empty())
        .then(|| Path::new(&old_path).parent())
        .flatten()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::PathBuf::from);
    let new_dir = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::PathBuf::from);
    let needs_remap = relative_remap
        && match (&old_dir, &new_dir) {
            (Some(from), Some(to)) => from != to,
            _ => false,
        };

    let bytes = if needs_remap && copy {
        let (from, to) = (old_dir.unwrap(), new_dir.unwrap());
        let mut copy_bytes: Option<Result<u64, CommandError>> = None;
        let _ = ctx.engine.transaction(|scratch| -> Result<(), ShimError> {
            let res = scratch
                .remap_relative_paths(&from, &to)
                .and_then(|_| write_scene(scratch, &dest, compress))
                .map_err(shim);
            copy_bytes = Some(res);
            Err(ShimError::invalid("read-only copy"))
        });
        match copy_bytes.unwrap_or_else(|| Err(shim(ShimError::invalid("copy save failed")))) {
            Ok(bytes) => bytes,
            Err(err) => {
                if persisted_for_copy {
                    let restore = prev_sim_sources.unwrap_or_default();
                    let _ = ba_ffi::sim_persist::write_persisted_sim_sources(ctx.engine, &restore);
                }
                return Err(err);
            }
        }
    } else {
        let remapped_backup = if needs_remap {
            let (from, to) = (old_dir.unwrap(), new_dir.unwrap());
            let backup = ctx.engine.checkpoint();
            ctx.engine.remap_relative_paths(&from, &to).map_err(shim)?;
            Some(backup)
        } else {
            None
        };
        let written = write_scene(ctx.engine, &dest, compress).map_err(shim);
        match written {
            Ok(bytes) => bytes,
            Err(err) => {
                if let Some(backup) = remapped_backup {
                    let _ = ctx.engine.restore(&backup);
                }
                if persisted_for_copy {
                    let restore = prev_sim_sources.unwrap_or_default();
                    let _ = ba_ffi::sim_persist::write_persisted_sim_sources(ctx.engine, &restore);
                }
                return Err(err);
            }
        }
    };
    if persisted_for_copy {
        let restore = prev_sim_sources.unwrap_or_default();
        let _ = ba_ffi::sim_persist::write_persisted_sim_sources(ctx.engine, &restore);
    }
    if !copy {
        // The document moves with its file: what it names relative to itself is read from
        // the new folder (and all `//` paths were remapped above).
        ctx.engine
            .file_set_filepath(Some(&dest.to_string_lossy()))
            .map_err(shim)?;
    }
    // A copy does not update the open file: the session stays as dirty as it was.
    ctx.state.dirty = copy && ctx.state.dirty;
    let mut result = json!({"path": path, "bytes": bytes});
    source::saved(ctx, save, copy, &mut result);
    if let Some(problems) = reopen_problems(ctx.engine, &dest) {
        result["problems"] = problems;
    }
    Ok(result)
}

/// Write the scene as a save writes it (without unused datablocks, which stay
/// in the session) to `dest`. Uncompressed saves stream directly from
/// `Blend::write_to` with O(1) memory and never populate `materialized_bytes`.
fn write_scene(engine: &NativeEngine, dest: &Path, compress: bool) -> Result<u64, ShimError> {
    if compress {
        let stream = unused::written_stream(engine.document());
        let file = Blend::parse(&stream)?;
        let encoded = file.to_bytes(Compression::Zstd)?;
        return write_file(dest, &encoded);
    }
    let folder = dest
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let made = crate::file_rollback::missing_dirs(Some(folder));
    let written: Result<u64, ShimError> = (|| {
        std::fs::create_dir_all(folder)?;
        let mut pending = tempfile::NamedTempFile::new_in(folder)?;
        let len = {
            let mut buffered = std::io::BufWriter::with_capacity(1 << 20, &mut pending);
            let len = unused::write_stream(engine.document(), &mut buffered)?;
            buffered.flush()?;
            len
        };
        pending.as_file().sync_all()?;
        pending.persist(dest).map_err(|e| e.error)?;
        Ok(len)
    })();
    if written.is_err() {
        for folder in made.iter().rev() {
            let _ = std::fs::remove_dir(folder);
        }
    }
    written
}

/// Write `bytes` to `dest`, making the folders it lacks. The file is replaced only once the
/// whole stream is on disk, and a write that fails leaves no folder it made.
fn write_file(dest: &Path, bytes: &[u8]) -> Result<u64, ShimError> {
    let folder = dest
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let made = crate::file_rollback::missing_dirs(Some(folder));
    let written = std::fs::create_dir_all(folder).and_then(|()| {
        let mut pending = tempfile::NamedTempFile::new_in(folder)?;
        pending.write_all(bytes)?;
        pending.flush()?;
        pending.as_file().sync_all()?;
        pending.persist(dest).map_err(|e| e.error)?;
        Ok(bytes.len() as u64)
    });
    if written.is_err() {
        for folder in made.iter().rev() {
            let _ = std::fs::remove_dir(folder);
        }
    }
    Ok(written?)
}
/// The `problems` block for the file written at `dest`: what opening it will not bring back.
/// Only linked data can be lost, and it is read from the file as written, so its libraries
/// resolve from where the file is and what the save left out is not counted.
fn reopen_problems(engine: &NativeEngine, dest: &Path) -> Option<Value> {
    engine.document().ids("LI").next()?;
    let mut written = NativeEngine::open(dest).ok()?;
    let raw = written
        .library_json("reopen_losses", &json!({"limit": 3}).to_string())
        .ok()?;
    let losses = serde_json::from_str::<Value>(&raw).ok()?;
    crate::handlers::scene::problems(reopen_loss_issues(&losses), None)
}
/// One kind of loss the engine's "reopen_losses" reports, as its save warning.
struct LossKind {
    key: &'static str,
    code: &'static str,
    what: &'static str,
    /// The fix hint, given the first item listed.
    fix: fn(&Value) -> String,
    describe: fn(&Value) -> String,
}

/// An item as `Type 'name'`, plus its `field` when given.
fn loss_named(item: &Value, field: &str) -> String {
    let named = format!(
        "{} '{}'",
        item["type"].as_str().unwrap_or(""),
        item["name"].as_str().unwrap_or("")
    );
    match item.get(field).and_then(Value::as_str) {
        Some(value) if field == "copy_of" => format!("{named} (copy of '{value}')"),
        Some(value) => format!("{named} {value}"),
        None => named,
    }
}

const LOSS_KINDS: [LossKind; 4] = [
    LossKind {
        key: "override_copies",
        code: "override_copy_dropped",
        what: "copies of library-override data are dropped on reopen and their users get the \
               original override back",
        fix: |_| "make_local() the copy right after copy(), before assigning it".into(),
        describe: |item| loss_named(item, "copy_of"),
    },
    LossKind {
        key: "override_properties",
        code: "override_property_dropped",
        what: "custom properties of library overrides revert on reopen (not overridable, or not \
               in the library)",
        fix: |_| {
            "mark an existing one overridable before saving: \
             id.property_overridable_library_set('[\"name\"]', true); a new one is kept only on \
             local data (make_local()) or in the library"
                .into()
        },
        describe: |item| loss_named(item, "property"),
    },
    LossKind {
        key: "override_stale_operations",
        code: "override_stale_rule",
        what: "edits of library overrides revert on reopen, overruled by the override rule the \
               override was created with",
        fix: |item| {
            let quoted = |key: &str| Value::from(item[key].as_str().unwrap_or("")).to_string();
            format!(
                "Before saving, remove each rule listed, as for the first: const props = \
                 D.{}.get({}).override_library.properties; props.remove([...props].find((p) => \
                 p.rna_path === {})); the save then records the edit afresh.",
                item["collection"].as_str().unwrap_or(""),
                quoted("name"),
                quoted("property")
            )
        },
        describe: |item| loss_named(item, "property"),
    },
    LossKind {
        key: "missing_libraries",
        code: "missing_library",
        what: "linked libraries point to missing files, so their data is missing on reopen",
        fix: |_| "set Library.filepath to the file's location".into(),
        describe: |item| {
            format!(
                "'{}' ({})",
                item["name"].as_str().unwrap_or(""),
                item["filepath"].as_str().unwrap_or("")
            )
        },
    },
];

/// What reopening the file just written will not bring back: one warning per kind with its
/// count and a few names, none when nothing is lost.
fn reopen_loss_issues(losses: &Value) -> Vec<Value> {
    let mut issues = Vec::new();
    for kind in &LOSS_KINDS {
        let Some(loss) = losses.get(kind.key) else {
            continue;
        };
        let total = loss["total"].as_u64().unwrap_or(0);
        let items = loss["items"].as_array().cloned().unwrap_or_default();
        let mut listed: Vec<String> = items.iter().map(kind.describe).collect();
        if total > items.len() as u64 {
            listed.push(format!("{} more", total - items.len() as u64));
        }
        issues.push(json!({
            "severity": "warning",
            "code": kind.code,
            "object": items.first().and_then(|item| item["name"].as_str()),
            "count": total,
            "message": format!("{total} {}: {}", kind.what, listed.join(", ")),
            "fix_hint": items.first().map(kind.fix),
        }));
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;

    #[test]
    fn save_writes_the_scene_and_takes_the_path() {
        let mut h = Harness::factory();
        h.state.dirty = true;
        let path = h.path("deep/er/scene.blend");
        let saved = h.ok("session.save", json!({"path": path}));
        assert_eq!(saved["path"], json!(path));
        assert_eq!(saved["bytes"], std::fs::metadata(&path).unwrap().len());
        assert!(saved.get("problems").is_none());
        assert_eq!(
            std::fs::read(&path).unwrap(),
            h.engine.document().as_bytes()
        );
        assert_eq!(h.engine.file_path(), path);
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_copy_leaves_the_session_where_it_was() {
        let mut h = Harness::factory();
        let home = h.path("home.blend");
        h.ok("session.save", json!({"path": home}));
        for dirty in [true, false] {
            h.state.dirty = dirty;
            let copy = h.path(&format!("copy-{dirty}.blend"));
            let saved = h.ok("session.save", json!({"path": copy, "copy": true}));
            assert_eq!(saved["bytes"], std::fs::metadata(&copy).unwrap().len());
            assert_eq!(h.engine.file_path(), home);
            assert_eq!(h.state.dirty, dirty);
        }
    }

    #[test]
    fn a_compressed_save_is_smaller_and_reopens() {
        let mut h = Harness::factory();
        let plain = h.path("plain.blend");
        let packed = h.path("packed.blend");
        let plain_bytes = h.ok("session.save", json!({"path": plain}))["bytes"]
            .as_u64()
            .unwrap();
        let packed_bytes = h.ok("session.save", json!({"path": packed, "compress": true}))["bytes"]
            .as_u64()
            .unwrap();
        assert!(
            packed_bytes < plain_bytes,
            "{packed_bytes} >= {plain_bytes}"
        );
        assert_eq!(std::fs::metadata(&packed).unwrap().len(), packed_bytes);
        assert_eq!(h.engine.file_path(), packed);
        let scene = h.engine.document().as_bytes().to_vec();
        h.ok("session.reset", json!({}));
        let opened = h.ok("session.open", json!({"path": packed}));
        assert_eq!(opened["object_count"], 3);
        assert_eq!(h.engine.document().as_bytes(), scene);
    }

    /// `path` as a client in the daemon's working directory would write it.
    fn relative(path: &str) -> String {
        let depth = std::env::current_dir().unwrap().components().count() - 1;
        format!("{}{}", "../".repeat(depth), path.trim_start_matches('/'))
    }

    #[test]
    fn a_relative_path_is_saved_and_opened_as_the_file_it_names() {
        let mut h = Harness::factory();
        let scene = h.path("sub/scene.blend");
        // An image beside the scene, named relative to it.
        std::fs::create_dir_all(h.path("sub")).unwrap();
        std::fs::write(h.path("sub/tex.png"), b"not really pixels").unwrap();
        let image = h.engine.create(Kind::Image, "tex").unwrap();
        h.engine.set_image_filepath(image, "//tex.png").unwrap();
        h.engine
            .set_json(image, "use_fake_user", json!(true))
            .unwrap();

        let given = relative(&scene);
        assert!(given.starts_with("../"), "{given}");
        let saved = h.ok("session.save", json!({"path": given}));
        assert_eq!(
            saved["path"],
            json!(given),
            "the result names the path as given"
        );
        assert!(Path::new(&scene).is_file());
        assert_eq!(
            h.engine.file_path(),
            scene,
            "the session's file is absolute"
        );
        let info = h.ok("session.info", json!({"producer": true}));
        assert_eq!(info["filepath"], json!(scene));
        assert_eq!(info["producer"]["content"].as_str().unwrap().len(), 64);

        // A copy by a relative path is written where it names, and the session stays.
        let copy = h.path("sub/../copy.blend");
        h.ok(
            "session.save",
            json!({"path": relative(&copy), "copy": true}),
        );
        assert!(Path::new(&h.path("copy.blend")).is_file());
        assert_eq!(h.engine.file_path(), scene);

        h.ok("session.reset", json!({}));
        let opened = h.ok("session.open", json!({"path": given}));
        assert_eq!(opened["path"], json!(given));
        assert_eq!(h.engine.file_path(), scene);
        let info = h.ok("session.info", json!({"producer": true}));
        assert_eq!(info["filepath"], json!(scene));
        assert!(info["producer"]["content"].is_string());
        // Dots in an absolute path are folded too.
        h.ok(
            "session.open",
            json!({"path": h.path("sub/./../sub/scene.blend")}),
        );
        assert_eq!(h.engine.file_path(), scene);
    }

    #[test]
    fn a_save_that_cannot_be_written_makes_no_folder() {
        let mut h = Harness::factory();
        // A file name no file system takes, under folders that do not exist yet.
        let path = h.path(&format!("new/deeper/{}.blend", "n".repeat(300)));
        let failed = h.err("session.save", json!({"path": path}));
        assert_eq!(failed.code, ErrorCode::BlenderError);
        assert!(
            !Path::new(&h.path("new")).exists(),
            "the folders made for it are gone"
        );
        assert_eq!(h.engine.file_path(), "");
        // Folders that were there stay.
        std::fs::create_dir_all(h.path("there")).unwrap();
        let path = h.path(&format!("there/new/{}.blend", "n".repeat(300)));
        h.err("session.save", json!({"path": path}));
        assert!(Path::new(&h.path("there")).is_dir());
        assert!(!Path::new(&h.path("there/new")).exists());
    }
    #[test]
    fn a_failed_or_refused_save_changes_nothing() {
        let mut h = Harness::factory();
        h.state.dirty = true;
        // The target's parent is a file, so nothing can be written under it.
        let blocker = h.path("blocker");
        std::fs::write(&blocker, b"file").unwrap();
        let failed = h.err(
            "session.save",
            json!({"path": format!("{blocker}/scene.blend")}),
        );
        assert_eq!(failed.code, ErrorCode::BlenderError);
        assert_eq!(h.engine.file_path(), "");
        assert!(h.state.dirty);

        h.state.access.read_only = true;
        let path = h.path("read-only.blend");
        for copy in [false, true] {
            let refused = h.err("session.save", json!({"path": path, "copy": copy}));
            assert_eq!(refused.code, ErrorCode::InvalidState);
            assert!(
                refused.message.contains("read_only session"),
                "{}",
                refused.message
            );
        }
        h.state.access.read_only = false;
        h.state.access.stale = Some("/projects/film/shot.blend".into());
        let stale = h.err("session.save", json!({"path": path}));
        assert_eq!(stale.code, ErrorCode::InvalidState);
        assert!(stale.message.contains("stale scene"), "{}", stale.message);
        assert!(!Path::new(&path).exists());
        assert!(h.state.dirty);
    }

    #[test]
    fn a_save_leaves_out_what_nothing_uses() {
        let mut h = Harness::factory();
        h.engine.create(Kind::Material, "Orphan").unwrap();
        let kept = h.engine.create(Kind::Material, "Kept").unwrap();
        h.engine
            .set_json(kept, "use_fake_user", json!(true))
            .unwrap();
        let live = h.engine.document().as_bytes().to_vec();
        let materials = |engine: &NativeEngine| -> Vec<String> {
            let mut names: Vec<String> = engine
                .document()
                .ids("MA")
                .map(|id| id.id_name().to_string())
                .collect();
            names.sort();
            names
        };

        let snapshot = h.ok("snapshot.save", json!({"name": "all"}));
        for (name, params) in [
            ("copy.blend", json!({"copy": true})),
            ("packed.blend", json!({"copy": true, "compress": true})),
            ("own.blend", json!({})),
        ] {
            let path = h.path(name);
            let mut params = params;
            params["path"] = json!(path);
            let saved = h.ok("session.save", params);
            assert_eq!(saved["bytes"], std::fs::metadata(&path).unwrap().len());
            let written = NativeEngine::open(&path).expect("the saved file opens");
            assert_eq!(materials(&written), ["Kept"], "{name}");
            assert_eq!(written.document().ids("OB").count(), 3, "{name}");
            // The session keeps what the save left out.
            assert_eq!(h.engine.document().as_bytes(), live, "{name}");
            assert_eq!(materials(&h.engine), ["Kept", "Orphan"], "{name}");
        }
        assert!(
            (std::fs::metadata(h.path("own.blend")).unwrap().len() as usize) < live.len(),
            "the file is the scene without the orphan"
        );
        // A snapshot is the exact scene: restoring it brings the orphan back.
        assert_eq!(snapshot["bytes"], live.len());
        h.ok("session.reset", json!({}));
        h.ok("session.open", json!({"path": h.path("own.blend")}));
        assert_eq!(materials(&h.engine), ["Kept"]);
        h.ok("snapshot.restore", json!({"name": "all"}));
        assert_eq!(materials(&h.engine), ["Kept", "Orphan"]);
    }

    #[test]
    fn a_missing_library_of_a_used_datablock_is_reported() {
        // Nothing stores a user count for the linked Cube: the scene uses it through its
        // override, and that is what the written file says.
        let mut h = Harness::factory();
        let master = h.path("a/lib.blend");
        let scene = h.path("a/scene.blend");
        h.ok("session.save", json!({"path": master, "copy": true}));
        h.ok("session.reset", json!({}));
        h.ok("session.save", json!({"path": scene}));
        h.engine
            .library_json(
                "load",
                &json!({
                    "path": "//lib.blend",
                    "link": true,
                    "override": true,
                    "relative": true,
                    "datablocks": {"objects": ["Cube"]},
                })
                .to_string(),
            )
            .expect("link the master");
        let saved = h.ok("session.save", json!({"path": scene}));
        assert!(saved.get("problems").is_none(), "{saved}");

        // With BLO_WRITE_PATH_REMAP_RELATIVE, saving a copy to b/copy.blend remaps
        // //lib.blend -> //../a/lib.blend so the library still resolves with zero losses.
        let copy = h.ok(
            "session.save",
            json!({"path": h.path("b/copy.blend"), "copy": true}),
        );
        assert!(copy.get("problems").is_none(), "{copy}");
        let copy_eng = NativeEngine::open(h.path("b/copy.blend")).unwrap();
        let copy_li = copy_eng.document().ids("LI").next().unwrap();
        let copy_path = if copy_li.field("filepath").is_some() {
            copy_li.string("filepath")
        } else {
            copy_li.string("name")
        };
        assert_eq!(copy_path, "//../a/lib.blend");
        std::fs::remove_file(&master).unwrap();
        let lost = h.ok("session.save", json!({"path": scene}));
        assert_eq!(
            lost["problems"]["top"][0]["code"], "missing_library",
            "{lost}"
        );
    }

    #[test]
    fn an_unused_linked_datablock_is_not_written() {
        // A master whose material nothing uses, written exactly so that it holds it.
        let mut master = Harness::factory();
        master.engine.create(Kind::Material, "Spare").unwrap();
        let library = master.path("lib.blend");
        master.engine.file_save(&library, true, false).unwrap();

        let mut h = Harness::factory();
        let scene = h.path("scene.blend");
        h.ok("session.save", json!({"path": scene}));
        h.engine
            .library_json(
                "load",
                &json!({"path": library, "link": true, "datablocks": {"materials": ["Spare"]}})
                    .to_string(),
            )
            .expect("link the material");
        assert_eq!(h.engine.document().ids("MA").count(), 1);
        assert_eq!(h.engine.document().ids("LI").count(), 1);
        std::fs::remove_file(&library).unwrap();

        let saved = h.ok("session.save", json!({"path": scene}));
        assert!(
            saved.get("problems").is_none(),
            "nothing written needs the library: {saved}"
        );
        // The session still holds the link; the file it wrote does not.
        assert_eq!(h.engine.document().ids("MA").count(), 1);
        h.ok("session.reset", json!({}));
        let opened = h.ok("session.open", json!({"path": scene}));
        assert_eq!(opened["object_count"], 3);
        assert_eq!(h.engine.document().ids("MA").count(), 0);
        assert_eq!(h.engine.document().ids("LI").count(), 0);
    }

    #[test]
    fn the_written_file_stores_the_users_of_linked_data() {
        let mut h = Harness::factory();
        let master = h.path("lib.blend");
        let scene = h.path("scene.blend");
        h.ok("session.save", json!({"path": master, "copy": true}));
        h.ok("session.reset", json!({}));
        h.ok("session.save", json!({"path": scene}));
        h.engine
            .library_json(
                "load",
                &json!({
                    "path": "//lib.blend",
                    "link": true,
                    "override": true,
                    "relative": true,
                    "datablocks": {"objects": ["Cube"]},
                })
                .to_string(),
            )
            .expect("link the master");

        // The linked Cube, its mesh and the override in the scene, by where they come from.
        let linked = |engine: &NativeEngine, code: &str, from_library: bool| {
            engine
                .document()
                .ids(code)
                .find(|id| id.id_name() == "Cube" && (id.ptr("id.lib") != 0) == from_library)
                .map(|id| id.int("id.us"))
                .unwrap_or_else(|| panic!("{code} Cube, linked: {from_library}"))
        };
        // Counts as a file from elsewhere may store them: wrong both ways.
        let document = h.engine.document();
        let mut bytes = document.as_bytes().to_vec();
        for (code, from_library, stored) in
            [("OB", true, 77i32), ("ME", true, -3), ("OB", false, 0)]
        {
            let id = document
                .ids(code)
                .find(|id| id.id_name() == "Cube" && (id.ptr("id.lib") != 0) == from_library)
                .unwrap();
            let at = document.block(id.old()).unwrap().start + id.field("id.us").unwrap().offset();
            bytes[at..at + 4].copy_from_slice(&stored.to_le_bytes());
        }
        std::fs::write(&scene, &bytes).unwrap();
        h.ok("session.open", json!({"path": scene}));
        assert_eq!(linked(&h.engine, "OB", true), 77);

        h.ok("session.save", json!({"path": scene}));
        assert_eq!(
            linked(&h.engine, "OB", true),
            77,
            "the session's document is not rewritten"
        );
        h.ok("session.reset", json!({}));
        h.ok("session.open", json!({"path": scene}));
        // The override refers to the linked object, both hold the linked mesh, and the scene
        // holds the override.
        assert_eq!(linked(&h.engine, "OB", true), 1);
        assert_eq!(linked(&h.engine, "ME", true), 2);
        assert!(linked(&h.engine, "OB", false) >= 1);
        let library = h.engine.document().ids("LI").next().expect("the library");
        assert_eq!(library.int("id.us"), 2, "the datablocks written from it");
        // Saved again, the file is the same: the counts it stores are its own.
        let written = std::fs::read(&scene).unwrap();
        h.ok("session.save", json!({"path": scene}));
        assert_eq!(std::fs::read(&scene).unwrap(), written);
    }
    #[test]
    fn a_save_ends_the_previous_files_access() {
        let mut h = Harness::factory();
        h.state.loaded_source = Some(crate::state::LoadedSource {
            file: "/a.blend".into(),
            source: "/a.blend".into(),
            hash: "00".into(),
        });
        h.ok(
            "session.save",
            json!({"path": h.path("copy.blend"), "copy": true}),
        );
        assert!(
            h.state.loaded_source.is_some(),
            "a copy is not the open file"
        );
        h.ok("session.save", json!({"path": h.path("own.blend")}));
        assert!(h.state.loaded_source.is_none());
    }

    #[test]
    fn reopen_losses_become_one_warning_per_kind() {
        assert!(reopen_loss_issues(&json!({})).is_empty());
        let losses = json!({
            "missing_libraries": {
                "total": 5,
                "items": [
                    {"name": "props.blend", "filepath": "//lib/props.blend"},
                    {"name": "set.blend", "filepath": "/abs/set.blend"},
                ],
            },
            "override_copies": {
                "total": 1,
                "items": [{"type": "Object", "name": "Fig.001", "copy_of": "Fig"}],
            },
            "override_stale_operations": {
                "total": 1,
                "items": [{"type": "Object", "name": "Fig", "collection": "objects", "property": "location"}],
            },
        });
        let issues = reopen_loss_issues(&losses);
        let codes: Vec<&str> = issues.iter().map(|i| i["code"].as_str().unwrap()).collect();
        assert_eq!(
            codes,
            [
                "override_copy_dropped",
                "override_stale_rule",
                "missing_library"
            ]
        );
        assert_eq!(
            issues[0]["message"].as_str().unwrap().rsplit(": ").next(),
            Some("Object 'Fig.001' (copy of 'Fig')")
        );
        assert!(
            issues[1]["fix_hint"]
                .as_str()
                .unwrap()
                .contains("D.objects.get(\"Fig\")")
        );
        let library = &issues[2];
        assert_eq!(library["severity"], "warning");
        assert_eq!(library["object"], "props.blend");
        assert_eq!(library["count"], 5);
        assert!(
            library["message"].as_str().unwrap().ends_with(
                "'props.blend' (//lib/props.blend), 'set.blend' (/abs/set.blend), 3 more"
            ),
            "{library}"
        );
        let block = crate::handlers::scene::problems(issues, None).expect("problems");
        assert_eq!(block["warnings"], 3);
        assert_eq!(block["errors"], 0);
        assert_eq!(block["top"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn save_as_remaps_relative_paths_across_directories() {
        let mut h = Harness::factory();
        std::fs::create_dir_all(h.path("proj/tex")).unwrap();
        std::fs::write(h.path("proj/tex/albedo.png"), b"png-bytes").unwrap();
        let orig = h.path("proj/scene.blend");
        h.ok("session.save", json!({"path": orig}));

        let img = h.engine.create(Kind::Image, "Albedo").unwrap();
        h.engine
            .set_image_filepath(img, "//tex/albedo.png")
            .unwrap();
        h.engine
            .set_json(img, "use_fake_user", json!(true))
            .unwrap();
        h.ok("session.save", json!({"path": orig}));

        // Save-As to a sibling/nested directory must remap //tex/albedo.png -> //../../proj/tex/albedo.png
        let moved = h.path("exports/v2/scene_moved.blend");
        h.ok("session.save", json!({"path": moved}));

        let reopened = NativeEngine::open(&moved).unwrap();
        let reopened_img = reopened.find(Kind::Image, "Albedo").unwrap();
        assert_eq!(
            reopened.image_filepath(reopened_img).unwrap(),
            "//../../proj/tex/albedo.png"
        );
        // Live session filepath and relative image path also moved together.
        assert_eq!(h.engine.file_path(), moved);
        let live_img = h.engine.find(Kind::Image, "Albedo").unwrap();
        assert_eq!(
            h.engine.image_filepath(live_img).unwrap(),
            "//../../proj/tex/albedo.png"
        );
    }

    #[test]
    fn save_honors_use_autopack_and_packs_external_images() {
        let mut h = Harness::factory();
        std::fs::create_dir_all(h.path("packdir")).unwrap();
        let tex_bytes = b"fake-png-image-payload";
        std::fs::write(h.path("packdir/color.png"), tex_bytes).unwrap();
        let scene = h.path("packdir/scene.blend");
        h.ok("session.save", json!({"path": scene}));

        let img = h.engine.create(Kind::Image, "Color").unwrap();
        h.engine
            .set_image_filepath(img, "//color.png")
            .unwrap();
        h.engine
            .set_json(img, "use_fake_user", json!(true))
            .unwrap();
        assert!(h.engine.image_packed_bytes(img).unwrap().is_none());

        // Enable D.use_autopack = true
        h.engine.set_use_autopack(true).unwrap();
        assert!(h.engine.use_autopack());

        h.ok("session.save", json!({"path": scene}));
        let reopened = NativeEngine::open(&scene).unwrap();
        let reopened_img = reopened.find(Kind::Image, "Color").unwrap();
        let packed = reopened
            .image_packed_bytes(reopened_img)
            .unwrap()
            .expect("image should be autopacked on save");
        assert_eq!(packed, tex_bytes);
    }

    #[test]
    fn save_synthesizes_override_ops_and_reports_override_properties_loss() {
        let mut h = Harness::factory();
        let master = h.path("lib/master.blend");
        let shot = h.path("lib/shot.blend");
        h.ok("session.save", json!({"path": master, "copy": true}));
        h.ok("session.reset", json!({}));
        h.ok("session.save", json!({"path": shot}));
        h.engine
            .library_json(
                "load",
                &json!({
                    "path": "//master.blend",
                    "link": true,
                    "override": true,
                    "relative": true,
                    "datablocks": {"objects": ["Cube"]},
                })
                .to_string(),
            )
            .unwrap();

        // Find the local override Cube and move its location + add a new custom property
        // (which does not exist in the library and therefore triggers override_property_dropped).
        let cube = h
            .engine
            .items(Kind::Object)
            .into_iter()
            .find(|&ob| {
                h.engine
                    .value(ob)
                    .is_ok_and(|v| v.id_name() == "Cube" && v.ptr("id.lib") == 0)
            })
            .unwrap();
        h.engine
            .set_vec(cube, "location", &[3.0, 4.0, 5.0])
            .unwrap();
        h.engine
            .idprop_set(cube, "shot_only_prop", json!(42))
            .unwrap();

        let saved = h.ok("session.save", json!({"path": shot}));
        // 1. Override diff operation for "location" was synthesized into the saved file.
        let reopened = NativeEngine::open(&shot).unwrap();
        let ov_cube = reopened
            .document()
            .ids("OB")
            .find(|v| v.id_name() == "Cube" && v.ptr("id.lib") == 0)
            .unwrap();
        let ov = ov_cube.follow("id.override_library").unwrap();
        let paths: Vec<String> = ov
            .list("properties")
            .map(|p| p.string("rna_path").to_owned())
            .collect();
        assert!(
            paths.iter().any(|p| p == "location"),
            "expected synthesized location override op, got {paths:?}"
        );
        // 2. Non-library custom property was reported as override_property_dropped in problems.
        assert_eq!(
            saved["problems"]["top"][0]["code"], "override_property_dropped",
            "{saved}"
        );
        assert!(
            saved["problems"]["top"][0]["message"]
                .as_str()
                .unwrap()
                .contains("shot_only_prop"),
            "{saved}"
        );
    }
}
