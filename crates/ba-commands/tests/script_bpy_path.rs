//! bpy.path in JavaScript: "//" resolves against the open file's own directory like
//! bpy.data.filepath, and the string helpers give what path.py (POSIX os.path) gives.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::path::PathBuf;

/// An installed library older than the binding runs scripts without D and C; skip then.
fn rna_available() -> bool {
    let available = blender_sys::rna::available();
    if !available {
        eprintln!("skipped: {}", blender_sys::rna::UNAVAILABLE);
    }
    available
}

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-script-bpy-path"),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    /// The program's result.
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-bpy-path-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::canonicalize(&dir).unwrap()
}

/// A string's JSON literal, to put a path into a program.
fn js(path: &std::path::Path) -> String {
    format!("{:?}", path.to_string_lossy())
}

/// An unsaved file has no directory: "//" joins onto nothing, and relpath counts from the
/// working directory, as os.path.relpath does.
#[test]
fn an_unsaved_file_leaves_double_slash_and_relpath_resolves_against_the_cwd() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let cwd = std::env::current_dir().unwrap();
        let out = s.run(&format!(
            r#"return {{
              filepath: D.filepath,
              abspath: bpy.path.abspath("//x/y.blend"),
              empty_start: bpy.path.abspath("//y.blend", {{start: ""}}),
              plain: bpy.path.abspath("x/../y.blend"),
              relpath: bpy.path.relpath({}),
              already: bpy.path.relpath("//x/y.blend"),
            }};"#,
            js(&cwd.join("x/y.blend"))
        ));
        assert_eq!(out["filepath"], json!(""), "{out}");
        assert_eq!(out["abspath"], json!("x/y.blend"), "{out}");
        assert_eq!(out["empty_start"], json!("y.blend"), "{out}");
        assert_eq!(out["plain"], json!("x/../y.blend"), "{out}");
        assert_eq!(out["relpath"], json!("//x/y.blend"), "{out}");
        assert_eq!(out["already"], json!("//x/y.blend"), "{out}");
    });
}

/// The same calls on a saved file: "//" is its directory, and relpath gives "//" back.
#[test]
fn abspath_and_relpath_resolve_against_the_saved_file() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let dir = temp_dir("saved");
        let blend = dir.join("shot.blend");
        s.ok("session.save", json!({"path": blend.to_string_lossy()}));
        let deep = dir.join("x/deep");
        let here = dir.join("x/y.blend");
        let lib = dir.join("libs/t.png");
        let out = s.run(&format!(
            r#"return {{
              abspath: bpy.path.abspath("//x/y.blend"),
              start: bpy.path.abspath("//y.blend", {{start: {x}}}),
              library: bpy.path.abspath("//t.png", {{library: {{filepath: "//libs/lib.blend"}}}}),
              relpath: bpy.path.relpath({here}),
              relpath_start: bpy.path.relpath({here}, {{start: {x}}}),
              relpath_deep: bpy.path.relpath({here}, {{start: {deep}}}),
            }};"#,
            x = js(&dir.join("x")),
            here = js(&here),
            deep = js(&deep)
        ));
        assert_eq!(out["abspath"], json!(here.to_string_lossy()), "{out}");
        assert_eq!(
            out["start"],
            json!(dir.join("x/y.blend").to_string_lossy()),
            "{out}"
        );
        assert_eq!(out["library"], json!(lib.to_string_lossy()), "{out}");
        assert_eq!(out["relpath"], json!("//x/y.blend"), "{out}");
        assert_eq!(out["relpath_start"], json!("//y.blend"), "{out}");
        assert_eq!(out["relpath_deep"], json!("//../y.blend"), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// The string helpers, on the values path.py gives for the same input.
#[test]
fn path_helpers_give_what_bpy_gives() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"return {
              base: ["//x/y.blend", "/a/b/", "a", ""].map((p) => bpy.path.basename(p)),
              ext: [
                bpy.path.ensure_ext("/a/x", ".blend"),
                bpy.path.ensure_ext("/a/x.BLEND", ".blend"),
                bpy.path.ensure_ext("/a/x.BLEND", ".blend", {case_sensitive: true}),
                bpy.path.ensure_ext("/a/x.tar", ".tar.gz"),
                bpy.path.ensure_ext("/a/x.tar.gz", ".tar.gz"),
              ],
              clean: [
                bpy.path.clean_name("a b/c:d"),
                bpy.path.clean_name("a-b_c", {replace: "-"}),
                bpy.path.clean_name("café-ÿ"),
              ],
              display: [
                bpy.path.display_name("my_file.blend"),
                bpy.path.display_name("Dir/SomeName.png"),
                bpy.path.display_name("__lib_x.py", {has_ext: false}),
                bpy.path.display_name("a_colon_b_plus_c_slash_d.blend"),
                bpy.path.display_name("a\ud800b"),
              ],
              from_filepath: bpy.path.display_name_from_filepath("/a/b/col:on_x.png"),
              to_filepath: bpy.path.display_name_to_filepath("col:on_x"),
              subdir: [
                bpy.path.is_subdir("/a/b/c", "/a/b"),
                bpy.path.is_subdir("/a/b", "/a/b"),
                bpy.path.is_subdir("/a/bc", "/a/b"),
                bpy.path.is_subdir("/a/b/c", "/a/"),
                bpy.path.is_subdir("/a/b/../c", "/a/b/.."),
                bpy.path.is_subdir("/a//b/c/", "/a/b"),
                bpy.path.is_subdir("//a", "//"),
                bpy.path.is_subdir("/a//b", "/a/b"),
              ],
              rel: [
                bpy.path.relpath("/a/../..", {start: "/"}),
                bpy.path.relpath("/a/b/c/../../d", {start: "/a/b"}),
                bpy.path.relpath("//a", {start: "///"}),
              ],
              sep: bpy.path.native_pathsep("a\\b\\c"),
              reduced: bpy.path.reduce_dirs(["/a/b", "/a/b/c/deep", "/x"]),
              kept: bpy.path.reduce_dirs(["/a/b", "/a/bc"]),
              image: [bpy.path.extensions_image instanceof Set, bpy.path.extensions_image.has(".png"), bpy.path.extensions_image.has(".exr")],
              movie: [bpy.path.extensions_movie.has(".mp4"), bpy.path.extensions_movie.has(".png")],
              audio: [bpy.path.extensions_audio.has(".wav"), bpy.path.extensions_audio.has(".mp4")],
              thrown: (() => { try { bpy.path.clean_name("x", {replace: "ab"}); return false; } catch (e) { return true; } })(),
            };"#,
        );
        assert_eq!(
            out["base"],
            json!(["y.blend", "", "a", ""]),
            "basename: {out}"
        );
        assert_eq!(
            out["ext"],
            json!([
                "/a/x.blend",
                "/a/x.BLEND",
                "/a/x.BLEND.blend",
                "/a/x.tar.tar.gz",
                "/a/x.tar.gz"
            ]),
            "ensure_ext: {out}"
        );
        assert_eq!(
            out["clean"],
            json!(["a_b_c_d", "a-b_c", "caf_-ÿ"]),
            "clean_name: {out}"
        );
        assert_eq!(
            out["display"],
            json!(["My File", "SomeName", "Lib X.Py", "A:B+C/D", "A?B"]),
            "display_name: {out}"
        );
        assert_eq!(out["from_filepath"], json!("col:on_x"), "{out}");
        assert_eq!(out["to_filepath"], json!("col_colon_on_x"), "{out}");
        assert_eq!(
            out["subdir"],
            json!([true, false, false, true, true, true, true, false]),
            "is_subdir: {out}"
        );
        assert_eq!(
            out["rel"],
            json!(["//.", "//../d", "//a"]),
            "relpath: {out}"
        );
        assert_eq!(out["sep"], json!("a/b/c"), "{out}");
        assert_eq!(out["reduced"], json!(["/x", "/a/b"]), "{out}");
        assert_eq!(out["kept"], json!(["/a/b", "/a/bc"]), "{out}");
        assert_eq!(out["image"], json!([true, true, true]), "{out}");
        assert_eq!(out["movie"], json!([true, false]), "{out}");
        assert_eq!(out["audio"], json!([true, false]), "{out}");
        assert_eq!(out["thrown"], json!(true), "{out}");
    });
}

/// resolve_ncase matches each component's case to the directory entries that exist, and gives
/// the path back when a component has no match. Like bpy, it gives a path that exists back as
/// it is, and on a case-insensitive filesystem (macOS's default) a path in the wrong case exists.
#[test]
fn resolve_ncase_matches_directory_entries() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let dir = temp_dir("ncase");
        std::fs::create_dir_all(dir.join("Dir/Sub")).unwrap();
        std::fs::write(dir.join("Dir/Sub/File.TXT"), "").unwrap();
        let out = s.run(&format!(
            r#"return [
              bpy.path.resolve_ncase({file}),
              bpy.path.resolve_ncase({trailing}),
              bpy.path.resolve_ncase({subdir}),
              bpy.path.resolve_ncase({missing}),
              bpy.path.resolve_ncase({found}),
            ];"#,
            file = js(&dir.join("dir/sub/file.txt")),
            trailing = js(&dir.join("dir/sub/")),
            subdir = js(&dir.join("dir/SUB")),
            missing = js(&dir.join("dir/sub/missing.txt")),
            found = js(&dir.join("Dir/Sub/File.TXT"))
        ));
        let expected = if dir.join("dir/sub/file.txt").exists() {
            json!([
                dir.join("dir/sub/file.txt").to_string_lossy(),
                format!("{}/", dir.join("dir/sub").to_string_lossy()),
                dir.join("dir/SUB").to_string_lossy(),
                dir.join("dir/sub/missing.txt").to_string_lossy(),
                dir.join("Dir/Sub/File.TXT").to_string_lossy(),
            ])
        } else {
            json!([
                dir.join("Dir/Sub/File.TXT").to_string_lossy(),
                format!("{}/", dir.join("Dir/Sub").to_string_lossy()),
                dir.join("Dir/Sub").to_string_lossy(),
                dir.join("dir/sub/missing.txt").to_string_lossy(),
                dir.join("Dir/Sub/File.TXT").to_string_lossy(),
            ])
        };
        assert_eq!(out, expected, "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
