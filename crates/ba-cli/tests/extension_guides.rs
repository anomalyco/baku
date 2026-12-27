use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

fn ba_bin() -> PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}

struct Sandbox {
    _root: TempDir,
    ext_dir: PathBuf,
    xdg_data: PathBuf,
    home: PathBuf,
    cwd: PathBuf,
}

impl Sandbox {
    fn new() -> Self {
        let root = TempDir::new().expect("tempdir");
        let ext_dir = root.path().join("extensions");
        let xdg_data = root.path().join("xdg_data");
        let home = root.path().join("home");
        let cwd = root.path().join("project");
        for d in [&ext_dir, &xdg_data, &home, &cwd] {
            fs::create_dir_all(d).expect("create sandbox dir");
        }
        Self {
            _root: root,
            ext_dir,
            xdg_data,
            home,
            cwd,
        }
    }

    fn run(&self, args: &[&str]) -> Output {
        self.run_with_ext_dirs(std::slice::from_ref(&self.ext_dir), args)
    }

    fn run_with_ext_dirs(&self, dirs: &[PathBuf], args: &[&str]) -> Output {
        let joined = std::env::join_paths(dirs).expect("join BA_EXTENSIONS_DIR");
        Command::new(ba_bin())
            .args(args)
            .current_dir(&self.cwd)
            .env("BA_EXTENSIONS_DIR", joined)
            .env("XDG_DATA_HOME", &self.xdg_data)
            .env("HOME", &self.home)
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .output()
            .expect("spawn ba")
    }
}

fn write_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, bytes).expect("write file");
}

fn expected_guide_output(ext_dir: &Path, body: &[u8]) -> Vec<u8> {
    let canonical = fs::canonicalize(ext_dir).expect("canonicalize ext dir");
    let mut out = format!("Extension directory: {}\n\n", canonical.display()).into_bytes();
    out.extend_from_slice(body);
    out
}

#[test]
fn guide_list_and_overview_discover_installed_extensions_and_skip_guideless() {
    let sb = Sandbox::new();

    let base_list_out = sb.run(&["guide", "--list"]);
    assert!(base_list_out.status.success());
    assert!(base_list_out.stderr.is_empty());
    let base_list = String::from_utf8(base_list_out.stdout).expect("utf8");

    let base_full_out = sb.run(&["guide"]);
    assert!(base_full_out.status.success());
    assert!(base_full_out.stderr.is_empty());
    let base_full = String::from_utf8(base_full_out.stdout).expect("utf8");

    // An extension without GUIDE.md/guide.md must not alter --list or overview output.
    write_file(
        &sb.ext_dir.join("acme.silent/extension.toml"),
        b"[extension]\nid = \"acme.silent\"\nversion = \"1.0.0\"\nsummary = \"No guide\"\n",
    );
    assert_eq!(sb.run(&["guide", "--list"]).stdout, base_list.as_bytes());
    assert_eq!(sb.run(&["guide"]).stdout, base_full.as_bytes());

    // Add three extensions with guides: directory-only, manifest + lowercase guide.md,
    // and blank guide falling back to [extension].summary.
    write_file(
        &sb.ext_dir.join("acme.widget/GUIDE.md"),
        "# Acme Widget — procedural widgets\n\nUsage:\n  acme.widget.spawn\n".as_bytes(),
    );
    write_file(
        &sb.ext_dir.join("beta-gadget/extension.toml"),
        b"[extension]\nid = \"beta.gadget\"\nversion = \"0.1.0\"\nsummary = \"Unused fallback\"\n",
    );
    write_file(
        &sb.ext_dir.join("beta-gadget/guide.md"),
        b"## Beta Gadget toolkit\nLine two",
    );
    write_file(
        &sb.ext_dir.join("gamma.blank/extension.toml"),
        b"[extension]\nid = \"gamma.blank\"\nversion = \"0.1.0\"\nsummary = \"Manifest fallback summary\"\n",
    );
    write_file(&sb.ext_dir.join("gamma.blank/GUIDE.md"), b"   \n###\n\n");

    let expected_section = concat!(
        "Installed extension guides:\n",
        "  acme.widget  Acme Widget — procedural widgets (ba guide acme.widget)\n",
        "  beta.gadget  Beta Gadget toolkit (ba guide beta.gadget)\n",
        "  gamma.blank  Manifest fallback summary (ba guide gamma.blank)\n",
    );

    let list_out = sb.run(&["guide", "--list"]);
    assert!(list_out.status.success());
    assert!(list_out.stderr.is_empty());
    assert_eq!(
        String::from_utf8(list_out.stdout).expect("utf8"),
        format!("{base_list}\n{expected_section}")
    );

    let short_list_out = sb.run(&["guide", "-l"]);
    assert!(short_list_out.status.success());
    assert_eq!(
        String::from_utf8(short_list_out.stdout).expect("utf8"),
        format!("{base_list}\n{expected_section}")
    );

    let full_out = sb.run(&["guide"]);
    assert!(full_out.status.success());
    assert!(full_out.stderr.is_empty());
    let full = String::from_utf8(full_out.stdout).expect("utf8");
    assert_eq!(full, format!("{base_full}\n{expected_section}"));
}

#[test]
fn bare_guide_is_compact_and_all_indexed_sections_succeed() {
    let sb = Sandbox::new();

    let bare_out = sb.run(&["guide"]);
    assert!(bare_out.status.success());
    assert!(bare_out.stderr.is_empty());
    let bare_len = bare_out.stdout.len();
    assert!(bare_len > 0 && bare_len <= 4096, "bare ba guide is {bare_len} bytes (limit 4096)");

    let all_out = sb.run(&["guide", "all"]);
    assert!(all_out.status.success());
    assert!(all_out.stderr.is_empty());
    let all_len = all_out.stdout.len();
    assert!(
        all_len > bare_len * 5,
        "expected ba guide all ({all_len} bytes) > 5x bare ba guide ({bare_len} bytes)"
    );

    let sections = [
        "run",
        "edit",
        "shape",
        "materials",
        "shaders",
        "bake",
        "assets",
        "snow",
        "fluid",
        "rig",
        "scene",
        "qa",
        "farm",
        "all",
    ];
    for section in sections {
        let out = sb.run(&["guide", section]);
        assert!(out.status.success(), "ba guide {section} failed: {out:?}");
        assert!(out.stderr.is_empty(), "ba guide {section} wrote stderr: {:?}", out.stderr);
        assert!(
            !out.stdout.trim_ascii().is_empty(),
            "ba guide {section} returned empty output"
        );
    }
}

#[test]
fn guide_prints_extension_guide_bytes_verbatim_and_resolves_aliases() {
    let sb = Sandbox::new();

    let widget_bytes = b"# Acme Widget\n\nExact bytes.\n  indented line\n";
    write_file(&sb.ext_dir.join("acme.widget/GUIDE.md"), widget_bytes);

    // Intentionally omit trailing newline to verify verbatim output.
    let gadget_bytes = b"# Beta Gadget\nNo trailing newline";
    write_file(
        &sb.ext_dir.join("beta-gadget-dir/extension.toml"),
        b"[extension]\nid = \"beta.gadget\"\nversion = \"1.0.0\"\n",
    );
    write_file(&sb.ext_dir.join("beta-gadget-dir/guide.md"), gadget_bytes);

    let expected_widget = expected_guide_output(&sb.ext_dir.join("acme.widget"), widget_bytes);
    for query in ["acme.widget", "ACME.WIDGET", "acme-widget", "acme_widget", "widget"] {
        let out = sb.run(&["guide", query]);
        assert!(out.status.success(), "query {query} failed: {out:?}");
        assert!(out.stderr.is_empty());
        assert_eq!(out.stdout, expected_widget, "query {query}");
    }

    let expected_gadget = expected_guide_output(&sb.ext_dir.join("beta-gadget-dir"), gadget_bytes);
    for query in ["beta.gadget", "beta-gadget-dir", "beta-gadget", "beta_gadget", "gadget"] {
        let out = sb.run(&["guide", query]);
        assert!(out.status.success(), "query {query} failed: {out:?}");
        assert!(out.stderr.is_empty());
        assert_eq!(out.stdout, expected_gadget, "query {query}");
    }

    // Direct extension directory in BA_EXTENSIONS_DIR.
    let solo_dir = sb._root.path().join("solo-ext");
    let solo_bytes = b"# Solo\nDirect directory entry.\n";
    write_file(&solo_dir.join("GUIDE.md"), solo_bytes);
    let expected_solo = expected_guide_output(&solo_dir, solo_bytes);
    let solo_out = sb.run_with_ext_dirs(&[solo_dir], &["guide", "solo-ext"]);
    assert!(solo_out.status.success());
    assert_eq!(solo_out.stdout, expected_solo);

    // Project-local <cwd>/.baku/extensions discovery.
    let local_dir = sb.cwd.join(".baku/extensions/local.tool");
    let local_bytes = b"# Local Tool\nProject-scoped guide.\n";
    write_file(&local_dir.join("GUIDE.md"), local_bytes);
    let local_out = sb.run(&["guide", "local.tool"]);
    assert!(local_out.status.success());
    assert_eq!(local_out.stdout, expected_guide_output(&local_dir, local_bytes));
}

#[test]
fn guide_precedence_deduplication_and_ambiguous_alias_rejection() {
    let sb = Sandbox::new();
    let dir_high = sb._root.path().join("ext_high");
    let dir_low = sb._root.path().join("ext_low");
    let high_bytes = b"# High\nhigh body\n";
    let low_bytes = b"# Low\nlow body\n";
    let other_bytes = b"# Other\nother body\n";
    write_file(&dir_high.join("acme.widget/GUIDE.md"), high_bytes);
    write_file(&dir_low.join("acme.widget/GUIDE.md"), low_bytes);
    write_file(&dir_low.join("other.widget/GUIDE.md"), other_bytes);

    let expected_high = expected_guide_output(&dir_high.join("acme.widget"), high_bytes);
    let expected_other = expected_guide_output(&dir_low.join("other.widget"), other_bytes);
    let dirs = vec![dir_high, dir_low];
    let out = sb.run_with_ext_dirs(&dirs, &["guide", "acme.widget"]);
    assert!(out.status.success());
    assert_eq!(out.stdout, expected_high);

    let other_out = sb.run_with_ext_dirs(&dirs, &["guide", "other.widget"]);
    assert!(other_out.status.success());
    assert_eq!(other_out.stdout, expected_other);

    let base_list = String::from_utf8(sb.run(&["guide", "--list"]).stdout).expect("utf8");
    let list = String::from_utf8(sb.run_with_ext_dirs(&dirs, &["guide", "--list"]).stdout)
        .expect("utf8");
    let expected_section = concat!(
        "Installed extension guides:\n",
        "  acme.widget   High (ba guide acme.widget)\n",
        "  other.widget  Other (ba guide other.widget)\n",
    );
    assert_eq!(list, format!("{base_list}\n{expected_section}"));

    // "widget" matches both acme.widget and other.widget -> rejected as unknown.
    let ambig = sb.run_with_ext_dirs(&dirs, &["guide", "widget"]);
    assert_eq!(ambig.status.code(), Some(2));
    assert!(ambig.stdout.is_empty());
    let err: Value = serde_json::from_slice(&ambig.stderr).expect("stderr json");
    assert_eq!(err["error"]["code"], "UNKNOWN_COMMAND");
    assert_eq!(
        err["error"]["message"],
        "error[BA401]: Unknown topic or command 'widget'"
    );
}

#[test]
fn builtin_sections_topics_and_commands_cannot_be_shadowed() {
    let sb = Sandbox::new();
    let builtins = ["snow", "fluid", "farm", "physics", "render.frame"];
    let baselines: Vec<(&str, Vec<u8>)> = builtins
        .iter()
        .map(|&name| {
            let out = sb.run(&["guide", name]);
            assert!(out.status.success(), "baseline {name} failed: {out:?}");
            (name, out.stdout)
        })
        .collect();

    for &name in &builtins {
        write_file(
            &sb.ext_dir.join(name).join("GUIDE.md"),
            b"# SHADOWED\nmust never win\n",
        );
    }

    for (name, expected) in baselines {
        let out = sb.run(&["guide", name]);
        assert!(out.status.success(), "shadow check {name} failed: {out:?}");
        assert_eq!(out.stdout, expected, "built-in {name} was shadowed");
    }
}

#[test]
fn unknown_topic_returns_ba401_listing_builtins_and_installed_extensions() {
    let sb = Sandbox::new();

    let empty_out = sb.run(&["guide", "no.such.topic"]);
    assert_eq!(empty_out.status.code(), Some(2));
    assert!(empty_out.stdout.is_empty());
    let empty_err: Value = serde_json::from_slice(&empty_out.stderr).expect("stderr json");
    assert_eq!(empty_err["ok"], false);
    assert_eq!(empty_err["error"]["code"], "UNKNOWN_COMMAND");
    assert_eq!(
        empty_err["error"]["message"],
        "error[BA401]: Unknown topic or command 'no.such.topic'"
    );
    let empty_hint = empty_err["error"]["fix_hint"].as_str().expect("fix_hint");
    let (sections_part, rest) = empty_hint
        .strip_prefix("Sections: ")
        .and_then(|s| s.split_once(". Topics: "))
        .expect("Sections and Topics clauses");
    assert_eq!(
        sections_part,
        "run, edit, shape, materials, shaders, bake, assets, snow, fluid, rig, scene, qa, farm, all"
    );
    let tail = ". Try ba guide --list, ba commands or ba search <words>.";
    let topics_part = rest.strip_suffix(tail).expect("empty hint suffix");
    assert!(!topics_part.is_empty());

    write_file(&sb.ext_dir.join("zeta.tool/GUIDE.md"), b"# Zeta\n");
    write_file(&sb.ext_dir.join("acme.widget/GUIDE.md"), b"# Acme\n");

    let out = sb.run(&["guide", "no.such.topic"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    let err: Value = serde_json::from_slice(&out.stderr).expect("stderr json");
    assert_eq!(err["error"]["code"], "UNKNOWN_COMMAND");
    assert_eq!(
        err["error"]["message"],
        "error[BA401]: Unknown topic or command 'no.such.topic'"
    );
    assert_eq!(
        err["error"]["fix_hint"].as_str().expect("fix_hint"),
        format!(
            "Sections: {sections_part}. Topics: {topics_part}. Installed extension guides: acme.widget, zeta.tool{tail}"
        )
    );
}

#[cfg(unix)]
#[test]
fn guide_symlink_escaping_extension_root_is_rejected_while_symlinked_ext_dir_works() {
    use std::os::unix::fs::symlink;

    let sb = Sandbox::new();
    let outside = sb._root.path().join("outside.md");
    write_file(&outside, b"# Secret\noutside root\n");

    let evil_dir = sb.ext_dir.join("evil.ext");
    fs::create_dir_all(&evil_dir).expect("create evil dir");
    symlink(&outside, evil_dir.join("GUIDE.md")).expect("symlink escaping guide");

    let real_ext = sb._root.path().join("real_ext");
    let good_bytes = b"# Good\nSymlinked extension directory.\n";
    write_file(&real_ext.join("GUIDE.md"), good_bytes);
    symlink(&real_ext, sb.ext_dir.join("good.ext")).expect("symlink ext dir");

    let evil_out = sb.run(&["guide", "evil.ext"]);
    assert_eq!(evil_out.status.code(), Some(2));
    assert!(evil_out.stdout.is_empty());
    let err: Value = serde_json::from_slice(&evil_out.stderr).expect("stderr json");
    assert_eq!(
        err["error"]["message"],
        "error[BA401]: Unknown topic or command 'evil.ext'"
    );

    let good_out = sb.run(&["guide", "good.ext"]);
    assert!(good_out.status.success());
    assert_eq!(good_out.stdout, expected_guide_output(&real_ext, good_bytes));

    // A GUIDE.md symlinked to a file inside a subdirectory of the extension root
    // must report the extension root directory, not the subdirectory.
    let nested_ext = sb.ext_dir.join("nested.ext");
    let nested_bytes = b"# Nested\nSee assets/preset.toml.\n";
    let nested_target = nested_ext.join("docs/GUIDE.md");
    write_file(&nested_target, nested_bytes);
    symlink(&nested_target, nested_ext.join("GUIDE.md")).expect("symlink internal guide");
    let nested_out = sb.run(&["guide", "nested.ext"]);
    assert!(nested_out.status.success());
    assert_eq!(
        nested_out.stdout,
        expected_guide_output(&nested_ext, nested_bytes)
    );
}

#[test]
fn guide_search_and_ba_search_match_installed_extension_guides() {
    let sb = Sandbox::new();
    write_file(
        &sb.ext_dir.join("acme.widget/GUIDE.md"),
        concat!(
            "# Acme Widget\n",
            "\n",
            "## KzvStage947\n",
            "Set `qvz947xpk` to wpx831 before baking.\n",
            "Another line mentioning QVZ947XPK in uppercase.\n",
        )
        .as_bytes(),
    );
    write_file(
        &sb.ext_dir.join("zqx.gmv947/GUIDE.md"),
        b"# Gizmo Toolkit\nGeneral overview without repeating the full id.\n",
    );

    let expected_hits = concat!(
        "ba guide acme.widget\textension-guide\tacme.widget:4 [KzvStage947] Set `qvz947xpk` to wpx831 before baking.\n",
        "ba guide acme.widget\textension-guide\tacme.widget:5 [KzvStage947] Another line mentioning QVZ947XPK in uppercase.\n",
    );

    let guide_search = sb.run(&["guide", "--search", "qvz947xpk"]);
    assert!(guide_search.status.success(), "{guide_search:?}");
    assert!(guide_search.stderr.is_empty());
    assert_eq!(
        String::from_utf8(guide_search.stdout).expect("utf8"),
        expected_hits
    );

    // `ba search` shares the same guide search path and matches case-insensitively.
    let top_search = sb.run(&["search", "QVZ947XPK"]);
    assert!(top_search.status.success(), "{top_search:?}");
    assert!(top_search.stderr.is_empty());
    assert_eq!(
        String::from_utf8(top_search.stdout).expect("utf8"),
        expected_hits
    );

    // Multi-word query combining section heading and line content.
    let section_search = sb.run(&["guide", "--search", "kzvstage947", "wpx831"]);
    assert!(section_search.status.success(), "{section_search:?}");
    assert_eq!(
        String::from_utf8(section_search.stdout).expect("utf8"),
        "ba guide acme.widget\textension-guide\tacme.widget:4 [KzvStage947] Set `qvz947xpk` to wpx831 before baking.\n"
    );

    // Heading-line match does not duplicate the bracketed section name.
    let heading_search = sb.run(&["guide", "--search", "kzvstage947"]);
    assert!(heading_search.status.success(), "{heading_search:?}");
    assert_eq!(
        String::from_utf8(heading_search.stdout).expect("utf8"),
        "ba guide acme.widget\textension-guide\tacme.widget:3 ## KzvStage947\n"
    );

    // Extension ID match when the guide body does not repeat the ID.
    let id_search = sb.run(&["guide", "--search", "zqx.gmv947"]);
    assert!(id_search.status.success(), "{id_search:?}");
    assert_eq!(
        String::from_utf8(id_search.stdout).expect("utf8"),
        "ba guide zqx.gmv947\textension-guide\tGizmo Toolkit\n"
    );

    // Unmatched query still exits 3 (not found).
    let miss = sb.run(&["guide", "--search", "zzqx991vkp"]);
    assert_eq!(miss.status.code(), Some(3));
}

#[test]
fn run_missing_extension_import_reports_clear_diagnostic_and_searched_dirs() {
    let sb = Sandbox::new();
    let runtime_dir = sb._root.path().join("runtime");
    fs::create_dir_all(&runtime_dir).expect("create runtime dir");

    let script = sb.cwd.join("scene.blood");
    write_file(
        &script,
        concat!(
            "use baku;\n",
            "// use commented_out_pkg;\n",
            "/*\n",
            "use block_commented_pkg;\n",
            "*/\n",
            "use missing_widget_pkg;\n",
            "pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
            "    let _ = \"use inside_string_pkg;\";\n",
            "    s.lint()?\n",
            "}\n",
        )
        .as_bytes(),
    );

    let rt_arg = runtime_dir.to_str().expect("utf8 runtime dir");
    let script_arg = script.to_str().expect("utf8 script path");
    let out = sb.run(&["--runtime-dir", rt_arg, "--no-start", "run", script_arg]);
    assert!(!out.status.success(), "expected failure, got {out:?}");
    assert!(out.stdout.is_empty(), "unexpected stdout: {:?}", out.stdout);

    let err: Value = serde_json::from_slice(&out.stderr).expect("stderr json");
    assert_eq!(err["ok"], false);
    assert_eq!(err["error"]["code"], "BLOOD_COMPILE_ERROR");

    let canonical_cwd = fs::canonicalize(&sb.cwd).expect("canonical cwd");
    let expected_msg = format!(
        "error: module/extension package 'missing_widget_pkg' is not installed (imported at {script_arg}:6)\n\
         Searched extension directories:\n\
         \x20 - {}\n\
         \x20 - {}\n\
         \x20 - {}\n\
         Run `ba guide --list` to list installed extension guides, or set BA_EXTENSIONS_DIR to the directory containing the extension.",
        sb.ext_dir.display(),
        canonical_cwd.join(".baku/extensions").display(),
        sb.xdg_data.join("baku/extensions").display(),
    );
    let actual_msg = err["error"]["message"].as_str().expect("error.message");
    assert_eq!(actual_msg, expected_msg);
    assert_eq!(
        err["error"]["fix_hint"].as_str().expect("error.fix_hint"),
        "Install the missing extension into ~/.local/share/baku/extensions/ or <project>/.baku/extensions/, or set BA_EXTENSIONS_DIR to its directory. Run `ba guide --list` to inspect installed extensions (or `ba farm ext add <id> --source <path|url>` for farm workers)."
    );
}

#[test]
fn guide_extension_subtopics_files_all_traversal_and_search() {
    let sb = Sandbox::new();
    let ext_dir = sb.ext_dir.join("demo.ext");
    let core = "# Demo Extension\n\nLean core overview.\n";
    let poses = "# Poses\n\nUse `zqv712pose` for relaxed stance.\n";
    let clothes = "# Clothes\n\nLayer jacket over shirt with `zqv712coat`.\n";
    write_file(&ext_dir.join("GUIDE.md"), core.as_bytes());
    write_file(&ext_dir.join("guides/poses.md"), poses.as_bytes());
    write_file(&ext_dir.join("guides/clothes.md"), clothes.as_bytes());
    // Decoy files outside `guides/` and outside `demo.ext/` for traversal checks.
    write_file(&ext_dir.join("escape.md"), b"# Must never be read\n");
    write_file(&sb.ext_dir.join("escape.md"), b"# Must never be read\n");
    write_file(&ext_dir.join("guides/notes.txt"), b"ignored non-markdown\n");

    #[cfg(unix)]
    {
        let outside = sb._root.path().join("outside-sub.md");
        write_file(&outside, b"# Secret subguide\n");
        std::os::unix::fs::symlink(&outside, ext_dir.join("guides/leak.md"))
            .expect("symlink escaping subguide");
    }

    let canonical = fs::canonicalize(&ext_dir).expect("canonical ext dir");

    // 1. `ba guide demo.ext` prints GUIDE.md + sorted 1-line topics footer.
    let root_out = sb.run(&["guide", "demo.ext"]);
    assert!(root_out.status.success(), "{root_out:?}");
    assert!(root_out.stderr.is_empty());
    assert_eq!(
        String::from_utf8(root_out.stdout).expect("utf8"),
        format!(
            "Extension directory: {}\n\n{core}\nTopics (run: ba guide demo.ext <topic>): clothes, poses\n",
            canonical.display()
        )
    );

    // 2. `ba guide demo.ext all` prints GUIDE.md + sorted sub-guides.
    let all_out = sb.run(&["guide", "demo.ext", "all"]);
    assert!(all_out.status.success(), "{all_out:?}");
    assert!(all_out.stderr.is_empty());
    let all_text = String::from_utf8(all_out.stdout).expect("utf8");
    assert_eq!(
        all_text,
        format!(
            "Extension directory: {}\n\n{core}\n{clothes}\n{poses}",
            canonical.display()
        )
    );

    // 3. `ba guide demo.ext poses` (and uppercase) prints ONLY guides/poses.md.
    for query in ["poses", "POSES"] {
        let sub_out = sb.run(&["guide", "demo.ext", query]);
        assert!(sub_out.status.success(), "query={query}: {sub_out:?}");
        assert!(sub_out.stderr.is_empty());
        let sub_text = String::from_utf8(sub_out.stdout).expect("utf8");
        assert_eq!(sub_text, poses);
        assert!(sub_text.len() < all_text.len());
    }

    // 4. Traversal, path separators, escaping symlink, and unknown topics fail loudly.
    let mut bad_topics = vec!["../escape", "sub/poses", "..\\escape", "nope"];
    #[cfg(unix)]
    bad_topics.push("leak");
    for bad in bad_topics {
        let err_out = sb.run(&["guide", "demo.ext", bad]);
        assert_eq!(err_out.status.code(), Some(2), "bad={bad}: {err_out:?}");
        assert!(err_out.stdout.is_empty(), "bad={bad}");
        let err: Value = serde_json::from_slice(&err_out.stderr).expect("stderr json");
        assert_eq!(err["error"]["code"], "UNKNOWN_COMMAND");
        assert_eq!(
            err["error"]["message"],
            format!("error[BA401]: Unknown topic '{bad}' for extension 'demo.ext'")
        );
        assert_eq!(
            err["error"]["fix_hint"],
            "Valid topics for demo.ext: clothes, poses (or all). Run: ba guide demo.ext <topic>."
        );
    }

    // 5. `ba guide --search` matches inside guides/*.md and labels hits `<ext-id> <topic>`.
    let search_out = sb.run(&["guide", "--search", "zqv712pose"]);
    assert!(search_out.status.success(), "{search_out:?}");
    assert!(search_out.stderr.is_empty());
    assert_eq!(
        String::from_utf8(search_out.stdout).expect("utf8"),
        "ba guide demo.ext poses\textension-guide\tdemo.ext poses:3 [Poses] Use `zqv712pose` for relaxed stance.\n"
    );
}

#[test]
fn guide_extension_subtopic_falls_back_to_h2_sections() {
    let sb = Sandbox::new();
    let ext_dir = sb.ext_dir.join("demo2.ext");
    let poses_section = concat!(
        "## Poses\n",
        "Stand, sit, and walk.\n",
        "\n",
        "### Hands\n",
        "Relaxed grip.\n",
        "```text\n",
        "## NotAHeading\n",
        "```\n",
    );
    let clothes_section = "## Clothes & Hair\nWool coat and scarf.\n";
    let body = format!("# Demo Two\n\nIntro line.\n\n{poses_section}\n{clothes_section}");
    write_file(&ext_dir.join("GUIDE.md"), body.as_bytes());

    let canonical = fs::canonicalize(&ext_dir).expect("canonical ext dir");

    // 1-arg prints GUIDE.md + sorted slugified `##` headings footer.
    let root_out = sb.run(&["guide", "demo2.ext"]);
    assert!(root_out.status.success(), "{root_out:?}");
    assert_eq!(
        String::from_utf8(root_out.stdout).expect("utf8"),
        format!(
            "Extension directory: {}\n\n{body}\nTopics (run: ba guide demo2.ext <topic>): clothes-hair, poses\n",
            canonical.display()
        )
    );

    // Exact and prefix match extract ONLY the `## Poses` section.
    for query in ["poses", "Poses", "pose"] {
        let out = sb.run(&["guide", "demo2.ext", query]);
        assert!(out.status.success(), "query={query}: {out:?}");
        assert!(out.stderr.is_empty());
        assert_eq!(String::from_utf8(out.stdout).expect("utf8"), poses_section);
    }

    // Word match finds `## Clothes & Hair` via `hair` and `clothes`.
    for query in ["clothes", "hair", "clothes-hair"] {
        let out = sb.run(&["guide", "demo2.ext", query]);
        assert!(out.status.success(), "query={query}: {out:?}");
        assert_eq!(
            String::from_utf8(out.stdout).expect("utf8"),
            clothes_section
        );
    }

    // Unknown topic and fenced pseudo-heading fail listing valid `##` slugs.
    for bad in ["nope", "notaheading", "../escape"] {
        let out = sb.run(&["guide", "demo2.ext", bad]);
        assert_eq!(out.status.code(), Some(2), "bad={bad}: {out:?}");
        let err: Value = serde_json::from_slice(&out.stderr).expect("stderr json");
        assert_eq!(
            err["error"]["fix_hint"],
            "Valid topics for demo2.ext: clothes-hair, poses (or all). Run: ba guide demo2.ext <topic>."
        );
    }
}
