//! The task system against the real `ba` binary and `ba mcp` over stdio, in both states of its
//! switch (config `tasks`, env BAKU_TASKS): on, the four words and tools work, a blocking wait
//! wakes on another process's write (and, over MCP with a progressToken, reports progress), and a
//! daemon's job end wakes the role that named it; off, none of it exists and nothing is written.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};

/// A runtime dir and config of its own; Drop stops every daemon in it and removes it.
struct Runtime {
    dir: PathBuf,
    tasks: Option<bool>,
}

impl Runtime {
    /// `tasks`: the config file's `tasks`, or no key (the default).
    fn new(tag: &str, tasks: Option<bool>) -> Self {
        let dir =
            ba_test_support::test_root().join(format!("baku-tasks-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = match tasks {
            Some(on) => json!({"tasks": on}),
            None => json!({}),
        };
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        Self { dir, tasks }
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(ba_bin());
        command
            .args(args)
            .env("BAKU_RUNTIME_DIR", &self.dir)
            .env("BAKU_GPU", "0")
            .env("BAKU_CONFIG", self.dir.join("config.json"))
            .env_remove("BAKU_TASKS")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn run_stdin(&self, args: &[&str], input: &str) -> Output {
        let mut child = self.command(args).spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }

    fn tasks_dir(&self) -> PathBuf {
        self.dir.join("tasks")
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = Command::new(ba_bin())
            .args(["daemon", "stop", "--all", "--kill"])
            .env("BAKU_RUNTIME_DIR", &self.dir)
            .output();
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = self.tasks;
    }
}

fn ok(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn error(output: &Output) -> Value {
    assert!(
        !output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let text = if output.stderr.is_empty() {
        &output.stdout
    } else {
        &output.stderr
    };
    serde_json::from_slice::<Value>(text).unwrap()["error"].clone()
}

/// `ba mcp` over stdio: one JSON-RPC line per message.
struct Mcp {
    child: Child,
    out: BufReader<std::process::ChildStdout>,
}

impl Mcp {
    fn start(runtime: &Runtime) -> Self {
        let mut child = runtime
            .command(&["mcp", "--session", "tasks"])
            .spawn()
            .unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let mut mcp = Self { child, out };
        mcp.send(
            json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "tasks-test", "version": "1"}}}),
        );
        mcp.until(0);
        mcp.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        mcp
    }

    fn send(&mut self, message: Value) {
        let stdin = self.child.stdin.as_mut().unwrap();
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    fn until(&mut self, id: u64) -> (Value, Vec<Value>) {
        let mut notes = Vec::new();
        loop {
            let mut line = String::new();
            assert!(self.out.read_line(&mut line).unwrap() > 0, "ba mcp closed");
            let message: Value = serde_json::from_str(&line).unwrap();
            if message["id"] == json!(id) {
                return (message, notes);
            }
            notes.push(message);
        }
    }

    fn tools(&mut self) -> Vec<Value> {
        self.send(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        self.until(1).0["result"]["tools"]
            .as_array()
            .unwrap()
            .clone()
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

const TOOLS: [&str; 4] = ["task", "put", "wait", "status"];

#[test]
fn switched_off_nothing_exists_and_nothing_is_written() {
    let on = Runtime::new("listed", None);
    let mut on_mcp = Mcp::start(&on);
    let on_tools = on_mcp.tools();
    on_mcp.send(json!({"jsonrpc": "2.0", "id": 99, "method": "tools/call",
        "params": {"name": "status", "arguments": {}}}));
    let (on_status, _) = on_mcp.until(99);
    assert!(on_status["error"].is_null(), "on by default: {on_status}");
    drop(on_mcp);
    for (tag, how) in [("file", "config"), ("env", "env")] {
        let off = Runtime::new(tag, Some(how == "env"));
        let run = |args: &[&str]| {
            let mut command = off.command(args);
            if how == "env" {
                command.env("BAKU_TASKS", "0");
            }
            command.output().unwrap()
        };
        for args in [
            &["task", "add", "x", "--as", "director"][..],
            &["put", "x", ".", "--as", "a"],
            &["wait", "--as", "a", "--timeout_ms", "0"],
        ] {
            let error = error(&run(args));
            assert_eq!(
                error["code"], "UNKNOWN_COMMAND",
                "{how}: ba {args:?}: {error}"
            );
        }
        let status = ok(&run(&["status"]));
        assert_eq!(status["engine"], "ba-core");
        assert!(status.get("tasks").is_none());
        let mut command = off.command(&["mcp", "--session", "tasks"]);
        if how == "env" {
            command.env("BAKU_TASKS", "0");
        }
        let mut child = command.spawn().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let mut mcp = Mcp { child, out };
        mcp.send(
            json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "tasks-test", "version": "1"}}}),
        );
        mcp.until(0);
        let off_tools = mcp.tools();
        // Off, the list is the one without the task system, byte for byte.
        let without: Vec<Value> = on_tools
            .iter()
            .filter(|t| !TOOLS.contains(&t["name"].as_str().unwrap()))
            .cloned()
            .collect();
        assert_eq!(
            serde_json::to_string(&off_tools).unwrap(),
            serde_json::to_string(&without).unwrap(),
            "{how}"
        );
        mcp.send(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "status", "arguments": {}}}));
        let (response, _) = mcp.until(2);
        assert!(response["error"].is_object(), "{how}: {response}");
        // A daemon's job end is not recorded either.
        let job = ok(&run(&[
            "script.run",
            "--code",
            "return 1",
            "--background",
            "true",
        ]));
        let job_id = job["job_id"].as_str().unwrap().to_string();
        ok(&run(&["job.wait", "--job_id", &job_id]));
        assert!(
            !off.tasks_dir().exists(),
            "{how}: the task store was written"
        );
    }
    let names: Vec<&str> = on_tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(names, ["ba_run", "ba_call", "ba_guide", "ba_status"]);
}

#[test]
fn switched_on_the_cli_records_wakes_and_reports() {
    let runtime = Runtime::new("cli", None);
    let origin = runtime.dir.join("origin.txt");
    std::fs::write(
        &origin,
        "blender opening instead of the ink title cards,\n  with the music",
    )
    .unwrap();
    let card = ok(&runtime.run(&[
        "task",
        "add",
        "title cards",
        "--as",
        "director",
        "--to",
        "ink",
        "--origin-file",
        origin.to_str().unwrap(),
    ]));
    assert_eq!(card["id"], "t1", "{card}");
    // The origin is kept byte for byte.
    assert_eq!(
        card["origins"][0]["origin"],
        "blender opening instead of the ink title cards,\n  with the music"
    );
    let woke = ok(&runtime.run(&["wait", "--as", "ink", "--timeout_ms", "0"]));
    assert_eq!(woke["events"][0]["kind"], "add", "{woke}");
    assert_eq!(woke["tasks"][0]["id"], "t1", "{woke}");
    // Blocking: a second process's note on ink's task ends ink's wait.
    let waiter = runtime
        .command(&["wait", "--as", "ink", "--timeout_ms", "120000"])
        .spawn()
        .unwrap();
    ok(&runtime.run(&["task", "note", "t1", "warmer light", "--as", "director"]));
    let woke = ok(&waiter.wait_with_output().unwrap());
    assert_eq!(woke["events"][0]["kind"], "note", "{woke}");
    assert_eq!(woke["events"][0]["text"], "warmer light", "{woke}");
    let frames = runtime.dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    let path = frames.to_str().unwrap();
    ok(&runtime.run(&["put", "lantern", path, "--as", "clay"]));
    ok(&runtime.run(&[
        "put", "s2", path, "--as", "blender", "--from", "lantern", "--task", "t1",
    ]));
    ok(&runtime.run(&["put", "lantern", path, "--as", "clay"]));
    let status = ok(&runtime.run(&["status"]));
    let current = ok(&runtime.run(&["task", "show", "t1"]));
    assert_eq!(current["state"], card["state"]);
    assert_eq!(current["to"], card["to"]);
    assert_eq!(current["artifacts"].as_array().unwrap().len(), 1);
    assert_eq!(status["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(status["stale"], json!(["s2"]));
    assert!(status["gpu"]["slots"].is_array(), "{status}");
    let error = error(&runtime.run(&["task", "add", "x"]));
    assert_eq!(
        error["code"], "VALIDATION_ERROR",
        "a write without --as: {error}"
    );
}

#[test]
fn switched_on_add_batch_is_atomic_and_ready_frontier_has_hints() {
    let runtime = Runtime::new("batch", None);
    let batch = json!([
        {"title": "cut shot 1", "origin": "use the opening"},
        {"title": "render shot 1", "to": "edit", "needs": ["t1"]},
        {"title": "paint Hero", "to": "clay", "deliver": "Hero.blend"}
    ]);
    let added = ok(&runtime.run_stdin(
        &["task", "add-batch", "--as", "director", "--to", "ink"],
        &batch.to_string(),
    ));
    let cards = added["tasks"].as_array().unwrap();
    assert_eq!(cards.len(), 3, "{added}");
    assert_eq!(cards[0]["id"], "t1");
    assert_eq!(cards[0]["to"], "ink", "flag defaults apply when omitted");
    assert_eq!(cards[0]["origins"][0]["origin"], "use the opening");
    assert_eq!(cards[1]["to"], "edit", "object field overrides default");
    assert_eq!(cards[1]["needs"], json!(["t1 open"]));
    assert_eq!(cards[2]["handoff"]["deliver"], "Hero.blend");
    let log = runtime.tasks_dir().join("log.jsonl");
    assert_eq!(
        std::fs::read_to_string(&log).unwrap().lines().count(),
        1,
        "the batch is one atomic log event"
    );

    // Exact frontier: t2 waits on t1 while t3 is independently ready.
    let status = ok(&runtime.run(&["status"]));
    assert_eq!(status["ready"], json!(["t1", "t3"]), "{status}");
    let ready = ok(&runtime.run(&["task", "ready"]));
    assert_eq!(ready["ready"], json!(["t1", "t3"]), "{ready}");
    assert_eq!(ready["tasks"][0]["id"], "t1", "{ready}");
    ok(&runtime.run(&["task", "set", "t1", "--as", "director", "--state", "done"]));
    assert_eq!(ok(&runtime.run(&["status"]))["ready"], json!(["t2", "t3"]));

    // One bad item rejects the whole batch and leaves the store and log unchanged.
    let lines_before = std::fs::read_to_string(&log).unwrap().lines().count();
    let failed = runtime.run_stdin(
        &["task", "add-batch", "--as", "director"],
        &json!([{"title": "would be t4"}, {"title": "bad", "needs": ["t99"]}]).to_string(),
    );
    let failed = error(&failed);
    assert!(!failed["message"].as_str().unwrap().is_empty(), "{failed}");
    assert!(failed["fix_hint"].is_string(), "{failed}");
    assert_eq!(
        std::fs::read_to_string(&log).unwrap().lines().count(),
        lines_before,
        "no partial batch reached the log"
    );
    let status = ok(&runtime.run(&["status"]));
    assert_eq!(status["tasks"].as_array().unwrap().len(), 2, "{status}");
    assert!(
        !runtime.run(&["task", "show", "t4"]).status.success(),
        "the rejected batch created no task"
    );

    // Malformed stdin and empty stdin explain the expected JSON array on stdin.
    for input in ["", "{\"title\":\"x\"}", "[1]"] {
        let failure = error(&runtime.run_stdin(&["task", "add-batch", "--as", "director"], input));
        assert_eq!(failure["code"], "VALIDATION_ERROR", "{input}: {failure}");
        assert!(
            failure["fix_hint"].as_str().unwrap().contains("add-batch"),
            "{input}: {failure}"
        );
    }

    // CLI hints name the next command/flag for common mistakes.
    let no_as = error(&runtime.run(&["task", "add", "x"]));
    assert!(
        no_as["fix_hint"].as_str().unwrap().contains("--as"),
        "{no_as}"
    );
    let no_change = error(&runtime.run(&["task", "set", "t1", "--as", "director"]));
    assert!(
        no_change["fix_hint"].as_str().unwrap().contains("--state"),
        "{no_change}"
    );
    let missing = error(&runtime.run(&["task", "show", "t99"]));
    assert!(
        missing["fix_hint"]
            .as_str()
            .unwrap()
            .contains("ready frontier"),
        "{missing}"
    );
    let bad_verb = error(&runtime.run(&["task", "nosuch"]));
    assert!(
        bad_verb["fix_hint"].as_str().unwrap().contains("add-batch"),
        "{bad_verb}"
    );
    let no_needs = error(&runtime.run(&["task", "add", "x", "--as", "director", "--needs"]));
    assert!(no_needs["fix_hint"].as_str().unwrap().contains("--needs"));

    // @N is relative to the batch's first new id, resolved under the log lock.
    let relative = ok(&runtime.run_stdin(
        &["task", "add-batch", "--as", "director"],
        &json!([
            {"title": "batch base"},
            {"title": "batch child", "needs": ["@0"], "parent": "@0"}
        ])
        .to_string(),
    ));
    let cards = relative["tasks"].as_array().unwrap();
    assert_eq!(cards[0]["id"], "t4", "{relative}");
    assert_eq!(cards[1]["id"], "t5", "{relative}");
    assert_eq!(cards[1]["needs"], json!(["t4 open"]), "{relative}");
    assert_eq!(cards[1]["parent"], "t4", "{relative}");

    let unknown = error(&runtime.run_stdin(
        &["task", "add-batch", "--as", "director"],
        &json!([{"title": "bad key", "bogus": 1}]).to_string(),
    ));
    assert_eq!(unknown["code"], "VALIDATION_ERROR", "{unknown}");
    assert!(
        unknown["message"].as_str().unwrap().contains("bogus"),
        "{unknown}"
    );
}

#[test]
fn switched_on_a_daemon_job_end_wakes_the_role_that_named_it() {
    let runtime = Runtime::new("job", None);
    let job = ok(&runtime.run(&[
        "--session",
        "shots",
        "script.run",
        "--code",
        "return 1",
        "--background",
        "true",
    ]));
    let job_id = job["job_id"].as_str().unwrap();
    let named = format!("shots:{job_id}");
    // A bound only so a regression fails instead of hanging the suite; the job ends at once.
    let woke = ok(&runtime.run(&[
        "wait",
        "--as",
        "blender",
        "--job",
        &named,
        "--timeout_ms",
        "120000",
    ]));
    assert_eq!(woke["events"][0]["kind"], "job", "{woke}");
    assert_eq!(woke["events"][0]["job_id"], job_id, "{woke}");
    assert_eq!(woke["events"][0]["state"], "succeeded", "{woke}");
    let other = ok(&runtime.run(&["wait", "--as", "edit", "--timeout_ms", "0"]));
    assert_eq!(
        other["timed_out"], true,
        "a role that named no job: {other}"
    );
}

#[test]
fn switched_on_mcp_tools_record_and_a_wait_reports_progress() {
    let runtime = Runtime::new("mcp", None);
    let mut mcp = Mcp::start(&runtime);
    let call = |mcp: &mut Mcp, id: u64, tool: &str, arguments: Value, meta: Value| {
        mcp.send(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments, "_meta": meta}}));
        let (response, notes) = mcp.until(id);
        assert_eq!(response["result"]["isError"], false, "{response}");
        (response["result"]["structuredContent"].clone(), notes)
    };
    let (card, _) = call(
        &mut mcp,
        2,
        "task",
        json!({"op": "add", "as": "director", "title": "mix"}),
        json!({}),
    );
    assert_eq!(card["id"], "t1", "{card}");
    // A blocking wait, ended by another process assigning the task.
    mcp.send(
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "wait", "arguments": {"as": "sound", "timeout_ms": 120000}, "_meta": {"progressToken": "w"}}}),
    );
    let mut line = String::new();
    mcp.out.read_line(&mut line).unwrap();
    let first: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(
        first["method"], "notifications/progress",
        "it waits, and says so: {first}"
    );
    assert_eq!(first["params"]["progressToken"], "w");
    ok(&runtime.run(&["task", "set", "t1", "--to", "sound", "--as", "director"]));
    let (response, _) = mcp.until(3);
    let woke = &response["result"]["structuredContent"];
    assert_eq!(woke["events"][0]["kind"], "set", "{response}");
    assert_eq!(woke["tasks"][0]["to"], "sound", "{response}");
    let (status, _) = call(&mut mcp, 4, "status", json!({}), json!({}));
    assert_eq!(status["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(woke["tasks"][0]["state"], "open");
    assert_eq!(woke["tasks"][0]["title"], card["title"]);
}

fn recipe_scene(tag: &str) -> Runtime {
    let r = Runtime::new(tag, None);
    let scene = r.dir.join("shot.blend");
    let image = r.dir.join("wood.ppm");
    std::fs::write(&image, b"P6\n1 1\n255\nabc").unwrap();
    let code = format!(
        r#"bpy.ops.mesh.primitive_cube_add();
const m=D.materials.new('Surface'); C.object.data.materials.append(m);
m.use_nodes=true;
const node=m.node_tree.nodes.new('ShaderNodeTexImage');
node.image=D.images.load({});
const lens=D.objects.new('Lens',D.cameras.new('Lens'));
C.scene.collection.objects.link(lens);
lens.location.z=5; C.scene.camera=lens;
C.scene.render.engine='CYCLES';
await ba.session.save({{path:{}}});"#,
        json!(image),
        json!(scene)
    );
    ok(&r.run(&["script.run", "--code", &code]));
    ok(&r.run(&["put", "scene", scene.to_str().unwrap(), "--as", "artist"]));
    r
}

fn preview(r: &Runtime, path: &str, record: Option<&str>) -> Output {
    let file = r.dir.join(path);
    let mut args = vec![
        "--session",
        "default",
        "put",
        "preview",
        file.to_str().unwrap(),
        "--as",
        "artist",
        "--from",
        "scene",
        "--recipe",
        "cycles/cpu/64",
    ];
    if let Some(key) = record {
        args.extend(["--record", key]);
    }
    r.run(&args)
}

fn published(tag: &str) -> Runtime {
    let r = recipe_scene(tag);
    let miss = ok(&preview(&r, "first", None));
    assert_eq!(miss["hit"], false);
    ok(&r.run(&[
        "render.frame",
        "--path",
        r.dir.join("first.png").to_str().unwrap(),
        "--width",
        "32",
        "--height",
        "32",
        "--samples",
        "1",
        "--device",
        "CPU",
    ]));
    std::fs::rename(r.dir.join("first.png"), r.dir.join("first")).unwrap();
    ok(&preview(
        &r,
        "first",
        Some(miss["record"].as_str().unwrap()),
    ));
    assert_eq!(ok(&preview(&r, "reused", None))["hit"], true);
    r
}

#[test]
fn recipe_unsaved_material_edit_misses() {
    let r = published("unsaved");
    ok(&r.run(&[
        "script.run",
        "--code",
        "D.materials.get('Surface').diffuse_color=[1,0,0,1];",
    ]));
    assert_eq!(ok(&preview(&r, "next", None))["hit"], false);
    assert!(!r.dir.join("next").exists());
}

#[test]
fn recipe_texture_replacement_misses() {
    let r = published("external");
    std::fs::write(r.dir.join("wood.ppm"), b"P6\n1 1\n255\nxyz").unwrap();
    assert_eq!(ok(&preview(&r, "next", None))["hit"], false);
    assert!(!r.dir.join("next").exists());
}

#[test]
fn recipe_reverted_input_cannot_record() {
    let r = recipe_scene("revert");
    let miss = ok(&preview(&r, "first", None));
    let src = r.dir.join("shot.blend");
    let original = std::fs::read(&src).unwrap();
    std::fs::write(&src, b"other").unwrap();
    std::fs::write(r.dir.join("first"), b"wrong pixels").unwrap();
    std::fs::write(&src, original).unwrap();
    assert!(
        !preview(&r, "first", Some(miss["record"].as_str().unwrap()))
            .status
            .success()
    );
    assert_eq!(ok(&preview(&r, "next", None))["hit"], false);
}

#[test]
fn recipe_rejects_reverted_external_and_live_changes() {
    let r = recipe_scene("fence");
    for live in [false, true] {
        let miss = ok(&preview(&r, "next", None));
        for color in ["xyz", "abc"] {
            if live {
                let red = if color == "abc" { 0.8 } else { 0.2 };
                ok(&r.run(&[
                    "script.run",
                    "--code",
                    &format!("D.materials.get('Surface').diffuse_color=[{red},0.8,0.8,1];"),
                ]));
            } else {
                std::fs::write(r.dir.join("wood.ppm"), format!("P6\n1 1\n255\n{color}")).unwrap();
            }
        }
        std::fs::write(r.dir.join("next"), b"wrong pixels").unwrap();
        let failure = error(&preview(&r, "next", Some(miss["record"].as_str().unwrap())));
        assert_eq!(failure["code"], "VALIDATION_ERROR");
        assert_eq!(
            ok(&r.run(&["status"]))["artifacts"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        std::fs::remove_file(r.dir.join("next")).unwrap();
    }
}

#[test]
fn recipe_tracks_effective_config_and_host_environment() {
    let r = published("context");
    let path = r.dir.join("next");
    let mut command = r.command(&[
        "--session",
        "default",
        "put",
        "preview",
        path.to_str().unwrap(),
        "--from",
        "scene",
        "--recipe",
        "cycles/cpu/64",
        "--as",
        "artist",
    ]);
    assert_eq!(
        ok(&command
            .env("OCIO_ACTIVE_DISPLAYS", "changed")
            .output()
            .unwrap())["hit"],
        false
    );
    ok(&r.run(&["config.set", "--default_timeout_ms", "12345"]));
    assert_eq!(ok(&preview(&r, "next", None))["hit"], false);
}

#[test]
fn recipes_require_an_explicit_live_session_even_with_an_environment_default() {
    let r = Runtime::new("no-bootstrap", None);
    let input = r.dir.join("source.txt");
    std::fs::write(&input, b"source").unwrap();
    ok(&r.run(&["put", "src", input.to_str().unwrap(), "--as", "artist"]));
    let dest = r.dir.join("frame");
    let args = [
        "put",
        "frame",
        dest.to_str().unwrap(),
        "--as",
        "artist",
        "--from",
        "src",
        "--recipe",
        "preview",
    ];
    let implicit = error(
        &r.command(&args)
            .env("BAKU_SESSION", "shot")
            .output()
            .unwrap(),
    );
    assert_eq!(implicit["code"], "VALIDATION_ERROR");
    let mut explicit = vec!["--session", "shot"];
    explicit.extend(args);
    assert!(!r.run(&explicit).status.success());
    assert_eq!(ok(&r.run(&["session.list"]))["sessions"], json!([]));
    assert!(!dest.exists());
}

#[test]
fn pooled_recipe_uses_the_named_producer_and_rejects_missing_routing() {
    let r = published("pooled-recipe");
    let mut child = r.command(&["mcp"]).spawn().unwrap();
    let out = BufReader::new(child.stdout.take().unwrap());
    let mut mcp = Mcp { child, out };
    let meta = json!({"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities":{},
                    "io.modelcontextprotocol/clientInfo":{"name":"recipe","version":"1"}});
    mcp.send(json!({"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":meta}}));
    assert!(mcp.until(1).0.get("result").is_some());
    let mut args = json!({"as":"artist","name":"preview","path":r.dir.join("pooled"),"from":["scene"],"recipe":"cycles/cpu/64"});
    mcp.send(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"_meta":meta,"name":"put","arguments":args}}));
    assert_eq!(mcp.until(2).0["result"]["isError"], true);
    args["producer"] = json!("default");
    mcp.send(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"_meta":meta,"name":"put","arguments":args}}));
    let reply = mcp.until(3).0;
    assert_eq!(reply["result"]["structuredContent"]["hit"], true, "{reply}");
    assert_eq!(
        std::fs::read(r.dir.join("pooled")).unwrap(),
        std::fs::read(r.dir.join("first")).unwrap()
    );
}

#[test]
fn scoped_receipts_fence_retries_and_recovery_survives_a_torn_tail() {
    let r = Runtime::new("review", None);
    let file = r.dir.join("worker.blend");
    let src = file.to_str().unwrap();
    std::fs::write(&file, b"take 1").unwrap();
    let run = |args: &[&str]| ok(&r.run(args));
    let reject = |args: &[&str]| assert_eq!(error(&r.run(args))["code"], "VALIDATION_ERROR");
    run(&["task", "add", "base", "--as", "lead"]);
    run(&[
        "tasks",
        "add",
        "top",
        "--deliver",
        "Top.blend",
        "--needs",
        "t1",
        "--as",
        "lead",
    ]);
    reject(&["task", "set", "t1", "--needs", "t2", "--as", "lead"]);
    let claim = ["task", "claim", "t2", "--as", "artist"];
    reject(&claim);
    run(&["task", "set", "t1", "--state", "done", "--as", "lead"]);
    let mut log = std::fs::OpenOptions::new()
        .append(true)
        .open(r.tasks_dir().join("log.jsonl"))
        .unwrap();
    log.write_all(b"{\"seq\":4,\"by\":\"\xf0\x9f").unwrap();
    drop(log);
    let lease = run(&claim)["handoff"]["lease"].to_string();
    reject(&claim);
    reject(&["task", "set", "t2", "--state", "done", "--as", "artist"]);
    reject(&["put", "Top", src, "--as", "artist", "--task", "t2"]);
    let submit = |token: &str| {
        run(&[
            "task", "submit", "t2", src, "--as", "artist", "--lease", token,
        ])
    };
    let first = submit(&lease);
    let receipt = first["handoff"]["submission"]["receipt"].to_string();
    let review = [
        "task",
        "review",
        "t2",
        "--as",
        "lead",
        "--receipt",
        &receipt,
    ];
    reject(&[
        "task",
        "review",
        "t2",
        "--as",
        "artist",
        "--receipt",
        &receipt,
    ]);
    std::fs::write(&file, b"take 2").unwrap();
    let path = first["handoff"]["submission"]["path"].as_str().unwrap();
    assert_eq!(std::fs::read(path).unwrap(), b"take 1");
    std::fs::write(path, b"corrupt").unwrap();
    reject(&review);
    run(&[
        "task",
        "reopen",
        "t2",
        "--as",
        "lead",
        "--receipt",
        &receipt,
        "--reason",
        "bad bytes",
    ]);
    let second = run(&claim);
    assert_eq!(second["handoff"]["reason"], "bad bytes");
    reject(&[
        "task", "submit", "t2", src, "--as", "artist", "--lease", &lease,
    ]);
    let new = submit(&second["handoff"]["lease"].to_string());
    reject(&review);
    let done = run(&[
        "task",
        "review",
        "t2",
        "--as",
        "lead",
        "--receipt",
        &new["handoff"]["submission"]["receipt"].to_string(),
    ]);
    assert_eq!(done["state"], "done");
    assert_eq!(run(&["status"])["tasks"], json!([]));
}

#[test]
fn competing_waiters_consume_one_assignment_once() {
    let r = Runtime::new("waiters", None);
    let args = ["wait", "--as", "artist", "--timeout_ms", "1000"];
    let children: Vec<_> = (0..4).map(|_| r.command(&args).spawn().unwrap()).collect();
    let card = ok(&r.run(&["task", "add", "asset", "--as", "lead", "--to", "artist"]));
    let mut delivered = Vec::new();
    for child in children {
        let result = ok(&child.wait_with_output().unwrap());
        delivered.extend(result["tasks"].as_array().unwrap().iter().cloned());
    }
    assert_eq!(delivered, [card]);
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
