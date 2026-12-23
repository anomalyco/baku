//! Native texture baking with named UV maps: `ba bake` and `bpy.ops.object.bake`
//! must bake into the requested LightmapUV layer while a different render UV map stays
//! available to materials.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::NativeEngine;
use ba_protocol::BaConfig;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn worker() -> Option<PathBuf> {
    for key in ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"] {
        if let Some(path) = std::env::var_os(key).filter(|value| !value.is_empty()) {
            let path = PathBuf::from(path);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let name = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(&name))
        .find(|path| path.is_file())
}

fn ba(runtime: &Path, worker: &Path, session: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ba"))
        .args(args)
        .env_remove("BA_NATIVE")
        .env_remove("BA_DAEMON")
        .env_remove("BA_LEGACY_BLENDER")
        .env("HOME", runtime)
        .env("USERPROFILE", runtime)
        .env("BAKU_CONFIG", runtime.join("config.json"))
        .env("BAKU_RUNTIME_DIR", runtime)
        .env("BAKU_SESSION", session)
        .env("BAKU_GPU", "0")
        .env("BAKU_DAEMON_BIN", runtime.join("no-daemon"))
        .env("BA_CYCLES_WORKER", worker)
        .output()
        .expect("run ba")
}

fn ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "ba failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid JSON output")
}

fn run_script(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    config: &mut BaConfig,
    code: &str,
) -> Value {
    HandlerRegistry::new()
        .dispatch(
            "script.run",
            &json!({"code": code}),
            engine,
            state,
            config,
            &ba_spec::SpecRegistry::load_all(),
        )
        .unwrap_or_else(|error| panic!("script.run failed: {error:?}"))
}

const SETUP: &str = r#"
const me = D.meshes.new('Plane');
me.from_pydata([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],[],[[0,1,2,3]]);
me.update();
const ob = D.objects.new('Plane', me);
C.scene.collection.objects.link(ob);
ob.select_set(true);
C.view_layer.objects.active = ob;
me.uv_layers.new({name: 'UVMap'});
me.uv_layers.new({name: 'LightmapUV'});
const set_uv = (name, values) => {
    const layer = me.uv_layers.get(name);
    for (let i = 0; i < values.length; i++) layer.uv[i].vector = values[i];
};
set_uv('UVMap', [[0,0],[1,0],[1,1],[0,1]]);
set_uv('LightmapUV', [[0,0],[0.5,0],[0.5,0.5],[0,0.5]]);
me.uv_layers.active = me.uv_layers.get('UVMap');
const mat = D.materials.new('Emit');
mat.use_nodes = true;
const nt = mat.node_tree;
const output = nt.nodes.get('Material Output');
const emit = nt.nodes.new('ShaderNodeEmission');
emit.inputs.get('Color').default_value = [0.6, 0.3, 0.15, 1];
emit.inputs.get('Strength').default_value = 1;
nt.links.new(emit.outputs[0], output.inputs.get('Surface'));
ob.data.materials.append(mat);
C.scene.render.engine = 'CYCLES';
C.scene.cycles.samples = 1;
"#;

#[test]
fn ba_bake_and_bpy_bake_use_the_named_lightmap_uv() {
    let Some(worker) = worker() else {
        eprintln!("no ba-cycles-worker available; skipping dev89 bake integration");
        return;
    };
    let runtime = tempfile::tempdir().unwrap();
    let dir = runtime.path();
    // The CLI accepts --uv-map/--pass-filter and routes them to the lightmap bake.
    let cli_session = format!("dev89-cli-{}", std::process::id());
    ok(ba(dir, &worker, &cli_session, &["--native-strict", "session.reset"]));
    let missing = dir.join("missing.png");
    let parsed = ba(
        dir,
        &worker,
        &cli_session,
        &[
            "--native-strict",
            "bake",
            "--object",
            "Missing",
            "--path",
            missing.to_str().unwrap(),
            "--type",
            "EMIT",
            "--uv-map",
            "LightmapUV",
            "--pass-filter",
            "DIRECT,COLOR",
            "--width",
            "32",
            "--height",
            "32",
        ],
    );
    assert!(!parsed.status.success());
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&parsed.stdout),
        String::from_utf8_lossy(&parsed.stderr)
    );
    assert!(
        combined.contains("unknown bake target") && combined.contains("Missing"),
        "{combined}"
    );
    let _ = ba(dir, &worker, &cli_session, &["session.shutdown"]);
    let mut engine = NativeEngine::new().unwrap();
    engine.file_reset(32, 32, 1, 24).unwrap();
    let mut state = SessionState::new("dev89-bake-engine");
    let mut config = BaConfig::default();
    run_script(&mut engine, &mut state, &mut config, SETUP);

    // 1. The CLI bake command's native implementation bakes into a named UV map.
    let blend = dir.join("dev89.blend");
    fs::write(&blend, engine.exact_save()).unwrap();
    let out = dir.join("lightmap.png");
    let result = ba_core::lightmap::bake(
        &worker,
        &blend,
        &json!({
            "object": "Plane",
            "path": out,
            "type": "EMIT",
            "uv_map": "LightmapUV",
            "width": 32,
            "height": 32,
            "samples": 1,
        }),
    )
    .expect("lightmap bake");
    assert_eq!(result["width"], 32);
    assert_eq!(result["height"], 32);
    let image = image::open(&out).unwrap();
    assert_eq!((image.width(), image.height()), (32, 32));
    let rgba = image.to_rgba32f();
    let mut lit = 0usize;
    let mut outside = 0usize;
    let mut island = 0usize;
    for y in 0..32u32 {
        for x in 0..32u32 {
            let pixel = rgba.get_pixel(x, y).0;
            let bright = pixel[0] + pixel[1] + pixel[2] > 0.05;
            if bright {
                lit += 1;
                // LightmapUV maps only the lower-left quarter of the unit square.
                // Image rows are top-down here, so the island is bottom-left.
                if x < 18 && y >= 14 {
                    island += 1;
                } else {
                    outside += 1;
                }
            }
        }
    }
    assert!(lit > 20, "CLI bake wrote only {lit} lit pixels");
    assert_eq!(outside, 0, "CLI bake lit {outside} pixels outside the LightmapUV island");
    assert!(island > 20 && lit < 32 * 32 / 2, "unexpected island count {island}/{lit}");

    // 2. bpy.ops.object.bake through the native script host.
    let code = r#"
const mat = D.materials.get('Emit');
const nt = mat.node_tree;
const img = D.images.new('Bake', 32, 32, {float_buffer: true, alpha: true});
const tex = nt.nodes.new('ShaderNodeTexImage');
tex.image = img;
const tc = nt.nodes.new('ShaderNodeTexCoord');
nt.links.new(tc.outputs.get('Generated'), tex.inputs.get('Vector'));
nt.nodes.active = tex;
tex.select = true;
const status = await bpy.ops.object.bake({
    type: 'EMIT', uv_layer: 'LightmapUV', use_clear: true, margin: 0, width: 32, height: 32
});
const px = img.pixels;
let lit = 0, island = 0, outside = 0;
for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
        const i = (y * 32 + x) * 4;
        if (px[i] + px[i+1] + px[i+2] > 0.05) {
            lit++;
            if (x < 18 && y < 18) island++; else outside++;
        }
    }
}
return [String(status), lit, island, outside];
"#;
    let result = run_script(&mut engine, &mut state, &mut config, code);
    let value = &result["result"];
    assert_eq!(value[0], "FINISHED", "{value}");
    let lit = value[1].as_u64().unwrap();
    let island = value[2].as_u64().unwrap();
    let outside = value[3].as_u64().unwrap();
    assert!(lit > 20, "bpy bake wrote only {lit} lit pixels");
    assert_eq!(outside, 0, "bpy bake lit {outside} pixels outside LightmapUV");
    assert!(island > 20 && lit < 32 * 32 / 2, "{lit}/{island}");

}
