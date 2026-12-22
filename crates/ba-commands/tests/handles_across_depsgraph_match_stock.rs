//! RNA handles across depsgraph.update(), view_layer.update(), scene.frame_set(),
//! ob.evaluated_get() and ob.to_mesh()/to_mesh_clear(), as in bpy (stock Blender 5.3):
//! - handles to datablocks and their sub-data (D.meshes.get(...), D.objects.get(...), ob.data, its
//!   vertices and polygons) stay valid across each call and read what stock reads;
//! - an evaluated object's mesh (modifiers applied) and its vertices stay valid while no evaluation
//!   frees them, as in bpy (a call that evaluates nothing, such as calc_loop_triangles(), or
//!   evaluated_get()), and a to_mesh() result until to_mesh_clear();
//! - once an evaluation frees the evaluated mesh, using it (or a vertex of it) fails with an error
//!   that names the call that freed it and how to get it again (stock raises ReferenceError for the
//!   mesh and reads freed memory for the vertex), and a fresh evaluated_get() works; a to_mesh()
//!   result freed by to_mesh_clear() or another to_mesh() says so too.
//!
//! GPU-free; needs stock Blender (BA_STOCK_BLENDER, default ~/opt/blender/blender).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Command;

/// The calls each case makes after taking the handles, the same in Python and JavaScript.
const CALLS: &[&str] = &[
    "depsgraph.update",
    "view_layer.update",
    "frame_set",
    "evaluated_get",
    "to_mesh_clear",
    "calc_loop_triangles",
];

const STOCK_PY: &str = r#"
import bpy, json
def setup():
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    ob = bpy.context.active_object
    ob.modifiers.new("S", "SUBSURF")
    return ob
def call(name, ob, dg, em):
    if name == "depsgraph.update": dg.update()
    elif name == "view_layer.update": bpy.context.view_layer.update()
    elif name == "frame_set": bpy.context.scene.frame_set(5)
    elif name == "evaluated_get": ob.evaluated_get(dg)
    elif name == "to_mesh_clear": ob.to_mesh_clear()
    elif name == "calc_loop_triangles": em.calc_loop_triangles()
def read(reads):
    r = {}
    for k, f in reads:
        try: r[k] = f()
        except ReferenceError: r[k] = "removed"
    return r
out = {}
for name in CALLS:
    ob = setup()
    me = bpy.data.meshes[ob.data.name]; obd = ob.data; verts = me.vertices; v0 = me.vertices[0]
    polys = obd.polygons; p0 = obd.polygons[0]; obr = bpy.data.objects[ob.name]
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg); em = ev.data; ev0 = em.vertices[0]
    tm = ob.to_mesh()
    evaluating = name in ("depsgraph.update", "view_layer.update", "frame_set")
    if evaluating:
        v0.co.x += 0.5
    call(name, ob, dg, em)
    reads = [("me", lambda: me.name), ("obd", lambda: obd.name), ("verts", lambda: len(verts)),
             ("v0", lambda: list(v0.co)), ("polys", lambda: len(polys)), ("p0", lambda: list(p0.normal)),
             ("obr", lambda: obr.name), ("ev", lambda: ev.name),
             ("fresh", lambda: len(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices))]
    if not evaluating:
        # Nothing freed the evaluated mesh: its vertices are still its own.
        reads += [("em", lambda: len(em.vertices)), ("ev0", lambda: list(ev0.co))]
    else:
        reads += [("em", lambda: len(em.vertices))]
    reads += [("tm", lambda: len(tm.vertices))]
    out[name] = read(reads)
# A second to_mesh() frees the first result; the new one may take its address.
ob = setup()
t1 = ob.to_mesh(); t2 = ob.to_mesh()
out["to_mesh again"] = read([("t1", lambda: len(t1.vertices)), ("t2", lambda: len(t2.vertices))])
print("STOCK " + json.dumps(out))
"#;

const BA_JS: &str = r#"
const setup = async () => {
  await ba.session.reset({});
  bpy.ops.mesh.primitive_cube_add({});
  const ob = C.active_object;
  ob.modifiers.new("S", "SUBSURF");
  return ob;
};
const call = (name, ob, dg, em) => {
  if (name === "depsgraph.update") dg.update();
  else if (name === "view_layer.update") C.view_layer.update();
  else if (name === "frame_set") C.scene.frame_set(5);
  else if (name === "evaluated_get") ob.evaluated_get(dg);
  else if (name === "to_mesh_clear") ob.to_mesh_clear();
  else if (name === "calc_loop_triangles") em.calc_loop_triangles();
};
const read = (reads) => {
  const r = {};
  for (const [k, f] of reads) {
    try { r[k] = f(); }
    catch (e) { r[k] = e.code === "RNA_REMOVED" ? "removed" : `${e.code}: ${e.message}`; errors[`${current} ${k}`] = e.message; }
  }
  return r;
};
const out = {};
const errors = {};
let current = "";
for (const name of CALLS) {
  current = name;
  const ob = await setup();
  const me = D.meshes.get(ob.data.name), obd = ob.data, verts = me.vertices, v0 = me.vertices[0];
  const polys = obd.polygons, p0 = obd.polygons[0], obr = D.objects.get(ob.name);
  const dg = C.evaluated_depsgraph_get();
  const ev = ob.evaluated_get(dg), em = ev.data, ev0 = em.vertices[0];
  const tm = ob.to_mesh();
  const evaluating = ["depsgraph.update", "view_layer.update", "frame_set"].includes(name);
  if (evaluating) v0.co.x += 0.5;
  call(name, ob, dg, em);
  let reads = [["me", () => me.name], ["obd", () => obd.name], ["verts", () => verts.length],
    ["v0", () => Array.from(v0.co)], ["polys", () => polys.length], ["p0", () => Array.from(p0.normal)],
    ["obr", () => obr.name], ["ev", () => ev.name],
    ["fresh", () => ob.evaluated_get(C.evaluated_depsgraph_get()).data.vertices.length]];
  if (!evaluating) reads.push(["em", () => em.vertices.length], ["ev0", () => Array.from(ev0.co)]);
  else reads.push(["em", () => em.vertices.length]);
  reads.push(["tm", () => tm.vertices.length]);
  out[name] = read(reads);
  if (evaluating) {
    // Stock reads freed memory here; ba says what freed it.
    try { Array.from(ev0.co); errors[`${name} ev0`] = null; } catch (e) { errors[`${name} ev0`] = e.message; }
  }
}
// A second to_mesh() frees the first result; the new one may take its address.
current = "to_mesh again";
const ob = await setup();
const t1 = ob.to_mesh(), t2 = ob.to_mesh();
out["to_mesh again"] = read([["t1", () => t1.vertices.length], ["t2", () => t2.vertices.length]]);
return {out, errors};
"#;

fn stock_blender() -> PathBuf {
    let stock = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    assert!(
        stock.is_file(),
        "stock Blender not found at {}",
        stock.display()
    );
    stock
}

/// `ba` and `stock` have the same keys, strings, and numbers of equal value.
fn assert_same(at: &str, ba: &Value, stock: &Value) {
    match (ba, stock) {
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{at}"
            );
            for (k, v) in a {
                assert_same(&format!("{at}.{k}"), v, &b[k]);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{at}: {ba} vs stock {stock}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_same(&format!("{at}[{i}]"), x, y);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            assert_eq!(a.as_f64(), b.as_f64(), "{at}: ba {a} vs stock {b}")
        }
        _ => assert_eq!(ba, stock, "{at}"),
    }
}

fn calls_json() -> String {
    serde_json::to_string(CALLS).unwrap()
}

fn run_stock() -> Value {
    let dir = std::env::temp_dir().join(format!("ba_handles_dg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("stock.py");
    std::fs::write(&script, format!("CALLS = {}\n{STOCK_PY}", calls_json())).unwrap();
    let out = Command::new(stock_blender())
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stock Blender failed: {text}");
    let _ = std::fs::remove_dir_all(&dir);
    text.lines()
        .find_map(|l| l.strip_prefix("STOCK "))
        .map(|line| serde_json::from_str(line).unwrap())
        .unwrap_or_else(|| panic!("no result from stock Blender: {text}"))
}

fn run_ba() -> Value {
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-handles-depsgraph");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let code = format!("const CALLS = {};\n{BA_JS}", calls_json());
    handlers
        .dispatch(
            "script.run",
            &json!({"code": code}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap_or_else(|e| panic!("script.run failed: {e:?}"))["result"]
        .clone()
}

#[test]
fn handles_across_depsgraph_calls_match_stock_and_freed_evaluated_data_says_what_freed_it() {
    if crate::support::stock_blender().is_none() { return; }
    if !crate::support::in_fresh_process() {
        return;
    }
    let stock = run_stock();
    let ba = run_ba();
    assert_same("", &ba["out"], &stock);

    // The cases do what they test: the evaluating calls free the evaluated mesh in stock too, the
    // others leave it, and to_mesh_clear frees the to_mesh result.
    for call in ["depsgraph.update", "view_layer.update", "frame_set"] {
        assert_eq!(stock[call]["em"], json!("removed"), "{call}: {stock}");
        assert_eq!(stock[call]["v0"][0], json!(-0.5), "{call}: {stock}");
    }
    for call in ["evaluated_get", "to_mesh_clear", "calc_loop_triangles"] {
        assert_eq!(stock[call]["em"], json!(26), "{call}: {stock}");
    }
    assert_eq!(stock["to_mesh_clear"]["tm"], json!("removed"), "{stock}");
    assert_eq!(
        stock["to_mesh again"],
        json!({"t1": "removed", "t2": 8}),
        "{stock}"
    );

    let errors = &ba["errors"];
    for (call, name) in [
        ("depsgraph.update", "depsgraph.update()"),
        ("view_layer.update", "view_layer.update()"),
        ("frame_set", "scene.frame_set()"),
    ] {
        assert_eq!(
            errors[format!("{call} em")],
            json!(format!(
                "{name} invalidated this evaluated mesh; reacquire it via \
                 ob.evaluated_get(depsgraph) or read D.meshes[...]"
            )),
            "{errors}"
        );
        assert_eq!(
            errors[format!("{call} ev0")],
            json!(format!(
                "{name} invalidated the evaluated mesh this MeshVertex belongs to; reacquire it \
                 via ob.evaluated_get(depsgraph).data or read D.meshes[...]"
            )),
            "{errors}"
        );
    }
    assert_eq!(
        errors["to_mesh_clear tm"],
        json!(
            "object.to_mesh_clear() freed this mesh from ob.to_mesh(); call ob.to_mesh() again or read D.meshes[...]"
        ),
        "{errors}"
    );
    assert_eq!(
        errors["to_mesh again t1"],
        json!(
            "object.to_mesh() freed this mesh from ob.to_mesh(); call ob.to_mesh() again or read D.meshes[...]"
        ),
        "{errors}"
    );
}
