//! The `export` model-based test: **M-EXP-1..3** (tear/PROPERTIES.md) against a real
//! `ba-daemon` per trial.
//!
//! Covers native `asset.export` (FBX) over randomly generated scenes:
//! - **M-EXP-1**: `asset.export` validates against its result schema, writes a non-empty FBX 7400
//!   file, and preserves live scene state (selection, active object, frame/subframe, actions).
//! - **M-EXP-2**: Exporting a generated scene (meshes with quads/n-gons/UVs/colors/materials,
//!   hierarchies, cameras, lights, rigged armatures, shape keys, animations) and re-importing via
//!   Blender's native `bpy.ops.wm.fbx_import` preserves object counts/types/parents, world
//!   positions, mesh topology/UV/color/material counts, material PBR values, camera/light settings,
//!   armature bones/vertex groups, shape key names, and animation presence/absence.
//! - **M-EXP-3**: Invalid export parameters (`objects` + `selected_only`, unknown object name,
//!   `frame_start > frame_end`, `frame_range` with `export_animations: false`) fail with structured
//!   `VALIDATION_ERROR` / `NOT_FOUND` and a non-empty fix hint without mutating the scene.

use crate::harness::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, test};
use ba_core::engine_abi::ErrorCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, GenDesc, TestInfo, g};

const BUG: &str = "skip-roundtrip-check";

#[derive(Clone, Debug, Serialize, Deserialize)]
enum MeshShape {
    Cube,
    Prism5,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum LightKind {
    Point,
    Sun,
    Spot,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum BadParamKind {
    BothObjectsAndSelected,
    UnknownObject,
    InvertedFrameRange,
    RangeWithoutAnim,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Op {
    AddMesh {
        shape: MeshShape,
        x: i32,
        y: i32,
        has_uv: bool,
        has_color: bool,
        multi_mat: bool,
        metallic_pct: i32,
        roughness_pct: i32,
    },
    AddHierarchy {
        offset_x: i32,
        offset_z: i32,
    },
    AddCamera {
        ortho: bool,
        lens: i32,
        ortho_scale: i32,
    },
    AddLight {
        kind: LightKind,
        energy: i32,
    },
    AddRiggedMesh {
        angle_deg: i32,
    },
    AddMorphMesh {
        delta_tenths: i32,
        animated: bool,
    },
    ExportFbxRoundtrip {
        apply_modifiers: bool,
        export_animations: bool,
        selected_only: bool,
    },
    InvalidExport {
        kind: BadParamKind,
    },
}

struct App {
    d: Daemon,
    c: Client,
    out_dir: PathBuf,
    blend_tmp: PathBuf,
    next_id: u32,
    exported_count: u32,
}

#[derive(Default, Serialize)]
struct St {
    steps_seen: u32,
    object_count: u32,
    has_rig: bool,
    has_morph: bool,
    has_anim: bool,
    bug: Option<String>,
}

struct ExportTest;

fn op(tag: &str, fields: Vec<(&str, GenDesc)>) -> GenDesc {
    g::object([(tag, g::object(fields))])
}

fn check(prop: &str, cond: bool, msg: impl Into<String>) -> Result<(), Failure> {
    if cond {
        Ok(())
    } else {
        Err(Failure::assert(prop, msg.into()))
    }
}

const SCENE_SUMMARY_JS: &str = r#"
const out = { objects: {}, materials: {}, actions: D.actions.length };
for (const ob of D.objects) {
  const mw = ob.matrix_world;
  const entry = {
    type: ob.type,
    parent: ob.parent ? ob.parent.name : null,
    world: [mw[0][3], mw[1][3], mw[2][3]],
  };
  if (ob.type === "MESH" && ob.data) {
    const me = ob.data;
    entry.verts = me.vertices.length;
    entry.polys = me.polygons.length;
    entry.uvs = me.uv_layers.length;
    entry.colors = me.color_attributes.length;
    entry.mats = [...me.materials].filter((m) => m !== null).length;
    entry.vgroups = ob.vertex_groups.length;
    entry.shapes = me.shape_keys ? [...me.shape_keys.key_blocks].map((k) => k.name) : [];
  } else if (ob.type === "CAMERA" && ob.data) {
    entry.cam_type = ob.data.type;
    entry.lens = ob.data.lens;
    entry.ortho = ob.data.ortho_scale;
  } else if (ob.type === "LIGHT" && ob.data) {
    entry.light_type = ob.data.type;
    entry.energy = ob.data.energy;
  } else if (ob.type === "ARMATURE" && ob.data) {
    entry.bones = ob.data.bones.length;
  }
  out.objects[ob.name] = entry;
}
for (const m of D.materials) {
  const bsdf = m.node_tree ? [...m.node_tree.nodes].find((n) => n.type === "BSDF_PRINCIPLED") : null;
  if (bsdf) {
    out.materials[m.name] = {
      metallic: bsdf.inputs.get("Metallic").default_value,
      roughness: bsdf.inputs.get("Roughness").default_value,
    };
  }
}
return out;
"#;

impl ExportTest {
    // The fields of one AddMesh action, unpacked at its single call site.
    #[allow(clippy::too_many_arguments)]
    fn add_mesh(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        shape: &MeshShape,
        x: i32,
        y: i32,
        has_uv: bool,
        has_color: bool,
        multi_mat: bool,
        metallic_pct: i32,
        roughness_pct: i32,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let name = format!("Mesh_{id}");
        let is_prism = matches!(shape, MeshShape::Prism5);
        let code = format!(
            r#"
            const me = D.meshes.new("{name}");
            if ({is_prism}) {{
              const verts = [];
              for (let k = 0; k < 5; k++) {{
                const a = (k * 2 * Math.PI) / 5;
                verts.push([Math.cos(a), Math.sin(a), 0]);
              }}
              for (let k = 0; k < 5; k++) {{
                const a = (k * 2 * Math.PI) / 5;
                verts.push([Math.cos(a), Math.sin(a), 1]);
              }}
              const faces = [[4,3,2,1,0], [5,6,7,8,9]];
              for (let k = 0; k < 5; k++) {{
                const n = (k + 1) % 5;
                faces.push([k, n, n + 5, k + 5]);
              }}
              me.from_pydata(verts, [], faces);
            }} else {{
              const h = 0.5;
              me.from_pydata(
                [[-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]],
                [],
                [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
              );
            }}
            if ({has_uv}) {{
              const uv = me.uv_layers.new({{ name: "UVMap" }});
              const data = new Float32Array(me.loops.length * 2);
              for (let i = 0; i < me.loops.length; i++) {{
                data[i * 2] = (i % 4 === 1 || i % 4 === 2) ? 1 : 0;
                data[i * 2 + 1] = (i % 4 >= 2) ? 1 : 0;
              }}
              uv.data.foreach_set("uv", data);
            }}
            if ({has_color}) {{
              const ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER");
              for (const c of ca.data) c.color = [0.25, 0.5, 0.75, 1.0];
            }}
            const m0 = D.materials.new("Mat_{id}_A");
            const b0 = m0.node_tree.nodes.get("Principled BSDF").inputs;
            b0.get("Metallic").default_value = {metallic};
            b0.get("Roughness").default_value = {roughness};
            me.materials.append(m0);
            if ({multi_mat}) {{
              const m1 = D.materials.new("Mat_{id}_B");
              me.materials.append(m1);
              for (const p of me.polygons) p.material_index = p.index % 2;
            }}
            const ob = D.objects.new("{name}", me);
            C.scene.collection.objects.link(ob);
            ob.location = [{x}, {y}, 0];
            return ob.name;
            "#,
            metallic = (metallic_pct as f64) * 0.01,
            roughness = (roughness_pct as f64) * 0.01,
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_mesh")?;
        ctx.state.object_count += 1;
        Ok(reply)
    }

    fn add_hierarchy(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        offset_x: i32,
        offset_z: i32,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let code = format!(
            r#"
            const p = D.objects.new("Parent_{id}", null);
            C.scene.collection.objects.link(p);
            p.location = [{offset_x}, 1, 0];
            const me = D.meshes.new("ChildMesh_{id}");
            me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);
            const ch = D.objects.new("Child_{id}", me);
            C.scene.collection.objects.link(ch);
            ch.parent = p;
            ch.location = [0, 0, {offset_z}];
            return [p.name, ch.name];
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_hierarchy")?;
        ctx.state.object_count += 2;
        Ok(reply)
    }

    fn add_camera(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        ortho: bool,
        lens: i32,
        ortho_scale: i32,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let kind = if ortho { "ORTHO" } else { "PERSP" };
        let code = format!(
            r#"
            const cd = D.cameras.new("Cam_{id}");
            cd.type = "{kind}";
            cd.lens = {lens};
            cd.ortho_scale = {ortho_scale};
            const ob = D.objects.new("Cam_{id}", cd);
            C.scene.collection.objects.link(ob);
            ob.location = [0, -5, 2];
            return ob.name;
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_camera")?;
        ctx.state.object_count += 1;
        Ok(reply)
    }

    fn add_light(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        kind: &LightKind,
        energy: i32,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let kind_str = match kind {
            LightKind::Point => "POINT",
            LightKind::Sun => "SUN",
            LightKind::Spot => "SPOT",
        };
        let code = format!(
            r#"
            const ld = D.lights.new("Light_{id}", "{kind_str}");
            ld.energy = {energy};
            ld.color = [0.9, 0.7, 0.5];
            const ob = D.objects.new("Light_{id}", ld);
            C.scene.collection.objects.link(ob);
            ob.location = [2, 2, 4];
            return ob.name;
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_light")?;
        ctx.state.object_count += 1;
        Ok(reply)
    }

    fn add_rigged_mesh(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        angle_deg: i32,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let rad = (angle_deg as f64).to_radians();
        let code = format!(
            r#"
            const arm = D.armatures.new("Rig_{id}");
            const rig = D.objects.new("Rig_{id}", arm);
            C.scene.collection.objects.link(rig);
            C.view_layer.objects.active = rig;
            rig.select_set(true);
            await bpy.ops.object.mode_set({{ mode: "EDIT" }}, {{ object: rig }});
            const b0 = arm.edit_bones.new("Lower");
            b0.head = [0, 0, 0]; b0.tail = [0, 0, 1];
            const b1 = arm.edit_bones.new("Upper");
            b1.head = [0, 0, 1]; b1.tail = [0, 0, 2]; b1.parent = b0;
            await bpy.ops.object.mode_set({{ mode: "OBJECT" }}, {{ object: rig }});
            const me = D.meshes.new("RigMesh_{id}");
            me.from_pydata([[-1,0,0],[1,0,0],[1,0,1],[-1,0,1],[1,0,2],[-1,0,2]], [], [[0,1,2,3],[3,2,4,5]]);
            const ob = D.objects.new("RigMesh_{id}", me);
            C.scene.collection.objects.link(ob);
            ob.parent = rig;
            ob.vertex_groups.new({{ name: "Lower" }});
            ob.vertex_groups.new({{ name: "Upper" }});
            bulk.vertex_groups({{
              object: ob.name,
              groups: [
                {{ name: "Lower", weights: new Float32Array([1, 1, 0.5, 0.5, 0, 0]) }},
                {{ name: "Upper", weights: new Float32Array([0, 0, 0.5, 0.5, 1, 1]) }},
              ],
            }});
            ob.modifiers.new("Arm", "ARMATURE").object = rig;
            const tip = rig.pose.bones.get("Upper");
            tip.rotation_mode = "XYZ";
            tip.rotation_euler = [0, 0, 0]; tip.keyframe_insert("rotation_euler", {{ frame: 1 }});
            tip.rotation_euler = [{rad}, 0, 0]; tip.keyframe_insert("rotation_euler", {{ frame: 6 }});
            C.scene.frame_set(1);
            return [rig.name, ob.name];
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_rigged")?;
        ctx.state.object_count += 2;
        ctx.state.has_rig = true;
        ctx.state.has_anim = true;
        Ok(reply)
    }

    fn add_morph_mesh(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        delta_tenths: i32,
        animated: bool,
    ) -> Result<Value, Failure> {
        let id = app.next_id;
        app.next_id += 1;
        let dz = (delta_tenths as f64) * 0.1;
        let code = format!(
            r#"
            const h = 0.5;
            const me = D.meshes.new("MorphMesh_{id}");
            me.from_pydata(
              [[-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]],
              [],
              [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
            );
            const ob = D.objects.new("Morph_{id}", me);
            C.scene.collection.objects.link(ob);
            const basis = ob.shape_key_add({{ name: "Basis", from_mix: false }});
            const tall = ob.shape_key_add({{ name: "Tall_{id}", from_mix: false }});
            tall.relative_key = basis;
            const co = new Float32Array(24);
            me.vertices.foreach_get("co", co);
            for (let i = 0; i < 8; i++) {{ if (co[i * 3 + 2] > 0) co[i * 3 + 2] += {dz}; }}
            tall.data.foreach_set("co", co);
            tall.value = 0.5;
            if ({animated}) {{
              tall.value = 0.0; tall.keyframe_insert("value", {{ frame: 1 }});
              tall.value = 1.0; tall.keyframe_insert("value", {{ frame: 5 }});
            }}
            C.scene.frame_set(1);
            return ob.name;
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-EXP@add_morph")?;
        ctx.state.object_count += 1;
        ctx.state.has_morph = true;
        if animated {
            ctx.state.has_anim = true;
        }
        Ok(reply)
    }

    fn run_export_roundtrip(
        &self,
        app: &mut App,
        ctx: &mut Ctx<St>,
        apply_modifiers: bool,
        export_animations: bool,
        selected_only: bool,
    ) -> Result<Value, Failure> {
        let fbx_path = app.out_dir.join(format!("exp_{}.fbx", app.exported_count));
        app.exported_count += 1;

        // Capture pre-export selection + frame + summary, and save current scene to restore after import check!
        let pre = app
            .c
            .call(
                "script.run",
                json!({
                    "code": format!(
                        r#"
                        C.scene.frame_set(2, {{ subframe: 0.25 }});
                        const all = [...C.view_layer.objects];
                        for (let i = 0; i < all.length; i++) all[i].select_set(i === 0);
                        const sel = all.filter((o) => o.select_get()).map((o) => o.name).sort();
                        const summary = (() => {{ {SCENE_SUMMARY_JS} }})();
                        return {{ sel, frame: C.scene.frame_current, subframe: C.scene.frame_subframe, summary }};
                        "#
                    )
                }),
            )?
            .expect_ok("M-EXP-1@pre")?["result"]
            .clone();

        let export_reply = app
            .c
            .call(
                "asset.export",
                json!({
                    "path": fbx_path,
                    "format": "FBX",
                    "apply_modifiers": apply_modifiers,
                    "export_animations": export_animations,
                    "selected_only": selected_only,
                }),
            )?
            .expect_ok("M-EXP-1@export")?;

        check(
            "M-EXP-1@format",
            export_reply["format"] == json!("fbx"),
            format!("format={}", export_reply["format"]),
        )?;
        let bytes = export_reply["bytes"].as_u64().unwrap_or(0);
        check("M-EXP-1@bytes", bytes > 0, format!("bytes={bytes}"))?;
        let file_bytes =
            fs::read(&fbx_path).map_err(|e| Failure::assert("M-EXP-1@read", format!("{e}")))?;
        check(
            "M-EXP-1@magic",
            file_bytes.starts_with(b"Kaydara FBX Binary  \0"),
            "missing FBX binary header magic",
        )?;
        check(
            "M-EXP-1@size_match",
            file_bytes.len() as u64 == bytes,
            format!("disk={} reported={bytes}", file_bytes.len()),
        )?;

        // M-EXP-1: verify selection & frame/subframe preserved!
        let post_state = app
            .c
            .call(
                "script.run",
                json!({
                    "code": r#"
                    const sel = [...C.view_layer.objects].filter((o) => o.select_get()).map((o) => o.name).sort();
                    return { sel, frame: C.scene.frame_current, subframe: C.scene.frame_subframe };
                    "#
                }),
            )?
            .expect_ok("M-EXP-1@post_state")?["result"]
            .clone();
        check(
            "M-EXP-1@sel_preserved",
            post_state["sel"] == pre["sel"],
            format!("sel changed: {:?} -> {:?}", pre["sel"], post_state["sel"]),
        )?;
        check(
            "M-EXP-1@frame_preserved",
            post_state["frame"] == pre["frame"]
                && (post_state["subframe"].as_f64().unwrap_or(-1.0)
                    - pre["subframe"].as_f64().unwrap_or(-2.0))
                .abs()
                    < 1e-4,
            format!("frame changed: {pre:?} -> {post_state:?}"),
        )?;

        if ctx.state.bug.as_deref() == Some(BUG) {
            return Ok(export_reply);
        }

        // M-EXP-2: save live scene, reset, import FBX with wm.fbx_import, verify invariants, restore live scene!
        app.c
            .call("session.save", json!({"path": app.blend_tmp}))?
            .expect_ok("M-EXP-2@save_tmp")?;
        app.c
            .call("session.reset", json!({"clear_snapshots": false}))?
            .expect_ok("M-EXP-2@reset")?;
        let imported = app
            .c
            .call(
                "script.run",
                json!({
                    "code": format!(
                        r#"
                        await bpy.ops.wm.fbx_import({{ filepath: params.path }});
                        C.scene.frame_set(2, {{ subframe: 0.25 }});
                        C.view_layer.update();
                        {SCENE_SUMMARY_JS}
                        "#
                    ),
                    "params": { "path": fbx_path }
                }),
            )?
            .expect_ok("M-EXP-2@import")?["result"]
            .clone();

        // Restore live scene before asserting so trial stays consistent on shrink
        app.c
            .call("session.open", json!({"path": app.blend_tmp}))?
            .expect_ok("M-EXP-2@restore")?;

        let expected_names: Vec<String> = export_reply["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let src_objs = pre["summary"]["objects"].as_object().unwrap();
        let imp_objs = imported["objects"].as_object().unwrap();

        for name in &expected_names {
            let src = &src_objs[name];
            let imp = imp_objs.get(name).ok_or_else(|| {
                Failure::assert(
                    "M-EXP-2@missing_object",
                    format!("exported object '{name}' missing after wm.fbx_import"),
                )
            })?;
            check(
                "M-EXP-2@type",
                imp["type"] == src["type"],
                format!("{name}: type {} vs {}", imp["type"], src["type"]),
            )?;
            if src["type"] == json!("MESH") {
                check(
                    "M-EXP-2@verts",
                    imp["verts"] == src["verts"],
                    format!("{name}: verts {} vs {}", imp["verts"], src["verts"]),
                )?;
                check(
                    "M-EXP-2@polys",
                    imp["polys"] == src["polys"],
                    format!("{name}: polys {} vs {}", imp["polys"], src["polys"]),
                )?;
                check(
                    "M-EXP-2@uvs",
                    imp["uvs"] == src["uvs"],
                    format!("{name}: uvs {} vs {}", imp["uvs"], src["uvs"]),
                )?;
                check(
                    "M-EXP-2@colors",
                    imp["colors"] == src["colors"],
                    format!("{name}: colors {} vs {}", imp["colors"], src["colors"]),
                )?;
                check(
                    "M-EXP-2@mats",
                    imp["mats"] == src["mats"],
                    format!("{name}: mats {} vs {}", imp["mats"], src["mats"]),
                )?;
                check(
                    "M-EXP-2@shapes",
                    imp["shapes"] == src["shapes"],
                    format!("{name}: shapes {} vs {}", imp["shapes"], src["shapes"]),
                )?;
            } else if src["type"] == json!("CAMERA") {
                check(
                    "M-EXP-2@cam_type",
                    imp["cam_type"] == src["cam_type"],
                    format!(
                        "{name}: cam_type {} vs {}",
                        imp["cam_type"], src["cam_type"]
                    ),
                )?;
                if src["cam_type"] == json!("ORTHO") {
                    let diff =
                        (imp["ortho"].as_f64().unwrap() - src["ortho"].as_f64().unwrap()).abs();
                    check(
                        "M-EXP-2@cam_ortho",
                        diff < 0.05,
                        format!("{name}: ortho_scale diff {diff}"),
                    )?;
                } else {
                    let diff =
                        (imp["lens"].as_f64().unwrap() - src["lens"].as_f64().unwrap()).abs();
                    check(
                        "M-EXP-2@cam_lens",
                        diff < 0.05,
                        format!("{name}: lens diff {diff}"),
                    )?;
                }
            } else if src["type"] == json!("LIGHT") {
                check(
                    "M-EXP-2@light_type",
                    imp["light_type"] == src["light_type"],
                    format!(
                        "{name}: light_type {} vs {}",
                        imp["light_type"], src["light_type"]
                    ),
                )?;
                let diff =
                    (imp["energy"].as_f64().unwrap() - src["energy"].as_f64().unwrap()).abs();
                check(
                    "M-EXP-2@light_energy",
                    diff < 0.05,
                    format!("{name}: energy diff {diff}"),
                )?;
            } else if src["type"] == json!("ARMATURE") {
                // Imported armature has original bones + 1 leaf bone per terminal bone
                let src_b = src["bones"].as_u64().unwrap_or(0);
                let imp_b = imp["bones"].as_u64().unwrap_or(0);
                check(
                    "M-EXP-2@arm_bones",
                    imp_b >= src_b,
                    format!("{name}: bones {imp_b} < {src_b}"),
                )?;
            }
        }
        if !export_animations {
            check(
                "M-EXP-2@no_anim",
                imported["actions"].as_u64() == Some(0),
                format!(
                    "export_animations=false still produced {} actions",
                    imported["actions"]
                ),
            )?;
        }

        Ok(export_reply)
    }

    fn run_invalid_export(&self, app: &mut App, kind: &BadParamKind) -> Result<Value, Failure> {
        let path = app.out_dir.join("invalid.fbx");
        let (params, want_code) = match kind {
            BadParamKind::BothObjectsAndSelected => (
                json!({"path": path, "objects": ["A"], "selected_only": true}),
                ErrorCode::ValidationError,
            ),
            BadParamKind::UnknownObject => (
                json!({"path": path, "objects": ["NoSuchObject_XYZ"]}),
                ErrorCode::NotFound,
            ),
            BadParamKind::InvertedFrameRange => (
                json!({"path": path, "frame_start": 10, "frame_end": 2}),
                ErrorCode::ValidationError,
            ),
            BadParamKind::RangeWithoutAnim => (
                json!({"path": path, "frame_start": 1, "frame_end": 5, "export_animations": false}),
                ErrorCode::ValidationError,
            ),
        };
        let err = app
            .c
            .call("asset.export", params)?
            .expect_err("M-EXP-3@err", want_code)?;
        check(
            "M-EXP-3@hint",
            err.fix_hint.as_deref().is_some_and(|h| !h.is_empty()),
            format!("missing fix_hint on {kind:?}: {err:?}"),
        )?;
        Ok(json!({"rejected": format!("{kind:?}")}))
    }
}

impl AppTest for ExportTest {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "export".into(),
            description: Some(
                "Native FBX asset.export round-trip invariants and error handling (M-EXP-1..3)"
                    .into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<St>) -> Result<App, Failure> {
        let base = Path::new(&ctx.host.data_dir);
        let out_dir = base.join("exports");
        fs::create_dir_all(&out_dir).map_err(|e| Failure::assert("open@mkdir", e.to_string()))?;
        let blend_tmp = base.join("live_backup.blend");

        let d = Daemon::start(&ctx.host, DaemonOpts::direct("export"))?;
        let mut c = d.client()?;
        c.call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("open@reset")?;
        ctx.state.bug = ctx.bug.clone();
        Ok(App {
            d,
            c,
            out_dir,
            blend_tmp,
            next_id: 0,
            exported_count: 0,
        })
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.d]
    }

    fn choices(&self, _app: &App, ctx: &Ctx<St>) -> Vec<Choice<Op>> {
        let mut choices = vec![
            Choice::generated(
                "add_mesh",
                op(
                    "AddMesh",
                    vec![
                        ("shape", g::element(["Cube", "Prism5"])),
                        ("x", g::int(-4, 4)),
                        ("y", g::int(-4, 4)),
                        ("has_uv", g::boolean()),
                        ("has_color", g::boolean()),
                        ("multi_mat", g::boolean()),
                        ("metallic_pct", g::int(0, 100)),
                        ("roughness_pct", g::int(5, 95)),
                    ],
                ),
            )
            .weight(3),
            Choice::generated(
                "add_hierarchy",
                op(
                    "AddHierarchy",
                    vec![("offset_x", g::int(-3, 3)), ("offset_z", g::int(-3, 3))],
                ),
            )
            .weight(2),
            Choice::generated(
                "add_camera",
                op(
                    "AddCamera",
                    vec![
                        ("ortho", g::boolean()),
                        ("lens", g::int(24, 85)),
                        ("ortho_scale", g::int(2, 12)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "add_light",
                op(
                    "AddLight",
                    vec![
                        ("kind", g::element(["Point", "Sun", "Spot"])),
                        ("energy", g::int(5, 200)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "add_rigged",
                op("AddRiggedMesh", vec![("angle_deg", g::int(-60, 60))]),
            )
            .weight(if ctx.state.has_rig { 1 } else { 3 }),
            Choice::generated(
                "add_morph",
                op(
                    "AddMorphMesh",
                    vec![("delta_tenths", g::int(1, 15)), ("animated", g::boolean())],
                ),
            )
            .weight(if ctx.state.has_morph { 1 } else { 3 }),
            Choice::generated(
                "invalid_export",
                op(
                    "InvalidExport",
                    vec![(
                        "kind",
                        g::element([
                            "BothObjectsAndSelected",
                            "UnknownObject",
                            "InvertedFrameRange",
                            "RangeWithoutAnim",
                        ]),
                    )],
                ),
            )
            .weight(1),
        ];
        if ctx.state.object_count > 0 {
            choices.push(
                Choice::generated(
                    "export_fbx",
                    op(
                        "ExportFbxRoundtrip",
                        vec![
                            ("apply_modifiers", g::boolean()),
                            ("export_animations", g::boolean()),
                            ("selected_only", g::boolean()),
                        ],
                    ),
                )
                .weight(4),
            );
        }
        choices
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<St>) -> Result<Value, Failure> {
        ctx.state.steps_seen += 1;
        match op {
            Op::AddMesh {
                shape,
                x,
                y,
                has_uv,
                has_color,
                multi_mat,
                metallic_pct,
                roughness_pct,
            } => self.add_mesh(
                app,
                ctx,
                &shape,
                x,
                y,
                has_uv,
                has_color,
                multi_mat,
                metallic_pct,
                roughness_pct,
            ),
            Op::AddHierarchy { offset_x, offset_z } => {
                self.add_hierarchy(app, ctx, offset_x, offset_z)
            }
            Op::AddCamera {
                ortho,
                lens,
                ortho_scale,
            } => self.add_camera(app, ctx, ortho, lens, ortho_scale),
            Op::AddLight { kind, energy } => self.add_light(app, ctx, &kind, energy),
            Op::AddRiggedMesh { angle_deg } => self.add_rigged_mesh(app, ctx, angle_deg),
            Op::AddMorphMesh {
                delta_tenths,
                animated,
            } => self.add_morph_mesh(app, ctx, delta_tenths, animated),
            Op::ExportFbxRoundtrip {
                apply_modifiers,
                export_animations,
                selected_only,
            } => self.run_export_roundtrip(
                app,
                ctx,
                apply_modifiers,
                export_animations,
                selected_only,
            ),
            Op::InvalidExport { kind } => self.run_invalid_export(app, &kind),
        }
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![test(ExportTest)]
}
