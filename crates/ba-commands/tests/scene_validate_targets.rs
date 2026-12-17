//! scene.validate `targets`: opt-in geometric evidence for an intended support and for a light
//! reaching a subject, from evaluated meshes. A floating, a sunk and a resting box on a floor; a
//! support rotated and scaled non-uniformly (rays in its local space); a slanted face scaled
//! non-uniformly under a sun (normals by the inverse-transpose); a spot aimed away; an area light
//! facing away; a named blocker. Thin legs and a lone pin are found by rays from the subject's
//! lowest geometry; a ceiling or shelf above the subject takes no part; an instancer, an object
//! that does not render and an unevenly scaled spot are unknown. And the whole check is invisible
//! to the warm renderer: no fence, no dirty flag, the next frame is a patch.
//!
//! CPU only.

use ba_commands::render_executor::{self, Outcome, RenderExecutor, Scene, Task};
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::rc::Rc;

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut s = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        s.ok("session.reset", json!({}));
        s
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
    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
    /// The one target's entry, and every issue code.
    fn target(&mut self, target: Value) -> (Value, Vec<String>) {
        let out = self.ok("scene.validate", json!({"targets": [target]}));
        let codes = out["issues"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|i| i["code"].as_str().map(str::to_string))
            .collect();
        (out["targets"][0].clone(), codes)
    }
}

/// A 10×10 floor at z=0 and a unit cube named Box with its bottom at z.
fn floor_and_box(s: &mut Session<'_>, bottom: f64) {
    s.script(&format!(
        "bpy.ops.mesh.primitive_plane_add({{size: 10, location: [0, 0, 0]}});
         C.view_layer.objects.active.name = 'Floor';
         bpy.ops.mesh.primitive_cube_add({{size: 1, location: [0.3, -0.2, {}]}});
         C.view_layer.objects.active.name = 'Box';
         return 1;",
        bottom + 0.5
    ));
}

fn near(v: &Value, want: f64, tol: f64) -> bool {
    v.as_f64().is_some_and(|x| (x - want).abs() <= tol)
}

#[test]
fn a_floating_box_reports_its_gap() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-float");
        floor_and_box(&mut s, 0.3);
        let (t, codes) = s.target(json!({"subject": "Box", "support": "Floor"}));
        assert_eq!(t["state"], "floating", "{t}");
        assert!(near(&t["clearance"], 0.3, 1e-5), "{t}");
        assert_eq!(t["penetration"], json!(0.0), "{t}");
        // 81 grid rays and 6 from the bottom face (4 vertices, 2 triangle centres).
        assert_eq!(t["samples"], 87, "{t}");
        assert_eq!(t["low_samples"], 6, "{t}");
        assert_eq!(t["support_hit_ratio"], json!(1.0), "{t}");
        assert!(codes.contains(&"support_gap".to_string()), "{codes:?}");
    });
}

#[test]
fn a_sunk_box_reports_its_depth() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-sunk");
        floor_and_box(&mut s, -0.2);
        let (t, codes) = s.target(json!({"subject": "Box", "support": "Floor"}));
        assert_eq!(t["state"], "penetrating", "{t}");
        assert!(near(&t["penetration"], 0.2, 1e-5), "{t}");
        assert!(near(&t["clearance"], -0.2, 1e-5), "{t}");
        assert!(
            codes.contains(&"support_penetration".to_string()),
            "{codes:?}"
        );
    });
}

/// The box's bottom face lies exactly on the floor's: both are measured, one object at a time.
#[test]
fn a_resting_box_is_flush_within_tolerance() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-rest");
        floor_and_box(&mut s, 0.0);
        let (t, codes) =
            s.target(json!({"subject": "Box", "support": "Floor", "tolerance": 0.0001}));
        assert_eq!(t["state"], "resting", "{t}");
        assert!(near(&t["clearance"], 0.0, 1e-6), "{t}");
        assert_eq!(t["contact_ratio"], json!(1.0), "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
    });
}

/// A support turned 30° about Z and scaled (3, 1, 0.25): its top is at z=0.25 and its footprint a
/// rotated 6×2 box. The subject sits where the unrotated footprint would end (y=1.2 > 1), 0.05
/// above the top. Rays outside the support's local space would miss it or hit at z=1.
#[test]
fn a_rotated_non_uniformly_scaled_support_is_measured_in_its_own_space() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-rotated");
        s.script(
            "bpy.ops.mesh.primitive_cube_add({size: 2, location: [0, 0, 0]});
             const slab = C.view_layer.objects.active; slab.name = 'Slab';
             slab.rotation_euler = [0, 0, Math.PI / 6]; slab.scale = [3, 1, 0.25];
             bpy.ops.mesh.primitive_cube_add({size: 0.1, location: [0.3, 1.2, 0.35]});
             C.view_layer.objects.active.name = 'Chip';
             return 1;",
        );
        let (t, _) = s.target(json!({"subject": "Chip", "support": "Slab"}));
        assert_eq!(t["state"], "floating", "{t}");
        assert!(near(&t["clearance"], 0.05, 1e-5), "{t}");
        assert_eq!(t["support_hit_ratio"], json!(1.0), "{t}");
    });
}

/// A quad slanted 45° in its mesh data (local normal (0, −1, 1)/√2), its object scaled (1, 1, 3)
/// and turned about Z. The world normal is ∝ (0, −1, 1/3) (inverse-transpose): 71.57° from a sun
/// shining straight down. The plain matrix would give 18.43°.
#[test]
fn sun_incidence_uses_the_inverse_transpose_of_a_scaled_object() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-sun");
        s.script(
            "const me = D.meshes.new('Ramp');
             me.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, 1], [-1, 1, 1]], [], [[0, 1, 2, 3]]);
             me.update();
             const ramp = D.objects.new('Ramp', me); C.scene.collection.objects.link(ramp);
             ramp.scale = [1, 1, 3]; ramp.rotation_euler = [0, 0, 0.5];
             const sun = D.objects.new('Sun', D.lights.new('Sun', 'SUN'));
             C.scene.collection.objects.link(sun); sun.location = [40, 0, 9];
             return 1;",
        );
        let (t, _) = s.target(json!({"subject": "Ramp", "light": "Sun"}));
        assert_eq!(t["state"], "measured", "{t}");
        assert_eq!(t["type"], "SUN", "{t}");
        assert!(near(&t["elevation_deg"], 90.0, 1e-6), "{t}");
        assert_eq!(t["facing_ratio"], json!(1.0), "{t}");
        let want = (1.0f64 / 10f64.sqrt()).acos().to_degrees();
        assert!(
            near(&t["incidence_deg"]["mean"], want, 1e-3),
            "{t} want {want}"
        );
        assert_eq!(t["unblocked_ratio"], json!(1.0), "{t}");
    });
}

fn subject_and_light(s: &mut Session<'_>, kind: &str, rotation_x: f64) {
    s.script(&format!(
        "bpy.ops.mesh.primitive_cube_add({{size: 1, location: [0, 0, 0]}});
         C.view_layer.objects.active.name = 'Hero';
         const l = D.objects.new('Key', D.lights.new('Key', '{kind}'));
         C.scene.collection.objects.link(l); l.location = [0, 0, 5]; l.rotation_euler = [{rotation_x}, 0, 0];
         return 1;"
    ));
}

#[test]
fn a_spot_aimed_away_covers_none_of_the_subject() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-spot");
        subject_and_light(&mut s, "SPOT", std::f64::consts::PI);
        let (t, codes) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["type"], "SPOT", "{t}");
        assert_eq!(t["in_cone_ratio"], json!(0.0), "{t}");
        assert!(near(&t["axis_to_subject_deg"], 180.0, 1e-3), "{t}");
        assert!(
            codes.contains(&"light_misses_subject".to_string()),
            "{codes:?}"
        );
        // Aimed at it (the default −Z), the whole sampled top is inside the cone.
        s.script("D.objects.get('Key').rotation_euler = [0, 0, 0]; return 1;");
        let (t, codes) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["in_cone_ratio"], json!(1.0), "{t}");
        assert!(
            !codes.contains(&"light_misses_subject".to_string()),
            "{codes:?}"
        );
    });
}

#[test]
fn an_area_light_facing_away_is_reported() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-area");
        subject_and_light(&mut s, "AREA", std::f64::consts::PI);
        let (t, codes) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["emitting_side"], "back", "{t}");
        assert_eq!(t["facing_ratio"], json!(0.0), "{t}");
        assert!(codes.contains(&"light_faces_away".to_string()), "{codes:?}");
        s.script("D.objects.get('Key').rotation_euler = [0, 0, 0]; return 1;");
        let (t, _) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["emitting_side"], "front", "{t}");
    });
}

#[test]
fn a_blocker_between_light_and_subject_is_named() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-blocker");
        subject_and_light(&mut s, "POINT", 0.0);
        s.script(
            "bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, 2.5]});
             C.view_layer.objects.active.name = 'Shade';
             return 1;",
        );
        let (t, codes) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["unblocked_ratio"], json!(0.0), "{t}");
        assert_eq!(
            t["blockers"],
            json!([{"name": "Shade", "ratio": 1.0}]),
            "{t}"
        );
        assert!(codes.contains(&"light_blocked".to_string()), "{codes:?}");
    });
}

#[test]
fn a_bad_target_is_refused_and_no_target_adds_nothing() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-bad");
        floor_and_box(&mut s, 0.0);
        let both = s
            .call(
                "scene.validate",
                json!({"targets": [{"subject": "Box", "support": "Floor", "light": "Floor"}]}),
            )
            .unwrap_err();
        assert_eq!(both.code, ErrorCode::ValidationError, "{both:?}");
        assert!(
            both.message
                .contains("params.targets[0]: give exactly one of support or light"),
            "{both:?}"
        );
        let light = s
            .call(
                "scene.validate",
                json!({"targets": [{"subject": "Box", "light": "Floor"}]}),
            )
            .unwrap_err();
        assert_eq!(light.code, ErrorCode::ValidationError, "{light:?}");
        assert!(
            light.message.contains("'Floor' is not a LIGHT object"),
            "{light:?}"
        );
        let plain = s.ok("scene.validate", json!({}));
        assert!(plain.get("targets").is_none(), "{plain}");
    });
}

/// What the stub renderer was sent: an exact copy or a patch.
#[derive(Default)]
struct Log(Vec<&'static str>);

struct Recorder(Rc<RefCell<Log>>);

impl RenderExecutor for Recorder {
    fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
        Ok(true)
    }
    fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
        Ok(())
    }
    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
        self.0.borrow_mut().0.push(match task.scene {
            Scene::Exact { .. } => "exact",
            Scene::Patch(_) => "patch",
        });
        Ok(Outcome::Rendered(
            json!({"ok": true, "elapsed_ms": 0.0, "render_ms": 0.0}),
        ))
    }
    fn tick(&mut self) {}
    fn identity(&self) -> Option<Value> {
        None
    }
}

struct Installed;
impl Drop for Installed {
    fn drop(&mut self) {
        render_executor::install(None);
    }
}

/// Validate with targets between an edit and the next frame, at the top level and inside a
/// script: the warm base stays acknowledged, nothing is marked unsaved, the frame is a patch.
#[test]
fn validating_targets_keeps_the_warm_renderer_and_the_saved_state() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-mirror");
        floor_and_box(&mut s, 0.0);
        s.script(
            "const l = D.objects.new('Key', D.lights.new('Key', 'SPOT'));
             C.scene.collection.objects.link(l); l.location = [0, 0, 5]; return 1;",
        );
        let path = s.state.scratch_dir.join("targets-mirror.blend");
        s.ok("session.save", json!({"path": path}));
        let log = Rc::new(RefCell::new(Log::default()));
        render_executor::install(Some(Box::new(Recorder(log.clone()))));
        let _lane = Installed;
        s.ok("render.frame", json!({"engine": "BLENDER_EEVEE"}));
        assert!(s.state.mirror.active());

        let targets =
            json!([{"subject": "Box", "support": "Floor"}, {"subject": "Box", "light": "Key"}]);
        let revision = s.state.mirror.revision();
        s.ok("scene.validate", json!({"targets": targets}));
        let run = s.ok(
            "script.run",
            json!({"code": "return (await ba.scene.validate({targets: params.t})).targets.length;", "params": {"t": targets}}),
        );
        assert_eq!(run["result"], 2, "{run}");
        assert!(
            run.get("changed").is_none(),
            "a validating script changes nothing: {run}"
        );
        assert!(!s.state.dirty, "validate marked the scene unsaved");
        assert!(s.state.mirror.active(), "validate fenced the warm base");
        assert_eq!(s.state.mirror.revision(), revision);

        s.script("D.objects.get('Box').location.x = 0.7; return 1;");
        s.ok("scene.validate", json!({"targets": targets}));
        s.ok("render.frame", json!({"engine": "BLENDER_EEVEE"}));
        assert_eq!(
            log.borrow().0,
            ["exact", "patch"],
            "the frame after validate is a patch"
        );
    });
}

/// One mesh object made of axis-aligned boxes [x0, x1, y0, y1, z0, z1].
const BOXES: &str = "function boxes(name, list, loose = [], open = false) {
  const v = [], f = [];
  for (const [x0, x1, y0, y1, z0, z1] of list) {
    const b = v.length;
    v.push([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]);
    f.push([b, b + 3, b + 2, b + 1], [b, b + 1, b + 5, b + 4], [b + 1, b + 2, b + 6, b + 5], [b + 2, b + 3, b + 7, b + 6], [b + 3, b, b + 4, b + 7]);
    if (!open) f.push([b + 4, b + 5, b + 6, b + 7]);
  }
  v.push(...loose);
  const me = D.meshes.new(name); me.from_pydata(v, [], f); me.update();
  const ob = D.objects.new(name, me); C.scene.collection.objects.link(ob); return ob;
}
";

fn boxes(s: &mut Session<'_>, code: &str) {
    s.script(&format!("{BOXES}{code}\nreturn 1;"));
}

/// A chair, one mesh: a 0.5 m seat at 0.45–0.5 on four 3 cm legs standing on the floor, inset so
/// no ray of the 9×9 grid (cell 5.6 cm) meets a leg. The legs are its lowest geometry: rays from
/// there find them flush on the floor.
#[test]
fn a_chair_on_thin_legs_rests_on_the_floor() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-chair");
        boxes(
            &mut s,
            "boxes('Floor', [[-5, 5, -5, 5, -0.05, 0]]);
             const legs = [];
             for (const x of [-0.21, 0.18]) for (const y of [-0.21, 0.18]) legs.push([x, x + 0.03, y, y + 0.03, 0, 0.45]);
             boxes('Chair', [[-0.25, 0.25, -0.25, 0.25, 0.45, 0.5], ...legs]);",
        );
        let (t, codes) = s.target(json!({"subject": "Chair", "support": "Floor"}));
        assert_eq!(t["state"], "resting", "{t}");
        assert!(near(&t["clearance"], 0.0, 1e-6), "{t}");
        assert!(t["low_samples"].as_u64().unwrap() >= 4, "{t}");
        assert!(t["contact_ratio"].as_f64().unwrap() > 0.0, "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
    });
}

/// One 1 cm pin, off every grid ray, carries a 1 m plate; lifted 2 cm it floats by exactly that.
#[test]
fn a_single_thin_pin_under_a_wide_plate_is_measured() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-pin");
        boxes(
            &mut s,
            "boxes('Floor', [[-5, 5, -5, 5, -0.05, 0]]);
             boxes('Plate', [[-0.5, 0.5, -0.5, 0.5, 0.5, 0.52], [0.125, 0.135, -0.275, -0.265, 0, 0.5]]);",
        );
        let (t, _) = s.target(json!({"subject": "Plate", "support": "Floor"}));
        assert_eq!(t["state"], "resting", "{t}");
        s.script("D.objects.get('Plate').location.z = 0.02; return 1;");
        let (t, codes) = s.target(json!({"subject": "Plate", "support": "Floor"}));
        assert_eq!(t["state"], "floating", "{t}");
        assert!(near(&t["clearance"], 0.02, 1e-5), "{t}");
        assert!(codes.contains(&"support_gap".to_string()), "{codes:?}");
    });
}

/// A room, one mesh with a floor and a ceiling 3 m up: the ceiling above the crate takes no
/// part, and a crate sunk into the floor is still a penetration.
#[test]
fn a_ceiling_above_the_subject_takes_no_part() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-room");
        boxes(
            &mut s,
            "boxes('Room', [[-5, 5, -5, 5, -0.05, 0], [-5, 5, -5, 5, 3, 3.05]]);
             boxes('Crate', [[-0.5, 0.5, -0.5, 0.5, 0, 1]]);",
        );
        let (t, codes) = s.target(json!({"subject": "Crate", "support": "Room"}));
        assert_eq!(t["state"], "resting", "{t}");
        assert!(near(&t["clearance"], 0.0, 1e-6), "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
        s.script("D.objects.get('Crate').location.z = -0.2; return 1;");
        let (t, codes) = s.target(json!({"subject": "Crate", "support": "Room"}));
        assert_eq!(t["state"], "penetrating", "{t}");
        assert!(near(&t["penetration"], 0.2, 1e-5), "{t}");
        assert!(
            codes.contains(&"support_penetration".to_string()),
            "{codes:?}"
        );
    });
}

/// A cabinet, one mesh: a base and a shelf above the crate. The shelf is no penetration; a gap
/// under the crate is measured to the base.
#[test]
fn a_shelf_above_the_subject_takes_no_part() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-shelf");
        boxes(
            &mut s,
            "boxes('Cabinet', [[-1, 1, -1, 1, -0.1, 0], [-1, 1, -1, 1, 1.0, 1.05]]);
             boxes('Crate', [[-0.3, 0.3, -0.3, 0.3, 0, 0.6]]);",
        );
        let (t, _) = s.target(json!({"subject": "Crate", "support": "Cabinet"}));
        assert_eq!(t["state"], "resting", "{t}");
        s.script("D.objects.get('Crate').location.z = 0.1; return 1;");
        let (t, _) = s.target(json!({"subject": "Crate", "support": "Cabinet"}));
        assert_eq!(t["state"], "floating", "{t}");
        assert!(near(&t["clearance"], 0.1, 1e-5), "{t}");
    });
}

/// An object whose own mesh is not all of it is unknown, never partly measured: vertex
/// instancing, and a geometry-nodes tree with Instance on Points.
#[test]
fn an_instancer_is_unknown() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-instances");
        floor_and_box(&mut s, 0.0);
        s.script(
            "const box = D.objects.get('Box'); box.instance_type = 'VERTS';
             bpy.ops.mesh.primitive_cube_add({size: 0.1, location: [0, 0, 3]});
             C.view_layer.objects.active.parent = box;
             return 1;",
        );
        let (t, codes) = s.target(json!({"subject": "Box", "support": "Floor"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["subject:instances"]), "{t}");
        assert!(codes.contains(&"target_unknown".to_string()), "{codes:?}");

        s.script(
            "bpy.ops.mesh.primitive_cube_add({size: 1, location: [3, 0, 0.5]});
             const gn = C.view_layer.objects.active; gn.name = 'Scatter';
             const tree = D.node_groups.new('ScatterTree', 'GeometryNodeTree');
             tree.nodes.new('GeometryNodeInstanceOnPoints');
             gn.modifiers.new('GN', 'NODES').node_group = tree;
             return 1;",
        );
        let (t, _) = s.target(json!({"subject": "Scatter", "support": "Floor"}));
        assert_eq!(t["reasons"], json!(["subject:instances"]), "{t}");
    });
}

/// What does not render takes no part: a hide_render subject is unknown, a hide_render shade
/// blocks nothing (the blockers are what renders, too).
#[test]
fn objects_that_do_not_render_take_no_part() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-render");
        subject_and_light(&mut s, "POINT", 0.0);
        s.script(
            "bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, 2.5]});
             const shade = C.view_layer.objects.active; shade.name = 'Shade'; shade.hide_render = true;
             return 1;",
        );
        let (t, _) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["unblocked_ratio"], json!(1.0), "{t}");
        assert_eq!(t["blockers"], json!([]), "{t}");
        s.script("D.objects.get('Hero').hide_render = true; return 1;");
        let (t, _) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["reasons"], json!(["subject:not_rendered"]), "{t}");
    });
}

/// A spot scaled unevenly across its axis has an elliptical cone: the evidence stands, the state
/// is unknown.
#[test]
fn an_unevenly_scaled_spot_is_unknown() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-spot-scale");
        subject_and_light(&mut s, "SPOT", 0.0);
        s.script("D.objects.get('Key').scale = [2, 1, 1]; return 1;");
        let (t, _) = s.target(json!({"subject": "Hero", "light": "Key"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["spot_non_uniform_scale"]), "{t}");
        assert_eq!(t["in_cone_ratio"], json!(1.0), "{t}");
    });
}

const CHAIR_LEGS: &str = "const legs = (lows) => {
  const out = [], xs = [-0.21, 0.18];
  let i = 0;
  for (const x of xs) for (const y of xs) out.push([x, x + 0.03, y, y + 0.03, lows[i++], 0.45]);
  return out;
};
";

/// A loose vertex (no face) 1 cm under the chair is no surface: it neither sets the low band nor
/// casts a ray, and the legs are still found.
#[test]
fn a_loose_vertex_under_a_chair_is_ignored() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-loose");
        boxes(
            &mut s,
            &format!(
                "{CHAIR_LEGS}boxes('Floor', [[-5, 5, -5, 5, -0.05, 0]]);
                 boxes('Chair', [[-0.25, 0.25, -0.25, 0.25, 0.45, 0.5], ...legs([0, 0, 0, 0])], [[0, 0, -0.01]]);"
            ),
        );
        let (t, codes) = s.target(json!({"subject": "Chair", "support": "Floor"}));
        assert_eq!(t["state"], "resting", "{t}");
        assert!(near(&t["clearance"], 0.0, 1e-6), "{t}");
        assert!(t["low_samples"].as_u64().unwrap() >= 24, "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
    });
}

/// One leg 1 cm longer than the others: every leg is sampled (4 × 4 vertices and 2 centres), and
/// the state follows the longest, which stands on the floor.
#[test]
fn every_leg_is_sampled_when_one_is_longer() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-long-leg");
        boxes(
            &mut s,
            &format!(
                "{CHAIR_LEGS}boxes('Floor', [[-5, 5, -5, 5, -0.05, 0]]);
                 boxes('Chair', [[-0.25, 0.25, -0.25, 0.25, 0.45, 0.5], ...legs([0, 0.01, 0.01, 0.01])]);"
            ),
        );
        let (t, _) = s.target(json!({"subject": "Chair", "support": "Floor"}));
        assert_eq!(t["state"], "resting", "{t}");
        assert!(near(&t["clearance"], 0.0, 1e-6), "{t}");
        assert!(
            t["low_samples"].as_u64().unwrap() >= 24,
            "every leg sampled: {t}"
        );
        // Lifted 2 cm, the longest leg still decides: a 2 cm gap, not 3.
        s.script("D.objects.get('Chair').location.z = 0.02; return 1;");
        let (t, _) = s.target(json!({"subject": "Chair", "support": "Floor"}));
        assert_eq!(t["state"], "floating", "{t}");
        assert!(near(&t["clearance"], 0.02, 1e-5), "{t}");
    });
}

/// A 0.2 m box wholly inside a 1 m slab: no slab surface crosses it, and along a ray a solid block
/// and a hollow shell look the same, so it is unknown (inside_support), never floating. A box half
/// sunk into the slab is crossed by its top: it penetrates by the sunk part.
#[test]
fn a_box_inside_a_thick_support_is_unknown_and_a_half_sunk_one_penetrates() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-buried");
        boxes(
            &mut s,
            "boxes('Slab', [[-2, 2, -2, 2, -0.5, 0.5]]);
             boxes('Crate', [[-0.1, 0.1, -0.1, 0.1, -0.1, 0.1]]);",
        );
        let (t, codes) = s.target(json!({"subject": "Crate", "support": "Slab"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["support:inside_support"]), "{t}");
        assert_eq!(t["inside_support"], t["samples"], "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
        s.script("D.objects.get('Crate').location.z = 0.5; return 1;");
        let (t, _) = s.target(json!({"subject": "Crate", "support": "Slab"}));
        assert_eq!(t["state"], "penetrating", "{t}");
        assert!(near(&t["penetration"], 0.1, 1e-5), "half sunk: {t}");
    });
}

/// An open subject has no exit to pair a ray with: a lidless cup sunk into the floor is unknown
/// (open_mesh), not a measurement from its bottom alone. An uncapped tube has no surface a
/// vertical ray meets (its walls are vertical): unknown too.
#[test]
fn an_open_subject_is_unknown() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-open");
        boxes(
            &mut s,
            "boxes('Floor', [[-5, 5, -5, 5, -0.05, 0]]);
             boxes('Cup', [[-0.2, 0.2, -0.2, 0.2, -0.1, 0.3]], [], true);",
        );
        let (t, codes) = s.target(json!({"subject": "Cup", "support": "Floor"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["subject:open_mesh"]), "{t}");
        assert_eq!(t["unpaired"], t["samples"], "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
        s.script(
            "bpy.ops.mesh.primitive_cylinder_add({radius: 0.3, depth: 1, end_fill_type: 'NOTHING', location: [2, 0, 0.3]});
             C.view_layer.objects.active.name = 'Tube';
             return 1;",
        );
        let (t, _) = s.target(json!({"subject": "Tube", "support": "Floor"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["subject:no_rays_hit"]), "{t}");
    });
}

/// A room made of one scaled default cube (normals outward), a crate standing on its floor: the
/// crate is inside the closed cube and no cube surface crosses it, which a solid block around the
/// crate would look like too. Unknown (inside_support), never penetrating.
#[test]
fn a_crate_in_a_room_made_of_one_cube_is_unknown_not_penetrating() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "targets-cube-room");
        s.script(
            "bpy.ops.mesh.primitive_cube_add({size: 2, location: [0, 0, 1.5]});
             const room = C.view_layer.objects.active; room.name = 'Room'; room.scale = [5, 5, 1.5];
             bpy.ops.mesh.primitive_cube_add({size: 1, location: [0.4, -0.3, 0.5]});
             C.view_layer.objects.active.name = 'Crate';
             return 1;",
        );
        let (t, codes) = s.target(json!({"subject": "Crate", "support": "Room"}));
        assert_eq!(t["state"], "unknown", "{t}");
        assert_eq!(t["reasons"], json!(["support:inside_support"]), "{t}");
        assert!(t.get("clearance").is_none(), "{t}");
        assert!(
            !codes.iter().any(|c| c.starts_with("support_")),
            "{codes:?}"
        );
        assert!(codes.contains(&"target_unknown".to_string()), "{codes:?}");
    });
}
