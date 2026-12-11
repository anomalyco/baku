//! Diorama pilot regression: session.reset leaves nothing of an opened file. Everything the
//! scene carries (objects and their data, actions, worlds, markers, view layers, render, frame
//! and unit settings) must return to exactly the fresh-session state, checked through
//! session.info's digest, scene.inspect and direct bpy reads. Cycles on the CPU, no GPU.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

mod support;
use support::key_two;

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        let mut s = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-r2-pilot-bugs"),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
        };
        s.ok("session.reset", json!({}));
        s
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        let res = self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )?;
        let errors = ba_spec::validate_params(&res, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{res}"
        );
        Ok(res)
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }
}

/// What session.reset must restore: the content digest, the overview and a set of direct reads.
fn reset_state(s: &mut Session) -> Value {
    let digest = s.ok("session.info", json!({"digest": true}))["digest"].clone();
    let inspect = s.ok("scene.inspect", json!({}));
    let reads = s.ok(
        "script.run",
        json!({"code": r#"return {
            world: C.scene.world === null ? null : C.scene.world.name,
            view_layers: C.scene.view_layers.length,
            markers: C.scene.timeline_markers.length,
            frame_start: C.scene.frame_start,
            frame_end: C.scene.frame_end,
            frame_current: C.scene.frame_current,
            fps_base: C.scene.render.fps_base,
            film_transparent: C.scene.render.film_transparent,
            resolution_percentage: C.scene.render.resolution_percentage,
            cycles_samples: C.scene.cycles.samples,
            view_transform: C.scene.view_settings.view_transform,
            unit_scale: C.scene.unit_settings.scale_length,
            objects: D.objects.length,
            actions: D.actions.length,
            materials: D.materials.length,
            worlds: D.worlds.length,
            images: D.images.length,
            node_groups: D.node_groups.length,
            scenes: D.scenes.length,
            collections: D.collections.length,
        };"#}),
    )["result"]
        .clone();
    json!({
        "digest": digest,
        "inspect": inspect,
        "reads": reads,
    })
}

#[test]
fn session_reset_leaves_nothing_of_an_opened_file() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let fresh = reset_state(&mut s);

        // A file with a world, an action, a marker, an extra view layer and custom
        // render/frame/unit settings.
        s.ok(
            "script.run",
            json!({"code": r#"const cam = D.objects.new('Cam', D.cameras.new('Cam'));
            C.scene.collection.objects.link(cam);
            const me = D.meshes.new('Box');
            me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
            C.scene.collection.objects.link(D.objects.new('Box', me));
            C.scene.world = D.worlds.new('Sky');
            C.scene.timeline_markers.new('shot', {frame: 12}).camera = cam;
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.samples = 7;
            C.scene.render.resolution_x = 300;
            C.scene.render.resolution_y = 200;
            C.scene.render.film_transparent = true;
            C.scene.view_settings.view_transform = 'Standard';
            C.scene.frame_start = 5;
            C.scene.frame_end = 42;
            C.scene.frame_current = 9;
            C.scene.render.resolution_percentage = 50;
            C.scene.unit_settings.scale_length = 0.01;
            C.scene.view_layers.new('Extra');
            return D.objects.length;"#}),
        );
        // An action, written through the bpy binding, so session.reset must clear it too.
        s.ok(
            "script.run",
            key_two("Box", "location", 0, [(3.0, 1.0), (13.0, 2.0)]),
        );

        let dir = std::env::temp_dir().join(format!("ba_r2_pilot_reset_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("fixture.blend").to_string_lossy().into_owned();
        s.ok("session.save", json!({"path": file}));

        s.ok("session.reset", json!({}));
        s.ok("session.open", json!({"path": file}));
        let reopened = s.ok(
            "script.run",
            json!({"code": "return {world: C.scene.world.name, layers: C.scene.view_layers.length, actions: D.actions.length};"}),
        )["result"]
            .clone();
        assert_eq!(reopened["world"], json!("Sky"), "{reopened}");
        assert_eq!(reopened["layers"], json!(2), "{reopened}");
        assert_eq!(reopened["actions"], json!(1), "{reopened}");

        s.ok("session.reset", json!({}));
        let after = reset_state(&mut s);
        for key in ["digest", "inspect", "reads"] {
            assert_eq!(
                after[key], fresh[key],
                "{key} after reset differs from a fresh reset"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}
