//! P-FARM-12: normalized recipe, native PNG admission and six-layer farm input.
use ba_commands::{
    HandlerRegistry, SessionState,
    render_export::{MISSING_DATA, fluids::Bundle},
    render_plan,
};
use ba_farm::{Device, Product, Recipe};
use ba_fluid_gpu::{
    gas_solver::GasVolumeFrame,
    sequence::{Layer, write_test_take},
    vdb_writer::write_vdb_bytes,
};
use ba_protocol::{
    BaConfig, CommandError, ErrorCode,
    farm::{FarmClient, Outcome, RenderLane, RunSpec, WORKER_FILE_BYTES},
};
use serde_json::json;
use std::{cell::Cell, fs, rc::Rc};
use tear_pbt::prelude::*;

fn dimensions(width: u32, height: u32, percentage: u32) {
    let recipe = Recipe {
        product: Product::Sequence,
        device: Device::Cpu,
        width,
        height,
        percentage,
        samples: 1,
    };
    let [x, y] = [width, height].map(|v| u64::from(v) * u64::from(percentage) / 100);
    let valid = [u64::from(width), u64::from(height), x, y]
        .into_iter()
        .all(|v| (1..=65_536).contains(&v))
        && x * y <= 64_000_000;
    assert_eq!(recipe.dimensions(), valid.then_some([x as u32, y as u32]));
    assert_eq!(
        render_plan::recipe(
            recipe.product,
            recipe.device,
            width as i32,
            height as i32,
            percentage as i32,
            1
        ),
        valid.then_some(recipe)
    );
    // Keep skinny cases independent of the area limit. This checks the public
    // recipe gate on e158c88d; extend to the sibling single-side guard once merged.
}

struct Probe(Rc<Cell<Option<&'static str>>>);
impl FarmClient for Probe {
    fn available(&self, _: &str) -> bool {
        true
    }
    fn local_only(&self, _: &str, reason: &'static str) {
        self.0.set(Some(reason));
    }
    fn run(
        &self,
        _: &RunSpec,
        bytes: &[u8],
        _: &mut dyn RenderLane,
    ) -> Result<Outcome, CommandError> {
        assert!(bytes.ends_with(b"BAFLUID1"));
        self.0.set(Some("dispatch"));
        Err(CommandError::new(
            ErrorCode::JobCancelled,
            "stop at dispatch",
        ))
    }
}

const SCENE: &str = r#"
    const s=C.scene; s.render.engine="CYCLES";
    s.render.image_settings.file_format="PNG";
    const camera=D.objects.new("Cam", D.cameras.new("Cam"));
    s.collection.objects.link(camera); s.camera=camera;
    for(const name of ["liquid","spray","wetting","thin_film","shallow_water"]) {
        const ob=D.objects.new(name, D.meshes.new(name));
        s.collection.objects.link(ob);
        ob["baku_fluid_layer"]=name;
        ob["baku_fluid_sequence_dir"]="//take";
    }
    for(let i=0; i<params.volumes; i++) {
        const v=D.volumes.new("Mist"+i);
        s.collection.objects.link(D.objects.new("Smoke"+i,v));
        v.filepath="//take/smoke.vdb";
    }
"#;

fn preflight(depth: &'static str, mode: &'static str, frame: i32, size: u64, kind: u8) {
    let mut raw_engine = ba_commands::NativeEngine::new().unwrap();
    let engine = &mut raw_engine;
    {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let take = root.join("take");
        let scratch = root.join("scratch");
        fs::create_dir(&take).unwrap();
        fs::create_dir(&scratch).unwrap();
        write_test_take(&take).unwrap();
        let vdb = write_vdb_bytes(
            &GasVolumeFrame {
                frame: frame as u32,
                resolution: [8; 3],
                domain_min: [0.; 3],
                voxel_size: 0.1,
                active_bricks: vec![],
                total_density: 0.,
                max_temp_k: 300.,
                step_ms: 0.,
            },
            false,
        )
        .unwrap();
        fs::write(take.join("smoke.vdb"), &vdb).unwrap();
        let handlers = HandlerRegistry::new();
        let specs = ba_spec::SpecRegistry::load_all();
        let mut state = SessionState::in_dir(
            "tear-farm",
            ba_supervisor::OwnedDir::create(&root.join("actor")).unwrap(),
        );
        let mut cfg = BaConfig {
            farm: true,
            ..Default::default()
        };
        engine.file_reset(128, 128, 1, 24).unwrap();
        let volumes = if kind == 7 { 6 } else { 1 };
        handlers
            .dispatch(
                "script.run",
                &json!({"code":SCENE,"params":{"volumes":volumes}}),
                engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        engine
            .file_save(root.join("scene.blend"), false, false)
            .unwrap();
        let frames = [frame, 5 - frame];
        let outgoing = Bundle::capture(engine, &scratch, &frames, true)
            .unwrap()
            .unwrap();
        assert!(outgoing.external() && outgoing.bytes.ends_with(b"BAFLUID1"));
        let bundle = Bundle::parse(outgoing.bytes).unwrap();
        assert!(bundle.blend().starts_with(b"BLENDER"));

        // Exercise the actual sequence planner. Make local fallback stop at
        // missing playback data, before Cycles, for unsupported PNG profiles.
        // The farm now verifies both native PNG depths. Keep the oracle
        // independent of the production predicate, including BW refusal.
        let supported = matches!(depth, "8" | "16") && matches!(mode, "RGB" | "RGBA");
        let sidecar = take.join("spray_0001.scalars");
        let saved = fs::read(&sidecar).unwrap();
        if !supported {
            fs::remove_file(&sidecar).unwrap();
        }
        engine
            .rna_set_str("scene.render.image_settings.color_depth", depth)
            .unwrap();
        engine
            .rna_set_str("scene.render.image_settings.color_mode", mode)
            .unwrap();
        let observed = Rc::new(Cell::new(None));
        render_plan::install(Some(Box::new(Probe(observed.clone()))));
        let result = handlers.dispatch(
            "render.sequence",
            &json!({"out_dir":root.join("out"),
            "frame_start":1,"frame_end":2,"samples":1,"device":"CPU"}),
            engine,
            &mut state,
            &mut cfg,
            &specs,
        );
        render_plan::install(None);
        assert_eq!(
            observed.get(),
            Some(if supported {
                "dispatch"
            } else {
                "png_settings"
            }),
            "{result:?}"
        );
        assert!(result.is_err());
        fs::write(sidecar, saved).unwrap();

        // Invalid header sentinel: an admissible extent reaches copy and
        // fails on the first 8 bytes. Oversize must fail *before* copy. Six
        // retained volumes sharing one extent fill 1.5 GiB plus the proxy.
        let number = if frame <= 2 { 1 } else { 3 };
        let path = match kind {
            0..=4 => take.join(
                [
                    Layer::Liquid,
                    Layer::Spray,
                    Layer::Wetting,
                    Layer::ThinFilm,
                    Layer::ShallowWater,
                ][kind as usize]
                    .file(number),
            ),
            5 => take.join(format!("spray_{number:04}.scalars")),
            _ => take.join("smoke.vdb"),
        };
        let size = if kind == 7 { WORKER_FILE_BYTES } else { size };
        fs::File::create(path).unwrap().set_len(size).unwrap();
        let result = Bundle::capture(engine, &scratch, &frames, true);
        assert_eq!(
            result.err(),
            Some(if kind == 7 || size > WORKER_FILE_BYTES {
                "fluid_staging_limit"
            } else {
                MISSING_DATA
            })
        );

        fs::remove_dir_all(take).unwrap();
        for f in frames {
            let guard = bundle.bind(engine, f, &scratch).unwrap();
            let values = handlers.dispatch("script.run",&json!({"code":r#"
                const attr=(layer,key)=>D.objects[layer].data.attributes.get(key).data[0].value;
                return [attr("liquid","foam"),attr("spray","kind"),attr("wetting","receiver"),
                    attr("thin_film","thickness"),attr("shallow_water","height"),D.volumes["Mist0"].filepath];
            "#}),engine,&mut state,&mut cfg,&specs).unwrap();
            let row = &values["result"];
            assert_eq!(row[0], if f <= 2 { 0.25 } else { 0.75 });
            assert_eq!(row[1], 1.0);
            assert_eq!(row[2], 0.0);
            assert!(row[3].is_number() && row[4].is_number());
            assert_eq!(fs::read(row[5].as_str().unwrap()).unwrap(), vdb);
            guard.finish(engine).unwrap();
            assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        }
    }
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_12_admission() {
    let cases = r#gen::tuple((
        r#gen::tuple((
            r#gen::u32_range(1..=70_000),
            r#gen::u32_range(1..=70_000),
            r#gen::u32_range(1..=1000),
        )),
        r#gen::constant_from(vec!["8", "16"]),
        r#gen::constant_from(vec!["BW", "RGB", "RGBA"]),
        r#gen::i32_range(1..=4),
        r#gen::u64_range(1..=3 << 30),
        r#gen::u8_range(0..=7),
    ));
    property(cases, |cx, ((w, h, p), depth, mode, frame, size, kind)| {
        dimensions(w, h, p);
        for side in [32_768, 32_769] {
            dimensions(side, 64, 200);
            dimensions(64, side, 200);
        }
        cx.collect(format!("{depth} {mode}"));
        preflight(depth, mode, frame, size, kind);
    })
    .example(((128, 128, 100), "8", "RGBA", 1, 1, 5))
    .example(((64, 65_536, 100), "16", "BW", 3, WORKER_FILE_BYTES + 1, 6))
    .example(((65_536, 1, 1000), "8", "RGB", 2, 3 << 30, 0))
    .example(((1, 1, 1), "16", "RGB", 4, WORKER_FILE_BYTES, 7))
    .seed(0x4641_524d_0012)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-12")
    .title("scaled dimensions, native PNG settings and six-layer fluid staging")
    .check();
}
