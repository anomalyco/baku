//! P-OB-11..12: native map bakes, cache clearing, resident GPU stacks and GPU physics
//! playback on the native scene engine.
//! Registered in ba-commands as well as the isolated Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "test-hooks"))]
#[test]
fn native_bake_and_physics_properties() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-commands",
                "--features",
                "script",
                "--test",
                "pbt_oblit_pr5c"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "test-hooks")]
mod native {
    use ba_commands::native_physics_bake_ops::{
        Kind, NativeEngine,
        bake::test_support,
        fluid::synthetic,
        gpu_hook::{self, DEFAULT_BUDGET},
        testing::{self, Session},
    };
    use ba_eval_gpu::Modifier;
    use ba_fluid_gpu::sequence::Layer;
    use serde_json::{Value, json};

    const TRIALS: usize = 1024;

    type Outcome = Result<(), String>;

    /// Run `test` for every trial on two lanes, each trial with its own seed.
    fn cases(test: impl Fn(usize, u32) -> Outcome + Sync) {
        std::thread::scope(|scope| {
            for lane in 0..2 {
                let f = &test;
                scope.spawn(move || {
                    for i in (lane..TRIALS).step_by(2) {
                        let mut r = (i as u32).wrapping_add(0x5c0b_11e5);
                        r ^= r << 13;
                        r ^= r >> 17;
                        r ^= r << 5;
                        f(i, r).unwrap_or_else(|err| panic!("case {i}, seed {r}: {err}"));
                    }
                });
            }
        });
    }

    /// The next value of the trial's generator, in 0..1.
    fn unit(r: &mut u32) -> f32 {
        *r ^= *r << 13;
        *r ^= *r >> 17;
        *r ^= *r << 5;
        (*r >> 8) as f32 / (1u32 << 24) as f32
    }

    fn between(r: &mut u32, low: f32, high: f32) -> f32 {
        low + (high - low) * unit(r)
    }

    fn pick<T: Copy>(r: &mut u32, items: &[T]) -> T {
        items[((unit(r) * items.len() as f32) as usize).min(items.len() - 1)]
    }

    fn check(condition: bool, what: impl FnOnce() -> String) -> Outcome {
        if condition { Ok(()) } else { Err(what()) }
    }

    fn text<E: std::fmt::Debug>(error: E) -> String {
        format!("{error:?}")
    }

    fn positions(engine: &NativeEngine, object: &str) -> Result<Vec<[f32; 3]>, String> {
        Ok(engine.evaluated_mesh_named(object).map_err(text)?.positions)
    }

    fn bounds(points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
        let mut low = [f32::MAX; 3];
        let mut high = [f32::MIN; 3];
        for point in points {
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        (low, high)
    }

    /// World translation of `object` at `frame`; the scene is left on the frame it was on.
    fn location(engine: &mut NativeEngine, object: &str, frame: i64) -> Result<[f64; 3], String> {
        let home = engine.frame();
        engine.frame_set(frame as i32).map_err(text)?;
        let handle = engine.find(Kind::Object, object).map_err(text)?;
        let matrix = engine.get_json(handle, "matrix_world").map_err(text)?;
        engine.frame_set(home).map_err(text)?;
        let at = |index: usize| matrix[index].as_f64().unwrap_or(f64::NAN);
        Ok([at(12), at(13), at(14)])
    }

    /// A resident stack moves the evaluated mesh by exactly what it says, on every
    /// evaluation, and leaves nothing behind when it is removed.
    fn resident_stack(i: usize, r: &mut u32) -> Outcome {
        if !testing::gpu() {
            return Ok(());
        }
        let mut session = Session::new(testing::factory());
        let cube = session.engine.find(Kind::Object, "Cube").map_err(text)?;
        let place = [
            between(r, -4., 4.),
            between(r, -4., 4.),
            between(r, -4., 4.),
        ];
        session
            .engine
            .set_vec(cube, "location", &place)
            .map_err(text)?;
        let rest = positions(&session.engine, "Cube")?;
        let mut axis = [
            between(r, -1., 1.),
            between(r, -1., 1.),
            between(r, -1., 1.),
        ];
        if i.is_multiple_of(3) {
            axis = [0.; 3];
            axis[i / 3 % 3] = if i.is_multiple_of(2) { 1. } else { -1. };
        }
        let length = axis.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
        let axis = axis.map(|v| v / length);
        let distance = between(r, -0.5, 0.5);
        let stack = gpu_hook::fixed(vec![Modifier::Displace {
            axis: Some(axis),
            distance,
        }]);
        session
            .hooks
            .install(&mut session.engine, "Cube", stack.clone(), DEFAULT_BUDGET)
            .map_err(text)?;
        let moved = positions(&session.engine, "Cube")?;
        check(moved.len() == rest.len(), || "vertex count changed".into())?;
        for (after, before) in moved.iter().zip(&rest) {
            for k in 0..3 {
                let expected = before[k] + axis[k] * distance;
                check((after[k] - expected).abs() < 1e-5, || {
                    format!("vertex {after:?} is not {before:?} + {distance} * {axis:?}")
                })?;
            }
        }
        // The stack works in object space: the object stays where it was placed.
        let placed = session
            .engine
            .evaluated_mesh_named("Cube")
            .map_err(text)?
            .transform;
        check(
            (0..3).all(|k| (placed[4 * k + 3] - place[k]).abs() < 1e-5),
            || format!("the cube sits at {placed:?}, not at {place:?}"),
        )?;
        // Another evaluation runs the stack again and publishes the same bytes.
        session
            .engine
            .frame_set(2 + (i % 200) as i32)
            .map_err(text)?;
        check(positions(&session.engine, "Cube")? == moved, || {
            "a second evaluation differs".into()
        })?;
        let trial = gpu_hook::evaluate_once(
            &session.engine,
            "Cube",
            gpu_hook::fixed(vec![Modifier::Displace {
                axis: Some([0., 0., 1.]),
                distance: 1.,
            }]),
            DEFAULT_BUDGET,
        )
        .map_err(text)?;
        check(
            (bounds(&trial.positions).1[2] - bounds(&moved).1[2] - 1.).abs() < 1e-5,
            || "a one-off evaluation did not stack on the resident one".into(),
        )?;
        check(positions(&session.engine, "Cube")? == moved, || {
            "a one-off evaluation was published".into()
        })?;
        check(
            session
                .hooks
                .uninstall(&mut session.engine, "Cube")
                .map_err(text)?,
            || "the stack was not installed".into(),
        )?;
        check(positions(&session.engine, "Cube")? == rest, || {
            "removing the stack did not restore the mesh".into()
        })
    }

    /// `bake.clear` frees exactly the caches the request selects: baked state, frame files
    /// and nothing else, and a second call finds nothing left to free.
    fn clear_caches(i: usize, r: &mut u32) -> Outcome {
        let (fixture, owner, kind, other_kind, pt_type) = if i.is_multiple_of(2) {
            ("cloth", "Sheet", "CLOTH", "SOFT_BODY", 2)
        } else {
            ("soft", "Blob", "SOFT_BODY", "CLOTH", 0)
        };
        let dir = tempfile::tempdir().map_err(text)?;
        let mut session = Session::rooted(testing::saved_fixture(fixture, dir.path()), dir.path());
        let start = 1 + (unit(r) * 5.) as i64;
        let end = start + (unit(r) * 6.) as i64;
        test_support::mark_baked(&mut session.engine, &session.hooks, owner, start, end)
            .map_err(text)?;
        let names = test_support::cache_file_names(&session.engine, owner).map_err(text)?;
        check(!names.is_empty(), || {
            "a disk cache has no frame files".into()
        })?;
        let folder = names[0].parent().unwrap().to_owned();
        std::fs::create_dir_all(&folder).map_err(text)?;
        // Some frames exist on disk, some were never written.
        let written: Vec<_> = names.iter().filter(|_| unit(r) < 0.7).cloned().collect();
        for file in &written {
            std::fs::write(file, b"BPHYSICS").map_err(text)?;
        }
        let foreign = folder.join("unrelated.bphys");
        std::fs::write(&foreign, b"keep").map_err(text)?;
        let baked = session.engine.exact_save().to_vec();

        let selecting = match i / 2 % 4 {
            0 => json!({"all": true}),
            1 => json!({"objects": [owner]}),
            2 => json!({"objects": [owner], "kind": kind}),
            _ => {
                let miss = json!({"kind": other_kind});
                let result = session.run("bake.clear", miss.clone()).map_err(text)?;
                testing::assert_contract("bake.clear", &miss, &result);
                check(
                    result["cleared_count"] == 0
                        && result["remaining_baked_point_caches"] == 1
                        && session.engine.exact_save() == baked
                        && written.iter().all(|file| file.is_file()),
                    || format!("a request for another family freed something: {result}"),
                )?;
                json!({"kind": kind})
            }
        };
        let result = session.run("bake.clear", selecting.clone()).map_err(text)?;
        testing::assert_contract("bake.clear", &selecting, &result);
        check(
            result["cleared_count"] == 1
                && result["error_count"] == 0
                && result["remaining_baked_point_caches"] == 0,
            || format!("unexpected counts: {result}"),
        )?;
        let row = result["caches"]
            .as_array()
            .and_then(|rows| rows.iter().find(|row| row["object"] == owner))
            .ok_or("the cache has no row")?;
        check(row["type"] == pt_type && row["cleared"] == true, || {
            format!("unexpected row {row}")
        })?;
        let states = test_support::baked_caches(&session.engine, owner).map_err(text)?;
        check(states == [(pt_type, false)], || {
            format!("still baked: {states:?}")
        })?;
        check(written.iter().all(|file| !file.exists()), || {
            "a frame file survived".into()
        })?;
        check(foreign.is_file(), || "an unrelated file was deleted".into())?;
        let cleared = session.engine.exact_save().to_vec();
        check(cleared.len() == baked.len(), || {
            "the document changed size".into()
        })?;
        let reopened = NativeEngine::from_bytes(&cleared).map_err(text)?;
        check(
            positions(&reopened, owner)?.len() == positions(&session.engine, owner)?.len(),
            || "the cleared document does not evaluate".into(),
        )?;
        let again = session.run("bake.clear", selecting).map_err(text)?;
        check(
            again["cleared_count"] == 0 && session.engine.exact_save() == cleared,
            || format!("a second clear changed something: {again}"),
        )
    }

    /// The mesh object `name`: one quad of half-width `half` whose height is
    /// `z + slope * y`, carrying the unit UV square when `uvs`.
    fn quad(
        engine: &mut NativeEngine,
        name: &str,
        half: f32,
        z: f32,
        slope: f32,
        uvs: bool,
    ) -> Outcome {
        let (low, high) = (z - slope * half, z + slope * half);
        let corners = [
            -half, -half, low, half, -half, low, half, half, high, -half, half, high,
        ];
        engine
            .mesh_upload(name, &corners, &[0, 1, 2, 3], &[4], true)
            .map_err(text)?;
        let object = engine.find(Kind::Object, name).map_err(text)?;
        let mut geometry = engine.mesh_geometry(object).map_err(text)?;
        geometry.uvs = if uvs {
            vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        } else {
            Vec::new()
        };
        engine.mesh_replace(object, &geometry).map_err(text)
    }

    /// `bake.maps` writes one file per requested map in request order, every texel holds the
    /// analytic value for a flat low mesh baked against itself or against a sloped high mesh
    /// in another object space, a second bake gives the same bytes, and a refused bake leaves
    /// neither files nor edits.
    fn map_bake(i: usize, r: &mut u32) -> Outcome {
        if !testing::gpu() {
            return Ok(());
        }
        let root = tempfile::tempdir().map_err(text)?;
        let mut engine = testing::factory();
        let half = between(r, 0.5, 3.);
        quad(&mut engine, "Low", half, 0., 0., true)?;
        let place = [
            between(r, -5., 5.),
            between(r, -5., 5.),
            between(r, -5., 5.),
        ];
        let size = between(r, 0.5, 2.);
        for (path, value) in [("location", place), ("scale", [size; 3])] {
            let low = engine.find(Kind::Object, "Low").map_err(text)?;
            engine.set_vec(low, path, &value).map_err(text)?;
        }
        // In low object space the high surface is z = lift + slope * y. It is authored in an
        // object space `ratio` times as coarse, so the bake has to carry it across.
        let with_high = i % 2 == 1;
        let lift = between(r, 0.02, 0.04);
        let slope = between(r, 0.01, 0.03) / half;
        if with_high {
            let ratio = between(r, 0.5, 2.);
            quad(
                &mut engine,
                "High",
                1.5 * half / ratio,
                lift / ratio,
                slope,
                false,
            )?;
            for (path, value) in [("location", place), ("scale", [size * ratio; 3])] {
                let high = engine.find(Kind::Object, "High").map_err(text)?;
                engine.set_vec(high, path, &value).map_err(text)?;
            }
        }
        let mut session = Session::rooted(engine, root.path());
        let resolution = 8 + (unit(r) * 17.) as u64;
        // Maps whose value on these surfaces is known in closed form.
        let all: &[&str] = if with_high {
            &[
                "normal",
                "object_normal",
                "height",
                "material_id",
                "vertex_color",
            ]
        } else {
            &[
                "normal",
                "object_normal",
                "ao",
                "bent_normal",
                "curvature",
                "thickness",
                "height",
                "material_id",
                "vertex_color",
            ]
        };
        let first = (unit(r) * all.len() as f32) as usize % all.len();
        let count = 1 + (unit(r) * 3.) as usize;
        let maps: Vec<&str> = (0..count).map(|k| all[(first + k) % all.len()]).collect();
        let directx = i % 4 >= 2;
        let mut params = json!({
            "low": "Low",
            "directory": "first",
            "resolution": resolution,
            "maps": maps,
            "margin_px": (unit(r) * 4.) as u64,
            "aa": pick(r, &[1, 2, 4]),
            "directx": directx,
        });
        if with_high {
            params["high"] = json!("High");
        }
        let document = session.engine.exact_save().to_vec();
        let result = session.run("bake.maps", params.clone()).map_err(text)?;
        testing::assert_contract("bake.maps", &params, &result);
        check(session.engine.exact_save() == document, || {
            "an unpacked bake edited the document".into()
        })?;
        let paths: Vec<&str> = result["paths"]
            .as_array()
            .map(|rows| rows.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        check(paths.len() == maps.len(), || {
            format!("paths {paths:?} for {maps:?}")
        })?;
        let covered = result["metrics"]["covered"].as_u64().unwrap_or(u64::MAX);
        check(covered == resolution * resolution, || {
            format!("{covered} texels covered of a full {resolution}² chart")
        })?;
        // The high surface's normal in low object space; +Z when the low mesh bakes itself.
        let length = (1. + slope * slope).sqrt();
        let normal = if with_high {
            [0., -slope / length, 1. / length]
        } else {
            [0., 0., 1.]
        };
        let byte = |value: f32| (value.clamp(0., 1.) * 255.).round() as i32;
        let mut bytes = Vec::new();
        for (path, map) in paths.iter().zip(&maps) {
            check(
                path.replace('\\', "/")
                    .ends_with(&format!("first/{map}.png")),
                || format!("{path} is not first/{map}.png"),
            )?;
            let image = image::open(path).map_err(text)?.to_rgb8();
            check(
                u64::from(image.width()) == resolution && u64::from(image.height()) == resolution,
                || format!("{map} is {}x{}", image.width(), image.height()),
            )?;
            for (x, row, pixel) in image.enumerate_pixels() {
                // Row 0 is the top of the chart, v = 1, the low mesh's +Y edge.
                let v = 1. - (row as f32 + 0.5) / resolution as f32;
                let y = (2. * v - 1.) * half;
                let (expected, tolerance) = match *map {
                    // Tangent space is +X, +Y, +Z here; DirectX stores the green axis flipped.
                    "normal" => {
                        let green = if directx { -normal[1] } else { normal[1] };
                        (
                            [128, byte(0.5 + 0.5 * green), byte(0.5 + 0.5 * normal[2])],
                            2,
                        )
                    }
                    "object_normal" => (
                        [
                            128,
                            byte(0.5 + 0.5 * normal[1]),
                            byte(0.5 + 0.5 * normal[2]),
                        ],
                        2,
                    ),
                    // The mean of a finite set of open directions only leans towards +Z.
                    "bent_normal" => ([128, 128, 255], 8),
                    "ao" => ([255; 3], 1),
                    "curvature" => ([128; 3], 1),
                    // Signed distance to the high surface over the 0.1 ray reach.
                    "height" => {
                        let height = if with_high { lift + slope * y } else { 0. };
                        ([byte(0.5 + 0.5 * height / 0.1); 3], 3)
                    }
                    "vertex_color" => ([255; 3], 1),
                    "thickness" | "material_id" => ([0; 3], 1),
                    _ => return Err(format!("unexpected map {map}")),
                };
                check(
                    (0..3).all(|k| (i32::from(pixel.0[k]) - expected[k]).abs() <= tolerance),
                    || {
                        format!(
                            "{map} holds {:?} at ({x}, {row}), expected {expected:?}",
                            pixel.0
                        )
                    },
                )?;
            }
            bytes.push(std::fs::read(path).map_err(text)?);
        }
        params["directory"] = json!("second");
        let again = session.run("bake.maps", params.clone()).map_err(text)?;
        for (path, first) in again["paths"].as_array().into_iter().flatten().zip(&bytes) {
            let second = std::fs::read(path.as_str().unwrap_or_default()).map_err(text)?;
            check(&second == first, || {
                format!("{path} differs on a second bake")
            })?;
        }
        // No UV map on the low mesh: the bake is refused before anything is written.
        quad(&mut session.engine, "Bare", 1., 0., 0., false)?;
        let before = session.engine.exact_save().to_vec();
        params["low"] = json!("Bare");
        params["directory"] = json!("third");
        params.as_object_mut().map(|map| map.remove("high"));
        let refused = session.run("bake.maps", params);
        check(refused.is_err(), || {
            "a low mesh without UVs was baked".into()
        })?;
        check(
            !root.path().join("third").exists() && session.engine.exact_save() == before,
            || "a refused bake left something behind".into(),
        )
    }

    #[test]
    fn p_ob_11_map_bakes_cache_clearing_and_resident_stacks() {
        cases(|i, mut r| {
            map_bake(i, &mut r)?;
            resident_stack(i, &mut r)?;
            clear_caches(i, &mut r)
        });
    }

    /// A rigid solve keys exactly the ACTIVE bodies the request selects; the keys start at
    /// the authored pose, fall under gravity and play back identically after a reload.
    fn rigid_playback(i: usize, r: &mut u32) -> Outcome {
        if !testing::gpu() {
            return Ok(());
        }
        let mut session = Session::new(testing::fixture("rigid"));
        let box_a = session.engine.find(Kind::Object, "BoxA").map_err(text)?;
        let place = [
            between(r, -0.4, 0.4),
            between(r, -0.4, 0.4),
            between(r, 1.6, 2.6),
        ];
        session
            .engine
            .set_vec(box_a, "location", &place)
            .map_err(text)?;
        let filter: &[&str] = pick(
            r,
            &[
                &[][..],
                &["BoxA"],
                &["Ball"],
                &["BoxA", "Ball"],
                &["BoxB", "Floor"],
            ],
        );
        let expected: Vec<&str> = ["BoxA", "BoxB", "Ball"]
            .into_iter()
            .filter(|name| filter.is_empty() || filter.contains(name))
            .collect();
        let frame_start = 1 + (unit(r) * 3.) as i64;
        let step = 1 + (unit(r) * 2.) as i64;
        let samples = 2 + (unit(r) * 3.) as i64;
        let frame_end = frame_start + (samples - 1) * step + (unit(r) * step as f32) as i64;
        let preset = pick(r, &["preview", "balanced", "quality"]);
        let mut params = json!({
            "frame_start": frame_start,
            "frame_end": frame_end,
            "frame_step": step,
            "rigid_preset": preset,
        });
        if !filter.is_empty() {
            params["objects"] = json!(filter);
        }
        let mut authored = Vec::new();
        for name in &expected {
            authored.push(location(&mut session.engine, name, frame_start)?);
        }
        let before = session.engine.exact_save().to_vec();
        let result = session.run("rigid.solve", params.clone()).map_err(text)?;
        testing::assert_contract("rigid.solve", &params, &result);
        let keyed: Vec<&str> = result["keyed"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .filter_map(|row| row["object"].as_str())
                    .collect()
            })
            .unwrap_or_default();
        check(keyed == expected, || {
            format!("keyed {keyed:?}, expected {expected:?}")
        })?;
        check(
            result["keyed_frames"] == samples
                && result["total_frames"] == samples
                && result["rigid_preset"] == preset
                && result["solver"] == "GPU",
            || format!("unexpected result {result}"),
        )?;
        let channels: u64 = result["keyed"]
            .as_array()
            .map(|rows| rows.iter().filter_map(|row| row["channels"].as_u64()).sum())
            .unwrap_or(0);
        check(result["keys_inserted"] == channels * samples as u64, || {
            format!("keys_inserted does not match the channels: {result}")
        })?;
        check(session.engine.exact_save() != before, || {
            "nothing was written".into()
        })?;

        // Unselected bodies stay in the world; keyed ones have left it.
        let world: Vec<String> = result["baked"][0]["objects"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        check(world.len() == 5, || format!("world owners {world:?}"))?;
        let again = session
            .run("rigid.solve", json!({"frame_start": 1, "frame_end": 2}))
            .map(|second| second["baked"][0]["objects"].as_array().map_or(0, Vec::len));
        match again {
            Ok(left) => check(left == 5 - expected.len(), || {
                format!("{left} bodies left after keying {expected:?}")
            })?,
            Err(error) => check(expected.len() == 3, || {
                format!("a second solve failed with bodies left: {error:?}")
            })?,
        }

        let fps = 24.0;
        let reopened_bytes = session.engine.exact_save().to_vec();
        let mut reopened = NativeEngine::from_bytes(&reopened_bytes).map_err(text)?;
        for (name, authored) in expected.iter().zip(&authored) {
            let first = location(&mut session.engine, name, frame_start)?;
            for k in 0..3 {
                check((first[k] - authored[k]).abs() < 1e-4, || {
                    format!("{name} starts at {first:?}, authored {authored:?}")
                })?;
            }
            let mut previous = first[2];
            for sample in 1..samples {
                let frame = frame_start + sample * step;
                let at = location(&mut session.engine, name, frame)?;
                check(at.iter().all(|v| v.is_finite()), || {
                    format!("{name} is not finite")
                })?;
                check(at[2] <= previous + 1e-6, || {
                    format!("{name} rises from {previous} to {} at frame {frame}", at[2])
                })?;
                previous = at[2];
                let time = (frame - frame_start) as f64 / fps;
                let free_fall = 0.5 * 9.81 * time * time;
                let dropped = first[2] - at[2];
                check(
                    dropped > 0.75 * free_fall && dropped < 1.6 * free_fall,
                    || format!("{name} dropped {dropped} in {time}s, free fall is {free_fall}"),
                )?;
                check(location(&mut reopened, name, frame)? == at, || {
                    format!("{name} plays back differently after a reload")
                })?;
            }
        }
        if i.is_multiple_of(16) {
            let mut twin = Session::new(testing::fixture("rigid"));
            let box_a = twin.engine.find(Kind::Object, "BoxA").map_err(text)?;
            twin.engine
                .set_vec(box_a, "location", &place)
                .map_err(text)?;
            twin.run("rigid.solve", params).map_err(text)?;
            twin.run("rigid.solve", json!({"frame_start": 1, "frame_end": 2}))
                .ok();
            check(twin.engine.exact_save() == reopened_bytes, || {
                "the same request solved to a different document".into()
            })?;
        }
        Ok(())
    }

    const CLOTH_PRESETS: [&str; 7] = [
        "cotton_twill",
        "denim",
        "wool_coat",
        "silk",
        "leather",
        "jersey",
        "linen",
    ];
    const SOFT_PRESETS: [&str; 6] = [
        "flesh",
        "muscle",
        "cushion_foam",
        "silicone_rubber",
        "jelly",
        "firm_rubber",
    ];

    /// A cloth or soft-body solve writes a point cache that the engine plays back: the first
    /// frame is the authored shape, pinned cloth stays put, nothing sinks through the floor,
    /// a document saved and opened again plays the same frames, and `bake.clear` returns the
    /// object to its rest shape.
    fn deformable_playback(i: usize, r: &mut u32, cloth: bool) -> Outcome {
        if !testing::gpu() {
            return Ok(());
        }
        let (fixture, owner, command, kind, preset) = if cloth {
            (
                "cloth",
                "Sheet",
                "cloth.solve",
                "CLOTH",
                pick(r, &CLOTH_PRESETS),
            )
        } else {
            (
                "soft",
                "Blob",
                "softbody.solve",
                "SOFT_BODY",
                pick(r, &SOFT_PRESETS),
            )
        };
        let dir = tempfile::tempdir().map_err(text)?;
        let mut session = Session::rooted(testing::saved_fixture(fixture, dir.path()), dir.path());
        let rest = positions(&session.engine, owner)?;
        let frame_start = 1 + (unit(r) * 3.) as i64;
        let frames = 2 + (unit(r) * 3.) as i64;
        let frame_end = frame_start + frames - 1;
        let params = if i.is_multiple_of(2) {
            json!({"objects": [owner], "frame_start": frame_start, "frames": frames, "preset": preset})
        } else {
            json!({"frame_start": frame_start, "frame_end": frame_end, "preset": preset})
        };
        let result = session.run(command, params.clone()).map_err(text)?;
        testing::assert_contract(command, &params, &result);
        check(
            result["count"] == 1
                && result["baked"][0]["object"] == owner
                && result["baked"][0]["kind"] == kind
                && result["baked"][0]["frame_count"] == frames
                && result["frame_start"] == frame_start
                && result["frame_end"] == frame_end
                && result["solver_used"] == "GPU",
            || format!("unexpected result {result}"),
        )?;
        check(
            test_support::baked_caches(&session.engine, owner).map_err(text)?
                == [(if cloth { 2 } else { 0 }, true)],
            || "the cache is not marked baked".into(),
        )?;
        let files: Vec<_> = test_support::cache_file_names(&session.engine, owner)
            .map_err(text)?
            .into_iter()
            .filter(|file| file.is_file())
            .collect();
        check(files.len() == frames as usize, || {
            format!("{} frame files for {frames} frames", files.len())
        })?;

        let saved = dir.path().join(format!("{fixture}.blend"));
        session.engine.save(&saved).map_err(text)?;
        let mut reopened = NativeEngine::open(&saved).map_err(text)?;
        let mut played = Vec::new();
        for frame in frame_start..=frame_end {
            session.engine.frame_set(frame as i32).map_err(text)?;
            let at = positions(&session.engine, owner)?;
            check(
                at.len() == rest.len() && at.iter().flatten().all(|v| v.is_finite()),
                || format!("frame {frame} is not a finite copy of the mesh"),
            )?;
            reopened.frame_set(frame as i32).map_err(text)?;
            check(positions(&reopened, owner)? == at, || {
                format!("frame {frame} plays back differently from the saved document")
            })?;
            played.push(at);
        }
        for (first, authored) in played[0].iter().zip(&rest) {
            check(
                (0..3).all(|k| (first[k] - authored[k]).abs() < 1e-4),
                || format!("the first frame {first:?} is not the authored {authored:?}"),
            )?;
        }
        let last = &played[played.len() - 1];
        check(last != &rest, || "the last frame did not move".into())?;
        if cloth {
            // The sheet's top row (local y = 1) is pinned.
            for frame in &played {
                for (at, authored) in frame.iter().zip(&rest) {
                    if authored[1] > 0.99 {
                        check((0..3).all(|k| (at[k] - authored[k]).abs() < 1e-3), || {
                            format!("a pinned vertex moved from {authored:?} to {at:?}")
                        })?;
                    }
                }
            }
        } else {
            // The blob's object origin is 1.2 above the floor's top face.
            for frame in &played {
                check(frame.iter().all(|at| at[2] > -1.2 - 0.05), || {
                    "the blob sank through the floor".into()
                })?;
            }
            let mean =
                |frame: &[[f32; 3]]| frame.iter().map(|at| at[2]).sum::<f32>() / frame.len() as f32;
            check(mean(last) < mean(&rest), || "the blob did not fall".into())?;
        }

        let cleared = session
            .run("bake.clear", json!({"objects": [owner]}))
            .map_err(text)?;
        check(
            cleared["cleared_count"] == 1 && cleared["error_count"] == 0,
            || format!("clear failed: {cleared}"),
        )?;
        check(files.iter().all(|file| !file.exists()), || {
            "a frame file survived".into()
        })?;
        session.engine.frame_set(frame_end as i32).map_err(text)?;
        check(positions(&session.engine, owner)? == rest, || {
            "a cleared cache still plays back".into()
        })
    }

    /// Run a check that reports by panicking, as an outcome that names the trial.
    fn holds(what: &str, check: impl FnOnce()) -> Outcome {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(check))
            .map_err(|_| format!("{what} (details above)"))
    }

    /// A fluid sequence on disk comes back through the engine bit for bit: any frame of any
    /// layer seeks into one mesh, an import keys one object per sample, and a frame outside
    /// the take is refused without touching the document.
    fn fluid_cache_round_trip(i: usize, r: &mut u32) -> Outcome {
        let root = tempfile::tempdir().map_err(text)?;
        std::fs::create_dir_all(root.path().join("take")).map_err(text)?;
        let take = synthetic::write(&root.path().join("take"), u64::from(*r) << 16 | i as u64);
        let mut session = Session::rooted(testing::factory(), root.path());
        let span = take.frame_end - take.frame_start + 1;
        for layer in [Layer::Liquid, Layer::Spray] {
            let object = format!("Seek.{}", layer.name());
            // Two seeks into one object: the second replaces whatever the first left, and
            // an empty sample leaves an empty mesh.
            for _ in 0..2 {
                let frame = take.frame_start + ((unit(r) * span as f32) as u32).min(span - 1);
                let expected = take
                    .sample(layer, frame)
                    .ok_or("the take has no such sample")?;
                let params = json!({"sequence_dir": "take", "layer": layer.name(), "frame": frame, "object": object});
                let result = session
                    .run("fluid.load_sequence_frame", params)
                    .map_err(text)?;
                check(
                    result["vertices"] == expected.positions.len()
                        && result["triangles"] == expected.triangles.len()
                        && result["frame"] == frame,
                    || format!("unexpected seek result {result}"),
                )?;
                holds("a sought frame differs from the cache", || {
                    synthetic::assert_geometry(&session.engine, &object, expected)
                })?;
            }
        }
        let before = session.engine.exact_save().to_vec();
        let outside = json!({"sequence_dir": "take", "frame": take.frame_end + 1 + i as u32 % 7, "object": "Seek.liquid"});
        check(
            session.run("fluid.load_sequence_frame", outside).is_err()
                && session.engine.exact_save() == before,
            || "a frame outside the take was loaded or changed the document".into(),
        )?;
        if i.is_multiple_of(16) {
            let params = json!({"sequence_dir": "take", "output_object": "Take"});
            session.run("fluid.import_sequence", params).map_err(text)?;
            holds("an imported take differs from the cache", || {
                synthetic::assert_keyed(&session.engine, "Take", &take);
            })?;
            let reopened = NativeEngine::from_bytes(session.engine.exact_save()).map_err(text)?;
            holds("a reopened import differs from the cache", || {
                synthetic::assert_keyed(&reopened, "Take", &take);
            })?;
        }
        Ok(())
    }

    /// A liquid solve writes a sequence whose last frame is the mesh it uploads, and the
    /// cache it wrote imports back as the same take.
    fn fluid_solve(r: &mut u32) -> Outcome {
        if !testing::gpu() {
            return Ok(());
        }
        let root = tempfile::tempdir().map_err(text)?;
        let mut session = Session::rooted(testing::factory(), root.path());
        let frames = 2 + (unit(r) * 2.) as u32;
        let params = json!({
            "kind": "FLUID", "solver": "GPU", "frame_start": 1, "frame_end": frames,
            "gpu_fluid": {
                "preset": "water", "resolution": [40, 40, 40], "fps": 60,
                "domain_min": [-0.5, -0.5, 0.0], "domain_max": [0.5, 0.5, 1.0],
                "max_particles": 20000,
                "emitters": [{
                    "shape": {"type": "sphere", "center": [between(r, -0.1, 0.1), 0, 0.7], "radius": between(r, 0.08, 0.12)},
                    "initial_velocity": [0, 0, -3], "start_frame": 1,
                }],
                "sequence_dir": "take", "playback": "last", "output_object": "Splash",
            },
        });
        let result = session.run("bake.physics", params.clone()).map_err(text)?;
        testing::assert_contract("bake.physics", &params, &result);
        let take = synthetic::read(&root.path().join("take"));
        check(take.liquid.len() == frames as usize, || {
            format!("{} liquid samples for {frames} frames", take.liquid.len())
        })?;
        let last = take.liquid.last().ok_or("an empty take")?;
        check(
            !last.positions.is_empty() && last.positions.iter().flatten().all(|v| v.is_finite()),
            || "the last frame has no finite surface".into(),
        )?;
        // The drop stays inside the domain it was solved in.
        let (low, high) = bounds(&last.positions);
        check(
            low[0] >= -0.5
                && low[1] >= -0.5
                && low[2] >= 0.
                && high[0] <= 0.5
                && high[1] <= 0.5
                && high[2] <= 1.,
            || format!("the surface {low:?}..{high:?} left the domain"),
        )?;
        holds("the uploaded mesh is not the last cached frame", || {
            synthetic::assert_geometry(&session.engine, "Splash", last)
        })?;
        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Copy"}),
            )
            .map_err(text)?;
        holds("the imported solve differs from its cache", || {
            synthetic::assert_keyed(&session.engine, "Copy", &take);
        })
    }

    #[test]
    fn p_ob_12_physics_solves_play_back_and_caches_round_trip() {
        cases(|i, mut r| {
            fluid_cache_round_trip(i, &mut r)?;
            if i.is_multiple_of(128) {
                fluid_solve(&mut r)?;
            }
            match i % 3 {
                0 => rigid_playback(i, &mut r),
                1 => deformable_playback(i, &mut r, true),
                _ => deformable_playback(i, &mut r, false),
            }
        });
    }
}
