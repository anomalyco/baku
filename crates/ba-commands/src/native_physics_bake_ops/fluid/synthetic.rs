//! Synthetic fluid sequences for tests: real cache files with known geometry, written with
//! the solver crate's encoders and no solver.

use ba_core::dom::{Kind, NativeEngine};
use ba_fluid_gpu::GpuWhitewater;
use ba_fluid_gpu::export::{BfluidFrame, write_bfluid_bytes};
use ba_fluid_gpu::mesher::FluidMesh;
use ba_fluid_gpu::sequence::{Layer, Sequence, Surface};
use serde_json::{Value, json};
use std::path::Path;

/// One written sample: what a reader must get back for `frame`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub frame: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Eight triangles per spray droplet, three per liquid triangle.
    pub triangles: Vec<[u32; 3]>,
}

/// A written sequence: a liquid track and a spray track with the same clock.
#[derive(Clone, Debug, Default)]
pub struct Take {
    pub frame_start: u32,
    pub frame_end: u32,
    pub stride: u32,
    pub liquid: Vec<Frame>,
    pub spray: Vec<Frame>,
}

impl Take {
    pub fn track(&self, layer: Layer) -> &[Frame] {
        match layer {
            Layer::Liquid => &self.liquid,
            Layer::Spray => &self.spray,
            _ => &[],
        }
    }

    /// The sample that plays at `frame`: a sample holds until the next one.
    pub fn sample(&self, layer: Layer, frame: u32) -> Option<&Frame> {
        if !(self.frame_start..=self.frame_end).contains(&frame) {
            return None;
        }
        self.track(layer)
            .get(((frame - self.frame_start) / self.stride) as usize)
    }
}

/// SplitMix64: a small deterministic generator, so a seed names one sequence.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: u32) -> u32 {
        (self.next_u64() % u64::from(bound.max(1))) as u32
    }

    /// A float in `0..1`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A jittered sheet with some cells missing: every vertex belongs to a triangle, no
/// triangle is degenerate, and vertex numbers are shuffled. `None` is an empty surface.
fn sheet(rng: &mut Rng) -> Option<Frame> {
    if rng.below(5) == 0 {
        return None;
    }
    let (nx, ny) = (2 + rng.below(5) as usize, 2 + rng.below(5) as usize);
    let mut grid = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        for x in 0..nx {
            let jitter = |rng: &mut Rng| 0.35 * (rng.unit() - 0.5);
            grid.push([
                x as f32 + jitter(rng),
                y as f32 + jitter(rng),
                rng.unit() * 0.5 - 2.0,
            ]);
        }
    }
    let mut cells = Vec::new();
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            if rng.below(5) == 0 {
                continue;
            }
            let (a, b, c, d) = (
                y * nx + x,
                y * nx + x + 1,
                (y + 1) * nx + x + 1,
                (y + 1) * nx + x,
            );
            if rng.below(2) == 0 {
                cells.extend([[a, b, c], [a, c, d]]);
            } else {
                cells.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    if cells.is_empty() {
        cells.push([0, 1, nx]);
    }
    let mut order: Vec<usize> = cells.iter().flatten().copied().collect();
    order.sort_unstable();
    order.dedup();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u32 + 1) as usize);
    }
    let number = |vertex: usize| order.iter().position(|&v| v == vertex).unwrap() as u32;
    let positions: Vec<[f32; 3]> = order.iter().map(|&vertex| grid[vertex]).collect();
    let normals = positions
        .iter()
        .map(|_| {
            let n = glam::Vec3::new(rng.unit() - 0.5, rng.unit() - 0.5, 1.0).normalize();
            n.to_array()
        })
        .collect();
    Some(Frame {
        frame: 0,
        triangles: cells.iter().map(|tri| tri.map(number)).collect(),
        positions,
        normals,
    })
}

/// Write the sequence `seed` names into `dir`: a manifest and one `.bfluid` file per
/// sample and layer, with 1 to 5 samples, a stride of 1 to 3 and some empty samples.
/// Returns what was written.
pub fn write(dir: &Path, seed: u64) -> Take {
    let mut rng = Rng(seed);
    let stride = 1 + rng.below(3);
    let samples = 1 + rng.below(5);
    let frame_start = rng.below(21);
    let frame_end = frame_start + (samples - 1) * stride + rng.below(stride);
    let mut take = Take {
        frame_start,
        frame_end,
        stride,
        ..Take::default()
    };
    let (mut liquid, mut spray) = (Vec::new(), Vec::new());
    for index in 0..samples {
        let frame = frame_start + index * stride;
        let surface = Frame {
            frame,
            ..sheet(&mut rng).unwrap_or_default()
        };
        let mesh = FluidMesh {
            positions: surface.positions.clone(),
            normals: surface.normals.clone(),
            velocities: vec![[0.25, 0.0, -1.0]; surface.positions.len()],
            indices: surface.triangles.iter().flatten().copied().collect(),
            ..Default::default()
        };
        let bytes = write_bfluid_bytes(&BfluidFrame {
            frame,
            mesh,
            ..Default::default()
        })
        .unwrap();
        std::fs::write(dir.join(Layer::Liquid.file(frame)), &bytes).unwrap();
        liquid.push(sample_row(frame, &surface, &bytes));
        take.liquid.push(surface);

        let drops: Vec<GpuWhitewater> = (0..rng.below(7))
            .map(|slot| GpuWhitewater {
                pos_life: [rng.unit() * 4.0, rng.unit() * 4.0, rng.unit(), 0.5],
                vel_kind: [0.0, 1.0, 0.0, rng.below(3) as f32],
                meta: [0.004 + 0.01 * rng.unit(), 2.0, 0.0, slot as f32],
            })
            .collect();
        let surface = Surface::droplets(&drops, 24.0).unwrap();
        let points = Frame {
            frame,
            positions: surface.mesh.positions,
            normals: surface.mesh.normals,
            triangles: surface.mesh.indices.as_chunks::<3>().0.to_vec(),
        };
        let bytes = write_bfluid_bytes(&BfluidFrame {
            frame,
            whitewater: drops,
            ..Default::default()
        })
        .unwrap();
        std::fs::write(dir.join(Layer::Spray.file(frame)), &bytes).unwrap();
        spray.push(sample_row(frame, &points, &bytes));
        take.spray.push(points);
    }
    let manifest = json!({
        "version": 9,
        "recipe": format!("synthetic-{seed}"),
        "frame_start": frame_start,
        "frame_end": frame_end,
        "output": {
            "layers": null, "preroll": 0, "stride": stride,
            "include_velocity": true, "no_mesh": false, "sidecar": null,
        },
        "fps": 24.0,
        "resolution": [16, 16, 16],
        "domain_min": [-1.0, -1.0, -3.0],
        "domain_max": [7.0, 7.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "look": "water",
        "auto_material": false,
        "layers": {"liquid": liquid, "spray": spray},
    });
    let sequence: Sequence = serde_json::from_value(manifest).unwrap();
    sequence.seal(dir).unwrap();
    take
}

/// A sample's manifest row: counts, size and checksum of its cache file.
fn sample_row(frame: u32, written: &Frame, bytes: &[u8]) -> Value {
    json!({
        "frame": frame,
        "vertices": written.positions.len(),
        "triangles": written.triangles.len(),
        "bytes": bytes.len(),
        "blake3": blake3::hash(bytes).to_hex().to_string(),
    })
}
/// Frame and value of every key on `property` of `object`, in frame order.
pub fn keys(engine: &NativeEngine, object: &str, property: &str) -> Vec<(i64, bool)> {
    let handle = engine.find(Kind::Object, object).unwrap();
    let Some(animation) = ba_data_abi::blend::rig::anim_data(engine.value(handle).unwrap()) else {
        return Vec::new();
    };
    let Some(action) = engine
        .document()
        .get(animation.action)
        .and_then(ba_data_abi::blend::rig::action)
    else {
        return Vec::new();
    };
    let mut keys: Vec<(i64, bool)> = action
        .all_fcurves()
        .filter(|curve| curve.rna_path == property)
        .flat_map(|curve| curve.keyframes.iter())
        .map(|key| (key.frame.round() as i64, key.value != 0.0))
        .collect();
    keys.sort_unstable();
    keys
}

/// Check that the keys of `property` on `object` hold: every key interpolates as a constant
/// and the curve is marked as one of discrete integer values, so a frame between two keys
/// reads the earlier key's value and not a blend towards the next.
pub fn assert_held(engine: &NativeEngine, object: &str, property: &str) {
    const INT_VALUES: i64 = 1 << 11;
    const DISCRETE_VALUES: i64 = 1 << 12;
    let handle = engine.find(Kind::Object, object).unwrap();
    let action = engine
        .value(handle)
        .unwrap()
        .follow("adt")
        .and_then(|animation| animation.follow("action"))
        .unwrap_or_else(|| panic!("{object} has no action"))
        .id_name()
        .to_owned();
    let action = engine.find(Kind::Action, &action).unwrap();
    let mut curves = 0;
    for curve in engine.collection_items(action, "fcurves").unwrap() {
        let curve = engine.value(curve).unwrap();
        let path = curve.data("rna_path").unwrap_or_default();
        let path = path.split(|&byte| byte == 0).next().unwrap_or_default();
        if path != property.as_bytes() {
            continue;
        }
        curves += 1;
        let interpolation: Vec<i64> = curve.array("bezt").map(|key| key.int("ipo")).collect();
        assert_eq!(
            interpolation,
            [0, 0, 0],
            "{object}: {property} keys must be constant"
        );
        assert_eq!(
            curve.int("flag") & (INT_VALUES | DISCRETE_VALUES),
            INT_VALUES | DISCRETE_VALUES,
            "{object}: {property} curve must hold discrete integer values"
        );
    }
    assert_eq!(curves, 1, "{object}: one {property} curve");
    // The parsed animation agrees with the raw keys.
    let animation = ba_data_abi::blend::rig::anim_data(engine.value(handle).unwrap()).unwrap();
    let parsed = engine
        .document()
        .get(animation.action)
        .and_then(ba_data_abi::blend::rig::action)
        .unwrap();
    for curve in parsed
        .all_fcurves()
        .filter(|curve| curve.rna_path == property)
    {
        assert!(
            curve.keyframes.iter().all(|key| key.interpolation == 0),
            "{object}: {property} keys parse as constant"
        );
    }
}
/// Check that the mesh object `object` holds exactly `written`: the same vertices in the
/// same order, bit for bit, and the same triangles, both as authored and as evaluated.
pub fn assert_geometry(engine: &NativeEngine, object: &str, written: &Frame) {
    let handle = engine.find(Kind::Object, object).unwrap();
    let authored = engine.mesh_geometry(handle).unwrap();
    let bits = |positions: &[[f32; 3]]| -> Vec<u32> {
        positions.iter().flatten().map(|v| v.to_bits()).collect()
    };
    assert_eq!(
        bits(&authored.positions),
        bits(&written.positions),
        "{object}: authored positions"
    );
    let corners: Vec<i32> = written
        .triangles
        .iter()
        .flatten()
        .map(|&v| v as i32)
        .collect();
    assert_eq!(authored.corner_verts, corners, "{object}: authored corners");
    let evaluated = engine.evaluated_mesh_named(object).unwrap();
    assert_eq!(
        bits(&evaluated.positions),
        bits(&written.positions),
        "{object}: evaluated positions"
    );
    assert_eq!(
        evaluated.triangles, written.triangles,
        "{object}: evaluated triangles"
    );
}

/// Check what `fluid.import_sequence` leaves for `take` under `base`: one object per
/// nonempty sample, in the collection only, with exact geometry and visibility keyed to
/// the sample's interval and held between the keys. Returns the number of objects.
pub fn assert_keyed(engine: &NativeEngine, base: &str, take: &Take) -> usize {
    let collection = engine.find(Kind::Collection, base).unwrap();
    let mut found: Vec<String> = engine
        .collection_items(collection, "objects")
        .unwrap()
        .into_iter()
        .map(|object| engine.value(object).unwrap().id_name().to_owned())
        .collect();
    found.sort();
    let mut expected = Vec::new();
    for layer in [Layer::Liquid, Layer::Spray] {
        for written in take.track(layer) {
            if written.positions.is_empty() {
                continue;
            }
            let name = format!("{base}.{}.{:04}", layer.name(), written.frame);
            assert_geometry(engine, &name, written);
            let first = i64::from(written.frame);
            let after = i64::from((written.frame + take.stride).min(take.frame_end + 1));
            for property in ["hide_render", "hide_viewport"] {
                assert_eq!(
                    keys(engine, &name, property),
                    [(first - 1, true), (first, false), (after, true)],
                    "{name}: {property} keys"
                );
                assert_held(engine, &name, property);
            }
            expected.push(name);
        }
    }
    expected.sort();
    assert_eq!(found, expected, "objects of collection {base}");
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
    let loose: Vec<String> = engine
        .collection_items(master, "objects")
        .unwrap()
        .into_iter()
        .map(|object| engine.value(object).unwrap().id_name().to_owned())
        .filter(|name| expected.contains(name))
        .collect();
    assert!(
        loose.is_empty(),
        "{loose:?} are also in the scene collection"
    );
    expected.len()
}

/// What the sequence in `dir` holds, read back with the solver crate's reader.
pub fn read(dir: &Path) -> Take {
    let sequence = Sequence::open(dir).unwrap();
    let mut take = Take {
        frame_start: sequence.frame_start,
        frame_end: sequence.frame_end,
        stride: sequence.output.stride,
        ..Take::default()
    };
    for layer in [Layer::Liquid, Layer::Spray] {
        let Some(track) = sequence.layers.get(&layer) else {
            continue;
        };
        let frames = track
            .iter()
            .map(|sample| {
                let surface = sequence.load(dir, layer, sample.frame).unwrap();
                Frame {
                    frame: sample.frame,
                    triangles: surface.mesh.indices.as_chunks::<3>().0.to_vec(),
                    positions: surface.mesh.positions,
                    normals: surface.mesh.normals,
                }
            })
            .collect();
        match layer {
            Layer::Liquid => take.liquid = frames,
            _ => take.spray = frames,
        }
    }
    take
}
