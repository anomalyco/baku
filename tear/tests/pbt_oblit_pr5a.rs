//! P-OB-7..8: session, snapshot, schema, scene, mesh, spatial and camera commands on the native
//! scene engine. Every successful result is checked against its spec's result schema.

use ba_commands::SessionState;
use ba_commands::native_core_ops::{NativeEngine, NativeRegistry, ResetSpec, check_result};
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

const TRIALS: usize = 1024;

type V3 = [f64; 3];

fn specs() -> &'static SpecRegistry {
    static SPECS: OnceLock<SpecRegistry> = OnceLock::new();
    SPECS.get_or_init(SpecRegistry::load_all)
}

fn registry() -> &'static NativeRegistry {
    static REGISTRY: OnceLock<NativeRegistry> = OnceLock::new();
    REGISTRY.get_or_init(NativeRegistry::new)
}

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn unit(&mut self) -> f64 {
        f64::from(self.next() >> 8) / f64::from(1u32 << 24)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn direction(&mut self) -> V3 {
        loop {
            let v = [
                self.range(-1., 1.),
                self.range(-1., 1.),
                self.range(-1., 1.),
            ];
            let n = dot(v, v);
            if (0.05..=1.).contains(&n) {
                return scale(v, 1. / n.sqrt());
            }
        }
    }
}

/// Runs `test` for every trial on a few threads. A failure names its case and seed.
fn cases(test: impl Fn(usize, &mut Rng) + Sync) {
    let lanes = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);
    std::thread::scope(|scope| {
        for lane in 0..lanes {
            let test = &test;
            scope.spawn(move || {
                for i in (lane..TRIALS).step_by(lanes) {
                    let mut seed = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a17_c0de;
                    if seed == 0 {
                        seed = 1;
                    }
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        test(i, &mut Rng(seed));
                    }));
                    if outcome.is_err() {
                        panic!("case {i}, seed {seed:#x} failed");
                    }
                }
            });
        }
    });
}

struct Session {
    engine: NativeEngine,
    state: SessionState,
    config: BaConfig,
    dir: tempfile::TempDir,
}

impl Session {
    fn new(factory: bool) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let bytes = ResetSpec {
            factory,
            ..Default::default()
        }
        .encode()
        .expect("reset scene");
        let id = format!(
            "pbt-oblit-pr5a-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            engine: NativeEngine::from_bytes(&bytes).expect("native engine"),
            state: SessionState::new(id),
            config: BaConfig::default(),
            dir: tempfile::tempdir().expect("temp dir"),
        }
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        let result = registry().dispatch(
            cmd,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            specs(),
        )?;
        if let Err(message) = check_result(specs(), cmd, &result) {
            panic!("{message}\nresult: {result:#}");
        }
        Ok(result)
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {:?} {}", e.code, e.message))
    }

    fn bytes(&self) -> Vec<u8> {
        self.engine.document().as_bytes().to_vec()
    }

    /// The command must fail and leave the document, its path, frame, dirty flag and the
    /// command count exactly as they were.
    fn refused(&mut self, cmd: &str, params: Value, code: Option<ErrorCode>) {
        let before = (
            self.bytes(),
            self.engine.file_path(),
            self.engine.frame(),
            self.state.dirty,
            self.state.command_count,
        );
        let error = match self.call(cmd, params.clone()) {
            Ok(value) => panic!("{cmd} {params} succeeded: {value:#}"),
            Err(error) => error,
        };
        if let Some(code) = code {
            assert_eq!(error.code, code, "{cmd} {params}: {}", error.message);
        }
        let after = (
            self.bytes(),
            self.engine.file_path(),
            self.engine.frame(),
            self.state.dirty,
            self.state.command_count,
        );
        assert!(
            before == after,
            "{cmd} {params} failed but changed the session"
        );
    }

    fn path(&self, name: &str) -> String {
        self.dir.path().join(name).to_string_lossy().into_owned()
    }
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn vec3(value: &Value) -> V3 {
    let v: Vec<f64> = value
        .as_array()
        .expect("vector")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect();
    [v[0], v[1], v[2]]
}
fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1. + a.abs().max(b.abs()))
}

/// Rodrigues rotation of `v` about the unit `axis`.
fn rotate(v: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    add(
        add(scale(v, c), scale(cross(axis, v), s)),
        scale(axis, dot(axis, v) * (1. - c)),
    )
}

const BOX_TRIANGLES: [[usize; 3]; 12] = [
    [0, 2, 3],
    [0, 3, 1],
    [4, 5, 7],
    [4, 7, 6],
    [0, 1, 5],
    [0, 5, 4],
    [2, 6, 7],
    [2, 7, 3],
    [0, 4, 6],
    [0, 6, 2],
    [1, 3, 7],
    [1, 7, 5],
];

/// A closed, outward-wound box as the mesh stores it: corners rounded to single precision.
#[derive(Clone)]
struct Solid {
    name: String,
    corners: [V3; 8],
    half: V3,
}

impl Solid {
    fn new(name: &str, center: V3, half: V3, axis: V3, angle: f64) -> Self {
        let mut corners = [[0.; 3]; 8];
        for (i, corner) in corners.iter_mut().enumerate() {
            let local = [
                if i & 1 == 0 { -half[0] } else { half[0] },
                if i & 2 == 0 { -half[1] } else { half[1] },
                if i & 4 == 0 { -half[2] } else { half[2] },
            ];
            *corner = add(center, rotate(local, axis, angle)).map(|x| f64::from(x as f32));
        }
        Self {
            name: name.to_string(),
            corners,
            half,
        }
    }

    fn triangles(&self) -> impl Iterator<Item = [V3; 3]> + '_ {
        BOX_TRIANGLES
            .iter()
            .map(|t| [self.corners[t[0]], self.corners[t[1]], self.corners[t[2]]])
    }

    fn volume(&self) -> f64 {
        self.triangles()
            .map(|[a, b, c]| dot(a, cross(b, c)) / 6.)
            .sum()
    }

    fn bounds(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in self.corners {
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        (lo, hi)
    }

    fn center(&self) -> V3 {
        scale(self.corners.iter().fold([0.; 3], |a, c| add(a, *c)), 0.125)
    }

    /// Unit edge directions of the box.
    fn axes(&self) -> [V3; 3] {
        [1, 2, 4].map(|i| {
            let d = sub(self.corners[i], self.corners[0]);
            scale(d, 1. / length(d))
        })
    }

    fn author(&self, session: &mut Session) -> Value {
        let positions: Vec<f64> = self.corners.iter().flatten().copied().collect();
        let indices: Vec<usize> = BOX_TRIANGLES.iter().flatten().copied().collect();
        session.ok(
            "mesh.from_buffers",
            json!({"name": self.name, "positions": positions, "indices": indices}),
        )
    }

    /// Whether `p` lies on the box's surface, within `slack`.
    fn on_surface(&self, p: V3, slack: f64) -> bool {
        let d = sub(p, self.center());
        let axes = self.axes();
        let mut touching = false;
        for (axis, half) in axes.into_iter().zip(self.half) {
            let excess = dot(d, axis).abs() - half;
            if excess > slack {
                return false;
            }
            touching |= excess > -slack;
        }
        touching
    }
}

/// The largest gap between two boxes along any of the fifteen separating axes: positive when
/// the boxes are apart, negative when their interiors overlap.
fn separation(a: &Solid, b: &Solid) -> f64 {
    let (ax, bx) = (a.axes(), b.axes());
    let mut axes: Vec<V3> = ax.iter().chain(bx.iter()).copied().collect();
    for u in ax {
        for v in bx {
            let c = cross(u, v);
            if length(c) > 1e-6 {
                axes.push(scale(c, 1. / length(c)));
            }
        }
    }
    let span = |s: &Solid, axis: V3| {
        s.corners
            .iter()
            .map(|c| dot(*c, axis))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    axes.into_iter()
        .map(|axis| {
            let (a0, a1) = span(a, axis);
            let (b0, b1) = span(b, axis);
            (b0 - a1).max(a0 - b1)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

fn closest_on_triangle(p: V3, [a, b, c]: [V3; 3]) -> V3 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0. && d2 <= 0. {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0. && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return add(a, scale(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return add(a, scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 - d3 >= 0. && d5 - d6 >= 0. {
        return add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denom = 1. / (va + vb + vc);
    add(a, add(scale(ab, vb * denom), scale(ac, vc * denom)))
}

fn segment_distance(p1: V3, q1: V3, p2: V3, q2: V3) -> f64 {
    let (d1, d2, r) = (sub(q1, p1), sub(q2, p2), sub(p1, p2));
    let (a, e, f) = (dot(d1, d1), dot(d2, d2), dot(d2, r));
    let (s, t);
    if a <= 1e-30 && e <= 1e-30 {
        return length(r);
    }
    if a <= 1e-30 {
        s = 0.;
        t = (f / e).clamp(0., 1.);
    } else {
        let c = dot(d1, r);
        if e <= 1e-30 {
            t = 0.;
            s = (-c / a).clamp(0., 1.);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let mut s0 = if denom > 1e-30 {
                ((b * f - c * e) / denom).clamp(0., 1.)
            } else {
                0.
            };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0. {
                t0 = 0.;
                s0 = (-c / a).clamp(0., 1.);
            } else if t0 > 1. {
                t0 = 1.;
                s0 = ((b - c) / a).clamp(0., 1.);
            }
            s = s0;
            t = t0;
        }
    }
    length(sub(add(p1, scale(d1, s)), add(p2, scale(d2, t))))
}

/// The distance between two triangle soups that do not cross, by every vertex-triangle and
/// edge-edge pair.
fn soup_distance(a: &Solid, b: &Solid) -> f64 {
    let mut best = f64::INFINITY;
    for ta in a.triangles() {
        for tb in b.triangles() {
            for p in ta {
                best = best.min(length(sub(p, closest_on_triangle(p, tb))));
            }
            for p in tb {
                best = best.min(length(sub(p, closest_on_triangle(p, ta))));
            }
            for i in 0..3 {
                for j in 0..3 {
                    best = best.min(segment_distance(
                        ta[i],
                        ta[(i + 1) % 3],
                        tb[j],
                        tb[(j + 1) % 3],
                    ));
                }
            }
        }
    }
    best
}

/// Perimeter and area of the plane's cut through a convex solid, triangle by triangle.
fn convex_section(solid: &Solid, origin: V3, normal: V3) -> (f64, f64) {
    let mut segments = Vec::new();
    for tri in solid.triangles() {
        let side = tri.map(|p| dot(sub(p, origin), normal));
        let mut hits = Vec::new();
        for i in 0..3 {
            let (j, (si, sj)) = ((i + 1) % 3, (side[i], side[(i + 1) % 3]));
            if (si < 0.) != (sj < 0.) {
                hits.push(add(tri[i], scale(sub(tri[j], tri[i]), si / (si - sj))));
            }
        }
        if let [p, q] = hits[..] {
            segments.push((p, q));
        }
    }
    if segments.is_empty() {
        return (0., 0.);
    }
    let middle = scale(
        segments
            .iter()
            .fold([0.; 3], |acc, (p, q)| add(acc, add(*p, *q))),
        0.5 / segments.len() as f64,
    );
    let perimeter = segments.iter().map(|(p, q)| length(sub(*q, *p))).sum();
    let area = segments
        .iter()
        .map(|(p, q)| 0.5 * dot(cross(sub(*p, middle), sub(*q, middle)), normal).abs())
        .sum();
    (perimeter, area)
}

fn int(value: &Value, key: &str) -> i64 {
    value[key]
        .as_i64()
        .unwrap_or_else(|| panic!("{key} in {value}"))
}

fn num(value: &Value, key: &str) -> f64 {
    value[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} in {value}"))
}

fn names(value: &Value) -> Vec<&str> {
    value
        .as_array()
        .expect("names")
        .iter()
        .filter_map(Value::as_str)
        .collect()
}

/// P-OB-7.
#[test]
fn native_session_snapshot_schema_scene_and_mesh_contracts_hold_and_roll_back() {
    cases(|i, rng| {
        let mut s = Session::new(i % 2 == 0);

        // A reset reports the scene it made, and the scene reads back the same.
        let (width, height) = (4 + rng.below(4093) as i64, 4 + rng.below(2157) as i64);
        let (samples, fps) = (1 + rng.below(256) as i64, 1 + rng.below(120) as i64);
        let reset = s.ok(
            "session.reset",
            json!({"width": width, "height": height, "samples": samples, "fps": fps}),
        );
        assert_eq!(reset["object_count"], 0);
        assert_eq!(reset["resolution"], json!([width, height, 100]));
        assert_eq!(reset["fps"], fps);
        let scene = s.ok("scene.inspect", json!({}));
        assert_eq!(scene["resolution"], json!([width, height, 100]));
        assert_eq!(scene["fps"], fps);
        assert_eq!(scene["objects_total"], 0);
        assert_eq!(s.engine.file_path(), "");
        assert!(!s.state.dirty);

        // Authored solids are measured as authored.
        let count = 1 + rng.below(3) as usize;
        let solids: Vec<Solid> = (0..count)
            .map(|k| {
                let half = [
                    rng.range(0.2, 1.5),
                    rng.range(0.2, 1.5),
                    rng.range(0.2, 1.5),
                ];
                let center = [
                    6. * k as f64 + rng.range(-0.5, 0.5),
                    rng.range(-2., 2.),
                    rng.range(-2., 2.),
                ];
                Solid::new(
                    &format!("Box{k}"),
                    center,
                    half,
                    rng.direction(),
                    rng.range(0., 3.),
                )
            })
            .collect();
        for solid in &solids {
            let made = solid.author(&mut s);
            assert_eq!(made["object"], solid.name.as_str());
            assert_eq!((int(&made, "vertices"), int(&made, "triangles")), (8, 12));
            let (lo, hi) = solid.bounds();
            for k in 0..3 {
                assert!(close(vec3(&made["bounds_min"])[k], lo[k], 1e-6));
                assert!(close(vec3(&made["bounds_max"])[k], hi[k], 1e-6));
            }
            let mesh = s.ok("mesh.inspect", json!({"object": solid.name}));
            assert_eq!(mesh["watertight"], true);
            assert_eq!((int(&mesh, "vertices"), int(&mesh, "triangles")), (8, 12));
            assert_eq!(
                (int(&mesh, "connected_components"), int(&mesh, "genus")),
                (1, 0)
            );
            assert!(close(num(&mesh, "signed_volume"), solid.volume(), 1e-6));
        }
        assert!(s.state.dirty);
        let scene = s.ok("scene.inspect", json!({}));
        assert_eq!(scene["objects_total"], count);
        assert_eq!(scene["counts"]["MESH"], count);
        let target = &solids[rng.below(count as u32) as usize];
        let detail = s.ok("scene.object_inspect", json!({"name": target.name}));
        assert_eq!(detail["type"], "MESH");
        assert_eq!(int(&detail, "vertices"), 8);
        let (lo, hi) = target.bounds();
        for k in 0..3 {
            assert!(close(vec3(&detail["world_bbox"]["min"])[k], lo[k], 1e-5));
            assert!(close(vec3(&detail["world_bbox"]["max"])[k], hi[k], 1e-5));
        }
        let health = s.ok("scene.validate", json!({}));
        assert_eq!(health["ok"], int(&health, "error_count") == 0);

        // A snapshot pins the document; edits show up in its diff.
        let saved = s.ok("snapshot.save", json!({"name": "base", "note": "authored"}));
        assert_eq!(saved["object_count"], count);
        assert_eq!(saved["parent"], Value::Null);
        let base = s.bytes();
        let clean = s.ok("snapshot.diff", json!({}));
        for key in ["added", "removed", "changed"] {
            assert_eq!(clean["summary"][key], 0);
        }
        let info = s.ok("session.info", json!({}));
        assert_eq!(info["current_snapshot"], "base");
        assert_eq!(info["libbaku_loaded"], false);
        assert_eq!(info["build"]["lib"], "");
        assert_eq!(info["build"]["lib_patch"], Value::Null);
        assert_eq!(info["dirty"], true);

        let volume = target.volume();
        let added = match rng.below(5) {
            0 => {
                let cut = s.ok(
                    "mesh.bmesh_ops",
                    json!({"object": target.name, "ops": [{"op": "subdivide", "cuts": 1}]}),
                );
                let euler = int(&cut, "vertices") - int(&cut, "edges") + int(&cut, "polygons");
                assert_eq!(euler, 2);
                assert_eq!(int(&cut, "polygons"), 48);
                let mesh = s.ok("mesh.inspect", json!({"object": target.name}));
                assert_eq!(mesh["watertight"], true);
                assert!(close(num(&mesh, "signed_volume"), volume, 1e-5));
                None
            }
            1 => {
                let shift = [rng.range(-1., 1.), rng.range(-1., 1.), rng.range(-1., 1.)];
                s.ok(
                    "mesh.bmesh_ops",
                    json!({"object": target.name, "ops": [{"op": "transform", "translate": shift}]}),
                );
                let mesh = s.ok("mesh.inspect", json!({"object": target.name}));
                assert!(close(num(&mesh, "signed_volume"), volume, 1e-5));
                let (lo, _) = target.bounds();
                for k in 0..3 {
                    assert!(close(vec3(&mesh["bbox"]["min"])[k], lo[k] + shift[k], 1e-5));
                }
                None
            }
            2 => {
                let corner = target.corners[rng.below(8) as usize];
                let delta = scale(rng.direction(), rng.range(0.01, 0.1));
                let stroke = s.ok(
                    "mesh.sculpt_strokes",
                    json!({"object": target.name, "space": "world", "strokes": [
                        {"op": "grab", "at": corner, "radius": 0.05, "delta": delta}
                    ]}),
                );
                assert_eq!(int(&stroke, "strokes_applied"), 1);
                assert_eq!(int(&stroke, "vertices_affected"), 1);
                assert!(close(
                    num(&stroke, "max_displacement_mm"),
                    1000. * length(delta),
                    1e-4
                ));
                let mesh = s.ok("mesh.inspect", json!({"object": target.name}));
                assert_eq!(mesh["watertight"], true);
                None
            }
            3 => {
                let extra = Solid::new("Extra", [0., 9., 0.], [0.5; 3], [0., 0., 1.], 0.);
                extra.author(&mut s);
                Some("Extra")
            }
            _ => {
                // A box centred on one corner removes an eighth of itself from the solid.
                let size = 0.9 * target.half.iter().copied().fold(f64::INFINITY, f64::min);
                let cut = s.ok(
                    "mesh.boolean",
                    json!({"operation": "difference", "base": target.name, "name": "Cut",
                        "cutters": [{"type": "box", "size": [size, size, size], "center": target.corners[7]}]}),
                );
                assert_eq!(cut["object"], "Cut");
                assert_eq!(cut["watertight"], true);
                let cutter = Solid::new("", target.corners[7], [size / 2.; 3], [0., 0., 1.], 0.);
                let removed = overlap_volume(target, &cutter);
                assert!(removed > 0. && removed < volume);
                assert!(close(num(&cut, "signed_volume"), volume - removed, 1e-4));
                let kept = s.ok("mesh.inspect", json!({"object": target.name}));
                assert!(close(num(&kept, "signed_volume"), volume, 1e-6));
                Some("Cut")
            }
        };
        let diff = s.ok("snapshot.diff", json!({"name": "base"}));
        assert_eq!(diff["snapshot"], "base");
        match added {
            Some(name) => {
                assert_eq!(names(&diff["objects"]["added"]), [name]);
                assert!(names(&diff["objects"]["removed"]).is_empty());
            }
            None => {
                assert!(names(&diff["objects"]["added"]).is_empty());
                assert!(int(&diff["summary"], "changed") >= 1);
                assert!(
                    names(&diff["objects"]["changed"]).contains(&target.name.as_str())
                        || int(&diff["datablocks"]["meshes"], "changed") >= 1
                );
            }
        }
        assert_eq!(int(&diff, "unchanged"), int(&diff["summary"], "unchanged"));

        // A refused command leaves no trace, even after it applied part of its work.
        match rng.below(6) {
            0 => s.refused(
                "mesh.bmesh_ops",
                json!({"object": target.name, "ops": [
                    {"op": "subdivide", "cuts": 1},
                    {"op": "subdivide", "selection": {"edges": [1_000_000]}}
                ]}),
                None,
            ),
            1 => s.refused(
                "mesh.from_buffers",
                json!({"name": "Bad", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "indices": [0, 1, 7]}),
                Some(ErrorCode::ValidationError),
            ),
            2 => s.refused(
                "mesh.bmesh_ops",
                json!({"object": "Missing", "ops": [{"op": "subdivide"}]}),
                Some(ErrorCode::NotFound),
            ),
            3 => {
                let path = s.path("missing.blend");
                s.refused("session.open", json!({"path": path}), Some(ErrorCode::NotFound));
            }
            4 => s.refused(
                "snapshot.restore",
                json!({"name": "nope"}),
                Some(ErrorCode::NotFound),
            ),
            _ => s.refused(
                "mesh.boolean",
                json!({"operation": "difference", "base": "Missing", "cutters": target.name}),
                None,
            ),
        }

        // Restoring the snapshot brings back its bytes.
        let restored = s.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(restored["object_count"], count);
        assert!(s.bytes() == base, "restore changed the snapshot's bytes");
        let diff = s.ok("snapshot.diff", json!({}));
        for key in ["added", "removed", "changed"] {
            assert_eq!(diff["summary"][key], 0);
        }

        // Saved, reset and reopened, the scene has the same content digest.
        let path = s.path(&format!("scene-{i}.blend"));
        let compress = rng.below(2) == 0;
        let written = s.ok("session.save", json!({"path": path, "compress": compress}));
        assert_eq!(written["path"], path.as_str());
        assert_eq!(
            int(&written, "bytes") as u64,
            std::fs::metadata(&path).expect("saved file").len()
        );
        assert!(!s.state.dirty);
        let before = s.ok("session.info", json!({"digest": true}));
        assert_eq!(before["filepath"], path.as_str());
        s.ok("session.reset", json!({}));
        assert_eq!(s.engine.file_path(), "");
        let opened = s.ok("session.open", json!({"path": path}));
        assert_eq!(opened["object_count"], count);
        let after = s.ok("session.info", json!({"digest": true}));
        assert_eq!(after["digest"], before["digest"]);
        assert_eq!(after["filepath"], path.as_str());
        assert_eq!(after["dirty"], false);

        // The schema answers the same question the same way.
        let id = ["Object", "Mesh", "Scene", "Camera", "Material", "Light"][rng.below(6) as usize];
        let first = s.ok("schema.describe", json!({"id": id}));
        assert_eq!(first["id"], id);
        assert_eq!(first, s.ok("schema.describe", json!({"id": id})));
        let query =
            ["subdivision", "bevel", "camera lens", "material", "frame"][rng.below(5) as usize];
        let limit = 1 + rng.below(8) as usize;
        let found = s.ok("schema.search", json!({"query": query, "limit": limit}));
        let items = found["items"].as_array().expect("items");
        assert!(!items.is_empty() && items.len() <= limit);
        assert!(int(&found, "total_matches") as usize >= items.len());
        s.refused(
            "schema.describe",
            json!({"id": "NoSuchStruct"}),
            Some(ErrorCode::NotFound),
        );
    });
}

/// The volume two boxes share, by clipping the first against the second's six planes. The
/// second box must be axis-aligned.
fn overlap_volume(solid: &Solid, aligned: &Solid) -> f64 {
    let (lo, hi) = aligned.bounds();
    let mut polygons: Vec<Vec<V3>> = BOX_TRIANGLES
        .iter()
        .map(|t| t.iter().map(|&i| solid.corners[i]).collect())
        .collect();
    for k in 0..3 {
        for (bound, sign) in [(lo[k], -1.), (hi[k], 1.)] {
            // Keep the half-space sign * (x[k] - bound) <= 0 and cap the cut.
            let inside = |p: &V3| sign * (p[k] - bound);
            let mut cap = Vec::new();
            let mut next = Vec::new();
            for polygon in &polygons {
                let mut kept = Vec::new();
                for (n, p) in polygon.iter().enumerate() {
                    let q = &polygon[(n + 1) % polygon.len()];
                    let (dp, dq) = (inside(p), inside(q));
                    if dp <= 0. {
                        kept.push(*p);
                    }
                    if (dp <= 0.) != (dq <= 0.) {
                        let hit = add(*p, scale(sub(*q, *p), dp / (dp - dq)));
                        kept.push(hit);
                        cap.push(hit);
                    }
                }
                if kept.len() >= 3 {
                    next.push(kept);
                }
            }
            if cap.len() >= 3 {
                // The cap of a convex solid is convex: order its points around their centre.
                let middle = scale(
                    cap.iter().fold([0.; 3], |a, p| add(a, *p)),
                    1. / cap.len() as f64,
                );
                let (u, v) = ((k + 1) % 3, (k + 2) % 3);
                cap.sort_by(|a, b| {
                    let angle = |p: &V3| (p[v] - middle[v]).atan2(p[u] - middle[u]);
                    angle(a).total_cmp(&angle(b))
                });
                if sign < 0. {
                    cap.reverse();
                }
                next.push(cap);
            }
            polygons = next;
        }
    }
    let Some(apex) = polygons.first().and_then(|p| p.first()).copied() else {
        return 0.;
    };
    polygons
        .iter()
        .map(|polygon| {
            (1..polygon.len() - 1)
                .map(|n| {
                    let (a, b, c) = (
                        sub(polygon[0], apex),
                        sub(polygon[n], apex),
                        sub(polygon[n + 1], apex),
                    );
                    dot(a, cross(b, c)) / 6.
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        .abs()
}
/// Where a world point lands in the factory camera's frame: (u, v, depth). The camera sits
/// at `eye` looking down -Z with a 50 mm lens on a 36 mm sensor at 1920x1080.
fn pinhole(p: V3, eye: V3) -> V3 {
    let depth = eye[2] - p[2];
    let width = depth * 36. / 50.;
    let height = width * 1080. / 1920.;
    [
        0.5 + (p[0] - eye[0]) / width,
        0.5 + (p[1] - eye[1]) / height,
        depth,
    ]
}

/// Frame bounds [u0, v0, u1, v1] and the depth range of a solid's corners.
fn framed(solid: &Solid, eye: V3) -> ([f64; 4], [f64; 2]) {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut d = [f64::INFINITY, f64::NEG_INFINITY];
    for corner in solid.corners {
        let [u, v, depth] = pinhole(corner, eye);
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
        d = [d[0].min(depth), d[1].max(depth)];
    }
    (b, d)
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("numbers")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// P-OB-8.
#[test]
fn native_clearance_section_overlaps_and_camera_framing_are_exact() {
    cases(|_, rng| {
        let mut s = Session::new(true);
        // Two boxes whose relation is clear of every tie: apart or crossing by a margin, and
        // no world bounds that merely touch.
        let (a, b, apart) = loop {
            let a = Solid::new(
                "A",
                [
                    rng.range(-0.5, 0.5),
                    rng.range(-0.2, 0.2),
                    rng.range(-3., 1.),
                ],
                [
                    rng.range(0.1, 0.35),
                    rng.range(0.1, 0.35),
                    rng.range(0.1, 0.35),
                ],
                rng.direction(),
                rng.range(0., 3.),
            );
            let reach = if rng.below(5) < 2 {
                rng.range(0., 0.6)
            } else {
                rng.range(0.6, 3.)
            };
            let b = Solid::new(
                "B",
                add(a.center(), scale(rng.direction(), reach)),
                [
                    rng.range(0.1, 0.6),
                    rng.range(0.1, 0.6),
                    rng.range(0.1, 0.6),
                ],
                rng.direction(),
                rng.range(0., 3.),
            );
            let gap = separation(&a, &b);
            let ((alo, ahi), (blo, bhi)) = (a.bounds(), b.bounds());
            let boxes_tie =
                (0..3).any(|k| (alo[k] - bhi[k]).abs() < 1e-4 || (blo[k] - ahi[k]).abs() < 1e-4);
            if gap.abs() > 1e-3 && !boxes_tie {
                break (a, b, gap > 0.);
            }
        };
        a.author(&mut s);
        b.author(&mut s);
        let authored = s.bytes();

        // The gap is the distance between the two triangle sets, on both surfaces.
        let gap = s.ok(
            "spatial.clearance",
            json!({"a": "A", "b": "B", "contact_mm": 0, "near_gap_mm": 0}),
        );
        if apart {
            let expected = soup_distance(&a, &b);
            assert_eq!(gap["state"], "DISJOINT");
            assert!(
                (num(&gap, "gap_mm") - 1000. * expected).abs() <= 1e-6,
                "gap {} mm, expected {} mm",
                gap["gap_mm"],
                1000. * expected
            );
            assert_eq!(gap["signed_distance_mm"], gap["gap_mm"]);
            let (on_a, on_b) = (vec3(&gap["closest_a"]), vec3(&gap["closest_b"]));
            assert!(a.on_surface(on_a, 1e-5) && b.on_surface(on_b, 1e-5));
            assert!((1000. * length(sub(on_a, on_b)) - num(&gap, "gap_mm")).abs() <= 1e-6);
        } else {
            assert_eq!(gap["state"], "INTERSECTING");
            assert_eq!(num(&gap, "gap_mm"), 0.);
            assert!(num(&gap, "signed_distance_mm") <= 0.);
        }
        let batch = s.ok(
            "spatial.clearance",
            json!({"pairs": [["A", "B"], {"a": "B", "b": "A"}], "contact_mm": 0, "near_gap_mm": 0}),
        );
        let rows = batch["results"].as_array().expect("results");
        assert_eq!(rows.len(), 2);
        for row in rows {
            assert_eq!(row["state"], gap["state"]);
            assert!((num(row, "gap_mm") - num(&gap, "gap_mm")).abs() <= 1e-6);
        }
        s.refused(
            "spatial.clearance",
            json!({"a": "A", "b": "A"}),
            Some(ErrorCode::ValidationError),
        );

        // Mesh overlap follows the solids, box overlap follows their world bounds.
        let exact = s.ok(
            "scene.overlaps",
            json!({"objects": ["A", "B"], "exact": true}),
        );
        assert_eq!(exact["mode"], "exact");
        assert_eq!(int(&exact, "overlap_count"), i64::from(!apart));
        let ((alo, ahi), (blo, bhi)) = (a.bounds(), b.bounds());
        let shared: Vec<f64> = (0..3)
            .map(|k| ahi[k].min(bhi[k]) - alo[k].max(blo[k]))
            .collect();
        let boxes_overlap = shared.iter().all(|&x| x > 0.);
        let loose = s.ok("scene.overlaps", json!({"objects": ["A", "B"]}));
        assert_eq!(loose["mode"], "aabb");
        assert_eq!(int(&loose, "overlap_count"), i64::from(boxes_overlap));
        assert_eq!(int(&exact, "aabb_candidates"), i64::from(boxes_overlap));
        if boxes_overlap {
            let row = &loose["pairs"][0];
            assert_eq!((&row["a"], &row["b"]), (&json!("A"), &json!("B")));
            assert!(close(
                num(row, "aabb_overlap_volume"),
                shared.iter().product(),
                1e-5
            ));
        }
        if !apart {
            let row = &exact["pairs"][0];
            assert!(int(row, "intersecting_tris") > 0 || row["contained"].is_string());
        }

        // A plane through the solid cuts one closed convex loop of the analytic size.
        let (origin, normal) = loop {
            let origin = add(a.center(), scale(rng.direction(), rng.range(0., 0.08)));
            let normal = rng.direction();
            let clear = a
                .corners
                .iter()
                .all(|c| dot(sub(*c, origin), normal).abs() > 1e-4);
            if clear {
                break (origin, normal);
            }
        };
        let (perimeter, area) = convex_section(&a, origin, normal);
        let cut = s.ok(
            "spatial.section",
            json!({"object": "A", "plane": {"origin": origin, "normal": normal}}),
        );
        let loops = cut["loops"].as_array().expect("loops");
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0]["closed"], true);
        assert_eq!(loops[0]["kind"], "outer");
        assert_eq!(int(&cut, "open_chains"), 0);
        assert!(
            close(num(&cut, "area"), area, 1e-6),
            "area {} vs {area}",
            cut["area"]
        );
        assert!(close(num(&cut, "perimeter"), perimeter, 1e-6));
        let missed = s.ok(
            "spatial.section",
            json!({"object": "A", "plane": {"origin": add(origin, scale(normal, 5.)), "normal": normal}}),
        );
        assert!(missed["loops"].as_array().expect("loops").is_empty());
        assert_eq!(num(&missed, "area"), 0.);

        // The camera reports the frame an independent pinhole gives.
        let eye = [0., 0., 6.];
        let (bounds, depth) = framed(&a, eye);
        let seen = s.ok("camera.project", json!({"objects": ["A"], "exact": true}));
        let row = &seen["objects"][0];
        assert_eq!(row["source"], "mesh");
        assert_eq!(row["in_frame"], true);
        assert_eq!(row["behind_camera"], false);
        for (got, want) in numbers(&row["bounds"]).iter().zip(bounds) {
            assert!(
                (got - want).abs() <= 2e-5,
                "bounds {} vs {bounds:?}",
                row["bounds"]
            );
        }
        for (got, want) in numbers(&row["depth"]).iter().zip(depth) {
            assert!((got - want).abs() <= 2e-5);
        }
        let pixels = [
            bounds[0] * 1920.,
            (1. - bounds[3]) * 1080.,
            bounds[2] * 1920.,
            (1. - bounds[1]) * 1080.,
        ];
        for (got, want) in numbers(&row["pixels"]).iter().zip(pixels) {
            assert!((got - want).abs() <= 0.05);
        }
        assert!(
            (num(row, "frame_coverage") - (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])).abs()
                <= 1e-4
        );
        let boxed = s.ok("camera.project", json!({"objects": ["A"]}));
        let wide = numbers(&boxed["objects"][0]["bounds"]);
        assert!(wide[0] <= bounds[0] + 2e-5 && wide[1] <= bounds[1] + 2e-5);
        assert!(wide[2] >= bounds[2] - 2e-5 && wide[3] >= bounds[3] - 2e-5);

        // Every measurement above was a read.
        assert!(s.bytes() == authored, "a read changed the document");
        assert_eq!(s.engine.frame(), 1);

        // A fit reports the camera that frames the solid, and applying it gives that frame.
        let fill = rng.range(0.2, 0.9);
        let request = json!({"objects": ["A"], "fill": fill, "exact": true});
        let planned = s.ok("camera.fit", request.clone());
        assert_eq!(planned["applied"], false);
        assert!(s.bytes() == authored, "a dry fit changed the document");
        let mut apply = request;
        apply["apply"] = json!(true);
        let fitted = s.ok("camera.fit", apply);
        assert_eq!(fitted["applied"], true);
        assert_eq!(fitted["after"], planned["after"]);
        let moved = vec3(&fitted["after"]["location"]);
        let (bounds, _) = framed(&a, moved);
        let share = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
        assert!((share - fill).abs() <= 2e-3, "fill {share} vs {fill}");
        assert!(((bounds[0] + bounds[2]) / 2. - 0.5).abs() <= 2e-3);
        assert!(((bounds[1] + bounds[3]) / 2. - 0.5).abs() <= 2e-3);
        let seen = s.ok("camera.project", json!({"objects": ["A"], "exact": true}));
        for (got, want) in numbers(&seen["objects"][0]["bounds"]).iter().zip(bounds) {
            assert!((got - want).abs() <= 1e-4);
        }
        let camera = s.ok("scene.object_inspect", json!({"name": "Camera"}));
        for (got, want) in numbers(&camera["transform"]["location"]).iter().zip(moved) {
            assert!((got - want).abs() <= 1e-4);
        }
        assert_eq!(
            camera["transform"]["rotation_euler"],
            json!([0.0, 0.0, 0.0])
        );
    });
}
