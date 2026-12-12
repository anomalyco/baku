//! The `freestyle` model-based test: **M-FRS-1..3** (tear/PROPERTIES.md) against real
//! `ba-daemon` processes per trial (GPU-free, Cycles CPU).
//!
//! Each trial opens a warm daemon A (mutating random Freestyle line sets, line styles,
//! selection criteria, chaining/splitting/sorting/caps/dashes, and random stacks of color/alpha/
//! thickness/geometry modifiers) and a cold daemon B that opens only saved `.blend` snapshots:
//! - **M-FRS-1**: No crash on any valid generated line set / modifier stack; two consecutive
//!   renders of the same state in daemon A produce bit-identical pixels.
//! - **M-FRS-2**: Warm render in A equals cold render of the saved `.blend` in B (determinism &
//!   saved-file round-trip).
//! - **M-FRS-3**: Render matches live stock Blender 5.3.0 (`~/opt/blender/blender`) bit-for-bit
//!   when stock Blender is installed.

use crate::harness::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;
use tear_host::{ErasedTest, Failure, GenDesc, TestInfo, g};

const BUG: &str = "drift-thickness";

const INIT_SCENE: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 2;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.cycles.use_animated_seed = false;
sc.render.dither_intensity = 0.0;
sc.render.use_freestyle = true;
sc.view_settings.view_transform = 'Standard';
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4.5, -4.5, 3.0];
const d = Vector([0, 0, 0]).sub(cam.location);
const back = d.mul(-1 / d.length);
const right = Vector([0, 0, 1]).cross(back).normalized();
const up = back.cross(right);
cam.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
sc.camera = cam;
const tgt = D.objects.new('Tgt', null);
sc.collection.objects.link(tgt);
tgt.location = [1.0, 0.0, 0.5];
await bpy.ops.mesh.primitive_monkey_add({ location: [-0.6, 0.0, 0.0] });
await bpy.ops.mesh.primitive_cube_add({ location: [1.0, 0.3, 0.0], size: 1.2 });
const key = D.lights.new('Key', 'POINT');
const keyOb = D.objects.new('Key', key);
sc.collection.objects.link(keyOb);
key.energy = 500.0;
keyOb.location = [3.0, -3.0, 4.0];
C.view_layer.use_freestyle = true;
C.view_layer.freestyle_settings.mode = 'EDITOR';
return true;
"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Op {
    SetStyle {
        thickness: i64,
        caps: usize,
        chaining: usize,
        same_object: bool,
        dashed: bool,
        sort_key: usize,
        sort_rev: bool,
        color_rgb: [i64; 3],
    },
    AddColorMod {
        kind: usize,
        blend: usize,
        influence: i64,
    },
    AddAlphaMod {
        kind: usize,
        invert: bool,
        influence: i64,
    },
    AddThicknessMod {
        kind: usize,
        influence: i64,
        vmin: i64,
        vmax: i64,
    },
    AddGeomMod {
        kind: usize,
        param: i64,
    },
    ToggleCache {
        enabled: bool,
    },
    RenderCheck {
        compare_stock: bool,
    },
}

struct App {
    warm: Daemon,
    warm_c: Client,
    cold: Daemon,
    cold_c: Client,
    dir: PathBuf,
    seq: u32,
}

#[derive(Default, Serialize)]
struct St {
    renders: u32,
    bug: Option<String>,
}

struct FreestyleTest;

fn op(tag: &str, fields: Vec<(&str, GenDesc)>) -> GenDesc {
    g::object([(tag, g::object(fields))])
}

fn read_rgba(p: &Path) -> Result<Vec<u8>, Failure> {
    Ok(image::open(p)
        .map_err(|e| Failure::assert("M-FRS-1@png", format!("open {}: {e}", p.display())))?
        .to_rgba8()
        .into_raw())
}

fn stock_blender() -> Option<PathBuf> {
    let p = std::env::var_os("BA_TEAR_STOCK_BLENDER")
        .or_else(|| std::env::var_os("BA_STOCK_BLENDER"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    p.is_file().then_some(p)
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![test(FreestyleTest)]
}

impl AppTest for FreestyleTest {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "freestyle".into(),
            description: Some(
                "Randomized Freestyle line sets and modifiers: determinism, warm==cold, stock parity (M-FRS-1..3)"
                    .into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<St>) -> Result<App, Failure> {
        let dir = Path::new(&ctx.host.data_dir).join("frs_frames");
        std::fs::create_dir_all(&dir).map_err(|e| Failure::assert("open@mkdir", e.to_string()))?;
        let warm = Daemon::start(&ctx.host, DaemonOpts::direct("frs-warm"))?;
        let mut warm_c = warm.client()?;
        warm_c
            .call(
                "session.reset",
                json!({"width": 48, "height": 36, "clear_snapshots": true}),
            )?
            .expect_ok("open@reset")?;
        warm_c
            .call("script.run", json!({"code": INIT_SCENE}))?
            .expect_ok("open@scene")?;
        let cold = Daemon::start(&ctx.host, DaemonOpts::direct("frs-cold"))?;
        let cold_c = cold.client()?;
        ctx.state.bug = ctx.bug.clone();
        Ok(App {
            warm,
            warm_c,
            cold,
            cold_c,
            dir,
            seq: 0,
        })
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.warm, &mut app.cold]
    }

    fn choices(&self, _app: &App, _ctx: &Ctx<St>) -> Vec<Choice<Op>> {
        vec![
            Choice::generated(
                "set_style",
                op(
                    "SetStyle",
                    vec![
                        ("thickness", g::int(1, 6)),
                        ("caps", g::int(0, 2)),
                        ("chaining", g::int(0, 2)),
                        ("same_object", g::boolean()),
                        ("dashed", g::boolean()),
                        ("sort_key", g::int(0, 4)),
                        ("sort_rev", g::boolean()),
                        ("color_rgb", g::array(g::int(0, 10)).min_len(3).max_len(3)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "color_mod",
                op(
                    "AddColorMod",
                    vec![
                        ("kind", g::int(0, 7)),
                        ("blend", g::int(0, 5)),
                        ("influence", g::int(1, 10)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "alpha_mod",
                op(
                    "AddAlphaMod",
                    vec![
                        ("kind", g::int(0, 7)),
                        ("invert", g::boolean()),
                        ("influence", g::int(1, 10)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "thickness_mod",
                op(
                    "AddThicknessMod",
                    vec![
                        ("kind", g::int(0, 8)),
                        ("influence", g::int(1, 10)),
                        ("vmin", g::int(1, 3)),
                        ("vmax", g::int(3, 6)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "geom_mod",
                op(
                    "AddGeomMod",
                    vec![("kind", g::int(0, 11)), ("param", g::int(1, 5))],
                ),
            )
            .weight(2),
            Choice::generated("cache", op("ToggleCache", vec![("enabled", g::boolean())]))
                .weight(1),
            Choice::generated(
                "render_check",
                op("RenderCheck", vec![("compare_stock", g::boolean())]),
            )
            .weight(3),
        ]
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<St>) -> Result<Value, Failure> {
        let ensure_ls = r#"
            const fs = C.view_layer.freestyle_settings;
            if (fs.linesets.length === 0) {
                fs.linesets.new('LS');
            }
            if (!fs.linesets[0].linestyle) {
                fs.linesets[0].linestyle = D.linestyles.new('ST');
            }
            const st = fs.linesets[0].linestyle;
        "#;
        match action {
            Op::SetStyle {
                thickness,
                caps,
                chaining,
                same_object,
                dashed,
                sort_key,
                sort_rev,
                color_rgb,
            } => {
                let caps_s = ["BUTT", "ROUND", "SQUARE"][caps % 3];
                let (use_ch, ch_s) = match chaining % 3 {
                    0 => (false, "PLAIN"),
                    1 => (true, "PLAIN"),
                    _ => (true, "SKETCHY"),
                };
                let (use_sort, sk_s) = match sort_key % 5 {
                    0 => (false, "DISTANCE_FROM_CAMERA"),
                    1 => (true, "DISTANCE_FROM_CAMERA"),
                    2 => (true, "2D_LENGTH"),
                    3 => (true, "PROJECTED_X"),
                    _ => (true, "PROJECTED_Y"),
                };
                let code = format!(
                    "{ensure_ls}\n\
                     st.thickness = {thickness};\n\
                     st.caps = '{caps_s}';\n\
                     st.use_chaining = {use_ch}; st.chaining = '{ch_s}'; st.use_same_object = {same_object};\n\
                     st.rounds = 2;\n\
                     st.use_dashed_line = {dashed}; st.dash1 = 6; st.gap1 = 4;\n\
                     st.use_sorting = {use_sort}; st.sort_key = '{sk_s}'; st.sort_order = '{}';\n\
                     st.color = [{:.2}, {:.2}, {:.2}];\n\
                     return true;",
                    if sort_rev { "REVERSE" } else { "DEFAULT" },
                    color_rgb[0] as f64 / 10.0,
                    color_rgb[1] as f64 / 10.0,
                    color_rgb[2] as f64 / 10.0,
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@set_style")
            }
            Op::AddColorMod {
                kind,
                blend,
                influence,
            } => {
                let ty = [
                    "ALONG_STROKE",
                    "DISTANCE_FROM_CAMERA",
                    "DISTANCE_FROM_OBJECT",
                    "MATERIAL",
                    "TANGENT",
                    "NOISE",
                    "CREASE_ANGLE",
                    "CURVATURE_3D",
                ][kind % 8];
                let bl = ["MIX", "ADD", "MULTIPLY", "SCREEN", "SUBTRACT", "OVERLAY"][blend % 6];
                let infl = influence as f64 / 10.0;
                let extra = match ty {
                    "DISTANCE_FROM_OBJECT" => {
                        "m.target = D.objects.get('Tgt'); m.range_min = 0.5; m.range_max = 4.0;"
                    }
                    "DISTANCE_FROM_CAMERA" => "m.range_min = 3.0; m.range_max = 8.0;",
                    "NOISE" => "m.seed = 42; m.period = 15.0; m.amplitude = 0.8;",
                    _ => "",
                };
                let code = format!(
                    "{ensure_ls}\n\
                     if (st.color_modifiers.length < 4) {{\n\
                       const m = st.color_modifiers.new('c', '{ty}');\n\
                       m.blend = '{bl}'; m.influence = {infl};\n\
                       {extra}\n\
                     }}\nreturn true;"
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@color_mod")
            }
            Op::AddAlphaMod {
                kind,
                invert,
                influence,
            } => {
                let ty = [
                    "ALONG_STROKE",
                    "DISTANCE_FROM_CAMERA",
                    "DISTANCE_FROM_OBJECT",
                    "MATERIAL",
                    "TANGENT",
                    "NOISE",
                    "CREASE_ANGLE",
                    "CURVATURE_3D",
                ][kind % 8];
                let infl = influence as f64 / 10.0;
                let extra = match ty {
                    "DISTANCE_FROM_OBJECT" => {
                        "m.target = D.objects.get('Tgt'); m.range_min = 0.5; m.range_max = 4.0;"
                    }
                    "NOISE" => "m.seed = 17; m.period = 15.0; m.amplitude = 0.5;",
                    _ => "",
                };
                let code = format!(
                    "{ensure_ls}\n\
                     if (st.alpha_modifiers.length < 4) {{\n\
                       const m = st.alpha_modifiers.new('a', '{ty}');\n\
                       m.invert = {invert}; m.influence = {infl};\n\
                       {extra}\n\
                     }}\nreturn true;"
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@alpha_mod")
            }
            Op::AddThicknessMod {
                kind,
                influence,
                vmin,
                vmax,
            } => {
                let ty = [
                    "ALONG_STROKE",
                    "DISTANCE_FROM_CAMERA",
                    "DISTANCE_FROM_OBJECT",
                    "MATERIAL",
                    "CALLIGRAPHY",
                    "TANGENT",
                    "NOISE",
                    "CREASE_ANGLE",
                    "CURVATURE_3D",
                ][kind % 9];
                let infl = influence as f64 / 10.0;
                let extra = match ty {
                    "DISTANCE_FROM_OBJECT" => format!(
                        "m.target = D.objects.get('Tgt'); m.value_min = {vmin}; m.value_max = {vmax};"
                    ),
                    "ALONG_STROKE" | "DISTANCE_FROM_CAMERA" | "MATERIAL" => {
                        format!("m.value_min = {vmin}; m.value_max = {vmax};")
                    }
                    "CALLIGRAPHY" | "TANGENT" | "CREASE_ANGLE" | "CURVATURE_3D" => {
                        format!("m.thickness_min = {vmin}; m.thickness_max = {vmax};")
                    }
                    "NOISE" => "m.seed = 11; m.period = 12.0; m.amplitude = 1.0;".to_owned(),
                    _ => String::new(),
                };
                let code = format!(
                    "{ensure_ls}\n\
                     if (st.thickness_modifiers.length < 4) {{\n\
                       const m = st.thickness_modifiers.new('t', '{ty}');\n\
                       m.influence = {infl};\n\
                       {extra}\n\
                     }}\nreturn true;"
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@thick_mod")
            }
            Op::AddGeomMod { kind, param } => {
                let ty = [
                    "SAMPLING",
                    "BEZIER_CURVE",
                    "SIMPLIFICATION",
                    "SINUS_DISPLACEMENT",
                    "SPATIAL_NOISE",
                    "PERLIN_NOISE_1D",
                    "PERLIN_NOISE_2D",
                    "BACKBONE_STRETCHER",
                    "TIP_REMOVER",
                    "POLYGONIZATION",
                    "2D_OFFSET",
                    "2D_TRANSFORM",
                ][kind % 12];
                let extra = match ty {
                    "SAMPLING" => format!("m.sampling = {};", param * 2),
                    "BEZIER_CURVE" | "POLYGONIZATION" => format!("m.error = {param};"),
                    "SIMPLIFICATION" => format!("m.tolerance = {:.2};", param as f64 * 0.25),
                    "SINUS_DISPLACEMENT" => format!("m.wavelength = 12.0; m.amplitude = {param};"),
                    "SPATIAL_NOISE" => {
                        format!("m.amplitude = {param}; m.scale = 10.0; m.use_pure_random = false;")
                    }
                    "PERLIN_NOISE_1D" | "PERLIN_NOISE_2D" => {
                        format!("m.seed = {}; m.amplitude = {param};", param * 7)
                    }
                    "BACKBONE_STRETCHER" => format!("m.backbone_length = {param};"),
                    "TIP_REMOVER" => format!("m.tip_length = {param};"),
                    "2D_OFFSET" => format!("m.start = {param}; m.x = 1.0;"),
                    "2D_TRANSFORM" => {
                        "m.pivot = 'CENTER'; m.scale_x = 1.02; m.angle = 0.03;".to_owned()
                    }
                    _ => String::new(),
                };
                let code = format!(
                    "{ensure_ls}\n\
                     if (st.geometry_modifiers.length < 3) {{\n\
                       const m = st.geometry_modifiers.new('g', '{ty}');\n\
                       {extra}\n\
                     }}\nreturn true;"
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@geom_mod")
            }
            Op::ToggleCache { enabled } => {
                let code = format!(
                    "C.view_layer.freestyle_settings.use_view_map_cache = {enabled}; return true;"
                );
                app.warm_c
                    .call("script.run", json!({"code": code}))?
                    .expect_ok("M-FRS-1@cache")
            }
            Op::RenderCheck { compare_stock } => {
                app.seq += 1;
                let id = app.seq;
                let p1 = app.dir.join(format!("warm1_{id}.png"));
                let p2 = app.dir.join(format!("warm2_{id}.png"));
                let pc = app.dir.join(format!("cold_{id}.png"));
                let blend = app.dir.join(format!("scene_{id}.blend"));

                app.warm_c
                    .call("render.frame", json!({"frame": 1, "path": p1}))?
                    .expect_ok("M-FRS-1@warm1")?;
                if ctx.state.bug.as_deref() == Some(BUG) {
                    app.warm_c
                        .call(
                            "script.run",
                            json!({"code": format!("{ensure_ls} st.thickness += 5.0; return true;")}),
                        )?
                        .expect_ok("plant")?;
                }
                app.warm_c
                    .call("render.frame", json!({"frame": 1, "path": p2}))?
                    .expect_ok("M-FRS-1@warm2")?;
                let img1 = read_rgba(&p1)?;
                let img2 = read_rgba(&p2)?;
                if img1 != img2 {
                    return Err(Failure::assert(
                        "M-FRS-1@determinism",
                        "two consecutive Freestyle renders of the same state differed",
                    ));
                }

                // Warm == Cold
                app.warm_c
                    .call("session.save", json!({"path": blend, "copy": true}))?
                    .expect_ok("M-FRS-2@save")?;
                app.cold_c
                    .call("session.open", json!({"path": blend}))?
                    .expect_ok("M-FRS-2@open")?;
                app.cold_c
                    .call("render.frame", json!({"frame": 1, "path": pc}))?
                    .expect_ok("M-FRS-2@cold")?;
                let img_cold = read_rgba(&pc)?;
                if img2 != img_cold {
                    return Err(Failure::assert(
                        "M-FRS-2@warm-cold",
                        "warm Freestyle render differed from cold render of saved .blend",
                    ));
                }

                // Stock Blender 5.3.0 parity
                if compare_stock && let Some(stock) = stock_blender() {
                    let pref = app.dir.join(format!("stock_{id}_"));
                    let out = Command::new(&stock)
                        // A stock Blender loads its own libs: the harness may put our
                        // no-Python libusd_ms on LD_LIBRARY_PATH, which must not shadow it.
                        .env_remove("LD_LIBRARY_PATH")
                        .env_remove("DYLD_LIBRARY_PATH")
                        .args(["-b", "--factory-startup", "--enable-autoexec"])
                        .arg(&blend)
                        .args(["-E", "CYCLES", "-o"])
                        .arg(format!("{}#", pref.display()))
                        .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
                        .output()
                        .map_err(|e| Failure::assert("M-FRS-3@spawn", e.to_string()))?;
                    let stock_png = PathBuf::from(format!("{}1.png", pref.display()));
                    if !stock_png.is_file() {
                        return Err(Failure::assert(
                            "M-FRS-3@stock-missing",
                            String::from_utf8_lossy(&out.stdout).into_owned(),
                        ));
                    }
                    let img_stock = read_rgba(&stock_png)?;
                    if img_cold != img_stock {
                        let diff_px = img_cold
                            .chunks(4)
                            .zip(img_stock.chunks(4))
                            .filter(|(a, b)| a != b)
                            .count();
                        return Err(Failure::assert(
                            "M-FRS-3@stock-parity",
                            format!("{diff_px} pixels differ from stock Blender 5.3.0"),
                        ));
                    }
                }
                ctx.state.renders += 1;
                Ok(json!({"renders": ctx.state.renders}))
            }
        }
    }
}
