//! Compiled Blender 5.3 driver expression engine (zero Python runtime).
//!
//! Drivers are read from the owning ID's AnimData, compiled once into flat
//! bytecode via [`crate::driver_vm::CompiledExpr`], and evaluated without
//! executing arbitrary Python code. Expressions that genuinely require Python
//! (`bpy`, imports, multi-statement code) record a warning and fall back to the
//! stored `curval`.

use crate::action::Values;
pub use crate::driver_vm::{CompileError, CompiledExpr, EvalError, MAX_EXPRESSION_BYTES};
use anyhow::{Context, bail};
use ba_data_abi::blend::{Endian, Value};
use std::collections::{BTreeSet, HashMap, HashSet, hash_map::Entry};

const FCURVE_MUTED: i64 = 1 << 4;
const FCURVE_MOD_OFF: i64 = 1 << 6;
const FCURVE_DISABLED: i64 = 1 << 10;
const FCURVE_INT_VALUES: i64 = 1 << 11;

const DRIVER_FLAG_USE_SELF: i64 = 1 << 6;

const FMODIFIER_TYPE_GENERATOR: i64 = 1;
const FMODIFIER_TYPE_FN_GENERATOR: i64 = 2;
const FMODIFIER_TYPE_ENVELOPE: i64 = 3;
const FMODIFIER_TYPE_CYCLES: i64 = 4;
const FMODIFIER_TYPE_NOISE: i64 = 5;
const FMODIFIER_TYPE_LIMITS: i64 = 8;
const FMODIFIER_TYPE_STEPPED: i64 = 9;

const FMODIFIER_FLAG_DISABLED: i64 = 1 << 0;
const FMODIFIER_FLAG_MUTED: i64 = 1 << 3;
const FMODIFIER_FLAG_RANGERESTRICT: i64 = 1 << 4;
const FMODIFIER_FLAG_USEINFLUENCE: i64 = 1 << 5;
const FCM_GENERATOR_ADDITIVE: i64 = 1 << 0;
const FCM_LIMIT_XMIN: i64 = 1 << 0;
const FCM_LIMIT_XMAX: i64 = 1 << 1;
const FCM_LIMIT_YMIN: i64 = 1 << 2;
const FCM_LIMIT_YMAX: i64 = 1 << 3;
const FCM_STEPPED_NO_BEFORE: i64 = 1 << 0;
const FCM_STEPPED_NO_AFTER: i64 = 1 << 1;

const CONSTRAINT_OFF: i64 = 1 << 9;
const KEYBLOCK_MUTE: i64 = 1 << 0;
const MODIFIER_MODE_REALTIME: i64 = 1 << 0;
const MODIFIER_MODE_RENDER: i64 = 1 << 1;
const MODIFIER_MODE_EDITMODE: i64 = 1 << 2;
const OB_HIDE_VIEWPORT: i64 = 1 << 0;
const OB_HIDE_RENDER: i64 = 1 << 2;
const VIEW_LAYER_RENDER: i64 = 1 << 0;

const IDP_INT: i32 = 1;
const IDP_FLOAT: i32 = 2;
const IDP_ARRAY: i32 = 5;
const IDP_GROUP: i32 = 6;
const IDP_DOUBLE: i32 = 8;
const IDP_IDPARRAY: i32 = 9;
const IDP_BOOLEAN: i32 = 10;

const DTAR_OPTION_USE_FALLBACK: i64 = 1;

/// All driver channels owned by one ID. Construction compiles and validates
/// every expression once into flat bytecode; evaluation writes the resulting
/// channel values with zero re-parsing.
pub struct Drivers {
    drivers: Vec<Driver>,
    twists: Vec<Twist>,
    /// Animated channels a variable was read from in the file, with the
    /// value read. Blender only writes an animated value that differs from
    /// the stored one, so an equal value leaves the variable as read.
    guards: Vec<((String, i32), f32)>,
    /// Non-fatal warnings for drivers that genuinely require Python (`bpy`,
    /// imports, multi-statement expressions) and fell back to stored `curval`.
    warnings: Vec<String>,
}

struct Twist {
    channel: usize,
    variable: usize,
    bone: String,
    axis: usize,
    constrained_space: bool,
}

struct Driver {
    path: String,
    index: i32,
    remap: Option<ba_data_abi::blend::rig::FCurve>,
    modifiers: Option<DriverModifiers>,
    kind: DriverKind,
    vars: Vec<f64>,
    self_vals: Vec<f64>,
    expr: Option<CompiledExpr>,
}

#[derive(Clone, Copy)]
enum DriverKind {
    Average,
    Python,
    Sum,
    Min,
    Max,
    Stored(f32),
}

impl Drivers {
    /// Read the drivers from `owner`'s AnimData. Muted or disabled driver curves
    /// are skipped as Blender does.
    pub fn read(owner: Value<'_>) -> anyhow::Result<Self> {
        Self::read_inner(owner, None, &mut HashSet::new())
    }

    /// Read the drivers from `owner`'s AnimData, evaluating property, transform,
    /// distance, rotation-difference and context variables at `frame`.
    pub fn read_at(owner: Value<'_>, frame: f32) -> anyhow::Result<Self> {
        Self::read_inner(owner, Some(frame), &mut HashSet::new())
    }

    /// Warnings recorded for expressions that fell back to stored `curval`
    /// because they require the Python runtime.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Yield the `(rna_path, array_index)` pair of every active driver channel.
    pub fn driven_channels(&self) -> impl Iterator<Item = (&str, i32)> {
        self.drivers
            .iter()
            .map(|driver| (driver.path.as_str(), driver.index))
    }

    fn read_inner(
        owner: Value<'_>,
        frame: Option<f32>,
        visited: &mut HashSet<u64>,
    ) -> anyhow::Result<Self> {
        let Some(adt) = owner.follow("adt") else {
            return Ok(Self {
                drivers: Vec::new(),
                twists: Vec::new(),
                guards: Vec::new(),
                warnings: Vec::new(),
            });
        };
        let inserted_owner = frame.is_some() && visited.insert(owner.old());
        let result = Self::read_inner_body(owner, adt, frame, visited);
        if inserted_owner {
            visited.remove(&owner.old());
        }
        result
    }

    fn read_inner_body(
        owner: Value<'_>,
        adt: Value<'_>,
        frame: Option<f32>,
        visited: &mut HashSet<u64>,
    ) -> anyhow::Result<Self> {
        let curves = list_values(adt, "drivers")?;
        let mut drivers = Vec::new();
        let mut twists = Vec::new();
        let mut guards = Vec::new();
        let mut warnings = Vec::new();
        let mut budget = Budget::default();
        for curve in curves {
            let flags = curve.int("flag");
            if flags & (FCURVE_MUTED | FCURVE_DISABLED) != 0 {
                continue;
            }
            let some_driver = curve.follow("driver");
            let driver = some_driver.context("driver FCurve is missing its ChannelDriver")?;
            if driver.ty() != "ChannelDriver" {
                bail!("driver FCurve references an invalid ChannelDriver");
            }
            let path = field_string(curve, &["rna_path", "rna_path_ptr"]);
            if path.is_empty() {
                continue;
            }
            let variables = list_values(driver, "variables")?;
            let mut names = Vec::with_capacity(variables.len() + 1);
            names.push("frame".to_owned());
            let mut vars = Vec::with_capacity(variables.len());
            for variable in variables {
                names.push(variable.string("name").to_owned());
                // TRANSFORMS variable, same armature, local or raw
                // transform space. The axial component is a signed angle,
                // not the Y/X/Z component of an Euler decomposition.
                if variable.int("type") == 3
                    && let Some(target) = variable.field("targets").and_then(|v| v.at(0))
                    && target.ptr("id") == owner.old()
                    && target.int("flag") & 4 != 0
                    && (8..=10).contains(&target.int("rotation_mode"))
                    && target.int("transChan") == target.int("rotation_mode") - 5
                    && !target.string("pchan_name").is_empty()
                {
                    twists.push(Twist {
                        channel: drivers.len(),
                        variable: vars.len(),
                        bone: target.string("pchan_name").to_owned(),
                        axis: (target.int("rotation_mode") - 8) as usize,
                        constrained_space: target.int("flag") & 8 != 0,
                    });
                }
                let mut animated = Vec::new();
                let mut indexed_guard = None;
                let value = read_variable(
                    variable,
                    owner,
                    frame,
                    &mut budget,
                    &mut animated,
                    &mut indexed_guard,
                    visited,
                )?;
                guards.extend(animated.into_iter().map(|path| ((path, 0), value as f32)));
                if let Some((gpath, gidx)) = indexed_guard {
                    guards.push(((gpath, gidx), value as f32));
                }
                vars.push(value);
            }
            let mut kind = match i32::try_from(driver.int("type")).unwrap_or(-1) {
                0 => DriverKind::Average,
                1 => DriverKind::Python,
                2 => DriverKind::Sum,
                3 => DriverKind::Min,
                4 => DriverKind::Max,
                _ => DriverKind::Stored(driver.float("curval")),
            };
            let use_self = driver.int("flag") & DRIVER_FLAG_USE_SELF != 0;
            let mut self_vals = Vec::new();
            let expression = if matches!(&kind, DriverKind::Python) {
                let text = driver.string("expression");
                if text.is_empty() {
                    None
                } else {
                    if text.len() > MAX_EXPRESSION_BYTES {
                        bail!("driver expression exceeds the supported length");
                    }
                    match CompiledExpr::compile_with_self(text, &names, use_self) {
                        Ok(compiled) => {
                            if use_self && !compiled.self_paths().is_empty() {
                                let prefix = self_owner_prefix(&path);
                                self_vals = compiled
                                    .self_paths()
                                    .iter()
                                    .map(|rel| {
                                        let full = join_self_path(prefix, rel);
                                        resolve_self_prop(owner, &full, frame, &mut budget, visited)
                                    })
                                    .collect();
                            }
                            Some(compiled)
                        }
                        Err(CompileError::RequiresPython(reason)) => {
                            warnings.push(format!(
                                "driver on '{path}' requires Python ({reason}); using stored value"
                            ));
                            kind = DriverKind::Stored(driver.float("curval"));
                            None
                        }
                        Err(CompileError::Syntax(message)) => {
                            return Err(anyhow::anyhow!("{message}")).with_context(|| {
                                format!("invalid simple driver expression: {text}")
                            });
                        }
                    }
                }
            } else {
                None
            };
            let index = i32::try_from(curve.int("array_index")).unwrap_or(0);
            let modifiers = DriverModifiers::read(curve);
            let remap = if curve.int("totvert") > 0 {
                let mut remap =
                    ba_data_abi::blend::rig::driver_curve(curve).context("invalid driver remapping curve")?;
                // evaluate_fcurve_ex rounds an integer curve once, after
                // its modifiers, and DriverModifiers owns Cycles evaluation.
                if modifiers.is_some() {
                    remap.flag &= !(FCURVE_INT_VALUES as i32);
                    remap.cycles = None;
                }
                Some(remap)
            } else {
                None
            };
            drivers.push(Driver {
                modifiers,
                remap,
                path,
                index,
                kind,
                vars,
                self_vals,
                expr: expression,
            });
        }
        // A driver targeting another driven bone needs a full dependency
        // schedule. Never substitute a stale action value for that result.
        let driven: HashSet<String> = drivers
            .iter()
            .filter_map(|d| {
                crate::binding::parse_named(&d.path, "pose.bones")
                    .ok()
                    .flatten()
                    .map(|(name, _)| name)
            })
            .collect();
        twists.retain(|t| !driven.contains(&t.bone));
        Ok(Self {
            drivers,
            twists,
            guards,
            warnings,
        })
    }

    /// Evaluate all driver channels for `frame` and write them into `values`.
    pub fn evaluate(&self, frame: f32, values: &mut Values) -> anyhow::Result<()> {
        self.evaluate_with_pose(frame, values, None)
    }

    pub(crate) fn needs_pose(&self) -> bool {
        !self.twists.is_empty()
    }

    /// Whether evaluation has to see every animated channel of the owner.
    pub(crate) fn reads_animation(&self) -> bool {
        !self.guards.is_empty()
    }

    pub(crate) fn evaluate_with_pose(
        &self,
        frame: f32,
        values: &mut Values,
        pose: Option<(&crate::pose::PosePlan, &[crate::armature::Transform])>,
    ) -> anyhow::Result<()> {
        for (key, read) in &self.guards {
            anyhow::ensure!(
                values
                    .get(key)
                    .is_none_or(|value| (*value - *read).abs() <= 1e-4 * read.abs().max(1.0)),
                "driver variable reads the animated pose bone property {}",
                key.0
            );
        }
        let mut targets = self.twists.iter().peekable();
        for (index, driver) in self.drivers.iter().enumerate() {
            let mut vars = std::borrow::Cow::Borrowed(driver.vars.as_slice());
            while let Some(t) = targets.next_if(|t| t.channel == index) {
                if let Some((plan, local)) = pose
                    && let Some(&i) = plan.names().get(&t.bone)
                    && (!t.constrained_space || plan.unconstrained(i))
                {
                    let transform = local[i];
                    let matrix = transform.matrix()?;
                    let angles = crate::constraints::driver_rotation_channels(
                        matrix,
                        transform.rotation_mode,
                        8 + t.axis as i32,
                    )?;
                    vars.to_mut()[t.variable] = f64::from(angles[t.axis]);
                }
            }
            let input = driver.evaluate(frame, &vars);
            let value = if let Some(mods) = &driver.modifiers {
                mods.evaluate_driver_curve(input, driver.remap.as_ref())?
            } else if let Some(remap) = &driver.remap {
                crate::fcurve::evaluate(remap, input)?
            } else {
                input
            };
            anyhow::ensure!(value.is_finite(), "nonfinite driver result");
            values.insert((driver.path.clone(), driver.index), value);
        }
        Ok(())
    }
}

/// Blender 5.3 F-Curve modifier stack for a driver curve (`fmodifier.cc`).
#[derive(Clone, Debug)]
pub(crate) struct DriverModifiers {
    stack: Vec<DriverMod>,
    integer: bool,
}

#[derive(Clone, Debug)]
struct DriverMod {
    flag: i64,
    influence: f32,
    sfra: f32,
    efra: f32,
    blendin: f32,
    blendout: f32,
    kind: DriverModKind,
}

#[derive(Clone, Copy, Debug)]
struct EnvelopePoint {
    min: f32,
    max: f32,
    time: f32,
}

#[derive(Clone, Debug)]
enum DriverModKind {
    Generator {
        mode: i64,
        poly_order: usize,
        coefficients: Vec<f32>,
        additive: bool,
    },
    FnGenerator {
        fn_type: i64,
        amplitude: f32,
        phase_multiplier: f32,
        phase_offset: f32,
        value_offset: f32,
        additive: bool,
    },
    Envelope {
        points: Vec<EnvelopePoint>,
        midval: f32,
        min: f32,
        max: f32,
    },
    Cycles {
        before_mode: i64,
        after_mode: i64,
        before_cycles: i32,
        after_cycles: i32,
    },
    Noise {
        modern: crate::fmodifier::Noise,
        legacy: bool,
    },
    Limits {
        flag: i64,
        xmin: f32,
        xmax: f32,
        ymin: f32,
        ymax: f32,
    },
    Stepped {
        step_size: f32,
        offset: f32,
        start_frame: f32,
        end_frame: f32,
        flag: i64,
    },
}

impl DriverMod {
    fn in_range(&self, evaltime: f32) -> bool {
        self.flag & FMODIFIER_FLAG_RANGERESTRICT == 0
            || (self.sfra <= evaltime && self.efra >= evaltime)
    }

    fn is_active(&self) -> bool {
        self.flag & (FMODIFIER_FLAG_DISABLED | FMODIFIER_FLAG_MUTED) == 0
    }

    fn eval_influence(&self, evaltime: f32) -> f32 {
        let influence = if self.flag & FMODIFIER_FLAG_USEINFLUENCE != 0 {
            self.influence
        } else {
            1.0
        };
        if self.flag & FMODIFIER_FLAG_RANGERESTRICT != 0 {
            if evaltime < self.sfra || evaltime > self.efra {
                return 0.0;
            }
            if self.blendin != 0.0 && evaltime <= self.sfra + self.blendin {
                return influence * (evaltime - self.sfra) / self.blendin;
            }
            if self.blendout != 0.0 && evaltime >= self.efra - self.blendout {
                return influence * (self.efra - evaltime) / self.blendout;
            }
        }
        influence
    }
}

impl DriverModifiers {
    pub(crate) fn read(curve: Value<'_>) -> Option<Self> {
        if curve.int("flag") & FCURVE_MOD_OFF != 0 {
            return None;
        }
        let mut stack = Vec::new();
        for modifier in list_values(curve, "modifiers").ok()? {
            if modifier.ty() != "FModifier" {
                return None;
            }
            let flag = modifier.int("flag");
            let mtype = modifier.int("type");
            let influence = modifier.float("influence");
            let sfra = modifier.float("sfra");
            let efra = modifier.float("efra");
            let blendin = modifier.float("blendin");
            let blendout = modifier.float("blendout");
            let Some(data) = modifier.follow("data") else {
                continue;
            };
            let kind = match mtype {
                FMODIFIER_TYPE_GENERATOR if data.ty() == "FMod_Generator" => {
                    let mode = data.int("mode");
                    if mode != 0 && mode != 1 {
                        return None;
                    }
                    let count = usize::try_from(data.int("arraysize")).ok()?;
                    let raw = data.data("coefficients").unwrap_or_default();
                    if raw.len() < count.checked_mul(4)? {
                        return None;
                    }
                    let endian = data.header().endian;
                    let coefficients: Vec<f32> = raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .take(count)
                        .map(|chunk| endian.f32(*chunk))
                        .collect();
                    if coefficients.iter().any(|c| !c.is_finite()) {
                        return None;
                    }
                    let poly_order = usize::try_from(data.int("poly_order").max(0)).ok()?;
                    DriverModKind::Generator {
                        mode,
                        poly_order,
                        coefficients,
                        additive: data.int("flag") & FCM_GENERATOR_ADDITIVE != 0,
                    }
                }
                FMODIFIER_TYPE_FN_GENERATOR if data.ty() == "FMod_FunctionGenerator" => {
                    DriverModKind::FnGenerator {
                        fn_type: data.int("type"),
                        amplitude: data.float("amplitude"),
                        phase_multiplier: data.float("phase_multiplier"),
                        phase_offset: data.float("phase_offset"),
                        value_offset: data.float("value_offset"),
                        additive: data.int("flag") & FCM_GENERATOR_ADDITIVE != 0,
                    }
                }
                FMODIFIER_TYPE_ENVELOPE if data.ty() == "FMod_Envelope" => {
                    let totvert = usize::try_from(data.int("totvert").max(0)).ok()?;
                    let mut points = Vec::with_capacity(totvert);
                    if totvert > 0 {
                        for item in data.array("data").take(totvert) {
                            points.push(EnvelopePoint {
                                min: item.float("min"),
                                max: item.float("max"),
                                time: item.float("time"),
                            });
                        }
                    }
                    DriverModKind::Envelope {
                        points,
                        midval: data.float("midval"),
                        min: data.float("min"),
                        max: data.float("max"),
                    }
                }
                FMODIFIER_TYPE_CYCLES if data.ty() == "FMod_Cycles" => DriverModKind::Cycles {
                    before_mode: data.int("before_mode"),
                    after_mode: data.int("after_mode"),
                    before_cycles: data.int("before_cycles") as i32,
                    after_cycles: data.int("after_cycles") as i32,
                },
                FMODIFIER_TYPE_NOISE if data.ty() == "FMod_Noise" => DriverModKind::Noise {
                    modern: crate::fmodifier::Noise {
                        flag: i32::try_from(flag).ok()?,
                        influence,
                        sfra,
                        efra,
                        blendin,
                        blendout,
                        size: data.float("size"),
                        strength: data.float("strength"),
                        phase: data.float("phase"),
                        offset: data.float("offset"),
                        roughness: data.float("roughness"),
                        lacunarity: data.float("lacunarity"),
                        depth: i16::try_from(data.int("depth")).ok()?,
                        modification: i16::try_from(data.int("modification")).ok()?,
                    },
                    legacy: data.int("legacy_noise") != 0,
                },
                FMODIFIER_TYPE_LIMITS if data.ty() == "FMod_Limits" => DriverModKind::Limits {
                    flag: data.int("flag"),
                    xmin: data.float("rect.xmin"),
                    xmax: data.float("rect.xmax"),
                    ymin: data.float("rect.ymin"),
                    ymax: data.float("rect.ymax"),
                },
                FMODIFIER_TYPE_STEPPED if data.ty() == "FMod_Stepped" => DriverModKind::Stepped {
                    step_size: data.float("step_size"),
                    offset: data.float("offset"),
                    start_frame: data.float("start_frame"),
                    end_frame: data.float("end_frame"),
                    flag: data.int("flag"),
                },
                _ => return None,
            };
            if flag & FMODIFIER_FLAG_USEINFLUENCE != 0 && !influence.is_finite() {
                return None;
            }
            stack.push(DriverMod {
                flag,
                influence,
                sfra,
                efra,
                blendin,
                blendout,
                kind,
            });
        }
        (!stack.is_empty()).then_some(Self {
            stack,
            integer: curve.int("flag") & FCURVE_INT_VALUES != 0,
        })
    }

    /// Mirrors Blender's `evaluate_fcurve_driver` + `evaluate_fcurve_ex`.
    pub(crate) fn from_noise(noise: Vec<crate::fmodifier::Noise>) -> Self {
        Self {
            stack: noise
                .into_iter()
                .map(|n| DriverMod {
                    flag: i64::from(n.flag),
                    influence: n.influence,
                    sfra: n.sfra,
                    efra: n.efra,
                    blendin: n.blendin,
                    blendout: n.blendout,
                    kind: DriverModKind::Noise {
                        modern: n,
                        legacy: false,
                    },
                })
                .collect(),
            integer: false,
        }
    }

    pub(crate) fn as_noise(&self) -> Option<Vec<crate::fmodifier::Noise>> {
        let mut out = Vec::with_capacity(self.stack.len());
        for m in &self.stack {
            match &m.kind {
                DriverModKind::Noise {
                    modern,
                    legacy: false,
                } => out.push(*modern),
                _ => return None,
            }
        }
        (!out.is_empty()).then_some(out)
    }

    pub(crate) fn evaluate_fcurve(
        &self,
        curve: &ba_data_abi::blend::rig::FCurve,
        frame: f32,
    ) -> anyhow::Result<f32> {
        if curve.cycles.is_some() {
            let mut bare = curve.clone();
            bare.cycles = None;
            self.evaluate_driver_curve(frame, Some(&bare))
        } else {
            self.evaluate_driver_curve(frame, Some(curve))
        }
    }

    fn evaluate_driver_curve(
        &self,
        evaltime: f32,
        remap: Option<&ba_data_abi::blend::rig::FCurve>,
    ) -> anyhow::Result<f32> {
        let mut cvalue = 0.0f32;
        if remap.is_none() {
            let do_linear = self.stack.iter().all(|m| m.in_range(evaltime));
            if do_linear {
                cvalue = evaltime;
            }
        }
        // Reverse-order time modifier pass (`evaluate_time_fmodifiers`).
        let mut devaltime = evaltime;
        let mut cycyofs = vec![0.0f32; self.stack.len()];
        for (idx, m) in self.stack.iter().enumerate().rev() {
            if !m.in_range(devaltime) || !m.is_active() {
                continue;
            }
            let ntime = match &m.kind {
                DriverModKind::Limits {
                    flag, xmin, xmax, ..
                } => {
                    if flag & FCM_LIMIT_XMIN != 0 && devaltime < *xmin {
                        *xmin
                    } else if flag & FCM_LIMIT_XMAX != 0 && devaltime > *xmax {
                        *xmax
                    } else {
                        devaltime
                    }
                }
                DriverModKind::Stepped {
                    step_size,
                    offset,
                    start_frame,
                    end_frame,
                    flag,
                } => {
                    if *step_size == 0.0
                        || (flag & FCM_STEPPED_NO_BEFORE != 0 && devaltime < *start_frame)
                        || (flag & FCM_STEPPED_NO_AFTER != 0 && devaltime > *end_frame)
                    {
                        devaltime
                    } else {
                        let snap = ((devaltime - *offset) / *step_size) as i32;
                        (snap as f32) * *step_size + *offset
                    }
                }
                DriverModKind::Cycles {
                    before_mode,
                    after_mode,
                    before_cycles,
                    after_cycles,
                } => {
                    if idx != 0 {
                        continue;
                    }
                    let (nt, ofs) = eval_cycles_time(
                        remap,
                        devaltime,
                        *before_mode,
                        *after_mode,
                        *before_cycles,
                        *after_cycles,
                    );
                    cycyofs[idx] = ofs;
                    nt
                }
                _ => continue,
            };
            let inf = m.eval_influence(devaltime);
            devaltime = inf * ntime + (1.0 - inf) * devaltime;
        }

        if let Some(curve) = remap {
            cvalue = crate::fcurve::evaluate(curve, devaltime)?;
        }

        // Forward-order value modifier pass (`evaluate_value_fmodifiers`).
        for (idx, m) in self.stack.iter().enumerate() {
            if !m.in_range(devaltime) || !m.is_active() {
                continue;
            }
            let mut nval = cvalue;
            match &m.kind {
                DriverModKind::Generator {
                    mode,
                    poly_order,
                    coefficients,
                    additive,
                } => {
                    if *poly_order == 0 {
                        continue;
                    }
                    let val = if *mode == 0 {
                        let mut power = 1.0f32;
                        let mut sum = 0.0f32;
                        for (i, c) in coefficients.iter().enumerate() {
                            if i != 0 {
                                power *= devaltime;
                            }
                            sum += c * power;
                        }
                        sum
                    } else {
                        let mut prod = 1.0f32;
                        for i in 0..*poly_order {
                            if let (Some(&a), Some(&b)) =
                                (coefficients.get(2 * i), coefficients.get(2 * i + 1))
                            {
                                prod *= a * devaltime + b;
                            }
                        }
                        prod
                    };
                    nval = if *additive { cvalue + val } else { val };
                }
                DriverModKind::FnGenerator {
                    fn_type,
                    amplitude,
                    phase_multiplier,
                    phase_offset,
                    value_offset,
                    additive,
                } => {
                    let arg = f64::from(*phase_multiplier * devaltime + *phase_offset);
                    let fval: Option<f64> = match *fn_type {
                        0 => Some(arg.sin()),
                        1 => Some(arg.cos()),
                        2 => {
                            let rem = (arg - std::f64::consts::FRAC_PI_2) % std::f64::consts::PI;
                            if rem.abs() < 1e-6 {
                                None
                            } else {
                                Some(arg.tan())
                            }
                        }
                        3 => (arg > 0.0).then(|| arg.sqrt()),
                        4 => (arg > 1.0).then(|| arg.ln()),
                        5 => Some(if arg.abs() < 1e-4 {
                            1.0
                        } else {
                            arg.sin() / arg
                        }),
                        _ => continue,
                    };
                    match fval {
                        Some(y) => {
                            let val = *amplitude * (y as f32) + *value_offset;
                            nval = if *additive { cvalue + val } else { val };
                        }
                        None => {
                            if !*additive {
                                nval = 0.0;
                            }
                        }
                    }
                }
                DriverModKind::Envelope {
                    points,
                    midval,
                    min: ref_min,
                    max: ref_max,
                } => {
                    let Some(first) = points.first() else {
                        continue;
                    };
                    let last = points.last().unwrap();
                    let (mut emin, mut emax) = (0.0f32, 0.0f32);
                    if first.time >= devaltime {
                        emin = first.min;
                        emax = first.max;
                    } else if last.time <= devaltime {
                        emin = last.min;
                        emax = last.max;
                    } else {
                        for pair in points.windows(2) {
                            let (p0, p1) = (pair[0], pair[1]);
                            if p0.time <= devaltime && p1.time >= devaltime {
                                let diff = p1.time - p0.time;
                                if diff != 0.0 {
                                    let afac = (devaltime - p0.time) / diff;
                                    let bfac = (p1.time - devaltime) / diff;
                                    emin = bfac * p0.min + afac * p1.min;
                                    emax = bfac * p0.max + afac * p1.max;
                                } else {
                                    emin = p0.min;
                                    emax = p0.max;
                                }
                                break;
                            }
                        }
                    }
                    let span = *ref_max - *ref_min;
                    if span != 0.0 {
                        let fac = (cvalue - (*midval + *ref_min)) / span;
                        nval = emin + fac * (emax - emin);
                    }
                }
                DriverModKind::Cycles { .. } => {
                    nval = cvalue + cycyofs[idx];
                }
                DriverModKind::Noise { modern, legacy } => {
                    if *legacy {
                        let noise = crate::driver_noise::legacy_fmod_turbulence(
                            modern.size,
                            devaltime - modern.offset,
                            modern.phase,
                            0.0,
                            i32::from(modern.depth),
                        );
                        nval = match modern.modification {
                            1 => cvalue + noise * modern.strength,
                            2 => cvalue - noise * modern.strength,
                            3 => cvalue * noise * modern.strength,
                            _ => cvalue + (noise - 0.5) * modern.strength,
                        };
                    } else {
                        nval = modern.value(cvalue, devaltime);
                    }
                }
                DriverModKind::Limits {
                    flag, ymin, ymax, ..
                } => {
                    if flag & FCM_LIMIT_YMIN != 0 && nval < *ymin {
                        nval = *ymin;
                    }
                    if flag & FCM_LIMIT_YMAX != 0 && nval > *ymax {
                        nval = *ymax;
                    }
                }
                DriverModKind::Stepped { .. } => continue,
            }
            let inf = m.eval_influence(devaltime);
            cvalue = inf * nval + (1.0 - inf) * cvalue;
        }
        if self.integer {
            cvalue = (cvalue + 0.5).floor();
        }
        Ok(cvalue)
    }
}

fn eval_cycles_time(
    remap: Option<&ba_data_abi::blend::rig::FCurve>,
    mut evaltime: f32,
    before_mode: i64,
    after_mode: i64,
    before_cycles: i32,
    after_cycles: i32,
) -> (f32, f32) {
    let Some(curve) = remap else {
        return (evaltime, 0.0);
    };
    let (Some(first), Some(last)) = (curve.keyframes.first(), curve.keyframes.last()) else {
        return (evaltime, 0.0);
    };
    let (firstkey, lastkey) = (first.co, last.co);
    let (side, mode, cycles, ofs) = if evaltime < firstkey[0] && before_mode != 0 {
        (-1i32, before_mode, before_cycles, firstkey[0])
    } else if evaltime > lastkey[0] && after_mode != 0 {
        (1i32, after_mode, after_cycles, lastkey[0])
    } else {
        return (evaltime, 0.0);
    };
    let cycdx = lastkey[0] - firstkey[0];
    let cycdy = lastkey[1] - firstkey[1];
    if cycdx == 0.0 {
        return (evaltime, 0.0);
    }
    let cycle = f64::from(side) * (f64::from(evaltime) - f64::from(ofs)) / f64::from(cycdx);
    let cyct = (evaltime - ofs) % cycdx;
    if cycles != 0 && cycle > f64::from(cycles) {
        return (evaltime, 0.0);
    }
    let mut cycyofs = 0.0f32;
    if mode == 2 {
        cycyofs = if side < 0 {
            ((evaltime - ofs) / cycdx).floor()
        } else {
            ((evaltime - ofs) / cycdx).ceil()
        } * cycdy;
    }
    if cyct == 0.0 {
        evaltime = if side == 1 { lastkey[0] } else { firstkey[0] };
        if mode == 3 && (cycle as i32) % 2 != 0 {
            evaltime = if side == 1 { firstkey[0] } else { lastkey[0] };
        }
    } else if mode == 3 && ((cycle + 1.0) as i32) % 2 != 0 {
        evaltime = if side < 0 {
            firstkey[0] - cyct
        } else {
            lastkey[0] - cyct
        };
    } else {
        evaltime = firstkey[0] + cyct;
    }
    if evaltime < firstkey[0] {
        evaltime += cycdx;
    }
    (evaltime, cycyofs)
}

fn self_owner_prefix(driven_path: &str) -> &str {
    let bytes = driven_path.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    let mut last_dot = None;
    let mut last_bracket = None;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => in_quote = Some(b),
            b'.' => last_dot = Some(i),
            b'[' => last_bracket = Some(i),
            _ => {}
        }
    }
    if driven_path.ends_with(']')
        && let Some(lb) = last_bracket
        && last_dot.is_none_or(|d| lb > d)
    {
        return &driven_path[..lb];
    }
    match last_dot {
        Some(d) => &driven_path[..d],
        None => "",
    }
}

fn join_self_path(prefix: &str, rel: &str) -> String {
    if prefix.is_empty() {
        rel.to_owned()
    } else if rel.starts_with('[') {
        format!("{prefix}{rel}")
    } else {
        format!("{prefix}.{rel}")
    }
}

fn resolve_self_prop(
    owner: Value<'_>,
    full_path: &str,
    frame: Option<f32>,
    budget: &mut Budget,
    visited: &mut HashSet<u64>,
) -> f64 {
    if let Some(f) = frame {
        return resolve_single_prop_at(owner, full_path, f, budget, visited).unwrap_or(0.0);
    }
    if let Some(segments) = parse_rna_path(full_path)
        && pose_bone_property(&segments).is_some()
    {
        let _ = budget.pose_properties(owner);
    }
    if let Ok(PropValue::Number(v)) = resolve_custom_property(owner, full_path, budget) {
        return v;
    }
    if let Some((v, _)) = resolve_builtin_rna(owner, full_path) {
        return v;
    }
    resolve_static_rna(owner, full_path).unwrap_or(0.0)
}

impl Driver {
    fn evaluate(&self, frame: f32, vars: &[f64]) -> f32 {
        match self.kind {
            DriverKind::Python => match &self.expr {
                Some(expr) => expr.eval_f32(f64::from(frame), vars, &self.self_vals),
                None => 0.0,
            },
            DriverKind::Average => mode_sum(vars, true),
            DriverKind::Sum => mode_sum(vars, false),
            DriverKind::Min => mode_min_max(vars, false),
            DriverKind::Max => mode_min_max(vars, true),
            DriverKind::Stored(value) => value,
        }
    }
}

fn field_string(value: Value<'_>, fields: &[&str]) -> String {
    for field in fields {
        if value.field(field).is_some() {
            return value.string(field).to_owned();
        }
    }
    String::new()
}

fn list_first<'a>(owner: Value<'a>, list: &str) -> Option<Value<'a>> {
    let first = format!("{list}.first");
    if owner.field(&first).is_some() {
        if owner.ptr(&first) == 0 {
            return None;
        }
        return owner.follow(&first);
    }
    let first_ = format!("{list}.first_");
    if owner.field(&first_).is_some() && owner.ptr(&first_) != 0 {
        return owner.follow(&first_);
    }
    None
}

fn has_list_field(owner: Value<'_>, list: &str) -> bool {
    let first = format!("{list}.first");
    if owner.field(&first).is_some() {
        return true;
    }
    let first_ = format!("{list}.first_");
    owner.field(&first_).is_some()
}

fn list_values<'a>(owner: Value<'a>, list: &str) -> anyhow::Result<Vec<Value<'a>>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut current = list_first(owner, list);
    while let Some(item) = current {
        if !seen.insert((item.old(), item.offset())) {
            bail!("cyclic list in {list}");
        }
        let next = if item.ptr("next") == 0 {
            None
        } else {
            let link = item.follow("next");
            Some(link.context("invalid list link")?)
        };
        out.push(item);
        current = next;
    }
    Ok(out)
}

#[derive(Default)]
struct Budget {
    /// Pose channel properties per target ID (file and block address).
    poses: HashMap<(usize, u64), Option<PoseProperties>>,
    /// Animated pose bone properties per action, read once and shared by
    /// every ID the action is assigned to.
    actions: HashMap<(usize, u64), ActionCurves>,
}

/// Bone and key of a pose bone custom property.
type Property = (String, String);

/// The pose bone properties the curves of one action write.
#[derive(Default)]
struct ActionCurves {
    /// Paths of the curves on a property itself.
    animated: HashMap<Property, BTreeSet<String>>,
    /// Properties animated below the value.
    unsupported: HashSet<Property>,
}

/// What `pose.bones["bone"]["key"]` paths of one ID resolve through.
#[derive(Default)]
struct PoseProperties {
    /// Address of each pose channel's property group, by bone name.
    groups: HashMap<String, u64>,
    /// The actions of the ID's animation, each once.
    actions: Vec<(usize, u64)>,
    /// Properties whose curves a variable has already asked for.
    guarded: HashSet<Property>,
    /// Properties a driver of the ID writes.
    unsupported: HashSet<Property>,
}

/// The bone and key of a `pose.bones["bone"]["key"]...` path.
fn pose_bone_property(segments: &[PathSegment]) -> Option<(&str, &str)> {
    match segments {
        [
            PathSegment::Member(pose),
            PathSegment::Member(bones),
            PathSegment::Key(bone),
            PathSegment::Key(key),
            ..,
        ] if pose == "pose" && bones == "bones" => Some((bone, key)),
        _ => None,
    }
}

fn file_key(value: Value<'_>) -> (usize, u64) {
    (std::ptr::from_ref(value.file()) as usize, value.old())
}

impl Budget {
    /// Index the pose channels of `id` once, charging every channel, and
    /// collect the pose bone properties its animation writes. `None` when
    /// the ID has no pose.
    fn pose_properties(&mut self, id: Value<'_>) -> anyhow::Result<Option<&mut PoseProperties>> {
        let key = file_key(id);
        if !self.poses.contains_key(&key) {
            let properties = self.read_pose_properties(id)?;
            self.poses.insert(key, properties);
        }
        Ok(self.poses.get_mut(&key).and_then(Option::as_mut))
    }

    fn read_pose_properties(&mut self, id: Value<'_>) -> anyhow::Result<Option<PoseProperties>> {
        let Some(pose) = id.follow("pose") else {
            return Ok(None);
        };
        let mut properties = PoseProperties::default();
        for channel in list_values(pose, "chanbase")? {
            properties
                .groups
                .entry(channel.string("name").to_owned())
                .or_insert(channel.ptr("prop"));
        }
        let Some(adt) = id.follow("adt") else {
            return Ok(Some(properties));
        };
        // The property a path writes, and whether it is the value itself.
        let written = |path: &str| {
            let segments = parse_rna_path(path)?;
            let (bone, key) = pose_bone_property(&segments)?;
            Some(((bone.to_owned(), key.to_owned()), segments.len() == 4))
        };
        for curve in list_values(adt, "drivers")? {
            let path = field_string(curve, &["rna_path", "rna_path_ptr"]);
            properties
                .unsupported
                .extend(written(&path).map(|(property, _)| property));
        }
        let data = ba_data_abi::blend::rig::anim_data(adt).context("invalid animation data")?;
        let strips = data.tracks.iter().flat_map(|track| &track.strips);
        let actions = [data.action, adt.ptr("tmpact")]
            .into_iter()
            .chain(strips.map(|strip| strip.action));
        let mut seen = HashSet::new();
        for old in actions.filter(|&old| old != 0) {
            let source = id
                .file()
                .get(old)
                .context("missing action of a driver target")?;
            if !seen.insert(file_key(source)) {
                continue;
            }
            properties.actions.push(file_key(source));
            if let Entry::Vacant(entry) = self.actions.entry(file_key(source)) {
                let action = ba_data_abi::blend::rig::action(source)
                    .context("unreadable action of a driver target")?;
                let mut curves = ActionCurves::default();
                for curve in action.all_fcurves() {
                    let Some((property, value)) = written(curve.path()) else {
                        continue;
                    };
                    if value && curve.array_index == 0 {
                        let paths = curves.animated.entry(property).or_default();
                        paths.insert(curve.path().to_owned());
                    } else {
                        curves.unsupported.insert(property);
                    }
                }
                entry.insert(curves);
            }
        }
        Ok(Some(properties))
    }

    /// Whether something animates `property` of the ID behind `id` that
    /// cannot be followed, and the action curves on the property itself.
    fn animation<'a>(
        &'a self,
        id: (usize, u64),
        property: &'a Property,
    ) -> (bool, impl Iterator<Item = &'a String>) {
        let properties = self.poses.get(&id).and_then(Option::as_ref);
        let actions = properties.map_or(&[][..], |p| &p.actions);
        let curves = || actions.iter().filter_map(|key| self.actions.get(key));
        let unsupported = properties.is_some_and(|p| p.unsupported.contains(property))
            || curves().any(|c| c.unsupported.contains(property));
        let paths = curves().filter_map(move |c| c.animated.get(property));
        (unsupported, paths.flatten())
    }
}

fn prop_type(prop: Value<'_>) -> i32 {
    i32::try_from(prop.int("type")).unwrap_or(-1)
}

fn property_number(prop: Value<'_>) -> Option<f64> {
    if prop.ty() != "IDProperty" {
        return None;
    }
    match prop_type(prop) {
        IDP_INT => Some((prop.int("data.val") as i32 as f32) as f64),
        IDP_FLOAT => Some(prop.float("data.val") as f64),
        IDP_DOUBLE => scalar_double(prop).map(|value| (value as f32) as f64),
        IDP_BOOLEAN => Some(if prop.int("data.val") != 0 { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn scalar_double(prop: Value<'_>) -> Option<f64> {
    let data = prop.field("data")?;
    let val = data.field("val")?;
    let offset = val.offset().checked_sub(data.offset())?;
    let bytes = data.bytes().get(offset..offset + 8)?;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(bytes);
    Some(f64::from_bits(prop.header().endian.u64(raw)))
}

fn array_len(prop: Value<'_>) -> Result<usize, ()> {
    let len = prop.int("len");
    if len < 0 {
        return Err(());
    }
    let len = usize::try_from(len).map_err(|_| ())?;
    Ok(len)
}

fn pointer_at(bytes: &[u8], index: usize, pointer_size: usize, endian: Endian) -> Option<u64> {
    let start = index.checked_mul(pointer_size)?;
    let chunk = bytes.get(start..start + pointer_size)?;
    match pointer_size {
        4 => Some(endian.u32(chunk.try_into().ok()?) as u64),
        _ => Some(endian.u64(chunk.try_into().ok()?)),
    }
}

fn scalar_array_element(prop: Value<'_>, index: usize) -> Result<Option<f64>, ()> {
    let len = array_len(prop)?;
    if index >= len {
        return Err(());
    }
    let subtype = i32::try_from(prop.int("subtype")).unwrap_or(-1);
    let element_size = match subtype {
        IDP_INT | IDP_FLOAT => 4,
        IDP_DOUBLE => 8,
        IDP_BOOLEAN => 1,
        _ => return Ok(None),
    };
    let data = prop.data("data.pointer").ok_or(())?;
    let start = index.checked_mul(element_size).ok_or(())?;
    let bytes = data.get(start..start + element_size).ok_or(())?;
    let endian = prop.header().endian;
    let value = match subtype {
        IDP_INT => {
            let raw: [u8; 4] = bytes.try_into().map_err(|_| ())?;
            ((endian.u32(raw) as i32) as f32) as f64
        }
        IDP_FLOAT => {
            let raw: [u8; 4] = bytes.try_into().map_err(|_| ())?;
            endian.f32(raw) as f64
        }
        IDP_DOUBLE => {
            let raw: [u8; 8] = bytes.try_into().map_err(|_| ())?;
            let value = f64::from_bits(endian.u64(raw));
            (value as f32) as f64
        }
        IDP_BOOLEAN => {
            if bytes[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

fn id_array_group_item<'a>(prop: Value<'a>, index: usize) -> Result<Option<Value<'a>>, ()> {
    let len = array_len(prop)?;
    if index >= len {
        return Err(());
    }
    let bytes = prop.data("data.pointer").ok_or(())?;
    let old = pointer_at(
        bytes,
        index,
        prop.header().pointer_size,
        prop.header().endian,
    )
    .ok_or(())?;
    if old == 0 {
        return Ok(None);
    }
    prop.get(old)
        .filter(|child| child.ty() == "IDProperty")
        .map(Some)
        .ok_or(())
}

fn idparray_item<'a>(prop: Value<'a>, index: usize) -> Result<Option<Value<'a>>, ()> {
    let len = array_len(prop)?;
    if index >= len {
        return Err(());
    }
    prop.array("data.pointer")
        .nth(index)
        .filter(|child| child.ty() == "IDProperty")
        .map(Some)
        .ok_or(())
}

fn packed_group_child<'a>(group: Value<'a>, name: &str) -> Option<Value<'a>> {
    let declared = group.int("len");
    if declared > 0
        && let Some(bytes) = group
            .ptr("data.pointer")
            .checked_add(0)
            .filter(|&p| p != 0)
            .and_then(|_| group.data("data.pointer"))
    {
        let pointer_size = group.header().pointer_size;
        let available = bytes.len() / pointer_size;
        let requested = usize::try_from(declared).unwrap_or(usize::MAX);
        let count = requested.min(available);
        for index in 0..count {
            let Some(old) = pointer_at(bytes, index, pointer_size, group.header().endian) else {
                break;
            };
            if old == 0 {
                continue;
            }
            if let Some(child) = group.get(old)
                && child.ty() == "IDProperty"
                && child.string("name") == name
            {
                return Some(child);
            }
        }
    }
    let limit = if declared > 0 {
        usize::try_from(declared).unwrap_or(usize::MAX)
    } else {
        usize::MAX
    };
    group
        .array("data.pointer")
        .take(limit)
        .find(|child| child.ty() == "IDProperty" && child.string("name") == name)
}

fn find_group_child<'a>(group: Value<'a>, name: &str) -> Option<Value<'a>> {
    if group.ty() != "IDProperty" || prop_type(group) != IDP_GROUP {
        return None;
    }
    if has_list_field(group, "data.group") {
        if let Some(mut child) = list_first(group, "data.group") {
            let mut seen = HashSet::new();
            loop {
                if !seen.insert((child.old(), child.offset())) {
                    return None;
                }
                if child.ty() == "IDProperty" && child.string("name") == name {
                    return Some(child);
                }
                if child.ptr("next") == 0 {
                    break;
                }
                child = match child.follow("next") {
                    Some(next) => next,
                    None => break,
                };
            }
            return None;
        }
        if group.int("len") <= 0 {
            return None;
        }
    }
    packed_group_child(group, name)
}

#[derive(Clone, Debug, PartialEq)]
enum PathSegment {
    Key(String),
    Index(i64),
    Member(String),
}

fn unescape_key(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'\\' && index + 1 < bytes.len() {
            let mapped = match bytes[index + 1] {
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                b't' => Some(b'\t'),
                b'n' => Some(b'\n'),
                b'r' => Some(b'\r'),
                b'a' => Some(0x07),
                b'b' => Some(0x08),
                b'f' => Some(0x0c),
                _ => None,
            };
            if let Some(value) = mapped {
                out.push(value);
                index += 2;
                continue;
            }
        }
        out.push(byte);
        index += 1;
    }
    String::from_utf8(out)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned())
}

fn parse_atoi_i64(text: &str) -> i64 {
    let bytes = text.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() && matches!(bytes[index], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
    {
        index += 1;
    }
    let mut negative = false;
    if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
        negative = bytes[index] == b'-';
        index += 1;
    }
    let mut value = 0i64;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        let digit = i64::from(bytes[index] - b'0');
        value = value.saturating_mul(10).saturating_add(digit);
        index += 1;
    }
    if negative {
        value.saturating_neg()
    } else {
        value
    }
}

fn parse_rna_path(path: &str) -> Option<Vec<PathSegment>> {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() {
        if bytes[pos] == b'[' {
            pos += 1;
            if pos >= bytes.len() {
                return None;
            }
            if bytes[pos] == b'"' || bytes[pos] == b'\'' {
                let quote = bytes[pos];
                pos += 1;
                let start = pos;
                let mut escaped = false;
                let mut end = None;
                while pos < bytes.len() {
                    let byte = bytes[pos];
                    if escaped {
                        escaped = false;
                        pos += 1;
                    } else if byte == b'\\' {
                        escaped = true;
                        pos += 1;
                    } else if byte == quote {
                        end = Some(pos);
                        pos += 1;
                        break;
                    } else {
                        pos += 1;
                    }
                }
                let end = end?;
                if pos >= bytes.len() || bytes[pos] != b']' {
                    return None;
                }
                pos += 1;
                let key = unescape_key(&bytes[start..end]);
                out.push(PathSegment::Key(key));
            } else {
                let start = pos;
                while pos < bytes.len() && bytes[pos] != b']' {
                    pos += 1;
                }
                if pos >= bytes.len() || pos == start {
                    return None;
                }
                let text = std::str::from_utf8(&bytes[start..pos]).ok()?;
                pos += 1;
                let index = parse_atoi_i64(text);
                if index == 0 && text != "0" {
                    return None;
                }
                out.push(PathSegment::Index(index));
            }
            if pos < bytes.len() && bytes[pos] == b'.' {
                pos += 1;
            }
        } else {
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b'.' && bytes[pos] != b'[' {
                pos += 1;
            }
            if pos == start {
                return None;
            }
            let text = std::str::from_utf8(&bytes[start..pos]).ok()?;
            out.push(PathSegment::Member(text.to_owned()));
            if pos < bytes.len() && bytes[pos] == b'.' {
                pos += 1;
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

enum PropValue {
    Number(f64),
    NonNumeric,
}

fn member_index(name: &str, len: usize) -> Option<usize> {
    let bytes = name.as_bytes();
    if bytes.len() != 1 {
        return None;
    }
    let index = match bytes[0] {
        b'x' | b'r' => 0,
        b'y' | b'g' => 1,
        b'z' | b'b' => 2,
        b'w' | b'a' => 3,
        _ => return None,
    };
    (index < len).then_some(index)
}

fn resolve_array_member<'a>(prop: Value<'a>, index: usize) -> Result<PropValue, ()> {
    let kind = prop_type(prop);
    if kind == IDP_IDPARRAY {
        let child = idparray_item(prop, index)?.ok_or(())?;
        if matches!(prop_type(child), IDP_ARRAY | IDP_IDPARRAY) {
            return Err(());
        }
        return Ok(property_number(child)
            .map(PropValue::Number)
            .unwrap_or(PropValue::NonNumeric));
    }
    let subtype = i32::try_from(prop.int("subtype")).unwrap_or(-1);
    if subtype == IDP_GROUP {
        let child = id_array_group_item(prop, index)?.ok_or(())?;
        if matches!(prop_type(child), IDP_ARRAY | IDP_IDPARRAY) {
            return Err(());
        }
        return Ok(property_number(child)
            .map(PropValue::Number)
            .unwrap_or(PropValue::NonNumeric));
    }
    match scalar_array_element(prop, index)? {
        Some(value) => Ok(PropValue::Number(value)),
        None => Ok(PropValue::NonNumeric),
    }
}

fn resolve_custom_property<'a>(
    id: Value<'a>,
    path: &str,
    budget: &mut Budget,
) -> Result<PropValue, ()> {
    let segments = parse_rna_path(path).ok_or(())?;
    // `pose.bones["name"]["key"]` reads the pose channel's own property group.
    let (root, skip) = match segments.as_slice() {
        _ if pose_bone_property(&segments).is_some() => {
            let (bone, _) = pose_bone_property(&segments).ok_or(())?;
            let properties = budget.poses.get(&file_key(id)).ok_or(())?;
            let group = *properties.as_ref().ok_or(())?.groups.get(bone).ok_or(())?;
            (id.file().get(group).ok_or(())?, 3)
        }
        [PathSegment::Key(_), ..] => (
            id.follow("id.properties")
                .or_else(|| id.follow("properties"))
                .ok_or(())?,
            0,
        ),
        _ => return Err(()),
    };
    let PathSegment::Key(first) = &segments[skip] else {
        return Err(());
    };
    if prop_type(root) != IDP_GROUP {
        return Err(());
    }
    let mut prop = find_group_child(root, first).ok_or(())?;
    let mut position = skip + 1;
    while position < segments.len() {
        let segment = &segments[position];
        position += 1;
        match segment {
            PathSegment::Key(key) => {
                if prop_type(prop) != IDP_GROUP {
                    return Err(());
                }
                prop = find_group_child(prop, key).ok_or(())?;
            }
            PathSegment::Member(name) => {
                let kind = prop_type(prop);
                if kind == IDP_GROUP {
                    prop = find_group_child(prop, name).ok_or(())?;
                } else if kind == IDP_ARRAY || kind == IDP_IDPARRAY {
                    let len = array_len(prop)?;
                    let index = member_index(name, len).ok_or(())?;
                    if position != segments.len() {
                        return Err(());
                    }
                    return resolve_array_member(prop, index);
                } else {
                    return Err(());
                }
            }
            PathSegment::Index(raw) => {
                let index = usize::try_from(*raw).map_err(|_| ())?;
                let kind = prop_type(prop);
                if kind == IDP_ARRAY {
                    let subtype = i32::try_from(prop.int("subtype")).unwrap_or(-1);
                    if subtype == IDP_GROUP {
                        prop = id_array_group_item(prop, index)?.ok_or(())?;
                    } else {
                        if position != segments.len() {
                            return Err(());
                        }
                        return match scalar_array_element(prop, index)? {
                            Some(value) => Ok(PropValue::Number(value)),
                            None => Ok(PropValue::NonNumeric),
                        };
                    }
                } else if kind == IDP_IDPARRAY {
                    prop = idparray_item(prop, index)?.ok_or(())?;
                } else {
                    return Err(());
                }
            }
        }
    }
    if matches!(prop_type(prop), IDP_ARRAY | IDP_IDPARRAY) {
        return Err(());
    }
    Ok(property_number(prop)
        .map(PropValue::Number)
        .unwrap_or(PropValue::NonNumeric))
}

/// The value of a variable as stored in the file. `animated` receives the
/// action channels of `owner` that animate the property it was read from.
fn resolve_builtin_rna(id: Value<'_>, path: &str) -> Option<(f64, Option<(String, i32)>)> {
    let segments = parse_rna_path(path)?;
    let channel_comp = |v: Value<'_>,
                        field: &str,
                        idx: usize,
                        prefix: &str|
     -> Option<(f64, Option<(String, i32)>)> {
        let val = match field {
            "location" => *v.floats::<3>("loc").get(idx)?,
            "rotation_euler" => *v
                .floats::<3>(if prefix.is_empty() { "rot" } else { "eul" })
                .get(idx)?,
            "rotation_quaternion" => *v.floats::<4>("quat").get(idx)?,
            "rotation_axis_angle" => {
                let ax = v.floats::<3>("rotAxis");
                *[v.float("rotAngle"), ax[0], ax[1], ax[2]].get(idx)?
            }
            "scale" => *v.floats::<3>("size").get(idx)?,
            _ => return None,
        };
        let key_path = if prefix.is_empty() {
            field.to_owned()
        } else {
            format!("{prefix}.{field}")
        };
        Some((f64::from(val), Some((key_path, idx as i32))))
    };
    let index_of = |seg: &PathSegment, max: usize| -> Option<usize> {
        match seg {
            PathSegment::Index(i) => usize::try_from(*i).ok().filter(|&k| k < max),
            PathSegment::Member(m) => member_index(m, max),
            _ => None,
        }
    };
    match segments.as_slice() {
        [PathSegment::Member(field), last] if id.ty() == "Object" => {
            let max = if field.starts_with("rotation_q") || field.starts_with("rotation_a") {
                4
            } else {
                3
            };
            let idx = index_of(last, max)?;
            channel_comp(id, field, idx, "")
        }
        [
            PathSegment::Member(pose_m),
            PathSegment::Member(bones_m),
            PathSegment::Key(bone_name),
            PathSegment::Member(field),
            last,
        ] if pose_m == "pose" && bones_m == "bones" => {
            let pose = id.follow("pose")?;
            let chan = list_values(pose, "chanbase")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == bone_name)?;
            let max = if field.starts_with("rotation_q") || field.starts_with("rotation_a") {
                4
            } else {
                3
            };
            let idx = index_of(last, max)?;
            let escaped = bone_name.replace('\\', "\\\\").replace('"', "\\\"");
            let prefix = format!("pose.bones[\"{escaped}\"]");
            channel_comp(chan, field, idx, &prefix)
        }
        _ => None,
    }
}

fn sample_datablock_at(target: Value<'_>, frame: f32, visited: &mut HashSet<u64>) -> Values {
    let mut out = Values::new();
    let file = target.file();
    if let Some(data) = crate::action::anim_data(target)
        && (data.action != 0 || !data.tracks.is_empty())
    {
        let actions: Vec<_> = file.actions().collect();
        let stacks = crate::fmodifier::stacks(file, &actions);
        if let Ok(sampled) =
            crate::action::evaluate_with(&data, &actions, frame, &Values::new(), &stacks)
        {
            out = sampled;
        }
    }
    if target
        .follow("adt")
        .is_some_and(|adt| adt.ptr("drivers.first") != 0)
        && visited.insert(target.old())
    {
        if let Ok(drivers) = Drivers::read_inner(target, Some(frame), visited) {
            let mut driven = out.clone();
            if drivers.evaluate(frame, &mut driven).is_ok() {
                out = driven;
            }
        }
        visited.remove(&target.old());
    }
    out
}

fn split_trailing_component(path: &str) -> (&str, Option<i32>) {
    if let Some(open) = path.rfind('[')
        && path.ends_with(']')
    {
        let inner = &path[open + 1..path.len() - 1];
        if let Ok(idx) = inner.parse::<i32>()
            && idx >= 0
        {
            return (&path[..open], Some(idx));
        }
    }
    if let Some((base, tail)) = path.rsplit_once('.')
        && let Some(idx) = member_index(tail, 4)
    {
        return (base, Some(idx as i32));
    }
    (path, None)
}

fn resolve_node_tree_value(
    tree_val: Value<'_>,
    rel_path: &str,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<f64> {
    let (socket_path, comp) = split_trailing_component(rel_path);
    let (node_name, is_output, selector) =
        crate::binding::parse_node_socket_default_path(socket_path).ok()??;
    let mut tree = ba_data_abi::blend::material::NodeTree::from_value(tree_val);
    let sampled = sample_datablock_at(tree_val, frame, visited);
    for ((p, idx), &v) in &sampled {
        let _ = crate::binding::apply_node_tree(&mut tree, p, *idx, v);
    }
    let node = tree
        .nodes
        .iter()
        .find(|n| n.name == node_name || n.label == node_name)?;
    let sockets = if is_output {
        &node.outputs
    } else {
        &node.inputs
    };
    let sock = match selector {
        crate::binding::SocketSelector::Index(i) => sockets.get(i)?,
        crate::binding::SocketSelector::Name(ref name) => sockets
            .iter()
            .find(|s| s.identifier == *name)
            .or_else(|| sockets.iter().find(|s| s.name == *name))?,
    };
    let idx = comp.unwrap_or(0) as usize;
    match &sock.default {
        ba_data_abi::blend::material::SocketValue::Float(v) if comp.unwrap_or(0) == 0 => Some(f64::from(*v)),
        ba_data_abi::blend::material::SocketValue::Int(v) if comp.unwrap_or(0) == 0 => Some(f64::from(*v)),
        ba_data_abi::blend::material::SocketValue::Menu(v) if comp.unwrap_or(0) == 0 => Some(f64::from(*v)),
        ba_data_abi::blend::material::SocketValue::Bool(v) if comp.unwrap_or(0) == 0 => {
            Some(if *v { 1.0 } else { 0.0 })
        }
        ba_data_abi::blend::material::SocketValue::Color(c) => c.get(idx).copied().map(f64::from),
        ba_data_abi::blend::material::SocketValue::Vector(v) if idx < 3 => v.get(idx).copied().map(f64::from),
        _ => None,
    }
}

fn object_local_transform_at(
    ob: Value<'_>,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<(crate::armature::Transform, glam::Mat4)> {
    let [w, x, y, z] = ob.floats::<4>("quat");
    let mut t = crate::armature::Transform {
        location: ob.floats::<3>("loc").into(),
        rotation_mode: ob.int("rotmode") as i32,
        rotation_euler: ob.floats::<3>("rot").into(),
        rotation_quaternion: glam::Quat::from_xyzw(x, y, z, w),
        axis: ob.floats::<3>("rotAxis").into(),
        angle: ob.float("rotAngle"),
        scale: ob.floats::<3>("size").into(),
    };
    let sampled = sample_datablock_at(ob, frame, visited);
    for ((name, index), &v) in &sampled {
        let _ = crate::binding::apply_transform(&mut t, name, *index, v);
    }
    let [dw, dx, dy, dz] = ob.floats::<4>("dquat");
    let delta = crate::armature::Transform {
        rotation_mode: t.rotation_mode,
        rotation_euler: ob.floats::<3>("drot").into(),
        rotation_quaternion: glam::Quat::from_xyzw(dx, dy, dz, dw),
        axis: ob.floats::<3>("drotAxis").into(),
        angle: ob.float("drotAngle"),
        ..crate::armature::Transform::default()
    };
    let mut full = t;
    full.location += glam::Vec3::from(ob.floats::<3>("dloc"));
    if ob.field("dscale").is_some() {
        full.scale *= glam::Vec3::from(ob.floats::<3>("dscale"));
    }
    let m = full.matrix().ok()?;
    let dm = delta.matrix().ok()?;
    let local = glam::Mat4 {
        w_axis: m.w_axis,
        ..dm * m
    };
    Some((t, local))
}

fn object_world_matrix_at(
    ob: Value<'_>,
    frame: f32,
    visited: &mut HashSet<u64>,
    chain: &mut HashSet<u64>,
) -> Option<glam::Mat4> {
    if !chain.insert(ob.old()) {
        return None;
    }
    let (_, local) = object_local_transform_at(ob, frame, visited)?;
    let out = if let Some(parent) = ob.follow("parent").filter(|p| p.ty() == "Object") {
        let inv = ob.floats::<16>("parentinv");
        let with_inv = if inv != [0.0; 16] {
            glam::Mat4::from_cols_array(&inv) * local
        } else {
            local
        };
        let parent_world = object_world_matrix_at(parent, frame, visited, chain)?;
        parent_world * with_inv
    } else {
        local
    };
    chain.remove(&ob.old());
    Some(out)
}

fn bone_local_transform_at(
    ob: Value<'_>,
    bone_name: &str,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<crate::armature::Transform> {
    let pose = ob.follow("pose")?;
    let chan = list_values(pose, "chanbase")
        .ok()?
        .into_iter()
        .find(|c| c.string("name") == bone_name)?;
    let [w, x, y, z] = chan.floats::<4>("quat");
    let mut t = crate::armature::Transform {
        location: chan.floats::<3>("loc").into(),
        rotation_mode: chan.int("rotmode") as i32,
        rotation_euler: chan.floats::<3>("eul").into(),
        rotation_quaternion: glam::Quat::from_xyzw(x, y, z, w),
        axis: chan.floats::<3>("rotAxis").into(),
        angle: chan.float("rotAngle"),
        scale: chan.floats::<3>("size").into(),
    };
    let sampled = sample_datablock_at(ob, frame, visited);
    let escaped = bone_name.replace('\\', "\\\\").replace('"', "\\\"");
    let prefix_dq = format!("pose.bones[\"{escaped}\"]");
    let prefix_sq = format!("pose.bones['{bone_name}']");
    for ((path, index), &v) in &sampled {
        if let Some(prop) = path
            .strip_prefix(&prefix_dq)
            .or_else(|| path.strip_prefix(&prefix_sq))
            .and_then(|rest| rest.strip_prefix('.'))
        {
            let _ = crate::binding::apply_transform(&mut t, prop, *index, v);
        }
    }
    Some(t)
}

fn target_matrix_and_trs_at(
    target: Value<'_>,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<(glam::Mat4, crate::armature::Transform, bool)> {
    let id = target.follow("id")?;
    if id.ty() != "Object" {
        return None;
    }
    let flag = target.int("flag");
    let local_space = flag & 4 != 0;
    let transform_space = local_space && (flag & 8 == 0);
    let bone_name = target.string("pchan_name");
    if !bone_name.is_empty() {
        let bt = bone_local_transform_at(id, bone_name, frame, visited)?;
        let bm = bt.matrix().ok()?;
        if local_space {
            return Some((bm, bt, transform_space));
        }
        let ob_world = object_world_matrix_at(id, frame, visited, &mut HashSet::new())?;
        if id.follow("data").is_some_and(|d| d.ty() == "bArmature")
            && !id.id_name().is_empty()
            && let Ok(rig) = crate::rig::Rig::read(id.file(), id.id_name(), &[])
            && let Some(&bone_idx) = rig.pose().names().get(bone_name)
            && let Ok(eval) = rig.evaluate(frame)
            && let Some(&posed) = eval.bones.get(bone_idx)
        {
            return Some((eval.world * posed, bt, false));
        }
        return Some((ob_world * bm, bt, false));
    }
    let (trs, local) = object_local_transform_at(id, frame, visited)?;
    if local_space {
        Some((local, trs, transform_space))
    } else {
        let world = object_world_matrix_at(id, frame, visited, &mut HashSet::new())?;
        Some((world, trs, false))
    }
}

fn compatible_eul(eul: &mut [f32; 3], oldrot: [f32; 3]) {
    let pi = std::f32::consts::PI;
    let tau = std::f32::consts::TAU;
    for i in 0..3 {
        let deul = eul[i] - oldrot[i];
        if deul > pi {
            eul[i] -= ((deul + pi) / tau).floor() * tau;
        } else if deul < -pi {
            eul[i] += ((-deul + pi) / tau).floor() * tau;
        }
    }
    let dx = (eul[0] - oldrot[0]).abs();
    let dy = (eul[1] - oldrot[1]).abs();
    let dz = (eul[2] - oldrot[2]).abs();
    if dx > std::f32::consts::FRAC_PI_2
        && dy > std::f32::consts::FRAC_PI_2
        && dz > std::f32::consts::FRAC_PI_2
    {
        let mut alt = [eul[0] + pi, pi - eul[1], eul[2] + pi];
        for i in 0..3 {
            let deul = alt[i] - oldrot[i];
            if deul > pi {
                alt[i] -= ((deul + pi) / tau).floor() * tau;
            } else if deul < -pi {
                alt[i] += ((-deul + pi) / tau).floor() * tau;
            }
        }
        let adx = (alt[0] - oldrot[0]).abs();
        let ady = (alt[1] - oldrot[1]).abs();
        let adz = (alt[2] - oldrot[2]).abs();
        if adx + ady + adz < dx + dy + dz {
            *eul = alt;
        }
    }
}

fn eval_transform_var_at(
    variable: Value<'_>,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<f64> {
    let target = variable.field("targets")?.at(0)?;
    let (mat, trs, _raw_transform_space) = target_matrix_and_trs_at(target, frame, visited)?;
    let chan = i32::try_from(target.int("transChan")).ok()?;
    let rot_mode = i32::try_from(target.int("rotation_mode")).unwrap_or(0);
    match chan {
        0..=2 => Some(f64::from(mat.w_axis.truncate()[chan as usize])),
        6..=8 => {
            let col = match chan {
                6 => mat.x_axis.truncate(),
                7 => mat.y_axis.truncate(),
                _ => mat.z_axis.truncate(),
            };
            Some(f64::from(col.length()))
        }
        9 => {
            // Blender `dvar_eval_transChan`: `cbrtf(mat4_to_volume_scale(mat))`.
            let m3 = glam::Mat3::from_cols(
                mat.x_axis.truncate(),
                mat.y_axis.truncate(),
                mat.z_axis.truncate(),
            );
            Some(f64::from(m3.determinant().abs().cbrt()))
        }
        3..=5 | 10 => {
            // Blender `BKE_driver_target_matrix_to_rot_channels(..., angles=false)`.
            if rot_mode == 7 {
                let q = crate::constraints::mat4_to_quat_blender(mat);
                let idx = if chan == 10 { 0 } else { (chan - 2) as usize };
                Some(f64::from(q[idx]))
            } else if (8..=10).contains(&rot_mode) {
                let axis = (rot_mode - 8) as usize;
                let mut q = crate::constraints::mat4_to_quat_blender(mat);
                if q[0] < 0.0 {
                    for x in &mut q {
                        *x = -*x;
                    }
                }
                let t = q[axis + 1].atan2(q[0]);
                if chan != 10 && (chan - 3) as usize == axis {
                    return Some(f64::from(2.0 * t));
                }
                let (sin_t, cos_t) = t.sin_cos();
                let mut twist_inv = [0.0f32; 4];
                twist_inv[0] = cos_t;
                twist_inv[axis + 1] = -sin_t;
                let swing = glam::Quat::from_xyzw(q[1], q[2], q[3], q[0])
                    * glam::Quat::from_xyzw(twist_inv[1], twist_inv[2], twist_inv[3], twist_inv[0]);
                if chan == 10 {
                    Some(f64::from(2.0 * swing.w.clamp(-1.0, 1.0).acos()))
                } else {
                    let comp = [swing.x, swing.y, swing.z][(chan - 3) as usize];
                    Some(f64::from(2.0 * comp.clamp(-1.0, 1.0).asin()))
                }
            } else if chan == 10 {
                Some(0.0)
            } else {
                let mut angles =
                    crate::constraints::driver_rotation_channels(mat, trs.rotation_mode, rot_mode)
                        .ok()?;
                if rot_mode == 0 && trs.rotation_mode > 0 {
                    compatible_eul(&mut angles, trs.rotation_euler.to_array());
                }
                Some(f64::from(angles[(chan - 3) as usize]))
            }
        }
        _ => None,
    }
}

fn target_rotdiff_matrix_at(
    target: Value<'_>,
    frame: f32,
    visited: &mut HashSet<u64>,
) -> Option<glam::Mat4> {
    let id = target.follow("id")?;
    if id.ty() != "Object" {
        return None;
    }
    let bone_name = target.string("pchan_name");
    if !bone_name.is_empty() {
        // Blender `dvar_eval_rotDiff` reads `pchan->pose_mat` (armature space).
        if id.follow("data").is_some_and(|d| d.ty() == "bArmature")
            && !id.id_name().is_empty()
            && !visited.contains(&id.old())
            && let Ok(rig) = crate::rig::Rig::read(id.file(), id.id_name(), &[])
            && let Some(&bone_idx) = rig.pose().names().get(bone_name)
            && let Ok(eval) = rig.evaluate(frame)
            && let Some(&posed) = eval.bones.get(bone_idx)
        {
            return Some(posed);
        }
        if let Some(pose) = id.follow("pose")
            && let Some(chan) = list_values(pose, "chanbase")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == bone_name)
        {
            let pm = chan.floats::<16>("pose_mat");
            if pm != [0.0; 16] {
                return Some(glam::Mat4::from_cols_array(&pm));
            }
        }
        let bt = bone_local_transform_at(id, bone_name, frame, visited)?;
        return bt.matrix().ok();
    }
    object_world_matrix_at(id, frame, visited, &mut HashSet::new())
}

fn read_sdna_scalar(owner: Value<'_>, field_name: &str, idx: usize) -> Option<f64> {
    let field = owner.field(field_name).and_then(|f| f.at(idx))?;
    match field.ty() {
        "float" if field.bytes().len() == 4 => Some(f64::from(field.float(""))),
        "double" if field.bytes().len() == 8 => {
            let raw: [u8; 8] = field.bytes().try_into().ok()?;
            Some(f64::from_bits(owner.header().endian.u64(raw)))
        }
        "int" | "short" | "char" | "uchar" | "ushort" | "uint" | "int8_t" | "uint8_t"
        | "int16_t" | "uint16_t" | "int32_t" | "uint32_t" | "bool" => Some(field.int("") as f64),
        _ => None,
    }
}

fn resolve_constraint_prop(con: Value<'_>, rest: &[PathSegment]) -> Option<f64> {
    match rest {
        [PathSegment::Member(name)] => match name.as_str() {
            "influence" => Some(f64::from(con.float("enforce"))),
            "mute" => Some(if con.int("flag") & CONSTRAINT_OFF != 0 {
                1.0
            } else {
                0.0
            }),
            "enabled" => Some(if con.int("flag") & CONSTRAINT_OFF == 0 {
                1.0
            } else {
                0.0
            }),
            other => con
                .follow("data")
                .and_then(|d| read_sdna_scalar(d, other, 0))
                .or_else(|| read_sdna_scalar(con, other, 0)),
        },
        [PathSegment::Member(name), last] => {
            let idx = match last {
                PathSegment::Index(i) => usize::try_from(*i).ok()?,
                PathSegment::Member(m) => member_index(m, 4)?,
                _ => return None,
            };
            con.follow("data")
                .and_then(|d| read_sdna_scalar(d, name, idx))
                .or_else(|| read_sdna_scalar(con, name, idx))
        }
        _ => None,
    }
}

fn resolve_modifier_prop(md: Value<'_>, rest: &[PathSegment]) -> Option<f64> {
    match rest {
        [PathSegment::Key(key)] => {
            let group = md
                .follow("settings.properties")
                .or_else(|| md.follow("settings_legacy.properties"))
                .or_else(|| md.follow("properties"))?;
            let child = find_group_child(group, key)?;
            property_number(child)
        }
        [PathSegment::Key(key), PathSegment::Index(i)] => {
            let idx = usize::try_from(*i).ok()?;
            let group = md
                .follow("settings.properties")
                .or_else(|| md.follow("settings_legacy.properties"))
                .or_else(|| md.follow("properties"))?;
            let child = find_group_child(group, key)?;
            match resolve_array_member(child, idx).ok()? {
                PropValue::Number(v) => Some(v),
                PropValue::NonNumeric => Some(0.0),
            }
        }
        [PathSegment::Member(name)] => {
            let mode = if md.field("modifier.mode").is_some() {
                md.int("modifier.mode")
            } else {
                md.int("mode")
            };
            match name.as_str() {
                "show_viewport" => {
                    return Some(if mode & MODIFIER_MODE_REALTIME != 0 {
                        1.0
                    } else {
                        0.0
                    });
                }
                "show_render" => {
                    return Some(if mode & MODIFIER_MODE_RENDER != 0 {
                        1.0
                    } else {
                        0.0
                    });
                }
                "show_in_editmode" => {
                    return Some(if mode & MODIFIER_MODE_EDITMODE != 0 {
                        1.0
                    } else {
                        0.0
                    });
                }
                _ => {}
            }
            let alias = match name.as_str() {
                "render_levels" => "renderLevels",
                "thickness"
                    if md.field("offset").is_some() && md.ty() == "SolidifyModifierData" =>
                {
                    "offset"
                }
                "offset" if md.ty() == "SolidifyModifierData" => "offset_fac",
                "width" if md.ty() == "BevelModifierData" => "value",
                "segments" if md.ty() == "BevelModifierData" => "res",
                "angle_limit" if md.ty() == "BevelModifierData" => "bevel_angle",
                "ratio" if md.ty() == "DecimateModifierData" => "percent",
                "mid_level" if md.ty() == "DisplaceModifierData" => "midlevel",
                other => other,
            };
            read_sdna_scalar(md, alias, 0).or_else(|| read_sdna_scalar(md, name, 0))
        }
        [PathSegment::Member(name), last] => {
            let idx = match last {
                PathSegment::Index(i) => usize::try_from(*i).ok()?,
                PathSegment::Member(m) => member_index(m, 4)?,
                _ => return None,
            };
            read_sdna_scalar(md, name, idx)
        }
        _ => None,
    }
}

fn resolve_key_block_prop(
    key: Value<'_>,
    selector: &PathSegment,
    rest: &[PathSegment],
) -> Option<f64> {
    let blocks = list_values(key, "block").ok()?;
    let kb = match selector {
        PathSegment::Key(name) => blocks.into_iter().find(|b| b.string("name") == name)?,
        PathSegment::Index(i) => blocks.into_iter().nth(usize::try_from(*i).ok()?)?,
        _ => return None,
    };
    match rest {
        [PathSegment::Member(name)] => match name.as_str() {
            "value" => Some(f64::from(kb.float("curval"))),
            "slider_min" => Some(f64::from(kb.float("slidermin"))),
            "slider_max" => Some(f64::from(kb.float("slidermax"))),
            "mute" => Some(if kb.int("flag") & KEYBLOCK_MUTE != 0 {
                1.0
            } else {
                0.0
            }),
            other => read_sdna_scalar(kb, other, 0),
        },
        _ => None,
    }
}

fn resolve_view_layer_prop(vl: Value<'_>, path: &str) -> Option<f64> {
    let segments = parse_rna_path(path)?;
    match segments.as_slice() {
        [PathSegment::Key(key)] => {
            let group = vl.follow("id_properties")?;
            let child = find_group_child(group, key)?;
            property_number(child)
        }
        [PathSegment::Member(name)] => match name.as_str() {
            "use" => Some(if vl.int("flag") & VIEW_LAYER_RENDER != 0 {
                1.0
            } else {
                0.0
            }),
            "samples" => read_sdna_scalar(vl, "samples", 0),
            "pass_alpha_threshold" => read_sdna_scalar(vl, "passalpha", 0)
                .or_else(|| read_sdna_scalar(vl, "pass_alpha_threshold", 0)),
            other => read_sdna_scalar(vl, other, 0),
        },
        _ => None,
    }
}

fn active_scene_of<'a>(file: &'a ba_data_abi::blend::Blend<'a>) -> Option<Value<'a>> {
    file.ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .filter(|s| s.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
}

fn active_view_layer_of<'a>(
    file: &'a ba_data_abi::blend::Blend<'a>,
    scene: Value<'a>,
) -> Option<Value<'a>> {
    let layers = list_values(scene, "view_layers").ok()?;
    if let Some(wm) = file.ids("WM").next()
        && let Ok(windows) = list_values(wm, "windows")
    {
        for win in windows {
            let name = win.string("view_layer_name");
            if !name.is_empty()
                && let Some(vl) = layers.iter().find(|l| l.string("name") == name)
            {
                return Some(*vl);
            }
        }
    }
    layers.into_iter().next()
}

fn resolve_static_rna(id: Value<'_>, path: &str) -> Option<f64> {
    let segments = parse_rna_path(path)?;
    match segments.as_slice() {
        [PathSegment::Member(m), sel, rest @ ..] if m == "key_blocks" && id.ty() == "Key" => {
            return resolve_key_block_prop(id, sel, rest);
        }
        [PathSegment::Member(m), PathSegment::Key(name), rest @ ..]
            if m == "modifiers" && id.ty() == "Object" =>
        {
            let md = id.list("modifiers").find(|m| {
                let n = if m.field("modifier.name").is_some() {
                    m.string("modifier.name")
                } else {
                    m.string("name")
                };
                n == name
            })?;
            return resolve_modifier_prop(md, rest);
        }
        [PathSegment::Member(m), PathSegment::Key(name), rest @ ..]
            if m == "constraints" && id.ty() == "Object" =>
        {
            let con = list_values(id, "constraints")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == name)?;
            return resolve_constraint_prop(con, rest);
        }
        [
            PathSegment::Member(pose_m),
            PathSegment::Member(bones_m),
            PathSegment::Key(bone_name),
            PathSegment::Member(con_m),
            PathSegment::Key(con_name),
            rest @ ..,
        ] if pose_m == "pose" && bones_m == "bones" && con_m == "constraints" => {
            let pose = id.follow("pose")?;
            let chan = list_values(pose, "chanbase")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == bone_name)?;
            let con = list_values(chan, "constraints")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == con_name)?;
            return resolve_constraint_prop(con, rest);
        }
        [
            PathSegment::Member(pose_m),
            PathSegment::Member(bones_m),
            PathSegment::Key(bone_name),
            PathSegment::Member(field),
        ] if pose_m == "pose" && bones_m == "bones" => {
            let pose = id.follow("pose")?;
            let chan = list_values(pose, "chanbase")
                .ok()?
                .into_iter()
                .find(|c| c.string("name") == bone_name)?;
            if field == "rotation_mode" {
                return Some(chan.int("rotmode") as f64);
            }
            return read_sdna_scalar(chan, field, 0);
        }
        [PathSegment::Member(m), PathSegment::Key(name), ..]
            if m == "view_layers" && id.ty() == "Scene" =>
        {
            let vl = list_values(id, "view_layers")
                .ok()?
                .into_iter()
                .find(|l| l.string("name") == name)?;
            let after = path.find(']')? + 1;
            let tail = path[after..].strip_prefix('.').unwrap_or(&path[after..]);
            return resolve_view_layer_prop(vl, tail);
        }
        _ => {}
    }
    let (base_path, comp) = split_trailing_component(path);
    let idx = comp.unwrap_or(0) as usize;
    match (id.ty(), base_path) {
        ("Material", "diffuse_color") => {
            let rgba = [id.float("r"), id.float("g"), id.float("b"), id.float("a")];
            return rgba.get(idx).copied().map(f64::from);
        }
        ("Material", "metallic") if comp.is_none() => return Some(f64::from(id.float("metallic"))),
        ("Material", "roughness") if comp.is_none() => {
            return Some(f64::from(id.float("roughness")));
        }
        ("Material", "specular_intensity") if comp.is_none() => {
            return Some(f64::from(id.float("spec")));
        }
        ("Material", "pass_index") if comp.is_none() => return Some(id.int("index") as f64),
        ("World", "color") => {
            let rgb = [id.float("horr"), id.float("horg"), id.float("horb")];
            return rgb.get(idx).copied().map(f64::from);
        }
        ("Camera", "lens") if comp.is_none() => return Some(f64::from(id.float("lens"))),
        ("Camera", "ortho_scale") if comp.is_none() => {
            return Some(f64::from(id.float("ortho_scale")));
        }
        ("Camera", "clip_start") if comp.is_none() => return Some(f64::from(id.float("clipsta"))),
        ("Camera", "clip_end") if comp.is_none() => return Some(f64::from(id.float("clipend"))),
        ("Camera", "shift_x") if comp.is_none() => return Some(f64::from(id.float("shiftx"))),
        ("Camera", "shift_y") if comp.is_none() => return Some(f64::from(id.float("shifty"))),
        ("Camera", "sensor_width") if comp.is_none() => {
            return Some(f64::from(id.float("sensor_x")));
        }
        ("Camera", "sensor_height") if comp.is_none() => {
            return Some(f64::from(id.float("sensor_y")));
        }
        ("Camera", "dof.focus_distance") if comp.is_none() => {
            return Some(f64::from(id.float("dof.focus_distance")));
        }
        ("Camera", "dof.aperture_fstop") if comp.is_none() => {
            return Some(f64::from(id.float("dof.aperture_fstop")));
        }
        ("Lamp", "energy") if comp.is_none() => {
            let field = if id.field("energy_new").is_some() {
                "energy_new"
            } else {
                "energy"
            };
            return Some(f64::from(id.float(field)));
        }
        ("Lamp", "color") => {
            let rgb = [id.float("r"), id.float("g"), id.float("b")];
            return rgb.get(idx).copied().map(f64::from);
        }
        ("Lamp", "shadow_soft_size") if comp.is_none() => {
            return Some(f64::from(id.float("radius")));
        }
        ("Lamp", "spot_size") if comp.is_none() => return Some(f64::from(id.float("spotsize"))),
        ("Lamp", "spot_blend") if comp.is_none() => return Some(f64::from(id.float("spotblend"))),
        ("Lamp", "size") if comp.is_none() => return Some(f64::from(id.float("area_size"))),
        ("Lamp", "size_y") if comp.is_none() => return Some(f64::from(id.float("area_sizey"))),
        ("Lamp", "angle") if comp.is_none() => return Some(f64::from(id.float("sun_angle"))),
        ("Object", "delta_location") => {
            return id.floats::<3>("dloc").get(idx).copied().map(f64::from);
        }
        ("Object", "delta_rotation_euler") => {
            return id.floats::<3>("drot").get(idx).copied().map(f64::from);
        }
        ("Object", "delta_rotation_quaternion") => {
            return id.floats::<4>("dquat").get(idx).copied().map(f64::from);
        }
        ("Object", "delta_scale") if id.field("dscale").is_some() => {
            return id.floats::<3>("dscale").get(idx).copied().map(f64::from);
        }
        ("Object", "color") if id.field("color").is_some() => {
            return id.floats::<4>("color").get(idx).copied().map(f64::from);
        }
        ("Object", "hide_viewport") if comp.is_none() => {
            return Some(if id.int("visibility_flag") & OB_HIDE_VIEWPORT != 0 {
                1.0
            } else {
                0.0
            });
        }
        ("Object", "hide_render") if comp.is_none() => {
            return Some(if id.int("visibility_flag") & OB_HIDE_RENDER != 0 {
                1.0
            } else {
                0.0
            });
        }
        ("Object", "pass_index") if comp.is_none() => return Some(id.int("index") as f64),
        ("Object", "rotation_mode") if comp.is_none() => return Some(id.int("rotmode") as f64),
        ("Scene", "gravity") => {
            return id
                .floats::<3>("physics_settings.gravity")
                .get(idx)
                .copied()
                .map(f64::from);
        }
        ("Scene", "view_settings.exposure") if comp.is_none() => {
            return Some(f64::from(id.float("view_settings.exposure")));
        }
        ("Scene", "view_settings.gamma") if comp.is_none() => {
            return Some(f64::from(id.float("view_settings.gamma")));
        }
        _ => {}
    }
    read_sdna_scalar(id, base_path, idx)
}

fn resolve_single_prop_at(
    id: Value<'_>,
    path: &str,
    frame: f32,
    budget: &mut Budget,
    visited: &mut HashSet<u64>,
) -> Option<f64> {
    if path.is_empty() {
        return None;
    }
    if id.ty() == "ViewLayer" {
        return resolve_view_layer_prop(id, path);
    }
    if id.ty() == "bNodeTree" && path.starts_with("nodes[") {
        return resolve_node_tree_value(id, path, frame, visited);
    }
    if let Some(rest) = path
        .strip_prefix("node_tree.")
        .or_else(|| path.strip_prefix("nodetree."))
        && let Some(tree) = id.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
    {
        return resolve_node_tree_value(tree, rest, frame, visited);
    }
    if id.ty() == "Object" {
        if let Some(rest) = path.strip_prefix("data.")
            && let Some(data) = id.follow("data")
        {
            return resolve_single_prop_at(data, rest, frame, budget, visited);
        }
        if let Some(rest) = path.strip_prefix("data[")
            && let Some(data) = id.follow("data")
        {
            return resolve_single_prop_at(data, &format!("[{rest}"), frame, budget, visited);
        }
    }
    if matches!(id.ty(), "Mesh" | "Curve" | "Lattice")
        && let Some(rest) = path.strip_prefix("shape_keys.")
        && let Some(key) = id.follow("key").filter(|k| k.ty() == "Key")
    {
        return resolve_single_prop_at(key, rest, frame, budget, visited);
    }
    if id.ty() == "Scene" {
        if let Some(rest) = path.strip_prefix("world.")
            && let Some(world) = id.follow("world")
        {
            return resolve_single_prop_at(world, rest, frame, budget, visited);
        }
        if let Some(rest) = path.strip_prefix("camera.")
            && let Some(cam) = id.follow("camera")
        {
            return resolve_single_prop_at(cam, rest, frame, budget, visited);
        }
        match path {
            "frame_current" => return Some(f64::from(frame.floor())),
            "frame_subframe" => return Some(f64::from(frame - frame.floor())),
            "frame_float" => return Some(f64::from(frame)),
            "frame_start" => return Some(id.int("r.sfra") as f64),
            "frame_end" => return Some(id.int("r.efra") as f64),
            "render.fps" => return Some(id.int("r.frs_sec") as f64),
            "render.fps_base" => return Some(f64::from(id.float("r.frs_sec_base"))),
            "render.resolution_x" => return Some(id.int("r.xsch") as f64),
            "render.resolution_y" => return Some(id.int("r.ysch") as f64),
            "render.dither_intensity" if id.field("r.dither_intensity").is_some() => {
                return Some(f64::from(id.float("r.dither_intensity")));
            }
            _ => {}
        }
    }
    let sampled = sample_datablock_at(id, frame, visited);
    if let Some(&v) = sampled.get(&(path.to_owned(), 0)) {
        return Some(f64::from(v));
    }
    let (base_path, comp) = split_trailing_component(path);
    if let Some(idx) = comp
        && let Some(&v) = sampled.get(&(base_path.to_owned(), idx))
    {
        return Some(f64::from(v));
    }
    if let Some(segments) = parse_rna_path(path)
        && pose_bone_property(&segments).is_some()
    {
        let _ = budget.pose_properties(id);
    }
    if let Ok(prop) = resolve_custom_property(id, path, budget) {
        return Some(match prop {
            PropValue::Number(v) => v,
            PropValue::NonNumeric => 0.0,
        });
    }
    if let Some((val, guard)) = resolve_builtin_rna(id, path) {
        if let Some((gpath, gidx)) = guard
            && let Some(&anim_val) = sampled.get(&(gpath, gidx))
        {
            return Some(f64::from(anim_val));
        }
        return Some(val);
    }
    resolve_static_rna(id, path)
}

fn read_variable(
    variable: Value<'_>,
    owner_val: Value<'_>,
    frame: Option<f32>,
    budget: &mut Budget,
    animated: &mut Vec<String>,
    indexed_guard: &mut Option<(String, i32)>,
    visited: &mut HashSet<u64>,
) -> anyhow::Result<f64> {
    let owner = file_key(owner_val);
    let kind = i32::try_from(variable.int("type")).unwrap_or(-1);
    if let Some(frame) = frame {
        match kind {
            0 => {
                let Some(target) = variable.field("targets").and_then(|t| t.at(0)) else {
                    return Ok(0.0);
                };
                let fallback = f64::from(target.float("fallback_value"));
                let use_fallback = target.int("options") & DTAR_OPTION_USE_FALLBACK != 0;
                let Some(id) = target.follow("id") else {
                    return Ok(if use_fallback { fallback } else { 0.0 });
                };
                let path = field_string(target, &["rna_path", "rna_path_ptr"]);
                return Ok(resolve_single_prop_at(id, &path, frame, budget, visited)
                    .unwrap_or(if use_fallback { fallback } else { 0.0 }));
            }
            1 => {
                let (Some(t0), Some(t1)) = (
                    variable.field("targets").and_then(|t| t.at(0)),
                    variable.field("targets").and_then(|t| t.at(1)),
                ) else {
                    return Ok(0.0);
                };
                let (Some(m0), Some(m1)) = (
                    target_rotdiff_matrix_at(t0, frame, visited),
                    target_rotdiff_matrix_at(t1, frame, visited),
                ) else {
                    return Ok(0.0);
                };
                let q0 = crate::constraints::mat4_to_quat_blender(m0);
                let q1 = crate::constraints::mat4_to_quat_blender(m1);
                let dot = (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]).abs();
                return Ok(f64::from(2.0 * dot.clamp(0.0, 1.0).acos()));
            }
            2 => {
                let (Some(t0), Some(t1)) = (
                    variable.field("targets").and_then(|t| t.at(0)),
                    variable.field("targets").and_then(|t| t.at(1)),
                ) else {
                    return Ok(0.0);
                };
                let (Some((m0, trs0, raw0)), Some((m1, trs1, raw1))) = (
                    target_matrix_and_trs_at(t0, frame, visited),
                    target_matrix_and_trs_at(t1, frame, visited),
                ) else {
                    return Ok(0.0);
                };
                let p0 = if raw0 {
                    trs0.location
                } else {
                    m0.w_axis.truncate()
                };
                let p1 = if raw1 {
                    trs1.location
                } else {
                    m1.w_axis.truncate()
                };
                return Ok(f64::from((p0 - p1).length()));
            }
            3 => {
                return Ok(eval_transform_var_at(variable, frame, visited).unwrap_or(0.0));
            }
            4 => {
                let Some(target) = variable.field("targets").and_then(|t| t.at(0)) else {
                    return Ok(0.0);
                };
                let fallback = f64::from(target.float("fallback_value"));
                let use_fallback = target.int("options") & DTAR_OPTION_USE_FALLBACK != 0;
                let file = owner_val.file();
                let path = field_string(target, &["rna_path", "rna_path_ptr"]);
                if let Some(sc) = active_scene_of(file) {
                    match target.int("context_property") {
                        0 => {
                            return Ok(resolve_single_prop_at(sc, &path, frame, budget, visited)
                                .unwrap_or(if use_fallback { fallback } else { 0.0 }));
                        }
                        1 => {
                            if let Some(vl) = active_view_layer_of(file, sc) {
                                return Ok(resolve_view_layer_prop(vl, &path)
                                    .unwrap_or(if use_fallback { fallback } else { 0.0 }));
                            }
                        }
                        _ => {}
                    }
                }
                return Ok(if use_fallback { fallback } else { 0.0 });
            }
            _ => return Ok(0.0),
        }
    }
    if kind != 0 {
        // Transform-derived and context variables would require evaluated
        // transforms. They are not snapshotted; Blender's invalid-target
        // value of zero is used instead.
        return Ok(0.0);
    }
    let Some(target) = variable.field("targets").and_then(|targets| targets.at(0)) else {
        return Ok(0.0);
    };
    let fallback = f64::from(target.float("fallback_value"));
    let use_fallback = target.int("options") & DTAR_OPTION_USE_FALLBACK != 0;
    let Some(id) = target.follow("id") else {
        return Ok(if use_fallback { fallback } else { 0.0 });
    };
    let path = field_string(target, &["rna_path", "rna_path_ptr"]);
    // The value is read once from the file. Animation of it is only
    // followed on the owner, where evaluation can compare the channels.
    if let Some(segments) = parse_rna_path(&path)
        && let Some((bone, key)) = pose_bone_property(&segments)
        && budget.pose_properties(id)?.is_some()
    {
        let property = (bone.to_owned(), key.to_owned());
        let target = file_key(id);
        let (unsupported, animates) = {
            let (unsupported, mut paths) = budget.animation(target, &property);
            (unsupported, paths.next().is_some())
        };
        if unsupported || (animates && (target != owner || segments.len() != 4)) {
            bail!("driver variable reads the animated pose bone property {path}");
        }
        // Every variable on a property reads the same value, so its
        // curves are handed out once.
        let first = budget
            .pose_properties(id)?
            .is_some_and(|p| animates && p.guarded.insert(property.clone()));
        if first {
            let paths: BTreeSet<&String> = budget.animation(target, &property).1.collect();
            animated.extend(paths.into_iter().cloned());
        }
    }
    match resolve_custom_property(id, &path, budget) {
        Ok(PropValue::Number(value)) => Ok(value),
        _ if !animated.is_empty() => {
            bail!("driver variable reads the animated pose bone property {path}")
        }
        Ok(PropValue::NonNumeric) => Ok(0.0),
        Err(()) => {
            if let Some((val, guard)) = resolve_builtin_rna(id, &path) {
                if file_key(id) == owner {
                    *indexed_guard = guard;
                }
                Ok(val)
            } else {
                Ok(if use_fallback { fallback } else { 0.0 })
            }
        }
    }
}

fn mode_sum(vars: &[f64], average: bool) -> f32 {
    if vars.len() == 1 {
        return vars[0] as f32;
    }
    let mut value = 0.0f32;
    let mut total = 0u32;
    for &item in vars {
        value += item as f32;
        total = total.saturating_add(1);
    }
    if average {
        if total == 0 {
            0.0
        } else {
            value / total as f32
        }
    } else {
        value
    }
}

fn mode_min_max(vars: &[f64], maximum: bool) -> f32 {
    let mut iter = vars.iter();
    let Some(&first) = iter.next() else {
        return 0.0;
    };
    let mut value = first as f32;
    for &item in iter {
        let temp = item as f32;
        if maximum {
            if temp.partial_cmp(&value) != Some(std::cmp::Ordering::Less) {
                value = temp;
            }
        } else if value.partial_cmp(&temp) != Some(std::cmp::Ordering::Less) {
            value = temp;
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn names(vars: &[&str]) -> Vec<String> {
        let mut result = vec!["frame".to_owned()];
        result.extend(vars.iter().map(|name| (*name).to_owned()));
        result
    }

    fn compile(expression: &str) -> CompiledExpr {
        CompiledExpr::compile(expression, &names(&["x", "y"])).unwrap()
    }

    fn eval_with(expression: &str, frame: f64, vars: &[f64]) -> f64 {
        compile(expression).eval(frame, vars).unwrap()
    }

    fn eval(expression: &str, x: f64) -> f64 {
        eval_with(expression, 0.0, &[x])
    }

    #[test]
    fn arithmetic_and_precedence_match_blender() {
        assert_eq!(eval_with("0", 0.0, &[]), 0.0);
        assert_eq!(eval_with("00", 0.0, &[]), 0.0);
        assert_eq!(eval_with("1.", 0.0, &[]), 1.0);
        assert_eq!(eval_with(".5", 0.0, &[]), 0.5);
        assert_eq!(eval_with("1.e+1", 0.0, &[]), 10.0);
        assert_eq!(eval_with("pi", 0.0, &[]), std::f64::consts::PI);
        assert_eq!(eval_with("True", 0.0, &[]), 1.0);
        assert_eq!(eval_with("False", 0.0, &[]), 0.0);
        assert_eq!(eval_with("1 + -2 * 3", 0.0, &[]), -5.0);
        assert_eq!(eval_with("(1 + -2) * 3", 0.0, &[]), -3.0);
        assert_eq!(eval_with("-1 + 2 * 3", 0.0, &[]), 5.0);
        assert_eq!(eval_with("3 * (-2 + 1)", 0.0, &[]), -3.0);
        assert_eq!(eval_with("+1", 0.0, &[]), 1.0);
        assert_eq!(eval("-x", 1.0), -1.0);
        assert_eq!(eval("3/x", 2.0), 1.5);
        assert_eq!(eval_with("x*10 + y", 0.0, &[1.0, 2.0]), 12.0);
    }

    #[test]
    fn comparisons_boolean_logic_and_ternary() {
        assert_eq!(eval("1 == x", 1.0), 1.0);
        assert_eq!(eval("1 == x", 2.0), 0.0);
        assert_eq!(eval("1 != x", 2.0), 1.0);
        assert_eq!(eval("1 < x", 2.0), 1.0);
        assert_eq!(eval("1 <= x", 1.0), 1.0);
        assert_eq!(eval("x > 1", 2.0), 1.0);
        assert_eq!(eval("x >= 1", 1.0), 1.0);
        assert_eq!(eval_with("1 < 2 < 3", 0.0, &[]), 1.0);
        assert_eq!(eval_with("1 < 2 == 2", 0.0, &[]), 1.0);
        assert_eq!(eval_with("1 < 2 < 2 < 3", 0.0, &[]), 0.0);
        assert_eq!(eval_with("1 < 2 <= 2 < 3", 0.0, &[]), 1.0);
        assert_eq!(eval("1 < x < 3", 2.0), 1.0);
        assert_eq!(eval("1 < x < 3", 1.0), 0.0);
        assert_eq!(eval_with("not 2", 0.0, &[]), 0.0);
        assert_eq!(eval_with("not 0", 0.0, &[]), 1.0);
        assert_eq!(eval_with("not not 2", 0.0, &[]), 1.0);
        assert_eq!(eval_with("2 and 3", 0.0, &[]), 3.0);
        assert_eq!(eval_with("0 and 3", 0.0, &[]), 0.0);
        assert_eq!(eval_with("2 or 3", 0.0, &[]), 2.0);
        assert_eq!(eval_with("0 or 3", 0.0, &[]), 3.0);
        assert_eq!(eval_with("2 or 3 and 4", 0.0, &[]), 2.0);
        assert_eq!(eval_with("not 2 or 3 and 4", 0.0, &[]), 4.0);
        for i in 0..=10 {
            let x = f64::from(i);
            let expected = if x < 4.0 {
                x / 2.0
            } else if x < 8.0 {
                x - 2.0
            } else {
                x * 2.0 - 12.0
            };
            assert_eq!(
                eval("x / 2 if x < 4 else x - 2 if x < 8 else x*2 - 12", x),
                expected
            );
        }
        assert_eq!(eval_with("0 > 1 > 1/0", 0.0, &[]), 0.0);
    }

    #[test]
    fn builtin_functions_match_blender() {
        assert_eq!(eval_with("sqrt(4)", 0.0, &[]), 2.0);
        assert_eq!(eval("sqrt(x)", 4.0), 2.0);
        assert_eq!(eval_with("fmod(3.5, 2)", 0.0, &[]), 1.5);
        assert_eq!(eval_with("pow(4, 0.5)", 0.0, &[]), 2.0);
        assert_eq!(eval_with("log(4, 2)", 0.0, &[]), 2.0);
        assert_eq!(eval_with("round(-0.5)", 0.0, &[]), -1.0);
        assert_eq!(eval_with("round(-0.4)", 0.0, &[]), 0.0);
        assert_eq!(eval_with("round(0.5)", 0.0, &[]), 1.0);
        assert_eq!(eval_with("clamp(-0.1)", 0.0, &[]), 0.0);
        assert_eq!(eval_with("clamp(0.5)", 0.0, &[]), 0.5);
        assert_eq!(eval_with("clamp(1.5)", 0.0, &[]), 1.0);
        assert_eq!(eval_with("clamp(0.5, 0.2, 0.3)", 0.0, &[]), 0.3);
        assert_eq!(eval_with("clamp(0.0, 0.2, 0.3)", 0.0, &[]), 0.2);
        assert_eq!(eval_with("lerp(-10, 10, 0.25)", 0.0, &[]), -5.0);
        assert_eq!(eval_with("smoothstep(-10, 10, -5)", 0.0, &[]), 0.15625);
        assert_eq!(eval_with("smoothstep(-10, 10, 5)", 0.0, &[]), 0.84375);
        assert_eq!(eval_with("min(3, 1, 2)", 0.0, &[]), 1.0);
        assert_eq!(eval_with("max(3, 1, 2)", 0.0, &[]), 3.0);
        assert_eq!(eval_with("min(1, 1e999)", 0.0, &[]), 1.0);
        assert_eq!(eval_with("abs(-3)", 0.0, &[]), 3.0);
        assert_eq!(eval_with("floor(1.5)", 0.0, &[]), 1.0);
        assert_eq!(eval_with("ceil(1.5)", 0.0, &[]), 2.0);
        assert_eq!(eval_with("int(-1.5)", 0.0, &[]), -1.0);
        assert!((eval_with("radians(180)", 0.0, &[]) - std::f64::consts::PI).abs() < 1e-12);
        assert!((eval_with("degrees(pi)", 0.0, &[]) - 180.0).abs() < 1e-12);
        assert!((eval_with("sin(0)", 0.0, &[]) - 0.0).abs() < 1e-12);
        assert!((eval_with("cos(0)", 0.0, &[]) - 1.0).abs() < 1e-12);
        assert!((eval_with("atan2(1, 1)", 0.0, &[]) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    }

    #[test]
    fn duplicate_parameters_resolve_to_last() {
        let all = names(&["x", "y", "x"]);
        let expr = CompiledExpr::compile("x*10 + y", &all).unwrap();
        assert_eq!(expr.eval(0.0, &[1.0, 2.0, 3.0]).unwrap(), 32.0);
    }

    #[test]
    fn frame_and_variables_are_parameters() {
        assert_eq!(eval_with("frame*0.5 + x", 10.0, &[2.0]), 7.0);
        assert_eq!(eval_with("1 + x if frame > 3 else 2", 4.0, &[0.0]), 1.0);
        assert_eq!(eval_with("1 + x if frame > 3 else 2", 2.0, &[0.0]), 2.0);
    }

    #[test]
    fn parse_failures_match_blender() {
        for expression in [
            "",
            "01",
            "0 0",
            "0.5e+",
            "Pi",
            "sqrt",
            "sqrt()",
            "sqrt(1,2)",
            "pi()",
            "max()",
            "min()",
            "(1+2",
            "1 if 2",
            "1 if 2 else",
            "1 < 2 <",
            "1 +",
            "1 *",
            "1 and",
            "1 or",
            "sqrt(1",
            "fmod(1,",
            "location",
            "1 if 2 else 3 else 4",
            "{1}",
        ] {
            assert!(
                CompiledExpr::compile(expression, &names(&["x", "y"])).is_err(),
                "{expression:?} should fail"
            );
        }
    }

    #[test]
    fn limits_are_enforced() {
        let long = "1+".repeat(200) + "1";
        assert!(CompiledExpr::compile(&long, &names(&[])).is_err());
        let mut nested = String::new();
        for _ in 0..200 {
            nested.push('(');
        }
        nested.push('1');
        for _ in 0..200 {
            nested.push(')');
        }
        assert!(CompiledExpr::compile(&nested, &names(&[])).is_err());
    }

    #[test]
    fn math_errors_are_detected() {
        for (expression, x) in [
            ("1/0", 0.0),
            ("0/0", 0.0),
            ("1/x", 0.0),
            ("sqrt(-1)", 0.0),
            ("sqrt(x)", -1.0),
            ("pow(-1, 0.5)", 0.0),
            ("pow(0, -1)", 0.0),
            ("fmod(1, 0)", 0.0),
            ("log(0)", 0.0),
            ("log(-1)", 0.0),
            ("asin(2)", 0.0),
            ("1/0 + 1", 0.0),
            ("atan(1/0)", 0.0),
            ("min(3, 1/0)", 0.0),
        ] {
            let expr = compile(expression);
            assert_eq!(
                expr.eval(0.0, &[x]),
                Err(EvalError::Math),
                "{expression} at x={x}"
            );
        }
        let expr = compile("sqrt(x) + 1 / max(0, x)");
        for (x, expected) in [
            (-1.0, Err(EvalError::Math)),
            (0.0, Err(EvalError::Math)),
            (1.0, Ok(2.0)),
        ] {
            assert_eq!(expr.eval(0.0, &[x]), expected);
        }
    }

    #[test]
    fn path_parser_matches_blender() {
        assert_eq!(
            parse_rna_path("[\"cog_turn\"]"),
            Some(vec![PathSegment::Key("cog_turn".to_owned())])
        );
        assert_eq!(
            parse_rna_path("[\"a b\"][\"c\"]"),
            Some(vec![
                PathSegment::Key("a b".to_owned()),
                PathSegment::Key("c".to_owned()),
            ])
        );
        assert_eq!(
            parse_rna_path("[\"q\\\"uote\"]"),
            Some(vec![PathSegment::Key("q\"uote".to_owned())])
        );
        assert_eq!(
            parse_rna_path("[\"vec\"][0]"),
            Some(vec![
                PathSegment::Key("vec".to_owned()),
                PathSegment::Index(0),
            ])
        );
        assert_eq!(
            parse_rna_path("[\"vec\"].x"),
            Some(vec![
                PathSegment::Key("vec".to_owned()),
                PathSegment::Member("x".to_owned()),
            ])
        );
        assert_eq!(parse_rna_path(""), None);
        assert_eq!(parse_rna_path("[\"unterminated]"), None);
        assert_eq!(parse_rna_path("[]"), None);
        assert_eq!(parse_rna_path("[\"a\""), None);
        assert_eq!(parse_rna_path("[00]"), None);
        assert_eq!(parse_rna_path("[-1]"), Some(vec![PathSegment::Index(-1)]));
    }

    #[test]
    fn driver_modes_and_channels_write_values() {
        let expr = compile("x*3");
        let drivers = Drivers {
            twists: Vec::new(),
            guards: Vec::new(),
            warnings: Vec::new(),
            drivers: vec![
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "pose.bones[\"a\"].location".to_owned(),
                    index: 0,
                    kind: DriverKind::Python,
                    vars: vec![2.0],
                    expr: Some(expr),
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "sum".to_owned(),
                    index: 0,
                    kind: DriverKind::Sum,
                    vars: vec![1.0, 2.0, 3.0],
                    expr: None,
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "avg".to_owned(),
                    index: 1,
                    kind: DriverKind::Average,
                    vars: vec![2.0, 4.0],
                    expr: None,
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "min".to_owned(),
                    index: 0,
                    kind: DriverKind::Min,
                    vars: vec![3.0, 1.0, 2.0],
                    expr: None,
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "max".to_owned(),
                    index: 0,
                    kind: DriverKind::Max,
                    vars: vec![3.0, 1.0, 2.0],
                    expr: None,
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "stored".to_owned(),
                    index: 0,
                    kind: DriverKind::Stored(0.25),
                    vars: Vec::new(),
                    expr: None,
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "frame".to_owned(),
                    index: 0,
                    kind: DriverKind::Python,
                    vars: Vec::new(),
                    expr: Some(compile("frame*2")),
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "error".to_owned(),
                    index: 0,
                    kind: DriverKind::Python,
                    vars: Vec::new(),
                    expr: Some(compile("1/0")),
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "nonfinite".to_owned(),
                    index: 0,
                    kind: DriverKind::Python,
                    vars: Vec::new(),
                    expr: Some(compile("1e999")),
                },
                Driver {
                    remap: None,
                    modifiers: None,
                    self_vals: Vec::new(),
                    path: "empty".to_owned(),
                    index: 0,
                    kind: DriverKind::Python,
                    vars: Vec::new(),
                    expr: None,
                },
            ],
        };
        let mut values = BTreeMap::new();
        drivers.evaluate(3.0, &mut values).unwrap();
        assert_eq!(values[&("pose.bones[\"a\"].location".to_owned(), 0)], 6.0);
        assert_eq!(values[&("sum".to_owned(), 0)], 6.0);
        assert_eq!(values[&("avg".to_owned(), 1)], 3.0);
        assert_eq!(values[&("min".to_owned(), 0)], 1.0);
        assert_eq!(values[&("max".to_owned(), 0)], 3.0);
        assert_eq!(values[&("stored".to_owned(), 0)], 0.25);
        assert_eq!(values[&("frame".to_owned(), 0)], 6.0);
        assert_eq!(values[&("error".to_owned(), 0)], 0.0);
        assert_eq!(values[&("nonfinite".to_owned(), 0)], 0.0);
        assert_eq!(values[&("empty".to_owned(), 0)], 0.0);
    }
}