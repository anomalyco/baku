use crate::{Engine, Mesh, Result, Vec3, Vec4, check_size, ensure};

const MAX_DEPTH: u32 = 64;
const MAX_NODES: u32 = 512;
const MAX_RAMP_STOPS: usize = 16;
const MAX_NOISE_DETAIL: u32 = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
pub enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Debug)]
pub enum FieldExpr {
    Position,
    Normal,
    Index,
    Float(f32),
    Vector(Vec3),
    Bool(bool),
    Add(Box<FieldExpr>, Box<FieldExpr>),
    Subtract(Box<FieldExpr>, Box<FieldExpr>),
    Multiply(Box<FieldExpr>, Box<FieldExpr>),
    Divide(Box<FieldExpr>, Box<FieldExpr>),
    Min(Box<FieldExpr>, Box<FieldExpr>),
    Max(Box<FieldExpr>, Box<FieldExpr>),
    Clamp(Box<FieldExpr>, Box<FieldExpr>, Box<FieldExpr>),
    CombineXYZ(Box<FieldExpr>, Box<FieldExpr>, Box<FieldExpr>),
    SeparateXYZ(Box<FieldExpr>, Axis),
    Dot(Box<FieldExpr>, Box<FieldExpr>),
    Cross(Box<FieldExpr>, Box<FieldExpr>),
    Normalize(Box<FieldExpr>),
    Length(Box<FieldExpr>),
    Absolute(Box<FieldExpr>),
    Sine(Box<FieldExpr>),
    Cosine(Box<FieldExpr>),
    MapRange {
        value: Box<FieldExpr>,
        from_min: Box<FieldExpr>,
        from_max: Box<FieldExpr>,
        to_min: Box<FieldExpr>,
        to_max: Box<FieldExpr>,
        clamp: bool,
    },
    MapRangeSmooth {
        value: Box<FieldExpr>,
        from_min: Box<FieldExpr>,
        from_max: Box<FieldExpr>,
        to_min: Box<FieldExpr>,
        to_max: Box<FieldExpr>,
        smoother: bool,
    },
    ColorRamp {
        fac: Box<FieldExpr>,
        stops: Vec<(f32, Vec3)>,
    },
    Noise3D {
        position: Box<FieldExpr>,
        detail: u32,
        roughness: f32,
    },
    Voronoi3D {
        position: Box<FieldExpr>,
    },
    Compare {
        a: Box<FieldExpr>,
        b: Box<FieldExpr>,
        op: CompareOp,
    },
    Select {
        condition: Box<FieldExpr>,
        if_true: Box<FieldExpr>,
        if_false: Box<FieldExpr>,
    },
}

fn validate(expr: &FieldExpr, depth: u32, count: &mut u32) -> Result<()> {
    ensure!(
        depth <= MAX_DEPTH,
        "field expression exceeds maximum depth {MAX_DEPTH}"
    );
    *count += 1;
    ensure!(
        *count <= MAX_NODES,
        "field expression exceeds maximum node count {MAX_NODES}"
    );
    let next = depth + 1;
    match expr {
        FieldExpr::Position | FieldExpr::Normal | FieldExpr::Index => Ok(()),
        FieldExpr::Float(v) => {
            ensure!(v.is_finite(), "field float must be finite");
            Ok(())
        }
        FieldExpr::Vector(v) => {
            ensure!(v.is_finite(), "field vector must be finite");
            Ok(())
        }
        FieldExpr::Bool(_) => Ok(()),
        FieldExpr::Dot(a, b)
        | FieldExpr::Cross(a, b)
        | FieldExpr::Add(a, b)
        | FieldExpr::Subtract(a, b)
        | FieldExpr::Multiply(a, b)
        | FieldExpr::Divide(a, b)
        | FieldExpr::Min(a, b)
        | FieldExpr::Max(a, b)
        | FieldExpr::Compare { a, b, .. } => {
            validate(a, next, count)?;
            validate(b, next, count)
        }
        FieldExpr::Clamp(a, b, c) | FieldExpr::CombineXYZ(a, b, c) => {
            validate(a, next, count)?;
            validate(b, next, count)?;
            validate(c, next, count)
        }
        FieldExpr::Normalize(v)
        | FieldExpr::Length(v)
        | FieldExpr::Absolute(v)
        | FieldExpr::Sine(v)
        | FieldExpr::Cosine(v)
        | FieldExpr::SeparateXYZ(v, _)
        | FieldExpr::Voronoi3D { position: v } => validate(v, next, count),
        FieldExpr::MapRange {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            ..
        }
        | FieldExpr::MapRangeSmooth {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            ..
        } => {
            validate(value, next, count)?;
            validate(from_min, next, count)?;
            validate(from_max, next, count)?;
            validate(to_min, next, count)?;
            validate(to_max, next, count)
        }
        FieldExpr::ColorRamp { fac, stops } => {
            validate(fac, next, count)?;
            ensure!(
                !stops.is_empty() && stops.len() <= MAX_RAMP_STOPS,
                "color ramp requires 1..={MAX_RAMP_STOPS} stops"
            );
            ensure!(
                stops.iter().all(|(p, c)| p.is_finite() && c.is_finite()),
                "color ramp stops must be finite"
            );
            ensure!(
                stops.windows(2).all(|w| w[0].0 <= w[1].0),
                "color ramp stops must be ordered by position"
            );
            Ok(())
        }
        FieldExpr::Noise3D {
            position,
            detail,
            roughness,
        } => {
            validate(position, next, count)?;
            ensure!(
                *detail <= MAX_NOISE_DETAIL,
                "noise detail must be at most {MAX_NOISE_DETAIL}"
            );
            ensure!(
                (0.0..=1.0).contains(roughness),
                "roughness must be in 0..=1"
            );
            Ok(())
        }
        FieldExpr::Select {
            condition,
            if_true,
            if_false,
        } => {
            validate(condition, next, count)?;
            validate(if_true, next, count)?;
            validate(if_false, next, count)
        }
    }
}

struct CpuCtx {
    position: Vec3,
    normal: Vec3,
    index: u32,
}

fn div_guard(a: f32, b: f32) -> f32 {
    if b.abs() > 1e-12 { a / b } else { 0.0 }
}

fn ramp_cpu(t: f32, stops: &[(f32, Vec3)]) -> Vec3 {
    let t = t.clamp(0.0, 1.0);
    let mut color = stops[0].1;
    for w in stops.windows(2) {
        let (a, b) = (w[0], w[1]);
        if t >= a.0 {
            let denom = b.0 - a.0;
            let f = if denom.abs() > 1e-12 {
                ((t - a.0) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            color = a.1.lerp(b.1, f);
        }
    }
    color
}

fn finite(v: Vec3) -> Vec3 {
    v.map(|x| if x.is_finite() { x } else { 0. })
}
fn eval_cpu(expr: &FieldExpr, ctx: &CpuCtx) -> Vec3 {
    finite(match expr {
        FieldExpr::Position => ctx.position,
        FieldExpr::Normal => ctx.normal,
        FieldExpr::Index => Vec3::splat(ctx.index as f32),
        FieldExpr::Float(v) => Vec3::splat(*v),
        FieldExpr::Vector(v) => *v,
        FieldExpr::Bool(b) => Vec3::splat(if *b { 1.0 } else { 0.0 }),
        FieldExpr::Add(a, b) => eval_cpu(a, ctx) + eval_cpu(b, ctx),
        FieldExpr::Subtract(a, b) => eval_cpu(a, ctx) - eval_cpu(b, ctx),
        FieldExpr::Multiply(a, b) => eval_cpu(a, ctx) * eval_cpu(b, ctx),
        FieldExpr::Divide(a, b) => {
            let av = eval_cpu(a, ctx);
            let bv = eval_cpu(b, ctx);
            Vec3::new(
                div_guard(av.x, bv.x),
                div_guard(av.y, bv.y),
                div_guard(av.z, bv.z),
            )
        }
        FieldExpr::Min(a, b) => eval_cpu(a, ctx).min(eval_cpu(b, ctx)),
        FieldExpr::Max(a, b) => eval_cpu(a, ctx).max(eval_cpu(b, ctx)),
        FieldExpr::Clamp(a, b, c) => eval_cpu(a, ctx).max(eval_cpu(b, ctx)).min(eval_cpu(c, ctx)),
        FieldExpr::CombineXYZ(x, y, z) => {
            Vec3::new(eval_cpu(x, ctx).x, eval_cpu(y, ctx).x, eval_cpu(z, ctx).x)
        }
        FieldExpr::SeparateXYZ(v, axis) => Vec3::splat(eval_cpu(v, ctx)[*axis as usize]),
        FieldExpr::Dot(a, b) => Vec3::splat(eval_cpu(a, ctx).dot(eval_cpu(b, ctx))),
        FieldExpr::Cross(a, b) => eval_cpu(a, ctx).cross(eval_cpu(b, ctx)),
        FieldExpr::Length(a) => Vec3::splat(eval_cpu(a, ctx).length()),
        FieldExpr::Normalize(a) => eval_cpu(a, ctx).normalize_or_zero(),
        FieldExpr::Absolute(a) => {
            let v = eval_cpu(a, ctx);
            Vec3::new(v.x.abs(), v.y.abs(), v.z.abs())
        }
        FieldExpr::Sine(a) => {
            let v = eval_cpu(a, ctx);
            Vec3::new(v.x.sin(), v.y.sin(), v.z.sin())
        }
        FieldExpr::Cosine(a) => {
            let v = eval_cpu(a, ctx);
            Vec3::new(v.x.cos(), v.y.cos(), v.z.cos())
        }
        FieldExpr::MapRange {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            clamp,
        } => {
            let v = eval_cpu(value, ctx).x;
            let fmin = eval_cpu(from_min, ctx).x;
            let fmax = eval_cpu(from_max, ctx).x;
            let tmin = eval_cpu(to_min, ctx).x;
            let tmax = eval_cpu(to_max, ctx).x;
            let denom = fmax - fmin;
            let mut t = if denom.abs() > 1e-12 {
                (v - fmin) / denom
            } else {
                0.0
            };
            if *clamp {
                t = t.clamp(0.0, 1.0);
            }
            Vec3::splat(tmin + t * (tmax - tmin))
        }
        FieldExpr::MapRangeSmooth {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            smoother,
        } => {
            let v = eval_cpu(value, ctx).x;
            let fmin = eval_cpu(from_min, ctx).x;
            let fmax = eval_cpu(from_max, ctx).x;
            let tmin = eval_cpu(to_min, ctx).x;
            let tmax = eval_cpu(to_max, ctx).x;
            let denom = fmax - fmin;
            let raw = if denom.abs() > 1e-12 {
                (v - fmin) / denom
            } else {
                0.0
            };
            let t = raw.clamp(0.0, 1.0);
            let factor = if *smoother {
                t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
            } else {
                (3.0 - 2.0 * t) * (t * t)
            };
            Vec3::splat(tmin + factor * (tmax - tmin))
        }
        FieldExpr::ColorRamp { fac, stops } => ramp_cpu(eval_cpu(fac, ctx).x, stops),
        FieldExpr::Noise3D {
            position,
            detail,
            roughness,
        } => Vec3::splat(crate::noise::noise3d(
            eval_cpu(position, ctx),
            *detail,
            *roughness,
        )),
        FieldExpr::Voronoi3D { position } => {
            Vec3::splat(crate::noise::voronoi3d(eval_cpu(position, ctx)))
        }
        FieldExpr::Compare { a, b, op } => {
            let av = eval_cpu(a, ctx).x;
            let bv = eval_cpu(b, ctx).x;
            let cond = match op {
                CompareOp::Eq => av == bv,
                CompareOp::Ne => av != bv,
                CompareOp::Lt => av < bv,
                CompareOp::Le => av <= bv,
                CompareOp::Gt => av > bv,
                CompareOp::Ge => av >= bv,
            };
            Vec3::splat(if cond { 1.0 } else { 0.0 })
        }
        FieldExpr::Select {
            condition,
            if_true,
            if_false,
        } => {
            if eval_cpu(condition, ctx).x != 0.0 {
                eval_cpu(if_true, ctx)
            } else {
                eval_cpu(if_false, ctx)
            }
        }
    })
}

fn f32_lit(v: f32) -> String {
    format!("{v:.8e}")
}

struct WgslCompiler {
    body: String,
    module: String,
    temp: u32,
    ramp: u32,
    used_noise: bool,
}

impl WgslCompiler {
    fn let_expr(&mut self, rhs: String) -> String {
        let name = format!("t{}", self.temp);
        self.temp += 1;
        self.body.push_str("    let ");
        self.body.push_str(&name);
        self.body.push_str(" = ");
        self.body.push_str(&format!("field_finite({rhs})"));
        self.body.push_str(";\n");
        name
    }

    fn compile(&mut self, expr: &FieldExpr) -> String {
        match expr {
            FieldExpr::Position => "in_pos".to_string(),
            FieldExpr::Normal => "in_norm".to_string(),
            FieldExpr::Index => "vec3<f32>(f32(v_idx))".to_string(),
            FieldExpr::Float(v) => format!("field_finite(vec3f({}))", f32_lit(*v)),
            FieldExpr::Vector(v) => format!(
                "field_finite(vec3f({},{},{}))",
                f32_lit(v.x),
                f32_lit(v.y),
                f32_lit(v.z)
            ),
            FieldExpr::Bool(b) => {
                format!("vec3<f32>({})", if *b { "1.0" } else { "0.0" })
            }
            FieldExpr::Add(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("({a} + {b})"))
            }
            FieldExpr::Subtract(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("({a} - {b})"))
            }
            FieldExpr::Multiply(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("({a} * {b})"))
            }
            FieldExpr::Divide(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("field_divide({a}, {b})"))
            }
            FieldExpr::Min(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("min({a}, {b})"))
            }
            FieldExpr::Max(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("max({a}, {b})"))
            }
            FieldExpr::Clamp(a, b, c) => {
                let a = self.compile(a);
                let b = self.compile(b);
                let c = self.compile(c);
                self.let_expr(format!("min(max({a},{b}),{c})"))
            }
            FieldExpr::CombineXYZ(x, y, z) => {
                let x = self.compile(x);
                let y = self.compile(y);
                let z = self.compile(z);
                self.let_expr(format!("vec3<f32>({x}.x, {y}.x, {z}.x)"))
            }
            FieldExpr::SeparateXYZ(v, axis) => {
                let a = self.compile(v);
                self.let_expr(format!("vec3f({a}[{}])", *axis as usize))
            }
            FieldExpr::Dot(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("vec3f(dot({a},{b}))"))
            }
            FieldExpr::Cross(a, b) => {
                let a = self.compile(a);
                let b = self.compile(b);
                self.let_expr(format!("cross({a},{b})"))
            }
            FieldExpr::Normalize(v) => {
                let a = self.compile(v);
                self.let_expr(format!("field_unit({a})"))
            }
            FieldExpr::Length(v) => {
                let a = self.compile(v);
                self.let_expr(format!("vec3f(length({a}))"))
            }
            FieldExpr::Absolute(v) => {
                let a = self.compile(v);
                self.let_expr(format!("abs({a})"))
            }
            FieldExpr::Sine(v) => {
                let a = self.compile(v);
                self.let_expr(format!("sin({a})"))
            }
            FieldExpr::Cosine(v) => {
                let a = self.compile(v);
                self.let_expr(format!("cos({a})"))
            }
            FieldExpr::MapRange {
                value,
                from_min,
                from_max,
                to_min,
                to_max,
                clamp,
            } => {
                let v = self.compile(value);
                let fmin = self.compile(from_min);
                let fmax = self.compile(from_max);
                let tmin = self.compile(to_min);
                let tmax = self.compile(to_max);
                let denom = format!("({fmax}.x - {fmin}.x)");
                let mut t = format!("field_divide(vec3f({v}.x - {fmin}.x), vec3f({denom})).x");
                if *clamp {
                    t = format!("clamp({t}, 0.0, 1.0)");
                }
                self.let_expr(format!("vec3<f32>({tmin}.x + {t} * ({tmax}.x - {tmin}.x))"))
            }
            FieldExpr::MapRangeSmooth {
                value,
                from_min,
                from_max,
                to_min,
                to_max,
                smoother,
            } => {
                let v = self.compile(value);
                let fmin = self.compile(from_min);
                let fmax = self.compile(from_max);
                let tmin = self.compile(to_min);
                let tmax = self.compile(to_max);
                let denom = format!("({fmax}.x - {fmin}.x)");
                let raw = format!(
                    "clamp(field_divide(vec3f({v}.x - {fmin}.x), vec3f({denom})).x, 0.0, 1.0)"
                );
                let t = self.let_expr(format!("vec3<f32>({raw})"));
                let factor = if *smoother {
                    format!("({t}.x * {t}.x * {t}.x * ({t}.x * ({t}.x * 6.0 - 15.0) + 10.0))")
                } else {
                    format!("((3.0 - 2.0 * {t}.x) * ({t}.x * {t}.x))")
                };
                self.let_expr(format!(
                    "vec3<f32>({tmin}.x + {factor} * ({tmax}.x - {tmin}.x))"
                ))
            }
            FieldExpr::ColorRamp { fac, stops } => {
                let fac = self.compile(fac);
                let name = format!("ramp_{}", self.ramp);
                self.ramp += 1;
                let n = stops.len();
                let mut arr = String::new();
                for (i, (p, c)) in stops.iter().enumerate() {
                    if i > 0 {
                        arr.push_str(", ");
                    }
                    arr.push_str(&format!(
                        "vec4<f32>({},{},{},{})",
                        f32_lit(*p),
                        f32_lit(c.x),
                        f32_lit(c.y),
                        f32_lit(c.z)
                    ));
                }
                let stops_name = format!("{name}_stops");
                self.module.push_str(&format!(
                    "var<private> {stops_name}: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>({arr});\n"
                ));
                self.module.push_str(&format!(
                    "fn {name}(ramp_t: f32) -> vec3<f32> {{\n    let t = clamp(ramp_t, 0.0, 1.0);\n    var c = {stops_name}[0].yzw;\n    for (var i = 1u; i < {n}u; i = i + 1u) {{\n        let a = {stops_name}[i - 1u];\n        let b = {stops_name}[i];\n        if (t >= a.x) {{\n            let denom = b.x - a.x;\n            let f = select(0.0, (t - a.x) / denom, abs(denom) > 1e-12);\n            c = mix(a.yzw, b.yzw, clamp(f, 0.0, 1.0));\n        }}\n    }}\n    return c;\n}}\n"
                ));
                self.let_expr(format!("{name}({fac}.x)"))
            }
            FieldExpr::Noise3D {
                position,
                detail,
                roughness,
            } => {
                self.used_noise = true;
                let p = self.compile(position);
                self.let_expr(format!(
                    "vec3<f32>(noise3d({p}, {detail}u, {}))",
                    f32_lit(*roughness)
                ))
            }
            FieldExpr::Voronoi3D { position } => {
                self.used_noise = true;
                let p = self.compile(position);
                self.let_expr(format!("vec3<f32>(voronoi3d({p}))"))
            }
            FieldExpr::Compare { a, b, op } => {
                let a = self.compile(a);
                let b = self.compile(b);
                let op_str = match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ne => "!=",
                    CompareOp::Lt => "<",
                    CompareOp::Le => "<=",
                    CompareOp::Gt => ">",
                    CompareOp::Ge => ">=",
                };
                self.let_expr(format!("vec3<f32>(select(0.0, 1.0, {a}.x {op_str} {b}.x))"))
            }
            FieldExpr::Select {
                condition,
                if_true,
                if_false,
            } => {
                let cond = self.compile(condition);
                let if_true = self.compile(if_true);
                let if_false = self.compile(if_false);
                self.let_expr(format!("select({if_false}, {if_true}, {cond}.x != 0.0)"))
            }
        }
    }
}

fn build_shader(compiler: &WgslCompiler, position: &str, offset: &str, selection: &str) -> String {
    let mut src = String::new();
    if compiler.used_noise {
        src.push_str(crate::noise::WGSL);
        src.push('\n');
    }
    src.push_str(&compiler.module);
    // WGSL folds both operands of select. Guard the divisor before the
    // division so a constant zero cannot produce an infinite literal.
    src.push_str(
        r#"
fn field_finite(x:vec3f)->vec3f{
    let exponent=bitcast<vec3u>(x)&vec3u(0x7f800000u);
    return select(x,vec3f(0),exponent==vec3u(0x7f800000u));
}
fn field_divide(a:vec3f,b:vec3f)->vec3f{
    let valid=abs(b)>vec3f(1e-12);
    return select(vec3f(0),a,valid)/select(vec3f(1),b,valid);
}
fn field_unit(a:vec3f)->vec3f{
    let len=length(a);
    if len>0. {return a/len;}
    return vec3f(0);
}
"#,
    );
    src.push_str("@group(0) @binding(0) var<storage, read> f_positions: array<vec4<f32>>;\n");
    src.push_str("@group(0) @binding(1) var<storage, read> f_normals: array<vec4<f32>>;\n");
    src.push_str("@group(0) @binding(2) var<storage, read_write> f_output: array<vec4<f32>>;\n");
    src.push_str("@compute @workgroup_size(64)\n");
    src.push_str("fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    src.push_str("    let v_idx = gid.x;\n");
    src.push_str("    if (v_idx >= arrayLength(&f_output)) { return; }\n");
    src.push_str("    let in_pos = f_positions[v_idx].xyz;\n");
    src.push_str("    let in_norm = f_normals[v_idx].xyz;\n");
    src.push_str(&compiler.body);
    src.push_str(&format!("    let sel = ({selection}).x;\n"));
    src.push_str(&format!(
        "    let new_pos = select(in_pos, field_finite(({position}) + ({offset})), sel != 0.0);\n"
    ));
    src.push_str("    f_output[v_idx] = vec4<f32>(new_pos, 1.0);\n");
    src.push_str("}\n");
    src
}

pub fn set_position(
    e: &Engine,
    m: &Mesh,
    position: &FieldExpr,
    offset: &FieldExpr,
    selection: &FieldExpr,
) -> Result<Mesh> {
    let mut count = 0;
    validate(position, 1, &mut count)?;
    validate(offset, 1, &mut count)?;
    validate(selection, 1, &mut count)?;

    let n = m.vertex_count();
    if n == 0 {
        return Ok(m.clone());
    }
    check_size(n)?;

    let new_positions = if e.is_gpu() {
        let out = e.alloc::<Vec4>(n)?;
        let mut compiler = WgslCompiler {
            body: String::new(),
            module: String::new(),
            temp: 0,
            ramp: 0,
            used_noise: false,
        };
        let pos_expr = compiler.compile(position);
        let off_expr = compiler.compile(offset);
        let sel_expr = compiler.compile(selection);
        let src = build_shader(&compiler, &pos_expr, &off_expr, &sel_expr);
        e.dispatch(
            "field_set_position",
            &src,
            n,
            &[&m.positions, &m.normals, &out],
        )?;
        out
    } else {
        let positions = m.positions.cpu()?;
        ensure!(
            positions.len() == n,
            "position buffer length does not match vertex count"
        );
        let normals = m.normals.cpu()?;
        ensure!(
            normals.len() == n,
            "normal buffer length does not match vertex count"
        );
        let mut result = Vec::with_capacity(n);
        for (i, p4) in positions.iter().enumerate() {
            let orig = Vec3::new(p4.x, p4.y, p4.z);
            let n4 = normals[i];
            let ctx = CpuCtx {
                position: orig,
                normal: Vec3::new(n4.x, n4.y, n4.z),
                index: i as u32,
            };
            let pos = eval_cpu(position, &ctx);
            let off = eval_cpu(offset, &ctx);
            let sel = eval_cpu(selection, &ctx).x != 0.0;
            let p = if sel { finite(pos + off) } else { orig };
            result.push(Vec4::new(p.x, p.y, p.z, 1.0));
        }
        e.upload(&result)?
    };

    Mesh::from_parts(
        e,
        new_positions,
        m.uvs.clone(),
        (*m.topology).clone(),
        m.materials.clone(),
        m.smooth.clone(),
    )
}

#[cfg(test)]
mod tests {
    use super::{CompareOp, FieldExpr, set_position};
    use crate::{Engine, Mesh, Topology, Vec2, Vec3, Vec4};

    #[test]
    fn set_position_offset_selection_cpu() -> crate::Result<()> {
        let e = Engine::cpu();
        let mut topo = Topology::default();
        topo.push(&[0, 1, 2]);
        let m = Mesh::new(&e, &[Vec3::ZERO, Vec3::X, Vec3::Y], topo, &[Vec2::ZERO; 3])?;

        let position = FieldExpr::Position;
        let offset = FieldExpr::Vector(Vec3::new(1.0, 0.0, 0.0));
        let selection = FieldExpr::Compare {
            a: Box::new(FieldExpr::Index),
            b: Box::new(FieldExpr::Float(0.0)),
            op: CompareOp::Gt,
        };

        let out = set_position(&e, &m, &position, &offset, &selection)?;
        let ps = out.positions.cpu()?;
        assert_eq!(ps[0], Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert_eq!(ps[1], Vec4::new(2.0, 0.0, 0.0, 1.0));
        assert_eq!(ps[2], Vec4::new(1.0, 1.0, 0.0, 1.0));
        Ok(())
    }
}
