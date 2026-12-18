//! Only owned coordinates and topology leave the RNA scope. In particular
//! depsgraph instance iterator pointers cannot be retained across calls.
mod batch;
mod capture;
use super::{
    lint::{geometry::Surface, mesh},
    validation,
};
use crate::{
    CommandContext,
    handlers::asset::{
        rna::{Arg, R},
        unit_scale_cm,
    },
};
use ba_protocol::CommandError;
use glam::{DMat4, DVec3, Vec3};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock, Weak};

#[derive(Default)]
pub(super) struct Geometry {
    pub points: Vec<DVec3>,
    pub faces: Vec<[usize; 3]>,
    surface: OnceLock<Surface>,
}

// Cache only owned geometry. A datablock or frame number is not a
// revision: modifiers and arbitrary script writes can change either
// mesh at the same frame. Compare all four inputs before reusing a BVH.
struct Entry {
    world: DMat4,
    coords: Vec<f32>,
    corners: Vec<i32>,
    indices: Vec<i32>,
    geometry: Arc<Geometry>,
}
thread_local! {
    static RECENT: std::cell::RefCell<Vec<Entry>> = const {std::cell::RefCell::new(Vec::new())};
}

impl Geometry {
    fn surface(&self) -> &Surface {
        self.surface
            .get_or_init(|| Surface::new(&self.points, &self.faces))
    }

    fn single(mesh: R, world: DMat4) -> Result<Arc<Self>, String> {
        mesh.invoke("calc_loop_triangles")?;
        let corners = mesh.ptr("loop_triangles")?.ints("loops", 3)?;
        let indices = mesh.ptr("loops")?.ints("vertex_index", 1)?;
        let coords = mesh.ptr("vertices")?.floats("co", 3)?;
        let cacheable = (12288..=600000).contains(&corners.len())
            && coords.len() <= 600000
            && indices.len() <= 600000;
        if cacheable
            && let Some(hit) = RECENT.with_borrow(|entries| {
                entries
                    .iter()
                    .find(|e| {
                        e.world == world
                            && e.coords == coords
                            && e.corners == corners
                            && e.indices == indices
                    })
                    .map(|e| Arc::clone(&e.geometry))
            })
        {
            return Ok(hit);
        }
        let reflected = world.determinant() < 0.;
        let geometry = Arc::new(Self {
            points: coords
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| world.transform_point3(Vec3::from_array(*p).as_dvec3()))
                .collect(),
            faces: corners
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    let mut f = t.map(|i| indices[i as usize] as usize);
                    if reflected {
                        f.swap(1, 2);
                    }
                    f
                })
                .collect(),
            surface: OnceLock::new(),
        });
        if cacheable {
            RECENT.with_borrow_mut(|entries| {
                if entries.len() == 2 {
                    entries.remove(0);
                }
                entries.push(Entry {
                    world,
                    coords,
                    corners,
                    indices,
                    geometry: Arc::clone(&geometry),
                });
            });
        }
        Ok(geometry)
    }

    fn object(source: R, parent: DMat4, depth: usize) -> Result<Arc<Self>, String> {
        if depth > 32 {
            return Err("Recursive collection instance".into());
        }
        let context = R::context()?;
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        let evaluated = source.call("evaluated_get", &[graph])?;
        let world = parent * evaluated.matrix("matrix_world")?.as_dmat4();
        if evaluated.string("instance_type")? == "COLLECTION" {
            let collection = source.ptr("instance_collection")?;
            let offset = Vec3::from_slice(&collection.array("instance_offset")?).as_dvec3();
            let matrix = world * DMat4::from_translation(-offset);
            let mut out = Self::default();
            for child in collection.ptr("all_objects")?.items()? {
                if !child.boolean("hide_render")? {
                    let part = Self::object(child, matrix, depth + 1)?;
                    let base = out.points.len();
                    out.points.extend_from_slice(&part.points);
                    out.faces
                        .extend(part.faces.iter().map(|t| t.map(|i| i + base)));
                }
            }
            return Ok(Arc::new(out));
        }
        if source.string("type")? != "MESH" {
            if depth > 0 {
                return Ok(Arc::default());
            }
            return Err("Expected a mesh or collection instance".into());
        }
        let mut realize = false;
        let mut override_render = false;
        for m in source.ptr("modifiers")?.items()? {
            let render = m.boolean("show_render")?;
            override_render |= m.boolean("show_viewport")? != render;
            let kind = m.string("type")?;
            realize |= render && kind == "NODES";
            override_render |= render
                && matches!(kind.as_str(), "SUBSURF" | "MULTIRES")
                && m.int("levels")? != m.int("render_levels")?;
        }
        if !realize && !override_render {
            return Self::single(evaluated.ptr("data")?, world);
        }

        // Use an isolated modifier stack. Never toggle settings on the
        // source; GN's mesh and its instances must both reach the output.
        let data = R::data()?;
        let objects = data.ptr("objects")?;
        let groups = data.ptr("node_groups")?;
        let copy = source.call("copy", &[])?;
        let mut temporary = None;
        let result = (|| {
            context
                .ptr("scene")?
                .ptr("collection")?
                .ptr("objects")?
                .exec("link", &[Arg::Ptr(copy)])?;
            let modifiers = copy.ptr("modifiers")?;
            for m in modifiers.items()? {
                let render = m.boolean("show_render")?;
                m.set_bool("show_viewport", render)?;
                if render && matches!(m.string("type")?.as_str(), "SUBSURF" | "MULTIRES") {
                    m.write("levels", Arg::Num(m.int("render_levels")? as f64))?;
                }
            }
            if realize {
                let group = groups.make(
                    "new",
                    &[Arg::Str("Section geometry"), Arg::Str("GeometryNodeTree")],
                )?;
                temporary = Some(group);
                for direction in ["INPUT", "OUTPUT"] {
                    group.ptr("interface")?.make(
                        "new_socket",
                        &[
                            Arg::Str("Geometry"),
                            Arg::Skip,
                            Arg::Str(direction),
                            Arg::Str("NodeSocketGeometry"),
                        ],
                    )?;
                }
                let node = |kind| group.ptr("nodes")?.make("new", &[Arg::Str(kind)]);
                let input = node("NodeGroupInput")?;
                let realize = node("GeometryNodeRealizeInstances")?;
                let output = node("NodeGroupOutput")?;
                for (from, to) in [(input, realize), (realize, output)] {
                    group.ptr("links")?.exec(
                        "new",
                        &[
                            Arg::Ptr(to.ptr("inputs")?.at(0)?),
                            Arg::Ptr(from.ptr("outputs")?.at(0)?),
                        ],
                    )?;
                }
                modifiers
                    .make("new", &[Arg::Str("Realize"), Arg::Str("NODES")])?
                    .set_ptr("node_group", Some(group))?;
            }
            let graph = context.call("evaluated_depsgraph_get", &[])?;
            let object = copy.call("evaluated_get", &[graph])?;
            Self::single(object.ptr("data")?, world)
        })();
        let mut cleanup = objects.exec("remove", &[Arg::Ptr(copy), Arg::Bool(true)]);
        if let Some(group) = temporary {
            cleanup = cleanup.and(groups.exec("remove", &[Arg::Ptr(group), Arg::Bool(true)]));
        }
        cleanup.and(result)
    }
}

fn snapshot(scene: R, name: &str) -> Result<Arc<Geometry>, CommandError> {
    let source = scene
        .ptr("objects")
        .map_err(validation)?
        .named(name)
        .map_err(validation)?
        .ok_or_else(|| validation(format!("Unknown object: {name}")))?;
    let out = Geometry::object(source, DMat4::IDENTITY, 0)
        .map_err(|e| validation(format!("{name}: {e}")))?;
    if out.faces.is_empty() || out.points.iter().any(|p| !p.is_finite()) {
        return Err(validation(format!(
            "{name}: expected a nonempty finite triangle mesh"
        )));
    }
    Ok(out)
}

pub(super) fn read<const N: usize>(
    ctx: &CommandContext<'_>,
    params: &Value,
    names: [&str; N],
) -> Result<([Arc<Geometry>; N], f64), CommandError> {
    crate::handlers::scene::with_viewport_enabled(ctx.engine, &names.map(str::to_owned), || {
        mesh::with_sweep(|sweep| {
            if let Some(frame) = params["frame"].as_i64() {
                sweep.seek(frame).map_err(validation)?;
            }
            let scene = R::context()
                .and_then(|c| c.ptr("scene"))
                .map_err(validation)?;
            crate::handlers::scene::with_viewport_enabled(
                ctx.engine,
                &names.map(str::to_owned),
                || {
                    let mut meshes = std::array::from_fn(|_| Arc::default());
                    for (name, out) in names.into_iter().zip(&mut meshes) {
                        *out = snapshot(scene, name)?;
                    }
                    Ok((meshes, unit_scale_cm(scene) * 10.))
                },
            )
        })
    })
}

// The same dense pair is often queried with several thresholds. Only
// reuse a measurement after both complete geometry comparisons in
// single(). Weak references cannot keep evicted meshes or trees alive.
// Unit conversion and policy stay outside this scene-space cache.
type Measurement = (f64, DVec3, DVec3, bool);
struct LastPair {
    a: Weak<Geometry>,
    b: Weak<Geometry>,
    result: Measurement,
}

fn measure(x: &Arc<Geometry>, y: &Arc<Geometry>) -> Measurement {
    thread_local! {
        static LAST:std::cell::RefCell<Option<LastPair>>=const {std::cell::RefCell::new(None)};
    }
    let a = Arc::downgrade(x);
    let b = Arc::downgrade(y);
    if let Some(result) = LAST.with_borrow(|last| {
        last.as_ref()
            .filter(|pair| pair.a.ptr_eq(&a) && pair.b.ptr_eq(&b))
            .map(|pair| pair.result)
    }) {
        return result;
    }
    let meshes = [
        (x.points.as_slice(), x.faces.as_slice()),
        (y.points.as_slice(), y.faces.as_slice()),
    ];
    let certificate = if x.faces.len().max(y.faces.len()) >= 4096
        && (x.surface.get().is_none() || y.surface.get().is_none())
    {
        Surface::support_clearance(meshes)
    } else {
        None
    };
    let result = certificate.unwrap_or_else(|| {
        let build = |g: &Geometry| {
            g.surface();
        };
        if x.faces.len().min(y.faces.len()) >= 4096
            && rayon::current_thread_index().is_none()
            && x.surface.get().is_none()
            && y.surface.get().is_none()
        {
            std::thread::scope(|s| {
                let l = s.spawn(|| build(x));
                build(y);
                l.join().unwrap();
            })
        }
        x.surface().clearance(y.surface(), meshes)
    });

    LAST.set(Some(LastPair { a, b, result }));
    result
}

pub(super) fn clearance(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    crate::eval::flush(ctx.engine, ctx.state)?;
    let contact = params["contact_mm"].as_f64().unwrap_or(0.5);
    let near = params["near_gap_mm"].as_f64().unwrap_or(5.);
    if near < contact {
        return Err(validation("near_gap_mm must be at least contact_mm"));
    }
    if ["pairs", "frames", "frame_start", "frame_end", "frame_step"]
        .iter()
        .any(|k| params.get(k).is_some())
    {
        return batch::run(ctx, params, contact, near);
    }
    let a = params["a"].as_str().unwrap_or_default();
    let b = params["b"].as_str().unwrap_or_default();
    if a == b {
        return Err(validation("Expected distinct objects"));
    }
    // Canonical traversal also fixes witnesses for non-unique minima.
    let ([x, y], mm) = read(ctx, params, [a.min(b), a.max(b)])?;
    crate::phases::start();
    let (distance, p, q, hit) = measure(&x, &y);
    crate::phases::stop();
    let (p, q) = if a < b { (p, q) } else { (q, p) };
    let signed = distance * mm;
    let state = classify(signed, hit, contact, near)?;
    Ok(
        json!({"a":a,"b":b,"gap_mm":signed.max(0.),"signed_distance_mm":signed,"state":state,"closest_a":p.to_array(),"closest_b":q.to_array()}),
    )
}

fn classify(signed: f64, hit: bool, contact: f64, near: f64) -> Result<&'static str, CommandError> {
    if !signed.is_finite() {
        return Err(validation("Non-finite surface distance"));
    }
    let state = if hit {
        "INTERSECTING"
    } else if signed <= contact {
        "CONTACT"
    } else if signed <= near {
        "NEAR_GAP"
    } else {
        "DISJOINT"
    };
    Ok(state)
}
