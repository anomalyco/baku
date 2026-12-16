//! Measure the integer frame the sheet renders. The context graph evaluates
//! viewport settings, so mirror the render switches only for this read, then
//! restore them before rendering. Never retain evaluated IDs across updates.
use super::{Arg, R};
use glam::{DMat4, DVec3};

pub(super) struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
    pub triangles: usize,
}

impl Bounds {
    pub fn measure(scene: R, ob: R, simplify: i32) -> Result<Self, String> {
        let mut state = Evaluation::default();
        let mut bounds = Self {
            min: DVec3::INFINITY,
            max: DVec3::NEG_INFINITY,
            triangles: 0,
        };
        let result = (|| {
            let subframe = scene.num("frame_subframe")?;
            if subframe != 0. {
                let frame = scene.int("frame_current")?;
                state.undo.push(Undo::Frame(scene, frame, subframe));
                scene.frame_set(frame, 0.)?;
            }
            let layer = R::context()?.ptr("view_layer")?.ptr("layer_collection")?;
            if !camera_visible(ob)? || !render_member(layer, ob)? {
                return Err("object is hidden from renders".into());
            }
            let render = scene.ptr("render")?;
            let limit = match simplify {
                -1 if render.boolean("use_simplify")? => {
                    render.int("simplify_subdivision_render")?
                }
                n if n >= 0 => n,
                _ => i32::MAX,
            };
            // Apply the render cap explicitly, without a second viewport cap.
            state.flag(render, "use_simplify", false)?;
            state.prepare(ob, limit, 0)?;
            let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
            bounds.include(ob, graph, DMat4::IDENTITY, 0)?;
            if !bounds.min.is_finite() {
                return Err("no visible render geometry".into());
            }
            Ok(bounds)
        })();
        state.restore()?;
        result
    }

    fn include(&mut self, ob: R, graph: R, parent: DMat4, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("collection instance nesting too deep".into());
        }
        let eval = ob.call("evaluated_get", &[graph])?;
        if !camera_visible(eval)? {
            return Ok(());
        }
        let world = parent * eval.matrix("matrix_world")?.as_dmat4();
        if let Some(collection) = instances(ob)? {
            let offset = collection.array("instance_offset")?;
            let placement =
                world * DMat4::from_translation(-glam::Vec3::from_slice(&offset).as_dvec3());
            return members(collection, &mut |item| {
                self.include(item, graph, placement, depth + 1)
            });
        }
        let coords = match eval.string("type")?.as_str() {
            "MESH" => {
                let mesh = eval.ptr("data")?;
                mesh.invoke("calc_loop_triangles")?;
                self.triangles += mesh.ptr("loop_triangles")?.len()?;
                mesh.ptr("vertices")?.floats("co", 3)?
            }
            "EMPTY" | "LIGHT" | "CAMERA" => return Ok(()),
            _ => {
                let points = eval.array("bound_box")?;
                if points.iter().all(|v| *v == -1.) {
                    return Ok(());
                }
                points
            }
        };
        for xyz in coords.as_chunks::<3>().0 {
            let p = world.transform_point3(DVec3::from_array(xyz.map(f64::from)));
            if !p.is_finite() {
                return Err("non-finite geometry".into());
            }
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
        Ok(())
    }
}

fn camera_visible(ob: R) -> Result<bool, String> {
    Ok(!ob.boolean("hide_render")? && ob.boolean("visible_camera")?)
}

// A directly linked target needs at least one render-enabled path in
// the view layer. Instance members instead inherit the instancer's path.
fn render_member(layer: R, ob: R) -> Result<bool, String> {
    let collection = layer.ptr("collection")?;
    if layer.boolean("exclude")?
        || layer.boolean("indirect_only")?
        || collection.boolean("hide_render")?
    {
        return Ok(false);
    }
    if collection
        .ptr("objects")?
        .items()?
        .iter()
        .any(|item| item.0 == ob.0)
    {
        return Ok(true);
    }
    for child in layer.ptr("children")?.items()? {
        if render_member(child, ob)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn root_name(mut ob: R) -> Result<String, String> {
    while let Some(parent) = ob.opt("parent")? {
        ob = parent;
    }
    ob.string("name_full")
}

// Collection members contribute their transforms inside the instancer.
// When the same source is also linked into the scene, moving its root
// would apply the tile offset twice. Keep names across RNA handle scopes.
pub(super) fn instance_sources(
    ob: R,
    roots: &mut std::collections::HashSet<String>,
) -> Result<(), String> {
    if let Some(collection) = instances(ob)? {
        members(collection, &mut |member| {
            roots.insert(root_name(member)?);
            instance_sources(member, roots)
        })?;
    }
    Ok(())
}

fn instances(ob: R) -> Result<Option<R>, String> {
    if ob.string("instance_type")? == "COLLECTION" {
        ob.opt("instance_collection")
    } else {
        Ok(None)
    }
}

fn members(collection: R, visit: &mut impl FnMut(R) -> Result<(), String>) -> Result<(), String> {
    if collection.boolean("hide_render")? {
        return Ok(());
    }
    for ob in collection.ptr("objects")?.items()? {
        visit(ob)?;
    }
    for child in collection.ptr("children")?.items()? {
        members(child, visit)?;
    }
    Ok(())
}

enum Undo {
    Flag(R, &'static str, bool),
    Levels(R, i32),
    Frame(R, i32, f32),
    Modifier(R, R),
    Group(R, R),
}

#[derive(Default)]
struct Evaluation {
    undo: Vec<Undo>,
    prepared: std::collections::HashSet<u64>,
}

impl Evaluation {
    fn flag(&mut self, owner: R, key: &'static str, value: bool) -> Result<(), String> {
        let old = owner.boolean(key)?;
        if old != value {
            self.undo.push(Undo::Flag(owner, key, old));
            owner.set_bool(key, value)?;
        }
        Ok(())
    }

    fn prepare(&mut self, ob: R, limit: i32, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("collection instance nesting too deep".into());
        }
        if !self.prepared.insert(ob.0.to_bits()) || !camera_visible(ob)? {
            return Ok(());
        }
        self.flag(ob, "hide_viewport", false)?;
        if let Some(collection) = instances(ob)? {
            return members(collection, &mut |member| {
                self.prepare(member, limit, depth + 1)
            });
        }
        let modifiers = ob.ptr("modifiers")?;
        let mut realize = false;
        for m in modifiers.items()? {
            let render = m.boolean("show_render")?;
            self.flag(m, "show_viewport", render)?;
            if !render {
                continue;
            }
            match m.string("type")?.as_str() {
                "SUBSURF" | "MULTIRES" => {
                    let old = m.int("levels")?;
                    let levels = m.int("render_levels")?.min(limit);
                    if old != levels {
                        self.undo.push(Undo::Levels(m, old));
                        m.set_int("levels", levels)?;
                    }
                }
                "NODES" => realize = true,
                _ => {}
            }
        }
        if realize && ob.string("type")? == "MESH" {
            self.realize(modifiers)?;
        }
        Ok(())
    }

    // Depsgraph.object_instances pointers are iterator-only. Realize the
    // final GN geometry in Blender before reading its vertices and triangles.
    fn realize(&mut self, mods: R) -> Result<(), String> {
        let groups = R::data()?.ptr("node_groups")?;
        let group = groups.make(
            "new",
            &[Arg::Str(".Baku Bounds"), Arg::Str("GeometryNodeTree")],
        )?;
        self.undo.push(Undo::Group(groups, group));
        let interface = group.ptr("interface")?;
        for direction in ["INPUT", "OUTPUT"] {
            interface.make(
                "new_socket",
                &[
                    Arg::Str("Geometry"),
                    Arg::Skip,
                    Arg::Str(direction),
                    Arg::Str("NodeSocketGeometry"),
                ],
            )?;
        }
        let nodes = group.ptr("nodes")?;
        let links = group.ptr("links")?;
        let mut previous = nodes.make("new", &[Arg::Str("NodeGroupInput")])?;
        for kind in ["GeometryNodeRealizeInstances", "NodeGroupOutput"] {
            let next = nodes.make("new", &[Arg::Str(kind)])?;
            links.exec(
                "new",
                &[
                    Arg::Ptr(next.ptr("inputs")?.at(0)?),
                    Arg::Ptr(previous.ptr("outputs")?.at(0)?),
                ],
            )?;
            previous = next;
        }
        let modifier = mods.make("new", &[Arg::Str(".Baku Bounds"), Arg::Str("NODES")])?;
        self.undo.push(Undo::Modifier(mods, modifier));
        modifier.set_ptr("node_group", Some(group))
    }

    fn restore(&mut self) -> Result<(), String> {
        let mut result = Ok(());
        for edit in self.undo.drain(..).rev() {
            result = result.and(match edit {
                Undo::Flag(owner, key, value) => owner.set_bool(key, value),
                Undo::Levels(m, n) => m.set_int("levels", n),
                Undo::Frame(scene, frame, sub) => scene.frame_set(frame, sub),
                Undo::Modifier(mods, m) => mods.exec("remove", &[Arg::Ptr(m)]),
                Undo::Group(groups, g) => groups.exec("remove", &[Arg::Ptr(g), Arg::Bool(true)]),
            });
        }
        result
    }
}

impl Drop for Evaluation {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
