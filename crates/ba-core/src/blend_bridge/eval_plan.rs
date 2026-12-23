//! Per-object, per-datablock static vs dynamic dependency classification and
//! incremental frame evaluation for [`super::EvalCache`].
//!
//! Built once per authored scene mutation revision. Any datablock with F-curves,
//! NLA strips, drivers, animated parents, constraints, armature skinning, shape
//! keys, time-dependent modifiers, animated modifier targets, or animated shader
//! inputs is classified dynamic (transitively via fixed-point closure). Every
//! remaining frame-invariant object, mesh, material, light, camera, and world
//! reuses its evaluated BSG1 slabs across `frame_set` calls without re-decoding,
//! re-evaluating, cloning, or re-hashing.

use super::{
    CachedLower, PreviewPolygonMap, PreviewPolygons, animation, background, camera, constraints,
    eval, generated, geometry, key, lower_light_with_context, matrix, mesh_key_animated,
    modifier_targets, object_color_property, rigs, shapes, source_scene, time_modifier,
    tri_to_quat, visibility, world_transform,
};
use anyhow::{Context, Result};
use ba_blend::{
    Blend, Value,
    scene::{Object, ObjectType},
};
use ba_scene_graph::{self as graph, Entity, H, Id, MaterialGraph, Scene, Snapshot, SnapshotPatch};
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Classified dependency graph for one authored revision of a `.blend` document.
pub(super) struct DependencyPlan {
    /// Whether this authored revision is eligible for incremental frame-only
    /// snapshot patching. Conservative: any global cross-frame feature (motion
    /// blur, linked libraries, volumes, particle systems, collection instances,
    /// scene-level `adt`, or dynamic shader-attribute consumers) falls back to
    /// the full `lower_impl` path (which still uses per-mesh & per-material cache).
    pub can_incremental: bool,
    /// Active scene block address.
    pub scene_old: u64,

    /// Active world datablock address (authored on Scene).
    pub world_old: u64,
    /// Active scene object membership (from view layers / master collection).
    pub membership: Option<HashSet<u64>>,
    /// Objects whose world transform, visibility, or pose may vary with frame.
    pub dyn_xform_obs: HashSet<u64>,
    /// Objects whose evaluated mesh geometry may vary with frame.
    pub dyn_geom_obs: HashSet<u64>,

    /// Material datablocks (`MA`) whose channels, node tree, groups, or TexCoord vary with frame.
    pub dyn_materials: HashSet<u64>,
    /// Light objects (`OB` of type Light) whose transform, visibility, or `LA` data vary with frame.
    pub dyn_light_obs: HashSet<u64>,
    /// Camera objects (`OB` of type Camera) whose transform, `CA` data, or DOF target vary with frame.
    pub dyn_camera_obs: HashSet<u64>,
    /// Whether the active World varies with frame.
    pub world_dynamic: bool,
    /// Transitive closure of all objects needed when evaluating dynamic transforms,
    /// constraints, rigs, vertex parents, and modifier targets (includes static
    /// ancestors and static modifier/constraint targets read by dynamic objects).
    pub dyn_closure_obs: Vec<u64>,
    /// Whether any object in `dyn_closure_obs` uses constraints, armatures, or vertex/bone parenting.
    pub dyn_has_constraints_or_rigs: bool,
    /// All scene objects' authored/static world transforms (`ob_old -> Mat4`) at base evaluation.
    pub static_worlds: HashMap<u64, Mat4>,
    /// Asset IDs owned exclusively by static materials/world/lights/settings (never removed on dynamic updates).
    pub static_asset_ids: HashSet<Id>,
    /// Asset IDs emitted by dynamic materials/world/lights on the previous frame (replaced on next frame).
    pub dyn_asset_ids: Vec<Id>,
    /// Map of `(code_pair, id_old)` for all IDs (OB/CA/LA/MA/WO/NT) that have `adt != 0`
    /// or an embedded nodetree with `adt != 0`, used to accelerate `compute_channel_patches`.
    pub adt_owners: Vec<([u8; 2], u64)>,
}

fn value_has_adt(v: Value<'_>) -> bool {
    v.field("adt").is_some() && v.ptr("adt") != 0
}

fn id_or_nodetree_has_adt(v: Value<'_>) -> bool {
    if value_has_adt(v) {
        return true;
    }
    v.follow("nodetree")
        .filter(|t| t.ty() == "bNodeTree")
        .is_some_and(value_has_adt)
}

/// Collect all `NT` node-group addresses transitively referenced by `tree`.
fn referenced_node_groups(blend: &Blend<'_>, tree: Value<'_>, out: &mut HashSet<u64>) {
    let mut stack = vec![tree];
    let mut seen_trees = HashSet::new();
    seen_trees.insert(tree.old());
    while let Some(cur) = stack.pop() {
        for node in cur.list("nodes") {
            let group_ptr = node.ptr("id");
            if group_ptr == 0 {
                continue;
            }
            if let Some(target) = blend.get(group_ptr)
                && target.ty() == "bNodeTree"
            {
                out.insert(group_ptr);
                if seen_trees.insert(group_ptr) {
                    stack.push(target);
                }
            }
        }
    }
}

/// Check if a node tree (or any referenced node group) has a `ShaderNodeTexCoord`
/// referencing an object, returning all referenced object pointers (and `true` if
/// an unresolved name reference exists, which we treat conservatively as dynamic).
fn tree_tex_coord_targets(
    blend: &Blend<'_>,
    tree: &ba_blend::material::NodeTree,
    out_obs: &mut Vec<u64>,
) -> bool {
    let mut unknown = false;
    for coord in tree.nodes_of("ShaderNodeTexCoord") {
        if coord.custom1 != 0 {
            continue;
        }
        if coord.id != 0 {
            out_obs.push(coord.id);
        } else if coord.tex_coord().is_some_and(|c| {
            !c.from_instancer
                && c.object_name
                    .as_deref()
                    .is_some_and(|name| !name.is_empty())
        }) {
            unknown = true;
        }
    }
    for group in tree.nodes_of("ShaderNodeGroup") {
        if group.id != 0
            && let Some(val) = blend.get(group.id).filter(|v| v.ty() == "bNodeTree")
        {
            let sub = ba_blend::material::NodeTree::from_value(val);
            unknown |= tree_tex_coord_targets(blend, &sub, out_obs);
        }
    }
    unknown
}

/// Check whether a material graph uses shader-level attributes staged by
/// `shader_attributes::stage_evaluated` (`.cycles.uv.*`, `.cycles.pointiness`,
/// `.cycles.attr.*`, `.cycles.obj.*`, `.cycles.inst.*`).
fn material_uses_staged_attributes(graph: &MaterialGraph) -> bool {
    graph.nodes.values().any(|node| {
        node.ty == "attribute"
            && matches!(
                node.params.get("attribute"),
                Some(graph::shader::Value::Str(name))
                    if name.starts_with(".cycles.")
            )
    })
}

/// Collect constraint target object addresses (both object-level and pose-bone constraints).
fn object_constraint_targets(raw: Value<'_>, out: &mut Vec<u64>) {
    if raw.ptr("constraints.first") != 0 {
        for con in raw.list("constraints") {
            if let Some(data) = con.follow("data") {
                for field in ["tar", "subtar", "target"] {
                    let p = data.ptr(field);
                    if p != 0 {
                        out.push(p);
                    }
                }
                for sub in data.list("targets") {
                    let p = sub.ptr("tar");
                    if p != 0 {
                        out.push(p);
                    }
                }
            }
        }
    }
    if let Some(pose) = raw.follow("pose") {
        for chan in pose.list("chanbase") {
            if chan.ptr("constraints.first") == 0 {
                continue;
            }
            for con in chan.list("constraints") {
                if let Some(data) = con.follow("data") {
                    for field in ["tar", "pole_tar", "target"] {
                        let p = data.ptr(field);
                        if p != 0 {
                            out.push(p);
                        }
                    }
                    for sub in data.list("targets") {
                        let p = sub.ptr("tar");
                        if p != 0 {
                            out.push(p);
                        }
                    }
                }
            }
        }
    }
}

/// Collect objects inside a Collection (recursively) for modifiers like Boolean with collection operand.
fn collect_collection_objects(blend: &Blend<'_>, coll_old: u64, out: &mut Vec<u64>, seen: &mut HashSet<u64>) {
    if coll_old == 0 || !seen.insert(coll_old) {
        return;
    }
    let Some(coll) = blend.get(coll_old).filter(|v| v.ty() == "Collection") else {
        return;
    };
    for item in coll.list("gobject") {
        let ob = item.ptr("ob");
        if ob != 0 {
            out.push(ob);
        }
    }
    for child in coll.list("children") {
        let sub = child.ptr("collection");
        if sub != 0 {
            collect_collection_objects(blend, sub, out, seen);
        }
    }
}

/// Extended modifier target extraction including Boolean collection operands.
fn all_modifier_targets(blend: &Blend<'_>, o: &Object) -> Vec<u64> {
    let mut targets = modifier_targets(blend, o);
    let mut seen_colls = HashSet::new();
    for m in &o.modifiers {
        if let Some(raw) = blend.get(m.old) {
            let coll = raw.ptr("collection");
            if coll != 0 {
                collect_collection_objects(blend, coll, &mut targets, &mut seen_colls);
            }
        }
    }
    targets.sort_unstable();
    targets.dedup();
    targets
}

impl DependencyPlan {
    pub(super) fn analyze(
        blend: &Blend<'_>,
        objects: &[Object],
        worlds: &HashMap<u64, Mat4>,
        scene: &Scene,
        membership: Option<HashSet<u64>>,
        namespace: Id,
    ) -> Self {
        let source = source_scene(blend);
        let scene_old = source.map_or(0, |s| s.old());
        let active_camera_old = source.map_or(0, |s| s.ptr("camera"));
        let world_old = source.map_or(0, |s| s.ptr("world"));

        // Collect all IDs with `adt` for fast `compute_channel_patches`.
        let mut adt_owners = Vec::new();
        for (code_str, pair) in [
            ("OB", *b"OB"),
            ("CA", *b"CA"),
            ("LA", *b"LA"),
            ("MA", *b"MA"),
            ("WO", *b"WO"),
            ("NT", *b"NT"),
        ] {
            for id in blend.ids(code_str) {
                if id_or_nodetree_has_adt(id) {
                    adt_owners.push((pair, id.old()));
                }
            }
        }

        // Check global features that require full `lower_impl`.
        let has_motion_blur = source.is_some_and(|sc| {
            sc.field("r")
                .is_some_and(|r| r.int("mode") & (1 << 14) != 0)
        });
        let has_linked_libs = blend.libraries().next().is_some();
        let has_volumes = blend.ids("VO").next().is_some();
        let has_scene_adt = source.is_some_and(value_has_adt);
        let has_collection_instances = objects.iter().any(Object::is_collection_instance);
        let has_particles = objects.iter().any(|o| {
            o.modifiers.iter().any(|m| {
                matches!(
                    m.kind.as_str(),
                    "PARTICLE_SYSTEM"
                        | "MESH_SEQUENCE_CACHE"
                        | "MESH_CACHE"
                        | "CLOTH"
                        | "SOFT_BODY"
                        | "SOFTBODY"
                        | "FLUID"
                        | "FLUID_SIM"
                        | "DYNAMIC_PAINT"
                )
            })
        });
        let has_image_sequences = blend
            .ids("IM")
            .any(|img| matches!(img.int("source"), 2 | 3));
        let has_nonmesh_special = objects.iter().any(|o| {
            matches!(
                o.ty,
                ObjectType::Curve
                    | ObjectType::Font
                    | ObjectType::Curves
                    | ObjectType::PointCloud
                    | ObjectType::Metaball
            )
        });

        let mut dyn_xform_obs = HashSet::<u64>::new();
        let mut dyn_geom_obs = HashSet::<u64>::new();
        let mut dyn_meshes = HashSet::<u64>::new();

        // 1) Seed dynamic meshes (animated shape keys or mesh-level adt).
        for me in blend.ids("ME") {
            let old = me.old();
            if value_has_adt(me) || mesh_key_animated(blend, old) {
                dyn_meshes.insert(old);
            }
        }

        // Map object address -> Object, constraints, modifier targets.
        let mut by_old: HashMap<u64, &Object> = HashMap::with_capacity(objects.len());
        let mut con_targets: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut mod_targets: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut parent_info: HashMap<u64, (u64, i64)> = HashMap::new();

        for o in objects {
            by_old.insert(o.old, o);
            let raw = blend.get(o.old);
            let ob_has_adt = raw.is_some_and(value_has_adt);
            let data_has_adt = o.data != 0 && blend.get(o.data).is_some_and(value_has_adt);

            if ob_has_adt || (o.ty == ObjectType::Armature && data_has_adt) {
                dyn_xform_obs.insert(o.old);
            }
            if let Some(raw) = raw {
                let p = raw.ptr("parent");
                if p != 0 {
                    parent_info.insert(o.old, (p, raw.int("partype") & 15));
                }
                let mut ct = Vec::new();
                object_constraint_targets(raw, &mut ct);
                if !ct.is_empty() {
                    ct.sort_unstable();
                    ct.dedup();
                    con_targets.insert(o.old, ct);
                }
            }

            if o.ty == ObjectType::Mesh {
                let orig_data = raw.map_or(o.data, |v| v.ptr("data"));
                if dyn_meshes.contains(&orig_data) || dyn_meshes.contains(&o.data) {
                    dyn_geom_obs.insert(o.old);
                }
                if o.modifiers.iter().any(|m| time_modifier(&m.kind)) {
                    dyn_geom_obs.insert(o.old);
                }
                if ob_has_adt && !o.modifiers.is_empty() {
                    dyn_geom_obs.insert(o.old);
                }
                let mt = all_modifier_targets(blend, o);
                if !mt.is_empty() {
                    mod_targets.insert(o.old, mt);
                }
            }
        }

        // 2) Fixed-point transitive closure over parents, constraints, and modifier targets.
        loop {
            let mut changed = false;
            for o in objects {
                // Parent propagation (normal, bone, vertex).
                if let Some(&(parent, partype)) = parent_info.get(&o.old) {
                    let parent_moves = dyn_xform_obs.contains(&parent)
                        || (matches!(partype, 5 | 6) && dyn_geom_obs.contains(&parent));
                    if parent_moves && dyn_xform_obs.insert(o.old) {
                        changed = true;
                    }
                }
                // Constraint target propagation.
                if let Some(targets) = con_targets.get(&o.old)
                    && targets
                        .iter()
                        .any(|t| dyn_xform_obs.contains(t) || dyn_geom_obs.contains(t))
                    && dyn_xform_obs.insert(o.old)
                {
                    changed = true;
                }
                // Modifier target propagation (Armature, Boolean, Shrinkwrap, Mirror, Lattice, etc.).
                if let Some(targets) = mod_targets.get(&o.old)
                    && targets.iter().any(|t| {
                        dyn_xform_obs.contains(t)
                            || dyn_geom_obs.contains(t)
                            || dyn_meshes.contains(t)
                    })
                    && dyn_geom_obs.insert(o.old)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 3) Classify animated node groups (`NT`), materials (`MA`), lights (`LA`), cameras (`CA`), world (`WO`).
        let mut dyn_node_groups = HashSet::<u64>::new();
        for nt in blend.ids("NT") {
            if value_has_adt(nt) {
                dyn_node_groups.insert(nt.old());
            }
        }
        // Transitively propagate animated node groups.
        loop {
            let mut changed = false;
            for nt in blend.ids("NT") {
                if dyn_node_groups.contains(&nt.old()) {
                    continue;
                }
                let mut refs = HashSet::new();
                referenced_node_groups(blend, nt, &mut refs);
                if refs.iter().any(|g| dyn_node_groups.contains(g))
                    && dyn_node_groups.insert(nt.old())
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut dyn_materials = HashSet::<u64>::new();
        let mut dyn_mat_tex_targets = Vec::<u64>::new();
        let mut tex_coord_obs = Vec::new();
        for ma in blend.materials() {
            let mut is_dyn = has_image_sequences;
            if let Some(raw) = blend.get(ma.old) {
                if id_or_nodetree_has_adt(raw) {
                    is_dyn = true;
                }
                if !is_dyn
                    && let Some(tree_val) = raw.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
                {
                    let mut refs = HashSet::new();
                    referenced_node_groups(blend, tree_val, &mut refs);
                    if refs.iter().any(|g| dyn_node_groups.contains(g)) {
                        is_dyn = true;
                    }
                }
            }
            tex_coord_obs.clear();
            if let Some(tree) = ma.node_tree() {
                let unknown = tree_tex_coord_targets(blend, tree, &mut tex_coord_obs);
                if !is_dyn && (unknown || tex_coord_obs.iter().any(|t| dyn_xform_obs.contains(t))) {
                    is_dyn = true;
                }
            }
            if is_dyn {
                dyn_materials.insert(ma.old);
                dyn_mat_tex_targets.extend(tex_coord_obs.iter().copied());
            }
        }

        // World classification.
        let mut world_dynamic = has_image_sequences;
        if !world_dynamic
            && let Some(wo_raw) = blend
                .ids("WO")
                .find(|w| w.old() == world_old || source.is_none())
        {
            if id_or_nodetree_has_adt(wo_raw) {
                world_dynamic = true;
            }
            if !world_dynamic
                && let Some(tree_val) = wo_raw.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
            {
                let mut refs = HashSet::new();
                referenced_node_groups(blend, tree_val, &mut refs);
                if refs.iter().any(|g| dyn_node_groups.contains(g)) {
                    world_dynamic = true;
                }
                if !world_dynamic {
                    let parsed = ba_blend::material::NodeTree::from_value(tree_val);
                    tex_coord_obs.clear();
                    let unknown = tree_tex_coord_targets(blend, &parsed, &mut tex_coord_obs);
                    if unknown || tex_coord_obs.iter().any(|t| dyn_xform_obs.contains(t)) {
                        world_dynamic = true;
                    }
                }
            }
        }

        // Lights and cameras classification.
        let mut dyn_light_obs = HashSet::<u64>::new();
        let mut dyn_camera_obs = HashSet::<u64>::new();
        let mut active_cam_has_constraints = false;
        for o in objects {
            if membership
                .as_ref()
                .is_some_and(|ids| !ids.contains(&o.old))
            {
                continue;
            }
            match o.ty {
                ObjectType::Light => {
                    let mut is_dyn = dyn_xform_obs.contains(&o.old);
                    if !is_dyn && let Some(la_raw) = blend.get(o.data) {
                        if id_or_nodetree_has_adt(la_raw) {
                            is_dyn = true;
                        }
                        if !is_dyn
                            && let Some(tree_val) =
                                la_raw.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
                        {
                            let mut refs = HashSet::new();
                            referenced_node_groups(blend, tree_val, &mut refs);
                            if refs.iter().any(|g| dyn_node_groups.contains(g)) {
                                is_dyn = true;
                            }
                        }
                    }
                    if is_dyn {
                        dyn_light_obs.insert(o.old);
                    }
                }
                ObjectType::Camera => {
                    let mut is_dyn = dyn_xform_obs.contains(&o.old);
                    if !is_dyn && let Some(ca_raw) = blend.get(o.data) {
                        if value_has_adt(ca_raw) {
                            is_dyn = true;
                        }
                        if !is_dyn {
                            let focus_ob = ca_raw.ptr("dof.focus_object");
                            if focus_ob != 0 && dyn_xform_obs.contains(&focus_ob) {
                                is_dyn = true;
                            }
                        }
                    }
                    if is_dyn {
                        dyn_camera_obs.insert(o.old);
                        if o.old == active_camera_old && con_targets.contains_key(&o.old) {
                            active_cam_has_constraints = true;
                        }
                    }
                }
                _ => {}
            }
        }

        // Check if any dynamic object uses a material with staged shader attributes
        // (`.cycles.pointiness`, `.cycles.uv.*`, `.cycles.attr.*`, `.cycles.obj.*`, `.cycles.inst.*`).
        let mut dyn_uses_staged_attrs = false;
        for &ob_old in dyn_geom_obs.iter().chain(dyn_xform_obs.iter()) {
            if let Some(o) = by_old.get(&ob_old) {
                for slot in &o.material_slots {
                    let mid = key(namespace, b"MA", slot.material);
                    if scene
                        .materials
                        .get(&mid)
                        .is_some_and(material_uses_staged_attributes)
                    {
                        dyn_uses_staged_attrs = true;
                        break;
                    }
                }
            }
            if dyn_uses_staged_attrs {
                break;
            }
        }
        for &ma_old in &dyn_materials {
            let mid = key(namespace, b"MA", ma_old);
            if scene
                .materials
                .get(&mid)
                .is_some_and(material_uses_staged_attributes)
            {
                dyn_uses_staged_attrs = true;
                break;
            }
        }

        // Build `dyn_closure_obs`: all dynamic objects + their ancestors + constraint/modifier/armature targets.
        let mut closure_set: HashSet<u64> = HashSet::new();
        let mut work: Vec<u64> = dyn_xform_obs
            .iter()
            .chain(dyn_geom_obs.iter())
            .chain(dyn_light_obs.iter())
            .chain(dyn_camera_obs.iter())
            .chain(dyn_mat_tex_targets.iter())
            .copied()
            .collect();
        while let Some(old) = work.pop() {
            if !closure_set.insert(old) {
                continue;
            }
            if let Some(&(parent, _)) = parent_info.get(&old)
                && parent != 0
                && !closure_set.contains(&parent)
            {
                work.push(parent);
            }
            if let Some(targets) = con_targets.get(&old) {
                for &t in targets {
                    if !closure_set.contains(&t) {
                        work.push(t);
                    }
                }
            }
            if let Some(targets) = mod_targets.get(&old) {
                for &t in targets {
                    if by_old.contains_key(&t) && !closure_set.contains(&t) {
                        work.push(t);
                    }
                }
            }
            // If `old` is a camera with DOF focus object, pull focus object too.
            if let Some(o) = by_old.get(&old)
                && o.ty == ObjectType::Camera
                && let Some(ca_raw) = blend.get(o.data)
            {
                let focus_ob = ca_raw.ptr("dof.focus_object");
                if focus_ob != 0 && !closure_set.contains(&focus_ob) {
                    work.push(focus_ob);
                }
            }
        }

        let dyn_has_constraints_or_rigs = closure_set.iter().any(|old| {
            con_targets.contains_key(old)
                || by_old
                    .get(old)
                    .is_some_and(|o| o.ty == ObjectType::Armature)
                || parent_info
                    .get(old)
                    .is_some_and(|&(_, pt)| matches!(pt, 5..=7))
        });

        // Keep original file order for deterministic evaluation.
        let dyn_closure_obs: Vec<u64> = objects
            .iter()
            .filter(|o| closure_set.contains(&o.old))
            .map(|o| o.old)
            .collect();

        // Determine if any dynamic material or dynamic world/light could change scene assets.
        // Static assets are every asset currently in `scene.assets` (we track newly created
        // dynamic assets per frame so static assets are never dropped).
        let static_asset_ids: HashSet<Id> = scene.assets.0.keys().copied().collect();

        // Check whether any dynamic light has animated visibility (which would change `BAORD001` or `lights` membership).
        // That's handled cleanly in `lower_frame_incremental` as long as no light toggles membership when `BAORD001` exists;
        // if a light's visibility changes across 0, we can fall back or update `BAORD001`!
        let can_incremental = !has_motion_blur
            && !has_linked_libs
            && !has_volumes
            && !has_scene_adt
            && !has_collection_instances
            && !has_particles
            && !has_nonmesh_special
            && !dyn_uses_staged_attrs
            && !active_cam_has_constraints;

        Self {
            can_incremental,
            scene_old,
            world_old,
            membership,
            dyn_xform_obs,
            dyn_geom_obs,
            dyn_materials,
            dyn_light_obs,
            dyn_camera_obs,
            world_dynamic,
            dyn_closure_obs,
            dyn_has_constraints_or_rigs,
            static_worlds: worlds.clone(),
            static_asset_ids,
            dyn_asset_ids: Vec::new(),
            adt_owners,
        }
    }
}

/// Evaluate ONLY the frame-dependent subset of the scene and patch it directly
/// onto the cached validated `Snapshot`, leaving all frame-invariant objects,
/// meshes, materials, lights, cameras, and assets completely untouched.
///
/// Returns `Ok(None)` if an unexpected structural transition occurs (e.g., a
/// dynamic light toggling visibility across 0 in Render mode, or a dynamic
/// material changing `generated::axes` / UV requirement), signalling the caller
/// to seamlessly fall back to `lower_impl`.
pub(super) type IncrementalFrameOutput = (Arc<Snapshot>, Vec<String>, PreviewPolygonMap);

pub(super) fn lower_frame_incremental(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    document_id: Id,
    cached: &mut CachedLower,
) -> Result<Option<IncrementalFrameOutput>> {
    let Some(prev_snap) = cached.snapshot.as_ref().map(Arc::clone) else {
        return Ok(None);
    };
    let Some(plan) = cached.plan.as_ref() else {
        return Ok(None);
    };
    if !plan.can_incremental {
        return Ok(None);
    }

    let source = source_scene(blend);
    if source.map_or(0, |s| s.old()) != plan.scene_old {
        return Ok(None);
    }

    let (frame_i32, subframe) = super::scene_frame(blend);
    let frame = frame_i32 as f32 + subframe;
    let key = |domain: &[u8], address| key(namespace, domain, address);

    // Fast path for a completely static scene (zero dynamic objects/materials/lights/cameras/world):
    // just update root frame & subframe on the previous snapshot!
    if plan.dyn_closure_obs.is_empty()
        && plan.dyn_materials.is_empty()
        && !plan.world_dynamic
    {
        let patch = SnapshotPatch {
            document_id: Some(document_id),
            frame: Some(frame_i32),
            subframe: Some(subframe),
            ..SnapshotPatch::default()
        };
        let next = Arc::new(prev_snap.patch_incremental(patch)?);
        let warnings = cached.warnings.clone();
        cached.snapshot = Some(Arc::clone(&next));
        cached.base_scene.frame = frame_i32;
        cached.base_scene.subframe = subframe;
        let (fb, sb) = super::frame_bits(blend);
        cached.frame_bits = fb;
        cached.subframe_bits = sb;
        return Ok(Some((next, warnings, Arc::clone(&cached.polygons))));
    }

    let mut patch = SnapshotPatch {
        document_id: Some(document_id),
        frame: Some(frame_i32),
        subframe: Some(subframe),
        ..SnapshotPatch::default()
    };
    let mut warnings = cached.warnings.clone();

    // 1) Decode ONLY objects in `plan.dyn_closure_obs`!
    let mut dyn_objects: Vec<Object> = Vec::with_capacity(plan.dyn_closure_obs.len());
    for &old in &plan.dyn_closure_obs {
        let Some(ob) = blend.object(old) else {
            return Ok(None);
        };
        dyn_objects.push(ob);
    }

    // 2) Sample actions & evaluate rigs ONLY on `dyn_objects`!
    let influences = animation::sample(blend, &mut dyn_objects, frame);
    let rigs::Sample {
        skins,
        poses,
        linked,
        cache_meshes,
        cache_warnings: _,
    } = if plan.dyn_has_constraints_or_rigs {
        rigs::evaluate(blend, dir, &dyn_objects, frame)
    } else {
        rigs::Sample::default()
    };
    if !linked.is_empty() || !cache_meshes.is_empty() {
        return Ok(None);
    }

    // 3) Build initial Entity records for `dyn_objects` in a tiny local `Scene`
    //    so `constraints::solve` can run identically on the dynamic closure.
    let mut local_scene = Scene {
        frame: frame_i32,
        subframe,
        ..Scene::default()
    };
    let mut dyn_bindings: HashMap<u64, BTreeMap<Id, Vec<Id>>> = HashMap::new();
    let mut dyn_evaluated: HashMap<Id, usize> = HashMap::new();
    let mut dyn_camera_indices: Vec<(Id, usize)> = Vec::new();
    let mut dyn_light_indices: Vec<(Id, usize)> = Vec::new();

    for (idx, o) in dyn_objects.iter().enumerate() {
        if plan
            .membership
            .as_ref()
            .is_some_and(|ids| !ids.contains(&o.old))
        {
            continue;
        }
        let id = key(b"OB", o.old);
        let mut entity = Entity::new(id);
        if !o.name.is_empty() {
            entity.name = patch.resources.string(&o.name)?;
        }
        entity.visibility = visibility(o);
        entity.transform = world_transform(o);
        if matrix(entity.transform).determinant() == 0. {
            entity.visibility = 0;
            entity.transform = graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = o.matrix_world[3][i];
            }
        } else if entity.visibility == 0 {
            entity.flags |= Entity::AUTHORED_HIDDEN;
        }
        match o.ty {
            ObjectType::Mesh
                if blend.get(o.data).is_some_and(|v| v.ty() == "Mesh") =>
            {
                let mut slots: Vec<Id> = o
                    .material_slots
                    .iter()
                    .map(|slot| key(b"MA", slot.material))
                    .collect();
                if slots.is_empty() {
                    slots.push(key(b"MA", 0));
                }
                entity.geometry = if o.modifiers.iter().any(|m| m.show_render) {
                    let gid = key(b"evaluated", o.old);
                    if plan.dyn_geom_obs.contains(&o.old) {
                        dyn_evaluated.insert(gid, idx);
                    }
                    gid
                } else if o.material_slots.iter().any(|s| s.linked_to_object) {
                    key(b"override", o.old)
                } else {
                    key(b"ME", o.data)
                };
                if plan.dyn_geom_obs.contains(&o.old) {
                    dyn_bindings
                        .entry(o.data)
                        .or_default()
                        .entry(entity.geometry)
                        .or_insert(slots);
                }
            }
            ObjectType::Camera if plan.dyn_camera_obs.contains(&o.old) => {
                dyn_camera_indices.push((id, idx));
            }
            ObjectType::Light if plan.dyn_light_obs.contains(&o.old) => {
                let was_present = prev_snap.light(id).is_some();
                let is_present = entity.visibility != 0;
                if was_present != is_present {
                    // Light visibility toggled across 0 (affects BAORD001 / lights membership).
                    // Fall back cleanly to full `lower_impl` for this frame.
                    return Ok(None);
                }
                if is_present {
                    dyn_light_indices.push((id, idx));
                }
            }
            _ => {}
        }
        local_scene.entities.insert(id, entity);
    }

    if plan.dyn_has_constraints_or_rigs {
        constraints::solve(blend, &mut local_scene, &poses, &influences, &|old| {
            key(b"OB", old)
        });
    }

    // Build combined worlds map: only allocate a merged view if needed by materials or modifiers/vertex parenting.
    let mut dyn_worlds: HashMap<u64, Mat4> = HashMap::with_capacity(dyn_objects.len());
    for o in &dyn_objects {
        if let Some(e) = local_scene.entities.get(&key(b"OB", o.old)) {
            dyn_worlds.insert(o.old, matrix(e.transform));
        }
    }

    let needs_full_worlds =
        !plan.dyn_materials.is_empty() || plan.world_dynamic || !dyn_bindings.is_empty();
    let merged_worlds: Option<HashMap<u64, Mat4>> = needs_full_worlds.then(|| {
        let mut w = plan.static_worlds.clone();
        for (&k, &v) in &dyn_worlds {
            w.insert(k, v);
        }
        w
    });

    // 4) Re-lower dynamic World, dynamic Materials, dynamic Cameras, dynamic Lights into a temp `Scene`
    //    so any newly created material/world/light assets are captured cleanly.
    let mut temp_scene = Scene {
        frame: frame_i32,
        subframe,
        world: cached.base_scene.world.clone(),
        ..Scene::default()
    };
    let mut new_dyn_asset_ids: Vec<Id> = Vec::new();

    if plan.world_dynamic
        && let Some(w) = blend
            .worlds()
            .find(|w| w.old == plan.world_old || source.is_none())
    {
        background(blend, &w, frame, &mut temp_scene, dir, &mut warnings)?;
        cached.base_scene.world = temp_scene.world.clone();
        patch.world = Some(temp_scene.world.clone());
    }

    if !plan.dyn_materials.is_empty() {
        let worlds_ref = merged_worlds.as_ref().unwrap();
        for &ma_old in &plan.dyn_materials {
            let Some(raw) = blend.get(ma_old) else {
                continue;
            };
            let mut m = ba_blend::material::Material::from_value(raw);
            animation::sample_material(blend, raw, frame, &mut m);
            let mut graph = super::surface::material_with_context(
                blend,
                &m,
                &mut temp_scene,
                dir,
                Some(worlds_ref),
                true,
                &mut warnings,
            )
            .with_context(|| format!("material {}", m.name))?;
            let id = key(b"MA", m.old);
            let new_axis = generated::lower(&m, &mut graph, &mut temp_scene, &dyn_objects)?;
            let old_axis = cached.axes.get(&id).copied();
            if new_axis != old_axis {
                // Generated projection axis changed; fall back so all meshes using this material re-project.
                return Ok(None);
            }
            // Check if UV requirement changed for a static mesh using this material.
            let old_needs_uv = cached.base_scene.materials.get(&id).is_some_and(|old_m| {
                old_m
                    .nodes
                    .values()
                    .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                    || old_m.links.iter().any(|l| l.out == "UV")
            });
            let new_needs_uv = graph
                .nodes
                .values()
                .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                || graph.links.iter().any(|l| l.out == "UV");
            if new_needs_uv && !old_needs_uv {
                return Ok(None);
            }
            cached.base_scene.materials.insert(id, graph.clone());
            patch.materials_put.push((id, graph));
        }
    }

    for (id, idx) in dyn_camera_indices {
        let o = &dyn_objects[idx];
        let Some(c) = blend.cameras().find(|c| c.old == o.data) else {
            continue;
        };
        let focus = c
            .focus_object
            .filter(|_| c.use_dof && c.focus_subtarget.is_empty())
            .and_then(|old| {
                dyn_worlds
                    .get(&old)
                    .copied()
                    .or_else(|| plan.static_worlds.get(&old).copied())
            });
        let pose = matrix(local_scene.entities[&id].transform);
        let cam = camera(id, &c, pose, focus)?;
        cached.base_scene.cameras.insert(id, cam.clone());
        patch.cameras_put.push((id, cam));
    }

    for (id, idx) in dyn_light_indices {
        let o = &dyn_objects[idx];
        let Some(l_data) = blend.lights().find(|l| l.old == o.data) else {
            continue;
        };
        let pose = matrix(local_scene.entities[&id].transform);
        let l = lower_light_with_context(
            blend,
            id,
            &l_data,
            pose,
            &mut temp_scene,
            dir,
            &mut warnings,
        )?;
        cached.base_scene.lights.insert(id, l.clone());
        patch.lights_put.push((id, l));
    }

    // Reconcile any newly emitted dynamic material/world/light assets and resources.
    patch.resources.extend_from(temp_scene.resources);
    let mut new_asset_set = HashSet::new();
    for (aid, bytes) in temp_scene.assets.0 {
        new_asset_set.insert(aid);
        new_dyn_asset_ids.push(aid);
        patch.assets_put.push((aid, bytes));
    }
    for &old_aid in &plan.dyn_asset_ids {
        if !new_asset_set.contains(&old_aid) && !plan.static_asset_ids.contains(&old_aid) {
            patch.assets_remove.push(old_aid);
        }
    }

    // 5) Re-evaluate ONLY dynamic meshes (`dyn_bindings`)!
    let mut eval_cages: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
    if !dyn_bindings.is_empty() {
        let worlds_ref = merged_worlds.as_ref().unwrap();
        let nodes_context = eval::NodesContext::new(&dyn_objects, &skins, worlds_ref, &poses);
        let mut remaining = usize::MAX;
        // Temporary scene to intern color attribute streams for dynamic meshes.
        let mut mesh_res_scene = Scene::default();
        for (mesh_old, users) in dyn_bindings {
            let mut mesh = blend
                .mesh(mesh_old)
                .with_context(|| format!("mesh {mesh_old}"))?;
            if blend.get(mesh.old).is_some_and(|v| v.ptr("key") != 0)
                && users.keys().any(|id| {
                    !dyn_evaluated
                        .get(id)
                        .is_some_and(|&idx| skins.contains_key(&dyn_objects[idx].old))
                })
            {
                match shapes::positions(blend, &mesh, frame) {
                    Ok(positions) => {
                        mesh.positions = positions;
                        mesh.normals.clear();
                        mesh.custom_normals = None;
                    }
                    Err(error) => {
                        warnings.push(format!("Mesh '{}': shape keys failed: {error}", mesh.name))
                    }
                }
            }
            for (mut id, slots) in users {
                let mut eval_cage = None;
                let mut lowered_result = None;
                if let Some(&owner_idx) = dyn_evaluated.get(&id) {
                    let owner_object = &dyn_objects[owner_idx];
                    match eval::lower_in_with_cage_warnings(
                        blend,
                        &mut mesh,
                        owner_object,
                        &slots,
                        skins.get(&owner_object.old).cloned(),
                        &mut remaining,
                        &nodes_context,
                        Some(&mut eval_cage),
                        &mut warnings,
                    ) {
                        Ok(result) => {
                            if let Some(cage) = &eval_cage {
                                eval_cages.insert(owner_object.old, cage.positions.clone());
                            }
                            if result.indices.is_empty()
                                && blend.evaluation() == ba_blend::scene::InstanceMode::Render
                            {
                                // Empty evaluated mesh toggles geometry removal; fall back cleanly.
                                return Ok(None);
                            }
                            lowered_result = Some(result);
                        }
                        Err(error) => warnings.push(format!(
                            "Object '{}': modifier stack failed: {error}",
                            owner_object.name
                        )),
                    }
                }
                let mut lowered = if let Some(result) = lowered_result {
                    result
                } else {
                    if let Some(&owner_idx) = dyn_evaluated.get(&id) {
                        let owner_object = &dyn_objects[owner_idx];
                        if !owner_object
                            .material_slots
                            .iter()
                            .any(|s| s.linked_to_object)
                        {
                            id = key(b"ME", mesh.old);
                            if let Some(ent) =
                                local_scene.entities.get_mut(&key(b"OB", owner_object.old))
                            {
                                ent.geometry = id;
                            }
                        }
                    }
                    geometry::lower(&mesh, slots)
                        .with_context(|| format!("mesh {}", mesh.name))?
                };
                if lowered.uv.is_empty()
                    && lowered.slots.iter().any(|slot| {
                        cached.base_scene.materials.get(slot).is_some_and(|material| {
                            material
                                .nodes
                                .values()
                                .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                                || material.links.iter().any(|link| link.out == "UV")
                        })
                    })
                {
                    lowered.uv.resize(lowered.indices.len() * 3, [0.; 2]);
                }
                generated::project(&mut lowered, &cached.axes);
                let color_source = eval_cage.as_ref().unwrap_or(&mesh);
                if !color_source.colors.is_empty() {
                    let default_color = blend.get(mesh.old).and_then(|raw| {
                        let render = raw.string("default_color_attribute");
                        if !render.is_empty() {
                            return Some(render);
                        }
                        let active = raw.string("active_color_attribute");
                        (!active.is_empty()).then_some(active)
                    });
                    geometry::colors_with_default(
                        color_source,
                        default_color,
                        &mut lowered,
                        &mut mesh_res_scene,
                    )?;
                }
                if color_source.positions.len() == lowered.positions.len()
                    && color_source.face_offsets.len() >= 2
                {
                    Arc::make_mut(&mut cached.polygons).insert(
                        id,
                        Arc::new(PreviewPolygons {
                            vertex_count: color_source.positions.len(),
                            face_offsets: color_source.face_offsets.clone(),
                            corner_verts: color_source.corner_verts.clone(),
                            sharp_face: color_source.sharp_face.clone(),
                            material_indices: color_source.material_indices.clone(),
                        }),
                    );
                } else {
                    Arc::make_mut(&mut cached.polygons).remove(&id);
                }
                if let Some(entry) = cached.meshes.get_mut(&id) {
                    entry.mesh = lowered.clone();
                }
                patch.meshes_put.push((id, lowered));
            }
        }
        patch.resources.extend_from(mesh_res_scene.resources);
    }

    // 6) Vertex parenting (`partype == 5 | 6`) for any dynamic objects.
    if plan.dyn_has_constraints_or_rigs {
        for o in &dyn_objects {
            let Some(raw) = blend.get(o.old) else {
                continue;
            };
            let partype = raw.int("partype") & 15;
            if !matches!(partype, 5 | 6) {
                continue;
            }
            let parent = raw.ptr("parent");
            let parent_eval_id = key(b"evaluated", parent);
            let verts = eval_cages
                .get(&parent)
                .or_else(|| skins.get(&parent))
                .or_else(|| cached.cages.get(&parent_eval_id));
            let Some(verts) = verts else {
                continue;
            };
            let Some(&par_world) = dyn_worlds
                .get(&parent)
                .or_else(|| plan.static_worlds.get(&parent))
            else {
                continue;
            };
            let Some(parent_local) = animation::parent_local(blend, raw, frame) else {
                continue;
            };
            let get_v = |idx: i64| -> Option<Vec3> {
                usize::try_from(idx)
                    .ok()
                    .and_then(|i| verts.get(i))
                    .copied()
                    .map(Vec3::from)
            };
            let parmat = if partype == 5 {
                let Some(v1) = get_v(raw.int("par1")) else {
                    continue;
                };
                Mat4::from_translation(par_world.transform_point3(v1))
            } else {
                let (Some(v1), Some(v2), Some(v3)) = (
                    get_v(raw.int("par1")),
                    get_v(raw.int("par2")),
                    get_v(raw.int("par3")),
                ) else {
                    continue;
                };
                let q = tri_to_quat(v1, v2, v3);
                let mut local_tri = Mat4::from_quat(q);
                local_tri.w_axis = ((v1 + v2 + v3) / 3.0).extend(1.0);
                par_world * local_tri
            };
            let solved = parmat * parent_local;
            if solved.is_finite()
                && solved.determinant() != 0.0
                && let Some(ent) = local_scene.entities.get_mut(&key(b"OB", o.old))
            {
                let cols = solved.to_cols_array_2d();
                ent.transform = std::array::from_fn(|i| cols[i % 4][i / 4]);
            }
        }
    }

    // 7) Attach `object_info` color attribute on dynamic mesh entities if used,
    //    and collect ONLY actually dynamic entities into `patch.entities_put`.
    for o in &dyn_objects {
        if !plan.dyn_xform_obs.contains(&o.old) && !plan.dyn_geom_obs.contains(&o.old) {
            continue;
        }
        let eid = key(b"OB", o.old);
        let Some(mut ent) = local_scene.entities.remove(&eid) else {
            continue;
        };
        if o.ty == ObjectType::Mesh {
            let slots: Vec<Id> = if o.material_slots.is_empty() {
                vec![key(b"MA", 0)]
            } else {
                o.material_slots
                    .iter()
                    .map(|slot| key(b"MA", slot.material))
                    .collect()
            };
            let uses_object_info = slots.iter().any(|mid| {
                cached
                    .base_scene
                    .materials
                    .get(mid)
                    .is_some_and(|m| m.nodes.values().any(|node| node.ty == "object_info"))
            });
            if uses_object_info
                && let Some(color) = object_color_property(blend.get(o.old))
                && color != [1.; 4]
                && color.iter().all(|v| v.is_finite())
            {
                let name = patch.resources.string("color")?;
                let data = patch.resources.raw(
                    8,
                    color.into_iter().flat_map(geometry::color_bytes).collect(),
                )?;
                let attrs = patch.resources.attributes(&mut [graph::Attribute {
                    name,
                    domain: 9,
                    format: 8,
                    semantic: 0,
                    flags: 0,
                    count: 1,
                    data,
                }])?;
                ent.attrs = attrs;
            }
        }
        cached.base_scene.entities.insert(eid, ent.clone());
        patch.entities_put.push(ent);
    }

    // 8) Patch the previous validated snapshot incrementally!
    let next = Arc::new(prev_snap.patch_incremental(patch)?);
    cached.snapshot = Some(Arc::clone(&next));
    cached.base_scene.frame = frame_i32;
    cached.base_scene.subframe = subframe;
    let (fb, sb) = super::frame_bits(blend);
    cached.frame_bits = fb;
    cached.subframe_bits = sb;
    if let Some(plan_mut) = cached.plan.as_mut() {
        plan_mut.dyn_asset_ids = new_dyn_asset_ids;
    }
    Ok(Some((next, warnings, Arc::clone(&cached.polygons))))
}

/// Combined single-pass block digest computation replacing 5 full-file passes.
pub(super) struct BlendHashes {
    pub non_scene: H,
    pub geometry_assets: H,
    pub materials: H,
    pub world: H,
    pub scene_struct: H,
}

impl BlendHashes {
    pub(super) fn compute(blend: &Blend<'_>) -> Self {
        let mut non_scene_h = blake3::Hasher::new();
        let mut geom_h = blake3::Hasher::new();
        let mut mat_h = blake3::Hasher::new();
        let mut world_h = blake3::Hasher::new();
        let mut scene_h = blake3::Hasher::new();

        let blocks = blend.blocks();
        geom_h.update(&(blocks.len() as u64).to_le_bytes());

        // Scene header metadata for scene_struct_hash.
        scene_h.update(&blend.header().version.to_le_bytes());
        if let Some(glob) = blend.ids("GLOB").next() {
            scene_h.update(&glob.ptr("curscene").to_le_bytes());
            scene_h.update(&glob.ptr("cur_view_layer").to_le_bytes());
            scene_h.update(&glob.int("subversion").to_le_bytes());
        }
        let source = source_scene(blend);
        let source_old = source.map_or(0, |s| s.old());
        let excluded = source
            .map(super::excluded_scene_data)
            .unwrap_or_default();
        if let Some(scene) = source {
            scene_h.update(&scene.old().to_le_bytes());
            for field in ["world", "master_collection", "toolsettings", "adt"] {
                scene_h.update(&scene.ptr(field).to_le_bytes());
            }
            for field in [
                "view_layers.first",
                "view_layers.last",
                "base.first",
                "base.last",
            ] {
                scene_h.update(&scene.ptr(field).to_le_bytes());
            }
            if let Some(render) = scene.field("r") {
                scene_h.update(&render.int("mode").to_le_bytes());
                scene_h.update(&render.float("blurfac").to_bits().to_le_bytes());
                scene_h.update(&render.int("motion_blur_position").to_le_bytes());
                scene_h.update(&render.int("alphamode").to_le_bytes());
                scene_h.update(&render.int("actlay").to_le_bytes());
                scene_h.update(&render.int("simplify_subsurf").to_le_bytes());
                scene_h.update(&render.int("simplify_subsurf_render").to_le_bytes());
                scene_h.update(
                    &render
                        .float("simplify_particles_render")
                        .to_bits()
                        .to_le_bytes(),
                );
            }
        }

        let mut owner = [0u8; 4];
        let mut in_scene = false;
        let mut identities = Vec::new();
        for block in blocks {
            let is_id = block.code != *b"DATA";
            if is_id {
                owner = block.code;
                in_scene = source.is_some() && block.code == *b"SC\0\0" && block.old == source_old;
                if super::CHANNEL_PATCHABLE.contains(&&block.code) {
                    identities.push((block.code, block.old));
                }
            }
            let payload = blend.payload(block);

            // 1) non_scene_hash
            let is_scene_meta = matches!(
                &owner,
                b"SC\0\0" | b"GLOB" | b"WM\0\0" | b"SCR\0" | b"WS\0\0"
            );
            if !is_scene_meta {
                super::hash_block(&mut non_scene_h, block, payload);
            }

            // 2) geometry_assets_hash
            if !is_scene_meta
                && !(super::CHANNEL_PATCHABLE.contains(&&owner) && owner != *b"OB\0\0")
                && !(is_id && super::CHANNEL_PATCHABLE.contains(&&block.code))
            {
                super::hash_block(&mut geom_h, block, payload);
            }

            // 3) materials_hash
            if matches!(&owner, b"MA\0\0" | b"NT\0\0") {
                super::hash_block(&mut mat_h, block, payload);
            }

            // 4) world_hash
            if owner == *b"WO\0\0" {
                super::hash_block(&mut world_h, block, payload);
            }

            // 5) scene_struct_hash
            if !is_id && in_scene && !excluded.contains(&block.old) {
                super::hash_block(&mut scene_h, block, payload);
            }
        }

        geom_h.update(&(identities.len() as u64).to_le_bytes());
        for (code, old) in identities {
            geom_h.update(&code);
            geom_h.update(&old.to_le_bytes());
        }

        Self {
            non_scene: *non_scene_h.finalize().as_bytes(),
            geometry_assets: *geom_h.finalize().as_bytes(),
            materials: *mat_h.finalize().as_bytes(),
            world: *world_h.finalize().as_bytes(),
            scene_struct: *scene_h.finalize().as_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dom::{Kind, NativeEngine, ResetSpec};
    use serde_json::json;

    fn factory() -> NativeEngine {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap();
        NativeEngine::from_bytes(&bytes).unwrap()
    }

    fn assert_matches_uncached(engine: &NativeEngine, names: &[&str], label: &str) {
        let fresh = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        let cached_snap = engine.snapshot();
        let fresh_snap = fresh.snapshot();
        for &name in names {
            let c_id = engine.object_entity_id(name).unwrap_or_else(|| panic!("{label}: missing cached {name}"));
            let f_id = fresh.object_entity_id(name).unwrap_or_else(|| panic!("{label}: missing fresh {name}"));
            let c_ent = cached_snap.entity(c_id).unwrap();
            let f_ent = fresh_snap.entity(f_id).unwrap();
            assert_eq!(c_ent.visibility, f_ent.visibility, "{label} {name} visibility");
            for i in 0..12 {
                assert!(
                    (c_ent.transform[i] - f_ent.transform[i]).abs() < 1e-5,
                    "{label} {name} transform[{i}]: cached={} fresh={}",
                    c_ent.transform[i],
                    f_ent.transform[i]
                );
            }
            if c_ent.geometry != [0; 16] {
                let c_mesh = crate::dom::eval::evaluated_mesh(&cached_snap, c_id).unwrap();
                let f_mesh = crate::dom::eval::evaluated_mesh(&fresh_snap, f_id).unwrap();
                assert_eq!(c_mesh.positions.len(), f_mesh.positions.len(), "{label} {name} vert count");
                assert_eq!(c_mesh.triangles, f_mesh.triangles, "{label} {name} triangles");
                for (vi, (a, b)) in c_mesh.positions.iter().zip(&f_mesh.positions).enumerate() {
                    for axis in 0..3 {
                        assert!(
                            (a[axis] - b[axis]).abs() < 1e-5,
                            "{label} {name} pos[{vi}][{axis}]: cached={} fresh={}",
                            a[axis],
                            b[axis]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn adversarial_animated_parent_driven_material_shape_key_modifier_target_and_constraints() {
        let mut eng = factory();
        let cube = eng.find(Kind::Object, "Cube").unwrap();

        // 1) Animated parent + static child (child has ZERO F-curves of its own!)
        let parent = eng.create_object("AnimParent", None).unwrap();
        eng.keyframes_insert(
            parent,
            "location",
            &[(1.0, vec![0.0, 0.0, 0.0]), (10.0, vec![9.0, -4.0, 3.0])],
        )
        .unwrap();
        let child_mesh = eng.copy_id(eng.ptr(cube, "data").unwrap().unwrap()).unwrap();
        let child = eng.create_object("StaticChild", Some(child_mesh)).unwrap();
        eng.set_json(child, "location", json!([1.0, 2.0, 0.0])).unwrap();
        eng.set_ptr(child, "parent", Some(parent)).unwrap();

        // 2) Static follower with COPY_LOCATION constraint targeting animated parent
        let follower_mesh = eng.copy_id(eng.ptr(cube, "data").unwrap().unwrap()).unwrap();
        let follower = eng.create_object("ConstrainedFollower", Some(follower_mesh)).unwrap();
        let con = eng.create_constraint(follower, "COPY_LOCATION", "CopyLoc").unwrap();
        eng.set_ptr(con, "target", Some(parent)).unwrap();

        // 3) Animated shape key on mesh
        let sk_mesh = eng.copy_id(eng.ptr(cube, "data").unwrap().unwrap()).unwrap();
        let sk_obj = eng.create_object("ShapeKeyObj", Some(sk_mesh)).unwrap();
        let _basis = eng.shape_key_add(sk_obj, "Basis", false).unwrap();
        let morph = eng.shape_key_add(sk_obj, "Morph", false).unwrap();
        let mut pts = eng.key_block_points(morph).unwrap();
        for p in &mut pts {
            p[2] += 1.5;
        }
        let flat: Vec<f32> = pts.iter().flat_map(|p| *p).collect();
        eng.key_block_set_points_flat(morph, &flat).unwrap();
        eng.keyframes_insert(morph, "value", &[(1.0, vec![0.0]), (10.0, vec![1.0])]).unwrap();

        // 4) Static object with MIRROR modifier targeting animated Empty (modifier target!)
        let mirror_axis = eng.create_object("AnimMirrorAxis", None).unwrap();
        eng.keyframes_insert(
            mirror_axis,
            "location",
            &[(1.0, vec![2.0, 0.0, 0.0]), (10.0, vec![5.0, 0.0, 0.0])],
        )
        .unwrap();
        let mir_mesh = eng.copy_id(eng.ptr(cube, "data").unwrap().unwrap()).unwrap();
        let mir_obj = eng.create_object("MirroredObj", Some(mir_mesh)).unwrap();
        let mir_mod = eng.create_modifier(mir_obj, "MIRROR", "Mirror").unwrap();
        eng.set_ptr(mir_mod, "mirror_object", Some(mirror_axis)).unwrap();

        // 5) Driven material on Cube
        let mat = eng.create(Kind::Material, "DrivenMat").unwrap();
        eng.enable_nodes(mat).unwrap();
        let drv = eng.driver_add(mat, "roughness", 0).unwrap()[0];
        eng.driver_set_expression(drv, "0.1 + frame * 0.05").unwrap();
        let cube_mesh = eng.ptr(cube, "data").unwrap().unwrap();
        eng.clear_materials(cube_mesh).unwrap();
        eng.append_material(cube_mesh, mat).unwrap();

        // 6) Static props with Subsurf that MUST stay cached across frames
        for i in 0..10 {
            let sm = eng.copy_id(cube_mesh).unwrap();
            let so = eng.create_object(&format!("StaticProp_{i}"), Some(sm)).unwrap();
            eng.set_json(so, "location", json!([i as f32 * 3.0, 10.0, 0.0])).unwrap();
            let sub = eng.create_modifier(so, "SUBSURF", "Subsurf").unwrap();
            eng.set_json(sub, "render_levels", json!(1)).unwrap();
        }

        // Warm frame 1
        eng.frame_set(1).unwrap();
        let _ = eng.snapshot();
        let (h0, m0) = eng.eval_cache_stats();

        let checked = [
            "Cube",
            "StaticChild",
            "ConstrainedFollower",
            "ShapeKeyObj",
            "MirroredObj",
            "StaticProp_0",
            "StaticProp_9",
        ];

        for frame in [2, 5, 10, 3] {
            eng.frame_set(frame).unwrap();
            assert_matches_uncached(&eng, &checked, &format!("frame {frame}"));
        }

        let (h1, m1) = eng.eval_cache_stats();
        assert!(h1 >= h0 + 4, "expected cache hits across frame seeks: h0={h0} h1={h1}");
        assert_eq!(m1, m0, "no full cache misses during frame seeks");

        // 7) Dirty invalidation: mutate StaticProp_0 location & verify immediate update + authored_rev bump
        let rev_before = eng.authored_rev();
        let prop0 = eng.find(Kind::Object, "StaticProp_0").unwrap();
        eng.set_json(prop0, "location", json!([42.0, -7.0, 3.0])).unwrap();
        assert_ne!(eng.authored_rev(), rev_before, "mutation must bump authored_rev");
        assert_matches_uncached(&eng, &checked, "after static prop mutation");

        // 8) Reset / open isolation: file_reset clears cache and bumps authored_rev
        let rev_before_reset = eng.authored_rev();
        eng.file_reset(320, 240, 4, 24).unwrap();
        assert_ne!(eng.authored_rev(), rev_before_reset);
        assert!(eng.find(Kind::Object, "StaticProp_0").is_err());
    }
}
