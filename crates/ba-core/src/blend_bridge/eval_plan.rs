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
    CachedLower, LazyPreviewPolygons, PreviewPolygons, animation, background, camera, constraints,
    eval, generated, geometry, key, lower_light_with_context, matrix, mesh_key_animated,
    modifier_targets, object_color_property, rigs, shapes, source_scene, surface, time_modifier,
    tri_to_quat, visibility, world_transform,
};
use anyhow::{Context, Result};
use ba_data_abi::blend::{
    Blend, Value,
    mesh::{Mesh as BlendMesh, MeshDomain},
    scene::{Object, ObjectType},
};
use ba_data_abi::scene_graph::{
    self as graph, Entity, H, Id, MaterialGraph, MeshDeformPatch, Scene, Snapshot, SnapshotPatch,
    wire,
};
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub(super) struct CachedDynMesh {
    pub base_mesh: BlendMesh,
    pub prepared_shapes: Option<shapes::PreparedShapes>,
    pub deform_topo: Option<geometry::DeformTopologyCache>,
    pub default_color: Option<String>,
    pub base_indices_hash: H,
}

pub(super) enum CachedStagedAttrKind {
    StaticPoint {
        raw_bytes: Arc<Vec<u8>>,
        expected_verts: usize,
    },
    StaticCornerOrFace {
        domain: MeshDomain,
        values: Arc<Vec<[f32; 4]>>,
        cached_raw_bytes: Arc<Vec<u8>>,
        cached_indices_hash: H,
    },
    StaticUv {
        #[allow(dead_code)]
        uv_name: String,
        cached_raw_bytes: Arc<Vec<u8>>,
        cached_indices_hash: H,
    },
    Pointiness,
}

pub(super) struct CachedStagedAttr {
    pub label: String,
    pub kind: CachedStagedAttrKind,
}

pub(super) struct DynStagedAttrEntry {
    pub entity_id: Id,
    pub geom_id: Id,
    pub mesh_old: u64,
    pub attrs: Vec<CachedStagedAttr>,
}

/// Classified dependency graph for one authored revision of a `.blend` document.
pub(super) struct DependencyPlan {
    /// Whether this authored revision is eligible for incremental frame-only
    /// snapshot patching.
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
    /// Per-dynamic-material skip metadata: `(tex_coord_target_obs, can_skip_by_digest)`.
    pub dyn_mat_meta: HashMap<u64, (Vec<u64>, bool)>,
    /// Last frame's sampled-channel + texcoord-world digest per dynamic material.
    pub last_mat_digests: HashMap<u64, [u8; 32]>,
    /// Asset IDs emitted per dynamic material (preserved when that material is skipped unchanged).
    pub dyn_mat_assets: HashMap<u64, Vec<Id>>,
    /// Light objects (`OB` of type Light) whose transform, visibility, or `LA` data vary with frame.
    pub dyn_light_obs: HashSet<u64>,
    /// Camera objects (`OB` of type Camera) whose transform, `CA` data, or DOF target vary with frame.
    pub dyn_camera_obs: HashSet<u64>,
    /// Cameras that have constraints (require `BACAM001` tracking if active).
    pub cameras_with_constraints: HashSet<u64>,
    /// Whether the active World varies with frame.
    pub world_dynamic: bool,
    /// Transitive closure of all objects needed when evaluating dynamic transforms,
    /// constraints, rigs, vertex parents, and modifier targets.
    pub dyn_closure_obs: Vec<u64>,
    /// Pre-decoded base `Object`s for `dyn_closure_obs` plus whether each carries drivers.
    pub dyn_base_objects: Vec<(Object, bool)>,
    /// Whether any object in `dyn_closure_obs` uses constraints, armatures, or vertex/bone parenting.
    pub dyn_has_constraints_or_rigs: bool,
    /// All scene objects' authored/static world transforms (`ob_old -> Mat4`) at base evaluation.
    pub static_worlds: HashMap<u64, Mat4>,
    /// Asset IDs owned exclusively by static materials/world/lights/settings (never removed on dynamic updates).
    pub static_asset_ids: HashSet<Id>,
    /// Asset IDs emitted by dynamic materials/world/lights on the previous frame (replaced on next frame).
    pub dyn_asset_ids: Vec<Id>,
    /// Dynamic `BAATTR02` asset IDs emitted on the previous frame (replaced on next frame).
    pub dyn_baattr_ids: Vec<Id>,
    /// Last `BACYC001` settings asset (refreshed cheaply if `denoising_use_gpu` etc. toggles).
    pub last_bacyc_asset: Option<(Id, Vec<u8>)>,
    /// Map of `(code_pair, id_old)` for all IDs (OB/CA/LA/MA/WO/NT) that have `adt != 0`
    /// or an embedded nodetree with `adt != 0`, used to accelerate `compute_channel_patches`.
    pub adt_owners: Vec<([u8; 2], u64)>,
    /// Pre-decoded actions and F-modifier stacks shared across frames of this `plan_rev`.
    pub cached_actions: Arc<Vec<ba_data_abi::blend::rig::Action>>,
    pub cached_stacks: Arc<ba_anim::fmodifier::Stacks>,
    /// Cached base meshes, prepared shape keys, and CSR normal/triangulation caches for dynamic meshes.
    pub dyn_mesh_cache: HashMap<u64, CachedDynMesh>,
    /// Pre-extracted staged shader attributes (`BAATTR02`) for dynamic geometry objects.
    pub dyn_staged_attrs: Vec<DynStagedAttrEntry>,
    /// For dynamic materials that had generic attributes rewritten to `.cycles.attr.*`,
    /// the set of raw generic attribute names that must stay rewritten after re-lowering.
    pub mat_staged_generic_names: HashMap<u64, BTreeSet<String>>,
    /// For dynamic materials that had active UV attribute nodes rewritten to `texture_coordinate`,
    /// the set of `.cycles.uv.*` labels that were promoted to active UV.
    pub mat_active_uv_labels: HashMap<u64, BTreeSet<String>>,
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
    tree: &ba_data_abi::blend::material::NodeTree,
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
            let sub = ba_data_abi::blend::material::NodeTree::from_value(val);
            unknown |= tree_tex_coord_targets(blend, &sub, out_obs);
        }
    }
    unknown
}

/// Check whether a material graph uses shader-level attributes staged by
/// `shader_attributes::stage_evaluated` (`.cycles.uv.*`, `.cycles.pointiness`,
/// `.cycles.attr.*`, `.cycles.obj.*`, `.cycles.inst.*`).
#[allow(dead_code)]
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
        prev_snapshot: Option<&Snapshot>,
        membership: Option<HashSet<u64>>,
        namespace: Id,
    ) -> Self {
        let source = source_scene(blend);
        let scene_old = source.map_or(0, |s| s.old());
        let active_camera_old = source.map_or(0, |s| s.ptr("camera"));
        let world_old = source.map_or(0, |s| s.ptr("world"));

        // Pre-decode and sort actions ONCE per authored revision (O(log N) lookup!).
        let mut cached_actions_vec: Vec<ba_data_abi::blend::rig::Action> = blend.actions().collect();
        cached_actions_vec.sort_unstable_by_key(|a| a.old);
        let cached_stacks = Arc::new(ba_anim::fmodifier::stacks(blend, &cached_actions_vec));
        let cached_actions = Arc::new(cached_actions_vec);

        // Collect ONLY IDs with `adt` that can actually emit channel patches!
        // For `OB`, `compute_channel_patches` only patches visibility flags and drivers;
        // skipping the ~99% of animated objects with pure transform F-curves eliminates
        // hundreds of redundant per-frame SDNA action scans.
        let action_keys_vis = |act_old: u64| -> bool {
            cached_actions
                .binary_search_by_key(&act_old, |a| a.old)
                .ok()
                .is_some_and(|i| {
                    cached_actions[i].all_fcurves().any(|c| {
                        matches!(
                            c.path(),
                            "hide_viewport"
                                | "hide_render"
                                | "hide_select"
                                | "visible_camera"
                                | "visible_diffuse"
                                | "visible_glossy"
                                | "visible_transmission"
                                | "visible_volume_scatter"
                                | "visible_shadow"
                                | "is_holdout"
                                | "is_shadow_catcher"
                        )
                    })
                })
        };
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
                if !id_or_nodetree_has_adt(id) {
                    continue;
                }
                if pair == *b"OB" {
                    let has_drivers = id
                        .follow("adt")
                        .is_some_and(|a| a.ptr("drivers.first") != 0);
                    let has_vis = ba_anim::action::anim_data(id).is_some_and(|d| {
                        !d.tracks.is_empty() || (d.action != 0 && action_keys_vis(d.action))
                    });
                    if !has_drivers && !has_vis {
                        continue;
                    }
                }
                adt_owners.push((pair, id.old()));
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
                    | ObjectType::GreasePencil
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
        let mut dyn_mat_meta = HashMap::<u64, (Vec<u64>, bool)>::new();
        let mut dyn_mat_tex_targets = Vec::<u64>::new();
        let mut tex_coord_obs = Vec::new();
        for ma in blend.materials() {
            let mut is_dyn = has_image_sequences;
            let mut has_dyn_groups = false;
            if let Some(raw) = blend.get(ma.old) {
                if id_or_nodetree_has_adt(raw) {
                    is_dyn = true;
                }
                if let Some(tree_val) = raw.follow("nodetree").filter(|t| t.ty() == "bNodeTree") {
                    let mut refs = HashSet::new();
                    referenced_node_groups(blend, tree_val, &mut refs);
                    if refs.iter().any(|g| dyn_node_groups.contains(g)) {
                        is_dyn = true;
                        has_dyn_groups = true;
                    }
                }
            }
            tex_coord_obs.clear();
            let mut unknown_tc = false;
            if let Some(tree) = ma.node_tree() {
                unknown_tc = tree_tex_coord_targets(blend, tree, &mut tex_coord_obs);
                if !is_dyn && (unknown_tc || tex_coord_obs.iter().any(|t| dyn_xform_obs.contains(t)))
                {
                    is_dyn = true;
                }
            }
            if is_dyn {
                dyn_materials.insert(ma.old);
                dyn_mat_tex_targets.extend(tex_coord_obs.iter().copied());
                let mut tc_targets = tex_coord_obs.clone();
                tc_targets.sort_unstable();
                tc_targets.dedup();
                let can_skip = !has_image_sequences && !has_dyn_groups && !unknown_tc;
                dyn_mat_meta.insert(ma.old, (tc_targets, can_skip));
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
                    let parsed = ba_data_abi::blend::material::NodeTree::from_value(tree_val);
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
        let mut cameras_with_constraints = HashSet::<u64>::new();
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
                    if con_targets.contains_key(&o.old) {
                        cameras_with_constraints.insert(o.old);
                    }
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



        // Record staged attribute rewrites on dynamic materials so re-lowering them
        // incrementally preserves `.cycles.attr.*` labels and active UV promotion.
        let mut mat_staged_generic_names: HashMap<u64, BTreeSet<String>> = HashMap::new();
        let mut mat_active_uv_labels: HashMap<u64, BTreeSet<String>> = HashMap::new();
        let mut dyn_unsupported_staged_attrs = false;
        for &ma_old in &dyn_materials {
            let mid = key(namespace, b"MA", ma_old);
            let Some(graph) = scene.materials.get(&mid) else {
                continue;
            };
            let mut generic_set = BTreeSet::new();
            for node in graph.nodes.values() {
                if node.ty == "attribute"
                    && let Some(graph::shader::Value::Str(name)) = node.params.get("attribute")
                {
                    if let Some(raw) = name.strip_prefix(".cycles.attr.") {
                        generic_set.insert(raw.to_owned());
                    } else if name.starts_with(".cycles.obj.")
                        || name.starts_with(".cycles.inst.")
                        || name.starts_with(".cycles.view_layer.")
                    {
                        dyn_unsupported_staged_attrs = true;
                    }
                }
            }
            if !generic_set.is_empty() {
                mat_staged_generic_names.insert(ma_old, generic_set);
            }
            // Also detect if any ShaderNodeUVMap on this dynamic material was promoted
            // to active UV (no longer carries `.cycles.uv.<name>` in the base scene).
            if let Some(raw_ma) = blend.get(ma_old) {
                let authored_ma = ba_data_abi::blend::material::Material::from_value(raw_ma);
                if let Some(tree) = authored_ma.node_tree() {
                    let mut uv_labels = BTreeSet::new();
                    for node in tree.nodes_of("ShaderNodeUVMap") {
                        if node.custom1 == 0
                            && let Some(raw_node) = blend.get(node.old)
                            && let Some(storage) = raw_node.follow("storage")
                        {
                            let uv_name = storage.string("uv_map");
                            if !uv_name.is_empty() {
                                let label = format!(".cycles.uv.{uv_name}");
                                let still_present = graph.nodes.values().any(|n| {
                                    n.params
                                        .get("attribute")
                                        .is_some_and(|v| matches!(v, graph::shader::Value::Str(s) if s == &label))
                                });
                                if !still_present {
                                    uv_labels.insert(label);
                                }
                            }
                        }
                    }
                    if !uv_labels.is_empty() {
                        mat_active_uv_labels.insert(ma_old, uv_labels);
                    }
                }
            }
        }

        // Pre-cache dynamic meshes (base BlendMesh, prepared shape keys, CSR normal/triangulation
        // cache) AND pre-extract static BAATTR02 attribute payloads for dynamic geometry objects.
        let mut dyn_mesh_cache: HashMap<u64, CachedDynMesh> = HashMap::new();
        let mut dyn_staged_attrs: Vec<DynStagedAttrEntry> = Vec::new();
        let mut dyn_entity_ids_with_baattr: HashSet<Id> = HashSet::new();
        let mut generic_attrs_by_mesh: HashMap<u64, Vec<ba_data_abi::blend::mesh::GenericAttribute>> =
            HashMap::new();

        for &ob_old in &dyn_geom_obs {
            let Some(o) = by_old.get(&ob_old) else {
                continue;
            };
            if o.ty != ObjectType::Mesh
                || membership.as_ref().is_some_and(|ids| !ids.contains(&o.old))
            {
                continue;
            }
            let has_render_mods = o.modifiers.iter().any(|m| m.show_render);
            let geom_id = if has_render_mods {
                key(namespace, b"evaluated", o.old)
            } else if o.material_slots.iter().any(|s| s.linked_to_object) {
                let mut slots: Vec<Id> = o
                    .material_slots
                    .iter()
                    .map(|slot| key(namespace, b"MA", slot.material))
                    .collect();
                if slots.is_empty() {
                    slots.push(key(namespace, b"MA", 0));
                }
                super::override_geometry_key(namespace, o.data, &slots)
            } else {
                key(namespace, b"ME", o.data)
            };
            // Populate dynamic mesh cache for no-modifier dynamic meshes (e.g. shape-key meshes).
            if !has_render_mods && !dyn_mesh_cache.contains_key(&o.data)
                && let Ok(base_mesh) = blend.mesh(o.data)
            {
                let prepared_shapes = shapes::PreparedShapes::build(blend, &base_mesh).ok().flatten();
                let default_color = blend.get(o.data).and_then(|raw| {
                    let render = raw.string("default_color_attribute");
                    if !render.is_empty() {
                        return Some(render.to_owned());
                    }
                    let active = raw.string("active_color_attribute");
                    (!active.is_empty()).then(|| active.to_owned())
                });
                let (deform_topo, base_indices_hash) = if let Some(base_scene_mesh) =
                    scene.meshes.get(&geom_id)
                {
                    let t_bytes: Vec<u8> = base_scene_mesh
                        .indices
                        .iter()
                        .flatten()
                        .copied()
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    let ih = wire::slab_hash(
                        13,
                        9,
                        12,
                        base_scene_mesh.indices.len() as u64,
                        &t_bytes,
                    );
                    let topo = if base_scene_mesh.corner_normals {
                        None
                    } else {
                        geometry::DeformTopologyCache::build(
                            &base_mesh,
                            base_scene_mesh.indices.clone(),
                        )
                    };
                    (topo, ih)
                } else if let Some(view) = prev_snapshot.and_then(|s| s.mesh_view(geom_id)) {
                    let ih = view.record.indices;
                    let corner_normals = (view.record.flags & 1) != 0;
                    let topo = if corner_normals {
                        None
                    } else {
                        let indices: Option<Vec<[u32; 3]>> =
                            (0..view.indices.len()).map(|i| view.triangle(i)).collect();
                        indices.and_then(|idx| {
                            geometry::DeformTopologyCache::build(&base_mesh, idx)
                        })
                    };
                    (topo, ih)
                } else {
                    (None, graph::NULL)
                };
                dyn_mesh_cache.insert(
                    o.data,
                    CachedDynMesh {
                        base_mesh,
                        prepared_shapes,
                        deform_topo,
                        default_color,
                        base_indices_hash,
                    },
                );
            }

            // Collect any staged shader attributes referenced by this dynamic object's materials.
            let mut needed_labels = BTreeSet::<String>::new();
            for slot in &o.material_slots {
                let mid = key(namespace, b"MA", slot.material);
                if let Some(mat) = scene.materials.get(&mid) {
                    for node in mat.nodes.values() {
                        if matches!(node.ty, "attribute" | "normal_map")
                            && let Some(graph::shader::Value::Str(name)) =
                                node.params.get("attribute")
                            && name.starts_with(".cycles.")
                            && name != ".cycles.default_color"
                        {
                            needed_labels.insert(name.clone());
                        }
                    }
                }
            }
            if needed_labels.is_empty() {
                continue;
            }
            // If this dynamic mesh has constructive modifiers AND staged attributes, fall back
            // conservatively to full lower_impl so modifier attribute interpolation stays exact.
            if has_render_mods {
                dyn_unsupported_staged_attrs = true;
                continue;
            }
            let Some(cached_mesh) = dyn_mesh_cache.get(&o.data) else {
                dyn_unsupported_staged_attrs = true;
                continue;
            };
            let entity_id = key(namespace, b"OB", o.old);
            let mut entry_attrs = Vec::new();
            for label in needed_labels {
                if label.starts_with(".cycles.obj.")
                    || label.starts_with(".cycles.inst.")
                    || label.starts_with(".cycles.view_layer.")
                {
                    dyn_unsupported_staged_attrs = true;
                    break;
                } else if label == ".cycles.pointiness" {
                    entry_attrs.push(CachedStagedAttr {
                        label,
                        kind: CachedStagedAttrKind::Pointiness,
                    });
                } else if let Some(uv_name) = label.strip_prefix(".cycles.uv.").map(str::to_owned) {
                    // Extract base BAATTR02 bytes for this UV layer from base scene assets.
                    let existing_bytes = find_baattr02_values(&scene.assets.0, entity_id, &label);
                    if let Some(raw) = existing_bytes {
                        entry_attrs.push(CachedStagedAttr {
                            label,
                            kind: CachedStagedAttrKind::StaticUv {
                                uv_name,
                                cached_raw_bytes: Arc::new(raw),
                                cached_indices_hash: cached_mesh.base_indices_hash,
                            },
                        });
                    }
                } else if let Some(raw_name) = label.strip_prefix(".cycles.attr.") {
                    let file_generic = generic_attrs_by_mesh
                        .entry(o.data)
                        .or_insert_with(|| {
                            blend
                                .generic_attributes(&cached_mesh.base_mesh)
                                .map_or_else(|_| Vec::new(), |(a, _)| a)
                        })
                        .as_slice();
                    let Some((domain, values)) =
                        surface::shader_attributes::attribute_values_from_cached(
                            &cached_mesh.base_mesh,
                            raw_name,
                            None,
                            Some(file_generic),
                        )
                    else {
                        continue;
                    };
                    if values.is_empty() || !values.iter().flatten().all(|v| v.is_finite()) {
                        continue;
                    }
                    match domain {
                        MeshDomain::Point
                            if values.len() == cached_mesh.base_mesh.positions.len() =>
                        {
                            let raw_bytes =
                                Arc::new(surface::shader_attributes::encode_rgba_bytes(&values));
                            entry_attrs.push(CachedStagedAttr {
                                label,
                                kind: CachedStagedAttrKind::StaticPoint {
                                    raw_bytes,
                                    expected_verts: values.len(),
                                },
                            });
                        }
                        MeshDomain::Corner | MeshDomain::Face => {
                            let existing_bytes =
                                find_baattr02_values(&scene.assets.0, entity_id, &label);
                            if let Some(raw) = existing_bytes {
                                entry_attrs.push(CachedStagedAttr {
                                    label,
                                    kind: CachedStagedAttrKind::StaticCornerOrFace {
                                        domain,
                                        values: Arc::new(values),
                                        cached_raw_bytes: Arc::new(raw),
                                        cached_indices_hash: cached_mesh.base_indices_hash,
                                    },
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !entry_attrs.is_empty() {
                dyn_entity_ids_with_baattr.insert(entity_id);
                dyn_staged_attrs.push(DynStagedAttrEntry {
                    entity_id,
                    geom_id,
                    mesh_old: o.data,
                    attrs: entry_attrs,
                });
            }
        }
        // Also check xform-only dynamic objects for unsupported .cycles.obj./.cycles.inst. attributes.
        for &ob_old in &dyn_xform_obs {
            if dyn_geom_obs.contains(&ob_old) {
                continue;
            }
            if let Some(o) = by_old.get(&ob_old) {
                for slot in &o.material_slots {
                    let mid = key(namespace, b"MA", slot.material);
                    if let Some(mat) = scene.materials.get(&mid)
                        && mat.nodes.values().any(|n| {
                            n.ty == "attribute"
                                && matches!(
                                    n.params.get("attribute"),
                                    Some(graph::shader::Value::Str(s))
                                        if s.starts_with(".cycles.obj.")
                                            || s.starts_with(".cycles.inst.")
                                            || s.starts_with(".cycles.view_layer.")
                                )
                        })
                    {
                        dyn_unsupported_staged_attrs = true;
                        break;
                    }
                }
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
        let mut dyn_closure_obs = Vec::new();
        let mut dyn_base_objects = Vec::new();
        for o in objects {
            if closure_set.contains(&o.old) {
                dyn_closure_obs.push(o.old);
                let has_drivers = blend
                    .get(o.old)
                    .and_then(|v| v.follow("adt"))
                    .is_some_and(|a| a.ptr("drivers.first") != 0);
                dyn_base_objects.push((o.clone(), has_drivers));
            }
        }
        // Compute initial dynamic-material channel+texcoord digests at the base frame.
        let base_frame = scene.frame as f32 + scene.subframe;
        let base_actions_pair = (cached_actions.as_slice(), cached_stacks.as_ref());
        let mut last_mat_digests = HashMap::with_capacity(dyn_materials.len());
        for (&ma_old, (tc_targets, can_skip)) in &dyn_mat_meta {
            if *can_skip
                && let Some(raw) = blend.get(ma_old)
            {
                let d = material_frame_digest(
                    blend,
                    raw,
                    base_frame,
                    tc_targets,
                    worlds,
                    None,
                    base_actions_pair,
                );
                last_mat_digests.insert(ma_old, d);
            }
        }

        // Partition base scene assets into truly static vs dynamic BAATTR02 vs BACYC001.
        let mut static_asset_ids = HashSet::new();
        let mut dyn_baattr_ids = Vec::new();
        let mut last_bacyc_asset = None;
        for (&aid, bytes) in &scene.assets.0 {
            if bytes.starts_with(b"BACYC001") {
                last_bacyc_asset = Some((aid, bytes.clone()));
                continue;
            }
            if bytes.starts_with(b"BAATTR02") && bytes.len() >= 8 + 32 + 32 + 16 {
                let owner_id: Id = bytes[8 + 32 + 32..8 + 32 + 32 + 16].try_into().unwrap();
                if dyn_entity_ids_with_baattr.contains(&owner_id) {
                    dyn_baattr_ids.push(aid);
                    continue;
                }
            }
            static_asset_ids.insert(aid);
        }

        let can_incremental = !has_motion_blur
            && !has_linked_libs
            && !has_volumes
            && !has_scene_adt
            && !has_collection_instances
            && !has_particles
            && !has_nonmesh_special
            && !dyn_unsupported_staged_attrs
            && !active_cam_has_constraints;

        Self {
            can_incremental,
            scene_old,
            world_old,
            membership,
            dyn_xform_obs,
            dyn_geom_obs,
            dyn_materials,
            dyn_mat_meta,
            last_mat_digests,
            dyn_mat_assets: HashMap::new(),
            dyn_light_obs,
            dyn_camera_obs,
            cameras_with_constraints,
            world_dynamic,
            dyn_closure_obs,
            dyn_base_objects,
            dyn_has_constraints_or_rigs,
            static_worlds: worlds.clone(),
            static_asset_ids,
            dyn_asset_ids: Vec::new(),
            dyn_baattr_ids,
            last_bacyc_asset,
            adt_owners,
            cached_actions,
            cached_stacks,
            dyn_mesh_cache,
            dyn_staged_attrs,
            mat_staged_generic_names,
            mat_active_uv_labels,
        }
    }
}

fn hash_channel_values(h: &mut blake3::Hasher, vals: &ba_anim::action::Values) {
    h.update(&(vals.len() as u64).to_le_bytes());
    for ((path, index), &val) in vals {
        h.update(&(path.len() as u64).to_le_bytes());
        h.update(path.as_bytes());
        h.update(&index.to_le_bytes());
        let bits = if val == 0.0 { 0u32 } else { val.to_bits() };
        h.update(&bits.to_le_bytes());
    }
}

fn material_frame_digest(
    blend: &Blend<'_>,
    raw: Value<'_>,
    frame: f32,
    tc_targets: &[u64],
    static_worlds: &HashMap<u64, Mat4>,
    dyn_worlds: Option<&HashMap<u64, Mat4>>,
    actions_pair: (&[ba_data_abi::blend::rig::Action], &ba_anim::fmodifier::Stacks),
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    if let Some((av, dv)) =
        animation::eval_owner_channels_with_actions(blend, raw, frame, Some(actions_pair))
    {
        h.update(&[1u8]);
        hash_channel_values(&mut h, &av);
        hash_channel_values(&mut h, &dv);
    } else {
        h.update(&[0u8]);
    }
    if let Some(tree_val) = raw.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
        && let Some((av, dv)) =
            animation::eval_owner_channels_with_actions(blend, tree_val, frame, Some(actions_pair))
    {
        h.update(&[1u8]);
        hash_channel_values(&mut h, &av);
        hash_channel_values(&mut h, &dv);
    } else {
        h.update(&[0u8]);
    }
    for &ob_old in tc_targets {
        h.update(&ob_old.to_le_bytes());
        if let Some(m) = dyn_worlds
            .and_then(|dw| dw.get(&ob_old))
            .or_else(|| static_worlds.get(&ob_old))
        {
            for v in m.to_cols_array() {
                let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
                h.update(&bits.to_le_bytes());
            }
        }
    }
    *h.finalize().as_bytes()
}

fn find_baattr02_values(
    assets: &BTreeMap<Id, Vec<u8>>,
    entity_id: Id,
    label: &str,
) -> Option<Vec<u8>> {
    for bytes in assets.values() {
        if !bytes.starts_with(b"BAATTR02") || bytes.len() < 8 + 32 + 32 + 16 + 4 + 1 {
            continue;
        }
        if bytes[8 + 32 + 32..8 + 32 + 32 + 16] != entity_id {
            continue;
        }
        let pos = 8 + 32 + 32 + 16;
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        let label_end = pos + 4 + len;
        if label_end + 1 > bytes.len() {
            continue;
        }
        if &bytes[pos + 4..label_end] == label.as_bytes() {
            return Some(bytes[label_end + 1..].to_vec());
        }
    }
    None
}

fn current_bacyc_asset(blend: &Blend<'_>, _dir: &Path) -> Result<Option<(Id, Vec<u8>)>> {
    let mut s = Scene::default();
    surface::world_settings::apply(blend, &mut s)?;
    Ok(s.assets
        .0
        .into_iter()
        .find(|(_, data)| data.starts_with(b"BACYC001")))
}

fn current_active_camera_id(
    blend: &Blend<'_>,
    namespace: Id,
    prev_snap: &Snapshot,
) -> Option<(u64, Id)> {
    let source = source_scene(blend)?;
    let cam_old = source.ptr("camera");
    if cam_old == 0 {
        return Some((0, prev_snap.render_settings().camera));
    }
    let cid = key(namespace, b"OB", cam_old);
    if prev_snap.camera(cid).is_some() {
        Some((cam_old, cid))
    } else {
        None
    }
}

/// Fast check for same-frame cache hits when `plan_rev` matches: ensure neither
/// `scene.camera` nor `BACYC001` (e.g. `cycles.denoising_use_gpu`) changed.
pub(super) fn camera_and_cycles_unchanged(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    cached: &CachedLower,
) -> bool {
    let Some(snap) = cached.snapshot.as_ref() else {
        return false;
    };
    let Some(plan) = cached.plan.as_ref() else {
        return false;
    };
    if let Some((cam_old, cid)) = current_active_camera_id(blend, namespace, snap) {
        if plan.cameras_with_constraints.contains(&cam_old)
            || cid != snap.render_settings().camera
        {
            return false;
        }
    } else {
        return false;
    }
    match current_bacyc_asset(blend, dir) {
        Ok(cur) => cur == plan.last_bacyc_asset,
        Err(_) => false,
    }
}

fn refresh_object_visibility(blend: &Blend<'_>, o: &mut Object) {
    let Some(raw) = blend.get(o.old) else {
        return;
    };
    let bits = if raw.field("visibility_flag").is_some() {
        raw.int("visibility_flag")
    } else {
        raw.int("restrictflag")
    };
    let bit = |n: u32| (bits & (1i64 << n)) != 0;
    o.visibility.hide_viewport = bit(0);
    o.visibility.hide_select = bit(1);
    o.visibility.hide_render = bit(2);
    o.visibility.hide_camera = bit(3);
    o.visibility.hide_diffuse = bit(4);
    o.visibility.hide_glossy = bit(5);
    o.visibility.hide_transmission = bit(6);
    o.visibility.hide_volume_scatter = bit(7);
    o.visibility.hide_shadow = bit(8);
    o.visibility.holdout = bit(9);
    o.visibility.shadow_catcher = bit(10);
    o.visibility.hide_probe_volume = bit(11);
    o.visibility.hide_probe_cubemap = bit(12);
    o.visibility.hide_probe_planar = bit(13);
    o.visibility.hide_surface_pick = bit(14);
    o.visibility.hide_raycast = bit(15);
    o.hide_viewport = o.visibility.hide_viewport;
    o.hide_select = o.visibility.hide_select;
    o.hide_render = o.visibility.hide_render;
    o.hide_camera = o.visibility.hide_camera;
    o.holdout = o.visibility.holdout;
    o.shadow_catcher = o.visibility.shadow_catcher;
    o.visible = !o.hide_render;
}

fn canonical_positions_hash(positions: &[[f32; 3]]) -> H {
    let count = positions.len() as u64;
    let mut h = wire::slab_hasher(13, 7, 12, count, count * 12);
    // Fast chunked canonicalization without allocating a multi-MB Vec.
    let mut buf = [0u8; 4096 * 12];
    for chunk in positions.chunks(4096) {
        let mut at = 0usize;
        for &[x, y, z] in chunk {
            let xb = if x == 0.0 { 0u32 } else { x.to_bits() }.to_le_bytes();
            let yb = if y == 0.0 { 0u32 } else { y.to_bits() }.to_le_bytes();
            let zb = if z == 0.0 { 0u32 } else { z.to_bits() }.to_le_bytes();
            buf[at..at + 4].copy_from_slice(&xb);
            buf[at + 4..at + 8].copy_from_slice(&yb);
            buf[at + 8..at + 12].copy_from_slice(&zb);
            at += 12;
        }
        h.update(&buf[..at]);
    }
    *h.finalize().as_bytes()
}

fn canonical_indices_hash(indices: &[[u32; 3]]) -> H {
    let count = indices.len() as u64;
    let mut h = wire::slab_hasher(13, 9, 12, count, count * 12);
    if cfg!(target_endian = "little") {
        // SAFETY: [u32; 3] has no padding and matches LE wire representation.
        let bytes = unsafe {
            std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), std::mem::size_of_val(indices))
        };
        h.update(bytes);
    } else {
        for tri in indices {
            for &v in tri {
                h.update(&v.to_le_bytes());
            }
        }
    }
    *h.finalize().as_bytes()
}

/// Evaluate ONLY the frame-dependent subset of the scene and patch it directly
/// onto the cached validated `Snapshot`, leaving all frame-invariant objects,
/// meshes, materials, lights, cameras, and assets completely untouched.
pub(super) type IncrementalFrameOutput = (Arc<Snapshot>, Vec<String>, LazyPreviewPolygons);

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

    // Check active camera & BACYC001 updates (which preserve plan_rev).
    let Some((cur_cam_old, cur_cam_id)) = current_active_camera_id(blend, namespace, &prev_snap)
    else {
        return Ok(None);
    };
    if plan.cameras_with_constraints.contains(&cur_cam_old) {
        return Ok(None);
    }
    let cur_bacyc = current_bacyc_asset(blend, dir)?;
    let bacyc_changed = cur_bacyc != plan.last_bacyc_asset;
    let prev_render = prev_snap.render_settings();
    let cam_changed = cur_cam_id != prev_render.camera;

    let (frame_i32, subframe) = super::scene_frame(blend);
    let frame = frame_i32 as f32 + subframe;
    let key = |domain: &[u8], address| key(namespace, domain, address);

    let (fb, sb) = super::frame_bits(blend);
    let same_frame = cached.frame_bits == fb && cached.subframe_bits == sb;

    // Fast path for a completely static scene OR a camera/BACYC001-only update on the same frame!
    if same_frame
        || (plan.dyn_closure_obs.is_empty()
            && plan.dyn_materials.is_empty()
            && !plan.world_dynamic)
    {
        let mut patch = SnapshotPatch {
            document_id: Some(document_id),
            frame: Some(frame_i32),
            subframe: Some(subframe),
            ..SnapshotPatch::default()
        };
        if cam_changed {
            let mut render = prev_render;
            render.camera = cur_cam_id;
            patch.render = Some(render);
        }
        if bacyc_changed {
            if let Some((old_id, _)) = &plan.last_bacyc_asset {
                patch.assets_remove.push(*old_id);
            }
            if let Some((new_id, new_bytes)) = &cur_bacyc {
                patch.assets_put.push((*new_id, new_bytes.clone()));
            }
        }
        let mut patched = prev_snap.patch_incremental(patch)?;
        super::spill_snapshot_to_mmap(&mut patched);
        let next = Arc::new(patched);
        let warnings = cached.warnings.clone();
        cached.snapshot = Some(Arc::clone(&next));
        cached.base_scene.frame = frame_i32;
        cached.base_scene.subframe = subframe;
        cached.frame_bits = fb;
        cached.subframe_bits = sb;
        if cam_changed {
            cached.base_scene.render.camera = cur_cam_id;
        }
        if bacyc_changed && let Some(plan_mut) = cached.plan.as_mut() {
            plan_mut.last_bacyc_asset = cur_bacyc;
        }
        return Ok(Some((next, warnings, Arc::clone(&cached.polygons))));
    }

    let mut patch = SnapshotPatch {
        document_id: Some(document_id),
        frame: Some(frame_i32),
        subframe: Some(subframe),
        ..SnapshotPatch::default()
    };
    if cam_changed {
        let mut render = prev_render;
        render.camera = cur_cam_id;
        patch.render = Some(render);
    }
    if bacyc_changed {
        if let Some((old_id, _)) = &plan.last_bacyc_asset {
            patch.assets_remove.push(*old_id);
        }
        if let Some((new_id, new_bytes)) = &cur_bacyc {
            patch.assets_put.push((*new_id, new_bytes.clone()));
        }
    }
    let mut warnings = cached.warnings.clone();

    // 1) Reuse pre-decoded dynamic base objects, refreshing only visibility flags
    //    (or full decode only for objects with drivers).
    let mut dyn_objects: Vec<Object> = Vec::with_capacity(plan.dyn_base_objects.len());
    for (base_ob, has_drivers) in &plan.dyn_base_objects {
        if *has_drivers {
            let Some(ob) = blend.object(base_ob.old) else {
                return Ok(None);
            };
            dyn_objects.push(ob);
        } else {
            let mut ob = base_ob.clone();
            refresh_object_visibility(blend, &mut ob);
            dyn_objects.push(ob);
        }
    }

    let actions_pair = (plan.cached_actions.as_slice(), plan.cached_stacks.as_ref());

    // 2) Sample actions & evaluate rigs ONLY on `dyn_objects` using pre-decoded actions!
    let influences = animation::sample_with_actions(blend, &mut dyn_objects, frame, Some(actions_pair));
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
                    super::override_geometry_key(namespace, o.data, &slots)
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

    let mut merged_worlds: Option<HashMap<u64, Mat4>> = None;
    let build_merged_worlds = || {
        let mut w = plan.static_worlds.clone();
        for (&k, &v) in &dyn_worlds {
            w.insert(k, v);
        }
        w
    };

    // 4) Re-lower dynamic World, dynamic Materials, dynamic Cameras, dynamic Lights into a temp `Scene`
    //    so any newly created material/world/light assets are captured cleanly.
    let mut temp_scene = Scene {
        frame: frame_i32,
        subframe,
        provenance: cached.base_scene.provenance.clone(),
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

    let mut updated_mat_digests: Vec<(u64, [u8; 32])> = Vec::new();
    let mut updated_mat_assets: Vec<(u64, Vec<Id>)> = Vec::new();
    let mut kept_mat_asset_ids: HashSet<Id> = HashSet::new();
    if !plan.dyn_materials.is_empty() {
        for &ma_old in &plan.dyn_materials {
            let Some(raw) = blend.get(ma_old) else {
                continue;
            };
            if let Some((tc_targets, true)) = plan.dyn_mat_meta.get(&ma_old) {
                let cur_digest = material_frame_digest(
                    blend,
                    raw,
                    frame,
                    tc_targets,
                    &plan.static_worlds,
                    Some(&dyn_worlds),
                    actions_pair,
                );
                if plan.last_mat_digests.get(&ma_old) == Some(&cur_digest) {
                    if let Some(aids) = plan.dyn_mat_assets.get(&ma_old) {
                        kept_mat_asset_ids.extend(aids.iter().copied());
                    }
                    continue;
                }
                updated_mat_digests.push((ma_old, cur_digest));
            }
            let before_assets: HashSet<Id> = temp_scene.assets.0.keys().copied().collect();
            let mut m = ba_data_abi::blend::material::Material::from_value(raw);
            animation::sample_material_with_actions(blend, raw, frame, &mut m, Some(actions_pair));
            let worlds_ref = merged_worlds.get_or_insert_with(build_merged_worlds);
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
            let mat_new_assets: Vec<Id> = temp_scene
                .assets
                .0
                .keys()
                .filter(|k| !before_assets.contains(*k))
                .copied()
                .collect();
            updated_mat_assets.push((ma_old, mat_new_assets));
            // Preserve staged shader attribute rewrites (`.cycles.attr.*` and active UV promotion).
            if let Some(generic_set) = plan.mat_staged_generic_names.get(&ma_old) {
                for node in graph.nodes.values_mut() {
                    if node.ty == "attribute"
                        && let Some(graph::shader::Value::Str(name)) =
                            node.params.get("attribute").cloned()
                        && generic_set.contains(&name)
                    {
                        node.params.insert(
                            "attribute",
                            graph::shader::Value::Str(format!(".cycles.attr.{name}")),
                        );
                    }
                }
            }
            if let Some(uv_set) = plan.mat_active_uv_labels.get(&ma_old) {
                for (&node_id, node) in &mut graph.nodes {
                    if matches!(node.ty, "attribute" | "normal_map")
                        && let Some(graph::shader::Value::Str(name)) =
                            node.params.get("attribute").cloned()
                        && uv_set.contains(&name)
                    {
                        if node.ty == "attribute" {
                            if let Some(tc) = graph::shader::Node::named("texture_coordinate") { *node = tc; }
                            for link in graph.links.iter_mut().filter(|l| l.src == node_id) {
                                link.out = "UV";
                            }
                        } else {
                            node.params.remove("attribute");
                        }
                    }
                }
            }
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
        let Some(c) = blend.camera(o.data) else {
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
        if cached.base_scene.cameras.get(&id) != Some(&cam) {
            cached.base_scene.cameras.insert(id, cam.clone());
            patch.cameras_put.push((id, cam));
        }
    }

    for (id, idx) in dyn_light_indices {
        let o = &dyn_objects[idx];
        let Some(l_data) = blend.light(o.data) else {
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
        if cached.base_scene.lights.get(&id) != Some(&l) {
            cached.base_scene.lights.insert(id, l.clone());
            patch.lights_put.push((id, l));
        }
    }

    // Reconcile any newly emitted dynamic material/world/light assets and resources.
    patch.resources.extend_from(temp_scene.resources);
    let mut new_asset_set = kept_mat_asset_ids;
    for &aid in &new_asset_set {
        new_dyn_asset_ids.push(aid);
    }
    for (aid, bytes) in temp_scene.assets.0 {
        if super::is_settings_asset(&bytes) {
            continue;
        }
        if new_asset_set.insert(aid) {
            new_dyn_asset_ids.push(aid);
        }
        patch.assets_put.push((aid, bytes));
    }
    for &old_aid in &plan.dyn_asset_ids {
        if !new_asset_set.contains(&old_aid) && !plan.static_asset_ids.contains(&old_aid) {
            patch.assets_remove.push(old_aid);
        }
    }

    // 5) Re-evaluate ONLY dynamic meshes (`dyn_bindings`)!
    let mut eval_cages: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
    // Track (positions_hash, indices_hash, optional deformed positions+normals for pointiness)
    // for dynamic meshes that have staged BAATTR02 attributes.
    let staged_geom_ids: HashSet<Id> = plan.dyn_staged_attrs.iter().map(|e| e.geom_id).collect();
    let pointiness_geom_ids: HashSet<Id> = plan
        .dyn_staged_attrs
        .iter()
        .filter(|e| {
            e.attrs
                .iter()
                .any(|a| matches!(a.kind, CachedStagedAttrKind::Pointiness))
        })
        .map(|e| e.geom_id)
        .collect();
    let mut dyn_mesh_hashes: HashMap<Id, (H, H, usize)> = HashMap::new();
    type PointinessInput = (Vec<[f32; 3]>, Vec<[f32; 3]>);
    let mut dyn_pointiness_data: HashMap<Id, PointinessInput> = HashMap::new();

    if !dyn_bindings.is_empty() {
        let mut remaining = usize::MAX;
        // Temporary scene to intern color attribute streams for dynamic meshes.
        let mut mesh_res_scene = Scene::default();
        for (mesh_old, users) in dyn_bindings {
            // Ultra-fast topology-preserving deform path for cached shape-key-only meshes:
            // zero .blend mesh decode, zero shape-key prepare, parallel SIMD blend,
            // bit-exact CSR parallel normals, zero UV/indices/tri_material/tri_flags rebuild!
            let all_no_mods = users.keys().all(|id| !dyn_evaluated.contains_key(id));
            let any_generated_axis = users
                .values()
                .any(|slots| slots.iter().any(|s| cached.axes.contains_key(s)));
            if all_no_mods
                && !any_generated_axis
                && let Some(cached_dm) = plan.dyn_mesh_cache.get(&mesh_old)
                && let Some(prepared) = cached_dm.prepared_shapes.as_ref()
                && let Some(deform_topo) = cached_dm.deform_topo.as_ref()
                && let Ok(deformed_positions) =
                    prepared.evaluate(blend, frame, Some(actions_pair))
                && let Some(deformed_normals) =
                    deform_topo.try_deform_normals(&cached_dm.base_mesh, &deformed_positions)
            {
                let any_baattr = users.keys().any(|id| staged_geom_ids.contains(id));
                let p_hash_opt = any_baattr.then(|| canonical_positions_hash(&deformed_positions));
                if users.len() == 1 {
                    let (id, _) = users.into_iter().next().unwrap();
                    if let Some(p_hash) = p_hash_opt {
                        dyn_mesh_hashes.insert(
                            id,
                            (p_hash, cached_dm.base_indices_hash, deformed_positions.len()),
                        );
                    }
                    if pointiness_geom_ids.contains(&id) {
                        dyn_pointiness_data.insert(
                            id,
                            (deformed_positions.clone(), deformed_normals.clone()),
                        );
                    }
                    patch.meshes_deform_put.push(MeshDeformPatch {
                        id,
                        positions: deformed_positions,
                        positions_hash: p_hash_opt,
                        normals: deformed_normals,
                        corner_normals: false,
                        attrs: None,
                    });
                } else {
                    for (id, _slots) in users {
                        if let Some(p_hash) = p_hash_opt
                            && staged_geom_ids.contains(&id)
                        {
                            dyn_mesh_hashes.insert(
                                id,
                                (p_hash, cached_dm.base_indices_hash, deformed_positions.len()),
                            );
                        }
                        if pointiness_geom_ids.contains(&id) {
                            dyn_pointiness_data.insert(
                                id,
                                (deformed_positions.clone(), deformed_normals.clone()),
                            );
                        }
                        patch.meshes_deform_put.push(MeshDeformPatch {
                            id,
                            positions: deformed_positions.clone(),
                            positions_hash: p_hash_opt,
                            normals: deformed_normals.clone(),
                            corner_normals: false,
                            attrs: None,
                        });
                    }
                }
                continue;
            }

            let mut mesh = if let Some(cached_dm) = plan.dyn_mesh_cache.get(&mesh_old) {
                cached_dm.base_mesh.clone()
            } else {
                blend
                    .mesh(mesh_old)
                    .with_context(|| format!("mesh {mesh_old}"))?
            };
            if blend.get(mesh.old).is_some_and(|v| v.ptr("key") != 0)
                && users.keys().any(|id| {
                    !dyn_evaluated
                        .get(id)
                        .is_some_and(|&idx| skins.contains_key(&dyn_objects[idx].old))
                })
            {
                let res = if let Some(prepared) = plan
                    .dyn_mesh_cache
                    .get(&mesh_old)
                    .and_then(|c| c.prepared_shapes.as_ref())
                {
                    prepared.evaluate(blend, frame, Some(actions_pair))
                } else {
                    shapes::positions(blend, &mesh, frame)
                };
                match res {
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
                    let worlds_ref = merged_worlds.get_or_insert_with(build_merged_worlds);
                    let nodes_context =
                        eval::NodesContext::new(&dyn_objects, &skins, worlds_ref, &poses);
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
                                && blend.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render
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
                    let default_color = plan
                        .dyn_mesh_cache
                        .get(&mesh.old)
                        .and_then(|c| c.default_color.clone())
                        .or_else(|| {
                            blend.get(mesh.old).and_then(|raw| {
                                let render = raw.string("default_color_attribute");
                                if !render.is_empty() {
                                    return Some(render.to_owned());
                                }
                                let active = raw.string("active_color_attribute");
                                (!active.is_empty()).then(|| active.to_owned())
                            })
                        });
                    geometry::colors_with_default(
                        color_source,
                        default_color.as_deref(),
                        &mut lowered,
                        &cached.base_scene.materials,
                        &mut mesh_res_scene.resources,
                    )?;
                }
                if staged_geom_ids.contains(&id) {
                    let p_hash = canonical_positions_hash(&lowered.positions);
                    let i_hash = canonical_indices_hash(&lowered.indices);
                    dyn_mesh_hashes.insert(id, (p_hash, i_hash, lowered.positions.len()));
                }
                if pointiness_geom_ids.contains(&id) {
                    dyn_pointiness_data.insert(
                        id,
                        (lowered.positions.clone(), lowered.normals.clone()),
                    );
                }
                // Only maintain PreviewPolygons when a preview rasterizer has
                // already requested them; Cycles/headless renders allocate none.
                if let Some(existing_map) = cached.polygons.get() {
                    if color_source.positions.len() == lowered.positions.len()
                        && color_source.face_offsets.len() >= 2
                    {
                        let poly_unchanged = existing_map.get(&id).is_some_and(|p| {
                            p.vertex_count == color_source.positions.len()
                                && p.face_offsets.len() == color_source.face_offsets.len()
                                && p.corner_verts.len() == color_source.corner_verts.len()
                                && !dyn_evaluated.contains_key(&id)
                        });
                        if !poly_unchanged {
                            let mut next_map = Arc::clone(existing_map);
                            Arc::make_mut(&mut next_map).insert(
                                id,
                                Arc::new(PreviewPolygons {
                                    vertex_count: color_source.positions.len(),
                                    face_offsets: color_source.face_offsets.clone(),
                                    corner_verts: color_source.corner_verts.clone(),
                                    sharp_face: color_source.sharp_face.clone(),
                                    material_indices: color_source.material_indices.clone(),
                                }),
                            );
                            let cell = std::sync::OnceLock::new();
                            let _ = cell.set(next_map);
                            cached.polygons = Arc::new(cell);
                        }
                    } else if existing_map.contains_key(&id) {
                        let mut next_map = Arc::clone(existing_map);
                        Arc::make_mut(&mut next_map).remove(&id);
                        let cell = std::sync::OnceLock::new();
                        let _ = cell.set(next_map);
                        cached.polygons = Arc::new(cell);
                    }
                } else {
                    // Detach from any prior frame's uninitialized sidecar cell
                    // so a later lazy build on an older frame cannot leak here.
                    cached.polygons = Arc::new(std::sync::OnceLock::new());
                }
                patch.meshes_put.push((id, lowered));
            }
        }
        patch.resources.extend_from(mesh_res_scene.resources);
    }

    // 5b) Emit updated BAATTR02 assets for dynamic geometry objects in parallel,
    //     and remove previous frame's dynamic BAATTR02 assets so RSS stays flat!
    let mut new_dyn_baattr_ids: Vec<Id> = Vec::new();
    if !plan.dyn_staged_attrs.is_empty() {
        enum BaattrJob {
            Ready {
                p_hash: H,
                i_hash: H,
                entity_id: Id,
                label: String,
                corners: bool,
                raw_bytes: Arc<Vec<u8>>,
            },
            Owned {
                p_hash: H,
                i_hash: H,
                entity_id: Id,
                label: String,
                corners: bool,
                raw_bytes: Vec<u8>,
            },
        }
        let mut jobs: Vec<BaattrJob> = Vec::new();
        for entry in &plan.dyn_staged_attrs {
            let Some(&(p_hash, i_hash, v_count)) = dyn_mesh_hashes.get(&entry.geom_id) else {
                continue;
            };
            for attr in &entry.attrs {
                match &attr.kind {
                    CachedStagedAttrKind::StaticPoint {
                        raw_bytes,
                        expected_verts,
                    } if *expected_verts == v_count => {
                        jobs.push(BaattrJob::Ready {
                            p_hash,
                            i_hash,
                            entity_id: entry.entity_id,
                            label: attr.label.clone(),
                            corners: false,
                            raw_bytes: Arc::clone(raw_bytes),
                        });
                    }
                    CachedStagedAttrKind::StaticCornerOrFace {
                        domain,
                        values,
                        cached_raw_bytes,
                        cached_indices_hash,
                    } => {
                        if *cached_indices_hash == i_hash {
                            jobs.push(BaattrJob::Ready {
                                p_hash,
                                i_hash,
                                entity_id: entry.entity_id,
                                label: attr.label.clone(),
                                corners: true,
                                raw_bytes: Arc::clone(cached_raw_bytes),
                            });
                        } else if let Some(cached_dm) = plan.dyn_mesh_cache.get(&entry.mesh_old) {
                            // Quad diagonal flipped -> fall back cleanly to full lower_impl for exact corner expansion!
                            let _ = (domain, values, cached_dm);
                            return Ok(None);
                        }
                    }
                    CachedStagedAttrKind::StaticUv {
                        uv_name: _,
                        cached_raw_bytes,
                        cached_indices_hash,
                    } => {
                        if *cached_indices_hash == i_hash {
                            jobs.push(BaattrJob::Ready {
                                p_hash,
                                i_hash,
                                entity_id: entry.entity_id,
                                label: attr.label.clone(),
                                corners: true,
                                raw_bytes: Arc::clone(cached_raw_bytes),
                            });
                        } else {
                            return Ok(None);
                        }
                    }
                    CachedStagedAttrKind::Pointiness => {
                        if let Some(cached_dm) = plan.dyn_mesh_cache.get(&entry.mesh_old)
                            && let Some((pos, nrm)) = dyn_pointiness_data.get(&entry.geom_id)
                        {
                            let mut cage = cached_dm.base_mesh.clone();
                            cage.positions = pos.clone();
                            if let Some(raw) =
                                surface::shader_attributes::compute_pointiness_bytes(&cage, nrm)
                            {
                                jobs.push(BaattrJob::Owned {
                                    p_hash,
                                    i_hash,
                                    entity_id: entry.entity_id,
                                    label: attr.label.clone(),
                                    corners: false,
                                    raw_bytes: raw,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let encoded: Vec<(Id, H, Vec<u8>)> = if jobs.len() > 1 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = jobs
                    .into_iter()
                    .map(|job| {
                        scope.spawn(move || match job {
                            BaattrJob::Ready {
                                p_hash,
                                i_hash,
                                entity_id,
                                label,
                                corners,
                                raw_bytes,
                            } => surface::shader_attributes::encode_baattr02_hashed(
                                p_hash,
                                i_hash,
                                entity_id,
                                &label,
                                corners,
                                &raw_bytes,
                            ),
                            BaattrJob::Owned {
                                p_hash,
                                i_hash,
                                entity_id,
                                label,
                                corners,
                                raw_bytes,
                            } => surface::shader_attributes::encode_baattr02_hashed(
                                p_hash,
                                i_hash,
                                entity_id,
                                &label,
                                corners,
                                &raw_bytes,
                            ),
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("baattr02 worker"))
                    .collect()
            })
        } else {
            jobs.into_iter()
                .map(|job| match job {
                    BaattrJob::Ready {
                        p_hash,
                        i_hash,
                        entity_id,
                        label,
                        corners,
                        raw_bytes,
                    } => surface::shader_attributes::encode_baattr02_hashed(
                        p_hash,
                        i_hash,
                        entity_id,
                        &label,
                        corners,
                        &raw_bytes,
                    ),
                    BaattrJob::Owned {
                        p_hash,
                        i_hash,
                        entity_id,
                        label,
                        corners,
                        raw_bytes,
                    } => surface::shader_attributes::encode_baattr02_hashed(
                        p_hash,
                        i_hash,
                        entity_id,
                        &label,
                        corners,
                        &raw_bytes,
                    ),
                })
                .collect()
        };
        let mut new_baattr_set = HashSet::with_capacity(encoded.len());
        for (aid, slab_h, data) in encoded {
            new_baattr_set.insert(aid);
            new_dyn_baattr_ids.push(aid);
            patch.assets_put_prehashed.push((aid, slab_h, data));
        }
        for &old_aid in &plan.dyn_baattr_ids {
            if !new_baattr_set.contains(&old_aid) && !plan.static_asset_ids.contains(&old_aid) {
                patch.assets_remove.push(old_aid);
            }
        }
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
        if prev_snap.entity(eid).as_ref() != Some(&ent) {
            cached.base_scene.entities.insert(eid, ent.clone());
            patch.entities_put.push(ent);
        }
    }

    // 8) Patch the previous validated snapshot incrementally!
    let mut patched = prev_snap.patch_incremental(patch)?;
    super::spill_snapshot_to_mmap(&mut patched);
    let next = Arc::new(patched);
    cached.base_scene.resources.adopt_backing(&next);
    cached.snapshot = Some(Arc::clone(&next));
    cached.base_scene.frame = frame_i32;
    cached.base_scene.subframe = subframe;
    cached.frame_bits = fb;
    cached.subframe_bits = sb;
    // Incremental frame patching mutates `base_scene` without recomputing
    // full-scene `worlds_hash`/`skins_hash`; invalidate them so a later
    // `authored_rev` miss at the original frame cannot reuse this frame.
    cached.pose_hashes_valid = false;
    if cam_changed {
        cached.base_scene.render.camera = cur_cam_id;
    }
    if let Some(plan_mut) = cached.plan.as_mut() {
        plan_mut.dyn_asset_ids = new_dyn_asset_ids;
        for (ma_old, digest) in updated_mat_digests {
            plan_mut.last_mat_digests.insert(ma_old, digest);
        }
        for (ma_old, aids) in updated_mat_assets {
            plan_mut.dyn_mat_assets.insert(ma_old, aids);
        }
        if !plan_mut.dyn_staged_attrs.is_empty() {
            plan_mut.dyn_baattr_ids = new_dyn_baattr_ids;
        }
        if bacyc_changed {
            plan_mut.last_bacyc_asset = cur_bacyc;
        }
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

        // 8) Ephemeral denoise_use_gpu_override preserves authored_rev, updates BACYC001,
        //    and reverts cleanly without copying or mutating the authored blend.
        let rev_before_ov = eng.authored_rev();
        let prev_ov = eng.set_denoise_use_gpu_override(Some(true));
        assert_eq!(prev_ov, None);
        eng.flush_deferred().unwrap();
        assert_eq!(eng.authored_rev(), rev_before_ov);
        let scene_h = eng.active_scene().unwrap();
        assert_eq!(
            eng.get_json(scene_h, "cycles.denoising_use_gpu")
                .unwrap()
                .as_bool(),
            Some(true)
        );
        eng.set_denoise_use_gpu_override(prev_ov);
        eng.flush_deferred().unwrap();

        // 9) Reset / open isolation: file_reset clears cache and bumps authored_rev
        let rev_before_reset = eng.authored_rev();
        eng.file_reset(320, 240, 4, 24).unwrap();
        assert_ne!(eng.authored_rev(), rev_before_reset);
        assert!(eng.find(Kind::Object, "StaticProp_0").is_err());
    }

    /// Vertex colours stay on a mesh that moves, with a material that reads them and with
    /// none, whether shape keys or a rig move it.
    #[test]
    fn a_deformed_mesh_keeps_its_vertex_colours() {
        use crate::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
        let mut eng = factory();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        let source = eng.ptr(cube, "data").unwrap().unwrap();
        eng.clear_materials(source).unwrap();
        let paint: Vec<f32> = (0..24).flat_map(|i| [i as f32 / 24.0, 0.5, 0.25, 1.0]).collect();
        eng.mesh_attribute_set(
            source,
            "Paint",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(&paint),
        )
        .unwrap();
        let reader = eng.create(Kind::Material, "Reader").unwrap();
        eng.enable_nodes(reader).unwrap();
        let tree = eng.node_tree(reader).unwrap().unwrap();
        let node = eng.create_node(tree, "ShaderNodeAttribute", "Paint").unwrap();
        let colour = eng.create_output_socket(node, "NodeSocketColor", "Color", "Color").unwrap();
        eng.set_str(node, "attribute_name", "Paint").unwrap();
        let shader = eng.nodes(tree).unwrap().into_iter()
            .find(|&n| eng.value(n).unwrap().string("idname") == "ShaderNodeBsdfPrincipled")
            .unwrap();
        let input = eng.find_socket(shader, "Base Color").unwrap();
        eng.create_link(tree, node, colour, shader, input).unwrap();

        let data = eng.create(Kind::Armature, "Rig").unwrap();
        let rig = eng.create_object("Rig", Some(data)).unwrap();
        eng.create_bone(data, "Bone", [0.0; 3], [0.0, 0.0, 1.0], None).unwrap();
        eng.ensure_object_pose(rig).unwrap();
        eng.keyframes_insert(
            rig,
            "pose.bones[\"Bone\"].location",
            &[(1.0, vec![0.0; 3]), (10.0, vec![0.0, 2.0, 0.0])],
        )
        .unwrap();
        let names = ["KeyPlain", "KeyRead", "RigPlain", "RigRead"];
        for name in names {
            let mesh = eng.copy_id(source).unwrap();
            if name.ends_with("Read") {
                eng.append_material(mesh, reader).unwrap();
            }
            let object = eng.create_object(name, Some(mesh)).unwrap();
            if name.starts_with("Rig") {
                eng.vertex_group_assign(object, "Bone", &[], &[1.0; 8], 0).unwrap();
                let skin = eng.create_modifier(object, "ARMATURE", "Skin").unwrap();
                eng.set_ptr(skin, "object", Some(rig)).unwrap();
            } else {
                eng.shape_key_add(object, "Basis", false).unwrap();
                let key = eng.shape_key_add(object, "Up", false).unwrap();
                let points = eng.key_block_points(key).unwrap();
                let raised: Vec<f32> = points.iter().flat_map(|p| [p[0], p[1], p[2] + 1.0]).collect();
                eng.key_block_set_points_flat(key, &raised).unwrap();
                eng.keyframes_insert(key, "value", &[(1.0, vec![0.0]), (10.0, vec![1.0])]).unwrap();
            }
        }
        for frame in [1, 5, 10, 3] {
            eng.frame_set(frame).unwrap();
            assert_matches_uncached(&eng, &names, &format!("frame {frame}"));
            let fresh = NativeEngine::from_bytes(eng.exact_save()).unwrap();
            let [here, there] = [&eng, &fresh].map(|engine| {
                let scene = crate::scene::rebuild(&engine.snapshot()).unwrap();
                let mut streams: Vec<Vec<u8>> = (scene.assets.0.values())
                    .filter(|data| data.starts_with(b"BAATTR"))
                    // Without the identity of the object, which every document gives anew.
                    .map(|data| [&data[..72], &data[88..]].concat())
                    .collect();
                streams.sort();
                streams
            });
            assert_eq!(here.len(), 2, "frame {frame}: both that read the colours have them");
            assert!(here == there, "frame {frame}: colours differ from a fresh evaluation");
        }
    }
}
