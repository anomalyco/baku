//! schema.search and schema.describe: the RNA, operator and node-socket oracle.
//!
//! The index, its ranking and every describe payload are `ba_core::schema_oracle`'s. What a
//! session adds is the one answer that depends on its scene: why a native operator's poll()
//! would fail now, read from the live document on every describe and never cached.

use super::support::i64_param;
use super::{NativeCommandContext, NativeRegistry};
use ba_core::dom::NativeEngine;
use ba_core::schema_oracle;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};

fn handle_search(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    // An integral float is an integer to admission, so it is one to the oracle.
    let mut params = params.clone();
    if params.get("limit").is_some_and(Value::is_f64)
        && let Some(limit) = i64_param(&params, "limit")
    {
        params["limit"] = json!(limit);
    }
    let result = schema_oracle::search(&params)?;
    if ctx.state.oracle_cache.is_none() {
        ctx.state.oracle_cache = Some(json!({
            "built": true,
            "blender_version": result["blender_version"],
            "build_ms": result["index_build_ms"],
            "structs": schema_oracle::oracle().struct_count(),
        }));
    }
    Ok(result)
}

fn handle_describe(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let engine = &*ctx.engine;
    schema_oracle::describe_with_poll(params, |id| {
        operator_context_requirement(id)
            .and_then(|requirement| live_poll_error(engine, id, requirement))
    })
}

/// The context a native operator's poll() needs, read by `schema.describe` to report why an
/// operator cannot run in the current session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextRequirement {
    /// Nothing beyond a scene: the operators that poll true everywhere.
    Always,
    /// An active object (context.object / context.active_object).
    ActiveObject,
    /// An editable active object in object or pose mode.
    EditableObject,
    /// The active object in object mode (context.mode == 'OBJECT').
    ObjectMode,
    /// An active mesh object.
    ActiveMesh,
    /// The active object in edit mode on a mesh (context.mode == 'EDIT_MESH').
    EditMesh,
    /// An active mesh object with a UV layer (uv.export_layout's poll).
    ActiveUvMesh,
    /// The active object with a rigid body (context.object.rigid_body).
    ActiveRigidBody,
    /// An editable grease pencil object with an active layer.
    ActiveGreasePencil,
    /// An armature object, in any mode.
    ActiveArmature,
    /// An armature in edit or pose mode.
    EditOrPoseArmature,
    /// An armature in pose mode with a pose (pose-mode operators).
    PoseArmature,
    /// Pose mode and an active pose selection set (the *_NeedSelSetMixin poll).
    PoseSelectionSet,
    /// An active constraint in context (context.constraint).
    ActiveConstraint,
    /// An animated ID in context (context.animated_id).
    AnimatedId,
    /// An active NLA strip in context (context.nla_strip).
    ActiveNlaStrip,
    /// An asset in context (context.asset, an Asset Browser selection).
    ActiveAsset,
    /// An Asset Browser area in context (context.space_data, browse mode ASSETS).
    AssetBrowser,
    /// A world whose node tree can render a volume (world.convert_volume_to_mesh).
    ActiveWorld,
    /// An active light (cycles.use_shading_nodes' poll).
    ActiveLight,
    /// An editable (non-linked) scene.
    EditableScene,
    /// A non-empty object selection.
    Selection,
    /// The scene's sequence editor.
    Sequencer,
    /// The sequence editor and its active strip.
    SequencerStrip,
    /// A Freestyle line set in the view layer's Freestyle settings.
    FreestyleLineSet,
    /// An Action in context (context.id, asset.assign_action's poll).
    ActionInContext,
    /// Pose mode and an Action asset in context (PoseAssetUser.poll).
    PoseAsset,
    /// The pose Action the clipboard/previous-action state names.
    PreviousPoseAction,
}

impl ContextRequirement {
    /// The context override a caller must pass for a requirement the live session cannot supply,
    /// as schema.describe's poll_error names it.
    fn override_needs(self) -> Option<&'static str> {
        match self {
            Self::AssetBrowser => Some("asset browser (space_data, area)"),
            Self::ActiveAsset | Self::PoseAsset => Some("an asset (context.asset)"),
            Self::ActionInContext => Some("an Action (context.id)"),
            Self::AnimatedId => Some("an animated ID (context.animated_id)"),
            Self::ActiveNlaStrip => Some("an NLA strip (context.nla_strip)"),
            _ => None,
        }
    }

    /// What the requirement asks for, as a poll_error names it.
    fn needs(self) -> &'static str {
        match self {
            Self::Always => "no context beyond a scene",
            Self::ActiveObject => "an active object",
            Self::EditableObject => "an editable active object in object or pose mode",
            Self::ObjectMode => "object mode (context.mode == 'OBJECT')",
            Self::ActiveMesh => "an active mesh object",
            Self::EditMesh => "the mesh edit mode (context.mode == 'EDIT_MESH')",
            Self::ActiveUvMesh => "an active mesh object with a UV layer",
            Self::ActiveRigidBody => "an active object with a rigid body",
            Self::ActiveGreasePencil => "an editable grease pencil object with an active layer",
            Self::ActiveArmature => "an armature object",
            Self::EditOrPoseArmature => "an armature in edit or pose mode",
            Self::PoseArmature => "an armature in pose mode",
            Self::PoseSelectionSet => "pose mode and an active selection set",
            Self::ActiveConstraint => "an active constraint (context.constraint)",
            Self::AnimatedId => "an animated ID (context.animated_id)",
            Self::ActiveNlaStrip => "an active NLA strip (context.nla_strip)",
            Self::ActiveAsset => "an asset in context (context.asset)",
            Self::AssetBrowser => "an Asset Browser in context (context.space_data)",
            Self::ActiveWorld => "a world whose output node has a volume",
            Self::ActiveLight => "an active light",
            Self::EditableScene => "an editable scene",
            Self::Selection => "a non-empty object selection",
            Self::Sequencer => "the sequence editor",
            Self::SequencerStrip => "the sequence editor and an active strip",
            Self::FreestyleLineSet => "a Freestyle line set",
            Self::ActionInContext => "an Action in context (context.id)",
            Self::PoseAsset => "pose mode and an Action asset in context (context.asset)",
            Self::PreviousPoseAction => "an Action asset the previous-action state names",
        }
    }
}

/// Blender 5.3.0 native operator poll() context requirements, in registration order.
const OPERATOR_CONTEXT_REQUIREMENTS: &[(&str, ContextRequirement)] = {
    use ContextRequirement::*;
    &[
        ("mesh.primitive_torus_add", EditableScene),
        ("mesh.select_next_item", EditMesh),
        ("mesh.select_prev_item", EditMesh),
        ("object.align", ObjectMode),
        ("object.anim_transforms_to_deltas", EditableScene),
        ("object.assign_property_defaults", EditableObject),
        ("object.hide_render_clear_all", Always),
        ("object.instance_offset_from_cursor", Always),
        ("object.instance_offset_from_object", ActiveObject),
        ("object.instance_offset_to_cursor", Always),
        ("object.isolate_type_render", ActiveObject),
        ("object.join_uvs", ActiveMesh),
        ("object.make_dupli_face", Always),
        ("object.randomize_transform", ObjectMode),
        ("object.select_camera", Always),
        ("object.select_hierarchy", ActiveObject),
        ("object.select_pattern", Always),
        ("object.shape_key_transfer", ActiveMesh),
        ("object.subdivision_set", Always),
        ("object.transforms_to_deltas", EditableScene),
        ("render.swap_dimensions", Always),
        ("wm.blend_strings_utf8_validate", Always),
        ("world.convert_volume_to_mesh", ActiveWorld),
        ("uv.follow_active_quads", EditMesh),
        ("uv.lightmap_pack", EditMesh),
        ("uv.align_rotation", EditMesh),
        ("uv.randomize_uv_transform", EditMesh),
        ("paint.vertex_color_dirt", ActiveMesh),
        ("image.import_as_mesh_planes", Always),
        ("image.convert_to_mesh_plane", Selection),
        ("object.geometry_nodes_move_to_nodes", EditMesh),
        ("node.new_geometry_nodes_modifier", ActiveObject),
        ("node.new_geometry_node_group_assign", ActiveObject),
        ("object.quick_smoke", ObjectMode),
        ("object.quick_liquid", Always),
        ("object.quick_explode", ObjectMode),
        ("object.quick_fur", ObjectMode),
        ("rigidbody.object_settings_copy", ActiveRigidBody),
        ("rigidbody.bake_to_keyframes", ActiveRigidBody),
        ("rigidbody.connect", ActiveRigidBody),
        ("constraint.add_target", ActiveConstraint),
        ("constraint.remove_target", ActiveConstraint),
        ("constraint.normalize_target_weights", ActiveConstraint),
        ("constraint.disable_keep_transform", ActiveConstraint),
        ("grease_pencil.relative_layer_mask_add", ActiveGreasePencil),
        ("nla.bake", Always),
        ("anim.clear_useless_actions", Always),
        ("anim.slot_new_for_id", AnimatedId),
        ("anim.slot_unassign_from_id", AnimatedId),
        ("anim.slot_unassign_from_constraint", ActiveConstraint),
        ("anim.slot_unassign_from_nla_strip", ActiveNlaStrip),
        ("anim.version_bone_hide_property", Selection),
        ("armature.copy_bone_color_to_selected", EditOrPoseArmature),
        ("armature.collection_show_all", ActiveArmature),
        ("armature.collection_unsolo_all", ActiveArmature),
        ("armature.collection_remove_unused", ActiveArmature),
        ("pose.selection_set_add", PoseArmature),
        ("pose.selection_set_add_and_assign", PoseArmature),
        ("pose.selection_set_assign", PoseArmature),
        ("pose.selection_set_copy", PoseSelectionSet),
        ("pose.selection_set_delete_all", PoseArmature),
        ("pose.selection_set_deselect", PoseSelectionSet),
        ("pose.selection_set_move", PoseArmature),
        ("pose.selection_set_paste", PoseArmature),
        ("pose.selection_set_remove", PoseSelectionSet),
        ("pose.selection_set_remove_bones", PoseArmature),
        ("pose.selection_set_select", PoseSelectionSet),
        ("pose.selection_set_unassign", PoseSelectionSet),
        ("object.copy_global_transform", ActiveObject),
        ("object.copy_relative_transform", ActiveObject),
        ("object.paste_transform", ActiveObject),
        ("object.fix_to_camera", ActiveObject),
        ("object.delete_fix_to_camera_keys", ActiveObject),
        ("sequencer.fades_add", Sequencer),
        ("sequencer.fades_clear", Sequencer),
        ("sequencer.crossfade_sounds", SequencerStrip),
        ("sequencer.split_multicam", SequencerStrip),
        ("sequencer.deinterlace_selected_movies", Sequencer),
        ("scene.freestyle_fill_range_by_selection", FreestyleLineSet),
        ("scene.freestyle_add_edge_marks_to_keying_set", ActiveMesh),
        ("scene.freestyle_add_face_marks_to_keying_set", ActiveMesh),
        ("asset.tag_add", ActiveAsset),
        ("asset.tag_remove", ActiveAsset),
        ("clip.constraint_to_fcurve", Always),
        ("wm.properties_add", Always),
        ("wm.properties_remove", Always),
        ("wm.properties_edit", Always),
        ("wm.properties_edit_value", Always),
        ("wm.batch_rename", Always),
        ("uv.export_layout", ActiveUvMesh),
        ("asset.assign_action", ActionInContext),
        ("poselib.copy_as_asset", PoseArmature),
        ("poselib.paste_asset", AssetBrowser),
        ("poselib.pose_asset_select_bones", PoseAsset),
        ("poselib.restore_previous_action", PreviousPoseAction),
        ("import_curve.svg", Always),
        ("import_anim.bvh", Always),
        ("export_anim.bvh", ActiveArmature),
        ("export_scene.fbx", Always),
        ("import_scene.fbx", Always),
        ("export_scene.gltf", Always),
        ("import_scene.gltf", Always),
        ("cycles.denoise_animation", Always),
        ("cycles.merge_images", Always),
        ("cycles.use_shading_nodes", ActiveLight),
    ]
};

fn operator_context_requirement(id: &str) -> Option<ContextRequirement> {
    OPERATOR_CONTEXT_REQUIREMENTS
        .iter()
        .find(|(op_id, _)| *op_id == id)
        .map(|(_, requirement)| *requirement)
}

/// bConstraint.flag bit of the constraint context.constraint names.
const CONSTRAINT_ACTIVE: i64 = 1 << 4;
/// FreestyleLineSet.flags bit of the view layer's active line set.
const FREESTYLE_LINESET_CURRENT: i64 = 1 << 0;

/// Object.mode as RNA names it; None for a mode this probe does not know.
fn mode_name(mode: i64) -> Option<&'static str> {
    Some(match mode {
        0 => "OBJECT",
        0x1 => "EDIT",
        0x2 => "SCULPT",
        0x4 => "VERTEX_PAINT",
        0x8 => "WEIGHT_PAINT",
        0x10 => "TEXTURE_PAINT",
        0x20 => "PARTICLE_EDIT",
        0x40 => "POSE",
        0x80 => "EDIT_GPENCIL",
        0x100 => "PAINT_GREASE_PENCIL",
        0x200 => "SCULPT_GREASE_PENCIL",
        0x400 => "WEIGHT_GREASE_PENCIL",
        0x800 => "VERTEX_GREASE_PENCIL",
        0x1000 => "SCULPT_CURVES",
        _ => return None,
    })
}
/// Modes with a live edit, sculpt or paint buffer that can be left for object mode and resumed.
fn switchable(mode: &str) -> bool {
    matches!(
        mode,
        "EDIT" | "SCULPT" | "WEIGHT_PAINT" | "VERTEX_PAINT" | "TEXTURE_PAINT"
    )
}

/// What this headless session offers the operators whose poll() needs a context. `None` means
/// "not read" and answers "cannot tell", never a made-up failure.
#[derive(Default)]
struct LiveContext {
    active_name: Option<String>,
    active_type: Option<String>,
    active_mode: Option<String>,
    can_switch_mode: bool,
    selected: Option<usize>,
    sequence_editor: Option<bool>,
    active_strip: Option<bool>,
    world: Option<bool>,
    editable_scene: Option<bool>,
    constraint: Option<bool>,
    uv_layers: Option<bool>,
    rigid_body: Option<bool>,
    selection_sets: Option<usize>,
    active_selection_set: Option<i64>,
    freestyle_lineset: Option<bool>,
}

impl LiveContext {
    /// The session's context, read now from the document. Pose selection sets are the one
    /// thing it does not answer, and stay unread.
    fn read(engine: &NativeEngine) -> Self {
        let mut context = Self {
            selected: engine.selected_objects().ok().map(|objects| objects.len()),
            ..Self::default()
        };
        if let Ok(scene) = engine.active_scene().and_then(|scene| engine.value(scene)) {
            context.editable_scene = Some(scene.ptr("id.lib") == 0);
            context.world = Some(scene.ptr("world") != 0);
            let editor = scene.follow("ed");
            context.sequence_editor = Some(editor.is_some());
            context.active_strip = match editor {
                None => Some(false),
                Some(editor) => editor
                    .field("act_strip")
                    .map(|_| editor.ptr("act_strip") != 0),
            };
        }
        if let Ok(layer) = engine.view_layer().and_then(|layer| engine.value(layer)) {
            context.freestyle_lineset = Some(
                layer
                    .list("freestyle_config.linesets")
                    .any(|lineset| lineset.int("flags") & FREESTYLE_LINESET_CURRENT != 0),
            );
        }
        // Everything about the active object is read through its handle: a name may be shared
        // by a linked object and a local one.
        let Some(active) = engine.active_object() else {
            return context;
        };
        let Ok(object) = engine.value(active) else {
            return context;
        };
        context.active_type = engine
            .get_json(active, "type")
            .ok()
            .and_then(|kind| kind.as_str().map(str::to_string));
        context.active_mode = mode_name(object.int("mode")).map(str::to_string);
        // A linked object cannot leave its mode: its data is its library's.
        context.can_switch_mode =
            object.ptr("id.lib") == 0 && context.active_mode.as_deref().is_some_and(switchable);
        context.constraint = Some(
            object
                .list("constraints")
                .any(|constraint| constraint.int("flag") & CONSTRAINT_ACTIVE != 0),
        );
        context.rigid_body = Some(object.ptr("rigidbody_object") != 0);
        if let Some(data) = object.follow("data").filter(|data| data.ty() == "Mesh") {
            context.uv_layers = engine
                .document()
                .mesh(data.old())
                .ok()
                .map(|mesh| !mesh.uv_maps.is_empty() || !mesh.uvs.is_empty());
        }
        context.active_name = Some(object.id_name().to_string());
        context
    }
    /// The session as a poll_error names it.
    fn summary(&self) -> String {
        let active = match (&self.active_name, &self.active_type, &self.active_mode) {
            (Some(name), Some(kind), Some(mode)) => {
                format!("the active object '{name}' is a {kind} in {mode} mode")
            }
            (Some(name), _, _) => format!("the active object is '{name}'"),
            _ => "the session has no active object".to_string(),
        };
        let selected = match self.selected {
            Some(0) | None => String::new(),
            Some(count) => format!(", {count} object(s) selected"),
        };
        format!("{active}{selected}")
    }

    fn pose_mode(&self) -> Option<bool> {
        match (self.active_type.as_deref(), self.active_mode.as_deref()) {
            (Some("ARMATURE"), Some("POSE")) => Some(true),
            (Some(_), Some(_)) => Some(false),
            _ => None,
        }
    }

    fn active_is(&self, kind: &str) -> Option<bool> {
        self.active_type.as_deref().map(|found| found == kind)
    }

    fn mode_is(&self, mode: &str) -> Option<bool> {
        self.active_mode.as_deref().map(|found| found == mode)
    }
}

/// How a context requirement reads against the live session.
#[derive(Debug, PartialEq)]
enum PollState {
    Met,
    Missing,
    Unknown,
}

fn evaluate(requirement: ContextRequirement, live: &LiveContext) -> PollState {
    use ContextRequirement as Need;
    fn state(value: Option<bool>) -> PollState {
        match value {
            Some(true) => PollState::Met,
            Some(false) => PollState::Missing,
            None => PollState::Unknown,
        }
    }
    /// Both facts hold, one is known not to, or the session cannot tell.
    fn both(first: Option<bool>, second: Option<bool>) -> PollState {
        match (first, second) {
            (Some(false), _) | (_, Some(false)) => PollState::Missing,
            (Some(true), Some(true)) => PollState::Met,
            _ => PollState::Unknown,
        }
    }
    match requirement {
        Need::Always => PollState::Met,
        Need::ActiveObject => state(Some(live.active_name.is_some())),
        Need::EditableObject => match (live.active_name.is_some(), live.active_mode.as_deref()) {
            (false, _) => PollState::Missing,
            (true, Some("OBJECT" | "POSE")) => PollState::Met,
            (true, Some(_)) => PollState::Missing,
            (true, None) => PollState::Unknown,
        },
        Need::ObjectMode if live.can_switch_mode => PollState::Met,
        Need::ObjectMode => state(live.mode_is("OBJECT")),
        Need::ActiveMesh => state(live.active_is("MESH")),
        Need::EditMesh => both(live.active_is("MESH"), live.mode_is("EDIT")),
        Need::ActiveUvMesh => both(live.active_is("MESH"), live.uv_layers),
        Need::ActiveRigidBody => state(live.rigid_body),
        Need::ActiveGreasePencil => state(live.active_is("GREASEPENCIL")),
        Need::ActiveArmature => state(live.active_is("ARMATURE")),
        Need::EditOrPoseArmature => match (live.active_is("ARMATURE"), live.active_mode.as_deref())
        {
            (Some(false), _) => PollState::Missing,
            (Some(true), Some("EDIT" | "POSE")) => PollState::Met,
            (Some(true), Some(_)) => PollState::Missing,
            _ => PollState::Unknown,
        },
        Need::PoseArmature => state(live.pose_mode()),
        Need::PoseSelectionSet => match (
            live.pose_mode(),
            live.selection_sets,
            live.active_selection_set,
        ) {
            (Some(false), _, _) => PollState::Missing,
            (_, Some(count), Some(index)) => state(Some(index >= 0 && (index as usize) < count)),
            _ => PollState::Unknown,
        },
        Need::ActiveConstraint => state(live.constraint),
        Need::ActiveLight => state(live.active_is("LIGHT")),
        // A world is necessary but not sufficient: the poll also needs a Volume link in the
        // world's output node, which this probe does not read, so a world only rules the
        // failure out.
        Need::ActiveWorld => match live.world {
            Some(false) => PollState::Missing,
            _ => PollState::Unknown,
        },
        Need::EditableScene => state(live.editable_scene),
        Need::Selection => state(live.selected.map(|count| count > 0)),
        Need::Sequencer => state(live.sequence_editor),
        Need::SequencerStrip => both(live.sequence_editor, live.active_strip),
        Need::FreestyleLineSet => state(live.freestyle_lineset),
        // Screen-context pointers: a headless session has no screen to set them, and only a
        // caller's context override can, so the live session cannot say.
        Need::AnimatedId
        | Need::ActiveNlaStrip
        | Need::ActiveAsset
        | Need::AssetBrowser
        | Need::ActionInContext
        | Need::PoseAsset
        | Need::PreviousPoseAction => PollState::Unknown,
    }
}

/// Why the operator's poll() would fail in this session now, or None when it passes.
fn live_poll_error(
    engine: &NativeEngine,
    id: &str,
    requirement: ContextRequirement,
) -> Option<String> {
    if requirement == ContextRequirement::Always {
        return None;
    }
    let live = LiveContext::read(engine);
    match evaluate(requirement, &live) {
        PollState::Met => None,
        PollState::Missing => Some(format!(
            "Operator '{id}' poll() needs {}; {}",
            requirement.needs(),
            live.summary()
        )),
        // "The session cannot tell" is not "the poll passes": a requirement only a screen
        // pointer satisfies names the context override a caller passes, and one the session
        // could not read is named as unverified.
        PollState::Unknown => Some(match requirement.override_needs() {
            Some(override_needs) => format!(
                "Operator '{id}' poll() needs {}; a headless session has no such context, so pass it as a context override: {override_needs}",
                requirement.needs(),
            ),
            None => format!(
                "Operator '{id}' poll() needs {}; this session could not verify it, so the poll may fail ({})",
                requirement.needs(),
                live.summary()
            ),
        }),
    }
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("schema.search", handle_search);
    reg.register("schema.describe", handle_describe);
}

#[cfg(test)]
mod tests {
    use super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;

    fn ids(result: &Value) -> Vec<&str> {
        result["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["id"].as_str().unwrap())
            .collect()
    }

    fn native_operator(requirement: ContextRequirement) -> &'static str {
        OPERATOR_CONTEXT_REQUIREMENTS
            .iter()
            .find(|(_, req)| *req == requirement)
            .map(|(id, _)| *id)
            .unwrap_or_else(|| panic!("no operator needs {requirement:?}"))
    }

    #[test]
    fn search_ranks_and_filters() {
        let mut h = Harness::empty();
        let found = h.ok("schema.search", json!({"query": "subdivision"}));
        assert_eq!(found["query"], "subdivision");
        assert_eq!(found["category"], "all");
        assert_eq!(found["blender_version"], "5.3.0");
        assert!(found["total_matches"].as_u64().unwrap() >= ids(&found).len() as u64);
        assert!(ids(&found).contains(&"SubsurfModifier"), "{found:#}");
        assert_eq!(ids(&found).len(), 20, "the default limit");
        let cache = h.state.oracle_cache.clone().expect("index facts");
        assert_eq!(cache["built"], true);
        assert!(cache["structs"].as_u64().unwrap() > 1000);

        let modifiers = h.ok(
            "schema.search",
            json!({"query": "subdivision", "category": "modifier", "limit": 3}),
        );
        assert!(!ids(&modifiers).is_empty() && ids(&modifiers).len() <= 3);
        for item in modifiers["items"].as_array().unwrap() {
            assert_eq!(item["kind"], "modifier");
        }

        let exact = h.ok(
            "schema.search",
            json!({"query": "ShaderNodeBsdfPrincipled"}),
        );
        assert_eq!(ids(&exact)[0], "ShaderNodeBsdfPrincipled");
        assert_eq!(exact["items"][0]["kind"], "shader_node");
        assert!(exact["items"][0]["sockets_preview"]["inputs"].is_array());

        let all = h.ok(
            "schema.search",
            json!({"query": "select", "category": "operator", "limit": 100}),
        );
        let headless = h.ok(
            "schema.search",
            json!({"query": "select", "category": "operator", "limit": 100, "headless_only": true}),
        );
        assert!(headless["total_matches"].as_u64() < all["total_matches"].as_u64());
        for item in headless["items"].as_array().unwrap() {
            assert_eq!(item["headless_safe"], true, "{item}");
        }
        assert_eq!(
            h.ok("schema.search", json!({"query": "zzqqxx"}))["total_matches"],
            0
        );
    }

    #[test]
    fn the_search_limit_is_read_as_it_is_admitted() {
        let mut h = Harness::empty();
        let found = h.ok("schema.search", json!({"query": "select", "limit": 3.0}));
        assert_eq!(ids(&found).len(), 3);
        let error = h.err("schema.search", json!({"query": "select", "limit": 2.5}));
        assert_eq!(error.code, ErrorCode::ValidationError);
    }
    #[test]
    fn search_refuses_what_it_cannot_read() {
        let mut h = Harness::empty();
        for params in [
            json!({"query": "  ...  "}),
            json!({"query": "cube", "category": "widget"}),
            json!({"query": "cube", "limit": 0}),
            json!({}),
        ] {
            let error = h.err("schema.search", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
    }

    #[test]
    fn describe_returns_structs_nodes_and_modifiers() {
        let mut h = Harness::empty();
        let object = h.ok("schema.describe", json!({"id": "Object"}));
        assert_eq!(object["kind"], "struct");
        assert_eq!(object["id"], "Object");
        assert_eq!(object["base"], "ID");
        let properties = object["properties"].as_array().unwrap();
        assert!(properties.iter().any(|p| p["name"] == "location"));
        assert!(!object["functions"].as_array().unwrap().is_empty());

        let mesh = h.ok("schema.describe", json!({"id": "mesh", "kind": "struct"}));
        assert_eq!(mesh["id"], "Mesh", "an id resolves without its case");
        assert!(!mesh["properties"].as_array().unwrap().is_empty());

        let node = h.ok("schema.describe", json!({"id": "ShaderNodeBsdfPrincipled"}));
        assert_eq!(node["kind"], "shader_node");
        assert!(
            node["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["name"] == "Base Color")
        );

        let modifier = h.ok("schema.describe", json!({"id": "SubsurfModifier"}));
        assert_eq!(modifier["kind"], "modifier");
        let as_struct = h.ok(
            "schema.describe",
            json!({"id": "SubsurfModifier", "kind": "struct"}),
        );
        assert_eq!(as_struct["kind"], "struct");
        assert!(!h.state.dirty);
    }

    #[test]
    fn describe_reports_unknown_ids_with_suggestions() {
        let mut h = Harness::empty();
        let unknown = h.err("schema.describe", json!({"id": "SubsurfModifer"}));
        assert_eq!(unknown.code, ErrorCode::NotFound);
        let details = unknown.details.unwrap();
        assert!(
            details["suggestions"]
                .as_array()
                .unwrap()
                .contains(&json!("SubsurfModifier")),
            "{details}"
        );
        let wrong_kind = h.err(
            "schema.describe",
            json!({"id": "SubsurfModifier", "kind": "operator"}),
        );
        assert_eq!(wrong_kind.code, ErrorCode::NotFound);
        assert_eq!(wrong_kind.details.unwrap()["detected_kind"], "modifier");
        for params in [json!({"id": "Object", "kind": "widget"}), json!({"id": ""})] {
            let error = h.err("schema.describe", params);
            assert_eq!(error.code, ErrorCode::ValidationError);
        }
    }

    #[test]
    fn a_native_operators_poll_follows_the_scene() {
        let always = native_operator(ContextRequirement::Always);
        let needs_object = native_operator(ContextRequirement::ActiveObject);
        let needs_override = native_operator(ContextRequirement::ActiveAsset);

        let mut empty = Harness::empty();
        let plain = empty.ok("schema.describe", json!({"id": always, "kind": "operator"}));
        assert_eq!(plain["poll_error"], Value::Null);
        assert!(plain["dispatch"].is_string());
        let missing = empty.ok(
            "schema.describe",
            json!({"id": needs_object, "kind": "operator"}),
        );
        let reason = missing["poll_error"].as_str().expect("a poll error");
        assert!(reason.contains("needs an active object"), "{reason}");
        assert!(
            reason.contains("the session has no active object"),
            "{reason}"
        );
        let screen = empty.ok(
            "schema.describe",
            json!({"id": needs_override, "kind": "operator"}),
        );
        assert!(
            screen["poll_error"]
                .as_str()
                .unwrap()
                .contains("context override"),
            "{screen:#}"
        );

        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine.select(&[cube], Some(cube)).unwrap();
        let met = h.ok(
            "schema.describe",
            json!({"id": needs_object, "kind": "operator"}),
        );
        assert_eq!(met["poll_error"], Value::Null, "{met:#}");
        // Read on every call: the same describe answers for the scene as it is now.
        h.engine.select(&[], None).unwrap();
        let again = h.ok(
            "schema.describe",
            json!({"id": needs_object, "kind": "operator"}),
        );
        assert!(again["poll_error"].is_string());
    }

    #[test]
    fn the_live_context_reads_the_active_object() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        let light = h.engine.find(Kind::Object, "Light").unwrap();
        h.engine.select(&[cube, light], Some(cube)).unwrap();
        let live = LiveContext::read(&h.engine);
        assert_eq!(live.active_name.as_deref(), Some("Cube"));
        assert_eq!(live.active_type.as_deref(), Some("MESH"));
        assert_eq!(live.active_mode.as_deref(), Some("OBJECT"));
        assert_eq!(live.selected, Some(2));
        assert_eq!(
            live.summary(),
            "the active object 'Cube' is a MESH in OBJECT mode, 2 object(s) selected"
        );
        use ContextRequirement as Need;
        assert_eq!(evaluate(Need::ActiveMesh, &live), PollState::Met);
        assert_eq!(evaluate(Need::ObjectMode, &live), PollState::Met);
        assert_eq!(evaluate(Need::EditableObject, &live), PollState::Met);
        assert_eq!(evaluate(Need::Selection, &live), PollState::Met);
        assert_eq!(evaluate(Need::ActiveLight, &live), PollState::Missing);
        assert_eq!(evaluate(Need::EditMesh, &live), PollState::Missing);
        assert_eq!(evaluate(Need::PoseArmature, &live), PollState::Missing);
        assert_eq!(evaluate(Need::ActiveAsset, &live), PollState::Unknown);
        assert_eq!(evaluate(Need::ActiveRigidBody, &live), PollState::Missing);
        assert_eq!(evaluate(Need::ActiveConstraint, &live), PollState::Missing);
        assert_eq!(evaluate(Need::Sequencer, &live), PollState::Missing);
        assert_eq!(evaluate(Need::SequencerStrip, &live), PollState::Missing);
        assert_eq!(evaluate(Need::EditableScene, &live), PollState::Met);
        assert_eq!(evaluate(Need::FreestyleLineSet, &live), PollState::Missing);
        assert_eq!(evaluate(Need::ActiveUvMesh, &live), PollState::Met);

        h.engine.select(&[], Some(light)).unwrap();
        let live = LiveContext::read(&h.engine);
        assert_eq!(evaluate(Need::ActiveLight, &live), PollState::Met);
        assert_eq!(evaluate(Need::ActiveMesh, &live), PollState::Missing);
    }

    /// `bytes` with the integer `value` written over `field` of `record`, `width` bytes wide.
    fn poke(
        bytes: &mut [u8],
        file: &ba_data_abi::blend::Blend<'_>,
        record: ba_data_abi::blend::Value<'_>,
        field: &str,
        value: u64,
        width: usize,
    ) {
        let at = file.block(record.old()).expect("the record's block").start
            + record.field(field).expect("the field").offset();
        bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }

    #[test]
    fn uv_layers_are_read_from_the_active_mesh() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine.select(&[cube], Some(cube)).unwrap();
        assert_eq!(LiveContext::read(&h.engine).uv_layers, Some(true));
        let unwrapped = h.ok(
            "schema.describe",
            json!({"id": "uv.export_layout", "kind": "operator"}),
        );
        assert_eq!(unwrapped["poll_error"], Value::Null, "{unwrapped:#}");

        let mesh = h.engine.create(Kind::Mesh, "Bare").unwrap();
        let bare = h.engine.create_object("Bare", Some(mesh)).unwrap();
        h.engine.select(&[bare], Some(bare)).unwrap();
        let live = LiveContext::read(&h.engine);
        assert_eq!(live.uv_layers, Some(false));
        assert_eq!(
            evaluate(ContextRequirement::ActiveUvMesh, &live),
            PollState::Missing
        );
        let missing = h.ok(
            "schema.describe",
            json!({"id": "uv.export_layout", "kind": "operator"}),
        );
        let reason = missing["poll_error"].as_str().expect("a poll error");
        assert!(
            reason.contains("needs an active mesh object with a UV layer"),
            "{reason}"
        );
        assert!(!reason.contains("could not verify"), "{reason}");

        // An object without mesh data has no UV layers to ask about.
        let light = h.engine.find(Kind::Object, "Light").unwrap();
        h.engine.select(&[], Some(light)).unwrap();
        assert_eq!(LiveContext::read(&h.engine).uv_layers, None);
    }

    #[test]
    fn the_active_constraint_is_the_flagged_one() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine.select(&[cube], Some(cube)).unwrap();
        assert_eq!(LiveContext::read(&h.engine).constraint, Some(false));
        h.engine
            .create_constraint(cube, "COPY_LOCATION", "Follow")
            .unwrap();
        h.engine
            .create_constraint(cube, "COPY_ROTATION", "Turn")
            .unwrap();
        let live = LiveContext::read(&h.engine);
        assert_eq!(
            live.constraint,
            Some(false),
            "none of them is the active one"
        );
        assert_eq!(
            evaluate(ContextRequirement::ActiveConstraint, &live),
            PollState::Missing
        );

        // The second constraint as Blender marks the one its panel shows.
        let mut bytes = h.engine.document().as_bytes().to_vec();
        let document = h.engine.document();
        let object = h.engine.value(cube).unwrap();
        let second = object.list("constraints").nth(1).expect("two constraints");
        poke(
            &mut bytes,
            document,
            second,
            "flag",
            CONSTRAINT_ACTIVE as u64,
            2,
        );
        let marked = NativeEngine::from_bytes(&bytes).unwrap();
        let live = LiveContext::read(&marked);
        assert_eq!(live.active_name.as_deref(), Some("Cube"));
        assert_eq!(live.constraint, Some(true));
        assert_eq!(
            evaluate(ContextRequirement::ActiveConstraint, &live),
            PollState::Met
        );
    }

    #[test]
    fn a_linked_active_object_is_read_by_its_handle() {
        // A library whose "Cube" is a light, linked into a scene whose own Cube is a mesh.
        let mut library = Harness::empty();
        let lamp = library.engine.create(Kind::Light, "Lamp").unwrap();
        library.engine.create_object("Cube", Some(lamp)).unwrap();
        let master = library.path("lib.blend");
        library.ok("session.save", json!({"path": master}));

        let mut h = Harness::factory();
        h.engine
            .library_json(
                "load",
                &json!({"path": master, "link": true, "datablocks": {"objects": ["Cube"]}})
                    .to_string(),
            )
            .expect("link the light");
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine.select(&[cube], Some(cube)).unwrap();

        // Swap which of the two is the library's: the active mesh becomes the linked one,
        // in edit mode, and the light of the same name the local one.
        let document = h.engine.document();
        let mut bytes = document.as_bytes().to_vec();
        let address = document.ids("LI").next().expect("the library").old();
        let mut swapped = 0;
        for object in document
            .ids("OB")
            .filter(|object| object.id_name() == "Cube")
        {
            if object.ptr("id.lib") == 0 {
                poke(&mut bytes, document, object, "id.lib", address, 8);
                poke(&mut bytes, document, object, "mode", 1, 4);
            } else {
                poke(&mut bytes, document, object, "id.lib", 0, 8);
            }
            swapped += 1;
        }
        assert_eq!(swapped, 2);
        let engine = NativeEngine::from_bytes(&bytes).unwrap();
        let by_name = engine.find(Kind::Object, "Cube").unwrap();
        assert_eq!(
            engine.get_json(by_name, "type").unwrap(),
            "LIGHT",
            "the name finds the local one"
        );

        let live = LiveContext::read(&engine);
        assert_eq!(live.active_name.as_deref(), Some("Cube"));
        assert_eq!(live.active_type.as_deref(), Some("MESH"));
        assert_eq!(live.active_mode.as_deref(), Some("EDIT"));
        assert!(!live.can_switch_mode, "a linked object stays in its mode");
        assert_eq!(
            evaluate(ContextRequirement::ObjectMode, &live),
            PollState::Missing
        );
        assert_eq!(
            evaluate(ContextRequirement::ActiveMesh, &live),
            PollState::Met
        );
    }

    #[test]
    fn every_object_mode_has_its_rna_name() {
        for (mode, name) in [
            (0, "OBJECT"),
            (1, "EDIT"),
            (1 << 6, "POSE"),
            (1 << 7, "EDIT_GPENCIL"),
            (1 << 9, "SCULPT_GREASE_PENCIL"),
            (1 << 12, "SCULPT_CURVES"),
        ] {
            assert_eq!(mode_name(mode), Some(name));
        }
        assert_eq!(mode_name(3), None);
        assert_eq!(mode_name(1 << 13), None);
    }
    #[test]
    fn requirements_read_what_the_session_knows() {
        use ContextRequirement as Need;
        let unknown = LiveContext::default();
        assert_eq!(evaluate(Need::Always, &unknown), PollState::Met);
        assert_eq!(evaluate(Need::ActiveObject, &unknown), PollState::Missing);
        assert_eq!(evaluate(Need::ActiveMesh, &unknown), PollState::Unknown);
        assert_eq!(evaluate(Need::Sequencer, &unknown), PollState::Unknown);
        assert_eq!(evaluate(Need::ActiveWorld, &unknown), PollState::Unknown);

        let editing = LiveContext {
            active_name: Some("Rig".into()),
            active_type: Some("ARMATURE".into()),
            active_mode: Some("EDIT".into()),
            can_switch_mode: true,
            world: Some(false),
            sequence_editor: Some(true),
            active_strip: Some(false),
            selection_sets: Some(2),
            active_selection_set: Some(1),
            ..LiveContext::default()
        };
        assert_eq!(evaluate(Need::ObjectMode, &editing), PollState::Met);
        assert_eq!(evaluate(Need::EditableObject, &editing), PollState::Missing);
        assert_eq!(evaluate(Need::EditOrPoseArmature, &editing), PollState::Met);
        assert_eq!(evaluate(Need::PoseArmature, &editing), PollState::Missing);
        assert_eq!(
            evaluate(Need::PoseSelectionSet, &editing),
            PollState::Missing
        );
        assert_eq!(evaluate(Need::ActiveWorld, &editing), PollState::Missing);
        assert_eq!(evaluate(Need::Sequencer, &editing), PollState::Met);
        assert_eq!(evaluate(Need::SequencerStrip, &editing), PollState::Missing);
        assert!(switchable("SCULPT") && !switchable("OBJECT") && !switchable("POSE"));
    }
}
