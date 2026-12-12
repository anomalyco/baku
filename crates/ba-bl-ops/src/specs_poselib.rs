//! The Pose Library add-on's operators (scripts/addons_core/pose_library/operators.py):
//! asset.assign_action, poselib.copy_as_asset, poselib.paste_asset,
//! poselib.pose_asset_select_bones and poselib.restore_previous_action.
//!
//! Read from the live RNA of stock Blender 5.3.0 with the add-on enabled: labels and
//! descriptions are its bl_label/bl_description, options its bl_options, and the two properties
//! are POSELIB_OT_pose_asset_select_bones' BoolProperty annotations (the other four declare
//! none). Their bodies are in js/addon_poselib.js.

use crate::{OpSpec, PropDefault, PropKind, PropSpec};

pub static SPECS: &[OpSpec] = &[
    OpSpec {
        id: "asset.assign_action",
        label: "Assign Action",
        description: "Set this pose Action as active Action on the active Object",
        options: &["REGISTER", "UNDO"],
        props: &[],
    },
    OpSpec {
        id: "poselib.copy_as_asset",
        label: "Copy Pose as Asset",
        description: "Create a new pose asset on the clipboard, to be pasted into an Asset Browser",
        options: &["REGISTER"],
        props: &[],
    },
    OpSpec {
        id: "poselib.paste_asset",
        label: "Paste as New Asset",
        description: "Paste the Asset that was previously copied using Copy As Asset",
        options: &["REGISTER", "UNDO"],
        props: &[],
    },
    OpSpec {
        id: "poselib.pose_asset_select_bones",
        label: "Select Bones",
        description: "Select those bones that are used in this pose",
        options: &["REGISTER", "UNDO"],
        props: &[
            PropSpec {
                name: "select",
                label: "Select",
                description: "",
                kind: PropKind::Bool,
                subtype: "NONE",
                array_length: 0,
                is_enum_flag: false,
                default: PropDefault::Bool(true),
                min: None,
                max: None,
                soft_min: None,
                soft_max: None,
                items: &[],
                is_hidden: false,
                is_required: false,
                options: &[],
            },
            PropSpec {
                name: "flipped",
                label: "Flipped",
                description: "",
                kind: PropKind::Bool,
                subtype: "NONE",
                array_length: 0,
                is_enum_flag: false,
                default: PropDefault::Bool(false),
                min: None,
                max: None,
                soft_min: None,
                soft_max: None,
                items: &[],
                is_hidden: false,
                is_required: false,
                options: &[],
            },
        ],
    },
    OpSpec {
        id: "poselib.restore_previous_action",
        label: "Restore Previous Action",
        description: "Switch back to the previous Action, after creating a pose asset",
        options: &["REGISTER", "UNDO"],
        props: &[],
    },
];
