//! A temporary Blender 5.3 compositor. Never edit the user's tree, even if it is shared.
use crate::handlers::asset::{
    Handles,
    rna::{Arg, R},
};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;

const GROUP: &str = "compositing_node_group";

pub(super) struct Bloom {
    _handles: Handles,
    scene: R,
    render: R,
    previous: Option<R>,
    enabled: bool,
    groups: R,
    tree: R,
}

impl Bloom {
    // Both render commands admit the same closed boolean/object schema before dispatch.
    pub(super) fn apply(params: &Value) -> Result<Option<Self>, CommandError> {
        match params.get("bloom") {
            None | Some(Value::Bool(false)) => Ok(None),
            Some(options) => Self::install(options).map(Some).map_err(|error| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Compositor bloom: {error}"),
                )
                .with_hint("Use bloom:false to render with the scene's own compositor.")
            }),
        }
    }

    fn install(options: &Value) -> Result<Self, String> {
        let handles = Handles::acquire()?;
        let scene = R::context()?.ptr("scene")?;
        let render = scene.ptr("render")?;
        let groups = R::data()?.ptr("node_groups")?;
        // Own the tree from creation, including every partial setup failure.
        let guard = Self {
            _handles: handles,
            scene,
            render,
            previous: scene.opt(GROUP)?,
            enabled: render.boolean("use_compositing")?,
            groups,
            tree: groups.make(
                "new",
                &[Arg::Str("Baku Bloom"), Arg::Str("CompositorNodeTree")],
            )?,
        };
        configure(guard.tree, options)?;
        scene.set_ptr(GROUP, Some(guard.tree))?;
        // Scene.use_nodes is a compatibility no-op in 5.3. This is the actual render switch.
        if !guard.enabled {
            render.set_bool("use_compositing", true)?;
        }
        Ok(guard)
    }
}

impl Drop for Bloom {
    fn drop(&mut self) {
        let _ = self.scene.set_ptr(GROUP, self.previous);
        if !self.enabled {
            let _ = self.render.set_bool("use_compositing", false);
        }
        let _ = self
            .groups
            .exec("remove", &[Arg::Ptr(self.tree), Arg::Bool(true)]);
    }
}

fn socket(sockets: R, name: &str) -> Result<R, String> {
    sockets
        .named(name)?
        .ok_or_else(|| format!("missing {name} socket"))
}

fn configure(tree: R, options: &Value) -> Result<(), String> {
    tree.ptr("interface")?.make(
        "new_socket",
        &[
            Arg::Str("Image"),
            Arg::Skip,
            Arg::Str("OUTPUT"),
            Arg::Str("NodeSocketColor"),
        ],
    )?;
    let nodes = tree.ptr("nodes")?;
    let layers = nodes.make("new", &[Arg::Str("CompositorNodeRLayers")])?;
    let glare = nodes.make("new", &[Arg::Str("CompositorNodeGlare")])?;
    let output = nodes.make("new", &[Arg::Str("NodeGroupOutput")])?;
    // 5.3 has menu sockets, not glare_type/quality properties. Size is a fraction:
    // map the four 6..9 steps to 25..100%, with 7 at Blender's default 50%.
    let kind = match options["glare_type"].as_str() {
        Some("FOG_GLOW") => "Fog Glow",
        _ => "Bloom",
    };
    let quality = match options["quality"].as_str() {
        Some("LOW") => "Low",
        Some("MEDIUM") => "Medium",
        _ => "High",
    };
    for (name, value) in [
        ("Type", Arg::Str(kind)),
        ("Quality", Arg::Str(quality)),
        (
            "Threshold",
            Arg::Num(options["threshold"].as_f64().unwrap_or(1.0)),
        ),
        (
            "Strength",
            Arg::Num(options["strength"].as_f64().unwrap_or(0.35)),
        ),
        (
            "Size",
            Arg::Num((options["size"].as_f64().unwrap_or(7.0) - 5.0) / 4.0),
        ),
    ] {
        socket(glare.ptr("inputs")?, name)?.write("default_value", value)?;
    }
    for (from, to) in [(layers, glare), (glare, output)] {
        tree.ptr("links")?.exec(
            "new",
            &[
                Arg::Ptr(socket(to.ptr("inputs")?, "Image")?),
                Arg::Ptr(socket(from.ptr("outputs")?, "Image")?),
            ],
        )?;
    }
    Ok(())
}
