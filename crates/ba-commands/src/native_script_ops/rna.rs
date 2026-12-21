//! `D` and `C`: the document as the program sees it. Each host function below is one step on the
//! engine (read a property, follow a pointer, list a collection, write a value); the JavaScript
//! in `bpy.js` builds bpy's objects over them. A write is checked by the engine and fails with
//! the code a program branches on (`RNA_LINKED`, `RNA_DRIVEN`, `RNA_RANGE`, `RNA_VALUE`,
//! `RNA_READ_ONLY`, `RNA_REMOVED`) before any byte of the document changes.

use super::scope::{Run, with_run};
use ba_core::dom::{
    BA_ERR_NOT_FOUND, Handle, Kind, RnaRef, RnaValue, ShimError, mesh::MeshGeometry,
};
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{Args, HostCtx, HostError, HostFunction, HostValue, TypedArray, Val};
use serde_json::{Value, json};

type Host = Result<HostValue, HostValue>;
type Rna<T> = Result<T, ShimError>;

/// A failed engine call as the Error the program catches, with the failure's code.
pub(super) fn thrown(error: &ShimError) -> HostValue {
    let message = if error.kind == ba_core::dom::RNA_REMOVED {
        format!(
            "StructRNA has been removed ({}): the data-block was removed or its file replaced",
            error.message
        )
    } else {
        error.message.clone()
    };
    HostValue::Error(Box::new(
        HostError::new(message).with_field("code", error.kind),
    ))
}

pub(super) fn not_serving(name: &str) -> HostValue {
    HostValue::Error(Box::new(HostError::new(format!(
        "{name}: the session is no longer serving this script"
    ))))
}

/// A failed command as the Error the program catches: the command's code, hint and details.
pub(super) fn command_thrown(cmd: &str, error: &CommandError) -> HostValue {
    let mut thrown = HostError::new(format!("{cmd}: {}", error.message))
        .with_field("code", error.code.as_str())
        .with_field("retryable", error.code.is_retryable())
        .with_field("command", cmd);
    if let Some(hint) = &error.fix_hint {
        thrown = thrown.with_field("fix_hint", hint.as_str());
    }
    if let Some(details) = &error.details {
        thrown = thrown.with_field("details", HostValue::from_json(details));
    }
    HostValue::Error(Box::new(thrown))
}

/// A refusal of the run's policy, thrown where the program asked.
pub(super) fn refused(run: &mut Run<'_>, error: CommandError) -> HostValue {
    let mut thrown = HostError::new(error.message.clone()).with_field("code", error.code.as_str());
    if let Some(hint) = &error.fix_hint {
        thrown = thrown.with_field("fix_hint", hint.as_str());
    }
    if let Some(details) = &error.details {
        thrown = thrown.with_field("details", HostValue::from_json(details));
    }
    run.stats.last_error = Some((error.message.clone(), error));
    HostValue::Error(Box::new(thrown))
}

/// Run one engine step for the program.
fn step<T>(name: &str, f: impl FnOnce(&mut Run<'_>) -> Rna<T>) -> Result<T, HostValue> {
    match with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        f(run).map_err(|error| thrown(&error))
    }) {
        Some(result) => result,
        None => Err(not_serving(name)),
    }
}

fn number(args: &[HostValue], index: usize) -> Rna<f64> {
    match args.get(index) {
        Some(HostValue::Number(n)) => Ok(*n),
        _ => Err(ShimError::invalid(format!(
            "expected a number as argument {}",
            index + 1
        ))),
    }
}

fn text(args: &[HostValue], index: usize) -> Rna<String> {
    match args.get(index) {
        Some(HostValue::String(s)) => Ok(s.to_string_lossy().into_owned()),
        _ => Err(ShimError::invalid(format!(
            "expected a string as argument {}",
            index + 1
        ))),
    }
}

fn optional_text(args: &[HostValue], index: usize) -> Option<String> {
    match args.get(index) {
        Some(HostValue::String(s)) => Some(s.to_string_lossy().into_owned()),
        _ => None,
    }
}

/// The reference a wrapper argument stands for: `{__r: n}`.
fn reference_of(run: &Run<'_>, value: Option<&HostValue>) -> Rna<Option<RnaRef>> {
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(None),
        Some(value) => match value.get("__r") {
            Some(HostValue::Number(id)) => run.refs.get(*id).map(Some),
            _ => Err(ShimError::value("expected a data-block")),
        },
    }
}

fn record_of(run: &Run<'_>, value: Option<&HostValue>) -> Rna<Handle> {
    match reference_of(run, value)? {
        Some(RnaRef::Record(handle)) => Ok(handle),
        _ => Err(ShimError::value("expected a data-block")),
    }
}

fn number_json(n: f64) -> Value {
    if n.fract() == 0. && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        json!(n)
    }
}

/// A program value as JSON for the engine. A non-finite number is refused here: it has no JSON
/// and would otherwise reach the document as null.
pub(super) fn to_json(value: &HostValue) -> Rna<Value> {
    Ok(match value {
        HostValue::Undefined | HostValue::Null => Value::Null,
        HostValue::Bool(b) => json!(b),
        HostValue::Number(n) => {
            if !n.is_finite() {
                return Err(ShimError::value("non-finite number"));
            }
            number_json(*n)
        }
        HostValue::String(s) => json!(s.to_string_lossy()),
        HostValue::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| item.as_ref().map_or(Ok(Value::Null), to_json))
                .collect::<Rna<_>>()?,
        ),
        HostValue::Object(fields) => Value::Object(
            fields
                .iter()
                .filter(|(_, value)| !matches!(value, HostValue::Undefined))
                .map(|(key, value)| Ok((key.to_string_lossy().into_owned(), to_json(value)?)))
                .collect::<Rna<_>>()?,
        ),
        HostValue::Bytes(bytes) | HostValue::Buffer(bytes) => {
            Value::Array(bytes.iter().map(|byte| json!(byte)).collect())
        }
        HostValue::TypedArray(array) => Value::Array(
            array
                .values()
                .into_iter()
                .map(|n| {
                    if n.is_finite() {
                        Ok(number_json(n))
                    } else {
                        Err(ShimError::value("non-finite number"))
                    }
                })
                .collect::<Rna<_>>()?,
        ),
        _ => {
            return Err(ShimError::value(
                "expected a number, string, boolean or array",
            ));
        }
    })
}

fn wrap(run: &mut Run<'_>, reference: RnaRef) -> HostValue {
    let collection = !matches!(
        reference,
        RnaRef::Record(_) | RnaRef::Data | RnaRef::Context
    );
    let id = run.refs.intern(reference);
    HostValue::object([
        ("__r", HostValue::Number(id)),
        ("c", HostValue::Bool(collection)),
    ])
}

fn wrap_record(run: &mut Run<'_>, handle: Handle) -> HostValue {
    HostValue::Number(run.refs.intern(RnaRef::Record(handle)))
}

/// The name bpy gives a record's type.
fn type_name(sdna: &str) -> String {
    match sdna {
        "Lamp" => "Light".into(),
        "bArmature" => "Armature".into(),
        "bAction" => "Action".into(),
        "bNodeTree" => "NodeTree".into(),
        "bNode" => "Node".into(),
        "bNodeSocket" => "NodeSocket".into(),
        "bNodeLink" => "NodeLink".into(),
        "bConstraint" => "Constraint".into(),
        "bPoseChannel" => "PoseBone".into(),
        "bDeformGroup" => "VertexGroup".into(),
        other if other.ends_with("ModifierData") => "Modifier".into(),
        other => other.into(),
    }
}

fn typed_name(run: &Run<'_>, reference: &RnaRef) -> String {
    match reference {
        RnaRef::Data => "BlendData".into(),
        RnaRef::Context => "Context".into(),
        RnaRef::Record(handle) => run
            .engine
            .value(*handle)
            .map_or_else(|_| "Struct".into(), |value| type_name(value.ty())),
        RnaRef::Ids(kind) => format!("BlendData{kind:?}s"),
        RnaRef::Children(_, key) => format!("{key} collection"),
        RnaRef::Selected => "selected_objects collection".into(),
    }
}

/// `Type.key: message`, the form bpy's own property errors take.
fn at(run: &Run<'_>, reference: &RnaRef, key: &str, mut error: ShimError) -> ShimError {
    // The engine names the property alone for these: say what was wrong with the write.
    let reason = if error.message == key || error.message.ends_with(&format!(".{key}")) {
        match error.kind {
            ba_core::dom::RNA_RANGE => "the value is outside the property's range".to_owned(),
            ba_core::dom::RNA_READ_ONLY => "the property is read-only".to_owned(),
            ba_core::dom::RNA_VALUE => "the value is not one the property takes".to_owned(),
            _ => error.message,
        }
    } else {
        error.message
    };
    error.message = format!("{}.{key}: {reason}", typed_name(run, reference));
    error
}

fn root(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = RnaRef::root(number(&args, 0)? as i32)?;
        Ok(HostValue::Number(run.refs.intern(reference)))
    })
}

/// What a reference is: `{k: "data" | "context" | "coll" | "rec", t: type, of: kind}`.
fn info(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let (kind, of) = match &reference {
            RnaRef::Data => ("data", String::new()),
            RnaRef::Context => ("context", String::new()),
            RnaRef::Record(handle) => {
                // A stale handle says so here, at the first use.
                run.engine.value(*handle)?;
                ("rec", String::new())
            }
            RnaRef::Ids(kind) => ("coll", format!("{kind:?}")),
            RnaRef::Children(_, key) => ("coll", key.clone()),
            RnaRef::Selected => ("coll", "selected_objects".into()),
        };
        Ok(HostValue::object([
            ("k", HostValue::from(kind)),
            ("t", HostValue::from(typed_name(run, &reference))),
            ("of", HostValue::from(of)),
        ]))
    })
}

/// A property: a value, a pointer (`{__r, c}`), null, or undefined when the type has none.
fn get(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        // The library a linked data-block comes from; null for a local one.
        if key == "library"
            && let RnaRef::Record(handle) = &reference
        {
            // A record a data-block owns comes from where its data-block does.
            let value = run.engine.value(*handle)?;
            let owner = if value.field("id.name").is_some() {
                Some(value)
            } else {
                value.get(handle.owner())
            };
            if let Some(owner) = owner.filter(|owner| owner.field("id.name").is_some()) {
                let address = owner.ptr("id.lib");
                let library = run
                    .engine
                    .items(Kind::Library)
                    .into_iter()
                    .find(|library| address != 0 && library.old() == address);
                return Ok(match library {
                    Some(library) => wrap(run, RnaRef::Record(library)),
                    None => HostValue::Null,
                });
            }
        }
        // A node link's ends, which its record keeps under other names.
        if let RnaRef::Record(handle) = &reference
            && let Some(field) = match key.as_str() {
                "from_node" => Some("fromnode"),
                "to_node" => Some("tonode"),
                "from_socket" => Some("fromsock"),
                "to_socket" => Some("tosock"),
                _ => None,
            }
            && run.engine.value(*handle)?.ty() == "bNodeLink"
        {
            return Ok(match run.engine.ptr(*handle, field)? {
                Some(end) => wrap(run, RnaRef::Record(end)),
                None => HostValue::Null,
            });
        }
        match reference.get(run.engine, &key) {
            Ok(RnaValue::Ref(target)) => Ok(wrap(run, target)),
            Ok(RnaValue::Value(value)) => Ok(HostValue::from_json(&match &reference {
                RnaRef::Record(handle) => animated(run, *handle, &key, value),
                _ => value,
            })),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(match &reference {
                RnaRef::Record(handle) => match described(run.engine, *handle, &key)? {
                    Some(value) => HostValue::from_json(&value),
                    None => HostValue::Undefined,
                },
                _ => HostValue::Undefined,
            }),
            Err(error) => Err(at(run, &reference, &key, error)),
        }
    })
}

/// Whether animation may reach the record: its data-block has animation data, or it is part
/// of a node tree, which holds its own.
fn may_be_animated(run: &Run<'_>, handle: Handle) -> bool {
    let Ok(value) = run.engine.value(handle) else {
        return false;
    };
    if matches!(value.ty(), "bNode" | "bNodeSocket" | "bNodeTree") {
        return true;
    }
    let owner = if value.field("id.name").is_some() {
        Some(value)
    } else {
        value.get(handle.owner())
    };
    owner.is_some_and(|owner| owner.field("adt").is_some() && owner.ptr("adt") != 0)
}

/// A property as the scene's frame has it: where an F-curve or a driver animates an element,
/// its value at the current frame, as Blender's last evaluation left it in the data-block.
/// What the program wrote since the frame last changed is still what it wrote.
fn animated(run: &Run<'_>, handle: Handle, key: &str, authored: Value) -> Value {
    let scalar = |value: &Value| matches!(value, Value::Number(_) | Value::Bool(_));
    let len = match &authored {
        Value::Array(items) if !items.is_empty() && items.iter().all(scalar) => items.len(),
        value if scalar(value) => 1,
        _ => return authored,
    };
    if !may_be_animated(run, handle) || run.held.contains(&(handle, key.to_owned(), -1)) {
        return authored;
    }
    let Ok(Some(sampled)) = run.engine.animated_values(handle, key, len) else {
        return authored;
    };
    // An integer or a flag takes the whole part of the curve's value, as RNA is written.
    let coerce = |authored: &Value, value: f32| match authored {
        Value::Bool(_) => json!(value as i64 != 0),
        Value::Number(n) if n.is_f64() => json!(value),
        _ => json!(value as i64),
    };
    let element = |index: usize, authored: &Value| match sampled.get(index).copied().flatten() {
        Some(value) if !run.held.contains(&(handle, key.to_owned(), index as i32)) => {
            coerce(authored, value)
        }
        _ => authored.clone(),
    };
    match &authored {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(index, item)| element(index, item))
                .collect(),
        ),
        value => element(0, value),
    }
}

/// The program wrote the property: it reads back what it wrote until the frame changes.
fn hold(run: &mut Run<'_>, handle: Handle, key: &str, index: i32) {
    if may_be_animated(run, handle) {
        run.held.insert((handle, key.to_owned(), index));
        run.flushed.remove(&(handle, key.to_owned()));
    }
}

/// Before a key is inserted, the property holds what the scene's frame has for it, so a key
/// inserted after a frame change stores the animated value, as Blender's does. The engine
/// takes this for a write over an F-curve; it is remembered as the host's own.
fn settle(run: &mut Run<'_>, handle: Handle, path: &str) -> Rna<()> {
    if !may_be_animated(run, handle) {
        return Ok(());
    }
    let Ok(authored) = run.engine.get_json(handle, path) else {
        return Ok(());
    };
    let now = animated(run, handle, path, authored.clone());
    if now == authored {
        return Ok(());
    }
    let before = run.engine.animated_writes();
    run.engine.set_json(handle, path, now)?;
    let noted: Vec<Value> = run
        .engine
        .animated_writes()
        .into_iter()
        .filter(|entry| !before.contains(entry))
        .collect();
    run.flushed
        .entry((handle, path.to_owned()))
        .or_default()
        .extend(noted);
    Ok(())
}
/// What a record says of itself that the engine's property table does not carry: a modifier's
/// and a constraint's type, a node's type name, an F-curve's path, a library's file.
fn described(engine: &ba_core::dom::NativeEngine, handle: Handle, key: &str) -> Rna<Option<Value>> {
    Ok(match (engine.kind(handle)?, key) {
        (Kind::Modifier, "type") => Some(json!(engine.modifier_kind(handle)?)),
        (Kind::Constraint, "type") => Some(json!(engine.constraint_kind(handle)?)),
        (Kind::Node, "bl_idname") => Some(json!(engine.value(handle)?.string("idname"))),
        // The object's active slot, which it counts from one.
        (Kind::Object, "active_material_index") => {
            Some(json!((engine.value(handle)?.int("actcol") - 1).max(0)))
        }
        (Kind::Socket, "identifier") => Some(json!(engine.value(handle)?.string("identifier"))),
        (Kind::Library, "filepath") => {
            let library = engine.value(handle)?;
            Some(json!(if library.field("filepath").is_some() {
                library.string("filepath")
            } else {
                library.string("name")
            }))
        }
        (Kind::FCurve, "data_path") => {
            let curve = engine.value(handle)?;
            // The path is a string the curve points at, or (older files) one it holds.
            Some(match curve.data("rna_path") {
                Some(bytes) => {
                    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                    json!(String::from_utf8_lossy(&bytes[..end]))
                }
                None => json!(curve.string("rna_path")),
            })
        }
        _ => None,
    })
}

/// Cycles render settings a scene holds only once they are set: a write to one is a property
/// write, also on a scene that never stored it.
const CYCLES_SETTINGS: &[&str] = &[
    "adaptive_min_samples",
    "adaptive_threshold",
    "ao_bounces",
    "ao_bounces_render",
    "blur_glossy",
    "caustics_reflective",
    "caustics_refractive",
    "diffuse_bounces",
    "film_exposure",
    "film_transparent_glass",
    "film_transparent_roughness",
    "filter_width",
    "glossy_bounces",
    "light_sampling_threshold",
    "max_bounces",
    "min_light_bounces",
    "min_transparent_bounces",
    "pixel_filter_type",
    "preview_samples",
    "sample_clamp_direct",
    "sample_clamp_indirect",
    "samples",
    "seed",
    "time_limit",
    "transmission_bounces",
    "transparent_max_bounces",
    "use_adaptive_sampling",
    "use_animated_seed",
    "use_fast_gi",
    "use_light_tree",
    "volume_bounces",
    "volume_max_steps",
    "volume_step_rate",
];

/// Whether the type has the property, so a write to it is a property write.
fn has(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        if let RnaRef::Record(handle) = &reference
            && run.engine.kind(*handle).ok() == Some(Kind::Scene)
            && key
                .strip_prefix("cycles.")
                .is_some_and(|name| CYCLES_SETTINGS.contains(&name))
        {
            return Ok(HostValue::Bool(true));
        }
        match reference.get(run.engine, &key) {
            Ok(_) => Ok(HostValue::Bool(true)),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(HostValue::Bool(false)),
            Err(error) => Err(at(run, &reference, &key, error)),
        }
    })
}

fn set(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let value = match args.get(2) {
            Some(value) if value.get("__r").is_some() => match reference_of(run, Some(value))? {
                Some(target) => RnaValue::Ref(target),
                None => RnaValue::Value(Value::Null),
            },
            Some(HostValue::Undefined) | None => {
                return Err(at(
                    run,
                    &reference,
                    &key,
                    ShimError::value("cannot assign undefined"),
                ));
            }
            Some(value) => {
                RnaValue::Value(to_json(value).map_err(|error| at(run, &reference, &key, error))?)
            }
        };
        reference
            .set(run.engine, &key, value)
            .map_err(|error| at(run, &reference, &key, error))?;
        run.touched = true;
        if let RnaRef::Record(handle) = &reference {
            hold(run, *handle, &key, -1);
        }
        Ok(HostValue::Undefined)
    })
}

fn len(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        Ok(HostValue::Number(reference.items(run.engine)?.len() as f64))
    })
}

/// The item at an index (negative from the end), or -1.
fn item_at(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let index = number(&args, 1)?;
        let items = reference.items(run.engine)?;
        let index = if index < 0. {
            index + items.len() as f64
        } else {
            index
        };
        if index < 0. || index.fract() != 0. || index >= items.len() as f64 {
            return Ok(HostValue::Number(-1.));
        }
        Ok(wrap_record(run, items[index as usize]))
    })
}

/// The item of a name, or -1.
fn item_named(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let mut found = reference.named(run.engine, &name)?;
        // A modifier keeps its name in the record all modifiers begin with, where the engine's
        // lookup does not read: find it by the name it gives.
        if let RnaRef::Children(_, key) = &reference
            && key == "modifiers"
        {
            found = None;
            for handle in reference.items(run.engine)? {
                if run.engine.get_json(handle, "name")?.as_str() == Some(name.as_str()) {
                    found = Some(handle);
                    break;
                }
            }
        }
        Ok(match found {
            Some(handle) => wrap_record(run, handle),
            None => HostValue::Number(-1.),
        })
    })
}

fn items(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let handles = reference.items(run.engine)?;
        Ok(HostValue::array(
            handles.into_iter().map(|handle| wrap_record(run, handle)),
        ))
    })
}

/// The node of a tree that owns a socket, and whether the socket is one of its outputs.
fn socket_node(run: &Run<'_>, tree: Handle, socket: Handle) -> Rna<(Handle, bool)> {
    for node in run.engine.nodes(tree)? {
        if run.engine.outputs(node)?.contains(&socket) {
            return Ok((node, true));
        }
        if run.engine.inputs(node)?.contains(&socket) {
            return Ok((node, false));
        }
    }
    Err(ShimError::value("the socket is not in this node tree"))
}

/// `collection.new(...)`: a data-block, or a record under its owner.
fn create(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        run.touched = true;
        let made = match &reference {
            RnaRef::Ids(Kind::Object) => {
                // The object's data or null, said: an argument that is not there is not null.
                if matches!(args.get(2), None | Some(HostValue::Undefined)) {
                    return Err(ShimError::value(
                        "D.objects.new(name, object_data): object_data is a data-block or null",
                    ));
                }
                let data = match reference_of(run, args.get(2))? {
                    Some(RnaRef::Record(handle)) => Some(handle),
                    Some(_) => return Err(ShimError::value("expected object data or null")),
                    None => None,
                };
                // bpy's objects.new makes an object in no collection: the program links it
                // where it belongs.
                let name = text(&args, 1)?;
                run.engine.transaction(|engine| {
                    let object = engine.create_object(&name, data)?;
                    let scene = engine.active_scene()?;
                    if let Some(master) = engine.ptr(scene, "master_collection")? {
                        engine.unlink_object(master, object)?;
                    }
                    Ok(object)
                })?
            }
            RnaRef::Ids(Kind::Text) => run.engine.create_text(&text(&args, 1)?, "")?,
            RnaRef::Ids(Kind::Library) => {
                return Err(ShimError::unsupported(
                    "libraries are made by D.libraries.load(path, {...})",
                ));
            }
            RnaRef::Ids(Kind::Light) => {
                // A light of a type that is none leaves no light behind.
                let name = text(&args, 1)?;
                let Some(kind) = optional_text(&args, 2) else {
                    return Err(ShimError::value(
                        "D.lights.new(name, type): type is POINT, SUN, SPOT or AREA",
                    ));
                };
                run.engine.transaction(|engine| {
                    let light = engine.create(Kind::Light, &name)?;
                    engine.set_json(light, "type", json!(kind))?;
                    Ok(light)
                })?
            }
            RnaRef::Ids(Kind::ShaderNodeTree) => {
                if !matches!(
                    args.get(2),
                    None | Some(HostValue::Undefined | HostValue::String(_))
                ) {
                    return Err(ShimError::value(
                        "D.node_groups.new(name, type): type is the name of a node tree type",
                    ));
                }
                match optional_text(&args, 2).as_deref() {
                    None | Some("ShaderNodeTree") => {}
                    Some(
                        other @ ("GeometryNodeTree" | "CompositorNodeTree" | "TextureNodeTree"),
                    ) => {
                        return Err(ShimError::unsupported(format!(
                            "node_groups.new: this engine makes ShaderNodeTree groups, not {other}"
                        )));
                    }
                    Some(other) => {
                        return Err(ShimError::value(format!(
                            "'{other}' is not a node tree type"
                        )));
                    }
                }
                run.engine.create(Kind::ShaderNodeTree, &text(&args, 1)?)?
            }
            RnaRef::Ids(Kind::Image) => {
                // An image of the size asked for, black and opaque, or none at all.
                let name = text(&args, 1)?;
                if args
                    .iter()
                    .skip(4)
                    .any(|arg| !matches!(arg, HostValue::Undefined))
                {
                    return Err(ShimError::unsupported(
                        "D.images.new(name, width, height): this engine takes no further options",
                    ));
                }
                let side = |index: usize, what: &str| -> Rna<u32> {
                    match args.get(index) {
                        Some(HostValue::Number(n)) if n.is_finite() && n.fract() == 0. => {
                            if (1. ..=f64::from(u32::MAX)).contains(n) {
                                Ok(*n as u32)
                            } else {
                                Err(ShimError::range(format!(
                                    "{what} is not a size an image has"
                                )))
                            }
                        }
                        _ => Err(ShimError::value(format!("{what} expects a whole number"))),
                    }
                };
                let (width, height) = (side(2, "width")?, side(3, "height")?);
                // No bound but what can be counted and allocated.
                let no_room = || {
                    ShimError::range(format!("a {width} x {height} image does not fit in memory"))
                };
                let floats = usize::try_from(u64::from(width) * u64::from(height))
                    .ok()
                    .and_then(|texels| texels.checked_mul(4))
                    .ok_or_else(no_room)?;
                let mut rgba: Vec<f32> = Vec::new();
                rgba.try_reserve_exact(floats).map_err(|_| no_room())?;
                rgba.resize(floats, 0.);
                for texel in rgba.as_chunks_mut::<4>().0 {
                    texel[3] = 1.;
                }
                let pixels = ba_core::dom::media::ImagePixels::new(width, height, rgba)?;
                run.engine.transaction(|engine| {
                    let image = engine.create(Kind::Image, &name)?;
                    engine.set_image_pixels(image, &pixels)?;
                    Ok(image)
                })?
            }
            RnaRef::Ids(kind) => run.engine.create(*kind, &text(&args, 1)?)?,
            RnaRef::Children(owner, key) => match key.as_str() {
                "modifiers" => {
                    run.engine
                        .create_modifier(*owner, &text(&args, 2)?, &text(&args, 1)?)?
                }
                "constraints" => {
                    let kind = text(&args, 1)?;
                    let name = optional_text(&args, 2).unwrap_or_else(|| kind.clone());
                    run.engine.create_constraint(*owner, &kind, &name)?
                }
                "nodes" => {
                    let idname = text(&args, 1)?;
                    let name = optional_text(&args, 2).unwrap_or_else(|| idname.clone());
                    run.engine.create_node(*owner, &idname, &name)?
                }
                "links" => {
                    let a = record_of(run, args.get(1))?;
                    let b = record_of(run, args.get(2))?;
                    let (a_node, a_out) = socket_node(run, *owner, a)?;
                    let (b_node, b_out) = socket_node(run, *owner, b)?;
                    // bpy takes the two sockets in either order.
                    let (from, to) = match (a_out, b_out) {
                        (true, false) => ((a_node, a), (b_node, b)),
                        (false, true) => ((b_node, b), (a_node, a)),
                        _ => {
                            return Err(ShimError::value(
                                "a link joins one output socket to one input socket",
                            ));
                        }
                    };
                    run.engine.create_link(*owner, from.0, from.1, to.0, to.1)?
                }
                other => {
                    return Err(ShimError::unsupported(format!(
                        "{other}.new() is not available on this engine"
                    )));
                }
            },
            _ => return Err(ShimError::invalid("expected a collection")),
        };
        Ok(wrap_record(run, made))
    })
}

fn remove(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        match &reference {
            RnaRef::Ids(kind) => {
                if run.engine.kind(item)? != *kind {
                    return Err(ShimError::value(format!(
                        "expected a data-block of this collection ({kind:?})"
                    )));
                }
                // An object goes with its users unlinked, as `do_unlink` has it by default.
                if *kind == Kind::Object {
                    run.engine.remove_object_unlinking(item)?;
                } else {
                    run.engine.remove(item)?
                }
            }
            RnaRef::Children(owner, key) => match key.as_str() {
                "modifiers" => run.engine.remove_modifier(*owner, item)?,
                "constraints" => run.engine.remove_constraint(*owner, item)?,
                "nodes" => run.engine.remove_node(*owner, item)?,
                "links" => run.engine.remove_link(*owner, item)?,
                "objects" | "children" => reference.unlink(run.engine, item)?,
                other => {
                    return Err(ShimError::unsupported(format!(
                        "{other}.remove() is not available on this engine"
                    )));
                }
            },
            _ => return Err(ShimError::invalid("expected a collection")),
        }
        Ok(HostValue::Undefined)
    })
}

fn link(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        // bpy raises when the object is already in the collection; the result is the same.
        if matches!(&reference, RnaRef::Children(_, key) if key == "objects" || key == "children")
            && reference.items(run.engine)?.contains(&item)
        {
            return Err(ShimError::value(format!(
                "'{}' is already in the collection",
                run.engine.value(item)?.id_name()
            )));
        }
        reference.link(run.engine, item)?;
        Ok(HostValue::Undefined)
    })
}

fn unlink(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let item = record_of(run, args.get(1))?;
        run.touched = true;
        reference.unlink(run.engine, item)?;
        Ok(HostValue::Undefined)
    })
}

/// `ob['key']`: the custom property, or undefined when there is none.
fn idprop_get(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        match run.engine.idprop_get(handle, &text(&args, 1)?) {
            Ok(value) => Ok(HostValue::from_json(&value)),
            Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(HostValue::Undefined),
            // A record of a type that keeps no custom properties has none.
            Err(error) if error.kind == ba_core::dom::RNA_INVALID => Ok(HostValue::Undefined),
            Err(error) => Err(error),
        }
    })
}

fn idprop_set(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let value = match args.get(2) {
            None | Some(HostValue::Undefined) => {
                return Err(ShimError::value(
                    "cannot assign undefined to an ID property; pop(key) removes it",
                ));
            }
            Some(value) => to_json(value)?,
        };
        run.touched = true;
        run.engine.idprop_set(handle, &key, value)?;
        Ok(HostValue::Undefined)
    })
}

/// `record.id_data`: the data-block a record belongs to, itself for a data-block.
fn id_data(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let owner = handle.owner();
        if run.engine.value(handle)?.field("id.name").is_some() {
            return Ok(wrap_record(run, handle));
        }
        let found = [
            Kind::Object,
            Kind::Mesh,
            Kind::Material,
            Kind::Scene,
            Kind::Collection,
            Kind::Camera,
            Kind::Light,
            Kind::Armature,
            Kind::Action,
            Kind::World,
            Kind::Image,
            Kind::ShaderNodeTree,
            Kind::Text,
            Kind::Library,
        ]
        .into_iter()
        .flat_map(|kind| run.engine.items(kind))
        .find(|id| id.old() == owner);
        Ok(match found {
            Some(id) => wrap_record(run, id),
            None => HostValue::Null,
        })
    })
}

/// `id.session_uid`: a number that names the data-block for as long as the file is open.
fn session_uid(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        Ok(HostValue::Number(handle.old() as f64))
    })
}

/// `__rna.idpropSetTyped(record, name, type, json)`: a custom property written as a double or
/// an array of doubles whatever the number looks like, which is how an operator's script body
/// sets a float property to a whole number.
fn idprop_set_typed(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let tag = text(&args, 2)?;
        let parsed: Value = match args.get(3) {
            Some(HostValue::String(text)) => serde_json::from_str(&text.to_string_lossy())
                .map_err(|_| ShimError::value("idpropSetTyped: the value is not JSON"))?,
            Some(value) => to_json(value)?,
            None => Value::Null,
        };
        let double = |value: &Value| {
            value
                .as_f64()
                .filter(|number| number.is_finite())
                .map(|number| json!(number))
                .ok_or_else(|| ShimError::value("idpropSetTyped: expected a finite number"))
        };
        let value = match (tag.as_str(), &parsed) {
            ("double", value) => double(value)?,
            ("double_array", Value::Array(items)) => {
                Value::Array(items.iter().map(double).collect::<Rna<_>>()?)
            }
            _ => {
                return Err(ShimError::value(format!(
                    "idpropSetTyped: '{tag}' is not double or double_array with a matching value"
                )));
            }
        };
        run.touched = true;
        run.engine.idprop_set(handle, &key, value)?;
        Ok(HostValue::Undefined)
    })
}

fn idprop_remove(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.idprop_remove(handle, &text(&args, 1)?)?;
        Ok(HostValue::Undefined)
    })
}

fn idprop_keys(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        match run.engine.idprop_keys(handle) {
            Ok(keys) => Ok(HostValue::from_json(&json!(keys))),
            Err(error) if error.kind == ba_core::dom::RNA_INVALID => Ok(HostValue::array([])),
            Err(error) => Err(error),
        }
    })
}

fn frame_of(value: Option<&HostValue>) -> Rna<Option<f64>> {
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(None),
        Some(HostValue::Number(frame)) => Ok(Some(*frame)),
        _ => Err(ShimError::value("frame is a number")),
    }
}

fn keyframe_insert(args: Vec<HostValue>) -> Host {
    step("keyframe_insert", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let path = text(&args, 1)?;
        let index = number(&args, 2)? as i32;
        let frame = frame_of(args.get(3))?;
        run.touched = true;
        settle(run, handle, &path)?;
        run.engine.keyframe_insert(handle, &path, index, frame)?;
        Ok(HostValue::Bool(true))
    })
}

fn keyframe_delete(args: Vec<HostValue>) -> Host {
    step("keyframe_delete", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let path = text(&args, 1)?;
        let index = number(&args, 2)? as i32;
        run.touched = true;
        Ok(HostValue::Bool(run.engine.keyframe_delete(
            handle,
            &path,
            index,
            frame_of(args.get(3))?,
        )?))
    })
}

fn driver_add(args: Vec<HostValue>) -> Host {
    step("driver_add", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        let curves = run
            .engine
            .driver_add(handle, &text(&args, 1)?, number(&args, 2)? as i32)?;
        Ok(HostValue::array(
            curves.into_iter().map(|curve| wrap_record(run, curve)),
        ))
    })
}

fn driver_remove(args: Vec<HostValue>) -> Host {
    step("driver_remove", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        Ok(HostValue::Bool(run.engine.driver_remove(
            handle,
            &text(&args, 1)?,
            number(&args, 2)? as i32,
        )?))
    })
}

fn select_set(args: Vec<HostValue>) -> Host {
    step("select_set", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        let on = matches!(args.get(1), Some(HostValue::Bool(true)));
        let mut selected = run.engine.selected_objects()?;
        selected.retain(|other| *other != handle);
        if on {
            selected.push(handle);
        }
        let active = run.engine.active_object();
        run.engine.select(&selected, active)?;
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

fn select_get(args: Vec<HostValue>) -> Host {
    step("select_get", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.engine.value(handle)?;
        Ok(HostValue::Bool(
            run.engine.selected_objects()?.contains(&handle),
        ))
    })
}

fn active(_: Vec<HostValue>) -> Host {
    step("active", |run| {
        Ok(match run.engine.active_object() {
            Some(handle) => wrap_record(run, handle),
            None => HostValue::Number(-1.),
        })
    })
}

fn set_active(args: Vec<HostValue>) -> Host {
    step("active", |run| {
        let target = match reference_of(run, args.first())? {
            Some(RnaRef::Record(handle)) => Some(handle),
            Some(_) => return Err(ShimError::value("expected an object or null")),
            None => None,
        };
        let selected = run.engine.selected_objects()?;
        run.touched = true;
        run.engine.select(&selected, target)?;
        Ok(HostValue::Undefined)
    })
}

fn frame_set(args: Vec<HostValue>) -> Host {
    step("frame_set", |run| {
        let frame = number(&args, 0)?;
        if !frame.is_finite() || frame.fract() != 0. || frame.abs() > f64::from(i32::MAX) {
            return Err(ShimError::value(
                "frame_set(frame): frame is a whole number",
            ));
        }
        let subframe = match args.get(1) {
            Some(HostValue::Number(n)) => *n as f32,
            _ => 0.,
        };
        run.touched = true;
        run.engine.frame_set_subframe(frame as i32, subframe)?;
        // The frame's evaluation writes every animated property over what was written.
        run.held.clear();
        Ok(HostValue::Undefined)
    })
}

fn view_layer_update(_: Vec<HostValue>) -> Host {
    step("view_layer.update", |run| {
        run.engine.depsgraph_update()?;
        Ok(HostValue::Undefined)
    })
}

/// `D.libraries.load`: list a library or import from it, through the engine's linker. A load
/// that cannot find every name it was given imports nothing.
fn library(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let op = text(&args, 0).map_err(|e| thrown(&e))?;
        let payload = text(&args, 1).map_err(|e| thrown(&e))?;
        if let Some(error) = run.policy.function_refusal("BlendDataLibraries", "load") {
            return Err(refused(run, error));
        }
        let loaded = run.engine.transaction(|engine| {
            let answer = engine.library_json(&op, &payload)?;
            let parsed: Value = serde_json::from_str(&answer)?;
            if let Some(first) = parsed["missing"]
                .as_array()
                .and_then(|missing| missing.first())
            {
                return Err(ShimError::missing(format!(
                    "the library has no {} named '{}'; nothing was loaded",
                    first["type"].as_str().unwrap_or("data-block"),
                    first["name"].as_str().unwrap_or_default()
                )));
            }
            Ok(answer)
        });
        if op == "load" && loaded.is_ok() {
            run.touched = true;
        }
        loaded.map(HostValue::from).map_err(|error| {
            HostValue::Error(Box::new(
                HostError::new(format!("D.libraries: {}", error.message))
                    .with_field("code", error.kind),
            ))
        })
    });
    outcome.unwrap_or_else(|| Err(not_serving("D.libraries")))
}

/// The plural bpy.data names its collection of a kind by.
fn plural(kind: Kind) -> Option<&'static str> {
    Some(match kind {
        Kind::Scene => "scenes",
        Kind::Object => "objects",
        Kind::Mesh => "meshes",
        Kind::Material => "materials",
        Kind::Camera => "cameras",
        Kind::Light => "lights",
        Kind::Collection => "collections",
        Kind::Armature => "armatures",
        Kind::Action => "actions",
        Kind::World => "worlds",
        Kind::ShaderNodeTree => "node_groups",
        Kind::Image => "images",
        Kind::Text => "texts",
        _ => return None,
    })
}

/// `vector[n] = value` on a live property: one element, so a driver or a key on another
/// element of the same property does not stand in its way.
fn set_element(args: Vec<HostValue>) -> Host {
    step("D", |run| {
        let reference = run.refs.get(number(&args, 0)?)?;
        let key = text(&args, 1)?;
        let index = number(&args, 2)?;
        let value = match args.get(3) {
            Some(value) => to_json(value).map_err(|error| at(run, &reference, &key, error))?,
            None => return Err(ShimError::value("cannot assign undefined")),
        };
        let RnaRef::Record(handle) = &reference else {
            return Err(ShimError::read_only(key));
        };
        let current = run
            .engine
            .get_json(*handle, &key)
            .map_err(|error| at(run, &reference, &key, error))?;
        let Some(length) = current.as_array().map(Vec::len) else {
            return Err(at(
                run,
                &reference,
                &key,
                ShimError::value("not an array property"),
            ));
        };
        if index < 0. || index.fract() != 0. || index >= length as f64 {
            return Err(at(
                run,
                &reference,
                &key,
                ShimError::range(format!("index {index} outside its {length} elements")),
            ));
        }
        let index = index as usize;
        // The engine checks one element when it is named by its path from bpy.data: a
        // data-block that its name finds. Any other record is written whole.
        let named = {
            let record = run.engine.value(*handle)?;
            let kind = run.engine.kind(*handle)?;
            (record.field("id.name").is_some())
                .then(|| plural(kind))
                .flatten()
                .map(|plural| {
                    let name: String = record
                        .id_name()
                        .chars()
                        .flat_map(|c| match c {
                            '"' | '\\' => vec!['\\', c],
                            c => vec![c],
                        })
                        .collect();
                    format!("{plural}[\"{name}\"]")
                })
        };
        let by_path = named.filter(|path| run.engine.resolve(path).ok() == Some(*handle));
        match by_path {
            Some(path) => {
                run.engine
                    .rna_set_any_json(&format!("{path}.{key}[{index}]"), &value.to_string())
                    .map_err(|error| at(run, &reference, &key, error))?;
            }
            None => {
                let mut whole = current;
                whole[index] = value;
                run.engine
                    .set_json(*handle, &key, whole)
                    .map_err(|error| at(run, &reference, &key, error))?;
            }
        }
        run.touched = true;
        hold(run, *handle, &key, index as i32);
        Ok(HostValue::Undefined)
    })
}

/// The names of a mesh's UV maps, in order.
fn uv_names(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let mesh = run.engine.mesh_read(handle)?;
        Ok(HostValue::array(
            mesh.uv_maps
                .iter()
                .map(|layer| HostValue::from(layer.name.as_str())),
        ))
    })
}

/// A mesh's attributes as `[name, domain, type, elements]`, in stored order.
fn mesh_attributes(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::array(
            run.engine
                .mesh_attributes(handle)?
                .into_iter()
                .map(|attribute| {
                    HostValue::array([
                        HostValue::from(attribute.name),
                        HostValue::from(attribute.domain),
                        HostValue::from(attribute.data_type),
                        HostValue::Number(attribute.len as f64),
                    ])
                }),
        ))
    })
}

/// `name`, or the first `name.NNN` no attribute of the mesh has, as Blender names a new one.
fn unique_attribute_name(taken: &[String], name: &str) -> String {
    if !taken.iter().any(|other| other == name) {
        return name.to_string();
    }
    let (base, start) = match name.rsplit_once('.') {
        Some((base, digits))
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) =>
        {
            (base, digits.parse::<u64>().unwrap_or(0))
        }
        _ => (name, 0),
    };
    let mut number = start;
    loop {
        number += 1;
        let candidate = format!("{base}.{number:03}");
        if !taken.contains(&candidate) {
            return candidate;
        }
    }
}

/// `Mesh.attributes.new(name, type, domain)`, and the UV map and colour attribute forms of it:
/// a new attribute under a name no other has, holding Blender's default for its type (a
/// colour white, a rotation none, anything else zero) or, for a UV map made with `do_init`,
/// the active UV map's coordinates. Returns the name it got.
fn mesh_attribute_new(args: Vec<HostValue>) -> Host {
    use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let name = text(&args, 1)?;
        let type_name = text(&args, 2)?;
        let domain_name = text(&args, 3)?;
        let copy_active_uv = matches!(args.get(4), Some(HostValue::Bool(true)));
        if name.is_empty() {
            return Err(ShimError::value("an attribute needs a name"));
        }
        let ty = MeshAttributeType::from_name(&type_name).ok_or_else(|| {
            ShimError::value(format!(
                "attribute type '{type_name}' is not one this engine creates: BOOLEAN, INT, FLOAT, FLOAT2, FLOAT_VECTOR, FLOAT_COLOR, BYTE_COLOR or QUATERNION"
            ))
        })?;
        let domain = MeshAttributeDomain::from_name(&domain_name).ok_or_else(|| {
            ShimError::value(format!(
                "attribute domain '{domain_name}' is not POINT, EDGE, FACE or CORNER"
            ))
        })?;
        let existing = run.engine.mesh_attributes(handle)?;
        if type_name == "FLOAT2"
            && domain_name == "CORNER"
            && existing
                .iter()
                .filter(|a| a.data_type == "FLOAT2" && a.domain == "CORNER")
                .count()
                >= 8
        {
            return Err(ShimError::value("a mesh holds at most 8 UV maps"));
        }
        let taken: Vec<String> = existing.into_iter().map(|a| a.name).collect();
        let name = unique_attribute_name(&taken, &name);
        let mesh = run.engine.mesh_read(handle)?;
        let elements = match domain {
            MeshAttributeDomain::Point => mesh.positions.len(),
            MeshAttributeDomain::Edge => mesh.edges.len(),
            MeshAttributeDomain::Face => mesh.face_count(),
            MeshAttributeDomain::Corner => mesh.corner_verts.len(),
        };
        let count = elements
            .checked_mul(ty.width())
            .ok_or_else(|| ShimError::range("attribute too large"))?;
        run.touched = true;
        match ty {
            MeshAttributeType::Bool | MeshAttributeType::Int => run.engine.mesh_attribute_set(
                handle,
                &name,
                domain,
                ty,
                MeshAttributeValues::Ints(&vec![0; count]),
            )?,
            MeshAttributeType::ByteColor => run.engine.mesh_attribute_set(
                handle,
                &name,
                domain,
                ty,
                MeshAttributeValues::Bytes(&vec![255; count]),
            )?,
            _ => {
                let values: Vec<f32> = match ty {
                    MeshAttributeType::FloatColor => vec![1.; count],
                    MeshAttributeType::Quaternion => [1., 0., 0., 0.]
                        .iter()
                        .copied()
                        .cycle()
                        .take(count)
                        .collect(),
                    MeshAttributeType::Float2 if copy_active_uv && mesh.uvs.len() == elements => {
                        mesh.uvs.iter().flatten().copied().collect()
                    }
                    _ => vec![0.; count],
                };
                run.engine.mesh_attribute_set(
                    handle,
                    &name,
                    domain,
                    ty,
                    MeshAttributeValues::Floats(&values),
                )?
            }
        }
        Ok(HostValue::from(name))
    })
}
/// A driver's expression by its F-curve: read, or written when a second argument is given.
/// Null for a curve that is not a driver's.
fn driver_expression(args: Vec<HostValue>) -> Host {
    step("driver", |run| {
        let curve = run.refs.record(number(&args, 0)?)?;
        match args.get(1) {
            None | Some(HostValue::Undefined) => Ok(match run.engine.ptr(curve, "driver")? {
                Some(driver) => HostValue::from(run.engine.value(driver)?.string("expression")),
                None => HostValue::Null,
            }),
            Some(_) => {
                run.engine.driver_set_expression(curve, &text(&args, 1)?)?;
                run.touched = true;
                Ok(HostValue::Undefined)
            }
        }
    })
}

/// The material in each slot of an object or a mesh, null for an empty slot.
fn material_slots(args: Vec<HostValue>) -> Host {
    step("material_slots", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let slots = run.engine.material_slots(handle)?;
        let slots: Vec<HostValue> = slots
            .into_iter()
            .map(|slot| match slot {
                Some(material) => wrap_record(run, material),
                None => HostValue::Null,
            })
            .collect();
        Ok(HostValue::array(slots))
    })
}

/// Put a material (or none) in a slot; with no slot index, in a new slot.
fn material_slot_set(args: Vec<HostValue>) -> Host {
    step("material_slots", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        // A material or null: anything else is refused rather than read as none.
        let not_material = || ShimError::value("a material slot takes a material or null");
        let material = match args.get(2) {
            Some(HostValue::Null) => None,
            Some(HostValue::Number(id)) => {
                let material = run.refs.record(*id).map_err(|_| not_material())?;
                run.engine.value(material)?;
                if run.engine.kind(material)? != Kind::Material {
                    return Err(not_material());
                }
                Some(material)
            }
            _ => return Err(not_material()),
        };
        // Slots are a mesh's, and a mesh object's: no other object holds one.
        let owner = run.engine.value(handle)?;
        if run.engine.kind(handle)? == Kind::Object && owner.int("type") != 1 {
            return Err(ShimError::read_only(
                "only a mesh object holds material slots",
            ));
        }
        let linked = owner.ptr("id.lib") != 0;
        match args.get(1) {
            Some(HostValue::Number(index)) if *index >= 0. && index.fract() == 0. => {
                run.engine
                    .set_material_slot(handle, *index as usize, material)?;
            }
            Some(HostValue::Null) => match material {
                Some(material) => run.engine.append_material(handle, material)?,
                // No slot to clear: nothing is written, but a linked object is still not
                // one to write.
                None if linked => {
                    return Err(ShimError::linked(
                        "linked datablock: create a local override first",
                    ));
                }
                None => return Ok(HostValue::Undefined),
            },
            _ => return Err(ShimError::value("a material slot is a whole number")),
        }
        run.touched = true;
        Ok(HostValue::Undefined)
    })
}

/// Before an operator whose body is JavaScript: keep the document, so one that fails leaves
/// nothing of itself.
fn operator_begin(_args: Vec<HostValue>) -> Host {
    step("bpy.ops", |run| {
        if run.operators.len() >= 16 {
            return Err(ShimError::unsupported(
                "bpy.ops: operators call each other more than 16 deep",
            ));
        }
        run.operators.push(run.engine.checkpoint());
        Ok(HostValue::Undefined)
    })
}

/// After it: done (true) keeps what it did, anything else puts the document back.
fn operator_end(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        let Some(before) = run.operators.pop() else {
            return Ok(HostValue::Undefined);
        };
        if !matches!(args.first(), Some(HostValue::Bool(true))) {
            run.engine.restore(&before).map_err(|e| thrown(&e))?;
        }
        Ok(HostValue::Undefined)
    });
    outcome.unwrap_or_else(|| Err(not_serving("bpy.ops")))
}

/// A data function this engine does not run: the policy's refusal when the run may not call
/// it, else that it is not here.
fn function_refuse(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        let ty = text(&args, 0).map_err(|e| thrown(&e))?;
        let name = text(&args, 1).map_err(|e| thrown(&e))?;
        if let Some(error) = run.policy.function_refusal(&ty, &name) {
            return Err(refused(run, error));
        }
        // Asked only whether the run may: the function is this host's own.
        if matches!(args.get(2), Some(HostValue::Bool(true))) {
            return Ok(HostValue::Undefined);
        }
        Err(thrown(&ShimError::unsupported(format!(
            "{ty}.{name} is not available on this engine"
        ))))
    });
    outcome.unwrap_or_else(|| Err(not_serving("D")))
}

/// The policy's word on an operator whose body runs in JavaScript, before it runs.
fn operator_check(args: Vec<HostValue>) -> Host {
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let op = text(&args, 0).map_err(|e| thrown(&e))?;
        let op = super::origin::canonical_operator(&op);
        let kwargs: serde_json::Map<String, Value> = match args.get(1) {
            Some(HostValue::String(text)) => {
                serde_json::from_str(&text.to_string_lossy()).unwrap_or_default()
            }
            _ => serde_json::Map::new(),
        };
        if let Some(error) = run.policy.operator_arguments_refusal(&op, &kwargs) {
            return Err(refused(run, error));
        }
        if !matches!(args.get(2), Some(HostValue::Bool(true))) {
            run.touched = true;
        }
        Ok(HostValue::Bool(true))
    });
    outcome.unwrap_or_else(|| Err(not_serving("bpy.ops")))
}

fn text_get(args: Vec<HostValue>) -> Host {
    step("Text", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::from(run.engine.text_string(handle)?))
    })
}

fn text_set(args: Vec<HostValue>) -> Host {
    step("Text", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        run.touched = true;
        run.engine.set_text_string(handle, &text(&args, 1)?)?;
        Ok(HostValue::Undefined)
    })
}

/// The elements of a mesh collection: vertices, edges, polygons or loops.
fn mesh_count(run: &Run<'_>, handle: Handle, collection: &str) -> Rna<usize> {
    let mesh = run.engine.mesh_read(handle)?;
    Ok(match collection {
        "vertices" => mesh.positions.len(),
        "edges" => mesh.edges.len(),
        "polygons" => mesh.face_count(),
        "loops" => mesh.corner_verts.len(),
        other => {
            return Err(ShimError::unsupported(format!(
                "unsupported mesh collection '{other}'"
            )));
        }
    })
}

fn mesh_len(args: Vec<HostValue>) -> Host {
    step("Mesh", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        Ok(HostValue::Number(
            mesh_count(run, handle, &text(&args, 1)?)? as f64,
        ))
    })
}

fn typed(value: Option<&HostValue>) -> Rna<&TypedArray> {
    match value {
        Some(HostValue::TypedArray(array)) => Ok(array),
        _ => Err(ShimError::value(
            "expected a typed array (e.g. new Float32Array([...]))",
        )),
    }
}

fn floats(array: &TypedArray) -> Vec<f32> {
    array.with_bytes(float_column)
}

fn ints(array: &TypedArray) -> Vec<i32> {
    array.with_bytes(int_column)
}

fn float_column(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn int_column(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

/// How a column's elements are laid out in the program's array.
#[derive(Clone, Copy, PartialEq)]
enum Column {
    Float,
    Int,
    Byte,
}

/// One column of a mesh collection, read from or written into `bytes`: the program's own array,
/// borrowed for the call.
fn column(
    run: &mut Run<'_>,
    handle: Handle,
    collection: &str,
    attribute: &str,
    layout: Column,
    write: bool,
    bytes: &mut [u8],
) -> Rna<()> {
    let items = match layout {
        Column::Byte => bytes.len(),
        _ => bytes.len() / 4,
    };
    if write {
        run.touched = true;
        return match layout {
            Column::Float => {
                let values = float_column(bytes);
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(ShimError::value("non-finite number"));
                }
                run.engine
                    .foreach_set_floats(handle, collection, attribute, &values)
            }
            Column::Int => {
                run.engine
                    .foreach_set_ints(handle, collection, attribute, &int_column(bytes))
            }
            Column::Byte => {
                let values: Vec<i32> = bytes.iter().map(|v| i32::from(*v)).collect();
                run.engine
                    .foreach_set_ints(handle, collection, attribute, &values)
            }
        };
    }
    let base = collection.split(['.', '[', ':']).next().unwrap_or("");
    let count = match base {
        "uv_layers" | "uv_layer" => mesh_count(run, handle, "loops")?,
        "vertices" | "edges" | "polygons" | "loops" => mesh_count(run, handle, base)?,
        // An attribute holds one value for each element of its own domain.
        "attributes" | "color_attributes" => {
            let name = collection.split_once('.').map_or("", |(_, name)| name);
            run.engine
                .mesh_attributes(handle)?
                .into_iter()
                .find(|attribute| attribute.name == name)
                .map_or(0, |attribute| attribute.len)
        }
        _ => 0,
    };
    if count == 0 && items == 0 && matches!(base, "vertices" | "edges" | "polygons" | "loops") {
        // Validate the handle; an empty collection has nothing to read.
        return Ok(());
    }
    let width = if count == 0 {
        1
    } else if !items.is_multiple_of(count) {
        return Err(ShimError::value(format!(
            "foreach_get('{attribute}'): the array holds {items} items, not a multiple of the collection's {count}"
        )));
    } else {
        (items / count).max(1)
    };
    let short = |expected: usize| {
        ShimError::value(format!(
            "foreach_get('{attribute}'): expected an array of {expected} items, got {items}"
        ))
    };
    if layout == Column::Float {
        let values = run
            .engine
            .foreach_get_floats(handle, collection, attribute, width)?;
        if values.len() != items {
            return Err(short(values.len()));
        }
        for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            *slot = value.to_le_bytes();
        }
        return Ok(());
    }
    let values = run
        .engine
        .foreach_get_ints(handle, collection, attribute, width)?;
    if values.len() != items {
        return Err(short(values.len()));
    }
    if layout == Column::Byte {
        for (slot, value) in bytes.iter_mut().zip(&values) {
            *slot = *value as u8;
        }
    } else {
        for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            *slot = value.to_le_bytes();
        }
    }
    Ok(())
}

/// `mesh.<collection>.foreach_get/foreach_set(attribute, array)`: one typed column, in the
/// program's own array. A direct call: the ordinary argument conversion would copy the array.
fn mesh_foreach<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let fail = |cx: &mut HostCtx<'a>, error: &ShimError| {
        let thrown = cx.error(&error.message);
        let code = cx.string(error.kind);
        let _ = cx.set(thrown, "code", code);
        thrown
    };
    let name = |cx: &HostCtx<'a>, index: usize| cx.text(args.get(index)).map(|t| t.into_owned());
    let (Some(id), Some(collection), Some(attribute), Some(kind)) =
        (args.get(0).as_f64(), name(cx, 1), name(cx, 2), name(cx, 5))
    else {
        return Err(cx.error("foreach: expected (mesh, collection, attribute, array, write, kind)"));
    };
    let layout = match kind.as_str() {
        "Float32Array" => Column::Float,
        "Int32Array" | "Uint32Array" => Column::Int,
        "Uint8Array" | "Uint8ClampedArray" => Column::Byte,
        _ => {
            return Err(fail(
                cx,
                &ShimError::value(
                    "foreach: use a Float32Array, Int32Array, Uint32Array or Uint8Array",
                ),
            ));
        }
    };
    let write = args.get(4).as_bool() == Some(true);
    let Some(bytes) = cx.bytes_mut(args.get(3)) else {
        return Err(fail(
            cx,
            &ShimError::value("foreach: expected a typed array"),
        ));
    };
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(ShimError::invalid("script.run cancelled"));
        }
        let handle = run.refs.record(id)?;
        column(run, handle, &collection, &attribute, layout, write, bytes)
    });
    match outcome {
        Some(Ok(())) => Ok(Val::undefined()),
        Some(Err(error)) => Err(fail(cx, &error)),
        None => Err(cx.error("foreach: the session is no longer serving this script")),
    }
}

/// `mesh.from_pydata(vertices, edges, faces)`, as flat columns.
fn mesh_from_pydata(args: Vec<HostValue>) -> Host {
    step("from_pydata", |run| {
        let handle = run.refs.record(number(&args, 0)?)?;
        let positions = floats(typed(args.get(1))?);
        let corners = ints(typed(args.get(2))?);
        let sizes = ints(typed(args.get(3))?);
        let edges = ints(typed(args.get(4))?);
        if positions.iter().any(|v| !v.is_finite()) {
            return Err(ShimError::value(
                "from_pydata(): non-finite vertex position",
            ));
        }
        let vertices = positions.len() / 3;
        let inside = |index: &i32| *index >= 0 && (*index as usize) < vertices;
        if !corners.iter().all(inside) || !edges.iter().all(inside) {
            return Err(ShimError::value(
                "from_pydata(): a face or edge names a vertex outside vertices",
            ));
        }
        let mut face_offsets = Vec::with_capacity(sizes.len() + 1);
        if !sizes.is_empty() {
            let mut offset = 0i32;
            face_offsets.push(offset);
            for size in &sizes {
                offset = offset
                    .checked_add(*size)
                    .filter(|_| *size >= 3)
                    .ok_or_else(|| ShimError::value("from_pydata(): invalid face sizes"))?;
                face_offsets.push(offset);
            }
            if offset as usize != corners.len() {
                return Err(ShimError::value(
                    "from_pydata(): the faces do not account for their corners",
                ));
            }
        }
        let geometry = MeshGeometry {
            positions: positions.as_chunks::<3>().0.to_vec(),
            edges: edges.as_chunks::<2>().0.to_vec(),
            face_offsets,
            corner_verts: corners,
            sharp_face: vec![true; sizes.len()],
            ..MeshGeometry::default()
        };
        run.touched = true;
        run.engine.mesh_replace(handle, &geometry)?;
        Ok(HostValue::Undefined)
    })
}

/// A report-list warning of an operator, kept for the run's result.
fn warn(args: Vec<HostValue>) -> Host {
    step("bpy.ops", |run| {
        let op = text(&args, 0)?;
        let lines: Vec<String> = serde_json::from_str(&text(&args, 1)?).unwrap_or_default();
        for line in lines {
            if run.warnings.len() < 20 {
                run.warnings.push(format!("bpy.ops.{op}: {line}"));
            }
        }
        Ok(HostValue::Undefined)
    })
}

fn cwd(_: Vec<HostValue>) -> Host {
    Ok(HostValue::from(
        std::env::current_dir()
            .map(|dir| dir.to_string_lossy().into_owned())
            .unwrap_or_default(),
    ))
}

type Direct = for<'a> fn(&mut HostCtx<'a>, Args<'a>) -> Result<Val<'a>, Val<'a>>;
type Plain = fn(Vec<HostValue>) -> Host;

fn name_arg<'a>(cx: &mut HostCtx<'a>, args: &Args<'a>) -> Result<String, Val<'a>> {
    match cx.text(args.get(0)) {
        Some(name) => Ok(name.into_owned()),
        None => Err(cx.error("expected a name")),
    }
}

fn host_items<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    cx.host_items_with_delete(args.get(0), args.get(1), args.get(2), args.get(3))
}

fn global_get<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let name = name_arg(cx, &args)?;
    cx.get_global(&name)
}

fn global_set<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let name = name_arg(cx, &args)?;
    cx.set_global(&name, args.get(1))?;
    Ok(Val::undefined())
}

/// mathutils' Vector constructor without a copy of its arguments.
fn vector<'a>(cx: &mut HostCtx<'a>, args: Args<'a>) -> Result<Val<'a>, Val<'a>> {
    let rna = cx.get_global("__rna")?;
    let make = cx.get(rna, "makeVector")?;
    let values: Vec<_> = (0..args.len()).map(|i| args.get(i)).collect();
    cx.call(make, Val::undefined(), &values)
}

/// The `__rna` global: the engine steps `bpy.js` is written over.
pub(super) fn functions() -> HostValue {
    let direct: [(&str, Direct); 6] = [
        ("foreach", mesh_foreach),
        ("hi", host_items),
        ("global", global_set),
        ("gget", global_get),
        ("gset", global_set),
        ("Vector", vector),
    ];
    let plain: [(&str, Plain); 40] = [
        ("opbegin", operator_begin),
        ("opend", operator_end),
        ("drvexpr", driver_expression),
        ("mslots", material_slots),
        ("msset", material_slot_set),
        ("fnrefuse", function_refuse),
        ("seti", set_element),
        ("uvnames", uv_names),
        ("opcheck", operator_check),
        ("root", root),
        ("info", info),
        ("get", get),
        ("has", has),
        ("set", set),
        ("len", len),
        ("at", item_at),
        ("key", item_named),
        ("items", items),
        ("make", create),
        ("remove", remove),
        ("link", link),
        ("unlink", unlink),
        ("pg", idprop_get),
        ("ps", idprop_set),
        ("pdel", idprop_remove),
        ("pk", idprop_keys),
        ("kf", keyframe_insert),
        ("kfd", keyframe_delete),
        ("drvadd", driver_add),
        ("drvrem", driver_remove),
        ("sel", select_set),
        ("selget", select_get),
        ("active", active),
        ("setactive", set_active),
        ("frame", frame_set),
        ("vlupdate", view_layer_update),
        ("lib", library),
        ("text", text_get),
        ("settext", text_set),
        ("cwd", cwd),
    ];
    let mut entries: Vec<(psychoscript::HostString, HostValue)> = direct
        .into_iter()
        .map(|(name, f)| {
            // `new Vector(...)` makes one as `Vector(...)` does.
            let function = HostFunction::direct(f);
            let function = if name == "Vector" {
                function.constructible()
            } else {
                function
            };
            (name.into(), HostValue::Function(function))
        })
        .collect();
    entries.extend(plain.into_iter().map(|(name, f)| {
        (
            name.into(),
            HostValue::Function(HostFunction::new(move |args, _| f(args))),
        )
    }));
    for (name, f) in [
        ("mlen", mesh_len as Plain),
        ("idpropSetTyped", idprop_set_typed),
        ("iddata", id_data),
        ("uid", session_uid),
        ("attrs", mesh_attributes),
        ("attrnew", mesh_attribute_new),
        ("pydata", mesh_from_pydata),
        ("warn", warn),
    ] {
        entries.push((
            name.into(),
            HostValue::Function(HostFunction::new(move |args, _| f(args))),
        ));
    }
    entries.push((
        "op".into(),
        HostValue::Function(HostFunction::new(|args, _| super::ops::call(args))),
    ));
    entries.push((
        "hasop".into(),
        HostValue::Function(HostFunction::new(|args, _| super::ops::has(args))),
    ));
    entries.push(("windows".into(), HostValue::Bool(cfg!(windows))));
    HostValue::Object(entries)
}

/// A command error from an engine failure, for a host function that reports like a command.
pub(super) fn shim_command_error(error: ShimError) -> CommandError {
    let code = error.protocol_code();
    CommandError::new(code, error.message)
}

#[allow(dead_code)]
pub(super) fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}
