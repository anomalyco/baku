//! The Text datablocks a .blend carries (bpy.data.texts), read through the RNA binding.
//!
//! Blender keeps a file's scripts as Text data-blocks; its "Register" flag (use_module,
//! TXT_ISSCRIPT) says which ones it would run itself. Reading one here never runs it: the
//! caller decides, and script.run's confined VM executes the source with Baku's caps and
//! confinement.

use blender_sys::rna;
use serde_json::Value;

/// A Text datablock without its body: enough to list and pick the ones to run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextMeta {
    /// bpy.data.texts[<name>], as D.texts names it.
    pub name: String,
    /// Blender's "Register" flag (use_module, TXT_ISSCRIPT).
    pub use_module: bool,
}

/// One Text datablock with its body.
#[derive(Clone, Debug)]
pub struct TextBlock {
    pub meta: TextMeta,
    /// The program: Text.as_string().
    pub source: String,
}

/// Every Text datablock, in bpy.data.texts order.
pub fn listing() -> Result<Vec<TextMeta>, String> {
    with_table(|| {
        let texts = texts()?;
        // The shim's array is valid only until the next RNA call: copy the handles first.
        let handles = rna::coll_items(texts, |items| items.to_vec()).map_err(shim)?;
        handles.into_iter().map(meta).collect()
    })
}

/// The Text datablock bpy.data.texts names, if there is one.
pub fn get(name: &str) -> Result<Option<TextBlock>, String> {
    with_table(|| {
        let texts = texts()?;
        let Some(encoded) = rna::coll_get(texts, -1, Some(name)).map_err(shim)? else {
            return Ok(None);
        };
        let meta = meta(encoded)?;
        let description = describe(encoded)?;
        let as_string = index_of(
            &description.funcs,
            "as_string",
            &description.name,
            "function",
        )?;
        // The shim's string is valid only until the next RNA call: copy it now.
        let source = rna::call(encoded, as_string, &[])
            .map_err(shim)?
            .text()
            .into_owned();
        Ok(Some(TextBlock { meta, source }))
    })
}

/// bpy.data.texts: one handle for the open file's Text datablocks.
fn texts() -> Result<f64, String> {
    let data = rna::root(0).map_err(shim)?;
    let description = describe(data)?;
    let property = index_of(&description.props, "texts", &description.name, "property")?;
    let value = rna::get(data, property).map_err(shim)?;
    if value.tag != rna::HANDLE {
        return Err(format!("{}.texts is not a collection", description.name));
    }
    Ok(value.num)
}

/// A Text datablock's name and Register flag: the reads every listing needs.
fn meta(encoded: f64) -> Result<TextMeta, String> {
    let description = describe(encoded)?;
    let name_property = index_of(&description.props, "name", &description.name, "property")?;
    let use_module_property = index_of(
        &description.props,
        "use_module",
        &description.name,
        "property",
    )?;
    let name = rna::get(encoded, name_property)
        .map_err(shim)?
        .text()
        .into_owned();
    let use_module = rna::get(encoded, use_module_property).map_err(shim)?.num != 0.0;
    Ok(TextMeta { name, use_module })
}

/// An RNA type's property and function names, by index, and its identifier.
struct Description {
    name: String,
    props: Vec<String>,
    funcs: Vec<String>,
}

/// The type description of the handle's type (blender_sys::rna::type_json).
fn describe(encoded: f64) -> Result<Description, String> {
    if !encoded.is_finite() || encoded < 0.0 {
        return Err(format!("invalid RNA handle {encoded}"));
    }
    // One encoded handle is handle * 65536 + type id.
    let ty = (encoded as u64 % 65536) as u32;
    let text = rna::type_json(ty).map_err(shim)?;
    let info: Value = serde_json::from_str(&text)
        .map_err(|error| format!("RNA type {ty} description: {error}"))?;
    let names = |key: &str| -> Vec<String> {
        info.get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.get(0).and_then(Value::as_str))
            .map(str::to_string)
            .collect()
    };
    Ok(Description {
        name: info["name"].as_str().unwrap_or("").to_string(),
        props: names("props"),
        funcs: names("funcs"),
    })
}

fn index_of(names: &[String], member: &str, ty: &str, kind: &str) -> Result<u32, String> {
    names
        .iter()
        .position(|name| name == member)
        .map(|index| index as u32)
        .ok_or_else(|| format!("RNA type {ty} has no {kind} '{member}'"))
}

fn shim(error: blender_sys::ShimError) -> String {
    error.message
}

/// Runs `f` with the RNA handle table, starting one when no script is driving it. Reads only:
/// the table is dropped after, as script.run drops its own at the end of a run.
fn with_table<R>(f: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
    if super::script::in_script() {
        return f();
    }
    rna::begin().map_err(shim)?;
    let out = f();
    rna::end();
    out
}
