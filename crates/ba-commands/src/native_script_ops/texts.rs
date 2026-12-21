//! The open document's Text data-blocks, as programs: a named one for `script.run text`, and the
//! registered ones (the Register flag) a file's `run_scripts` runs.

use ba_core::dom::{Handle, Kind, NativeEngine};
use std::collections::BTreeSet;

/// One Text data-block: its name, whether Blender would register it, and its source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextBlock {
    pub name: String,
    pub use_module: bool,
    pub source: String,
}

/// A block's name and Register flag, without its source.
fn meta(engine: &NativeEngine, handle: Handle) -> Result<(String, bool), String> {
    let name = engine
        .value(handle)
        .map_err(|e| e.message)?
        .id_name()
        .to_owned();
    let use_module = engine
        .get_json(handle, "use_module")
        .map_err(|e| e.message)?
        .as_bool()
        .unwrap_or(false);
    Ok((name, use_module))
}

/// The bytes a block's source will hold, from its lines' recorded lengths: nothing is copied,
/// so a block is refused for its size before any of it is read.
fn source_bytes(engine: &NativeEngine, handle: Handle, cap: usize) -> Result<usize, String> {
    let text = engine.value(handle).map_err(|e| e.message)?;
    let mut total = 0usize;
    for line in text.list("lines") {
        let length = usize::try_from(line.int("len")).unwrap_or(usize::MAX);
        total = total.saturating_add(length).saturating_add(1);
        if total > cap.saturating_add(1) {
            break;
        }
    }
    Ok(total.saturating_sub(1))
}

fn too_long(name: &str, bytes: usize, cap: usize) -> String {
    format!("Text '{name}' holds {bytes} or more bytes of source, over the {cap}-byte limit")
}

fn source(engine: &NativeEngine, handle: Handle, name: &str, cap: usize) -> Result<String, String> {
    let bytes = source_bytes(engine, handle, cap)?;
    if bytes > cap {
        return Err(too_long(name, bytes, cap));
    }
    let source = engine.text_string(handle).map_err(|e| e.message)?;
    if source.len() > cap {
        return Err(too_long(name, source.len(), cap));
    }
    Ok(source)
}

/// The Text data-block named `name`, or None. A block over `max_bytes` is an error whose message
/// holds "bytes of source".
pub fn get(
    engine: &NativeEngine,
    name: &str,
    max_bytes: usize,
) -> Result<Option<TextBlock>, String> {
    let Ok(handle) = engine.find(Kind::Text, name) else {
        return Ok(None);
    };
    let (name, use_module) = meta(engine, handle)?;
    let source = source(engine, handle, &name, max_bytes)?;
    Ok(Some(TextBlock {
        name,
        use_module,
        source,
    }))
}

/// Every registered Text data-block in bpy.data.texts order, read before any of them runs, so a
/// block that renames, replaces or removes a later one cannot change what runs. A block that is
/// not registered is never read; two blocks of one name, registered or not, are refused, since
/// a name would not say which one ran.
pub fn registered(
    engine: &NativeEngine,
    max_blocks: usize,
    max_block_bytes: usize,
    max_total_bytes: usize,
) -> Result<Vec<TextBlock>, String> {
    let mut listed = Vec::new();
    let mut names = BTreeSet::new();
    for handle in engine.items(Kind::Text) {
        let (name, use_module) = meta(engine, handle)?;
        if !names.insert(name.clone()) {
            return Err(format!("two Text data-blocks are named '{name}'"));
        }
        if use_module {
            if listed.len() == max_blocks {
                return Err(format!(
                    "the file registers more than {max_blocks} Text data-blocks"
                ));
            }
            listed.push((handle, name));
        }
    }
    let mut blocks = Vec::new();
    let mut total = 0usize;
    for (handle, name) in listed {
        let room = max_total_bytes.saturating_sub(total);
        let source = source(engine, handle, &name, max_block_bytes.min(room)).map_err(|error| {
            if room < max_block_bytes {
                format!(
                    "the registered Text data-blocks hold over {max_total_bytes} bytes of source together"
                )
            } else {
                error
            }
        })?;
        total += source.len();
        blocks.push(TextBlock {
            name,
            use_module: true,
            source,
        });
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn engine(blocks: &[(&str, &str, bool)]) -> NativeEngine {
        let mut engine = NativeEngine::new().unwrap();
        for (name, source, register) in blocks {
            let text = engine.create_text(name, source).unwrap();
            engine
                .set_json(text, "use_module", json!(register))
                .unwrap();
        }
        engine
    }

    #[test]
    fn a_named_block_is_read_whole_or_refused_by_size() {
        let engine = engine(&[("main", "return 1;\nreturn 2;", false)]);
        let block = get(&engine, "main", 64).unwrap().unwrap();
        assert_eq!((block.name.as_str(), block.use_module), ("main", false));
        assert_eq!(block.source, "return 1;\nreturn 2;");
        assert_eq!(get(&engine, "nope", 64), Ok(None));
        assert!(
            get(&engine, "main", 4)
                .unwrap_err()
                .contains("bytes of source")
        );
    }

    #[test]
    fn registered_blocks_come_in_order_within_their_limits() {
        let engine = engine(&[("a", "1", true), ("skip", "2", false), ("b", "33", true)]);
        let blocks = registered(&engine, 8, 8, 8).unwrap();
        let names: Vec<&str> = blocks.iter().map(|block| block.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert!(
            registered(&engine, 1, 8, 8)
                .unwrap_err()
                .contains("more than 1")
        );
        assert!(
            registered(&engine, 8, 1, 8)
                .unwrap_err()
                .contains("'b' holds 2 or more bytes")
        );
        assert!(
            registered(&engine, 8, 8, 2)
                .unwrap_err()
                .contains("together")
        );
        assert_eq!(
            registered(&NativeEngine::new().unwrap(), 8, 8, 8),
            Ok(Vec::new())
        );
        // A block that is not registered is not read, whatever it holds.
        let huge = "x".repeat(64);
        let mixed = self::engine(&[("a", "1", true), ("huge", &huge, false)]);
        assert_eq!(registered(&mixed, 8, 8, 8).unwrap().len(), 1);
    }
}
