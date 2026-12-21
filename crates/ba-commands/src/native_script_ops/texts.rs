//! The open document's Text data-blocks, as programs: a named one for `script.run text`, and the
//! registered ones (the Register flag) a file's `run_scripts` runs.

use ba_core::dom::{Kind, NativeEngine};
use std::collections::BTreeSet;

/// One Text data-block: its name, whether Blender would register it, and its source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextBlock {
    pub name: String,
    pub use_module: bool,
    pub source: String,
}

fn read(engine: &NativeEngine, handle: ba_core::dom::Handle) -> Result<TextBlock, String> {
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
    let source = engine.text_string(handle).map_err(|e| e.message)?;
    Ok(TextBlock {
        name,
        use_module,
        source,
    })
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
    let block = read(engine, handle)?;
    if block.source.len() > max_bytes {
        return Err(format!(
            "Text '{name}' holds {} bytes of source, over the {max_bytes}-byte limit",
            block.source.len()
        ));
    }
    Ok(Some(block))
}

/// Every registered Text data-block in bpy.data.texts order, read before any of them runs, so a
/// block that renames, replaces or removes a later one cannot change what runs.
pub fn registered(
    engine: &NativeEngine,
    max_blocks: usize,
    max_block_bytes: usize,
    max_total_bytes: usize,
) -> Result<Vec<TextBlock>, String> {
    let mut blocks = Vec::new();
    let mut names = BTreeSet::new();
    let mut total = 0usize;
    for handle in engine.items(Kind::Text) {
        let block = read(engine, handle)?;
        if !block.use_module {
            continue;
        }
        if blocks.len() == max_blocks {
            return Err(format!(
                "the file registers more than {max_blocks} Text data-blocks"
            ));
        }
        if block.source.len() > max_block_bytes {
            return Err(format!(
                "Text '{}' holds {} bytes of source, over the {max_block_bytes}-byte limit",
                block.name,
                block.source.len()
            ));
        }
        total += block.source.len();
        if total > max_total_bytes {
            return Err(format!(
                "the registered Text data-blocks hold over {max_total_bytes} bytes of source together"
            ));
        }
        if !names.insert(block.name.clone()) {
            return Err(format!(
                "two registered Text data-blocks are named '{}'",
                block.name
            ));
        }
        blocks.push(block);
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
                .contains("'b' holds 2 bytes")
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
    }
}
