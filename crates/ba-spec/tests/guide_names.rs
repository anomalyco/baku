//! Every command the guide names exists: a dotted name whose first part is a command group
//! (render.frame, ba.render.frame) must be a registered command, and every config key it names
//! (after "config ") must be one config.get returns.

use ba_spec::SpecRegistry;
use ba_spec::guide::{config_keys, guide};

#[test]
fn every_command_the_guide_names_exists() {
    let registry = SpecRegistry::load_all();
    let groups: Vec<&str> = registry
        .all()
        .iter()
        .filter_map(|spec| spec.name.split('.').next())
        .collect();
    let text = guide();
    let mut missing = Vec::new();
    let words = text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
    // File extensions that share a stem with a command group (e.g. `scene.blend`)
    // and JS-only helpers on `ba.*` that are not CLI/RPC commands.
    const FILE_EXTS: &[&str] = &[
        "blend", "blood", "glb", "gltf", "png", "exr", "mp4", "wav", "js", "json", "jsonl",
    ];
    const JS_HELPERS: &[&str] = &["ba.camera.frame"];
    for word in words {
        let word = word.trim_matches('.');
        if JS_HELPERS.contains(&word) {
            continue;
        }
        let name = word.strip_prefix("ba.").unwrap_or(word);
        let Some((group, suffix)) = name.split_once('.') else {
            continue;
        };
        if FILE_EXTS.contains(&suffix) {
            continue;
        }
        if groups.contains(&group) && registry.get(name).is_none() {
            missing.push(name.to_string());
        }
    }
    assert!(
        missing.is_empty(),
        "the guide names unknown commands: {missing:?}"
    );
}

/// The guide's generated parts come from the registry and ba-protocol, not from the page:
/// every placeholder is filled, and the exit statuses and key-command signatures are the ones
/// the code defines.
#[test]
fn the_guide_generates_its_signatures_exit_codes_and_groups() {
    let registry = SpecRegistry::load_all();
    let text = guide();
    let lines: Vec<_> = text
        .rsplit_once("\nCLI\n")
        .unwrap()
        .1
        .lines()
        .map(str::trim)
        .collect();
    let codes = lines
        .iter()
        .find_map(|l| l.strip_prefix("Exit statuses: "))
        .unwrap();
    let codes: Vec<_> = codes
        .split(", ")
        .map(|row| {
            let (number, meaning) = row.split_once(' ').unwrap();
            (number.parse::<i32>().unwrap(), meaning)
        })
        .collect();
    assert_eq!(codes.as_slice(), ba_protocol::error::EXIT_CODES);
    let mut groups = std::collections::BTreeMap::new();
    let categories = registry.by_category();
    for line in &lines {
        if let Some((category, names)) = line.split_once(": ")
            && categories.contains_key(category)
        {
            assert!(
                groups
                    .insert(category, names.split_whitespace().collect::<Vec<_>>())
                    .is_none()
            );
        }
    }
    for (category, specs) in categories {
        assert_eq!(
            groups.get(category.as_str()).unwrap(),
            &specs.iter().map(|s| s.name.as_str()).collect::<Vec<_>>()
        );
    }
    let signatures: Vec<_> = lines
        .iter()
        .filter(|l| {
            l.split_whitespace()
                .next()
                .is_some_and(|n| ba_spec::guide::KEY_COMMANDS.contains(&n))
        })
        .copied()
        .collect();
    let expected: Vec<_> = ba_spec::guide::KEY_COMMANDS
        .iter()
        .map(|name| {
            ba_spec::describe::signature(
                registry.get(name).unwrap(),
                ba_spec::guide::SIGNATURE_BYTES,
            )
        })
        .collect();
    assert_eq!(signatures, expected);
}

#[test]
fn every_config_key_the_guide_names_exists() {
    let keys = config_keys(&SpecRegistry::load_all());
    let text = guide();
    for (at, _) in text.match_indices("config ") {
        let key: String = text[at + "config ".len()..]
            .chars()
            .take_while(|c| c.is_ascii_lowercase() || *c == '_')
            .collect();
        if key.contains('_') {
            assert!(keys.contains(&key), "unknown config key {key}");
        }
    }
}
