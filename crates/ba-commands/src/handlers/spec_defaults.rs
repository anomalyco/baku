//! Every documented default of a timeout, limit, cap or budget parameter is the value the
//! handler applies when the parameter is omitted. Driven by the spec registry: a parameter
//! whose name says timeout/limit/max/budget and whose schema has a `default` (or whose
//! description says it defaults to `config.<key>`) must have a resolver here, so a new
//! parameter fails until its default is checked. Each resolver calls the code the handler
//! itself uses with the parameter left out; config.set's documented defaults are checked
//! against `BaConfig::default()`.

use super::jobs;
use crate::native_core_ops::scene::lint as spatial;
use crate::native_script_ops as script;
use ba_core::schema_oracle as schema;
use ba_protocol::BaConfig;
use ba_spec::specs::all_specs;
use serde_json::{Value, json};

/// The value \`command\` applies for \`param\` when it is omitted, under \`config\`.
fn effective_default(command: &str, param: &str, config: &BaConfig) -> Option<Value> {
    let none = json!({});
    Some(match (command, param) {
        // Compare the shortest round-trippable decimal, not a widened f32.
        ("bake.maps", "max_ray_distance") => {
            let distance = ba_bake_gpu::Settings::default().max_ray_distance;
            serde_json::from_str(&distance.to_string()).unwrap()
        }
        ("job.list", "limit") => json!(jobs::JobFilter::from_params(&none).limit),
        ("schema.search", "limit") => json!(schema::search_limit(&none).unwrap()),
        ("scene.lint", "rig_max_influences") => json!(spatial::MAX_INFLUENCES),
        ("scene.lint", "rig_max_area_ratio") => json!(spatial::MAX_AREA_RATIO),
        ("scene.lint", "rig_max_edge_strain") => json!(spatial::MAX_EDGE_STRAIN),
        ("script.run", "timeout_ms") => json!(script::timeout_ms(&none, config)),
        ("script.run", "max_heap_mb") => json!(script::max_heap_mb(&none)),
        ("script.run", "max_result_mb") => json!(script::max_result_mb(&none)),
        ("script.run", "max_objects") => json!(script::max_objects(&none)),
        ("script.run", "max_strings") => json!(script::max_strings(&none)),
        ("script.run", "max_array_length") => json!(script::max_array_length(&none)),
        ("script.run", "max_output_bytes") => json!(script::max_output_bytes(&none)),
        _ => return None,
    })
}

/// The key of "defaults to config.<key>" in a description.
fn config_key(description: &str) -> Option<String> {
    let (_, rest) = description.split_once("efaults to config.")?;
    let key: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!key.is_empty()).then_some(key)
}

fn documented(name: &str) -> bool {
    ["timeout", "limit", "max", "budget"]
        .iter()
        .any(|word| name.contains(word))
}

#[test]
fn documented_defaults_are_the_applied_defaults() {
    let defaults = serde_json::to_value(BaConfig::default()).unwrap();
    let mut checked = 0;
    let mut problems = Vec::new();
    for spec in all_specs() {
        let Some(properties) = spec.params_schema["properties"].as_object() else {
            continue;
        };
        for (param, schema) in properties {
            if spec.name == "config.set" {
                // config.set takes each config key as a parameter (next to its own persist and
                // apply_engine), documenting the built-in default.
                if defaults.get(param).is_some()
                    && let Some(default) = schema.get("default")
                {
                    checked += 1;
                    if defaults.get(param) != Some(default) {
                        problems.push(format!(
                            "config.set {param}: documents {default}, BaConfig::default() has {:?}",
                            defaults.get(param)
                        ));
                    }
                }
                continue;
            }
            let description = schema["description"].as_str().unwrap_or_default();
            let from_config = config_key(description);
            if !documented(param) || (schema.get("default").is_none() && from_config.is_none()) {
                continue;
            }
            checked += 1;
            let Some(applied) = effective_default(&spec.name, param, &BaConfig::default()) else {
                problems.push(format!(
                    "{} {param}: documented default without a resolver in spec_defaults.rs",
                    spec.name
                ));
                continue;
            };
            if let Some(default) = schema.get("default")
                && applied.as_f64() != default.as_f64()
            {
                problems.push(format!(
                    "{} {param}: documents {default}, applies {applied}",
                    spec.name
                ));
            }
            if let Some(key) = from_config {
                // A non-default config value must flow through.
                let mut config = serde_json::to_value(BaConfig::default()).unwrap();
                config[&key] = json!(4321);
                let config: BaConfig = serde_json::from_value(config).unwrap();
                let applied = effective_default(&spec.name, param, &config);
                if applied != Some(json!(4321)) {
                    problems.push(format!(
                        "{} {param}: documents config.{key}, applies {applied:?} with config.{key}=4321",
                        spec.name
                    ));
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(checked >= 7, "only {checked} documented defaults found");
}
