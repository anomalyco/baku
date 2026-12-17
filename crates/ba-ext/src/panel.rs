//! A closed vocabulary of display data and named operations. No renderer callbacks.
use crate::{
    error::{ExtError, ExtErrorCode, ExtResult},
    manifest::OperationSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_PANEL_BYTES: usize = 256 * 1024;
pub const SCHEMA: &str = "baku.panel/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelSpec {
    pub schema: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    pub state_op: String,
    #[serde(default)]
    pub actions: Vec<String>,
}
fn text(s: &str) -> bool {
    !s.trim().is_empty() && !s.chars().any(char::is_control)
}
fn token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}
impl PanelSpec {
    pub fn validate(&self, ops: &BTreeMap<String, OperationSpec>) -> ExtResult<()> {
        let mut names = BTreeSet::new();
        if self.schema != SCHEMA
            || !text(&self.title)
            || self.title.len() > 48
            || self
                .icon
                .as_deref()
                .is_some_and(|s| !token(s) || s.len() > 48)
            || !ops.get(&self.state_op).is_some_and(|op| {
                op.effects
                    .iter()
                    .all(|s| matches!(s.as_str(), "read" | "read?"))
            })
            || !self
                .actions
                .iter()
                .all(|s| ops.contains_key(s) && names.insert(s))
        {
            return Err(ExtError::new(
                ExtErrorCode::InvalidManifest,
                "invalid panel metadata, read-only state operation or actions",
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Panel {
    schema: String,
    sections: Vec<Section>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Section {
    id: String,
    title: String,
    #[serde(default, rename = "collapsible")]
    _collapsible: bool,
    controls: Vec<Control>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    value: String,
    label: String,
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Control {
    Slider {
        id: String,
        label: String,
        op: String,
        param: String,
        value: f64,
        min: f64,
        max: f64,
        step: f64,
        unit: Option<String>,
    },
    Toggle {
        id: String,
        label: String,
        op: String,
        param: String,
        #[serde(rename = "value")]
        _value: bool,
    },
    Select {
        id: String,
        label: String,
        op: String,
        param: String,
        value: String,
        options: Vec<Choice>,
    },
    Color {
        id: String,
        label: String,
        op: String,
        param: String,
        value: [f64; 3],
    },
    Button {
        id: String,
        label: String,
        op: String,
        #[serde(rename = "input")]
        _input: Option<serde_json::Map<String, Value>>,
    },
    Readonly {
        id: String,
        label: String,
        value: Value,
    },
}
fn invalid() -> ExtError {
    ExtError::new(
        ExtErrorCode::ValidationError,
        "invalid baku.panel/1 response",
    )
}
pub fn validate_panel(spec: &PanelSpec, value: &Value) -> ExtResult<()> {
    let bytes = serde_json::to_vec(value).map_err(|_| invalid())?;
    if bytes.len() > MAX_PANEL_BYTES {
        return Err(invalid());
    }
    let panel: Panel = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    if panel.schema != SCHEMA {
        return Err(invalid());
    }
    let mut ids = BTreeSet::new();
    for section in panel.sections {
        if !token(&section.id) || !text(&section.title) || !ids.insert(section.id) {
            return Err(invalid());
        }
        for c in section.controls {
            let (id, label, op, param) = match c {
                Control::Slider {
                    id,
                    label,
                    op,
                    param,
                    value,
                    min,
                    max,
                    step,
                    unit,
                } if min <= value
                    && value <= max
                    && min < max
                    && step > 0.
                    && unit.as_deref().is_none_or(text) =>
                {
                    (id, label, Some(op), Some(param))
                }
                Control::Toggle {
                    id,
                    label,
                    op,
                    param,
                    ..
                } => (id, label, Some(op), Some(param)),
                Control::Color {
                    id,
                    label,
                    op,
                    param,
                    value,
                } if value.iter().all(|x| (0.0..=1.0).contains(x)) => {
                    (id, label, Some(op), Some(param))
                }
                Control::Select {
                    id,
                    label,
                    op,
                    param,
                    value,
                    options,
                } if options.iter().any(|o| o.value == value) && {
                    let mut choices = BTreeSet::new();
                    options
                        .iter()
                        .all(|o| text(&o.label) && text(&o.value) && choices.insert(&o.value))
                } =>
                {
                    (id, label, Some(op), Some(param))
                }
                Control::Button { id, label, op, .. } => (id, label, Some(op), None),
                Control::Readonly { id, label, value }
                    if !value.is_object()
                        && !value.is_array()
                        && value
                            .as_str()
                            .is_none_or(|v| !v.chars().any(char::is_control)) =>
                {
                    (id, label, None, None)
                }
                _ => return Err(invalid()),
            };
            if !token(&id)
                || !text(&label)
                || !ids.insert(id)
                || op.is_some_and(|o| !spec.actions.contains(&o))
                || param.as_deref().is_some_and(|s| !token(s))
            {
                return Err(invalid());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn spec() -> PanelSpec {
        serde_json::from_value(
            json!({"schema":SCHEMA,"title":"Demo","state_op":"read","actions":["set"]}),
        )
        .unwrap()
    }
    #[test]
    fn metadata_requires_pure_op_and_known_actions() {
        let op = |effects: Vec<&str>| {
            serde_json::from_value(
                json!({"entry":"main.js#run","schema":"s.json","effects":effects}),
            )
            .unwrap()
        };
        let mut ops = BTreeMap::from([
            ("read".into(), op(vec!["read"])),
            ("set".into(), op(vec!["scene"])),
        ]);
        let mut p = spec();
        p.validate(&ops).unwrap();
        p.title = "a".repeat(49);
        assert!(p.validate(&ops).is_err());
        ops.insert("read".into(), op(vec!["read", "scene?"]));
        assert!(spec().validate(&ops).is_err());
        ops.remove("read");
        assert!(spec().validate(&ops).is_err());
        ops.insert("read".into(), op(vec![]));
        ops.remove("set");
        assert!(spec().validate(&ops).is_err());
    }
    #[test]
    fn closed_controls_and_bounded_response() {
        let tree = json!({"schema":SCHEMA,"sections":[{"id":"s","title":"Demo","collapsible":true,"controls":[
            {"type":"slider","id":"a","label":"A","op":"set","param":"x","value":1,"min":0,"max":2,"step":0.5,"unit":"m"},
            {"type":"toggle","id":"b","label":"B","op":"set","param":"b","value":false},
            {"type":"select","id":"c","label":"C","op":"set","param":"c","value":"x","options":[{"value":"x","label":"X"}]},
            {"type":"color","id":"d","label":"D","op":"set","param":"d","value":[0,0.5,1]},
            {"type":"button","id":"e","label":"E","op":"set","input":{"x":1}},
            {"type":"readonly","id":"f","label":"F","value":true}
        ]}]});
        validate_panel(&spec(), &tree).unwrap();
        for (i, k, v) in [
            (0, "step", json!(0)),
            (1, "op", json!("no")),
            (2, "options", json!([])),
            (3, "value", json!([1, 2])),
            (4, "id", json!("a")),
            (5, "label", json!("z".repeat(MAX_PANEL_BYTES))),
            (0, "html", json!("x")),
            (4, "script", json!("x")),
            (5, "url", json!("x")),
        ] {
            let mut bad = tree.clone();
            bad["sections"][0]["controls"][i][k] = v;
            assert!(validate_panel(&spec(), &bad).is_err(), "{k}");
        }
    }
}
