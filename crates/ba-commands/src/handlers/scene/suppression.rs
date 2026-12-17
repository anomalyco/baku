//! One suppression policy for scene health codes and evaluated lint kinds.
//! Count distinct rows, not per-frame samples, before ranking and escalation.
use super::{health_facts, health_items};
use ba_protocol::CommandError;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(crate) struct Suppression<'a> {
    codes: BTreeSet<&'a str>,
    count: usize,
    matched: BTreeSet<String>,
    report: bool,
}

impl<'a> Suppression<'a> {
    pub fn new(params: &'a Value) -> Self {
        let mut codes: BTreeSet<_> = params["suppress"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let geometry = params["profile"] == "geometry_only";
        if geometry {
            codes.extend([
                "no_material",
                "missing_image",
                "uv_missing",
                "uv_collapsed",
                "uv_flipped",
                "uv_anisotropy",
                "uv_density",
            ]);
        }
        if codes.contains("missing_texture") {
            codes.insert("missing_image");
        }
        Self {
            codes,
            count: 0,
            matched: BTreeSet::new(),
            report: geometry || params.get("suppress").is_some(),
        }
    }

    pub fn keep(&mut self, code: &str) -> bool {
        if !self.codes.contains(code) {
            return true;
        }
        self.count += 1;
        if !self.matched.contains(code) {
            self.matched.insert(code.to_owned());
        }
        false
    }

    /// Material diagnostics live in scene.validate rather than the ranked
    /// spatial findings. Include their actual matches once in an opt-in
    /// receipt, without adding info rows to lint's seams or warning budget.
    pub fn count_materials(
        &mut self,
        engine: &BlenderEngine,
        params: &Value,
    ) -> Result<(), CommandError> {
        if !self.codes.contains("no_material") && !self.codes.contains("missing_image") {
            return Ok(());
        }
        let facts = health_facts(engine, 0)?;
        let objects = params["objects"].as_array();
        for name in health_items(&facts, "no_material") {
            if objects.is_none_or(|names| names.contains(name)) {
                self.keep("no_material");
            }
        }
        for _ in health_items(&facts, "missing_images") {
            self.keep("missing_image");
        }
        Ok(())
    }

    pub fn receipt(self, result: &mut Value) {
        if self.report {
            result["suppressed_count"] = json!(self.count);
            result["suppressed_codes"] = json!(self.matched);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_and_explicit_codes_form_a_union() {
        let params = json!({"profile":"geometry_only","suppress":["uv_missing","seam"]});
        let mut policy = Suppression::new(&params);
        for code in [
            "clipping",
            "near_gap",
            "containment",
            "zero_scale",
            "rig_scale",
            "empty_mesh",
            "degenerate",
            "non_manifold",
        ] {
            assert!(policy.keep(code));
        }
        for code in [
            "uv_missing",
            "seam",
            "uv_missing",
            "no_material",
            "missing_image",
        ] {
            assert!(!policy.keep(code));
        }
        let mut out = json!({});
        policy.receipt(&mut out);
        assert_eq!(
            out,
            json!({"suppressed_count":5,"suppressed_codes":["missing_image","no_material","seam","uv_missing"]})
        );
    }
}
