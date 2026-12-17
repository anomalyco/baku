//! Scope render visibility to the local render, including partial setup failures.
use super::{invalid, wildcard_match};
use crate::handlers::asset::{Handles, action_fcurves, rna::R};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;

fn geometry(kind: &str) -> bool {
    matches!(
        kind,
        "MESH"
            | "CURVE"
            | "CURVES"
            | "SURFACE"
            | "FONT"
            | "VOLUME"
            | "META"
            | "GPENCIL"
            | "GREASEPENCIL"
            | "POINTCLOUD"
    )
}

fn select(patterns: &[Value], objects: &[(String, bool)]) -> Result<Vec<bool>, CommandError> {
    let mut selected = vec![false; objects.len()];
    let missing = |what: &str| {
        invalid(
            format!("isolate: {what}"),
            format!(
                "Choose render geometry by name or * / ? pattern. Available objects: {}",
                objects
                    .iter()
                    .take(64)
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    };
    for pattern in patterns {
        let pattern = pattern
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| missing("expected nonempty names"))?;
        let mut found = false;
        for ((name, geometry), keep) in objects.iter().zip(&mut selected) {
            if wildcard_match(pattern, name) {
                found = true;
                *keep |= geometry;
            }
        }
        if !found && !pattern.contains(['*', '?']) {
            return Err(missing(&format!("no scene object named '{pattern}'")));
        }
    }
    if !selected.contains(&true) {
        return Err(missing("no matching geometry"));
    }
    Ok(selected)
}

fn failed(why: String) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, format!("Render isolation: {why}"))
}

pub(super) struct IsolateGuard {
    previous: Vec<(R, bool)>,
    muted: Vec<R>,
    pub targets: Vec<String>,
    _handles: Handles,
}

impl IsolateGuard {
    pub fn apply(params: &Value) -> Result<Option<Self>, CommandError> {
        let Some(patterns) = params.get("isolate") else {
            return Ok(None);
        };
        let patterns = patterns
            .as_array()
            .ok_or_else(|| invalid("Expected an isolate array", "Pass isolate:[\"Cube\"]."))?;
        let handles = Handles::acquire().map_err(failed)?;
        let objects = R::context()
            .and_then(|c| c.ptr("scene")?.ptr("objects")?.items())
            .map_err(failed)?;
        let names = objects
            .iter()
            .map(|ob| Ok((ob.string("name")?, geometry(&ob.string("type")?))))
            .collect::<Result<Vec<_>, String>>()
            .map_err(failed)?;
        let selected = select(patterns, &names)?;
        let mut guard = Self {
            previous: Vec::new(),
            muted: Vec::new(),
            targets: Vec::new(),
            _handles: handles,
        };
        for ((ob, (name, geometry)), keep) in objects.into_iter().zip(names).zip(selected) {
            if !geometry {
                continue;
            }
            if keep {
                guard.targets.push(name);
            }
            let hidden = ob.boolean("hide_render").map_err(failed)?;
            guard.previous.push((ob, hidden));
            guard.pause_visibility(ob).map_err(failed)?;
            if hidden == keep {
                ob.set_bool("hide_render", !keep).map_err(failed)?;
            }
        }
        if crate::handlers::jobs::is_cancelled() {
            return Err(super::cancelled_render());
        }
        blender_sys::rna::sync(false);
        Ok(Some(guard))
    }

    // A render evaluates the frame again. Without this a keyed hide_render
    // can reveal an excluded mesh even when the command never changes frame.
    fn pause_visibility(&mut self, ob: R) -> Result<(), String> {
        let Some(anim) = ob.opt("animation_data")? else {
            return Ok(());
        };
        let mut curves = anim.ptr("drivers")?.items()?;
        let mut sources = vec![anim];
        for track in anim.ptr("nla_tracks")?.items()? {
            sources.extend(track.ptr("strips")?.items()?);
        }
        for source in sources {
            if let Some(action) = source.opt("action")? {
                curves
                    .extend(action_fcurves(action, source.opt("action_slot")?).unwrap_or_default());
            }
        }
        for curve in curves {
            if curve.string("data_path")? == "hide_render" && !curve.boolean("mute")? {
                self.muted.push(curve);
                curve.set_bool("mute", true)?;
            }
        }
        Ok(())
    }
}

impl Drop for IsolateGuard {
    fn drop(&mut self) {
        for (ob, hidden) in self.previous.drain(..).rev() {
            if ob.boolean("hide_render") != Ok(hidden)
                && let Err(e) = ob.set_bool("hide_render", hidden)
            {
                eprintln!("[baku] restoring render visibility: {e}");
            }
        }
        for curve in self.muted.drain(..).rev() {
            if let Err(e) = curve.set_bool("mute", false) {
                eprintln!("[baku] restoring render visibility animation: {e}");
            }
        }
        blender_sys::rna::sync(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matching_is_a_union_but_misspelled_literals_always_fail() {
        let names = [
            ("A1".into(), true),
            ("A2".into(), true),
            ("Cam".into(), false),
        ];
        assert_eq!(
            select(&[json!("A?"), json!("A1")], &names).unwrap(),
            [true, true, false]
        );
        for patterns in [
            vec![json!("A*"), json!("bad")],
            vec![json!("Z*")],
            vec![json!("Cam")],
            vec![],
        ] {
            assert!(
                select(&patterns, &names)
                    .unwrap_err()
                    .fix_hint
                    .unwrap()
                    .contains("A2")
            );
        }
        for kind in ["LIGHT", "CAMERA", "EMPTY", "ARMATURE"] {
            assert!(!geometry(kind));
        }
    }
}
