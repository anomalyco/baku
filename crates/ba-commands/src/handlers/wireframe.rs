//! The `wireframe` preview preset uses Workbench clay with black object outlines.
//! Restore the original shading on drop, including on setup or render failure.

use super::asset::{
    Handles,
    rna::{Arg, R},
};
use ba_protocol::{CommandError, ErrorCode};

/// A property written for the render and the value it had before.
struct Saved {
    owner: R,
    key: &'static str,
    value: Value,
}

enum Value {
    Str(String),
    Bool(bool),
    Array(Vec<f32>),
}

pub(crate) struct WireframeOverride {
    _handles: Handles,
    saved: Vec<Saved>,
}

fn failed(e: String) -> CommandError {
    CommandError::new(ErrorCode::InternalError, format!("preset wireframe: {e}"))
        .with_hint("Use preset workbench, or render with preset scene.")
}

impl WireframeOverride {
    pub(crate) fn apply() -> Result<Self, CommandError> {
        let mut guard = Self {
            _handles: Handles::acquire().map_err(failed)?,
            saved: Vec::new(),
        };
        // On failure the guard drops here and puts back whatever it already changed.
        guard.setup().map_err(failed)?;
        Ok(guard)
    }

    fn setup(&mut self) -> Result<(), String> {
        let scene = R::context()?.ptr("scene")?;
        let shading = scene.ptr("display")?.ptr("shading")?;
        self.str(shading, "type", "SOLID")?;
        self.str(shading, "light", "STUDIO")?;
        self.str(shading, "color_type", "SINGLE")?;
        self.array(shading, "single_color", &[0.8, 0.8, 0.8])?;
        self.bool(shading, "show_xray", false)?;
        self.bool(shading, "show_shadows", false)?;
        self.bool(shading, "show_cavity", false)?;
        self.bool(shading, "show_object_outline", true)?;
        self.array(shading, "object_outline_color", &[0.0, 0.0, 0.0])?;
        Ok(())
    }

    fn str(&mut self, owner: R, key: &'static str, value: &str) -> Result<(), String> {
        let old = owner.string(key)?;
        owner.set_str(key, value)?;
        self.saved.push(Saved {
            owner,
            key,
            value: Value::Str(old),
        });
        Ok(())
    }

    fn bool(&mut self, owner: R, key: &'static str, value: bool) -> Result<(), String> {
        let old = owner.boolean(key)?;
        owner.set_bool(key, value)?;
        self.saved.push(Saved {
            owner,
            key,
            value: Value::Bool(old),
        });
        Ok(())
    }

    fn array(&mut self, owner: R, key: &'static str, value: &[f32]) -> Result<(), String> {
        let old = owner.array(key)?;
        owner.write(key, Arg::Array(value))?;
        self.saved.push(Saved {
            owner,
            key,
            value: Value::Array(old),
        });
        Ok(())
    }
}

impl Drop for WireframeOverride {
    fn drop(&mut self) {
        // In reverse, so a field written twice ends at its first value.
        for saved in self.saved.drain(..).rev() {
            let _ = match &saved.value {
                Value::Str(v) => saved.owner.set_str(saved.key, v),
                Value::Bool(v) => saved.owner.set_bool(saved.key, *v),
                Value::Array(v) => saved.owner.write(saved.key, Arg::Array(v)),
            };
        }
    }
}
