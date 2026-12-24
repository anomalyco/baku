//! Owned references for `D` / `C` host bindings. Unlike the old FFI values,
//! these can be kept across calls; records are checked against the document
//! each time the caller dereferences them.
use super::{Handle, Kind, NativeEngine, Result, ShimError};
use glam::{Mat4, Vec4};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RnaRef {
    Data,
    Context,
    Record(Handle),
    Ids(Kind),
    Children(Handle, String),
    Selected,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RnaValue {
    Ref(RnaRef),
    Value(Value),
}

impl RnaRef {
    pub fn root(index: i32) -> Result<Self> {
        match index {
            0 => Ok(Self::Data),
            1 => Ok(Self::Context),
            _ => Err(ShimError::invalid("expected data or context")),
        }
    }
    pub fn items(&self, engine: &NativeEngine) -> Result<Vec<Handle>> {
        match self {
            Self::Ids(k) => Ok(engine.items(*k)),
            Self::Children(h, key) => engine.collection_items(*h, key),
            Self::Selected => engine.selected_objects(),
            _ => Err(ShimError::invalid("not an RNA collection")),
        }
    }
    pub fn at(&self, engine: &NativeEngine, index: usize) -> Result<Handle> {
        self.items(engine)?
            .get(index)
            .copied()
            .ok_or_else(|| ShimError::range("collection index out of bounds"))
    }
    pub fn named(&self, engine: &NativeEngine, name: &str) -> Result<Option<Handle>> {
        let mut linked = None;
        for h in self.items(engine)? {
            let v = engine.live_value(h)?;
            let is_id = v.field("id.name").is_some();
            let label = if v.ty() == "LayerCollection" {
                v.follow("collection").map(|c| c.id_name()).unwrap_or("")
            } else if is_id {
                v.id_name()
            } else {
                v.string("name")
            };
            if label == name {
                if !is_id || v.ptr("id.lib") == 0 {
                    return Ok(Some(h));
                }
                if linked.is_none() {
                    linked = Some(h);
                }
            }
        }
        Ok(linked)
    }
    pub fn get(&self, engine: &NativeEngine, key: &str) -> Result<RnaValue> {
        use RnaValue::{Ref, Value as Json};
        let ptr = |h: Option<Handle>| h.map_or(Json(Value::Null), |h| Ref(Self::Record(h)));
        match self {
            Self::Data if key == "filepath" => Ok(Json(engine.file_path().into())),
            Self::Data => {
                let kind = match key {
                    "scenes" => Kind::Scene,
                    "objects" => Kind::Object,
                    "meshes" => Kind::Mesh,
                    "materials" => Kind::Material,
                    "node_groups" => Kind::ShaderNodeTree,
                    "cameras" => Kind::Camera,
                    "lights" => Kind::Light,
                    "collections" => Kind::Collection,
                    "armatures" => Kind::Armature,
                    "actions" => Kind::Action,
                    "images" => Kind::Image,
                    "worlds" => Kind::World,
                    "texts" => Kind::Text,
                    "fonts" => Kind::Font,
                    "volumes" => Kind::Volume,
                    "hair_curves" => Kind::Curves,
                    "shape_keys" => Kind::ShapeKey,
                    "libraries" => Kind::Library,
                    _ => return Err(ShimError::missing(key)),
                };
                Ok(Ref(Self::Ids(kind)))
            }
            Self::Context => match key {
                "scene" => Ok(ptr(Some(engine.active_scene()?))),
                "view_layer" => Ok(ptr(Some(engine.view_layer()?))),
                "tool_settings" => Ok(ptr(engine.ptr(engine.active_scene()?, "tool_settings")?)),
                "object" | "active_object" => Ok(ptr(engine.active_object())),
                "selected_objects" => Ok(Ref(Self::Selected)),
                "collection" => Ok(ptr(engine.ptr(engine.active_scene()?, "master_collection")?)),
                "layer_collection" => Ok(ptr(
                    engine.ptr(engine.view_layer()?, "active_layer_collection")?,
                )),
                _ => Err(ShimError::missing(key)),
            },
            Self::Record(h) => {
                engine.live_value(*h)?;
                if let Ok(value) = engine.ptr(*h, key) {
                    return Ok(ptr(value));
                }
                if engine.collection_items(*h, key).is_ok() {
                    return Ok(Ref(Self::Children(*h, key.to_owned())));
                }
                Ok(Json(engine.get_json(*h, key)?))
            }
            _ => Err(ShimError::invalid("expected an RNA record")),
        }
    }
    pub fn set(&self, engine: &mut NativeEngine, key: &str, value: RnaValue) -> Result<()> {
        let Self::Record(owner) = self else {
            return Err(ShimError::read_only(key));
        };
        match value {
            RnaValue::Ref(Self::Record(target)) => engine.set_ptr(*owner, key, Some(target)),
            RnaValue::Ref(_) => Err(ShimError::value("expected a record pointer")),
            RnaValue::Value(Value::Null) if engine.ptr(*owner, key).is_ok() => {
                engine.set_ptr(*owner, key, None)
            }
            RnaValue::Value(v) => engine.set_json(*owner, key, v),
        }
    }
    pub fn link(&self, engine: &mut NativeEngine, child: Handle) -> Result<()> {
        match self {
            Self::Children(parent, key) if key == "objects" => engine.link_object(*parent, child),
            Self::Children(parent, key) if key == "children" => engine.link_child(*parent, child),
            Self::Children(parent, key) if key == "materials" => {
                engine.append_material(*parent, child)
            }
            _ => Err(ShimError::invalid("expected a linkable collection")),
        }
    }
    pub fn unlink(&self, engine: &mut NativeEngine, child: Handle) -> Result<()> {
        match self {
            Self::Children(parent, key) if key == "objects" => engine.unlink_object(*parent, child),
            Self::Children(parent, key) if key == "children" => engine.unlink_child(*parent, child),
            _ => Err(ShimError::invalid("expected a linkable collection")),
        }
    }
}

impl NativeEngine {
    /// Blender's column-major, OpenGL clip-space camera projection. `size`
    /// is the requested output resolution; pixel aspect is independent.
    pub fn camera_projection(
        &self,
        object: Handle,
        size: [u32; 2],
        aspect: [f32; 2],
    ) -> Result<Mat4> {
        if self.kind(object)? != Kind::Object {
            return Err(ShimError::value("expected a camera object"));
        }
        if size.contains(&0) || !aspect.iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(ShimError::range("invalid camera viewport"));
        }
        let graph = self.snapshot();
        let id = self
            .doc
            .evaluated()
            .object_id_by_old(object.old())
            .ok_or_else(|| ShimError::missing("camera outside scene"))?;
        let c = graph
            .camera(id)
            .ok_or_else(|| ShimError::missing("object has no evaluated camera"))?;
        let ratio = (size[0] as f32 * aspect[0]) / (size[1] as f32 * aspect[1]);
        let horizontal = c.fit == 1 || (c.fit == 0 && ratio >= 1.);
        let near = c.near;
        let far = c.far;
        let span = match c.projection {
            1 => {
                near * (if c.fit == 2 {
                    c.sensor_y_mm
                } else {
                    c.sensor_x_mm
                }) / c.lens_mm
            }
            2 => c.ortho_scale,
            _ => return Err(ShimError::unsupported("nonlinear projection")),
        };
        let (width, height) = if horizontal {
            (span, span / ratio)
        } else {
            (span * ratio, span)
        };
        let x = 2. * c.shift_x * span / width;
        let y = 2. * c.shift_y * span / height;
        let depth = far - near;
        let projection = if c.projection == 1 {
            Mat4::from_cols(
                Vec4::X * (2. * near / width),
                Vec4::Y * (2. * near / height),
                Vec4::new(x, y, -(far + near) / depth, -1.),
                Vec4::new(0., 0., -2. * far * near / depth, 0.),
            )
        } else {
            Mat4::from_cols(
                Vec4::X * (2. / width),
                Vec4::Y * (2. / height),
                Vec4::Z * (-2. / depth),
                Vec4::new(-x, -y, -(far + near) / depth, 1.),
            )
        };
        if !projection.is_finite() {
            return Err(ShimError::value("invalid camera optics"));
        }
        Ok(projection)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ResetSpec;
    #[test]
    fn roots_resolve_and_camera_projects_center() -> Result<()> {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let engine = NativeEngine::from_bytes(&bytes)?;
        let RnaValue::Ref(objects) = RnaRef::root(0)?.get(&engine, "objects")? else {
            unreachable!()
        };
        let camera = objects.named(&engine, "Camera")?.unwrap();
        let p = engine.camera_projection(camera, [1920, 1080], [1., 1.])?;
        let projected = p * Vec4::new(0., 0., -2., 1.);
        assert_eq!([projected.x, projected.y], [0., 0.]);
        assert!((projected.z / projected.w).abs() < 1.);
        assert_eq!(
            RnaRef::Context.get(&engine, "scene")?,
            RnaValue::Ref(RnaRef::Record(engine.active_scene()?))
        );
        Ok(())
    }
}
