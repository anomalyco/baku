//! Which objects a light reaches and which cast its shadows.
use super::{Handle, Kind, NativeEngine, Result, ShimError};

/// The two halves of light linking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightLink {
    /// The objects the light shines on.
    Receivers,
    /// The objects that cast a shadow in its light.
    Blockers,
}

impl LightLink {
    pub(crate) fn field(self) -> &'static str {
        match self {
            Self::Receivers => "receiver_collection",
            Self::Blockers => "blocker_collection",
        }
    }
}

impl NativeEngine {
    /// Links `light` to `objects` alone, or with `exclude` to everything but them, in place
    /// of what it was linked to. Excluding nothing links it to everything again.
    ///
    /// As in Blender, the objects sit in a collection of their own, "Receivers for Key" or
    /// "Blockers for Key", outside every scene. A collection the light was given by other
    /// means is let go and stays as it is.
    pub fn link_light(
        &mut self,
        light: Handle,
        link: LightLink,
        objects: &[Handle],
        exclude: bool,
    ) -> Result<()> {
        if objects.is_empty() && !exclude {
            return Err(ShimError::invalid(
                "a light needs an object to be linked to",
            ));
        }
        let field = link.field();
        let mut wanted: Vec<_> = (objects.iter())
            .map(|object| (object.old(), i64::from(exclude)))
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let old = self.ptr(light, field)?;
        if self.linked_to(old)? == wanted {
            return Ok(());
        }
        self.transaction(|engine| {
            engine.set_ptr(light, field, None)?;
            let prefix = format!("{link:?} for ");
            if let Some(old) = old
                && engine
                    .get_json(old, "name")?
                    .as_str()
                    .is_some_and(|n| n.starts_with(&prefix))
                && engine.get_json(old, "users")? == 0
            {
                engine.remove(old)?;
            }
            if wanted.is_empty() {
                return Ok(());
            }
            let name = engine.get_json(light, "name")?;
            let name = format!("{prefix}{}", name.as_str().unwrap_or_default());
            let collection = engine.create(Kind::Collection, &name)?;
            engine.edit(|e| {
                for &(object, state) in &wanted {
                    let item = e.add(collection.old(), "CollectionObject", 1)?;
                    e.ptr(item, "ob", object)?;
                    e.int(item, "light_linking.link_state", state)?;
                    e.push(collection.key, "gobject", item)?;
                    e.note_collection_link_added(collection.key, item.old(), object);
                }
                Ok(())
            })?;
            engine.set_ptr(light, field, Some(collection))?;
            crate::blend_bridge::check_light_links(engine.document()).map_err(ShimError::invalid)
        })
    }

    /// The objects right in a linking collection with their states, in order. A collection
    /// that holds others matches no list.
    fn linked_to(&self, collection: Option<Handle>) -> Result<Vec<(u64, i64)>> {
        let Some(collection) = collection else {
            return Ok(Vec::new());
        };
        let value = self.value(collection)?;
        let mut linked: Vec<_> = (value.list("gobject"))
            .map(|item| (item.ptr("ob"), item.int("light_linking.link_state")))
            .chain(
                value
                    .list("children")
                    .map(|child| (0, child.int("light_linking.link_state"))),
            )
            .collect();
        linked.sort_unstable();
        // An empty collection links to everything too, but is not the same as none.
        if linked.is_empty() {
            linked.push((0, 0));
        }
        Ok(linked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn members(
        engine: &NativeEngine,
        light: Handle,
        link: LightLink,
    ) -> Option<(String, Vec<(String, i64)>)> {
        let collection = engine.ptr(light, link.field()).unwrap()?;
        let value = engine.value(collection).unwrap();
        let mut items: Vec<_> = (value.list("gobject"))
            .map(|item| {
                let object = item.follow("ob").unwrap();
                (
                    object.id_name().to_owned(),
                    item.int("light_linking.link_state"),
                )
            })
            .collect();
        items.sort();
        Some((value.id_name().to_owned(), items))
    }

    #[test]
    fn a_light_is_linked_to_objects_and_back_to_everything() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let light = engine.create(Kind::Object, "Key")?;
        let objects: Vec<_> = (["A", "B", "C"].iter())
            .map(|name| engine.create(Kind::Object, name))
            .collect::<Result<_>>()?;
        let collections = |engine: &NativeEngine| engine.document().ids("GR").count();
        let before = collections(&engine);

        assert!(
            engine
                .link_light(light, LightLink::Receivers, &[], false)
                .is_err()
        );
        engine.link_light(light, LightLink::Receivers, &objects[..2], false)?;
        let named = |name: &str, items: &[(&str, i64)]| {
            Some((
                name.to_owned(),
                items.iter().map(|&(n, s)| (n.to_owned(), s)).collect(),
            ))
        };
        assert_eq!(
            members(&engine, light, LightLink::Receivers),
            named("Receivers for Key", &[("A", 0), ("B", 0)])
        );
        assert_eq!(members(&engine, light, LightLink::Blockers), None);
        assert_eq!(collections(&engine), before + 1);
        // The same again, in another order and twice over, changes nothing.
        let saved = engine.exact_save().to_vec();
        engine.link_light(
            light,
            LightLink::Receivers,
            &[objects[1], objects[0], objects[1]],
            false,
        )?;
        assert_eq!(engine.exact_save(), saved);

        engine.link_light(light, LightLink::Receivers, &objects[2..], true)?;
        engine.link_light(light, LightLink::Blockers, &objects[..1], true)?;
        assert_eq!(collections(&engine), before + 2);
        let opened = NativeEngine::from_bytes(engine.exact_save())?;
        for engine in [&engine, &opened] {
            let light = engine.find(Kind::Object, "Key")?;
            assert_eq!(
                members(engine, light, LightLink::Receivers),
                named("Receivers for Key", &[("C", 1)])
            );
            assert_eq!(
                members(engine, light, LightLink::Blockers),
                named("Blockers for Key", &[("A", 1)])
            );
        }
        for link in [LightLink::Receivers, LightLink::Blockers] {
            engine.link_light(light, link, &[], true)?;
            assert_eq!(members(&engine, light, link), None);
        }
        assert_eq!(collections(&engine), before);
        Ok(())
    }

    #[test]
    fn a_collection_from_elsewhere_is_left_alone() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let light = engine.create(Kind::Object, "Key")?;
        let object = engine.create(Kind::Object, "A")?;
        let props = engine.create(Kind::Collection, "Props")?;
        engine.link_object(props, object)?;
        engine.set_ptr(light, "receiver_collection", Some(props))?;
        engine.link_light(light, LightLink::Receivers, &[object], true)?;
        assert_eq!(engine.get_json(props, "name")?, json!("Props"));
        assert_eq!(engine.value(props)?.list("gobject").count(), 1);
        Ok(())
    }

    #[test]
    fn more_links_than_the_renderer_takes_are_refused() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let objects: Vec<_> = (0..65)
            .map(|i| engine.create(Kind::Object, &format!("Object{i}")))
            .collect::<Result<_>>()?;
        for (i, &light) in objects[..64].iter().enumerate() {
            let result = engine.link_light(light, LightLink::Receivers, &[objects[i + 1]], false);
            // Every object here is in a set of its own, of which there are 63.
            assert_eq!(result.is_ok(), i < 63, "{i}: {result:?}");
        }
        assert_eq!(engine.ptr(objects[63], "receiver_collection")?, None);
        engine.link_light(objects[63], LightLink::Receivers, &[objects[1]], false)?;
        assert!(
            engine
                .link_light(objects[64], LightLink::Receivers, &[objects[1]], false)
                .is_err()
        );
        Ok(())
    }
}
