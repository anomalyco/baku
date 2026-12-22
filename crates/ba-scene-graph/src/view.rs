//! Same read API on persistent CAS, borrowed validation and mapped leases.
//! Numeric streams remain LE even on a big-endian host. Decode a row on
//! demand instead of casting (potentially unaligned) input to native structs.
use crate::{lease::ReadLease, wire::Codec, *};

pub struct MeshView<'a> {
    pub record: MeshRecord,
    pub positions: &'a [[u8; 12]],
    pub indices: &'a [[u8; 12]],
    pub normals: Option<&'a [[u8; 12]]>,
    pub uv: Option<&'a [[u8; 8]]>,
    pub tri_material: &'a [[u8; 4]],
    pub tri_flags: &'a [u8],
    pub slots: &'a [Id],
}
impl MeshView<'_> {
    pub fn position(&self, index: usize) -> Option<[f32; 3]> {
        <[f32; 3]>::decode(self.positions.get(index)?).ok()
    }
    pub fn triangle(&self, index: usize) -> Option<[u32; 3]> {
        <[u32; 3]>::decode(self.indices.get(index)?).ok()
    }
}

// Closed set of validated containers. No public implementation hook that
// could substitute unchecked bytes in a typed accessor.
macro_rules! accessors {
    ($view:ty) => {
        impl $view {
            pub fn root_record(&self) -> Root {
                Root::decode(self.bytes(self.root()).unwrap()).unwrap()
            }
            pub fn entity(&self, id: Id) -> Option<Entity> {
                let pages = self.bytes(self.root_record().pages)?;
                let i = usize::from(id[0]) * 32;
                let dir = self.bytes(H::decode(&pages[i..i + 32]).ok()?)?;
                Entity::decode(self.bytes(slab::lookup(dir, id)?)?).ok()
            }
            pub fn mesh(&self, id: Id) -> Option<MeshRecord> {
                let hash = slab::lookup(self.bytes(self.root_record().geometry)?, id)?;
                MeshRecord::decode(self.bytes(hash)?).ok()
            }
            pub fn mesh_view(&self, id: Id) -> Option<MeshView<'_>> {
                let m = self.mesh(id)?;
                Some(MeshView {
                    positions: self.bytes(m.positions)?.as_chunks().0,
                    indices: self.bytes(m.indices)?.as_chunks().0,
                    normals: self.bytes(m.normals).map(|b| b.as_chunks().0),
                    uv: self.bytes(m.uv).map(|b| b.as_chunks().0),
                    tri_material: self.bytes(m.tri_material)?.as_chunks().0,
                    tri_flags: self.bytes(m.tri_flags)?,
                    slots: self.bytes(m.slots)?.as_chunks().0,
                    record: m,
                })
            }
            pub fn material(&self, id: Id) -> Option<MaterialGraph> {
                let hash = slab::lookup(self.bytes(self.root_record().materials)?, id)?;
                let graph = self.bytes(hash)?;
                let strings = H::decode(graph.get(32..64)?).ok()?;
                MaterialGraph::decode(graph, self.bytes(strings)?).ok()
            }
            pub fn camera(&self, id: Id) -> Option<Camera> {
                let hash = slab::lookup(self.bytes(self.root_record().cameras)?, id)?;
                Camera::decode(self.bytes(hash)?).ok()
            }
            pub fn light(&self, id: Id) -> Option<Light> {
                let hash = slab::lookup(self.bytes(self.root_record().lights)?, id)?;
                Light::decode(self.bytes(hash)?).ok()
            }
            pub fn world(&self) -> World {
                World::decode(self.bytes(self.root_record().world).unwrap()).unwrap()
            }
            pub fn render_settings(&self) -> RenderSettings {
                RenderSettings::decode(self.bytes(self.root_record().render).unwrap()).unwrap()
            }
            pub fn color_config(&self) -> ColorConfig {
                ColorConfig::decode(self.bytes(self.root_record().color).unwrap()).unwrap()
            }
            pub fn asset(&self, id: Id) -> Option<&[u8]> {
                self.bytes(slab::lookup(self.bytes(self.root_record().assets)?, id)?)
            }
        }
    };
}
accessors!(Snapshot);
accessors!(Validated<'_>);
accessors!(ReadLease);

impl Snapshot {
    /// Re-tag the same immutable payload and graph at a new revision in O(1).
    pub fn with_revision(&self, revision: u64) -> Result<Snapshot, Error> {
        let (snapshot, _, _) = self.apply(revision, &[])?;
        Ok(snapshot)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Scene, Slab, Validated};

    #[test]
    fn with_revision_shares_slabs_and_validates() {
        let original = Scene::default().build().expect("empty scene");
        let retagged = original.with_revision(42).expect("retag");
        assert_eq!(retagged.revision(), 42);
        assert_eq!(retagged.root(), original.root());
        assert_eq!(retagged.slabs().len(), original.slabs().len());
        for (a, b) in original.slabs().zip(retagged.slabs()) {
            assert_eq!(a.entry, b.entry);
            assert!(std::ptr::eq(a.bytes().as_ptr(), b.bytes().as_ptr()));
        }
        let descriptor = retagged.descriptor();
        let validated = Validated::new(&descriptor, retagged.slabs().map(Slab::bytes))
            .expect("retagged descriptor validates");
        assert_eq!(validated.revision(), 42);
        assert_ne!(descriptor, original.descriptor());
    }
}
