//! Explicit write sets. Keyframes are authoring hints in reserved instance
//! attributes, not shutter-relative motion blur samples.
use super::*;

#[derive(Clone, Debug)]
pub enum FieldEdit {
    Transform(Id, Affine),
    Mesh(Id, Id),
    Visibility(Id, u32),
    Material(Id, Id),
    Lens(Id, f32),
    Energy(Id, f32),
    Attribute(Id, String, f32),
    Keyframe(Id, i32, Affine),
    AddMaterial(Id, [f32; 3]),
    Name(Id, String),
}

impl FieldEdit {
    pub fn id(&self) -> Id {
        use FieldEdit::*;
        match self {
            Transform(id, _)
            | Mesh(id, _)
            | Visibility(id, _)
            | Material(id, _)
            | Lens(id, _)
            | Energy(id, _)
            | Attribute(id, ..)
            | Keyframe(id, ..)
            | AddMaterial(id, _)
            | Name(id, _) => *id,
        }
    }
    pub fn field(&self) -> String {
        use FieldEdit::*;
        match self {
            Transform(..) => "transform",
            Mesh(..) => "mesh",
            Visibility(..) => "visibility",
            Material(..) => "material",
            Lens(..) => "lens",
            Energy(..) => "energy",
            Attribute(_, name, _) => return format!("attributes.{name}"),
            Keyframe(_, frame, _) => return format!("keyframe.{frame}"),
            AddMaterial(..) => "material_add",
            Name(..) => "name",
        }
        .into()
    }
}

fn directory(r: &Resources, h: H) -> Result<Directory, Error> {
    let mut data = r.get(h);
    let mut dir = Directory::new();
    while !data.is_empty() {
        dir.insert(Id::read(&mut data)?, H::read(&mut data)?);
    }
    Ok(dir)
}

const KEY: &str = "baku.keyframe.";

impl Snapshot {
    fn attr(&self, id: Id, name: &str, format: u16) -> Option<&[u8]> {
        let h = self.entity(id)?.attrs;
        let mut data = self.bytes(h)?;
        while !data.is_empty() {
            let a = Attribute::read(&mut data).ok()?;
            if a.format == format && self.bytes(a.name)?.get(8..)? == name.as_bytes() {
                return self.bytes(a.data);
            }
        }
        None
    }
    pub fn attribute_value(&self, id: Id, name: &str) -> Option<f32> {
        f32::decode(self.attr(id, name, 5)?).ok()
    }
    pub fn keyframe(&self, id: Id, frame: i32) -> Option<Affine> {
        Affine::decode(self.attr(id, &format!("{KEY}{frame}"), 10)?).ok()
    }
    pub fn material_binding(&self, id: Id) -> Option<Id> {
        let e = self.entity(id)?;
        let slots = if e.override_slots == NULL {
            self.mesh(e.geometry)?.slots
        } else {
            e.override_slots
        };
        let rows = self.bytes(slots)?.as_chunks::<16>().0;
        let first = rows.first()?;
        rows.iter().all(|s| s == first).then_some(*first)
    }

    // A directory key is not necessarily the ID of its bound entity.
    fn binding<T: Codec>(
        &self,
        dir: H,
        id: Id,
        entity: impl Fn(&T) -> Id,
    ) -> Result<(Id, T), Error> {
        let mut found = None;
        for (key, h) in directory(&self.slabs, dir)? {
            let record = T::decode(self.slabs.get(h))?;
            if entity(&record) == id {
                require(found.is_none(), "ambiguous binding")?;
                found = Some((key, record));
            }
        }
        found.ok_or(Error::Invalid("missing binding"))
    }

    pub fn lens(&self, id: Id) -> Option<f32> {
        self.binding(self.root_record().cameras, id, |c: &Camera| c.entity)
            .ok()
            .map(|(_, c)| c.lens_mm)
    }
    pub fn energy(&self, id: Id) -> Option<f32> {
        self.binding(self.root_record().lights, id, |l: &Light| l.entity)
            .ok()
            .map(|(_, l)| l.energy)
    }

    pub(crate) fn matches_edit(&self, edit: &FieldEdit) -> bool {
        use FieldEdit::*;
        let id = edit.id();
        let Some(e) = self.entity(id) else {
            return false;
        };
        match edit {
            Transform(_, v) => e.transform == *v,
            Mesh(_, v) => e.geometry == *v,
            Visibility(_, v) => e.visibility == *v,
            Material(_, v) => e.override_slots != NULL && self.material_binding(id) == Some(*v),
            Lens(_, v) => self.lens(id) == Some(*v),
            Energy(_, v) => self.energy(id) == Some(*v),
            Attribute(_, name, v) => self.attribute_value(id, name) == Some(*v),
            Keyframe(_, frame, v) => self.keyframe(id, *frame) == Some(*v),
            Name(_, v) => self.bytes(e.name).and_then(|b| b.get(8..)) == Some(v.as_bytes()),
            AddMaterial(..) => false,
        }
    }

    pub(crate) fn apply_fields(
        &self,
        revision: u64,
        ops: &[SceneOp],
        fields: &[FieldEdit],
    ) -> Result<(Self, Vec<H>, usize), Error> {
        use FieldEdit::*;
        if fields.is_empty() {
            return self.apply(revision, ops);
        }
        let mut draft = self.clone();
        let mut root = self.root_record();
        let r = &mut draft.slabs;
        let mut entities = BTreeMap::new();
        let mut edits = vec![];
        for op in ops {
            match op {
                SceneOp::Put(e) => {
                    entities.insert(e.id, (**e).clone());
                }
                SceneOp::Delete(_) => edits.push(op.clone()),
            }
        }
        let mut resources = false;
        let mut materials = None;
        let mut cameras = None;
        let mut lights = None;
        let mut attrs = BTreeMap::<Id, BTreeMap<H, crate::Attribute>>::new();
        for f in fields {
            let id = f.id();
            if let AddMaterial(_, color) = f {
                if materials.is_none() {
                    materials = Some(directory(r, root.materials)?);
                }
                let hash = r.material(&MaterialGraph::principled(*color))?;
                require(
                    materials.as_mut().unwrap().insert(id, hash).is_none(),
                    "existing material",
                )?;
                continue;
            }
            let e = match entities.entry(id) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(self.entity(id).ok_or(Error::Invalid("unknown entity"))?)
                }
            };
            match f {
                Transform(_, t) => e.transform = *t,
                Mesh(_, m) => e.geometry = *m,
                Visibility(_, v) => e.visibility = *v,
                Material(..) => (), // bind after any mesh replacement
                Lens(_, v) => {
                    let (key, mut c) = self.binding(root.cameras, id, |c: &Camera| c.entity)?;
                    c.lens_mm = *v;
                    if cameras.is_none() {
                        cameras = Some(directory(r, root.cameras)?);
                    }
                    cameras.as_mut().unwrap().insert(key, r.record(7, &c)?);
                }
                Energy(_, v) => {
                    let (key, mut l) = self.binding(root.lights, id, |l: &Light| l.entity)?;
                    l.energy = *v;
                    if lights.is_none() {
                        lights = Some(directory(r, root.lights)?);
                    }
                    lights.as_mut().unwrap().insert(key, r.record(8, &l)?);
                }
                Name(_, name) => {
                    e.name = r.string(name)?;
                    resources = true;
                }
                Attribute(..) | Keyframe(..) => {
                    let (name, format, data) = match f {
                        Attribute(_, name, v) => {
                            require(
                                !name.starts_with(KEY) && !name.is_empty(),
                                "reserved or empty attribute",
                            )?;
                            (r.string(name)?, 5, v.encode())
                        }
                        Keyframe(_, frame, t) => {
                            let mut check = Entity::new(id);
                            check.transform = *t;
                            validate::entity_fields(&check)?;
                            (r.string(&format!("{KEY}{frame}"))?, 10, t.encode())
                        }
                        _ => unreachable!(),
                    };
                    let table = match attrs.entry(id) {
                        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            let mut table = BTreeMap::new();
                            let mut data = self.bytes(e.attrs).unwrap_or_default();
                            while !data.is_empty() {
                                let a = crate::Attribute::read(&mut data)?;
                                table.insert(a.name, a);
                            }
                            entry.insert(table)
                        }
                    };
                    require(
                        table
                            .get(&name)
                            .is_none_or(|a| a.format == format && a.semantic == 0),
                        "attribute type",
                    )?;
                    table.insert(
                        name,
                        crate::Attribute {
                            name,
                            domain: 9,
                            format,
                            semantic: 0,
                            flags: 0,
                            count: 1,
                            data: r.raw(format, data)?,
                        },
                    );
                }
                AddMaterial(..) => unreachable!(),
            }
        }
        for f in fields {
            if let Material(id, mat) = f {
                let e = entities.get_mut(id).unwrap();
                let n = self
                    .mesh_view(e.geometry)
                    .ok_or(Error::Invalid("missing mesh"))?
                    .slots
                    .len();
                require(n > 0, "missing slots")?;
                e.override_slots = r.raw(1, mat.repeat(n))?;
                resources = true;
            }
        }
        for (id, table) in attrs {
            entities.get_mut(&id).unwrap().attrs =
                r.attributes(&mut table.into_values().collect::<Vec<_>>())?;
            resources = true;
        }
        for (slot, dir) in [
            (&mut root.materials, materials),
            (&mut root.cameras, cameras),
            (&mut root.lights, lights),
        ] {
            if let Some(dir) = dir {
                *slot = r.directory(&dir)?;
                resources = true;
            }
        }
        if resources {
            draft.root = r.record(1, &root)?;
        }
        edits.extend(entities.into_values().map(SceneOp::from));
        let (mut next, delta, n) = draft.apply(revision, &edits)?;
        if !resources {
            return Ok((next, delta, n));
        }
        next.prune_and_validate()?;
        let changed: Vec<_> = next.diff(self).collect();
        let total = changed.iter().map(|h| next.slabs.get(*h).len()).sum();
        Ok((next, changed, total))
    }
}
