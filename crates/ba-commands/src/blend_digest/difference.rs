//! Explain an exact worker reload rejection using the same ordered blocks
//! and scene routing as worker_digest (including frame and camera).
use super::{Canon, Fast, Parsed, Sdna, id_category, parse_scene};
use blender_sys::ExactSave;
use std::hash::{DefaultHasher, Hasher};

#[derive(Debug, serde::Serialize)]
pub struct RenderDifference {
    pub kind: &'static str,
    pub name: String,
    pub change: &'static str,
    pub section: String,
    pub block: usize,
}

impl Sdna {
    // Descend inline structs, e.g. Scene.r.xsch. Pointer fields name
    // their reference, never an address from either process.
    fn field_at(&self, mut si: usize, mut byte: usize) -> String {
        let mut path = self.struct_name(si).to_owned();
        for _ in 0..32 {
            let Some(st) = self.structs.get(si) else {
                break;
            };
            let Some((ty, member)) = st.members.iter().find(|(t, name)| {
                let size = self.member_size(*t, name);
                if byte < size {
                    true
                } else {
                    byte -= size;
                    false
                }
            }) else {
                break;
            };
            path.push('.');
            path.push_str(
                member
                    .trim_start_matches('*')
                    .split('[')
                    .next()
                    .unwrap_or(member),
            );
            if member.starts_with(['*', '(']) {
                break;
            }
            let Some(child) = self.struct_by_type.get(&self.types[*ty]) else {
                break;
            };
            byte %= self.type_sizes[*ty].max(1);
            si = *child;
        }
        path
    }
}

impl Canon<'_> {
    // Retain only a small prefix per block of a single differing ID; never
    // duplicate a large mesh or packed image to explain a failed render.
    fn trace(&mut self, group: usize) -> Vec<(usize, u64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut remaining = 1024 * 1024;
        self.visit_group::<Fast>(group, false, |bi, data| {
            let mut hash = DefaultHasher::new();
            hash.write(data);
            let keep = data.len().min(remaining).min(65536);
            remaining -= keep;
            out.push((bi, hash.finish(), data[..keep].to_vec()));
        });
        out
    }
}

fn section(scene: &Parsed<'_>, group: usize, bi: usize, offset: Option<usize>) -> String {
    let block = &scene.blocks[bi];
    let dna = &scene.dna;
    let name = dna.struct_name(block.sdna);
    if name == "raw_data" {
        for b in &scene.blocks[scene.groups[group].blocks.start..bi] {
            if matches!(
                dna.struct_name(b.sdna),
                "bNodeTree" | "bNodeTreeInterfacePanel"
            ) && dna
                .layout(b.sdna)
                .interface_items
                .iter()
                .any(|(off, _)| super::read_u64(&b.data, *off) == Some(block.old))
            {
                return "bNodeTreeInterfacePanel.items_array".into();
            }
        }
    }
    if let (Some(off), Some(size)) = (offset, dna.struct_size(name))
        && size > 0
        && block.nr.checked_mul(size) == Some(block.data.len())
    {
        return dna.field_at(block.sdna, off % size);
    }
    name.to_owned()
}

pub fn first_render_difference(
    before: &[u8],
    after: &[u8],
) -> Result<Option<RenderDifference>, String> {
    first_render_difference_exact(before, &ExactSave::from(after))
}

pub fn first_render_difference_exact(
    before: &[u8],
    after: &ExactSave<'_>,
) -> Result<Option<RenderDifference>, String> {
    let a = ExactSave::from(before);
    let (old, new) = (parse_scene(&a)?, parse_scene(after)?);
    let (mut left, mut right) = (old.canon(true), new.canon(true));
    let mut source = old.worker_groups();
    let mut loaded = new.worker_groups();
    loop {
        let (a, b) = (source.next(), loaded.next());
        let Some((_, g, _)) = a.or(b) else {
            return Ok(None);
        };
        let mut diff = RenderDifference {
            kind: id_category(&String::from_utf8_lossy(&g.code)),
            name: g.name.get(2..).unwrap_or(&g.name).to_owned(),
            change: "changed",
            section: "datablock order".into(),
            block: 0,
        };
        let (Some((i, l, lh)), Some((j, r, rh))) = (a, b) else {
            diff.change = if a.is_none() { "added" } else { "removed" };
            diff.section = "ID".into();
            return Ok(Some(diff));
        };
        if l.name != r.name || l.code != r.code {
            if !new
                .groups
                .iter()
                .any(|g| g.name == l.name && g.code == l.code)
            {
                diff.change = "removed";
                diff.section = "ID".into();
            } else if !old
                .groups
                .iter()
                .any(|g| g.name == r.name && g.code == r.code)
            {
                diff.kind = id_category(&String::from_utf8_lossy(&r.code));
                diff.name = r.name.get(2..).unwrap_or(&r.name).to_owned();
                diff.change = "added";
                diff.section = "ID".into();
            } else {
                diff.section = format!("ID order (loaded {})", r.name);
            }
            return Ok(Some(diff));
        }
        if lh == rh {
            continue;
        }
        let (x, y) = (left.trace(i), right.trace(j));
        for n in 0..x.len().max(y.len()) {
            let (a, b) = (x.get(n), y.get(n));
            if let (Some((ai, ah, _)), Some((bi, bh, _))) = (a, b) {
                let (ab, bb) = (&old.blocks[*ai], &new.blocks[*bi]);
                if ah == bh
                    && ab.nr == bb.nr
                    && ab.code == bb.code
                    && old.dna.struct_name(ab.sdna) == new.dna.struct_name(bb.sdna)
                {
                    continue;
                }
            }
            let offset = a
                .zip(b)
                .and_then(|(a, b)| a.2.iter().zip(&b.2).position(|(x, y)| x != y));
            let (scene, group, bi) = if let Some(a) = a {
                (&old, i, a.0)
            } else {
                (&new, j, y[n].0)
            };
            diff.section = section(scene, group, bi, offset);
            diff.block = bi - scene.groups[group].blocks.start;
            break;
        }
        return Ok(Some(diff));
    }
}
