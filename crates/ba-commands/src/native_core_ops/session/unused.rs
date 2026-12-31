//! The stream a save writes: the document without the datablocks nothing uses, with the users
//! of linked data stored as the stream shows them.
//!
//! Blender's save skips a local datablock with no user and no fake user, and writes a linked
//! one only while something written uses it. The document keeps all of them, as a session
//! does, and snapshots and checkpoints copy them. Nothing maintains the stored user counts, so
//! use is read from the pointers the document holds: a datablock is used when a block of
//! another datablock, or of the file's globals, points at it. A pointer Blender does not count
//! as a user keeps its target too, so nothing written points at a datablock that was left out.

use ba_data_abi::blend::{Blend, Block, Dna, Endian};
use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

const ID_FLAG_FAKEUSER: i64 = 1 << 9;

/// Kinds a save always writes: Blender never counts scenes, workspaces, screens and window
/// managers as unused. Newly created texts carry ID_FLAG_FAKEUSER and stay alive via that flag
/// until a caller explicitly clears use_fake_user.
const ALWAYS_WRITTEN: [&[u8; 2]; 5] = [b"SC", b"WS", b"WM", b"SR", b"SN"];

/// Where a struct holds a pointer, and whether it points at an array of pointers.
struct Pointer {
    offset: usize,
    array: bool,
}

/// The pointers of each SDNA struct, nested structs included.
struct Layouts<'a> {
    dna: &'a Dna,
    known: HashMap<usize, Rc<[Pointer]>>,
}

impl Layouts<'_> {
    fn of(&mut self, sdna: usize) -> Rc<[Pointer]> {
        if let Some(layout) = self.known.get(&sdna) {
            return layout.clone();
        }
        let mut pointers = Vec::new();
        // A struct holds no more pointers than it has bytes, whatever its schema claims.
        let limit = self
            .dna
            .structure(sdna)
            .map_or(0, |structure| structure.size);
        flatten(self.dna, sdna, 0, &mut Vec::new(), limit, &mut pointers);
        let layout: Rc<[Pointer]> = pointers.into();
        self.known.insert(sdna, layout.clone());
        layout
    }
}

fn flatten(
    dna: &Dna,
    sdna: usize,
    base: usize,
    within: &mut Vec<usize>,
    limit: usize,
    out: &mut Vec<Pointer>,
) {
    let Some(structure) = dna.structure(sdna) else {
        return;
    };
    // A struct a schema nests in itself has no innermost field.
    if within.contains(&sdna) {
        return;
    }
    let width = dna.pointer_size();
    for field in &structure.fields {
        let name = dna.field_name(field);
        let Some(start) = base.checked_add(field.offset) else {
            return;
        };
        if field.pointer {
            // A shape key points back at the datablock it shapes; that is not a use of it.
            if structure.name == "Key" && name == "*from" {
                continue;
            }
            let array = name.starts_with("**");
            for index in 0..field.count {
                let Some(offset) = index
                    .checked_mul(width)
                    .and_then(|step| start.checked_add(step))
                    .filter(|offset| offset.saturating_add(width) <= limit)
                else {
                    break;
                };
                if out.len() >= limit {
                    return;
                }
                out.push(Pointer { offset, array });
            }
            continue;
        }
        // The datablock header links its neighbours in the list it was written from and
        // names its library; neither is a use.
        let ty = dna.type_name(field.ty);
        if ty == "ID" {
            continue;
        }
        if let Some(child) = dna.find(ty)
            && let Some(inner) = dna.structure(child)
            && inner.size > 0
        {
            for index in 0..field.count {
                let Some(offset) = index
                    .checked_mul(inner.size)
                    .and_then(|step| start.checked_add(step))
                    .filter(|offset| *offset < limit)
                else {
                    break;
                };
                within.push(sdna);
                flatten(dna, child, offset, within, limit, out);
                within.pop();
            }
        }
    }
}

/// A datablock, or the file's globals, with the DATA blocks that follow it.
struct Group {
    head: usize,
    end: usize,
}

fn groups(blocks: &[Block]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        match groups.last_mut() {
            Some(group) if block.code == *b"DATA" => group.end = index + 1,
            _ => groups.push(Group {
                head: index,
                end: index + 1,
            }),
        }
    }
    groups
}

fn is_id(block: &Block) -> bool {
    block.code[..2].iter().all(u8::is_ascii_uppercase) && block.code[2..] == [0, 0]
}

/// How often the blocks of `group` point at each other datablock.
fn targets(
    file: &Blend<'_>,
    group: &Group,
    ids: &HashMap<u64, usize>,
    layouts: &mut Layouts<'_>,
) -> HashMap<u64, usize> {
    let header = file.header();
    let read = |bytes: &[u8]| -> u64 {
        match bytes.len() {
            4 => u64::from(header.endian.u32(bytes.try_into().unwrap_or_default())),
            _ => header.endian.u64(bytes.try_into().unwrap_or_default()),
        }
    };
    let mut found: HashMap<u64, usize> = HashMap::new();
    let Some(blocks) = file.blocks().get(group.head..group.end) else {
        return found;
    };
    let Some(own) = blocks.first().map(|head| head.old) else {
        return found;
    };
    let mut arrays = std::collections::HashSet::new();
    for block in blocks.iter().filter(|block| block.sdna != 0) {
        let Some(structure) = file.dna().structure(block.sdna) else {
            continue;
        };
        if structure.size == 0 || structure.name == "ID" {
            continue;
        }
        let layout = layouts.of(block.sdna);
        if layout.is_empty() {
            continue;
        }
        for element in file
            .payload(block)
            .chunks_exact(structure.size)
            .take(block.count)
        {
            for pointer in layout.iter() {
                let Some(bytes) = element.get(pointer.offset..pointer.offset + header.pointer_size)
                else {
                    continue;
                };
                let address = read(bytes);
                if address == 0 {
                    continue;
                }
                if pointer.array {
                    arrays.insert(address);
                } else if address != own && ids.contains_key(&address) {
                    *found.entry(address).or_default() += 1;
                }
            }
        }
    }
    // Material slots and the like: raw arrays of pointers, known as such by the field that
    // points at them.
    for block in blocks
        .iter()
        .filter(|block| block.sdna == 0 && arrays.contains(&block.old))
    {
        for address in file
            .payload(block)
            .chunks_exact(header.pointer_size)
            .map(read)
            .filter(|address| *address != own && ids.contains_key(address))
        {
            *found.entry(address).or_default() += 1;
        }
    }
    found
}

/// What a save needs to know of one datablock.
#[derive(Default)]
struct Datablock {
    /// Linked from a library, as a whole record or as a placeholder.
    linked: bool,
    /// The library a linked datablock comes from.
    library: u64,
    is_library: bool,
    fake_user: bool,
    always_written: bool,
    /// For a shape key, the datablock it shapes: it is written with that one.
    shapes: u64,
    /// Where the stream stores the user count of a library, a linked datablock or a library
    /// override: the counts a reader asks what reopening would lose. A local datablock keeps
    /// the count it has, which no reader trusts, so a scene without linked data is written
    /// byte for byte.
    users_at: Option<usize>,
}

fn datablock(file: &Blend<'_>, head: &Block) -> Option<Datablock> {
    let id = file.get(head.old)?;
    // A placeholder is the header alone; any other datablock starts with it.
    let prefix = if id.ty() == "ID" { "" } else { "id." };
    let field = |name: &str| format!("{prefix}{name}");
    id.field(&field("flag"))?;
    let code: &[u8] = &head.code[..2];
    let library = id.ptr(&field("lib"));
    let linked = library != 0 || id.ty() == "ID";
    let users_at = id
        .field(&field("us"))
        .filter(|users| users.bytes().len() == 4)
        .filter(|_| linked || code == b"LI" || id.ptr(&field("override_library")) != 0)
        .and_then(|users| head.start.checked_add(users.offset()));
    Some(Datablock {
        linked,
        library,
        is_library: code == b"LI",
        fake_user: id.int(&field("flag")) & ID_FLAG_FAKEUSER != 0,
        always_written: ALWAYS_WRITTEN.iter().any(|kept| kept.as_slice() == code),
        shapes: if code == b"KE" { id.ptr("from") } else { 0 },
        users_at,
    })
}

/// Which datablocks a save leaves out, and how many users each written one has among the
/// written ones.
struct Written {
    left_out: Vec<bool>,
    users: HashMap<u64, usize>,
    /// Per library, the written datablocks linked from it.
    linked_from: HashMap<u64, usize>,
}

fn decide(
    blocks: &[Block],
    groups: &[Group],
    ids: &HashMap<u64, usize>,
    info: &HashMap<usize, Datablock>,
    targets: &[HashMap<u64, usize>],
) -> Written {
    let address = |group: usize| {
        groups
            .get(group)
            .and_then(|group| blocks.get(group.head))
            .map_or(0, |head| head.old)
    };
    let mut left_out = vec![false; groups.len()];

    // A local datablock is unused when nothing at all points at it: what points at it from a
    // datablock that is itself left out still counts, as it does in Blender's session.
    let mut pointed_at: HashMap<u64, usize> = HashMap::new();
    for found in targets {
        for (target, count) in found {
            *pointed_at.entry(*target).or_default() += count;
        }
    }
    for (&group, datablock) in info {
        if !datablock.linked
            && !datablock.is_library
            && !datablock.always_written
            && !datablock.fake_user
            && datablock.shapes == 0
            && !pointed_at.contains_key(&address(group))
        {
            mark(&mut left_out, group);
        }
    }

    let mut users: HashMap<u64, usize> = HashMap::new();
    let mut linked_from: HashMap<u64, usize> = HashMap::new();
    let mut shaped_by: HashMap<u64, Vec<usize>> = HashMap::new();
    for (group, found) in targets.iter().enumerate() {
        if !marked(&left_out, group) {
            for (target, count) in found {
                *users.entry(*target).or_default() += count;
            }
        }
    }
    for (&group, datablock) in info {
        if datablock.linked && !marked(&left_out, group) {
            *linked_from.entry(datablock.library).or_default() += 1;
        }
        if datablock.shapes != 0 {
            shaped_by.entry(datablock.shapes).or_default().push(group);
        }
    }

    // Linked datablocks, libraries and shape keys follow what is written: each is looked at
    // again when the last thing that kept it is left out, so the work is one pass over the
    // pointers however long the chains are.
    let mut pending: Vec<usize> = info
        .iter()
        .filter(|(_, datablock)| datablock.linked || datablock.is_library || datablock.shapes != 0)
        .map(|(&group, _)| group)
        .collect();
    while let Some(group) = pending.pop() {
        if marked(&left_out, group) {
            continue;
        }
        // A block under a datablock code that the schema does not describe as one is never
        // left out, whatever points at it or is linked from it.
        let Some(datablock) = info.get(&group) else {
            continue;
        };
        let unused = users.get(&address(group)).is_none_or(|count| *count == 0);
        let leave_out = if datablock.shapes != 0 {
            unused
                && ids
                    .get(&datablock.shapes)
                    .is_some_and(|shaped| marked(&left_out, *shaped))
        } else if datablock.is_library {
            unused
                && linked_from
                    .get(&address(group))
                    .is_none_or(|count| *count == 0)
        } else {
            datablock.linked && !datablock.fake_user && unused
        };
        if !leave_out {
            continue;
        }
        mark(&mut left_out, group);
        for (target, count) in targets.get(group).into_iter().flatten() {
            let Some(left) = users.get_mut(target) else {
                continue;
            };
            *left = left.saturating_sub(*count);
            if *left == 0
                && let Some(&user) = ids.get(target)
            {
                pending.push(user);
            }
        }
        if datablock.linked
            && let Some(left) = linked_from.get_mut(&datablock.library)
        {
            *left = left.saturating_sub(1);
            if *left == 0
                && let Some(&library) = ids.get(&datablock.library)
            {
                pending.push(library);
            }
        }
        if let Some(keys) = shaped_by.get(&address(group)) {
            pending.extend(keys);
        }
    }
    Written {
        left_out,
        users,
        linked_from,
    }
}

fn marked(flags: &[bool], index: usize) -> bool {
    flags.get(index).copied().unwrap_or(false)
}

fn mark(flags: &mut [bool], index: usize) {
    if let Some(flag) = flags.get_mut(index) {
        *flag = true;
    }
}

struct SavePlan {
    /// Sorted, disjoint 4-byte `id.us` overrides at serialized stream offsets.
    patches: Vec<(usize, [u8; 4])>,
    /// Sorted, disjoint `[start, end)` byte ranges of left-out datablock groups.
    skips: Vec<(usize, usize)>,
}

fn plan_save(file: &Blend<'_>) -> SavePlan {
    let blocks = file.blocks();
    let groups = groups(blocks);
    let ids: HashMap<u64, usize> = groups
        .iter()
        .enumerate()
        .filter_map(|(index, group)| {
            let head = blocks.get(group.head)?;
            // The null address names nothing: no pointer finds a datablock there.
            (head.old != 0 && is_id(head)).then_some((head.old, index))
        })
        .collect();
    let info: HashMap<usize, Datablock> = ids
        .values()
        .filter_map(|&group| {
            let head = blocks.get(groups.get(group)?.head)?;
            Some((group, datablock(file, head)?))
        })
        .collect();
    let mut layouts = Layouts {
        dna: file.dna(),
        known: HashMap::new(),
    };
    let targets: Vec<HashMap<u64, usize>> = groups
        .iter()
        .map(|group| targets(file, group, &ids, &mut layouts))
        .collect();
    let written = decide(blocks, &groups, &ids, &info, &targets);

    let endian = file.header().endian;
    let mut patches = Vec::new();
    // Linked data stores the users the stream shows for it, so whoever reads the file next
    // finds counts that are true of it.
    for (&group, datablock) in &info {
        if marked(&written.left_out, group) {
            continue;
        }
        let Some(at) = datablock.users_at else {
            continue;
        };
        let Some(head) = groups.get(group).and_then(|group| blocks.get(group.head)) else {
            continue;
        };
        let Some(rel) = at.checked_sub(head.start) else {
            continue;
        };
        let Some(rel_end) = rel.checked_add(4) else {
            continue;
        };
        let old = head.old;
        let mut users =
            written.users.get(&old).copied().unwrap_or(0) + usize::from(datablock.fake_user);
        if datablock.is_library {
            users += written.linked_from.get(&old).copied().unwrap_or(0);
        }
        if datablock.always_written {
            users = users.max(1);
        }
        let users = i32::try_from(users).unwrap_or(i32::MAX);
        let stored = match endian {
            Endian::Little => users.to_le_bytes(),
            Endian::Big => users.to_be_bytes(),
        };
        if file.payload(head).get(rel..rel_end) != Some(&stored[..])
            && rel_end <= head.len
        {
            patches.push((at, stored));
        }
    }
    patches.sort_unstable_by_key(|&(at, _)| at);

    let mut skips = Vec::new();
    if written.left_out.contains(&true) {
        let total_len = file.serialized_len();
        let block_size = file.header().block_size();
        let mut read = 0usize;
        for group in groups
            .iter()
            .enumerate()
            .filter(|(index, _)| marked(&written.left_out, *index))
            .map(|(_, group)| group)
        {
            let ends = blocks
                .get(group.head)
                .zip(group.end.checked_sub(1).and_then(|last| blocks.get(last)));
            let Some((start, end)) = ends.map(|(first, last)| {
                (
                    first.start.saturating_sub(block_size),
                    last.start.saturating_add(last.len),
                )
            }) else {
                return SavePlan {
                    patches: Vec::new(),
                    skips: Vec::new(),
                };
            };
            if start < read || end < start || end > total_len {
                // Blocks that are not where their headers say: write the document as it is.
                return SavePlan {
                    patches: Vec::new(),
                    skips: Vec::new(),
                };
            }
            skips.push((start, end));
            read = end;
        }
    }
    SavePlan { patches, skips }
}

/// Streaming `Write` adapter that applies sorted 4-byte patches and omits
/// sorted disjoint `[start, end)` skip ranges over `Blend::write_to` with O(1)
/// memory and zero `materialized_bytes` allocation.
struct PatchSkipWriter<'a, W> {
    inner: &'a mut W,
    pos: usize,
    patches: &'a [(usize, [u8; 4])],
    patch_idx: usize,
    skips: &'a [(usize, usize)],
    skip_idx: usize,
    written: u64,
}

impl<W: std::io::Write> PatchSkipWriter<'_, W> {
    fn emit_kept(&mut self, mut stream_pos: usize, mut slice: &[u8]) -> std::io::Result<()> {
        while !slice.is_empty() {
            while let Some(&(pat, _)) = self.patches.get(self.patch_idx) {
                if pat + 4 <= stream_pos {
                    self.patch_idx += 1;
                } else {
                    break;
                }
            }
            if let Some(&(pat, ref bytes)) = self.patches.get(self.patch_idx)
                && pat < stream_pos + slice.len()
            {
                if pat > stream_pos {
                    let prefix = pat - stream_pos;
                    self.inner.write_all(&slice[..prefix])?;
                    self.written += prefix as u64;
                    stream_pos += prefix;
                    slice = &slice[prefix..];
                }
                let p_off = stream_pos - pat;
                let take = (4 - p_off).min(slice.len());
                self.inner.write_all(&bytes[p_off..p_off + take])?;
                self.written += take as u64;
                stream_pos += take;
                slice = &slice[take..];
                if p_off + take == 4 {
                    self.patch_idx += 1;
                }
            } else {
                self.inner.write_all(slice)?;
                self.written += slice.len() as u64;
                break;
            }
        }
        Ok(())
    }
}

impl<W: std::io::Write> std::io::Write for PatchSkipWriter<'_, W> {
    fn write(&mut self, mut buf: &[u8]) -> std::io::Result<usize> {
        let total = buf.len();
        let mut cur = self.pos;
        while !buf.is_empty() {
            while let Some(&(_, end)) = self.skips.get(self.skip_idx) {
                if end <= cur {
                    self.skip_idx += 1;
                } else {
                    break;
                }
            }
            if let Some(&(start, end)) = self.skips.get(self.skip_idx)
                && start < cur + buf.len()
            {
                if start > cur {
                    let keep = start - cur;
                    self.emit_kept(cur, &buf[..keep])?;
                    cur += keep;
                    buf = &buf[keep..];
                }
                let drop_len = (end - cur).min(buf.len());
                cur += drop_len;
                buf = &buf[drop_len..];
                if cur >= end {
                    self.skip_idx += 1;
                }
            } else {
                self.emit_kept(cur, buf)?;
                cur += buf.len();
                break;
            }
        }
        self.pos = cur;
        Ok(total)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Stream the document as a save writes it (omitting unused datablocks and
/// updating linked user counts) directly into `out` without calling
/// `Blend::as_bytes()` or allocating a full-file `Vec<u8>`.
pub(super) fn write_stream(
    file: &Blend<'_>,
    out: &mut impl std::io::Write,
) -> Result<u64, ba_data_abi::blend::Error> {
    let plan = plan_save(file);
    let mut writer = PatchSkipWriter {
        inner: out,
        pos: 0,
        patches: &plan.patches,
        patch_idx: 0,
        skips: &plan.skips,
        skip_idx: 0,
        written: 0,
    };
    file.write_to(&mut writer)?;
    Ok(writer.written)
}

/// The document's stream as a save writes it. Borrowed when nothing is left out and the user
/// counts it stores for linked data are already the stream's own.
pub(super) fn written_stream<'a>(file: &'a Blend<'_>) -> Cow<'a, [u8]> {
    let plan = plan_save(file);
    if plan.patches.is_empty() && plan.skips.is_empty() {
        return Cow::Borrowed(file.as_bytes());
    }
    let skipped: usize = plan.skips.iter().map(|(s, e)| e - s).sum();
    let mut out = Vec::with_capacity(file.serialized_len().saturating_sub(skipped));
    let mut writer = PatchSkipWriter {
        inner: &mut out,
        pos: 0,
        patches: &plan.patches,
        patch_idx: 0,
        skips: &plan.skips,
        skip_idx: 0,
        written: 0,
    };
    if file.write_to(&mut writer).is_err() {
        return Cow::Borrowed(file.as_bytes());
    }
    Cow::Owned(out)
}
#[cfg(test)]
mod tests {
    use super::super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::{Kind, NativeEngine};
    use serde_json::json;

    /// The names of the datablocks of `code` in the stream a save of `engine` writes.
    fn written(engine: &NativeEngine, code: &str) -> Vec<String> {
        let stream = written_stream(engine.document());
        let file = Blend::parse(&stream).expect("the written stream parses");
        let mut names: Vec<String> = file.ids(code).map(|id| id.id_name().to_string()).collect();
        names.sort();
        names
    }

    /// One block as the 5.x stream holds it.
    fn block(code: &[u8; 4], sdna: u32, old: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = code.to_vec();
        out.extend_from_slice(&sdna.to_le_bytes());
        out.extend_from_slice(&old.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// `bytes` with `blocks` put in front of the document's own.
    fn with_blocks(file: &Blend<'_>, mut bytes: Vec<u8>, blocks: &[Vec<u8>]) -> Vec<u8> {
        let first = file.blocks()[0].start - file.header().block_size();
        bytes.splice(first..first, blocks.concat());
        bytes
    }

    #[test]
    fn a_datablock_the_schema_does_not_describe_is_kept_as_it_is() {
        const LIBRARY: u64 = 0xDEAD_0000;
        let mut h = Harness::factory();
        h.engine.create(Kind::Material, "Linked").unwrap();
        let document = h.engine.document();
        assert!(document.block(LIBRARY).is_none());

        // A material nothing uses, linked from a "library" that is raw bytes under a
        // datablock code: the save leaves the material out and has nothing to say about
        // what it came from.
        let material = document.ids("MA").next().unwrap();
        let mut bytes = document.as_bytes().to_vec();
        let at = document.block(material.old()).unwrap().start
            + material.field("id.lib").unwrap().offset();
        bytes[at..at + 8].copy_from_slice(&LIBRARY.to_le_bytes());
        for code in [b"ZZ\0\0", b"LI\0\0"] {
            let crafted = with_blocks(document, bytes.clone(), &[block(code, 0, LIBRARY, &[7; 8])]);
            let path = h.path("crafted.blend");
            std::fs::write(&path, &crafted).unwrap();
            let mut session = Harness::empty();
            session.ok("session.open", json!({"path": path}));
            session.ok("session.save", json!({"path": path}));
            let saved = std::fs::read(&path).unwrap();
            let file = Blend::parse(&saved).unwrap();
            assert_eq!(
                file.ids("MA").count(),
                0,
                "the unused linked material is left out"
            );
            let kept = file
                .block(LIBRARY)
                .expect("the undescribed block is written");
            assert_eq!(file.payload(kept), [7; 8]);
            assert_eq!(file.ids("OB").count(), 3);
        }
    }

    #[test]
    fn a_placeholder_without_a_library_is_left_out_alone() {
        let h = Harness::factory();
        let document = h.engine.document();
        // A link placeholder that names no library, beside a datablock at the null address.
        let placeholder = document.dna().find("ID").expect("the ID struct");
        let size = document.dna().structure(placeholder).unwrap().size;
        let crafted = with_blocks(
            document,
            document.as_bytes().to_vec(),
            &[
                block(b"ZZ\0\0", 0, 0, &[7; 8]),
                block(b"ID\0\0", placeholder as u32, 0xDEAD_0100, &vec![0; size]),
            ],
        );
        let path = h.path("placeholder.blend");
        std::fs::write(&path, &crafted).unwrap();
        let mut session = Harness::empty();
        session.ok("session.open", json!({"path": path}));
        session.ok("session.save", json!({"path": path}));
        let saved = std::fs::read(&path).unwrap();
        let file = Blend::parse(&saved).unwrap();
        assert!(
            file.block(0xDEAD_0100).is_none(),
            "the unused placeholder is left out"
        );
        let kept = file.blocks().iter().find(|block| block.code == *b"ZZ\0\0");
        assert_eq!(kept.map(|block| file.payload(block)), Some(&[7u8; 8][..]));
        assert_eq!(file.ids("OB").count(), 3);
    }
    #[test]
    fn a_scene_whose_datablocks_are_all_used_is_written_as_it_is() {
        for h in [Harness::factory(), Harness::empty()] {
            let document = h.engine.document();
            assert!(
                matches!(written_stream(document), Cow::Borrowed(_)),
                "a fresh scene holds nothing unused"
            );
        }
    }

    #[test]
    fn unused_datablocks_are_left_out_and_used_ones_stay() {
        let mut h = Harness::factory();
        h.engine.create(Kind::Material, "Orphan").unwrap();
        let kept = h.engine.create(Kind::Material, "Kept").unwrap();
        h.engine
            .set_json(kept, "use_fake_user", json!(true))
            .unwrap();
        h.engine.create(Kind::Action, "Idle").unwrap();
        h.engine.create(Kind::Collection, "Loose").unwrap();
        h.engine.create_text("notes", "kept").unwrap();
        let mesh = h.engine.create(Kind::Mesh, "Body").unwrap();
        h.engine.create_object("Body", Some(mesh)).unwrap();
        // An object in no collection is unused; the mesh it holds is still used by it.
        let lone_mesh = h.engine.create(Kind::Mesh, "LoneMesh").unwrap();
        let lone = h.engine.create_object("Lone", Some(lone_mesh)).unwrap();
        let scene = h.engine.active_scene().unwrap();
        let master = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        h.engine.unlink_object(master, lone).unwrap();
        let live = h.engine.document().as_bytes().to_vec();

        assert_eq!(written(&h.engine, "MA"), ["Kept"]);
        assert_eq!(written(&h.engine, "AC"), [] as [&str; 0]);
        assert_eq!(written(&h.engine, "GR"), [] as [&str; 0]);
        assert_eq!(written(&h.engine, "TX"), ["notes"]);
        assert_eq!(
            written(&h.engine, "OB"),
            ["Body", "Camera", "Cube", "Light"]
        );
        assert_eq!(written(&h.engine, "ME"), ["Body", "Cube", "LoneMesh"]);
        assert_eq!(written(&h.engine, "CA"), ["Camera"]);
        assert_eq!(written(&h.engine, "LA"), ["Light"]);
        assert_eq!(written(&h.engine, "SC").len(), 1);
        // The document keeps what the save left out.
        assert_eq!(h.engine.document().as_bytes(), live);
        assert!(h.engine.find(Kind::Material, "Orphan").is_ok());

        // What is written is a scene of its own: it opens, and nothing in it is unused.
        let stream = written_stream(h.engine.document()).into_owned();
        assert!(stream.len() < live.len());
        let reopened = NativeEngine::from_bytes(&stream).expect("the written scene opens");
        assert_eq!(reopened.document().ids("OB").count(), 4);
        assert_eq!(
            written(&reopened, "ME"),
            ["Body", "Cube"],
            "LoneMesh lost its user"
        );
    }

    #[test]
    fn a_child_collection_and_its_objects_are_used() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let master = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        let props = h.engine.create(Kind::Collection, "Props").unwrap();
        h.engine.link_child(master, props).unwrap();
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine.link_object(props, cube).unwrap();
        h.engine.unlink_object(master, cube).unwrap();
        assert_eq!(written(&h.engine, "GR"), ["Props"]);
        assert_eq!(written(&h.engine, "OB"), ["Camera", "Cube", "Light"]);
        assert!(matches!(
            written_stream(h.engine.document()),
            Cow::Borrowed(_)
        ));
    }
}
