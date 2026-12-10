//! P-SHM: the mesh buffer codec (ba-protocol::shm).
//!
//! Independent reference rules (from the shm module docs and tear/PROPERTIES.md):
//! - A mesh is valid when the vertex array is a multiple of 3 floats, every face has at least 3
//!   vertices (size >= 3), the face sizes sum exactly to the index count, and every index lies in
//!   0..vertex_count. An empty mesh (no vertices, no faces) is valid.
//! - The encoded file is a 44-byte header (magic "BAMESH01", version 1, vertex count, face count,
//!   index count, FNV-1a checksum) followed by vertex_count*3 f32, then index_count i32, then
//!   face_count i32, all little-endian. Its size is exactly encoded_len().
//! - Reading a truncated, extended or byte-flipped file either fails or yields a mesh that is
//!   itself valid; it never panics and never allocates from an unchecked header count alone.

use ba_protocol::{MeshBuffers, read_mesh_shm, write_mesh_shm_to};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Allocation probe: the largest single allocation this thread made inside a closure
// ---------------------------------------------------------------------------

struct PeakAlloc;

thread_local! {
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn note_alloc(size: usize) {
    // try_with: allocations during thread teardown must not panic.
    let _ = PEAK.try_with(|peak| {
        if size > peak.get() {
            peak.set(size);
        }
    });
}

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

/// Run `f` and return its result with the largest single allocation it made on this thread.
fn peak_alloc_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    PEAK.with(|peak| peak.set(0));
    let result = f();
    (result, PEAK.with(Cell::get))
}

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

/// A unique path under the system temp dir, removed when the guard drops (success or panic).
struct TempPath(PathBuf);

impl TempPath {
    fn new(tag: &str) -> Self {
        let nonce = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "ba-tear-pbt-shm-{tag}-{}-{nonce}.bin",
            std::process::id()
        )))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Reference validity
// ---------------------------------------------------------------------------

fn reference_valid(mesh: &MeshBuffers) -> Result<(), String> {
    if !mesh.verts.len().is_multiple_of(3) {
        return Err(format!(
            "vertex array has {} floats, not a multiple of 3",
            mesh.verts.len()
        ));
    }
    let vertex_count = mesh.verts.len() / 3;
    let mut indexed = 0usize;
    for (face, &size) in mesh.face_sizes.iter().enumerate() {
        if size < 3 {
            return Err(format!(
                "face {face} has {size} vertices; a face needs at least 3"
            ));
        }
        indexed = indexed
            .checked_add(size as usize)
            .ok_or_else(|| "face vertex count overflows usize".to_string())?;
    }
    if indexed != mesh.face_verts.len() {
        return Err(format!(
            "face sizes describe {indexed} indices but {} were supplied",
            mesh.face_verts.len()
        ));
    }
    for (position, &index) in mesh.face_verts.iter().enumerate() {
        if index < 0 || index as usize >= vertex_count {
            return Err(format!(
                "face index {position} is {index}, outside 0..{vertex_count}"
            ));
        }
    }
    Ok(())
}

fn reference_encoded_len(mesh: &MeshBuffers) -> usize {
    44 + mesh.verts.len() * 4 + mesh.face_verts.len() * 4 + mesh.face_sizes.len() * 4
}

fn same_bits(a: &MeshBuffers, b: &MeshBuffers) -> bool {
    a.verts.len() == b.verts.len()
        && a.verts
            .iter()
            .zip(&b.verts)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.face_verts == b.face_verts
        && a.face_sizes == b.face_sizes
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

/// Every 32-bit pattern, including NaN, infinities, subnormals and -0.0.
fn f32_bits() -> Gen<f32> {
    r#gen::u32_range(0..=u32::MAX).map(f32::from_bits)
}

/// Reference-valid meshes: 0..12 vertices, 0..6 faces of 3..6 in-range indices.
fn valid_mesh() -> Gen<MeshBuffers> {
    r#gen::usize_range(0..=12).flat_map(|vertex_count| {
        let verts = r#gen::vec(f32_bits(), vertex_count * 3);
        let max_faces = if vertex_count == 0 { 0 } else { 6 };
        let faces = r#gen::vec(
            r#gen::usize_range(3..=6).flat_map(move |size| {
                let max_index = vertex_count.saturating_sub(1);
                r#gen::vec(r#gen::usize_range(0..=max_index), size)
            }),
            0..=max_faces,
        );
        r#gen::tuple((verts, faces)).map(|(verts, faces)| {
            let mut face_sizes = Vec::new();
            let mut face_verts = Vec::new();
            for indices in faces {
                face_sizes.push(indices.len() as i32);
                face_verts.extend(indices.into_iter().map(|index| index as i32));
            }
            MeshBuffers::new(verts, face_verts, face_sizes)
        })
    })
}

/// A valid mesh with one rule broken (or nearly broken): an index at vertex_count or -1, an
/// extra or missing float or index, a face size off by one, zero or negative, sizes dropped.
fn near_valid_mesh() -> Gen<MeshBuffers> {
    r#gen::tuple((
        valid_mesh(),
        r#gen::u8_range(0..=7),
        r#gen::usize_range(0..=usize::MAX),
        r#gen::i32_range(-3..=0),
    ))
    .map(|(mut mesh, kind, at, small)| {
        let vertex_count = mesh.vertex_count() as i32;
        match kind {
            0 if !mesh.face_verts.is_empty() => {
                let i = at % mesh.face_verts.len();
                mesh.face_verts[i] = vertex_count;
            }
            1 if !mesh.face_verts.is_empty() => {
                let i = at % mesh.face_verts.len();
                mesh.face_verts[i] = -1;
            }
            2 => mesh.verts.push(0.5),
            3 if !mesh.face_sizes.is_empty() => {
                let i = at % mesh.face_sizes.len();
                mesh.face_sizes[i] += if at % 2 == 0 { 1 } else { -1 };
            }
            4 if !mesh.face_verts.is_empty() => {
                mesh.face_verts.pop();
            }
            5 if !mesh.face_sizes.is_empty() => {
                let i = at % mesh.face_sizes.len();
                mesh.face_sizes[i] = small;
            }
            6 => mesh.face_sizes.clear(),
            7 if !mesh.face_verts.is_empty() => {
                // Still valid: the largest legal index.
                let i = at % mesh.face_verts.len();
                mesh.face_verts[i] = vertex_count - 1;
            }
            _ => mesh.face_verts.push(0),
        }
        mesh
    })
}

/// Structurally arbitrary meshes, valid or not: valid, one rule away from valid, or raw.
fn any_mesh() -> Gen<MeshBuffers> {
    let raw = r#gen::tuple((
        r#gen::vec(f32_bits(), 0..=30),
        r#gen::vec(r#gen::i32_range(-4..=8), 0..=20),
        r#gen::vec(r#gen::i32_range(-2..=8), 0..=8),
    ))
    .map(|(verts, face_verts, face_sizes)| MeshBuffers::new(verts, face_verts, face_sizes));
    r#gen::frequency([(1, valid_mesh()), (3, near_valid_mesh()), (2, raw)])
}

// ---------------------------------------------------------------------------
// P-SHM-1: valid meshes round-trip bit-exactly and the file is encoded_len bytes
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_shm_1_valid_mesh_roundtrip() {
    property(valid_mesh(), |cx, mesh| {
        cx.collect(&format!(
            "{} verts, {} faces",
            mesh.vertex_count(),
            mesh.face_count()
        ));
        prop_assert_eq!(reference_valid(&mesh), Ok(()));

        let expected_len = reference_encoded_len(&mesh);
        prop_assert_eq!(
            mesh.encoded_len()
                .expect("a small mesh has an encoded length") as usize,
            expected_len
        );

        let file = TempPath::new("roundtrip");
        write_mesh_shm_to(file.path(), &mesh).expect("write a valid mesh");

        let bytes = fs::read(file.path()).expect("read the encoded file back");
        prop_assert_eq!(bytes.len(), expected_len);
        prop_assert!(
            bytes == reference_encode(&mesh),
            "the writer's bytes differ from the documented layout"
        );
        prop_assert_eq!(&bytes[..8], b"BAMESH01");
        prop_assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().expect("version field")),
            1
        );
        prop_assert_eq!(
            u64::from_le_bytes(bytes[12..20].try_into().expect("vertex count field")) as usize,
            mesh.vertex_count()
        );
        prop_assert_eq!(
            u64::from_le_bytes(bytes[20..28].try_into().expect("face count field")) as usize,
            mesh.face_count()
        );
        prop_assert_eq!(
            u64::from_le_bytes(bytes[28..36].try_into().expect("index count field")) as usize,
            mesh.face_verts.len()
        );

        let loaded = read_mesh_shm(file.path()).expect("read a valid mesh file");
        prop_assert!(
            same_bits(&mesh, &loaded),
            "round-trip changed the buffers: wrote {mesh:?}, read {loaded:?}"
        );
        prop_assert_eq!(loaded.vertex_count(), mesh.vertex_count());
        prop_assert_eq!(loaded.face_count(), mesh.face_count());
        prop_assert_eq!(reference_valid(&loaded), Ok(()));
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-SHM-2: validate() accepts exactly the reference rules; the writer refuses the rest
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_shm_2_validate_matches_reference_rules() {
    property(any_mesh(), |_cx, mesh| {
        let reference = reference_valid(&mesh);
        let actual = mesh.validate();

        prop_assert!(
            actual.is_ok() == reference.is_ok(),
            "validate() disagrees with the reference rules for {:?}: validate says {:?}, reference says {:?}",
            mesh,
            actual,
            reference
        );

        let file = TempPath::new("validate");
        let written = write_mesh_shm_to(file.path(), &mesh);
        prop_assert!(
            written.is_ok() == reference.is_ok(),
            "write_mesh_shm_to disagrees with the reference rules for {:?}: write says {:?}, reference says {:?}",
            mesh,
            written,
            reference
        );
        if reference.is_err() {
            prop_assert!(
                !file.path().exists(),
                "the writer must not leave a file for a rejected mesh"
            );
        }
    })
    .example(MeshBuffers::new(vec![0.0; 9], vec![0, 1], vec![2]))
    .example(MeshBuffers::new(vec![0.0; 9], vec![0], vec![1]))
    .example(MeshBuffers::new(vec![0.0; 9], vec![0, 1, 2], vec![3]))
    .check();
}

// ---------------------------------------------------------------------------
// P-SHM-3: truncation, extension and byte flips never panic or yield an invalid mesh
// ---------------------------------------------------------------------------

/// FNV-1a 64 over the first 36 header bytes followed by the payload, as the module docs say.
fn reference_checksum(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes[..36].iter().chain(&bytes[44..]) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The documented layout, written by the test: any buffers, valid or not (vertex floats past
/// the last whole triple are dropped, since the format counts vertices).
fn reference_encode(mesh: &MeshBuffers) -> Vec<u8> {
    let whole = mesh.verts.len() / 3 * 3;
    let mut out = Vec::new();
    out.extend_from_slice(b"BAMESH01");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&((whole / 3) as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.face_sizes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.face_verts.len() as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    for value in &mesh.verts[..whole] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in mesh.face_verts.iter().chain(&mesh.face_sizes) {
        out.extend_from_slice(&value.to_le_bytes());
    }
    let checksum = reference_checksum(&out);
    out[36..44].copy_from_slice(&checksum.to_le_bytes());
    out
}

/// The documented layout, read by the test: the buffers a file holds when its magic, version,
/// counts, length and checksum are consistent, whether or not the mesh is valid.
fn reference_decode(bytes: &[u8]) -> Option<MeshBuffers> {
    if bytes.len() < 44 || &bytes[..8] != b"BAMESH01" || bytes[8..12] != 1u32.to_le_bytes() {
        return None;
    }
    let count = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
    let (vertex_count, face_count, index_count) = (count(12), count(20), count(28));
    let payload =
        u128::from(vertex_count) * 12 + u128::from(index_count) * 4 + u128::from(face_count) * 4;
    if 44 + payload != bytes.len() as u128 || count(36) != reference_checksum(bytes) {
        return None;
    }
    let (words, _) = bytes[44..].as_chunks::<4>();
    let mut words = words.iter().copied();
    let verts = (0..vertex_count * 3)
        .map(|_| f32::from_le_bytes(words.next().expect("vertex")))
        .collect();
    let face_verts = (0..index_count)
        .map(|_| i32::from_le_bytes(words.next().expect("index")))
        .collect();
    let face_sizes = (0..face_count)
        .map(|_| i32::from_le_bytes(words.next().expect("size")))
        .collect();
    Some(MeshBuffers::new(verts, face_verts, face_sizes))
}

#[derive(Clone, Debug)]
enum Mutation {
    Truncate(usize),
    Extend(Vec<u8>),
    Flip(usize, u8),
    /// Overwrite header count 0 (vertices), 1 (faces) or 2 (indices); with \`resum\` the checksum
    /// is recomputed, so only the reader's own count and length checks stand in the way.
    ForgeCount {
        field: u8,
        value: u64,
        resum: bool,
    },
}

fn mutation_gen(bytes_len: usize) -> Gen<Mutation> {
    let last = bytes_len.saturating_sub(1);
    r#gen::frequency([
        (2, r#gen::usize_range(0..=last).map(Mutation::Truncate)),
        (1, r#gen::bytes_len(1..=8).map(Mutation::Extend)),
        (
            2,
            r#gen::tuple((r#gen::usize_range(0..=last), r#gen::u8_range(0..=7)))
                .map(|(index, bit)| Mutation::Flip(index, bit)),
        ),
        (
            3,
            r#gen::tuple((
                r#gen::u8_range(0..=2),
                r#gen::frequency([
                    (1, r#gen::u64_range(0..=64)),
                    (
                        2,
                        r#gen::constant_from(vec![
                            u64::MAX,
                            u64::MAX / 3,
                            u64::MAX / 4,
                            u64::MAX / 12 + 1,
                            1u64 << 40,
                            1u64 << 59,
                            u64::from(u32::MAX),
                        ]),
                    ),
                ]),
                r#gen::bool(),
            ))
            .map(|(field, value, resum)| Mutation::ForgeCount {
                field,
                value,
                resum,
            }),
        ),
    ])
}

fn mutate(bytes: &[u8], mutation: &Mutation) -> Vec<u8> {
    let mut out = bytes.to_vec();
    match mutation {
        Mutation::Truncate(offset) => out.truncate(*offset),
        Mutation::Extend(extra) => out.extend_from_slice(extra),
        Mutation::Flip(index, bit) => out[*index] ^= 1u8 << *bit,
        Mutation::ForgeCount {
            field,
            value,
            resum,
        } => {
            let start = 12 + usize::from(*field) * 8;
            out[start..start + 8].copy_from_slice(&value.to_le_bytes());
            if *resum {
                let checksum = reference_checksum(&out);
                out[36..44].copy_from_slice(&checksum.to_le_bytes());
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
enum Corrupt {
    /// A valid mesh written by write_mesh_shm_to, then mutated.
    Mutated(MeshBuffers, Mutation),
    /// Arbitrary buffers, valid or not, in a well-formed file with a correct checksum.
    Forged(MeshBuffers),
}

#[tear_pbt::test]
fn p_shm_3_corrupt_files_are_safe() {
    let mutated = valid_mesh().flat_map(|mesh| {
        let len = mesh
            .encoded_len()
            .expect("a small mesh has an encoded length") as usize;
        r#gen::tuple((r#gen::constant(mesh), mutation_gen(len)))
            .map(|(mesh, mutation)| Corrupt::Mutated(mesh, mutation))
    });
    let cases = r#gen::frequency([(3, mutated), (1, any_mesh().map(Corrupt::Forged))]);

    property(cases, |cx, case| {
        let file = TempPath::new("corrupt");
        let bytes = match &case {
            Corrupt::Mutated(mesh, mutation) => {
                cx.collect(match mutation {
                    Mutation::Truncate(_) => "truncate",
                    Mutation::Extend(_) => "extend",
                    Mutation::Flip(_, _) => "flip",
                    Mutation::ForgeCount { resum: false, .. } => "forged count",
                    Mutation::ForgeCount { resum: true, .. } => "forged count + checksum",
                });
                write_mesh_shm_to(file.path(), mesh).expect("write the source mesh");
                let written = fs::read(file.path()).expect("read the source encoding");
                prop_assert_eq!(written.len(), reference_encoded_len(mesh));
                mutate(&written, mutation)
            }
            Corrupt::Forged(mesh) => {
                cx.collect("forged file");
                reference_encode(mesh)
            }
        };
        fs::write(file.path(), &bytes).expect("write the corrupted encoding");

        let (result, peak) = peak_alloc_during(|| read_mesh_shm(file.path()));
        prop_assert!(
            peak <= bytes.len() + 4096,
            "reading a {}-byte file allocated {peak} bytes at once ({case:?})",
            bytes.len()
        );

        let sound = reference_decode(&bytes);
        match (result, sound) {
            (Ok(loaded), Some(expected)) => {
                cx.collect_in("outcome", "read");
                prop_assert!(
                    loaded.validate().is_ok(),
                    "the reader returned a mesh that fails validate(): {loaded:?}"
                );
                prop_assert!(
                    same_bits(&loaded, &expected),
                    "the reader returned {loaded:?}, but the file holds {expected:?}"
                );
            }
            (Ok(loaded), None) => prop_assert!(
                false,
                "an inconsistent file ({case:?}) was read as {loaded:?}"
            ),
            (Err(e), Some(expected)) => {
                cx.collect_in("outcome", "refused (invalid mesh)");
                prop_assert!(
                    expected.validate().is_err(),
                    "a consistent file holding a mesh that passes validate() was refused: {e}"
                );
            }
            (Err(_), None) => cx.collect_in("outcome", "refused (inconsistent file)"),
        }
    })
    .check();
}
