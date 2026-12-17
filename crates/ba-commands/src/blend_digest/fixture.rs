/// Build a minimal legacy 64-bit little-endian `.blend` containing one SDNA block and the
/// given `(code, sdna_index, old_addr, nr, payload)` blocks, for pure-Rust digest unit tests.
type SynthBlock<'a> = ([u8; 4], usize, u64, usize, &'a [u8]);

pub fn synthetic_blend(
    types: &[(&str, u16)],
    structs: &[(usize, &[(&str, usize)])],
    blocks: &[SynthBlock<'_>],
) -> Vec<u8> {
    let mut names: Vec<&str> = Vec::new();
    for (_, members) in structs {
        for (name, _) in *members {
            if !names.contains(name) {
                names.push(name);
            }
        }
    }
    let mut dna = Vec::new();
    dna.extend_from_slice(b"SDNA");
    let push_names = |buf: &mut Vec<u8>, tag: &[u8; 4], items: &[&str]| {
        buf.extend_from_slice(tag);
        buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for item in items {
            buf.extend_from_slice(item.as_bytes());
            buf.push(0);
        }
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    };
    push_names(&mut dna, b"NAME", &names);
    let type_names: Vec<&str> = types.iter().map(|(n, _)| *n).collect();
    push_names(&mut dna, b"TYPE", &type_names);
    dna.extend_from_slice(b"TLEN");
    for (_, sz) in types {
        dna.extend_from_slice(&sz.to_le_bytes());
    }
    while dna.len() % 4 != 0 {
        dna.push(0);
    }
    dna.extend_from_slice(b"STRC");
    dna.extend_from_slice(&(structs.len() as u32).to_le_bytes());
    for (ti, members) in structs {
        dna.extend_from_slice(&(*ti as u16).to_le_bytes());
        dna.extend_from_slice(&(members.len() as u16).to_le_bytes());
        for (mname, mt) in *members {
            let ni = names.iter().position(|n| n == mname).unwrap();
            dna.extend_from_slice(&(*mt as u16).to_le_bytes());
            dna.extend_from_slice(&(ni as u16).to_le_bytes());
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"BLENDER-v503");
    let push_block =
        |buf: &mut Vec<u8>, code: [u8; 4], sdna: usize, old: u64, nr: usize, data: &[u8]| {
            buf.extend_from_slice(&code);
            buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
            buf.extend_from_slice(&old.to_le_bytes());
            buf.extend_from_slice(&(sdna as u32).to_le_bytes());
            buf.extend_from_slice(&(nr as u32).to_le_bytes());
            buf.extend_from_slice(data);
        };
    for &(code, sdna, old, nr, data) in blocks {
        push_block(&mut out, code, sdna, old, nr, data);
    }
    push_block(&mut out, *b"DNA1", 0, 0, 1, &dna);
    push_block(&mut out, *b"ENDB", 0, 0, 0, &[]);
    out
}

/// A pose channel with authored transform / IK inputs surrounding the
/// evaluation results. No saved pointers or offsets from a particular build.
pub fn pose_scene(authored: [u32; 2], evaluated: [u32; 5]) -> Vec<u8> {
    let mut channel = Vec::new();
    for (word, count) in [
        (authored[0], 3),
        (evaluated[0], 16),
        (evaluated[1], 16),
        (evaluated[2], 16),
        (evaluated[3], 3),
        (evaluated[4], 3),
        (authored[1], 3),
    ] {
        channel.extend(word.to_le_bytes().repeat(count));
    }
    let mut id = [0; 26];
    id[..5].copy_from_slice(b"OBRig");
    synthetic_blend(
        &[
            ("char", 1),
            ("short", 2),
            ("float", 4),
            ("ID", 26),
            ("bPoseChannel", 240),
        ],
        &[
            (3, &[("name[16]", 0), ("flag", 1), ("*lib", 0)]),
            (
                4,
                &[
                    ("loc[3]", 2),
                    ("chan_mat[4][4]", 2),
                    ("pose_mat[4][4]", 2),
                    ("constinv[4][4]", 2),
                    ("pose_head[3]", 2),
                    ("pose_tail[3]", 2),
                    ("limitmin[3]", 2),
                ],
            ),
        ],
        &[(*b"OB\0\0", 0, 1, 1, &id), (*b"DATA", 1, 2, 1, &channel)],
    )
}
