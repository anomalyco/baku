//! The 5.3 writer emits smooth faces by default. Add the optional boolean
//! face attribute to its mesh when the evaluated output contains flat faces.
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::{Blend, Block, Endian};

pub(super) fn add_sharp_faces(bytes: Vec<u8>, address: u64, flags: &[u8]) -> Result<Vec<u8>> {
    if flags.iter().all(|f| f & 1 != 0) {
        return Ok(bytes);
    }
    let blend = Blend::parse(&bytes)?;
    let mesh = blend.get(address).context("mesh address")?;
    let storage = mesh
        .field("attribute_storage")
        .context("5.3 AttributeStorage required")?;
    if storage
        .array("dna_attributes")
        .any(|a| a.string("name") == "sharp_face")
    {
        return Ok(bytes);
    }
    let header = blend.header();
    ensure!(
        header.endian == Endian::Little && header.pointer_size == 8,
        "unsupported writer layout"
    );
    let block = *storage
        .block(storage.ptr("dna_attributes"))
        .context("missing attributes")?;
    ensure!(
        storage.int("dna_attributes_num") == i64::try_from(block.count)?,
        "unexpected attribute count"
    );
    let dna = blend.dna();
    let array_type = dna.find("AttributeArray").context("AttributeArray")?;
    let mut data = vec![0u8; dna.structure(array_type).unwrap().size];
    let mut attr = vec![0u8; dna.structure(block.sdna).context("Attribute")?.size];
    let write = |record: &mut [u8], sdna, field: &str, value: u64| -> Result<()> {
        let f = dna.field(sdna, field).context("missing attribute field")?;
        ensure!(
            f.size <= 8 && (f.size == 8 || value < 1 << (8 * f.size)),
            "attribute field overflow"
        );
        record[f.offset..f.offset + f.size].copy_from_slice(&value.to_le_bytes()[..f.size]);
        Ok(())
    };
    let mut address_cursor = blend.blocks().iter().map(|b| b.old).max().unwrap();
    let mut inserted = Vec::new();
    let mut append = |sdna, payload: &[u8]| -> Result<u64> {
        address_cursor = address_cursor
            .checked_add(16)
            .context("DATA address overflow")?;
        inserted.extend(
            Block {
                code: *b"DATA",
                old: address_cursor,
                sdna,
                count: 1,
                len: payload.len(),
                start: 0,
            }
            .encode(header)?,
        );
        inserted.extend(payload);
        Ok(address_cursor)
    };
    let sharp = flags
        .iter()
        .map(|f| u8::from(f & 1 == 0))
        .collect::<Vec<_>>();
    write(&mut data, array_type, "data", append(0, &sharp)?)?;
    write(&mut data, array_type, "size", flags.len() as u64)?;
    write(&mut attr, block.sdna, "domain", 2)?;
    write(&mut attr, block.sdna, "name", append(0, b"sharp_face\0")?)?;
    write(&mut attr, block.sdna, "data", append(array_type, &data)?)?;
    let count = storage
        .field("dna_attributes_num")
        .context("attribute count")?;
    ensure!(count.bytes().len() == 4, "attribute limit");
    let next_count = block
        .count
        .checked_add(1)
        .and_then(|n| u32::try_from(n).ok())
        .context("attribute limit")?;
    let offset = blend.block(address).unwrap().start + count.offset();
    let mut out = bytes[..block.start - header.block_size()].to_vec();
    out.get_mut(offset..offset + 4)
        .context("invalid attribute storage")?
        .copy_from_slice(&next_count.to_le_bytes());
    out.extend(inserted);
    out.extend(
        Block {
            count: next_count as usize,
            len: block.len + attr.len(),
            ..block
        }
        .encode(header)?,
    );
    out.extend(blend.payload(&block));
    out.extend(attr);
    out.extend(&bytes[block.start + block.len..]);
    Ok(out)
}
