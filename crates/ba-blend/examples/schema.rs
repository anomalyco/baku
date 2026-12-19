//! Refresh the pinned schema and record initializers after a Blender upgrade.
//! Input: an uncompressed factory startup save with Noise Texture and Color
//! Ramp nodes added to Material. Run from this crate with the save's path.
//! Never retain arbitrary DATA payloads, old pointers or an entire startup file.
use ba_blend::{Blend, Dna};
use flate2::{Compression, write::GzEncoder};
use std::{env, fs, io::Write};

fn clear_pointers(dna: &Dna, index: usize, bytes: &mut [u8], depth: usize) {
    assert!(depth < 64, "recursive by-value field");
    for field in &dna.structure(index).unwrap().fields {
        let data = &mut bytes[field.offset..field.offset + field.size];
        if field.pointer {
            data.fill(0)
        } else if let Some(child) = dna.find(dna.type_name(field.ty)) {
            let width = dna.structure(child).unwrap().size;
            for item in data.chunks_exact_mut(width) {
                clear_pointers(dna, child, item, depth + 1);
            }
        }
    }
}
fn save(name: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut out = GzEncoder::new(fs::File::create(name)?, Compression::best());
    out.write_all(bytes)?;
    out.finish()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = fs::read(env::args_os().nth(1).ok_or("startup file required")?)?;
    let file = Blend::parse(&input)?;
    let dna = file.dna();
    let mut defaults = vec![];
    for (name, id) in [
        ("FileGlobal", ""),
        ("WorkSpace", "Layout"),
        ("ARegion", ""),
        ("RegionView3D", ""),
        ("View3D", ""),
        ("Scene", "Scene"),
        ("ToolSettings", ""),
        ("ViewLayer", ""),
        ("Base", ""),
        ("LayerCollection", ""),
        ("Collection", "Scene Collection"),
        ("CollectionObject", ""),
        ("Object", "Cube"),
        ("Camera", "Camera"),
        ("Lamp", "Light"),
        ("Mesh", "Cube"),
        ("World", "World"),
        ("Material", "Material"),
        ("bNodeTree", "Shader Nodetree"),
        ("ColorBand", ""),
        ("NodeTexNoise", ""),
    ] {
        let index = dna.find(name).ok_or(name)?;
        let screen = file
            .ids("SN")
            .find(|s| s.id_name() == "Layout")
            .ok_or("Layout")?;
        let area = screen
            .list("areabase")
            .find(|a| a.int("spacetype") == 1)
            .ok_or("viewport")?;
        let region = area
            .list("regionbase")
            .find(|r| r.int("regiontype") == 0)
            .ok_or("window")?;
        let v = match name {
            // GLOB and REND share an administrative sentinel address.
            "FileGlobal" => file.ids("GLOB").next(),
            "ARegion" => Some(region),
            "View3D" => area.list("spacedata").next(),
            "RegionView3D" => region.follow("regiondata"),
            "bNodeTree" => file
                .ids("MA")
                .find(|m| m.id_name() == "Material")
                .and_then(|m| m.follow("nodetree")),
            _ => file
                .blocks()
                .iter()
                .filter(|b| b.sdna == index)
                .filter_map(|b| file.get(b.old))
                .find(|v| id.is_empty() || v.id_name() == id),
        }
        .ok_or(name)?;
        assert_eq!(v.ty(), name);
        let mut data = v.bytes().to_vec();
        clear_pointers(dna, index, &mut data, 0);
        let mut clear = |key: &str| {
            let f = v.field(key).unwrap();
            data[f.offset()..f.offset() + f.bytes().len()].fill(0);
        };
        if v.field("id").is_some() {
            for field in [
                "id.name",
                "id.tag",
                "id.us",
                "id.icon_id",
                "id.recalc",
                "id.recalc_up_to_undo_push",
                "id.recalc_after_undo_push",
                "id.session_uid",
                "id.deep_hash",
            ] {
                clear(field)
            }
        }
        match name {
            "FileGlobal" => {
                clear("build_commit_timestamp");
                clear("build_hash");
                clear("filename")
            }
            "Lamp" | "World" => clear("use_nodes"),
            _ => {}
        }
        defaults.extend((index as u32).to_le_bytes());
        defaults.extend(data);
    }
    save("src/dna.bin.gz", &dna.encode()?)?;
    save("src/defaults.bin.gz", &defaults)?;
    Ok(())
}
