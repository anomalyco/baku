//! Preserve editable FONT data for Blender instead of baking the BSG1 glyph
//! mesh into an irreversible approximation of the builtin typeface.
use super::{Blocks, Record};
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block};
use serde_json::Value;
use std::collections::HashMap;

fn id(b: &mut Blocks<'_>, old: u64, code: [u8; 4], r: Record<'_>) -> Result<Vec<u8>> {
    let mut bytes = Block {
        old,
        code,
        sdna: r.index,
        start: 0,
        len: r.bytes.len(),
        count: 1,
    }
    .encode(b.header)?;
    bytes.extend(r.bytes);
    bytes.append(&mut b.data);
    Ok(bytes)
}
fn curve(
    b: &mut Blocks<'_>,
    data: &Value,
    old: u64,
    font: u64,
    mat: Option<u64>,
) -> Result<Vec<u8>> {
    let mut r = b.record("Curve")?;
    let name = data["name"].as_str().context("missing font name")?;
    r.text("id.name", &format!("CU{name}"))?;
    r.set("id.us", 1)?;
    for (field, v) in [
        ("type", 4),
        ("texflag", 3),
        ("twist_mode", 3),
        ("pathlen", 100),
        ("flag", 4166),
        ("resolu", 12),
        ("resolv", 12),
        ("fill_solver", 1),
        ("fill_rule", 1),
        ("totbox", 1),
        ("actbox", 1),
    ] {
        r.set(field, v)?;
    }
    for key in ["width", "linedist", "wordspace", "bevfac2"] {
        r.float(key, 1.)?;
    }
    for field in ["vfont", "vfontb", "vfonti", "vfontbi"] {
        r.set(field, font)?;
    }
    r.float("smallcaps_scale", 0.75)?;
    r.float("ulheight", 0.05)?;
    for (src, dst) in [
        ("size", "fsize"),
        ("space_character", "spacing"),
        ("extrude", "ext1"),
        ("bevel_depth", "ext2"),
    ] {
        let x = data[src].as_f64().context("missing text setting")? as f32;
        ensure!(x.is_finite(), "invalid text setting");
        r.float(dst, x)?;
    }
    r.set(
        "bevresol",
        data["bevel_resolution"]
            .as_u64()
            .context("invalid bevel resolution")?,
    )?;
    r.set(
        "spacemode",
        match data["align_x"].as_str() {
            Some("CENTER") => 1,
            Some("RIGHT") => 2,
            _ => 0,
        },
    )?;
    r.set(
        "align_y",
        match data["align_y"].as_str() {
            Some("TOP") => 0,
            Some("CENTER") => 2,
            Some("BOTTOM_BASELINE") => 3,
            Some("BOTTOM") => 4,
            _ => 1,
        },
    )?;
    let s = data["body"].as_str().context("missing font body")?;
    ensure!(s.len() <= 1_000_000 && !s.contains('\0'), "invalid text");
    let chars = s.chars().count();
    r.set("len", s.len() as u64)?;
    r.set("len_wchar", chars as u64)?;
    r.set("pos", chars as u64)?;
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize((bytes.len() + 1).next_multiple_of(4), 0);
    r.set("str", b.emit(0, 1, &bytes)?)?;
    let info = b.record("CharInfo")?;
    r.set(
        "strinfo",
        b.emit(
            info.index,
            chars + 1,
            &vec![0; info.bytes.len() * (chars + 1)],
        )?,
    )?;
    r.set("tb", b.push(b.record("TextBox")?)?)?;
    if let Some(mat) = mat {
        r.set("totcol", 1)?;
        r.set("mat", b.emit(0, 1, &mat.to_le_bytes())?)?;
    }
    id(b, old, *b"CU\0\0", r)
}

pub(super) fn replace(
    file: &Blend<'_>,
    b: &mut Blocks<'_>,
    studio: &Value,
    additions: &mut Vec<u8>,
) -> Result<HashMap<u64, Vec<u8>>> {
    let mut replacements = HashMap::new();
    let mut font = None;
    for ob in file.ids("OB") {
        let Some(o) =
            crate::studio::named(&studio["objects"], ob.id_name()).filter(|o| o["type"] == "FONT")
        else {
            continue;
        };
        let data = crate::studio::named(&studio["fonts"], o["data"].as_str().context("font name")?)
            .context("missing font")?;
        let vf = match font {
            Some(f) => f,
            None => {
                let f = b.alloc()?;
                let mut r = b.record("VFont")?;
                r.text("id.name", "VFBfont")?;
                r.text("name", "<builtin>")?;
                r.set("id.us", 1)?;
                additions.extend(id(b, f, *b"VF\0\0", r)?);
                font = Some(f);
                f
            }
        };
        let mat = file
            .ids("MA")
            .find(|m| o["material"] == m.id_name())
            .map(|m| m.old());
        let old = ob.ptr("data");
        let mut r = b.record("Object")?;
        r.bytes.copy_from_slice(ob.bytes());
        r.set("type", 4)?;
        r.set("totcol", u64::from(mat.is_some()))?;
        r.set("actcol", u64::from(mat.is_some()))?;
        if mat.is_some() {
            r.set("mat", b.emit(0, 1, &[0; 8])?)?;
            r.set("matbits", b.emit(0, 1, &[0; 4])?)?;
        }
        replacements.insert(ob.old(), id(b, ob.old(), *b"OB\0\0", r)?);
        replacements.insert(old, curve(b, data, old, vf, mat)?);
    }
    Ok(replacements)
}
