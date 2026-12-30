#![cfg(unix)]
//! T18 — GPU-free and GPU-gated black-box tests for Baku physics:
//! cloth, softbody, garment/wardrobe caches and hair/curves.
//!
//! Properties covered (see Wave 1 blueprint):
//! - P-BB-18-1  presets & discovery contract (CLI + RPC + describe)
//! - P-BB-18-2  bake request validation (shrinkable PBT, raw v6 RPC)
//! - P-BB-18-3  garment material validation (shrinkable PBT, Blood)
//! - P-BB-18-4  wardrobe/hair/soft-body declaration validation & rollback (Blood)
//! - P-BB-18-5  static curves authoring, .blend save/reopen, Cycles CPU render
//! - P-BB-18-6  GPU-off and BLENDER fail-closed bake validation (CLI + RPC)
//! - P-BB-18-7  hair groom CPU settle invariants & determinism (shrinkable PBT)
//! - P-BB-18-8  bake.clear idempotence and scene lifecycle (RPC)
//! - P-BB-18-9  curves authoring geometry validation (shrinkable PBT)
//! - P-BB-18-10..16 GPU cloth/softbody/wardrobe/hair solves (ignored unless --gpu)

use ba_tear_bb::oracles::{image_diff, read_blend, read_image};
use ba_tear_bb::{
    Client, CmdOut, Daemon, DaemonOpts, ErrorCode, Sandbox, bb_property, require_cycles,
    require_gpu,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tear_host::Failure;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn fmsg(f: Failure) -> String {
    format!("{}: {}", f.name.unwrap_or_default(), f.message)
}

fn run_blood_cmd(
    sb: &Sandbox,
    session: &str,
    code: &str,
    extra: &[&str],
    args: &[(&str, String)],
) -> CmdOut {
    let pairs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (*k, v.as_str())).collect();
    sb.run_blood_args(session, code, extra, &pairs)
        .expect("spawn ba run")
}

fn assert_blood_error(out: &CmdOut, prop: &str) -> Value {
    out.assert_err(prop);
    let err = out.err_json().expect("stderr JSON error envelope");
    assert_eq!(
        err["error"]["code"],
        "SCRIPT_ERROR",
        "{prop}: {}",
        out.summary()
    );
    assert_eq!(
        err["error"]["details"]["rolled_back"],
        true,
        "{prop}: {}",
        out.summary()
    );
    assert!(
        !err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "{prop}: empty error message"
    );
    err
}

fn assert_cli_error(out: &CmdOut, prop: &str, exit: i32, code: &str) -> Value {
    out.assert_exit(prop, exit);
    let err = out.err_json().expect("stderr JSON error envelope");
    assert_eq!(err["error"]["code"], code, "{prop}: {}", out.summary());
    assert!(
        !err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "{prop}: empty error message"
    );
    let hint = err["error"]["fix_hint"].as_str().unwrap_or("").trim();
    if code == "PARSE_ERROR" {
        // Some CLI usage errors carry their usage text in the message instead of a hint.
        assert!(
            !hint.is_empty()
                || err["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Usage:"),
            "{prop}: CLI parse error needs a usage fix_hint or Usage message"
        );
    } else {
        assert!(!hint.is_empty(), "{prop}: empty fix_hint");
    }
    err
}

fn expect_rpc_error(
    client: &mut Client,
    prop: &str,
    cmd: &str,
    params: Value,
    code: ErrorCode,
    needle: &str,
) -> Result<(), String> {
    let reply = client.call(cmd, params).map_err(fmsg)?;
    let body = reply.expect_err(prop, code).map_err(fmsg)?;
    let text = format!("{} {:?}", body.message, body.details);
    if !text.contains(needle) {
        return Err(format!(
            "{prop}: error text {text:?} does not name {needle:?}"
        ));
    }
    Ok(())
}

fn parse_kv_line(line: &str) -> BTreeMap<String, String> {
    line.split_whitespace()
        .filter_map(|token| token.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn stdout_lines(stdout: &str) -> Vec<BTreeMap<String, String>> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(parse_kv_line)
        .collect()
}

fn f32_arg(v: f32) -> String {
    format!("{v:.6}")
}

fn quantize_f32(v: f32) -> f32 {
    format!("{v:.6}").parse::<f32>().expect("formatted f32")
}

const SCRIPT_EXPORT_BSG1: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let descriptor = baku.arg_str("descriptor", "")
    let arena = baku.arg_str("arena", "")
    let frame = baku.arg_u32("frame", 0u32)
    s.frame(frame)?
    provide { std.mem.Arena } {
        let desc = try { std.ffi.CStr.from_str(descriptor)? } catch {
            std.Malformed { .. } => fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "bad descriptor path" }
        }
        let arena_c = try { std.ffi.CStr.from_str(arena)? } catch {
            std.Malformed { .. } => fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "bad arena path" }
        }
        baku.scene_export_bsg1(s.handle, desc, arena_c, 64u32, 48u32, 1u32)?
    }
}
"#;

struct DressedMesh {
    positions: Vec<[f64; 3]>,
    faces: Vec<Vec<u64>>,
}

struct BsgSnapshot {
    root: [u8; 32],
    slabs: BTreeMap<[u8; 32], Vec<u8>>,
}

fn bsg_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32, String> {
    let chunk = bytes
        .get(at..at + 4)
        .ok_or_else(|| format!("BSG1 {what}: truncated u32"))?;
    Ok(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
}

fn bsg_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64, String> {
    let chunk = bytes
        .get(at..at + 8)
        .ok_or_else(|| format!("BSG1 {what}: truncated u64"))?;
    Ok(u64::from_le_bytes([
        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
    ]))
}

fn bsg_hash(bytes: &[u8], at: usize, what: &str) -> Result<[u8; 32], String> {
    let chunk = bytes
        .get(at..at + 32)
        .ok_or_else(|| format!("BSG1 {what}: truncated hash"))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(chunk);
    Ok(out)
}

fn bsg_id(bytes: &[u8], at: usize, what: &str) -> Result<[u8; 16], String> {
    let chunk = bytes
        .get(at..at + 16)
        .ok_or_else(|| format!("BSG1 {what}: truncated id"))?;
    let mut out = [0u8; 16];
    out.copy_from_slice(chunk);
    Ok(out)
}

fn parse_bsg1(descriptor: &[u8], arena: &[u8]) -> Result<BsgSnapshot, String> {
    if descriptor.len() < 128 || &descriptor[..4] != b"BSG1" {
        return Err("bad BSG1 descriptor header".into());
    }
    if bsg_u32(descriptor, 4, "header")? != 1 {
        return Err("unsupported BSG1 descriptor version".into());
    }
    let count = bsg_u32(descriptor, 24, "entry count")? as usize;
    if descriptor.len() != 128 + count * 64 {
        return Err(format!(
            "BSG1 descriptor length {} != 128 + 64*{count}",
            descriptor.len()
        ));
    }
    let root = bsg_hash(descriptor, 32, "root")?;
    let mut slabs = BTreeMap::new();
    let mut offset = 0usize;
    for index in 0..count {
        let entry = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let hash = bsg_hash(entry, 0, "entry hash")?;
        let byte_len = bsg_u64(entry, 48, "entry byte_len")? as usize;
        let bytes = arena
            .get(offset..offset + byte_len)
            .ok_or_else(|| format!("BSG1 arena truncated at slab {index}"))?;
        slabs.insert(hash, bytes.to_vec());
        let padding = if byte_len == 0 {
            64
        } else {
            (64 - byte_len % 64) % 64
        };
        offset += byte_len + padding;
    }
    Ok(BsgSnapshot { root, slabs })
}

type DirEntry = ([u8; 16], [u8; 32]);

impl BsgSnapshot {
    fn slab(&self, hash: [u8; 32], what: &str) -> Result<&[u8], String> {
        self.slabs
            .get(&hash)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("BSG1 missing slab for {what}"))
    }

    fn string(&self, hash: [u8; 32], what: &str) -> Result<String, String> {
        let bytes = self.slab(hash, what)?;
        let len = bsg_u32(bytes, 4, what)? as usize;
        let text = bytes
            .get(8..8 + len)
            .ok_or_else(|| format!("BSG1 {what}: truncated string"))?;
        String::from_utf8(text.to_vec()).map_err(|e| format!("BSG1 {what}: {e}"))
    }

    fn directory(&self, hash: [u8; 32], what: &str) -> Result<Vec<DirEntry>, String> {
        if hash == [0u8; 32] {
            return Ok(Vec::new());
        }
        let bytes = self.slab(hash, what)?;
        if !bytes.len().is_multiple_of(48) {
            return Err(format!("BSG1 {what}: bad directory size {}", bytes.len()));
        }
        let mut out = Vec::new();
        for row in bytes.as_chunks::<48>().0 {
            out.push((bsg_id(row, 0, what)?, bsg_hash(row, 16, what)?));
        }
        Ok(out)
    }

    fn mesh_named(&self, name: &str) -> Result<DressedMesh, String> {
        let root = self.slab(self.root, "root")?;
        if root.len() < 376 {
            return Err(format!("BSG1 root record is {} bytes", root.len()));
        }
        let pages = self.slab(bsg_hash(root, 56, "root.pages")?, "root.pages")?;
        if !pages.len().is_multiple_of(32) {
            return Err(format!("BSG1 pages slab is {} bytes", pages.len()));
        }
        let geometry = self.directory(bsg_hash(root, 88, "root.geometry")?, "geometry")?;
        for page_hash in pages.as_chunks::<32>().0 {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(page_hash);
            if hash == [0u8; 32] {
                continue;
            }
            let page = self.slab(hash, "entity page")?;
            if !page.len().is_multiple_of(48) {
                return Err(format!("BSG1 entity page is {} bytes", page.len()));
            }
            for row in page.as_chunks::<48>().0 {
                let entity = self.slab(bsg_hash(row, 16, "entity hash")?, "entity")?;
                if entity.len() < 232 {
                    return Err(format!("BSG1 entity record is {} bytes", entity.len()));
                }
                let name_hash = bsg_hash(entity, 200, "entity.name")?;
                if name_hash == [0u8; 32] || self.string(name_hash, "entity name")? != name {
                    continue;
                }
                let geom_id = bsg_id(entity, 32, "entity.geometry")?;
                let record_hash = geometry
                    .iter()
                    .find(|(id, _)| *id == geom_id)
                    .map(|(_, hash)| *hash)
                    .ok_or_else(|| {
                        format!("BSG1 mesh {geom_id:?} missing from geometry directory")
                    })?;
                let record = self.slab(record_hash, "mesh record")?;
                if record.len() < 336 {
                    return Err(format!("BSG1 mesh record is {} bytes", record.len()));
                }
                let vertices = bsg_u32(record, 8, "mesh.vertices")? as usize;
                let triangles = bsg_u32(record, 12, "mesh.triangles")? as usize;
                let position_bytes =
                    self.slab(bsg_hash(record, 16, "mesh.positions")?, "mesh positions")?;
                let index_bytes =
                    self.slab(bsg_hash(record, 48, "mesh.indices")?, "mesh indices")?;
                let position_bytes = position_bytes
                    .get(..vertices.checked_mul(12).ok_or("vertex count overflow")?)
                    .ok_or_else(|| format!("BSG1 {name}: truncated positions"))?;
                let index_bytes = index_bytes
                    .get(..triangles.checked_mul(12).ok_or("triangle count overflow")?)
                    .ok_or_else(|| format!("BSG1 {name}: truncated indices"))?;
                let mut positions = Vec::with_capacity(vertices);
                for chunk in position_bytes.as_chunks::<12>().0 {
                    let read = |offset: usize| {
                        f64::from(f32::from_le_bytes([
                            chunk[offset],
                            chunk[offset + 1],
                            chunk[offset + 2],
                            chunk[offset + 3],
                        ]))
                    };
                    positions.push([read(0), read(4), read(8)]);
                }
                let mut faces = Vec::with_capacity(triangles);
                for chunk in index_bytes.as_chunks::<12>().0 {
                    let read = |offset: usize| {
                        u64::from(u32::from_le_bytes([
                            chunk[offset],
                            chunk[offset + 1],
                            chunk[offset + 2],
                            chunk[offset + 3],
                        ]))
                    };
                    faces.push(vec![read(0), read(4), read(8)]);
                }
                return Ok(DressedMesh { positions, faces });
            }
        }
        Err(format!("BSG1 snapshot has no mesh named {name}"))
    }
}

/// Export the dressed scene at `frame` as BSG1 through the direct engine exporter.
/// Unlike `mesh.evaluate`, `scene_export_bsg1` calls `snapshot_for_render`, which
/// stages the session's live cloth/soft-body overlay at that frame.
fn export_dressed_snapshot(
    sb: &Sandbox,
    session: &str,
    frame: u32,
    tag: &str,
    prop: &str,
) -> Result<BsgSnapshot, String> {
    let descriptor = sb.path(format!("{tag}-f{frame}.bsg1"));
    let arena = sb.path(format!("{tag}-f{frame}.arena"));
    let out = run_blood_cmd(
        sb,
        session,
        SCRIPT_EXPORT_BSG1,
        &[],
        &[
            ("descriptor", descriptor.to_string_lossy().into_owned()),
            ("arena", arena.to_string_lossy().into_owned()),
            ("frame", frame.to_string()),
        ],
    );
    if !out.success() {
        return Err(format!(
            "{prop}: BSG1 export at frame {frame} failed: {}",
            out.summary()
        ));
    }
    let descriptor =
        fs::read(&descriptor).map_err(|e| format!("{prop}: read {descriptor:?}: {e}"))?;
    let arena = fs::read(&arena).map_err(|e| format!("{prop}: read {arena:?}: {e}"))?;
    parse_bsg1(&descriptor, &arena).map_err(|e| format!("{prop}: {e}"))
}

fn grid_rest(n: u32, vertical: bool) -> Vec<[f64; 3]> {
    let m = n + 1;
    let mut out = Vec::with_capacity((m * m) as usize);
    for j in 0..m {
        for i in 0..m {
            let fx = f64::from(i) / f64::from(n) - 0.5;
            let fy = f64::from(j) / f64::from(n) - 0.5;
            if vertical {
                out.push([fx, 0.0, fy]);
            } else {
                out.push([fx, fy, 0.0]);
            }
        }
    }
    out
}

fn all_finite(positions: &[[f64; 3]]) -> bool {
    positions.iter().all(|p| p.iter().all(|v| v.is_finite()))
}

fn max_abs(positions: &[[f64; 3]]) -> f64 {
    positions
        .iter()
        .flat_map(|p| p.iter())
        .fold(0.0_f64, |a, &b| a.max(b.abs()))
}

struct Bcloth {
    key: [u8; 32],
    frame: u32,
    vertices: u32,
    positions: Vec<[f32; 3]>,
}

fn parse_bcloth(bytes: &[u8]) -> Result<Bcloth, String> {
    const HEADER: usize = 8 + 32 + 4 + 4;
    const CHECKSUM: usize = 32;
    if bytes.len() < HEADER + CHECKSUM {
        return Err(format!("BCLOTH01 too short: {} bytes", bytes.len()));
    }
    if &bytes[..8] != b"BCLOTH01" {
        return Err("bad BCLOTH01 magic".into());
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&bytes[8..40]);
    let frame = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
    let vertices = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
    let body = HEADER + vertices as usize * 12;
    if bytes.len() != body + CHECKSUM {
        return Err(format!(
            "BCLOTH01 length {} != header+body+checksum {}",
            bytes.len(),
            body + CHECKSUM
        ));
    }
    let sum = blake3::hash(&bytes[..body]);
    if sum.as_bytes()[..] != bytes[body..] {
        return Err("BCLOTH01 blake3 checksum mismatch".into());
    }
    let mut positions = Vec::with_capacity(vertices as usize);
    for chunk in bytes[HEADER..body].as_chunks::<12>().0 {
        let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        if ![x, y, z].iter().all(|v| v.is_finite()) {
            return Err("BCLOTH01 has a non-finite vertex".into());
        }
        positions.push([x, y, z]);
    }
    Ok(Bcloth {
        key,
        frame,
        vertices,
        positions,
    })
}

fn hex16(bytes: &[u8]) -> String {
    bytes.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn cache_dirs(root: &Path) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    if !root.exists() {
        return Ok(out);
    }
    for entry in fs::read_dir(root).map_err(|e| format!("read_dir {}: {e}", root.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            out.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    out.sort();
    Ok(out)
}

fn temp_files(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") || name.starts_with(".ba-bake-") {
                out.push(name);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Blood snippets
// ---------------------------------------------------------------------------

const SCRIPT_MATERIAL: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let kg = baku.arg_f32("kg", 0.3)
    let st = baku.arg_f32("st", 0.00004)
    let sh = baku.arg_f32("sh", 0.0009)
    let b0 = baku.arg_f32("b0", 1600.0)
    let b1 = baku.arg_f32("b1", 1600.0)
    let b2 = baku.arg_f32("b2", 1600.0)
    let po = baku.arg_f32("po", 0.1)
    let base = baku.garment_material("linen")?
    let m = baku.GarmentMaterial {
        kg_m2: kg,
        stretch: [st, st],
        shear: sh,
        poisson: po,
        max_stretch: base.max_stretch,
        bend: [b0, b1, b2],
        bend_hardening: base.bend_hardening,
        crease_angle: base.crease_angle,
        crease_rate: base.crease_rate,
        damping: base.damping,
        thickness: base.thickness,
        friction: base.friction,
        body_friction: base.body_friction,
        drag: base.drag,
        skin_drag: base.skin_drag,
        lift: base.lift
    }
    let sheet = s.plane("Sheet", 1.0, 1.0)?.at(0.0, 0.0, 1.0)?
    let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.of(m))], last_frame: 2u32 })?
    std.sys.Stdio.write_out(std.bytes.of_str("ok\n")) ?? ()
}
"#;

const SCRIPT_DECL_VALIDATION: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "bad_xyz")
    let mat = s.material("M", baku.pbr(0.8, 0.3, 0.2, 0.0, 0.5))?
    if mode == "cloth_frames0" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let _ = sheet.cloth(baku.Cloth { frames: 0u32 }, [0.0, 0.0, 0.0, 0.0], [])?
    } else if mode == "cloth_self_collider" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let _ = sheet.cloth(baku.Cloth { frames: 2u32 }, [0.0, 0.0, 0.0, 0.0], [sheet.id])?
    } else if mode == "cloth_bad_pins" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let _ = sheet.cloth(baku.Cloth { frames: 2u32 }, [0.5, 0.5], [])?
    } else if mode == "soft_frames0" {
        let blob = s.box("Blob", 0.2, 0.2, 0.2)?
        let _ = blob.soft_body(baku.Cloth { frames: 0u32 }, baku.SoftBody { resolution: 2u32 }, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [])?
    } else if mode == "soft_bad_pins" {
        let blob = s.box("Blob", 0.2, 0.2, 0.2)?
        let _ = blob.soft_body(baku.Cloth { frames: 2u32 }, baku.SoftBody { resolution: 2u32 }, [0.0, 0.0], [])?
    } else if mode == "hair_frames0" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.hair(baku.Hair { frames: 0u32 }, [])?
    } else if mode == "hair_elastic" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.hair(baku.Hair { frames: 2u32, elastic: 2u32 }, [])?
    } else if mode == "hair_on_mesh" {
        let box = s.box("Box", 0.2, 0.2, 0.2)?
        let _ = box.hair(baku.Hair { frames: 2u32 }, [])?
    } else if mode == "groom_frames0" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.hair_groom(baku.HairGroom { frames: 0u32 }, baku.NO_SKIN_MESH, [], [], [])?
    } else if mode == "groom_struct" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.hair_groom(baku.HairGroom { struct_size: 7u32, frames: 2u32 }, baku.NO_SKIN_MESH, [], [], [])?
    } else if mode == "groom_bool" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.hair_settle(baku.HairGroom { frames: 2u32, double_sided: 2u32 }, baku.NO_SKIN_MESH, [], [], [])?
    } else if mode == "curves_short" {
        let _ = s.curves("Bad", mat, [0.0, 0.0, 0.0], [0.001, 0.001], [0u32, 2u32])?
    } else if mode == "curves_offsets" {
        let _ = s.curves("Bad", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 1u32, 2u32])?
    } else if mode == "curves_neg_radius" {
        let _ = s.curves("Bad", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [-0.001, 0.001], [0u32, 2u32])?
    } else if mode == "curves_update_count" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.curves_update([0.0, 0.0, 0.0], [0.001])?
    } else if mode == "curves_attr_name" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.curves_attribute("position", .Point, 3u32, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1])?
    } else if mode == "curves_attr_width" {
        let guides = s.curves("Guides", mat, [0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.001, 0.001], [0u32, 2u32])?
        let _ = guides.curves_attribute("fade", .Point, 5u32, [0.0, 0.0])?
    } else if mode == "curves_shape" {
        s.curves_shape(3u32, 2u32)?
    } else if mode == "wardrobe_none" {
        let _ = s.wardrobe(baku.Wardrobe { garments: [], last_frame: 2u32 })?
    } else if mode == "wardrobe_group" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?.vertex_group("Pin", [1.0, 1.0, 0.0, 0.0])?
        let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.linen()).pinned("Missing")], last_frame: 2u32 })?
    } else if mode == "wardrobe_weights" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.linen()).pinned_by([1.0, 0.0])], last_frame: 2u32 })?
    } else if mode == "wardrobe_poisson" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let base = baku.garment_material("linen")?
        let m = baku.GarmentMaterial {
            kg_m2: base.kg_m2,
            stretch: base.stretch,
            shear: base.shear,
            poisson: 0.5,
            max_stretch: base.max_stretch,
            bend: base.bend,
            bend_hardening: base.bend_hardening,
            crease_angle: base.crease_angle,
            crease_rate: base.crease_rate,
            damping: base.damping,
            thickness: base.thickness,
            friction: base.friction,
            body_friction: base.body_friction,
            drag: base.drag,
            skin_drag: base.skin_drag,
            lift: base.lift
        }
        let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.of(m))], last_frame: 2u32 })?
    } else if mode == "wardrobe_bias" {
        let sheet = s.plane("Sheet", 1.0, 1.0)?
        let base = baku.garment_material("linen")?
        let m = baku.GarmentMaterial {
            kg_m2: base.kg_m2,
            stretch: base.stretch,
            shear: base.shear,
            poisson: base.poisson,
            max_stretch: base.max_stretch,
            bend: [100.0, 100.0, 1.0],
            bend_hardening: base.bend_hardening,
            crease_angle: base.crease_angle,
            crease_rate: base.crease_rate,
            damping: base.damping,
            thickness: base.thickness,
            friction: base.friction,
            body_friction: base.body_friction,
            drag: base.drag,
            skin_drag: base.skin_drag,
            lift: base.lift
        }
        let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.of(m))], last_frame: 2u32 })?
    } else {
        let _ = s.box("Bad", 1.0, 1.0, 1.0)?
        let _ = s.wardrobe(baku.Wardrobe { garments: [], last_frame: 2u32 })?
    }
    std.sys.Stdio.write_out(std.bytes.of_str("unexpected-ok\n")) ?? ()
}
"#;

const SCRIPT_DECLARE_VALID: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let sheet = s.plane("Sheet", 1.0, 1.0)?.at(0.0, 0.0, 1.0)?.vertex_group("Pin", [1.0, 1.0, 0.0, 0.0])?
    let base = baku.garment_material("linen")?
    let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.of(base)).pinned("Pin")], last_frame: 2u32 })?
    std.sys.Stdio.write_out(std.bytes.of_str("declared\n")) ?? ()
}
"#;

const SCRIPT_CURVES_SAVE_RENDER: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let path = baku.arg_str("path", "")
    let mat = s.material("Hair", baku.pbr(0.9, 0.4, 0.15, 0.0, 0.45).emit(1.0, 0.55, 0.2, 4.0))?
    let guides = s.curves("Guides", mat,
        [-0.12, 0.0, 0.0, -0.12, 0.0, 0.1, -0.12, 0.0, 0.2, -0.12, 0.0, 0.3,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.0, 0.3,
          0.12, 0.0, 0.0, 0.12, 0.0, 0.1, 0.12, 0.0, 0.2, 0.12, 0.0, 0.3],
        [0.02, 0.018, 0.016, 0.014, 0.02, 0.018, 0.016, 0.014, 0.02, 0.018, 0.016, 0.014],
        [0u32, 4u32, 8u32, 12u32])?
    let _ = guides.curves_attribute("fade", .Point, 1u32, [1.0, 0.8, 0.6, 0.4, 1.0, 0.8, 0.6, 0.4, 1.0, 0.8, 0.6, 0.4])?
    let _ = guides.curves_attribute("tint", .Strand, 3u32, [1.0, 0.2, 0.1, 0.2, 1.0, 0.1, 0.1, 0.2, 1.0])?
    let _ = s.add_camera("Hero", baku.camera(50.0).at(0.0, -1.0, 0.15).look_at(0.0, 0.0, 0.15))?.activate()?
    s.light(baku.point(200.0, 0.1).at(0.5, -0.8, 0.8))?
    s.save_blend(path, 0u32)?
    std.sys.Stdio.write_out(std.bytes.of_str("authored\n")) ?? ()
}
"#;

const SCRIPT_HAIR_SETTLE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let ns = baku.arg_u32("ns", 3u32)
    let np = baku.arg_u32("np", 4u32)
    let len = baku.arg_f32("len", 0.08)
    let steps = baku.arg_u32("steps", 32u32)
    let tol = baku.arg_f32("tol", 0.0001)
    let mat = s.material("HairMat", baku.pbr(0.1, 0.05, 0.02, 0.0, 0.6))?
    let xyz: Vec<f32> = []
    let radii: Vec<f32> = []
    let offsets: Vec<u32> = []
    let total = 0u32
    let j = 0u32
    let denom = (np - 1u32).to_f32()
    while j < ns {
        offsets.push(total)
        let i = 0u32
        while i < np {
            let t = i.to_f32() / denom
            xyz.push((j.to_f32() - (ns - 1u32).to_f32() * 0.5) * 0.02)
            xyz.push(0.0)
            xyz.push(t * len)
            radii.push(0.001)
            total = total + 1u32
            i = i + 1u32
        }
        j = j + 1u32
    }
    offsets.push(total)
    let a = s.curves("GuidesA", mat, xyz, radii, offsets)?
    let b = s.curves("GuidesB", mat, xyz, radii, offsets)?
    let sa = a.hair_settle(baku.HairGroom { frames: 1u32, settle_steps: steps, settle_tol: tol, margin: 0.001, gravity: [0.0, 0.0, 0.0] }, baku.NO_SKIN_MESH, [0.0, 0.0, -1.0, 0.05], [], [])?
    let sb = b.hair_settle(baku.HairGroom { frames: 1u32, settle_steps: steps, settle_tol: tol, margin: 0.001, gravity: [0.0, 0.0, 0.0] }, baku.NO_SKIN_MESH, [0.0, 0.0, -1.0, 0.05], [], [])?
    std.sys.Stdio.write_out(std.bytes.of_str("a_steps=${sa.steps} a_converged=${sa.converged} a_disp=${sa.max_disp} a_peak=${sa.peak_strain} a_pen=${sa.max_penetration}\n")) ?? ()
    std.sys.Stdio.write_out(std.bytes.of_str("b_steps=${sb.steps} b_converged=${sb.converged} b_disp=${sb.max_disp} b_peak=${sb.peak_strain} b_pen=${sb.max_penetration}\n")) ?? ()
}
"#;

const SCRIPT_CURVES_SHAPE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let ns = baku.arg_u32("ns", 2u32)
    let np = baku.arg_u32("np", 3u32)
    let r = baku.arg_f32("r", 0.001)
    let mat = s.material("M", baku.pbr(0.8, 0.3, 0.2, 0.0, 0.5))?
    let xyz: Vec<f32> = []
    let radii: Vec<f32> = []
    let offsets: Vec<u32> = []
    let total = 0u32
    let j = 0u32
    while j < ns {
        offsets.push(total)
        let i = 0u32
        while i < np {
            xyz.push(j.to_f32() * 0.03)
            xyz.push(0.0)
            xyz.push(i.to_f32() * 0.05 + j.to_f32() * 0.01)
            radii.push(r)
            total = total + 1u32
            i = i + 1u32
        }
        j = j + 1u32
    }
    offsets.push(total)
    let guides = s.curves("Guides", mat, xyz, radii, offsets)?
    let fade: Vec<f32> = []
    let k = 0u32
    while k < total {
        fade.push(0.5)
        k = k + 1u32
    }
    let _ = guides.curves_attribute("fade", .Point, 1u32, fade)?
    std.sys.Stdio.write_out(std.bytes.of_str("ok\n")) ?? ()
}
"#;

const SCRIPT_CLOTH_GRID: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n = baku.arg_u32("n", 6u32)
    let frames = baku.arg_u32("frames", 6u32)
    let windx = baku.arg_f32("windx", 0.0)
    let windy = baku.arg_f32("windy", 0.0)
    let windy2 = baku.arg_f32("windy2", 0.0)
    let grav = baku.arg_f32("grav", -9.81)
    let pin_side = baku.arg_bool("pin", true)
    let vertical = baku.arg_bool("vertical", false)
    let two = baku.arg_bool("two", false)
    let m = n + 1u32
    let xyz: Vec<f32> = []
    let pins: Vec<f32> = []
    let j = 0u32
    while j < m {
        let i = 0u32
        while i < m {
            let fx = i.to_f32() / n.to_f32() - 0.5
            let fy = j.to_f32() / n.to_f32() - 0.5
            xyz.push(fx)
            if vertical {
                xyz.push(0.0)
                xyz.push(fy)
            } else {
                xyz.push(fy)
                xyz.push(0.0)
            }
            if pin_side && i == 0u32 {
                pins.push(1.0)
            } else {
                pins.push(0.0)
            }
            i = i + 1u32
        }
        j = j + 1u32
    }
    let indices: Vec<u32> = []
    let j2 = 0u32
    while j2 < n {
        let i2 = 0u32
        while i2 < n {
            let a = j2 * m + i2
            let b = a + 1u32
            let c = a + m
            let d = c + 1u32
            indices.push(a)
            indices.push(b)
            indices.push(d)
            indices.push(a)
            indices.push(d)
            indices.push(c)
            i2 = i2 + 1u32
        }
        j2 = j2 + 1u32
    }
    let cfg = baku.Cloth { frames: frames, wind: [windx, windy, 0.0], gravity: [0.0, 0.0, grav], substeps: 12u32 }
    let sheet = s.mesh("Sheet", xyz, indices)?.smooth(180.0)?
    let _ = sheet.cloth(cfg, pins, [])?
    if two {
        let cfg2 = baku.Cloth { frames: frames, wind: [windx, windy2, 0.0], gravity: [0.0, 0.0, grav], substeps: 12u32 }
        let other = s.mesh("SheetB", xyz, indices)?.smooth(180.0)?
        let _ = other.cloth(cfg2, pins, [])?
    }
}
"#;

const SCRIPT_CLOTH_SPHERE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n = baku.arg_u32("n", 6u32)
    let frames = baku.arg_u32("frames", 6u32)
    let m = n + 1u32
    let xyz: Vec<f32> = []
    let pins: Vec<f32> = []
    let j = 0u32
    while j < m {
        let i = 0u32
        while i < m {
            let fx = i.to_f32() / n.to_f32() - 0.5
            let fy = j.to_f32() / n.to_f32() - 0.5
            xyz.push(fx)
            xyz.push(fy)
            xyz.push(0.0)
            if (i == 0u32 || i == n) && (j == 0u32 || j == n) {
                pins.push(1.0)
            } else {
                pins.push(0.0)
            }
            i = i + 1u32
        }
        j = j + 1u32
    }
    let indices: Vec<u32> = []
    let j2 = 0u32
    while j2 < n {
        let i2 = 0u32
        while i2 < n {
            let a = j2 * m + i2
            let b = a + 1u32
            let c = a + m
            let d = c + 1u32
            indices.push(a)
            indices.push(b)
            indices.push(d)
            indices.push(a)
            indices.push(d)
            indices.push(c)
            i2 = i2 + 1u32
        }
        j2 = j2 + 1u32
    }
    let ball = s.sphere("Ball", 0.25, 16)?.at(0.0, 0.0, 0.75)?
    let sheet = s.mesh("Sheet", xyz, indices)?.smooth(180.0)?.at(0.0, 0.0, 1.0)?
    let _ = sheet.cloth(baku.Cloth { frames: frames, substeps: 12u32 }, pins, [ball.id])?
}
"#;

const SCRIPT_SOFTBODY: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let frames = baku.arg_u32("frames", 6u32)
    let floor = s.box("Floor", 2.0, 2.0, 0.1)?.at(0.0, 0.0, -0.05)?
    let blob = s.box("Blob", 0.2, 0.2, 0.2)?.at(0.0, 0.0, 0.2)?.smooth(180.0)?
    let _ = blob.soft_body(baku.Cloth { frames: frames }, baku.SoftBody { resolution: 2u32, material: 0u32 }, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [floor.id])?
    let blob2 = s.box("Blob2", 0.2, 0.2, 0.2)?.at(0.0, 0.0, 0.2)?.smooth(180.0)?
    let _ = blob2.soft_body(baku.Cloth { frames: frames }, baku.SoftBody { resolution: 2u32, material: 0u32 }, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [floor.id])?
}
"#;

const SCRIPT_WARDROBE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let n = baku.arg_u32("n", 6u32)
    let frames = baku.arg_u32("frames", 5u32)
    let wind = baku.arg_f32("wind", 0.0)
    let cache = baku.arg_str("cache", "")
    let m = n + 1u32
    let xyz: Vec<f32> = []
    let pins: Vec<f32> = []
    let j = 0u32
    while j < m {
        let i = 0u32
        while i < m {
            let fx = i.to_f32() / n.to_f32() - 0.5
            let fy = j.to_f32() / n.to_f32() - 0.5
            xyz.push(fx)
            xyz.push(fy)
            xyz.push(0.0)
            if i == 0u32 {
                pins.push(1.0)
            } else {
                pins.push(0.0)
            }
            i = i + 1u32
        }
        j = j + 1u32
    }
    let indices: Vec<u32> = []
    let j2 = 0u32
    while j2 < n {
        let i2 = 0u32
        while i2 < n {
            let a = j2 * m + i2
            let b = a + 1u32
            let c = a + m
            let d = c + 1u32
            indices.push(a)
            indices.push(b)
            indices.push(d)
            indices.push(a)
            indices.push(d)
            indices.push(c)
            i2 = i2 + 1u32
        }
        j2 = j2 + 1u32
    }
    let sheet = s.mesh("Sheet", xyz, indices)?.at(0.0, 0.0, 0.5)?.vertex_group("Pin", pins)?
    let body = s.box("Body", 2.0, 2.0, 0.1)?.at(0.0, 0.0, 0.2)?
    let w = s.wardrobe(baku.Wardrobe {
        garments: [sheet.garment(baku.Fabric.linen()).pinned("Pin")],
        bodies: [baku.GarmentBody.mesh(body).with_gap(0.002)],
        wind: .Some { value: baku.GarmentWind { velocity: [wind, 0.0, 0.0], gust: 0.0, turbulence: 0.0, eddy: 0.5, seed: 1u32 } },
        last_frame: frames,
        substeps: 8u32,
        cache: cache
    })?
    std.sys.Stdio.write_out(std.bytes.of_str("wardrobe=${w}\n")) ?? ()
}
"#;

const SCRIPT_WARDROBE_STATS: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let st = s.wardrobe_stats(0u32)?
    std.sys.Stdio.write_out(std.bytes.of_str("solved=${st.solved} loaded=${st.loaded} damaged=${st.damaged} vertices=${st.vertices} frame=${st.frame}\n")) ?? ()
}
"#;

const SCRIPT_HAIR_LEGACY: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let path = baku.arg_str("path", "")
    let mat = s.material("Hair", baku.pbr(0.9, 0.4, 0.15, 0.0, 0.45).emit(1.0, 0.55, 0.2, 4.0))?
    let guides = s.curves("Strands", mat,
        [-0.08, 0.0, 0.0, -0.08, 0.0, 0.07, -0.08, 0.0, 0.14, -0.08, 0.0, 0.21,
          0.08, 0.0, 0.0, 0.08, 0.0, 0.07, 0.08, 0.0, 0.14, 0.08, 0.0, 0.21],
        [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
        [0u32, 4u32, 8u32])?
    let _ = guides.hair(baku.Hair { frames: 3u32, gravity: [0.0, 0.0, -9.81] }, [0.0, 0.0, 0.1, 0.02])?
    let _ = s.add_camera("Hero", baku.camera(50.0).at(0.0, -0.9, 0.12).look_at(0.0, 0.0, 0.12))?.activate()?
    s.light(baku.point(200.0, 0.1).at(0.5, -0.7, 0.7))?
    s.save_blend(path, 0u32)?
    std.sys.Stdio.write_out(std.bytes.of_str("hair-ok\n")) ?? ()
}
"#;

const SCRIPT_HAIR_GROOM: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let path = baku.arg_str("path", "")
    let mat = s.material("Hair", baku.pbr(0.9, 0.4, 0.15, 0.0, 0.45).emit(1.0, 0.55, 0.2, 4.0))?
    let guides = s.curves("Guides", mat,
        [-0.08, 0.0, 0.0, -0.08, 0.0, 0.08, -0.08, 0.0, 0.16, -0.08, 0.0, 0.24,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.0, 0.0, 0.16, 0.0, 0.0, 0.24,
          0.08, 0.0, 0.0, 0.08, 0.0, 0.08, 0.08, 0.0, 0.16, 0.08, 0.0, 0.24],
        [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
        [0u32, 4u32, 8u32, 12u32])?
    let _ = guides.hair_groom(baku.HairGroom { frames: 3u32, settle_steps: 8u32, gravity: [0.0, 0.0, -9.81] }, baku.NO_SKIN_MESH, [0.0, 0.0, 0.5, 0.05], [], [])?
    let st = guides.hair_settle(baku.HairGroom { frames: 1u32, settle_steps: 16u32, settle_tol: 0.0005, margin: 0.001, gravity: [0.0, 0.0, -9.81] }, baku.NO_SKIN_MESH, [0.0, 0.0, 0.5, 0.05], [], [])?
    let _ = s.add_camera("Hero", baku.camera(50.0).at(0.0, -0.9, 0.12).look_at(0.0, 0.0, 0.12))?.activate()?
    s.light(baku.point(200.0, 0.1).at(0.5, -0.7, 0.7))?
    s.save_blend(path, 0u32)?
    std.sys.Stdio.write_out(std.bytes.of_str("steps=${st.steps} converged=${st.converged} disp=${st.max_disp} peak=${st.peak_strain} pen=${st.max_penetration}\n")) ?? ()
}
"#;

const SCRIPT_SEED_CLEAR: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
    let _ = s.plane("Sheet", 1.0, 1.0)?.at(0.0, 0.0, 1.0)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-18-1: Presets & discovery contract
// ---------------------------------------------------------------------------

fn check_cloth_presets(v: &Value) -> Result<(), String> {
    let expected: [(&str, [f64; 7]); 7] = [
        (
            "cotton_twill",
            [0.24, 0.00004, 0.0009, 1600.0, 1.1, 0.12, 0.45],
        ),
        ("denim", [0.43, 0.00002, 0.0004, 600.0, 1.2, 0.08, 0.55]),
        (
            "wool_coat",
            [0.56, 0.00005, 0.0007, 430.0, 1.35, 0.09, 0.62],
        ),
        ("silk", [0.07, 0.00008, 0.002, 18000.0, 0.75, 0.28, 0.21]),
        ("leather", [0.72, 0.00003, 0.0003, 220.0, 1.04, 0.06, 0.52]),
        ("jersey", [0.18, 0.001, 0.005, 4600.0, 1.15, 0.15, 0.51]),
        ("linen", [0.19, 0.00003, 0.001, 1100.0, 1.08, 0.14, 0.39]),
    ];
    let rows = v.as_array().ok_or("cloth presets is not an array")?;
    if rows.len() != expected.len() {
        return Err(format!(
            "cloth presets count {} != {}",
            rows.len(),
            expected.len()
        ));
    }
    for (row, (name, values)) in rows.iter().zip(expected) {
        let obj = row.as_object().ok_or("preset row is not an object")?;
        if obj.len() != 8 {
            return Err(format!("preset {name} has {} keys, expected 8", obj.len()));
        }
        if obj.get("name").and_then(Value::as_str) != Some(name) {
            return Err(format!("preset name mismatch: {row}"));
        }
        let keys = [
            "kg_m2", "stretch", "shear", "bend", "drag", "lift", "friction",
        ];
        for (idx, key) in keys.iter().enumerate() {
            let got = obj
                .get(*key)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("preset {name} missing {key}: {row}"))?;
            if !got.is_finite() || (got - values[idx]).abs() > 1e-5 {
                return Err(format!(
                    "preset {name}.{key} = {got}, expected {}",
                    values[idx]
                ));
            }
        }
    }
    Ok(())
}

fn check_softbody_presets(v: &Value) -> Result<(), String> {
    let expected: [(&str, [f64; 5]); 6] = [
        ("flesh", [1000.0, 18000.0, 0.49, 3.0, 0.45]),
        ("muscle", [1060.0, 60000.0, 0.495, 2.0, 0.4]),
        ("cushion_foam", [60.0, 30000.0, 0.22, 4.0, 0.6]),
        ("silicone_rubber", [1100.0, 350000.0, 0.49, 1.2, 0.7]),
        ("jelly", [1030.0, 12000.0, 0.495, 0.65, 0.35]),
        ("firm_rubber", [1150.0, 2500000.0, 0.485, 1.5, 0.8]),
    ];
    let rows = v.as_array().ok_or("softbody presets is not an array")?;
    if rows.len() != expected.len() {
        return Err(format!(
            "softbody presets count {} != {}",
            rows.len(),
            expected.len()
        ));
    }
    for (row, (name, values)) in rows.iter().zip(expected) {
        let obj = row.as_object().ok_or("preset row is not an object")?;
        if obj.len() != 6 {
            return Err(format!("preset {name} has {} keys, expected 6", obj.len()));
        }
        if obj.get("name").and_then(Value::as_str) != Some(name) {
            return Err(format!("preset name mismatch: {row}"));
        }
        if obj.get("poisson_ratio").and_then(Value::as_f64) >= Some(0.5) {
            return Err(format!("preset {name} poisson_ratio must be < 0.5"));
        }
        let keys = [
            "density",
            "youngs_modulus",
            "poisson_ratio",
            "damping",
            "friction",
        ];
        for (idx, key) in keys.iter().enumerate() {
            let got = obj
                .get(*key)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("preset {name} missing {key}: {row}"))?;
            if !got.is_finite() || (got - values[idx]).abs() > 1e-4 {
                return Err(format!(
                    "preset {name}.{key} = {got}, expected {}",
                    values[idx]
                ));
            }
        }
    }
    Ok(())
}

/// P-BB-18-1: cloth/softbody preset tables (CLI + RPC) and command discovery
/// (`ba describe --full --json`, unknown command/subcommand exit codes).
#[test]
fn p_bb_18_1_presets_and_discovery_contract() {
    let sb = Sandbox::new("t18-presets").expect("sandbox");

    let cloth_cli = sb.ba(&["cloth", "presets"]).expect("ba cloth presets");
    cloth_cli.assert_ok("P-BB-18-1");
    let cloth_value = cloth_cli.result().expect("cloth presets json");
    check_cloth_presets(&cloth_value).unwrap_or_else(|e| panic!("P-BB-18-1: {e}"));

    let cloth_alias = sb.ba(&["cloth.presets"]).expect("ba cloth.presets");
    cloth_alias.assert_ok("P-BB-18-1");
    let cloth_alias_value = cloth_alias.result().expect("cloth.presets json");
    check_cloth_presets(&cloth_alias_value).unwrap_or_else(|e| panic!("P-BB-18-1: {e}"));

    let soft_cli = sb
        .ba(&["softbody", "presets"])
        .expect("ba softbody presets");
    soft_cli.assert_ok("P-BB-18-1");
    let soft_value = soft_cli.result().expect("softbody presets json");
    check_softbody_presets(&soft_value).unwrap_or_else(|e| panic!("P-BB-18-1: {e}"));

    let bad_form = sb
        .ba(&["cloth.presets", "presets"])
        .expect("ba cloth.presets presets");
    assert_cli_error(&bad_form, "P-BB-18-1", 2, "PARSE_ERROR");

    assert_eq!(
        cloth_alias_value, cloth_value,
        "P-BB-18-1: cloth.presets alias differs from cloth presets"
    );
    let soft_alias = sb.ba(&["softbody.presets"]).expect("ba softbody.presets");
    soft_alias.assert_ok("P-BB-18-1");
    let soft_alias_value = soft_alias.result().expect("softbody.presets json");
    check_softbody_presets(&soft_alias_value).unwrap_or_else(|e| panic!("P-BB-18-1: {e}"));
    assert_eq!(
        soft_alias_value, soft_value,
        "P-BB-18-1: softbody.presets alias differs from softbody presets"
    );

    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("t18p")).expect("start daemon");
    let mut client = daemon.client().expect("client");
    // cloth.*/softbody.* solves and presets are CLI aliases over script functions,
    // never wire commands: the daemon must refuse them as unknown commands.
    for alias in [
        "cloth.presets",
        "softbody.presets",
        "cloth.solve",
        "softbody.solve",
    ] {
        expect_rpc_error(
            &mut client,
            "P-BB-18-1",
            alias,
            json!({}),
            ErrorCode::UnknownCommand,
            alias,
        )
        .unwrap_or_else(|e| panic!("{e}"));
    }

    let describe_cloth = sb
        .ba(&["describe", "cloth.solve", "--full", "--json"])
        .expect("describe cloth.solve");
    describe_cloth.assert_ok("P-BB-18-1");
    let cloth_schema = describe_cloth.result().expect("cloth.solve schema");
    assert_eq!(cloth_schema["name"], "cloth.solve", "P-BB-18-1");
    let cloth_props = &cloth_schema["params_schema"]["properties"];
    assert_eq!(
        cloth_props["method"]["enum"],
        json!(["LAYERS", "GARMENT"]),
        "P-BB-18-1"
    );
    assert_eq!(cloth_props["frames"]["minimum"], 1, "P-BB-18-1");
    assert_eq!(cloth_props["frames"]["maximum"], 10000, "P-BB-18-1");
    assert_eq!(cloth_props["iterations"]["minimum"], 1, "P-BB-18-1");
    assert_eq!(cloth_props["iterations"]["maximum"], 2, "P-BB-18-1");
    let cloth_presets = cloth_props["preset"]["enum"]
        .as_array()
        .expect("cloth preset enum");
    for name in ["denim", "linen", "silk_charmeuse", "heavy_denim"] {
        assert!(
            cloth_presets.iter().any(|v| v == name),
            "P-BB-18-1: cloth preset enum missing {name}"
        );
    }

    let describe_soft = sb
        .ba(&["describe", "softbody.solve", "--full", "--json"])
        .expect("describe softbody.solve");
    describe_soft.assert_ok("P-BB-18-1");
    let soft_schema = describe_soft.result().expect("softbody.solve schema");
    assert_eq!(soft_schema["name"], "softbody.solve", "P-BB-18-1");
    let soft_props = &soft_schema["params_schema"]["properties"];
    assert_eq!(
        soft_props["solver"]["enum"],
        json!(["AUTO", "GPU", "BLENDER"]),
        "P-BB-18-1"
    );
    assert_eq!(soft_props["frames"]["minimum"], 1, "P-BB-18-1");
    assert_eq!(soft_props["frames"]["maximum"], 10000, "P-BB-18-1");
    assert_eq!(soft_props["frame_start"]["type"], "integer", "P-BB-18-1");
    assert_eq!(
        soft_props["preset"]["enum"],
        json!([
            "flesh",
            "muscle",
            "cushion_foam",
            "silicone_rubber",
            "jelly",
            "firm_rubber"
        ]),
        "P-BB-18-1"
    );

    let describe_bake = sb
        .ba(&["describe", "bake.physics", "--full", "--json"])
        .expect("describe bake.physics");
    describe_bake.assert_ok("P-BB-18-1");
    let bake_schema = describe_bake.result().expect("bake.physics schema");
    assert_eq!(bake_schema["name"], "bake.physics", "P-BB-18-1");
    let bake_props = &bake_schema["params_schema"]["properties"];
    let kinds = bake_props["kind"]["enum"].as_array().expect("kind enum");
    for kind in ["CLOTH", "SOFT_BODY", "AUTO", "POINT_CACHE"] {
        assert!(
            kinds.iter().any(|v| v == kind),
            "P-BB-18-1: bake kind enum missing {kind}"
        );
    }
    let solvers = bake_props["solver"]["enum"]
        .as_array()
        .expect("solver enum");
    for solver in ["AUTO", "GPU", "BLENDER"] {
        assert!(
            solvers.iter().any(|v| v == solver),
            "P-BB-18-1: bake solver enum missing {solver}"
        );
    }

    let unknown = sb.ba(&["definitely.not.a.command"]).expect("unknown cmd");
    assert_cli_error(&unknown, "P-BB-18-1", 2, "UNKNOWN_COMMAND");
    let bad_sub = sb
        .ba(&["cloth", "definitely-not-a-subcommand"])
        .expect("bad sub");
    assert_cli_error(&bad_sub, "P-BB-18-1", 2, "PARSE_ERROR");
    let bad_soft = sb
        .ba(&["softbody", "definitely-not-a-subcommand"])
        .expect("bad sub");
    assert_cli_error(&bad_soft, "P-BB-18-1", 2, "PARSE_ERROR");
}

// ---------------------------------------------------------------------------
// P-BB-18-2: Bake request validation (shrinkable PBT)
// ---------------------------------------------------------------------------

fn invalid_bake_case(case: u32, v: i32) -> (Value, ErrorCode, &'static str) {
    let bad_names = [
        "bogus",
        "silk_extra",
        "denim2",
        "COTTON_TWILL",
        "cotton",
        "",
    ];
    let bad_methods = ["GARMENT2", "Layer", "", "layers"];
    match case {
        0 => (
            json!({"kind": "CLOTH", "gpu_cloth": {"nope": v}}),
            ErrorCode::ValidationError,
            "gpu_cloth",
        ),
        1 => {
            let name = bad_names[(v.rem_euclid(6)) as usize];
            (
                json!({"kind": "CLOTH", "gpu_cloth": {"preset": name}}),
                ErrorCode::ValidationError,
                "preset",
            )
        }
        2 => {
            let method = bad_methods[(v.rem_euclid(4)) as usize];
            (
                json!({"kind": "CLOTH", "gpu_cloth": {"method": method}}),
                ErrorCode::ValidationError,
                "method",
            )
        }
        3 => {
            let r = if v >= 0 { 41 + v } else { v - 1 };
            (
                json!({"kind": "SOFT_BODY", "gpu_softbody": {"resolution": r}}),
                ErrorCode::ValidationError,
                "resolution",
            )
        }
        4 => {
            let s = if v >= 0 { 21 + v } else { 7 + v };
            (
                json!({"kind": "SOFT_BODY", "gpu_softbody": {"substeps": s}}),
                ErrorCode::ValidationError,
                "substeps",
            )
        }
        5 => {
            let g = if v >= 0 {
                1.1 + f64::from(v) * 0.5
            } else {
                -0.1 + f64::from(v) * 0.5
            };
            (
                json!({"kind": "SOFT_BODY", "gpu_softbody": {"goal_stiffness": g}}),
                ErrorCode::ValidationError,
                "goal_stiffness",
            )
        }
        6 => {
            let it = if v >= 0 { 9 + v } else { v };
            (
                json!({"kind": "SOFT_BODY", "gpu_softbody": {"iterations": it}}),
                ErrorCode::ValidationError,
                "iterations",
            )
        }
        7 => (
            json!({"kind": "SOFT_BODY", "gpu_cloth": {}}),
            ErrorCode::ValidationError,
            "gpu_cloth",
        ),
        8 => (
            json!({"kind": "CLOTH", "gpu_softbody": {}}),
            ErrorCode::ValidationError,
            "gpu_softbody",
        ),
        9 => {
            let base = v.abs() % 4;
            (
                json!({"kind": "CLOTH", "frame_start": base + 3, "frame_end": base}),
                ErrorCode::ValidationError,
                "frame_end",
            )
        }
        10 => (
            json!({"kind": "CLOTH", "overwrite": 2}),
            ErrorCode::ValidationError,
            "overwrite",
        ),
        11 => (
            json!({"kind": "CLOTH", "objects": [""]}),
            ErrorCode::ValidationError,
            "objects",
        ),
        12 => (
            json!({"kind": "CLOTH", "solver": "BLENDER"}),
            ErrorCode::InvalidState,
            "BLENDER",
        ),
        13 => (
            json!({"kind": "SOFT_BODY", "solver": "BLENDER"}),
            ErrorCode::InvalidState,
            "BLENDER",
        ),
        14 => (
            json!({"kind": "CLOTH", "frame_step": 2}),
            ErrorCode::InvalidState,
            "frame_step",
        ),
        _ => (
            json!({"kind": "NOT_A_KIND"}),
            ErrorCode::ValidationError,
            "kind",
        ),
    }
}

/// P-BB-18-2: Random invalid `bake.physics` requests over the raw v6 socket fail
/// closed with VALIDATION_ERROR (with parameter paths) or INVALID_STATE, never
/// INTERNAL_ERROR, and every error carries a message and fix_hint (M-ALL-2).
#[test]
fn p_bb_18_2_bake_request_validation_property() {
    let sb = Sandbox::new("t18-bake-val").expect("sandbox");
    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("t18v")).expect("start daemon");
    let mut client = daemon.client().expect("client");

    bb_property(
        "P-BB-18-2",
        30,
        gens::tuple((gens::u32_range(0..=15), gens::i32_range(-3..=3))),
        |_cx, (case, v)| -> Result<(), String> {
            let (params, expected, needle) = invalid_bake_case(case, v);
            expect_rpc_error(
                &mut client,
                "P-BB-18-2",
                "bake.physics",
                params,
                expected,
                needle,
            )
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-18-3: Garment material validation (shrinkable PBT)
// ---------------------------------------------------------------------------

/// P-BB-18-3: Random `GarmentMaterial` fields passed through `Fabric.of` into
/// `Scene.wardrobe`. The independent oracle mirrors BaGarmentMaterial validity:
/// positive mass/stretch/shear, Poisson in [0, 0.5), bias bend >= 0.2499*(warp+weft).
#[test]
fn p_bb_18_3_garment_material_property() {
    let sb = Sandbox::new("t18-mat").expect("sandbox");
    let generator = gens::tuple((
        gens::f32_range(-0.2..=0.5),
        gens::f32_range(-0.001..=0.002),
        gens::f32_range(-0.001..=0.003),
        gens::f32_range(0.0..=900.0),
        gens::f32_range(0.0..=900.0),
        gens::f32_range(0.0..=900.0),
        gens::f32_range(-0.1..=0.6),
    ));
    bb_property("P-BB-18-3", 20, generator, |_cx, (kg, st, sh, b0, b1, b2, po)| -> Result<(), String> {
        let (kg, st, sh, b0, b1, b2, po) = (
            quantize_f32(kg),
            quantize_f32(st),
            quantize_f32(sh),
            quantize_f32(b0),
            quantize_f32(b1),
            quantize_f32(b2),
            quantize_f32(po),
        );
        let valid = kg > 0.0
            && st > 0.0
            && sh > 0.0
            && b0 >= 0.0
            && b1 >= 0.0
            && b2 >= 0.0
            && (0.0..0.5).contains(&po)
            && b2 >= 0.2499_f32 * (b0 + b1);
        let args = [
            ("kg", f32_arg(kg)),
            ("st", f32_arg(st)),
            ("sh", f32_arg(sh)),
            ("b0", f32_arg(b0)),
            ("b1", f32_arg(b1)),
            ("b2", f32_arg(b2)),
            ("po", f32_arg(po)),
        ];
        let out = run_blood_cmd(&sb, "t18mat", SCRIPT_MATERIAL, &["--reset"], &args);
        out.assert_no_legacy_error_codes("P-BB-18-3");
        if valid {
            if !out.success() {
                return Err(format!(
                    "P-BB-18-3: valid material rejected ({kg},{st},{sh},{b0},{b1},{b2},{po}): {}",
                    out.summary()
                ));
            }
            let json = out.result().map_err(|e| e.to_string())?;
            let stdout = json["stdout"].as_str().unwrap_or("");
            prop_assert!(
                stdout.trim() == "ok",
                "P-BB-18-3: valid material did not report ok: {stdout:?}"
            );
        } else {
            if out.success() {
                return Err(format!(
                    "P-BB-18-3: invalid material accepted ({kg},{st},{sh},{b0},{b1},{b2},{po})"
                ));
            }
            let err = out.err_json().map_err(|e| e.to_string())?;
            prop_assert_eq!(
                err["error"]["code"].as_str(),
                Some("SCRIPT_ERROR"),
                "P-BB-18-3: invalid material error code"
            );
            prop_assert_eq!(
                err["error"]["details"]["rolled_back"].as_bool(),
                Some(true),
                "P-BB-18-3: failed declaration must roll back"
            );
        }
        Ok(())
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-18-4: Declaration validation & rollback (Blood)
// ---------------------------------------------------------------------------

/// P-BB-18-4: Invalid wardrobe/garment/cloth/softbody/hair/groom/curves
/// declarations fail with BA_INVALID_ARGUMENT (SCRIPT_ERROR + rolled_back),
/// leave the scene untouched, and a valid wardrobe declaration survives
/// session.save -> session.open into a fresh session.
#[test]
fn p_bb_18_4_blood_declaration_validation_and_rollback() {
    let sb = Sandbox::new("t18-decl").expect("sandbox");
    let modes = [
        "cloth_frames0",
        "cloth_self_collider",
        "cloth_bad_pins",
        "soft_frames0",
        "soft_bad_pins",
        "hair_frames0",
        "hair_elastic",
        "hair_on_mesh",
        "groom_frames0",
        "groom_struct",
        "groom_bool",
        "curves_short",
        "curves_offsets",
        "curves_neg_radius",
        "curves_update_count",
        "curves_attr_name",
        "curves_attr_width",
        "curves_shape",
        "wardrobe_none",
        "wardrobe_group",
        "wardrobe_weights",
        "wardrobe_poisson",
        "wardrobe_bias",
    ];
    for mode in modes {
        let out = run_blood_cmd(
            &sb,
            "t18decl",
            SCRIPT_DECL_VALIDATION,
            &["--reset"],
            &[("mode", mode.to_string())],
        );
        assert_blood_error(&out, "P-BB-18-4");
        let inspect = sb
            .ba_json(
                "t18decl",
                "scene.object_inspect",
                &json!({"name": "Guides"}),
            )
            .expect("inspect Guides");
        assert_eq!(
            inspect.err_code().as_deref(),
            Some("NOT_FOUND"),
            "P-BB-18-4: mode {mode} leaked an object: {}",
            inspect.summary()
        );
    }

    let ok = run_blood_cmd(&sb, "t18decl", SCRIPT_DECLARE_VALID, &["--reset"], &[]);
    ok.assert_ok("P-BB-18-4");
    let ok_json = ok.result().expect("valid declare result");
    assert_eq!(ok_json["stdout"].as_str(), Some("declared\n"), "P-BB-18-4");

    let blend = sb.path("declared.blend");
    let blend_str = blend.to_string_lossy().into_owned();
    let save = sb
        .ba_json("t18decl", "session.save", &json!({"path": blend_str}))
        .expect("session.save");
    save.assert_ok("P-BB-18-4");
    let save_json = save.result().expect("save result");
    assert!(
        save_json["bytes"].as_u64().unwrap_or(0) > 100,
        "P-BB-18-4: saved .blend is empty: {save_json}"
    );
    let info = read_blend(&blend).expect("read_blend oracle");
    assert!(
        info.has_dna1 && info.has_endb && info.raw_len > 100,
        "P-BB-18-4: saved .blend is not a Baku-readable BLENDER file: {info:?}"
    );

    let open = sb
        .ba_json("t18decl2", "session.open", &json!({"path": blend_str}))
        .expect("session.open");
    open.assert_ok("P-BB-18-4");
    let open_json = open.result().expect("open result");
    assert_eq!(open_json["object_count"], 1, "P-BB-18-4: {open_json}");
    let inspect = sb
        .ba_json(
            "t18decl2",
            "scene.object_inspect",
            &json!({"name": "Sheet"}),
        )
        .expect("inspect reopened Sheet");
    inspect.assert_ok("P-BB-18-4");
    let sheet = inspect.result().expect("inspect result");
    assert_eq!(sheet["name"], "Sheet", "P-BB-18-4");
    assert_eq!(sheet["type"], "MESH", "P-BB-18-4");
}

// ---------------------------------------------------------------------------
// P-BB-18-5: Curves authoring, .blend save/reopen, Cycles CPU render
// ---------------------------------------------------------------------------

/// P-BB-18-5: Static hair curves with point/strand attributes author in Blood,
/// save to .blend, render on Cycles CPU (GPU-free), reopen and render again with
/// matching image statistics. Also exercises the negative read_blend oracle.
#[test]
fn p_bb_18_5_curves_author_save_reopen_cycles_render() {
    let Some(_cycles) = require_cycles("P-BB-18-5") else {
        return;
    };
    let sb = Sandbox::new("t18-hair-static").expect("sandbox");
    let blend = sb.path("hair.blend");
    let png1 = sb.path("hair1.png");
    let png2 = sb.path("hair2.png");
    let blend_str = blend.to_string_lossy().into_owned();
    let png1_str = png1.to_string_lossy().into_owned();
    let png2_str = png2.to_string_lossy().into_owned();

    let ok = run_blood_cmd(
        &sb,
        "t18hair",
        SCRIPT_CURVES_SAVE_RENDER,
        &[],
        &[("path", blend_str.clone())],
    );
    ok.assert_ok("P-BB-18-5");
    let ok_json = ok.result().expect("author result");
    assert_eq!(ok_json["stdout"].as_str(), Some("authored\n"), "P-BB-18-5");

    let info = read_blend(&blend).expect("read_blend oracle");
    assert!(
        info.has_dna1 && info.has_endb && info.raw_len > 1024,
        "P-BB-18-5: invalid saved .blend: {info:?}"
    );
    let render_params = |png: &str| {
        json!({
            "path": png,
            "frame": 0,
            "width": 64,
            "height": 48,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "denoise": false,
            "view": {"location": [0.0, -1.0, 0.15], "target": [0.0, 0.0, 0.15], "lens": 50.0}
        })
    };
    let render1 = sb
        .ba_json("t18hair", "render.frame", &render_params(&png1_str))
        .expect("render hair");
    render1.assert_ok("P-BB-18-5");
    let img1 = read_image(&png1).expect("read first Cycles PNG");
    assert_eq!((img1.width, img1.height), (64, 48), "P-BB-18-5");
    assert!(
        img1.non_black_frac > 0.002 && img1.mean_luma > 0.01,
        "P-BB-18-5: hair render is blank: mean={} nonblack={}",
        img1.mean_luma,
        img1.non_black_frac
    );

    let open = sb
        .ba_json("t18hair2", "session.open", &json!({"path": blend_str}))
        .expect("session.open hair.blend");
    open.assert_ok("P-BB-18-5");
    let open_json = open.result().expect("open result");
    assert!(
        open_json["object_count"].as_u64().unwrap_or(0) >= 1,
        "P-BB-18-5: reopened scene lost objects: {open_json}"
    );
    let inspect = sb
        .ba_json(
            "t18hair2",
            "scene.object_inspect",
            &json!({"name": "Guides"}),
        )
        .expect("inspect reopened Guides");
    inspect.assert_ok("P-BB-18-5");
    let detail = inspect.result().expect("inspect result");
    assert_eq!(detail["name"], "Guides", "P-BB-18-5");
    assert!(
        detail["materials"]
            .as_array()
            .is_some_and(|mats| !mats.is_empty()),
        "P-BB-18-5: reopened hair lost its material: {detail}"
    );
    let render = sb
        .ba_json("t18hair2", "render.frame", &render_params(&png2_str))
        .expect("render reopened hair");
    render.assert_ok("P-BB-18-5");

    let img2 = read_image(&png2).expect("read reopened Cycles PNG");
    assert_eq!((img2.width, img2.height), (64, 48), "P-BB-18-5");
    assert!(
        img2.non_black_frac > 0.002 && img2.mean_luma > 0.01,
        "P-BB-18-5: reopened hair render is blank: mean={} nonblack={}",
        img2.mean_luma,
        img2.non_black_frac
    );
    let diff = image_diff(&img1, &img2).expect("image_diff oracle");
    assert!(
        diff.mae < 8.0 && diff.changed_frac < 0.35,
        "P-BB-18-5: reopened render differs from original: mae={} changed={}",
        diff.mae,
        diff.changed_frac
    );
}

// ---------------------------------------------------------------------------
// P-BB-18-6: GPU-off / BLENDER fail-closed validation (CLI + RPC)
// ---------------------------------------------------------------------------

/// P-BB-18-6: On a GPU-free daemon, valid cloth/softbody solves fail closed with
/// INVALID_STATE naming the GPU requirement; `solver: BLENDER` fails with the
/// no-CPU-solver message; `frame_step != 1` is refused; malformed requests are
/// VALIDATION_ERROR; and the same codes/exit statuses are returned by CLI aliases.
#[test]
fn p_bb_18_6_gpu_off_and_blender_fail_closed() {
    let sb = Sandbox::new("t18-failclosed").expect("sandbox");
    let daemon = Daemon::start_in(&sb, DaemonOpts::supervised("t18v")).expect("start daemon");
    let mut client = daemon.client().expect("client");

    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "CLOTH", "frame_start": 1, "frame_end": 3}),
        ErrorCode::InvalidState,
        "GPU",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "SOFT_BODY", "frame_start": 1, "frame_end": 3}),
        ErrorCode::InvalidState,
        "GPU",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "CLOTH", "solver": "BLENDER"}),
        ErrorCode::InvalidState,
        "no CPU cloth solver",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "SOFT_BODY", "solver": "BLENDER"}),
        ErrorCode::InvalidState,
        "no CPU soft-body solver",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "CLOTH", "frame_step": 2}),
        ErrorCode::InvalidState,
        "frame_step",
    )
    .unwrap_or_else(|e| panic!("{e}"));

    // cloth.solve/softbody.solve are script-function aliases, not wire commands;
    // bake.physics is the wire command and enforces the same validations.
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "CLOTH", "gpu_cloth": {"preset": "nope"}}),
        ErrorCode::ValidationError,
        "preset",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "CLOTH", "frame_start": 5, "frame_end": 2}),
        ErrorCode::ValidationError,
        "frame_end",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "SOFT_BODY", "solver": "BLENDER"}),
        ErrorCode::InvalidState,
        "no CPU soft-body solver",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "SOFT_BODY", "gpu_cloth": {"preset": "denim"}}),
        ErrorCode::ValidationError,
        "gpu_cloth",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    expect_rpc_error(
        &mut client,
        "P-BB-18-6",
        "bake.physics",
        json!({"kind": "SOFT_BODY", "gpu_softbody": {"resolution": 41}}),
        ErrorCode::ValidationError,
        "resolution",
    )
    .unwrap_or_else(|e| panic!("{e}"));

    let cli_gpu = sb
        .ba_session(
            "t18v",
            &[
                "cloth",
                "solve",
                "--json",
                r#"{"frame_start":1,"frame_end":2}"#,
            ],
        )
        .expect("ba cloth solve");
    let err = assert_cli_error(&cli_gpu, "P-BB-18-6", 5, "INVALID_STATE");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("GPU"),
        "P-BB-18-6: CLI cloth solve must name GPU: {err}"
    );

    let cli_soft = sb
        .ba_session(
            "t18v",
            &[
                "softbody",
                "solve",
                "--solver",
                "BLENDER",
                "--json",
                r#"{"frame_start":1,"frame_end":2}"#,
            ],
        )
        .expect("ba softbody solve");
    let err = assert_cli_error(&cli_soft, "P-BB-18-6", 5, "INVALID_STATE");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("BLENDER"),
        "P-BB-18-6: CLI softbody BLENDER must name BLENDER: {err}"
    );

    let cli_blender = sb
        .ba_session(
            "t18v",
            &[
                "bake.physics",
                "--json",
                r#"{"kind":"CLOTH","solver":"BLENDER","frame_start":0,"frame_end":2}"#,
            ],
        )
        .expect("ba bake.physics");
    let err = assert_cli_error(&cli_blender, "P-BB-18-6", 5, "INVALID_STATE");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("BLENDER"),
        "P-BB-18-6: CLI BLENDER message: {err}"
    );

    let cli_frames = sb
        .ba_session(
            "t18v",
            &[
                "cloth",
                "solve",
                "--json",
                r#"{"frame_start":5,"frame_end":2}"#,
            ],
        )
        .expect("ba cloth solve invalid");
    assert_cli_error(&cli_frames, "P-BB-18-6", 2, "VALIDATION_ERROR");

    let cli_preset = sb
        .ba_session(
            "t18v",
            &[
                "cloth",
                "solve",
                "--json",
                r#"{"gpu_cloth":{"preset":"nope"}}"#,
            ],
        )
        .expect("ba cloth solve bad preset");
    assert_cli_error(&cli_preset, "P-BB-18-6", 2, "VALIDATION_ERROR");

    let cli_sub = sb
        .ba_session("t18v", &["cloth", "nope"])
        .expect("ba cloth nope");
    assert_cli_error(&cli_sub, "P-BB-18-6", 2, "PARSE_ERROR");
}

// ---------------------------------------------------------------------------
// P-BB-18-7: Hair groom CPU settle invariants & determinism (PBT)
// ---------------------------------------------------------------------------

/// P-BB-18-7: Random still hair strands settled on the CPU (BAKU_GPU=0): stats
/// are finite, steps are bounded, strain and penetration stay small, and two
/// identical guide objects produce identical settle statistics.
#[test]
fn p_bb_18_7_hair_groom_cpu_settle_property() {
    let sb = Sandbox::new("t18-settle").expect("sandbox");
    let generator = gens::tuple((
        gens::u32_range(1..=4),
        gens::u32_range(2..=6),
        gens::f32_range(0.02..=0.12),
        gens::u32_range(8..=48),
        gens::f32_range(0.0002..=0.002),
    ));
    bb_property(
        "P-BB-18-7",
        10,
        generator,
        |_cx, (ns, np, len, steps, tol)| -> Result<(), String> {
            let len = quantize_f32(len);
            let tol = quantize_f32(tol).max(0.0002);
            let args = [
                ("ns", ns.to_string()),
                ("np", np.to_string()),
                ("len", f32_arg(len)),
                ("steps", steps.to_string()),
                ("tol", f32_arg(tol)),
            ];
            let out = run_blood_cmd(&sb, "t18settle", SCRIPT_HAIR_SETTLE, &["--reset"], &args);
            if !out.success() {
                return Err(format!(
                    "P-BB-18-7: settle run failed ns={ns} np={np} len={len}: {}",
                    out.summary()
                ));
            }
            let json = out.result().map_err(|e| e.to_string())?;
            let stdout = json["stdout"].as_str().unwrap_or("");
            let lines = stdout_lines(stdout);
            if lines.len() != 2 {
                return Err(format!("P-BB-18-7: expected 2 stats lines, got {stdout:?}"));
            }
            let [a, b] = [&lines[0], &lines[1]];
            let num_a = |key: &str| -> Result<f64, String> {
                let key = format!("a_{key}");
                a.get(&key)
                    .ok_or_else(|| format!("missing {key} in {stdout:?}"))?
                    .parse::<f64>()
                    .map_err(|e| format!("parse {key}: {e}"))
            };
            let num_b = |key: &str| -> Result<f64, String> {
                let key = format!("b_{key}");
                b.get(&key)
                    .ok_or_else(|| format!("missing {key} in {stdout:?}"))?
                    .parse::<f64>()
                    .map_err(|e| format!("parse {key}: {e}"))
            };
            let a_steps = num_a("steps")?;
            let a_conv = num_a("converged")?;
            let a_disp = num_a("disp")?;
            let a_peak = num_a("peak")?;
            let a_pen = num_a("pen")?;
            let b_steps = num_b("steps")?;
            let b_conv = num_b("converged")?;
            let b_disp = num_b("disp")?;
            let b_peak = num_b("peak")?;
            let b_pen = num_b("pen")?;

            prop_assert!(
                a_steps >= 1.0 && a_steps <= f64::from(steps),
                "steps {a_steps}"
            );
            prop_assert!(a_conv == 0.0 || a_conv == 1.0, "converged {a_conv}");
            prop_assert!(
                a_conv == 1.0 || a_disp <= f64::from(tol) * 2.0,
                "not converged: disp={a_disp} tol={tol}"
            );
            for (name, v) in [("disp", a_disp), ("peak", a_peak), ("pen", a_pen)] {
                prop_assert!(v.is_finite() && v >= 0.0, "{name}={v}");
            }
            prop_assert!(a_disp <= 1e-2, "disp {a_disp}");
            prop_assert!(a_peak < 1e-3, "peak_strain {a_peak}");
            prop_assert!(a_pen <= 5e-4, "max_penetration {a_pen}");

            prop_assert_eq!(a_steps, b_steps);
            prop_assert_eq!(a_conv, b_conv);
            prop_assert!((a_disp - b_disp).abs() <= 1e-6, "disp {a_disp} vs {b_disp}");
            prop_assert!((a_peak - b_peak).abs() <= 1e-6, "peak {a_peak} vs {b_peak}");
            prop_assert!((a_pen - b_pen).abs() <= 1e-6, "pen {a_pen} vs {b_pen}");
            Ok(())
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-18-8: bake.clear idempotence & scene lifecycle
// ---------------------------------------------------------------------------

/// P-BB-18-8: `bake.clear` on an unbaked scene is idempotent, reports zero
/// cleared caches/errors, leaves snapshot.diff clean, and stays so with object
/// filters, kinds and `all: true`; on-disk temp/cache files stay absent.
#[test]
fn p_bb_18_8_bake_clear_idempotent_and_scene_lifecycle() {
    let sb = Sandbox::new("t18-clear").expect("sandbox");
    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("t18v")).expect("start daemon");
    let mut client = daemon.client().expect("client");

    let seed = client
        .ok(
            "program.run",
            json!({"code": SCRIPT_SEED_CLEAR, "include_qa": false}),
        )
        .map_err(fmsg)
        .expect("seed scene");
    assert_eq!(seed["ok"], true, "P-BB-18-8: seed failed");
    let snap = client
        .ok("snapshot.save", json!({"name": "base"}))
        .map_err(fmsg)
        .expect("snapshot.save");
    assert_eq!(snap["name"], "base", "P-BB-18-8: {snap}");

    let requests = [
        json!({}),
        json!({"objects": ["Box"]}),
        json!({"kind": "CLOTH"}),
        json!({"kind": "SOFT_BODY", "objects": ["Sheet"]}),
        json!({"all": true}),
        json!({}),
    ];
    for (idx, params) in requests.iter().enumerate() {
        let res = client
            .ok("bake.clear", params.clone())
            .map_err(fmsg)
            .unwrap_or_else(|e| panic!("P-BB-18-8 request {idx} {params}: {e}"));
        assert_eq!(res["cleared_count"], 0, "P-BB-18-8 {params}: {res}");
        assert_eq!(
            res["remaining_baked_point_caches"], 0,
            "P-BB-18-8 {params}: {res}"
        );
        assert_eq!(res["error_count"], 0, "P-BB-18-8 {params}: {res}");
        assert_eq!(res["caches"], json!([]), "P-BB-18-8 {params}: {res}");
        assert_eq!(res["errors"], json!([]), "P-BB-18-8 {params}: {res}");
        assert!(
            res["elapsed_ms"].as_f64().is_some_and(|v| v >= 0.0),
            "P-BB-18-8: elapsed_ms missing on {res}"
        );
    }

    let diff = client
        .ok("snapshot.diff", json!({"name": "base"}))
        .map_err(fmsg)
        .expect("snapshot.diff");
    assert_eq!(
        diff["summary"]["added"], 0,
        "P-BB-18-8: clear must not add datablocks: {diff}"
    );
    assert_eq!(
        diff["summary"]["removed"], 0,
        "P-BB-18-8: clear must not remove datablocks: {diff}"
    );
    assert_eq!(
        diff["summary"]["changed"], 0,
        "P-BB-18-8: clear must not change datablocks: {diff}"
    );
    assert!(
        diff["unchanged"].as_u64().unwrap_or(0) >= 1,
        "P-BB-18-8: snapshot has no unchanged datablocks: {diff}"
    );

    let stray: Vec<String> = fs::read_dir(&sb.work_dir)
        .expect("read workdir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".bphys") || name.ends_with(".bcloth"))
        .collect();
    assert!(
        stray.is_empty(),
        "P-BB-18-8: bake.clear/seed left cache files: {stray:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-18-9: Curves authoring geometry validation (shrinkable PBT)
// ---------------------------------------------------------------------------

/// P-BB-18-9: Random strand counts, segment counts and radii passed to
/// `Scene.curves` + point attribute authoring. Valid geometry reports ok;
/// zero strands, single-point strands or negative radii fail with rollback.
#[test]
fn p_bb_18_9_curves_geometry_validation_property() {
    let sb = Sandbox::new("t18-curves").expect("sandbox");
    let generator = gens::tuple((
        gens::u32_range(0..=4),
        gens::u32_range(1..=5),
        gens::f32_range(-0.002..=0.004),
    ));
    bb_property(
        "P-BB-18-9",
        20,
        generator,
        |_cx, (ns, np, r)| -> Result<(), String> {
            let r = quantize_f32(r);
            let args = [
                ("ns", ns.to_string()),
                ("np", np.to_string()),
                ("r", f32_arg(r)),
            ];
            let out = run_blood_cmd(&sb, "t18curves", SCRIPT_CURVES_SHAPE, &["--reset"], &args);
            out.assert_no_legacy_error_codes("P-BB-18-9");
            let valid = ns >= 1 && np >= 2 && r >= 0.0;
            if valid {
                if !out.success() {
                    return Err(format!(
                        "P-BB-18-9: valid curves rejected ns={ns} np={np} r={r}: {}",
                        out.summary()
                    ));
                }
                let json = out.result().map_err(|e| e.to_string())?;
                prop_assert_eq!(
                    json["stdout"].as_str().map(str::trim),
                    Some("ok"),
                    "P-BB-18-9: valid curves did not report ok"
                );
            } else {
                if out.success() {
                    return Err(format!(
                        "P-BB-18-9: invalid curves accepted ns={ns} np={np} r={r}"
                    ));
                }
                let err = out.err_json().map_err(|e| e.to_string())?;
                prop_assert_eq!(
                    err["error"]["code"].as_str(),
                    Some("SCRIPT_ERROR"),
                    "P-BB-18-9: invalid curves error code"
                );
                prop_assert_eq!(
                    err["error"]["details"]["rolled_back"].as_bool(),
                    Some(true),
                    "P-BB-18-9: failed curves authoring must roll back"
                );
            }
            Ok(())
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// GPU-gated tests (P-BB-18-10 .. P-BB-18-16), tiny grids/resources
// ---------------------------------------------------------------------------

/// P-BB-18-10: GPU cloth on a tiny 5x5 pinned sheet: pinned edge stays fixed,
/// free edge falls under gravity, all coordinates finite/bounded, and two
/// identical sheets produce the same deformation.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_10_cloth_pin_and_drape() {
    require_gpu("P-BB-18-10");
    let sb = Sandbox::new_gpu("t18-gpu-cloth").expect("gpu sandbox");
    let n = 4u32;
    let frames = 6u32;
    let prop = "P-BB-18-10";
    let out = run_blood_cmd(
        &sb,
        "t18gcloth",
        SCRIPT_CLOTH_GRID,
        &[],
        &[
            ("n", n.to_string()),
            ("frames", frames.to_string()),
            ("pin", "true".into()),
            ("vertical", "false".into()),
            ("two", "true".into()),
            ("grav", "-9.81".into()),
        ],
    );
    out.assert_ok(prop);
    let last = frames - 1;
    let snap0 =
        export_dressed_snapshot(&sb, "t18gcloth", 0, "p10", prop).unwrap_or_else(|e| panic!("{e}"));
    let snap_last = export_dressed_snapshot(&sb, "t18gcloth", last, "p10", prop)
        .unwrap_or_else(|e| panic!("{e}"));
    let rest = grid_rest(n, false);
    let m = n + 1;
    let mut last_positions: BTreeMap<String, Vec<[f64; 3]>> = BTreeMap::new();
    for mesh in ["Sheet", "SheetB"] {
        let frame0 = snap0
            .mesh_named(mesh)
            .unwrap_or_else(|e| panic!("{e}"))
            .positions;
        let frame_last = snap_last
            .mesh_named(mesh)
            .unwrap_or_else(|e| panic!("{e}"))
            .positions;
        assert_eq!(frame_last.len(), rest.len(), "{prop}: vertex count");
        assert!(all_finite(&frame0), "{prop}: frame0 non-finite");
        assert!(all_finite(&frame_last), "{prop}: non-finite positions");
        assert!(
            max_abs(&frame_last) < 5.0,
            "{prop}: cloth exploded: max {}",
            max_abs(&frame_last)
        );
        for idx in (0..rest.len()).step_by(m as usize) {
            for (axis, &value) in frame_last[idx].iter().enumerate() {
                let drift = (value - rest[idx][axis]).abs();
                assert!(
                    drift < 1e-4,
                    "{prop}: pinned vertex {idx} drifted {drift} on axis {axis}"
                );
            }
        }
        let free_min_z = (0..rest.len())
            .filter(|idx| !(*idx as u32).is_multiple_of(m))
            .map(|idx| frame_last[idx][2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            free_min_z < -0.002,
            "{prop}: free edge did not fall: min z {free_min_z}"
        );
        assert!(
            free_min_z > -2.0,
            "{prop}: free edge fell too far: min z {free_min_z}"
        );
        last_positions.insert(mesh.to_string(), frame_last);
    }
    let a = &last_positions["Sheet"];
    let b = &last_positions["SheetB"];
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(p, q)| {
            (p[0] - q[0])
                .abs()
                .max((p[1] - q[1]).abs())
                .max((p[2] - q[2]).abs())
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-4,
        "{prop}: two identical cloth solves diverged: {max_diff}"
    );
}

/// P-BB-18-11: GPU cloth over a sphere collider: corner pins hold, the sheet
/// drapes toward the sphere, and no vertex penetrates the sphere beyond the
/// mesh-approximation tolerance.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_11_cloth_sphere_contact_penetration() {
    require_gpu("P-BB-18-11");
    let sb = Sandbox::new_gpu("t18-gpu-contact").expect("gpu sandbox");
    let n = 4u32;
    let frames = 8u32;
    let prop = "P-BB-18-11";
    let out = run_blood_cmd(
        &sb,
        "t18gcontact",
        SCRIPT_CLOTH_SPHERE,
        &[],
        &[("n", n.to_string()), ("frames", frames.to_string())],
    );
    out.assert_ok(prop);
    let last = frames - 1;
    let snap0 = export_dressed_snapshot(&sb, "t18gcontact", 0, "p11", prop)
        .unwrap_or_else(|e| panic!("{e}"));
    let snap_after = export_dressed_snapshot(&sb, "t18gcontact", last, "p11", prop)
        .unwrap_or_else(|e| panic!("{e}"));
    let before = snap0
        .mesh_named("Sheet")
        .unwrap_or_else(|e| panic!("{e}"))
        .positions;
    let after = snap_after
        .mesh_named("Sheet")
        .unwrap_or_else(|e| panic!("{e}"))
        .positions;
    let rest = grid_rest(n, false);
    assert_eq!(after.len(), rest.len(), "{prop}: vertex count");
    assert!(all_finite(&after), "{prop}: non-finite cloth positions");
    assert!(
        max_abs(&after) < 5.0,
        "{prop}: cloth exploded: max {}",
        max_abs(&after)
    );
    let center = [0.0_f64, 0.0, 0.75];
    let mut min_dist = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let m = n + 1;
    for (idx, p) in after.iter().enumerate() {
        let world = [p[0], p[1], p[2] + 1.0];
        let dist = ((world[0] - center[0]).powi(2)
            + (world[1] - center[1]).powi(2)
            + (world[2] - center[2]).powi(2))
        .sqrt();
        min_dist = min_dist.min(dist);
        min_z = min_z.min(p[2]);
        let i = idx as u32 % m;
        let j = idx as u32 / m;
        if (i == 0 || i == n) && (j == 0 || j == n) {
            let drift = (0..3)
                .map(|axis| (after[idx][axis] - before[idx][axis]).abs())
                .fold(0.0_f64, f64::max);
            assert!(drift < 1e-4, "{prop}: pinned corner {idx} drifted {drift}");
        }
    }
    assert!(
        min_z < -0.01,
        "{prop}: sheet did not drape down around the sphere: min local z {min_z}"
    );
    assert!(
        min_dist >= 0.25 - 0.04,
        "{prop}: cloth penetrated sphere: min distance {min_dist} (r=0.25)"
    );
    assert!(
        min_dist <= 0.40,
        "{prop}: cloth never approached the sphere: min distance {min_dist}"
    );
}

/// P-BB-18-12: GPU cloth wind response: a vertical pinned sheet pushed by wind
/// through its normal direction shifts its mean Y in the wind direction relative
/// to a calm identical sheet (gravity disabled).
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_12_cloth_wind_response() {
    require_gpu("P-BB-18-12");
    let sb = Sandbox::new_gpu("t18-gpu-wind").expect("gpu sandbox");
    let n = 4u32;
    let frames = 6u32;
    let prop = "P-BB-18-12";
    let out = run_blood_cmd(
        &sb,
        "t18gwind",
        SCRIPT_CLOTH_GRID,
        &[],
        &[
            ("n", n.to_string()),
            ("frames", frames.to_string()),
            ("pin", "true".into()),
            ("vertical", "true".into()),
            ("two", "true".into()),
            ("grav", "0.0".into()),
            ("windy", "0.0".into()),
            ("windy2", "6.0".into()),
        ],
    );
    out.assert_ok(prop);
    let last = frames - 1;
    let snap_last = export_dressed_snapshot(&sb, "t18gwind", last, "p12", prop)
        .unwrap_or_else(|e| panic!("{e}"));
    let calm = snap_last
        .mesh_named("Sheet")
        .unwrap_or_else(|e| panic!("{e}"))
        .positions;
    let windy = snap_last
        .mesh_named("SheetB")
        .unwrap_or_else(|e| panic!("{e}"))
        .positions;
    assert_eq!(
        calm.len(),
        ((n + 1) * (n + 1)) as usize,
        "{prop}: vertex count"
    );
    assert_eq!(calm.len(), windy.len(), "{prop}: vertex count");
    assert!(
        all_finite(&calm) && all_finite(&windy),
        "{prop}: non-finite"
    );
    let mean_y = |pts: &[[f64; 3]]| pts.iter().map(|p| p[1]).sum::<f64>() / pts.len() as f64;
    let calm_y = mean_y(&calm);
    let windy_y = mean_y(&windy);
    assert!(
        calm_y.abs() < 0.004,
        "{prop}: calm sheet moved without wind: mean y {calm_y}"
    );
    assert!(
        windy_y - calm_y > 0.002,
        "{prop}: wind did not shift cloth in +Y: calm={calm_y} windy={windy_y}"
    );
    assert!(
        max_abs(&windy) < 5.0,
        "{prop}: wind blew cloth apart: max {}",
        max_abs(&windy)
    );
}

fn signed_volume(positions: &[[f64; 3]], faces: &[Vec<u64>]) -> f64 {
    let mut vol = 0.0;
    for face in faces {
        if face.len() < 3 {
            continue;
        }
        let a = positions[face[0] as usize];
        let mut prev = positions[face[1] as usize];
        for &cur_idx in &face[2..] {
            let c = positions[cur_idx as usize];
            let cross = [
                prev[1] * c[2] - prev[2] * c[1],
                prev[2] * c[0] - prev[0] * c[2],
                prev[0] * c[1] - prev[1] * c[0],
            ];
            vol += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
            prev = c;
        }
    }
    vol / 6.0
}

/// P-BB-18-14: GPU soft body box drops onto a floor: geometry stays finite and
/// bounded, signed volume keeps its orientation and does not collapse, the body
/// drops toward the floor without tunnelling, and two identical beans agree.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_14_softbody_drop_volume_determinism() {
    require_gpu("P-BB-18-14");
    let sb = Sandbox::new_gpu("t18-gpu-soft").expect("gpu sandbox");
    let frames = 6u32;
    let prop = "P-BB-18-14";
    let out = run_blood_cmd(
        &sb,
        "t18gsoft",
        SCRIPT_SOFTBODY,
        &[],
        &[("frames", frames.to_string())],
    );
    out.assert_ok(prop);
    let last = i64::from(frames - 1);
    let snap0 =
        export_dressed_snapshot(&sb, "t18gsoft", 0, "p14", prop).unwrap_or_else(|e| panic!("{e}"));
    let snap_last = export_dressed_snapshot(&sb, "t18gsoft", frames - 1, "p14", prop)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut positions: BTreeMap<(String, i64), Vec<[f64; 3]>> = BTreeMap::new();
    let mut faces: BTreeMap<String, Vec<Vec<u64>>> = BTreeMap::new();
    for mesh in ["Blob", "Blob2"] {
        let rest_mesh = snap0.mesh_named(mesh).unwrap_or_else(|e| panic!("{e}"));
        let last_mesh = snap_last.mesh_named(mesh).unwrap_or_else(|e| panic!("{e}"));
        positions.insert((mesh.to_string(), 0), rest_mesh.positions);
        positions.insert((mesh.to_string(), last), last_mesh.positions);
        faces.insert(mesh.to_string(), rest_mesh.faces);
    }
    for mesh in ["Blob", "Blob2"] {
        let p0 = &positions[&(mesh.to_string(), 0)];
        let p1 = &positions[&(mesh.to_string(), last)];
        let f = &faces[mesh];
        assert!(!f.is_empty(), "{prop}: no faces for {mesh}");
        assert!(
            all_finite(p0) && all_finite(p1),
            "{prop}: non-finite {mesh}"
        );
        assert!(
            max_abs(p1) < 5.0,
            "{prop}: soft body exploded: max {}",
            max_abs(p1)
        );
        let v0 = signed_volume(p0, f);
        let v1 = signed_volume(p1, f);
        assert!(v0.abs() > 1e-5, "{prop}: degenerate rest solid volume {v0}");
        assert!(
            v0 * v1 > 0.0,
            "{prop}: signed volume inverted: rest {v0} final {v1}"
        );
        assert!(
            v1.abs() >= 0.3 * v0.abs(),
            "{prop}: soft body collapsed: rest {v0} final {v1}"
        );
        let mean_z = |pts: &[[f64; 3]]| pts.iter().map(|p| p[2]).sum::<f64>() / pts.len() as f64;
        let min_z = |pts: &[[f64; 3]]| pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        assert!(
            mean_z(p1) < mean_z(p0) - 0.02,
            "{prop}: soft body did not drop: rest {} final {}",
            mean_z(p0),
            mean_z(p1)
        );
        // The floor top is 0.1 below the rest body in world space; the body may
        // drop onto it but must not tunnel through it or fail to reach it.
        assert!(
            min_z(p1) > min_z(p0) - 0.15,
            "{prop}: soft body tunnelled through floor: rest {} final {}",
            min_z(p0),
            min_z(p1)
        );
        assert!(
            min_z(p1) < min_z(p0) - 0.05,
            "{prop}: soft body never reached the floor: rest {} final {}",
            min_z(p0),
            min_z(p1)
        );
    }
    let a = &positions[&("Blob".to_string(), last)];
    let b = &positions[&("Blob2".to_string(), last)];
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(p, q)| {
            (p[0] - q[0])
                .abs()
                .max((p[1] - q[1]).abs())
                .max((p[2] - q[2]).abs())
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-4,
        "{prop}: two identical soft bodies diverged: {max_diff}"
    );
}

/// P-BB-18-13: GPU wardrobe renders tiny frames and writes BCLOTH01 cache files
/// per frame with the documented header/key/blake3 checksum. Damage to one
/// frame is detected, re-solved and healed byte-identically; a valid rerender
/// loads cached frames; changing wind produces a new cache key folder.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_13_wardrobe_bcloth_cache_persistence_damage_key() {
    require_gpu("P-BB-18-13");
    let sb = Sandbox::new_gpu("t18-gpu-wardrobe").expect("gpu sandbox");
    let cache = sb.path("gcache");
    let cache_str = cache.to_string_lossy().into_owned();
    let n = 4u32;
    let frames = 5u32;
    let verts = (n + 1) * (n + 1);
    let png = sb.path("wardrobe.png");
    let png_str = png.to_string_lossy().into_owned();

    let out = run_blood_cmd(
        &sb,
        "t18ward",
        SCRIPT_WARDROBE,
        &[],
        &[
            ("n", n.to_string()),
            ("frames", frames.to_string()),
            ("wind", "0.0".into()),
            ("cache", cache_str.clone()),
        ],
    );
    out.assert_ok("P-BB-18-13");
    let out_json = out.result().expect("wardrobe result");
    let kv = parse_kv_line(out_json["stdout"].as_str().unwrap_or(""));
    assert_eq!(
        kv.get("wardrobe").map(String::as_str),
        Some("0"),
        "P-BB-18-13: wardrobe index"
    );

    let render_params = |frame: u32| {
        json!({
            "path": png_str,
            "frame": frame,
            "width": 64,
            "height": 48,
            "preset": "workbench",
            "view": {"location": [0.0, -2.0, 0.8], "target": [0.0, 0.0, 0.4], "lens": 50.0}
        })
    };
    let last = frames - 1;
    let render = sb
        .ba_json("t18ward", "render.frame", &render_params(last))
        .expect("render.frame last");
    render.assert_ok("P-BB-18-13");
    let render_json = render.result().expect("render result");
    assert_eq!(render_json["frame"], json!(last), "P-BB-18-13");
    let img = read_image(&png).expect("wardrobe png");
    assert!(
        img.non_black_frac > 0.005,
        "P-BB-18-13: wardrobe render blank: {}",
        img.non_black_frac
    );

    let dirs = cache_dirs(&cache).expect("cache dirs");
    assert_eq!(
        dirs.len(),
        1,
        "P-BB-18-13: expected one key folder: {dirs:?}"
    );
    let key_dir = cache.join(&dirs[0]);
    let mut originals: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut key_bytes: Option<[u8; 32]> = None;
    for frame in 0..=last {
        let file = key_dir.join(format!("cloth_{frame:06}.bcloth"));
        let bytes = fs::read(&file).unwrap_or_else(|e| panic!("P-BB-18-13 {file:?}: {e}"));
        let parsed = parse_bcloth(&bytes).unwrap_or_else(|e| panic!("P-BB-18-13 parse: {e}"));
        assert_eq!(parsed.frame, frame, "P-BB-18-13: header frame");
        assert_eq!(parsed.vertices, verts, "P-BB-18-13: vertex count");
        assert_eq!(parsed.positions.len(), verts as usize, "P-BB-18-13");
        if let Some(prev) = key_bytes {
            assert_eq!(prev, parsed.key, "P-BB-18-13: key differs across frames");
        } else {
            key_bytes = Some(parsed.key);
            assert_eq!(
                dirs[0],
                hex16(&parsed.key),
                "P-BB-18-13: folder name must be hex(key[..8])"
            );
        }
        originals.insert(frame, bytes);
    }
    assert!(
        temp_files(&key_dir).is_empty(),
        "P-BB-18-13: temp files left in cache: {:?}",
        temp_files(&key_dir)
    );

    let frame0 = key_dir.join("cloth_000000.bcloth");
    let mut damaged = originals[&0].clone();
    let mid = damaged.len() / 2;
    damaged[mid] ^= 0x40;
    assert!(
        parse_bcloth(&damaged).is_err(),
        "P-BB-18-13: checksum oracle must reject flipped byte"
    );
    fs::write(&frame0, &damaged).expect("write damaged frame");
    let heal = sb
        .ba_json("t18ward", "render.frame", &render_params(0))
        .expect("render.frame heal");
    heal.assert_ok("P-BB-18-13");
    let healed = fs::read(&frame0).expect("read healed frame");
    assert_eq!(
        healed, originals[&0],
        "P-BB-18-13: healed frame 0 is not byte-identical to the original"
    );
    parse_bcloth(&healed).unwrap_or_else(|e| panic!("P-BB-18-13 healed parse: {e}"));

    // Frame 2 is still in the solver's in-memory window after the heal; render the
    // last frame first so the cache is actually read back from disk, then 2 again.
    let reloaded = sb
        .ba_json("t18ward", "render.frame", &render_params(last))
        .expect("render.frame reload last");
    reloaded.assert_ok("P-BB-18-13");
    let reload = sb
        .ba_json("t18ward", "render.frame", &render_params(2))
        .expect("render.frame reload");
    reload.assert_ok("P-BB-18-13");
    for frame in 0..=last {
        let file = key_dir.join(format!("cloth_{frame:06}.bcloth"));
        let bytes = fs::read(&file).expect("read cache frame");
        assert_eq!(
            bytes, originals[&frame],
            "P-BB-18-13: cache frame {frame} changed after reload"
        );
    }
    let stats = run_blood_cmd(&sb, "t18ward", SCRIPT_WARDROBE_STATS, &[], &[]);
    stats.assert_ok("P-BB-18-13");
    let stats_json = stats.result().expect("stats result");
    let skv = parse_kv_line(stats_json["stdout"].as_str().unwrap_or(""));
    let get_u32 = |key: &str| -> u32 {
        skv.get(key)
            .unwrap_or_else(|| panic!("P-BB-18-13: stats missing {key}: {skv:?}"))
            .parse()
            .expect("stats number")
    };
    assert_eq!(get_u32("damaged"), 1, "P-BB-18-13: damaged count");
    assert!(get_u32("solved") >= 4, "P-BB-18-13: solved count");
    assert!(get_u32("loaded") >= 1, "P-BB-18-13: loaded count");
    assert_eq!(get_u32("vertices"), verts, "P-BB-18-13: stats vertices");
    assert_eq!(get_u32("frame"), 2, "P-BB-18-13: stats frame");
    assert!(
        temp_files(&key_dir).is_empty(),
        "P-BB-18-13: temp files after heal reload"
    );

    let out2 = run_blood_cmd(
        &sb,
        "t18ward2",
        SCRIPT_WARDROBE,
        &[],
        &[
            ("n", n.to_string()),
            ("frames", "1".into()),
            ("wind", "2.0".into()),
            ("cache", cache_str.clone()),
        ],
    );
    out2.assert_ok("P-BB-18-13");
    let render2 = sb
        .ba_json("t18ward2", "render.frame", &render_params(0))
        .expect("render.frame new wind");
    render2.assert_ok("P-BB-18-13");
    let dirs_after = cache_dirs(&cache).expect("cache dirs after wind");
    assert_eq!(
        dirs_after.len(),
        2,
        "P-BB-18-13: changed wind must use a new key folder: {dirs_after:?}"
    );
    assert!(
        dirs_after.iter().any(|d| d != &dirs[0]),
        "P-BB-18-13: cache folder did not change with wind"
    );
    for frame in 0..=last {
        let file = key_dir.join(format!("cloth_{frame:06}.bcloth"));
        let bytes = fs::read(&file).expect("read original cache");
        assert_eq!(
            bytes, originals[&frame],
            "P-BB-18-13: second wardrobe changed the first cache frame {frame}"
        );
    }
}

/// P-BB-18-15: GPU legacy `Obj.hair` on 2 thick strands with a sphere collider
/// solves without crashing, saves a valid .blend, and renders non-blank on
/// Cycles CPU; the session still exposes the curve object afterwards.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_15_hair_legacy_solve_and_render() {
    require_gpu("P-BB-18-15");
    let Some(_cycles) = require_cycles("P-BB-18-15") else {
        return;
    };
    let sb = Sandbox::new_gpu("t18-gpu-hair").expect("gpu sandbox");
    let blend = sb.path("hair_legacy.blend");
    let png = sb.path("hair_legacy.png");
    let blend_str = blend.to_string_lossy().into_owned();
    let png_str = png.to_string_lossy().into_owned();
    let out = run_blood_cmd(
        &sb,
        "t18ghair",
        SCRIPT_HAIR_LEGACY,
        &[
            "--render", &png_str, "--size", "64x48", "--spp", "1", "--device", "CPU",
        ],
        &[("path", blend_str.clone())],
    );
    out.assert_ok("P-BB-18-15");
    let json = out.result().expect("hair legacy result");
    assert_eq!(json["stdout"].as_str(), Some("hair-ok\n"), "P-BB-18-15");
    let info = read_blend(&blend).expect("read_blend legacy hair");
    assert!(
        info.has_dna1 && info.has_endb && info.raw_len > 1024,
        "P-BB-18-15: invalid hair .blend: {info:?}"
    );
    let img = read_image(&png).expect("hair legacy png");
    assert_eq!((img.width, img.height), (64, 48), "P-BB-18-15");
    assert!(
        img.non_black_frac > 0.002 && img.mean_luma > 0.005,
        "P-BB-18-15: hair render blank: mean={} nonblack={}",
        img.mean_luma,
        img.non_black_frac
    );
    let inspect = sb
        .ba_json(
            "t18ghair",
            "scene.object_inspect",
            &json!({"name": "Strands"}),
        )
        .expect("inspect legacy hair");
    inspect.assert_ok("P-BB-18-15");
    let obj = inspect.result().expect("inspect result");
    assert_eq!(obj["name"], "Strands", "P-BB-18-15");
}

/// P-BB-18-16: GPU hair groom + one-shot settle on curves: settle statistics
/// are finite and bounded, the groomed curves save to .blend, and the render
/// is non-blank.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_18_16_hair_groom_settle_and_render() {
    require_gpu("P-BB-18-16");
    let Some(_cycles) = require_cycles("P-BB-18-16") else {
        return;
    };
    let sb = Sandbox::new_gpu("t18-gpu-groom").expect("gpu sandbox");
    let blend = sb.path("hair_groom.blend");
    let png = sb.path("hair_groom.png");
    let blend_str = blend.to_string_lossy().into_owned();
    let png_str = png.to_string_lossy().into_owned();
    let out = run_blood_cmd(
        &sb,
        "t18ggroom",
        SCRIPT_HAIR_GROOM,
        &[
            "--render", &png_str, "--size", "64x48", "--spp", "1", "--device", "CPU",
        ],
        &[("path", blend_str.clone())],
    );
    out.assert_ok("P-BB-18-16");
    let json = out.result().expect("groom result");
    let stdout = json["stdout"].as_str().unwrap_or("");
    let kv = parse_kv_line(stdout);
    let val = |key: &str| -> f64 {
        kv.get(key)
            .unwrap_or_else(|| panic!("P-BB-18-16: missing {key} in {stdout:?}"))
            .parse()
            .expect("groom stat number")
    };
    let steps = val("steps");
    let converged = val("converged");
    let disp = val("disp");
    let peak = val("peak");
    let pen = val("pen");
    assert!(steps >= 1.0, "P-BB-18-16: steps {steps}");
    assert!(
        converged == 0.0 || converged == 1.0,
        "P-BB-18-16: converged {converged}"
    );
    for (name, v) in [("disp", disp), ("peak", peak), ("pen", pen)] {
        assert!(v.is_finite() && v >= 0.0, "P-BB-18-16: {name}={v}");
    }
    assert!(peak < 1e-2, "P-BB-18-16: GPU settle strain {peak}");
    assert!(pen < 1e-2, "P-BB-18-16: GPU settle penetration {pen}");
    assert!(disp < 0.5, "P-BB-18-16: GPU settle displacement {disp}");
    let info = read_blend(&blend).expect("read_blend groomed hair");
    assert!(
        info.has_dna1 && info.has_endb && info.raw_len > 1024,
        "P-BB-18-16: invalid groom .blend: {info:?}"
    );
    let img = read_image(&png).expect("hair groom png");
    assert_eq!((img.width, img.height), (64, 48), "P-BB-18-16");
    assert!(
        img.non_black_frac > 0.002 && img.mean_luma > 0.005,
        "P-BB-18-16: groom render blank: mean={} nonblack={}",
        img.mean_luma,
        img.non_black_frac
    );
    let inspect = sb
        .ba_json(
            "t18ggroom",
            "scene.object_inspect",
            &json!({"name": "Guides"}),
        )
        .expect("inspect groomed hair");
    inspect.assert_ok("P-BB-18-16");
    let obj = inspect.result().expect("inspect result");
    assert_eq!(obj["name"], "Guides", "P-BB-18-16");
}
