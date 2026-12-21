//! Emit Blender 5.3 skeletal rig SDNA blocks (`bArmature`, `Bone`, `bPose`,
//! `bPoseChannel`, `bConstraint`, `ArmatureModifierData`, `bDeformGroup`,
//! `MDeformVert`, `MDeformWeight`) into the finished `.blend` container.
//! Runs after `nodes::write` and before `action_blocks::write` so `bAction` /
//! `ActionSlot` pose F-curves attach directly to the emitted `OB` armature.
use super::Blocks;
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block};
use glam::{Mat3, Mat4, Vec3};
use serde_json::Value;
use std::collections::HashMap;

fn v3(v: &Value, def: [f32; 3]) -> [f32; 3] {
    v.as_array()
        .filter(|a| a.len() == 3)
        .map(|a| [
            a[0].as_f64().unwrap_or(def[0] as f64) as f32,
            a[1].as_f64().unwrap_or(def[1] as f64) as f32,
            a[2].as_f64().unwrap_or(def[2] as f64) as f32,
        ])
        .unwrap_or(def)
}

/// Blender's `vec_roll_to_mat3_normalized`: maps +Y to `dir` with `roll` (radians).
fn vec_roll_to_mat3(dir: Vec3, roll: f32) -> Mat3 {
    let nor = dir.try_normalize().unwrap_or(Vec3::Y);
    let theta = 1.0 + nor.y;
    let bmat = if theta > 1e-6 || nor.x.abs() > 1e-6 || nor.z.abs() > 1e-6 {
        let mut m = Mat3::IDENTITY;
        if theta > 1e-5 {
            let x = nor.x;
            let z = nor.z;
            m.x_axis = Vec3::new(1.0 - x * x / theta, -x, -x * z / theta);
            m.y_axis = nor;
            m.z_axis = Vec3::new(-x * z / theta, -z, 1.0 - z * z / theta);
        } else {
            let x = nor.x;
            let z = nor.z;
            let x2 = x * x;
            let z2 = z * z;
            let r = (x2 + z2).max(1e-12);
            m.x_axis = Vec3::new((x2 - z2) / -r, -x, -2.0 * x * z / r);
            m.y_axis = nor;
            m.z_axis = Vec3::new(-2.0 * x * z / r, -z, (z2 - x2) / -r);
        }
        m
    } else {
        Mat3::from_cols(Vec3::NEG_X, Vec3::NEG_Y, Vec3::Z)
    };
    if roll.abs() > 1e-7 {
        Mat3::from_axis_angle(nor, roll) * bmat
    } else {
        bmat
    }
}

fn mat3_to_flat_cols(m: Mat3) -> [f32; 9] {
    [
        m.x_axis.x, m.x_axis.y, m.x_axis.z,
        m.y_axis.x, m.y_axis.y, m.y_axis.z,
        m.z_axis.x, m.z_axis.y, m.z_axis.z,
    ]
}

fn patch_ptr(buf: &mut [u8], v: ba_blend::Value<'_>, field: &str, addr: u64) -> Result<()> {
    let f = v.field(field).with_context(|| format!("missing field {field}"))?;
    ensure!(f.bytes().len() == 8, "unexpected pointer width for {field}");
    buf[f.offset()..f.offset() + 8].copy_from_slice(&addr.to_le_bytes());
    Ok(())
}

fn patch_list(buf: &mut [u8], v: ba_blend::Value<'_>, key: &str, first: u64, last: u64) -> Result<()> {
    patch_ptr(buf, v, &format!("{key}.first"), first)?;
    patch_ptr(buf, v, &format!("{key}.last"), last)
}

fn build_constraint(b: &mut Blocks<'_>, c: &Value, ob_by_name: &HashMap<String, u64>) -> Result<(u64, u64)> {
    let kind_str = c["type"].as_str().unwrap_or("IK").to_ascii_uppercase();
    let target_name = c["target"].as_str().unwrap_or("");
    let tar_old = ob_by_name.get(target_name).copied().unwrap_or(0);
    let subtarget = c["subtarget"].as_str().unwrap_or("");
    let (code, data_old): (u64, u64) = match kind_str.as_str() {
        "IK" => {
            let mut d = b.record("bKinematicConstraint")?;
            let _ = d.set("tar", tar_old);
            let _ = d.text("subtarget", subtarget);
            let pole_name = c["pole_target"].as_str().unwrap_or("");
            let pole_old = ob_by_name.get(pole_name).copied().unwrap_or(0);
            let _ = d.set("poletar", pole_old);
            let _ = d.text("polesubtarget", c["pole_subtarget"].as_str().unwrap_or(""));
            let _ = d.float("poleangle", c["pole_angle"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.set("rootbone", c["chain_length"].as_u64().unwrap_or(2));
            let _ = d.set("iterations", c["iterations"].as_u64().unwrap_or(500));
            let _ = d.float("weight", 1.0);
            let _ = d.float("orientweight", 1.0);
            let def_flag = if tar_old == 0 { 1 | 32 | 4 } else { 1 | 32 }; // CONSTRAINT_IK_TIP | CONSTRAINT_IK_POS (| AUTO)
            let _ = d.set("flag", c["flag"].as_u64().unwrap_or(def_flag));
            (3, b.push(d)?)
        }
        "TRACK_TO" => {
            let mut d = b.record("bTrackToConstraint")?;
            let _ = d.set("tar", tar_old);
            let _ = d.text("subtarget", subtarget);
            let _ = d.set("reserved1", c["track_axis"].as_u64().unwrap_or(1).min(5));
            let _ = d.set("reserved2", c["up_axis"].as_u64().unwrap_or(2).min(2));
            let _ = d.set("flags", 1);
            (2, b.push(d)?)
        }
        "DAMPED_TRACK" => {
            let mut d = b.record("bDampTrackConstraint")?;
            let _ = d.set("tar", tar_old);
            let _ = d.text("subtarget", subtarget);
            let _ = d.set("trackflag", c["track_axis"].as_u64().unwrap_or(1).min(5));
            (21, b.push(d)?)
        }
        "COPY_ROTATION" => {
            let mut d = b.record("bRotateLikeConstraint")?;
            let _ = d.set("tar", tar_old);
            let _ = d.text("subtarget", subtarget);
            let _ = d.set("flag", c["flag"].as_u64().unwrap_or(7));
            let _ = d.set("mix_mode", c["mix_mode"].as_u64().unwrap_or(0).min(4));
            let _ = d.set("euler_order", c["euler_order"].as_u64().unwrap_or(0).min(6));
            (8, b.push(d)?)
        }
        "LIMIT_ROTATION" => {
            let mut d = b.record("bRotLimitConstraint")?;
            let _ = d.float("xmin", c["xmin"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.float("xmax", c["xmax"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.float("ymin", c["ymin"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.float("ymax", c["ymax"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.float("zmin", c["zmin"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.float("zmax", c["zmax"].as_f64().unwrap_or(0.0) as f32);
            let _ = d.set("flag", c["flag"].as_u64().unwrap_or(0));
            let _ = d.set("euler_order", 0);
            (5, b.push(d)?)
        }
        _ => return Ok((0, 0)),
    };
    Ok((code, data_old))
}

pub(crate) fn write(raw: Vec<u8>, studio: &Value) -> Result<Vec<u8>> {
    let armatures = studio["armatures"].as_array().cloned().unwrap_or_default();
    let skins = studio["skins"].as_object().cloned().unwrap_or_default();
    if armatures.is_empty() && skins.is_empty() {
        return Ok(raw);
    }
    let file = Blend::parse(&raw)?;
    let h = file.header();
    let mut b = Blocks {
        header: h,
        dna: file.dna(),
        next: file.blocks().iter().map(|blk| blk.old).max().unwrap_or(0),
        data: Vec::new(),
    };
    let ob_by_name: HashMap<String, u64> = file
        .ids("OB")
        .map(|v| (v.id_name().to_owned(), v.old()))
        .collect();
    let me_by_name: HashMap<String, u64> = file
        .ids("ME")
        .map(|v| (v.id_name().to_owned(), v.old()))
        .collect();

    let mut additions: Vec<u8> = Vec::new();
    // Patches on OB: (arm_old, pose_old, mod_old, extra_data)
    #[derive(Default)]
    struct ObPatch {
        data: Option<u64>,
        pose: Option<u64>,
        modifier_first: Option<u64>,
        modifier_last: Option<u64>,
        extra: Vec<u8>,
    }
    #[derive(Default)]
    struct MePatch {
        vg_first: u64,
        vg_last: u64,
        dvert: u64,
        vdata_layers: u64,
        vdata_tot: u32,
        extra: Vec<u8>,
    }
    let mut ob_patches: HashMap<u64, ObPatch> = HashMap::new();
    let mut me_patches: HashMap<u64, MePatch> = HashMap::new();

    for arm in &armatures {
        let name = arm["name"].as_str().context("armature missing name")?;
        let Some(&ob_old) = ob_by_name.get(name) else {
            continue;
        };
        let bones = arm["bones"].as_array().cloned().unwrap_or_default();
        let mut bone_old_by_name: HashMap<String, u64> = HashMap::new();
        let mut bone_arm_mat: HashMap<String, Mat4> = HashMap::new();
        let mut bone_arm_tail: HashMap<String, Vec3> = HashMap::new();
        let mut bone_ids: Vec<u64> = Vec::with_capacity(bones.len());
        let mut children_of: HashMap<String, Vec<usize>> = HashMap::new();
        let mut roots: Vec<usize> = Vec::new();

        for (i, bn) in bones.iter().enumerate() {
            let id = b.alloc()?;
            let bname = bn["name"].as_str().context("bone missing name")?.to_owned();
            bone_old_by_name.insert(bname.clone(), id);
            bone_ids.push(id);
            if let Some(p) = bn["parent"].as_str().filter(|s| !s.is_empty()) {
                children_of.entry(p.to_owned()).or_default().push(i);
            } else {
                roots.push(i);
            }
        }
        // Precompute rest matrices in topological order (parents precede children via validate_rig)
        for bn in &bones {
            let bname = bn["name"].as_str().unwrap().to_owned();
            let head = Vec3::from_array(v3(&bn["head"], [0.0; 3]));
            let tail = Vec3::from_array(v3(&bn["tail"], [0.0, 0.1, 0.0]));
            let roll = bn["roll"].as_f64().unwrap_or(0.0) as f32;
            let rot = vec_roll_to_mat3(tail - head, roll);
            let mat = Mat4::from_mat3_translation(rot, head);
            bone_arm_mat.insert(bname.clone(), mat);
            bone_arm_tail.insert(bname, tail);
        }

        // Emit AR bArmature block + Bone DATA blocks into `additions`
        let arm_old = b.alloc()?;
        let mut ar = b.record("bArmature")?;
        ar.text("id.name", &format!("AR{name}"))?;
        ar.set("id.us", 1)?;
        let root_addrs: Vec<u64> = roots.iter().map(|&i| bone_ids[i]).collect();
        ar.list("bonebase", &root_addrs)?;
        additions.extend(
            Block {
                code: *b"AR\0\0",
                old: arm_old,
                sdna: ar.index,
                count: 1,
                len: ar.bytes.len(),
                start: 0,
            }
            .encode(h)?,
        );
        additions.extend(ar.bytes);

        for (i, bn) in bones.iter().enumerate() {
            let bname = bn["name"].as_str().unwrap();
            let parent_name = bn["parent"].as_str().filter(|s| !s.is_empty());
            let sibs: &[usize] = match parent_name {
                Some(p) => children_of.get(p).map(Vec::as_slice).unwrap_or(&[]),
                None => &roots,
            };
            let pos_in_sibs = sibs.iter().position(|&x| x == i).unwrap_or(0);
            let sib_addrs: Vec<u64> = sibs.iter().map(|&x| bone_ids[x]).collect();
            let kids: Vec<u64> = children_of.get(bname).into_iter().flatten().map(|&x| bone_ids[x]).collect();

            let arm_head = Vec3::from_array(v3(&bn["head"], [0.0; 3]));
            let arm_tail = Vec3::from_array(v3(&bn["tail"], [0.0, 0.1, 0.0]));
            let arm_roll = bn["roll"].as_f64().unwrap_or(0.0) as f32;
            let len = (arm_tail - arm_head).length().max(1e-5);
            let amat = bone_arm_mat[bname];
            let (local_head, local_tail, local_rot, parent_old) = if let Some(pn) = parent_name {
                let pmat = bone_arm_mat.get(pn).copied().unwrap_or(Mat4::IDENTITY);
                let ptail = bone_arm_tail.get(pn).copied().unwrap_or(Vec3::ZERO);
                let prot = Mat3::from_mat4(pmat);
                let pinv = prot.transpose();
                let lh = pinv * (arm_head - ptail);
                let lt = lh + pinv * (arm_tail - arm_head);
                let lr = pinv * Mat3::from_mat4(amat);
                (lh, lt, lr, bone_old_by_name.get(pn).copied().unwrap_or(0))
            } else {
                (arm_head, arm_tail, Mat3::from_mat4(amat), 0)
            };
            let connected = bn["connect"].as_bool().unwrap_or(false) && parent_old != 0;
            let flag: u64 = if connected { 1 << 4 } else { 0 };

            let mut rec = b.record("Bone")?;
            rec.links(&sib_addrs, pos_in_sibs)?;
            rec.list("childbase", &kids)?;
            rec.set("parent", parent_old)?;
            rec.text("name", bname)?;
            rec.floats("head", &local_head.to_array())?;
            rec.floats("tail", &local_tail.to_array())?;
            rec.float("roll", arm_roll)?;
            rec.floats("arm_head", &arm_head.to_array())?;
            rec.floats("arm_tail", &arm_tail.to_array())?;
            rec.float("arm_roll", arm_roll)?;
            rec.floats("arm_mat", &amat.to_cols_array())?;
            rec.floats("bone_mat", &mat3_to_flat_cols(local_rot))?;
            rec.float("length", len)?;
            rec.set("flag", flag)?;
            rec.set("segments", 1)?;
            let _ = rec.float("weight", 1.0);
            b.data_at(bone_ids[i], rec)?;
        }
        additions.append(&mut b.data);

        // Emit bPose + bPoseChannel + bConstraint for this armature OB
        let pose_map = arm["pose"].as_object();
        let cons_list = arm["constraints"].as_array().cloned().unwrap_or_default();
        let chan_ids = b.ids(bones.len())?;
        let mut pose = b.record("bPose")?;
        pose.list("chanbase", &chan_ids)?;
        let _ = pose.set("flag", 1); // POSE_RECALC
        let pose_old = b.push(pose)?;
        for (i, bn) in bones.iter().enumerate() {
            let bname = bn["name"].as_str().unwrap();
            let pentry = pose_map.and_then(|m| m.get(bname));
            let loc = pentry.map_or([0.0; 3], |v| v3(&v["loc"], [0.0; 3]));
            let eul = pentry.map_or([0.0; 3], |v| v3(&v["eul"], [0.0; 3]));
            let size = pentry.map_or([1.0; 3], |v| v3(&v["scale"], [1.0; 3]));
            let bone_cons: Vec<&Value> = cons_list.iter().filter(|c| c["bone"].as_str() == Some(bname)).collect();
            let c_ids = b.ids(bone_cons.len())?;
            let mut valid_c_ids = Vec::new();
            for (ci, c) in bone_cons.iter().enumerate() {
                let (code, data_old) = build_constraint(&mut b, c, &ob_by_name)?;
                if code == 0 { continue; }
                let mut cr = b.record("bConstraint")?;
                cr.text("name", c["name"].as_str().unwrap_or("Constraint"))?;
                cr.set("type", code)?;
                cr.set("flag", c["cflag"].as_u64().unwrap_or(0))?;
                cr.float("enforce", c["influence"].as_f64().unwrap_or(1.0).clamp(0.0, 1.0) as f32)?;
                cr.set("ownspace", 0)?;
                cr.set("tarspace", 0)?;
                cr.set("data", data_old)?;
                valid_c_ids.push((c_ids[ci], cr));
            }
            let final_c_addrs: Vec<u64> = valid_c_ids.iter().map(|(id, _)| *id).collect();
            for (ci, (cid, mut cr)) in valid_c_ids.into_iter().enumerate() {
                cr.links(&final_c_addrs, ci)?;
                b.data_at(cid, cr)?;
            }

            let mut ch = b.record("bPoseChannel")?;
            ch.links(&chan_ids, i)?;
            ch.text("name", bname)?;
            let _ = ch.set("bone", bone_ids[i]);
            ch.floats("loc", &loc)?;
            ch.floats("eul", &eul)?;
            ch.floats("quat", &[1.0, 0.0, 0.0, 0.0])?;
            ch.floats("size", &size)?;
            ch.set("rotmode", 1)?; // ROT_MODE_XYZ
            ch.list("constraints", &final_c_addrs)?;
            b.data_at(chan_ids[i], ch)?;
        }
        let patch = ob_patches.entry(ob_old).or_default();
        patch.data = Some(arm_old);
        patch.pose = Some(pose_old);
        patch.extra.append(&mut b.data);
    }

    // Emit ArmatureModifierData + bDeformGroup + MDeformVert/MDeformWeight for each skinned mesh
    for (mesh_name, skin) in &skins {
        let Some(&ob_old) = ob_by_name.get(mesh_name) else { continue };
        let Some(arm_name) = skin["armature"].as_str() else { continue };
        let Some(&arm_ob_old) = ob_by_name.get(arm_name) else { continue };
        let me_old = file
            .get(ob_old)
            .map(|v| v.ptr("data"))
            .filter(|&p| p != 0)
            .or_else(|| me_by_name.get(mesh_name).copied());
        let Some(me_old) = me_old else { continue };

        let (prev_first, prev_last) = file
            .get(ob_old)
            .map(|v| (v.ptr("modifiers.first"), v.ptr("modifiers.last")))
            .unwrap_or((0, 0));
        let mut md = b.record("ArmatureModifierData")?;
        md.text("modifier.name", "Armature")?;
        md.set("modifier.type", 8)?; // eModifierType_Armature
        md.set("modifier.mode", 3)?; // eModifierMode_Realtime | eModifierMode_Render
        if prev_first != 0 {
            md.set("modifier.next", prev_first)?;
        }
        md.set("object", arm_ob_old)?;
        md.set("deformflag", 1)?; // ARM_DEF_VGROUP
        let md_old = b.push(md)?;
        let obp = ob_patches.entry(ob_old).or_default();
        obp.modifier_first = Some(md_old);
        obp.modifier_last = Some(if prev_last != 0 { prev_last } else { md_old });
        obp.extra.append(&mut b.data);

        let groups: Vec<&str> = skin["groups"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let vg_ids = b.ids(groups.len())?;
        for (gi, gname) in groups.iter().enumerate() {
            let mut dg = b.record("bDeformGroup")?;
            dg.links(&vg_ids, gi)?;
            dg.text("name", gname)?;
            b.data_at(vg_ids[gi], dg)?;
        }
        let weights = skin["weights"].as_array().cloned().unwrap_or_default();
        let totvert = file
            .get(me_old)
            .map(|v| usize::try_from(v.int("totvert").max(0)).unwrap_or(0))
            .unwrap_or(weights.len());
        let mut dvert_bytes = Vec::new();
        let dvert_sdna = b.record("MDeformVert")?.index;
        let dw_sdna = b.record("MDeformWeight")?.index;
        let emit_cnt = totvert.max(weights.len());
        for vi in 0..emit_cnt {
            let entries = weights.get(vi).and_then(Value::as_array).cloned().unwrap_or_default();
            let dw_old = if entries.is_empty() {
                0
            } else {
                let mut buf = Vec::new();
                for pair in &entries {
                    let g = pair[0].as_u64().unwrap_or(0);
                    let w = pair[1].as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                    let mut dw = b.record("MDeformWeight")?;
                    dw.set("def_nr", g)?;
                    dw.float("weight", w)?;
                    buf.extend_from_slice(&dw.bytes);
                }
                b.emit(dw_sdna, entries.len(), &buf)?
            };
            let mut dv = b.record("MDeformVert")?;
            dv.set("dw", dw_old)?;
            dv.set("totweight", entries.len() as u64)?;
            dvert_bytes.extend_from_slice(&dv.bytes);
        }
        let dvert_old = if emit_cnt == 0 {
            0
        } else {
            b.emit(dvert_sdna, emit_cnt, &dvert_bytes)?
        };
        // Attach CD_MDEFORMVERT (type = 2) CustomDataLayer onto Mesh.vdata for Blender 5.3!
        let mut vdata_layers = 0u64;
        let mut vdata_tot = 0u32;
        if dvert_old != 0
            && let Some(mv) = file.get(me_old)
            && mv.field("vdata.layers").is_some()
        {
            let existing_ptr = mv.ptr("vdata.layers");
            let existing_tot = usize::try_from(mv.int("vdata.totlayer").max(0)).unwrap_or(0);
            let mut cdl = b.record("CustomDataLayer")?;
            let cdl_sdna = cdl.index;
            let cdl_size = cdl.bytes.len();
            cdl.set("type", 2)?; // CD_MDEFORMVERT
            cdl.set("data", dvert_old)?;
            let mut combined = Vec::with_capacity((existing_tot + 1) * cdl_size);
            if existing_ptr != 0
                && existing_tot > 0
                && let Some(eblk) = file.block(existing_ptr)
            {
                let epay = file.payload(eblk);
                let take = (existing_tot * cdl_size).min(epay.len());
                combined.extend_from_slice(&epay[..take]);
            }
            combined.extend_from_slice(&cdl.bytes);
            let new_cnt = combined.len() / cdl_size;
            vdata_layers = b.emit(cdl_sdna, new_cnt, &combined)?;
            vdata_tot = new_cnt as u32;
        }
        let mut me_extra = std::mem::take(&mut b.data);
        let mep = me_patches.entry(me_old).or_default();
        mep.vg_first = vg_ids.first().copied().unwrap_or(0);
        mep.vg_last = vg_ids.last().copied().unwrap_or(0);
        mep.dvert = dvert_old;
        mep.vdata_layers = vdata_layers;
        mep.vdata_tot = vdata_tot;
        mep.extra.append(&mut me_extra);
    }

    let mut out = h.encode()?;
    out.reserve(raw.len() + additions.len() + 4096);
    for blk in file.blocks() {
        if blk.code == *b"DNA1" {
            out.append(&mut additions);
        }
        out.extend(blk.encode(h)?);
        let start = out.len();
        out.extend(file.payload(blk));
        if let Some(mut p) = ob_patches.remove(&blk.old)
            && let Some(v) = file.get(blk.old)
        {
            if let Some(d) = p.data {
                // Explicitly enforce OB_ARMATURE (25) alongside data to prevent type confusion
                if let Some(tf) = v.field("type") && tf.bytes().len() == 2 {
                    out[start + tf.offset()..start + tf.offset() + 2].copy_from_slice(&25i16.to_le_bytes());
                }
                patch_ptr(&mut out[start..], v, "data", d)?;
            }
            if let Some(ps) = p.pose { patch_ptr(&mut out[start..], v, "pose", ps)?; }
            if let (Some(mf), Some(ml)) = (p.modifier_first, p.modifier_last) {
                patch_list(&mut out[start..], v, "modifiers", mf, ml)?;
            }
            out.append(&mut p.extra);
        }
        if let Some(mut p) = me_patches.remove(&blk.old)
            && let Some(v) = file.get(blk.old)
        {
            if v.field("vertex_group_names.first").is_some() {
                patch_list(&mut out[start..], v, "vertex_group_names", p.vg_first, p.vg_last)?;
            }
            if v.field("defbase.first").is_some() {
                patch_list(&mut out[start..], v, "defbase", p.vg_first, p.vg_last)?;
            }
            if p.dvert != 0 && v.field("dvert").is_some() {
                patch_ptr(&mut out[start..], v, "dvert", p.dvert)?;
            }
            if p.vdata_layers != 0 && v.field("vdata.layers").is_some() {
                patch_ptr(&mut out[start..], v, "vdata.layers", p.vdata_layers)?;
                if let Some(f) = v.field("vdata.totlayer") && f.bytes().len() == 4 {
                    out[start + f.offset()..start + f.offset() + 4].copy_from_slice(&p.vdata_tot.to_le_bytes());
                }
                if let Some(f) = v.field("vdata.maxlayer") && f.bytes().len() == 4 {
                    out[start + f.offset()..start + f.offset() + 4].copy_from_slice(&p.vdata_tot.to_le_bytes());
                }
            }
            out.append(&mut p.extra);
        }
    }
    Ok(out)
}