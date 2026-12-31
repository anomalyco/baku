//! Shader node storage and the evaluated frame's id of a material.
use super::edit::{Edit, Key};
use super::{Handle, Kind, NativeEngine, Result, ShimError};
use crate::blend_bridge::ViewCurves;
use ba_data_abi::blend::Endian;
use ba_data_abi::scene_graph::Id;

/// A field of a storage record to set when the document's SDNA has it.
pub enum StorageField<'a> {
    Int(&'a str, i64),
    Floats(&'a str, &'a [f32]),
}

fn add_curve_mapping(
    e: &mut Edit<'_>,
    owner: u64,
    count: usize,
    [low, high]: [f32; 2],
) -> Result<Key> {
    let cm_struct = e.add(owner, "CurveMapping", 1)?;
    e.int(cm_struct, "flag", 1 | 16)?; // CUMA_DO_CLIP | CUMA_EXTEND_EXTRAPOLATE
    e.floats(cm_struct, "curr.xmin", &[low])?;
    e.floats(cm_struct, "curr.xmax", &[high])?;
    e.floats(cm_struct, "curr.ymin", &[low])?;
    e.floats(cm_struct, "curr.ymax", &[high])?;
    e.floats(cm_struct, "clipr.xmin", &[low])?;
    e.floats(cm_struct, "clipr.xmax", &[high])?;
    e.floats(cm_struct, "clipr.ymin", &[low])?;
    e.floats(cm_struct, "clipr.ymax", &[high])?;
    e.floats(cm_struct, "black", &[0.0, 0.0, 0.0])?;
    e.floats(cm_struct, "white", &[1.0, 1.0, 1.0])?;
    e.floats(cm_struct, "bwmul", &[1.0, 1.0, 1.0])?;
    for i in 0..count {
        let pts = e.add(owner, "CurveMapPoint", 2)?;
        let p0 = Key::data(owner, pts.old);
        let pt_size = e
            .file
            .dna()
            .find("CurveMapPoint")
            .and_then(|s| e.file.dna().structure(s)).map(|st| st.size)
            .unwrap_or(12);
        // Write 2 linear default points (low, low) and (high, high)
        let raw = e.bytes_mut(p0)?;
        if raw.len() >= pt_size * 2 {
            raw[0..4].copy_from_slice(&low.to_le_bytes());
            raw[4..8].copy_from_slice(&low.to_le_bytes());
            raw[pt_size..pt_size + 4].copy_from_slice(&high.to_le_bytes());
            raw[pt_size + 4..pt_size + 8].copy_from_slice(&high.to_le_bytes());
        }
        let cm_dna = e.file.dna().find("CurveMap");
        let mapping_dna = e.file.dna().find("CurveMapping");
        if let (Some(cm_s), Some(m_s)) = (cm_dna, mapping_dna)
            && let (Some(cm_f), Some(tp_f), Some(crv_f)) = (
                e.file.dna().field(m_s, "cm"),
                e.file.dna().field(cm_s, "totpoint"),
                e.file.dna().field(cm_s, "curve"),
            )
        {
            let stride = cm_f.size / cm_f.count.max(1);
            let base = cm_f.offset + i * stride;
            let buf = e.bytes_mut(cm_struct)?;
            if base + stride <= buf.len() {
                buf[base + tp_f.offset..base + tp_f.offset + 2]
                    .copy_from_slice(&2i16.to_le_bytes());
                buf[base + crv_f.offset..base + crv_f.offset + 8]
                    .copy_from_slice(&pts.old.to_le_bytes());
            }
        }
    }
    Ok(cm_struct)
}

fn write_curve_points(
    e: &mut Edit<'_>,
    owner: u64,
    cm_key: Key,
    curves: &[Vec<(f32, f32, i16)>],
) -> Result<()> {
    let pt_size = e
        .file
        .dna()
        .find("CurveMapPoint")
        .and_then(|s| e.file.dna().structure(s)).map(|st| st.size)
        .unwrap_or(12);
    let cm_dna = e.file.dna().find("CurveMap");
    let mapping_dna = e.file.dna().find("CurveMapping");
    let (Some(cm_s), Some(m_s)) = (cm_dna, mapping_dna) else {
        return Ok(());
    };
    let (Some(cm_f), Some(tp_f), Some(crv_f)) = (
        e.file.dna().field(m_s, "cm"),
        e.file.dna().field(cm_s, "totpoint"),
        e.file.dna().field(cm_s, "curve"),
    ) else {
        return Ok(());
    };
    let stride = cm_f.size / cm_f.count.max(1);
    for (i, pts) in curves.iter().enumerate().take(4) {
        let base = cm_f.offset + i * stride;
        let old_pts_ptr = {
            let buf = e.bytes(cm_key)?;
            if base + crv_f.offset + 8 <= buf.len() {
                u64::from_le_bytes(
                    buf[base + crv_f.offset..base + crv_f.offset + 8]
                        .try_into()
                        .unwrap(),
                )
            } else {
                0
            }
        };
        if old_pts_ptr != 0 {
            let _ = e.delete(Key::data(owner, old_pts_ptr));
        }
        let new_ptr = if pts.is_empty() {
            0
        } else {
            let blk = e.add(owner, "CurveMapPoint", pts.len())?;
            let raw = e.bytes_mut(blk)?;
            for (idx, &(x, y, pflag)) in pts.iter().enumerate() {
                let off = idx * pt_size;
                if off + 10 <= raw.len() {
                    raw[off..off + 4].copy_from_slice(&x.to_le_bytes());
                    raw[off + 4..off + 8].copy_from_slice(&y.to_le_bytes());
                    raw[off + 8..off + 10].copy_from_slice(&pflag.to_le_bytes());
                }
            }
            blk.old
        };
        let buf = e.bytes_mut(cm_key)?;
        if base + stride <= buf.len() {
            buf[base + tp_f.offset..base + tp_f.offset + 2]
                .copy_from_slice(&(pts.len() as i16).to_le_bytes());
            buf[base + crv_f.offset..base + crv_f.offset + 8]
                .copy_from_slice(&new_ptr.to_le_bytes());
        }
    }
    Ok(())
}

impl NativeEngine {
    /// Give a node the storage record its type keeps (`NodeTexImage`,
    /// `NodeShaderNormalMap`, ...), zeroed except for `fields`. A node that
    /// already has storage is refused.
    pub fn create_node_storage(
        &mut self,
        node: Handle,
        ty: &str,
        fields: &[StorageField<'_>],
    ) -> Result<()> {
        let view = self.value(node)?;
        if view.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        if view.ptr("storage") != 0 {
            return Err(ShimError::invalid("the node already has storage"));
        }
        let dna = self.document().dna();
        let record = dna
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("this document has no {ty}")))?;
        let known: Vec<bool> = fields
            .iter()
            .map(|field| {
                let (StorageField::Int(path, _) | StorageField::Floats(path, _)) = field;
                // A nested path is checked by its first member.
                let head = path.split('.').next().unwrap_or(path);
                dna.field(record, head).is_some()
            })
            .collect();
        let textured = ty.starts_with("NodeTex") && dna.field(record, "base").is_some();
        self.writable(node)?;
        let (owner, key) = (node.key.owner, node.key);
        self.edit(|e| {
            let storage = e.add(owner, ty, 1)?;
            for (field, known) in fields.iter().zip(known) {
                if !known {
                    continue;
                }
                match field {
                    StorageField::Int(path, value) => e.int(storage, path, *value)?,
                    StorageField::Floats(path, values) => e.floats(storage, path, values)?,
                }
            }
            if textured {
                // Blender applies these to every texture lookup; zeros would sample a single point in black.
                e.floats(storage, "base.tex_mapping.size", &[1.0; 3])?;
                e.floats(storage, "base.tex_mapping.max", &[1.0; 3])?;
                for (axis, at) in ["projx", "projy", "projz"].into_iter().zip(1..) {
                    e.int(storage, &format!("base.tex_mapping.{axis}"), at)?;
                }
                for level in ["bright", "contrast", "saturation"] {
                    e.floats(storage, &format!("base.color_mapping.{level}"), &[1.0])?;
                }
                e.floats(storage, "base.color_mapping.blend_color", &[0.8; 3])?;
            }
            e.ptr(key, "storage", storage.old)
        })
    }

    /// Populate or update the `ColorBand` storage of a `ShaderNodeValToRGB` node.
    pub fn set_color_ramp(
        &mut self,
        node: Handle,
        interpolation: &str,
        stops: &[(f32, [f32; 4])],
    ) -> Result<()> {
        let view = self.value(node)?;
        if view.ty() != "bNode" || view.string("idname") != "ShaderNodeValToRGB" {
            return Err(ShimError::invalid("expected a ShaderNodeValToRGB node"));
        }
        if stops.is_empty() || stops.len() > 32 {
            return Err(ShimError::range("ColorBand requires 1..=32 stops"));
        }
        if !stops
            .iter()
            .all(|(pos, rgba)| pos.is_finite() && rgba.iter().all(|c| c.is_finite()))
        {
            return Err(ShimError::value("non-finite color ramp stop"));
        }
        let ipotype = match interpolation {
            "LINEAR" => 0i64,
            "EASE" => 1,
            "B_SPLINE" => 2,
            "CARDINAL" => 3,
            "CONSTANT" => 4,
            _ => {
                return Err(ShimError::value(format!(
                    "invalid color ramp interpolation '{interpolation}'"
                )));
            }
        };
        let storage_old = view.ptr("storage");
        let endian = self.document().header().endian;
        let (elem_size, max_stops, offsets) = {
            let dna = self.document().dna();
            let band = dna
                .find("ColorBand")
                .ok_or_else(|| ShimError::unsupported("this document has no ColorBand"))?;
            let cbdata = dna
                .find("CBData")
                .ok_or_else(|| ShimError::unsupported("this document has no CBData"))?;
            let data_field = dna
                .field(band, "data")
                .ok_or_else(|| ShimError::missing("ColorBand.data"))?;
            let count = data_field.count.max(1);
            let elem_size = data_field.size / count;
            let off = |name: &str| -> Result<usize> {
                let f = dna
                    .field(cbdata, name)
                    .ok_or_else(|| ShimError::missing(format!("CBData.{name}")))?;
                if f.size != 4 || f.offset + 4 > elem_size {
                    return Err(ShimError::invalid(format!("invalid CBData.{name} layout")));
                }
                Ok(f.offset)
            };
            (
                elem_size,
                count,
                [off("pos")?, off("r")?, off("g")?, off("b")?, off("a")?],
            )
        };
        if stops.len() > max_stops {
            return Err(ShimError::range("too many color ramp stops"));
        }
        self.writable(node)?;
        let (owner, key) = (node.key.owner, node.key);
        let stops = stops.to_vec();
        self.edit(move |e| {
            let storage = if storage_old == 0 {
                let created = e.add(owner, "ColorBand", 1)?;
                e.ptr(key, "storage", created.old)?;
                created
            } else {
                Key::data(owner, storage_old)
            };
            e.int(storage, "tot", stops.len() as i64)?;
            e.int(storage, "cur", 0)?;
            e.int(storage, "ipotype", ipotype)?;
            e.int(storage, "ipotype_hue", 0)?;
            e.int(storage, "color_mode", 0)?;
            let buf = e.field(storage, "data")?;
            buf.fill(0);
            for (index, &(pos, [r, g, b, a])) in stops.iter().enumerate() {
                let base = index * elem_size;
                for (&off, val) in offsets.iter().zip([pos, r, g, b, a]) {
                    let bytes = match endian {
                        Endian::Little => val.to_bits().to_le_bytes(),
                        Endian::Big => val.to_bits().to_be_bytes(),
                    };
                    buf[base + off..base + off + 4].copy_from_slice(&bytes);
                }
            }
            Ok(())
        })
    }

    /// Read the `ColorBand` storage of a `ShaderNodeValToRGB` node:
    /// `(interpolation, color_mode, hue_interpolation, stops)`.
    #[allow(clippy::type_complexity)]
    pub fn read_color_ramp(
        &self,
        node: Handle,
    ) -> Result<(String, String, String, Vec<(f32, [f32; 4])>)> {
        let view = self.value(node)?;
        if view.ty() != "bNode" || view.string("idname") != "ShaderNodeValToRGB" {
            return Err(ShimError::invalid("expected a ShaderNodeValToRGB node"));
        }
        let Some(band) = view.follow("storage") else {
            return Ok((
                "LINEAR".into(),
                "RGB".into(),
                "NEAR".into(),
                vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
            ));
        };
        let interp = match band.int("ipotype") {
            1 => "EASE",
            2 => "B_SPLINE",
            3 => "CARDINAL",
            4 => "CONSTANT",
            _ => "LINEAR",
        };
        let mode = match band.int("color_mode") {
            1 => "HSV",
            2 => "HSL",
            _ => "RGB",
        };
        let hue = match band.int("ipotype_hue") {
            1 => "FAR",
            2 => "CW",
            3 => "CCW",
            _ => "NEAR",
        };
        let tot = band.int("tot").clamp(0, 32) as usize;
        let mut stops = Vec::with_capacity(tot);
        if let Some(data_arr) = band.field("data") {
            for i in 0..tot {
                if let Some(item) = data_arr.at(i) {
                    stops.push((
                        item.float("pos"),
                        [
                            item.float("r"),
                            item.float("g"),
                            item.float("b"),
                            item.float("a"),
                        ],
                    ));
                }
            }
        }
        Ok((interp.into(), mode.into(), hue.into(), stops))
    }

    /// Update `ColorBand` mode/interpolation/hue_interpolation + stops on `ShaderNodeValToRGB`.
    pub fn set_color_ramp_full(
        &mut self,
        node: Handle,
        interpolation: &str,
        color_mode: &str,
        hue_interpolation: &str,
        stops: &[(f32, [f32; 4])],
    ) -> Result<()> {
        let mode_code = match color_mode {
            "RGB" => 0i64,
            "HSV" => 1,
            "HSL" => 2,
            _ => {
                return Err(ShimError::value(format!(
                    "invalid color ramp color_mode '{color_mode}'"
                )));
            }
        };
        let hue_code = match hue_interpolation {
            "NEAR" => 0i64,
            "FAR" => 1,
            "CW" => 2,
            "CCW" => 3,
            _ => {
                return Err(ShimError::value(format!(
                    "invalid color ramp hue_interpolation '{hue_interpolation}'"
                )));
            }
        };
        self.set_color_ramp(node, interpolation, stops)?;
        let st_old = self.value(node)?.ptr("storage");
        if st_old != 0 {
            let sk = Key::data(node.key.owner, st_old);
            self.edit(move |e| {
                e.int(sk, "color_mode", mode_code)?;
                e.int(sk, "ipotype_hue", hue_code)?;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Initialize default `CurveMapping` storage on a curve shader node
    /// (`ShaderNodeRGBCurve`, `ShaderNodeVectorCurve`, `ShaderNodeFloatCurve`).
    pub fn init_curve_mapping(
        &mut self,
        node: Handle,
        curve_count: usize,
        min_v: f32,
        max_v: f32,
    ) -> Result<()> {
        let view = self.value(node)?;
        if view.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        if view.ptr("storage") != 0 {
            return Ok(());
        }
        let dna = self.document().dna();
        if dna.find("CurveMapping").is_none() || dna.find("CurveMapPoint").is_none() {
            return Ok(());
        }
        let cm_count = curve_count.clamp(1, 4);
        let owner = node.key.owner;
        let node_key = node.key;
        self.writable(node)?;
        self.edit(move |e| {
            let cm_struct = add_curve_mapping(e, owner, cm_count, [min_v, max_v])?;
            e.ptr(node_key, "storage", cm_struct.old)?;
            Ok(())
        })
    }

    /// Turn the curves of a scene's colour management on with these, or off. Off keeps the
    /// curves in the file, as Blender does.
    pub fn set_view_curves(&mut self, scene: Handle, curves: Option<&ViewCurves>) -> Result<()> {
        if self.kind(scene)? != Kind::Scene {
            return Err(ShimError::invalid("expected a scene"));
        }
        const USE_CURVES: i64 = 1;
        let flag = self.value(scene)?.int("view_settings.flag");
        let Some(curves) = curves else {
            if flag & USE_CURVES == 0 {
                return Ok(());
            }
            self.writable(scene)?;
            return self.edit(move |e| e.int(scene.key, "view_settings.flag", flag & !USE_CURVES));
        };
        curves.bake().map_err(ShimError::value)?;
        let old = self.value(scene)?.ptr("view_settings.curve_mapping");
        let owner = scene.key.owner;
        let points: Vec<_> = (0..4).map(|i| curves.stored(i)).collect();
        let (black, white) = (curves.black_level, curves.white_level);
        let scale: [f32; 3] = std::array::from_fn(|i| 1. / (white[i] - black[i]).max(1e-5));
        let tone = if curves.film_like { 2 } else { 0 };
        // CUMA_DO_CLIP and CUMA_EXTEND_EXTRAPOLATE.
        let map_flag = i64::from(curves.clipped()) | if curves.extrapolate { 16 } else { 0 };
        self.writable(scene)?;
        self.edit(move |e| {
            let map = if old == 0 {
                let map = add_curve_mapping(e, owner, 4, [0., 1.])?;
                e.ptr(scene.key, "view_settings.curve_mapping", map.old)?;
                map
            } else {
                Key::data(owner, old)
            };
            write_curve_points(e, owner, map, &points)?;
            e.int(map, "flag", map_flag)?;
            e.int(map, "tone", tone)?;
            for rect in ["curr", "clipr"] {
                for (side, v) in [("xmin", 0.), ("xmax", 1.), ("ymin", 0.), ("ymax", 1.)] {
                    e.floats(map, &format!("{rect}.{side}"), &[v])?;
                }
            }
            e.floats(map, "black", &black)?;
            e.floats(map, "white", &white)?;
            // Blender applies this factor as it finds it.
            e.floats(map, "bwmul", &scale)?;
            e.int(scene.key, "view_settings.flag", flag | USE_CURVES)
        })
    }

    /// Read all curves' points `Vec<Vec<(f32, f32, i16)>>` plus `use_clip` and `extend`
    /// from a `CurveMapping` node's storage.
    #[allow(clippy::type_complexity)]
    pub fn read_curve_mapping(
        &self,
        node: Handle,
    ) -> Result<(bool, String, Vec<Vec<(f32, f32, i16)>>)> {
        let view = self.value(node)?;
        let idname = view.string("idname");
        let default_curves = match idname {
            "ShaderNodeRGBCurve" => 4,
            "ShaderNodeVectorCurve" => 3,
            _ => 1,
        };
        let Some(cm) = view.follow("storage") else {
            return Ok((
                true,
                "EXTRAPOLATED".into(),
                vec![vec![(0.0, 0.0, 0), (1.0, 1.0, 0)]; default_curves],
            ));
        };
        let flag = cm.int("flag");
        let use_clip = flag & 1 != 0;
        let extend = if flag & 16 != 0 {
            "EXTRAPOLATED"
        } else {
            "HORIZONTAL"
        };
        let mut curves = Vec::with_capacity(default_curves);
        if let Some(cm_arr) = cm.field("cm") {
            for i in 0..default_curves {
                if let Some(c) = cm_arr.at(i) {
                    let n = c.int("totpoint").max(0) as usize;
                    let mut pts = Vec::with_capacity(n);
                    for pt in c.array("curve").take(n) {
                        pts.push((pt.float("x"), pt.float("y"), pt.int("flag") as i16));
                    }
                    curves.push(pts);
                }
            }
        }
        Ok((use_clip, extend.into(), curves))
    }

    /// Write curves' points, `use_clip`, and `extend` back into a `CurveMapping` node's storage.
    pub fn write_curve_mapping(
        &mut self,
        node: Handle,
        use_clip: bool,
        extend: &str,
        curves: &[Vec<(f32, f32, i16)>],
    ) -> Result<()> {
        let extend_horiz = match extend {
            "HORIZONTAL" => true,
            "EXTRAPOLATED" => false,
            _ => return Err(ShimError::value(format!("invalid extend '{extend}'"))),
        };
        if self.value(node)?.ptr("storage") == 0 {
            let idname = self.value(node)?.string("idname").to_owned();
            let (n, lo, hi) = match idname.as_str() {
                "ShaderNodeRGBCurve" => (4, 0.0, 1.0),
                "ShaderNodeVectorCurve" => (3, -1.0, 1.0),
                _ => (1, 0.0, 1.0),
            };
            self.init_curve_mapping(node, n, lo, hi)?;
        }
        let st_old = self.value(node)?.ptr("storage");
        if st_old == 0 {
            return Err(ShimError::unsupported("CurveMapping storage unavailable"));
        }
        let owner = node.key.owner;
        let curves_owned: Vec<Vec<(f32, f32, i16)>> = curves.to_vec();
        self.writable(node)?;
        self.edit(move |e| {
            let cm_key = Key::data(owner, st_old);
            let old_flag = e.value(cm_key)?.int("flag");
            let mut next_flag = old_flag & !(1 | 16);
            if use_clip {
                next_flag |= 1;
            }
            if !extend_horiz {
                next_flag |= 16;
            }
            e.int(cm_key, "flag", next_flag)?;
            write_curve_points(e, owner, cm_key, &curves_owned)
        })
    }

    /// Sync a group node's (`ShaderNodeGroup`, `GeometryNodeGroup`, `CompositorNodeGroup`)
    /// input and output sockets to match the referenced `bNodeTree`'s interface sockets.
    pub fn sync_group_node_sockets(
        &mut self,
        node: Handle,
        group_tree: Option<Handle>,
    ) -> Result<()> {
        let Some(tree) = group_tree else {
            return Ok(());
        };
        let iface = self.tree_interface_sockets(tree)?;
        let existing_in: Vec<String> = self
            .value(node)?
            .list("inputs")
            .map(|s| s.string("identifier").to_owned())
            .collect();
        let existing_out: Vec<String> = self
            .value(node)?
            .list("outputs")
            .map(|s| s.string("identifier").to_owned())
            .collect();
        for (identifier, name, stype, _, is_out) in iface {
            if is_out {
                if !existing_out.contains(&identifier) {
                    self.create_output_socket(node, &stype, &identifier, &name)?;
                }
            } else if !existing_in.contains(&identifier) {
                self.create_input_socket(node, &stype, &identifier, &name)?;
            }
        }
        Ok(())
    }

    /// The material's id in the evaluated frame, where it is drawn.
    pub fn material_frame_id(&self, material: Handle) -> Result<Option<Id>> {
        let name = self.value(material)?.id_name().to_owned();
        if self.doc.dirty {
            return Ok(self.doc.flush_document()?.evaluated().material_id(&name));
        }
        Ok(self.doc.evaluated().material_id(&name))
    }
}
