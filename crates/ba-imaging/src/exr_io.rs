//! OpenEXR encoding with full Blender 5.3 parity: 16-bit half (`HALF`) and
//! 32-bit float (`FLOAT`), `BW`/`RGB`/`RGBA` channel modes, OpenEXR compression
//! codecs (`NONE`, `RLE`, `ZIPS`, `ZIP`, `PIZ`, `PXR24`, `B44`, `B44A`, `DWAA`,
//! `DWAB`), uncropped render-border `dataWindow` within full-canvas
//! `displayWindow`, and multilayer AOV passes.
use exr::prelude::{
    AnyChannel, AnyChannels, Compression, Encoding, FlatSamples, Image, ImageAttributes,
    IntegerBounds, Layer, LayerAttributes, SmallVec, Text, Vec2, WritableImage, f16,
};
use std::io::Cursor;

/// Sample precision written to an OpenEXR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrDepth {
    /// 16-bit IEEE 754 half-precision float (`HALF`).
    Half,
    /// 32-bit IEEE 754 single-precision float (`FLOAT`).
    Float,
}

impl ExrDepth {
    pub fn from_color_depth(depth: &str) -> Self {
        if depth == "16" {
            Self::Half
        } else {
            Self::Float
        }
    }
}

/// Channel layout for single-layer `OPEN_EXR` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrChannels {
    /// Single luminance channel (`Y`).
    Grey,
    /// Three colour channels (`R`, `G`, `B`).
    Rgb,
    /// Four channels (`R`, `G`, `B`, `A`).
    Rgba,
}

impl ExrChannels {
    pub fn from_color_mode(mode: &str) -> Self {
        match mode {
            "BW" => Self::Grey,
            "RGB" => Self::Rgb,
            _ => Self::Rgba,
        }
    }
}

/// OpenEXR compression codec matching Blender 5.3's `image_settings.exr_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrCodec {
    None,
    Rle,
    Zips,
    Zip,
    Piz,
    Pxr24,
    B44,
    B44a,
    Dwaa,
    Dwab,
}

impl ExrCodec {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_uppercase().as_str() {
            "" | "ZIP" => Ok(Self::Zip),
            "NONE" => Ok(Self::None),
            "RLE" => Ok(Self::Rle),
            "ZIPS" => Ok(Self::Zips),
            "PIZ" => Ok(Self::Piz),
            "PXR24" => Ok(Self::Pxr24),
            "B44" => Ok(Self::B44),
            "B44A" => Ok(Self::B44a),
            "DWAA" => Ok(Self::Dwaa),
            "DWAB" => Ok(Self::Dwab),
            other => Err(format!("Unsupported OpenEXR codec '{other}'")),
        }
    }

    pub fn to_exr_compression(self) -> Compression {
        match self {
            Self::None => Compression::Uncompressed,
            Self::Rle => Compression::RLE,
            Self::Zips => Compression::ZIP1,
            Self::Zip => Compression::ZIP16,
            Self::Piz => Compression::PIZ,
            Self::Pxr24 => Compression::PXR24,
            Self::B44 => Compression::B44,
            Self::B44a => Compression::B44A,
            Self::Dwaa => Compression::DWAA(None),
            Self::Dwab => Compression::DWAB(None),
        }
    }
}

/// Display and data window geometry in top-left file pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrWindow {
    /// Full canvas `[width, height]` (`displayWindow` is `[0, 0]..[w-1, h-1]`).
    pub display_size: [u32; 2],
    /// Top-left origin `[x, y]` of the stored pixel rectangle (`dataWindow.min`).
    pub data_origin: [i32; 2],
    /// Dimensions `[width, height]` of the stored pixel rectangle.
    pub data_size: [u32; 2],
}

impl ExrWindow {
    /// Full-frame window where `displayWindow == dataWindow`.
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            display_size: [width, height],
            data_origin: [0, 0],
            data_size: [width, height],
        }
    }
}

/// Encoding options for single-layer or multilayer OpenEXR output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrOptions {
    pub depth: ExrDepth,
    pub channels: ExrChannels,
    pub codec: ExrCodec,
    pub window: ExrWindow,
}

/// One named AOV/render pass for multilayer OpenEXR output.
#[derive(Debug, Clone)]
pub struct ExrPass<'a> {
    /// Layer/pass name (e.g. `"ViewLayer.Combined"`, `"ViewLayer.Depth"`, `"Normal"`).
    pub name: &'a str,
    /// Named scalar channel slices `(channel_name, values)` where each slice
    /// has length `data_size[0] * data_size[1]` in row-major top-down order.
    pub channels: Vec<(&'a str, Vec<f32>)>,
}

fn make_channel(name: &str, values: Vec<f32>, depth: ExrDepth) -> AnyChannel<FlatSamples> {
    let samples = match depth {
        ExrDepth::Half => FlatSamples::F16(values.into_iter().map(f16::from_f32).collect()),
        ExrDepth::Float => FlatSamples::F32(values),
    };
    AnyChannel::new(Text::from(name), samples)
}

fn encoding_for(codec: ExrCodec) -> Encoding {
    Encoding {
        compression: codec.to_exr_compression(),
        ..Encoding::FAST_LOSSLESS
    }
}

/// Encode a single-layer OpenEXR from row-major top-down scene-linear RGBA
/// pixels covering `options.window.data_size`.
pub fn encode_exr_single(
    linear_rgba: &[[f32; 4]],
    options: ExrOptions,
) -> Result<Vec<u8>, String> {
    let [dw, dh] = options.window.data_size;
    let [disp_w, disp_h] = options.window.display_size;
    if dw == 0 || dh == 0 || disp_w == 0 || disp_h == 0 {
        return Err("EXR dimensions must be non-zero".to_owned());
    }
    let expected = (dw as usize)
        .checked_mul(dh as usize)
        .ok_or_else(|| "EXR pixel count overflow".to_owned())?;
    if linear_rgba.len() != expected {
        return Err(format!(
            "EXR linear buffer has {} pixels for a {dw}x{dh} dataWindow",
            linear_rgba.len()
        ));
    }
    let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    match options.channels {
        ExrChannels::Grey => {
            let y: Vec<f32> = linear_rgba
                .iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .collect();
            chans.push(make_channel("Y", y, options.depth));
        }
        ExrChannels::Rgb => {
            // OpenEXR stores channels sorted alphabetically by name (B, G, R).
            let b: Vec<f32> = linear_rgba.iter().map(|p| p[2]).collect();
            let g: Vec<f32> = linear_rgba.iter().map(|p| p[1]).collect();
            let r: Vec<f32> = linear_rgba.iter().map(|p| p[0]).collect();
            chans.push(make_channel("B", b, options.depth));
            chans.push(make_channel("G", g, options.depth));
            chans.push(make_channel("R", r, options.depth));
        }
        ExrChannels::Rgba => {
            // OpenEXR stores channels sorted alphabetically by name (A, B, G, R).
            let a: Vec<f32> = linear_rgba.iter().map(|p| p[3]).collect();
            let b: Vec<f32> = linear_rgba.iter().map(|p| p[2]).collect();
            let g: Vec<f32> = linear_rgba.iter().map(|p| p[1]).collect();
            let r: Vec<f32> = linear_rgba.iter().map(|p| p[0]).collect();
            chans.push(make_channel("A", a, options.depth));
            chans.push(make_channel("B", b, options.depth));
            chans.push(make_channel("G", g, options.depth));
            chans.push(make_channel("R", r, options.depth));
        }
    }
    let layer_attrs = LayerAttributes {
        layer_position: Vec2(options.window.data_origin[0], options.window.data_origin[1]),
        ..LayerAttributes::default()
    };
    let layer = Layer::new(
        (dw as usize, dh as usize),
        layer_attrs,
        encoding_for(options.codec),
        AnyChannels::sort(chans),
    );
    let mut img_attrs = ImageAttributes::new(IntegerBounds::from_dimensions((
        disp_w as usize,
        disp_h as usize,
    )));
    img_attrs.pixel_aspect = 1.0;
    let image = Image {
        attributes: img_attrs,
        layer_data: layer,
    };
    let mut buf = Cursor::new(Vec::new());
    image
        .write()
        .to_buffered(&mut buf)
        .map_err(|e| format!("EXR encode failed: {e}"))?;
    Ok(buf.into_inner())
}

/// Encode a multilayer OpenEXR containing one or more named AOV / render pass
/// layers (e.g. `ViewLayer.Combined`, `ViewLayer.Depth`, `ViewLayer.Normal`).
pub fn encode_exr_multilayer(
    passes: &[ExrPass<'_>],
    depth: ExrDepth,
    codec: ExrCodec,
    window: ExrWindow,
) -> Result<Vec<u8>, String> {
    let [dw, dh] = window.data_size;
    let [disp_w, disp_h] = window.display_size;
    if dw == 0 || dh == 0 || disp_w == 0 || disp_h == 0 {
        return Err("EXR dimensions must be non-zero".to_owned());
    }
    if passes.is_empty() {
        return Err("Multilayer EXR requires at least one pass".to_owned());
    }
    let expected = (dw as usize)
        .checked_mul(dh as usize)
        .ok_or_else(|| "EXR pixel count overflow".to_owned())?;
    let mut layers: Vec<Layer<AnyChannels<FlatSamples>>> = Vec::new();
    for pass in passes {
        if pass.channels.is_empty() {
            return Err(format!("EXR pass '{}' has no channels", pass.name));
        }
        let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
        for (ch_name, values) in &pass.channels {
            if values.len() != expected {
                return Err(format!(
                    "EXR pass '{}.{}' has {} samples for {dw}x{dh}",
                    pass.name,
                    ch_name,
                    values.len()
                ));
            }
            chans.push(make_channel(ch_name, values.clone(), depth));
        }
        let mut attrs = LayerAttributes::named(Text::from(pass.name));
        attrs.layer_position = Vec2(window.data_origin[0], window.data_origin[1]);
        layers.push(Layer::new(
            (dw as usize, dh as usize),
            attrs,
            encoding_for(codec),
            AnyChannels::sort(chans),
        ));
    }
    let mut img_attrs = ImageAttributes::new(IntegerBounds::from_dimensions((
        disp_w as usize,
        disp_h as usize,
    )));
    img_attrs.pixel_aspect = 1.0;
    let image = Image::from_layers(img_attrs, layers);
    let mut buf = Cursor::new(Vec::new());
    image
        .write()
        .to_buffered(&mut buf)
        .map_err(|e| format!("Multilayer EXR encode failed: {e}"))?;
    Ok(buf.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::{MetaData, SampleType};

    fn gradient(w: u32, h: u32) -> Vec<[f32; 4]> {
        (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    [
                        x as f32 / w as f32 * 4.0,
                        y as f32 / h as f32 * 2.0,
                        0.25,
                        0.75,
                    ]
                })
            })
            .collect()
    }

    #[test]
    fn half_rgb_and_float_rgba_and_bw_encode_exact_channels_and_types() {
        let px = gradient(8, 6);
        let half_rgb = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Half,
                channels: ExrChannels::Rgb,
                codec: ExrCodec::Zip,
                window: ExrWindow::full(8, 6),
            },
        )
        .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&half_rgb), false).unwrap();
        let hdr = &meta.headers[0];
        let names: Vec<_> = hdr
            .channels
            .list
            .iter()
            .map(|c| c.name.to_string())
            .collect();
        assert_eq!(names, vec!["B", "G", "R"]);
        assert!(hdr.channels.list.iter().all(|c| c.sample_type == SampleType::F16));
        assert_eq!(hdr.compression, Compression::ZIP16);

        let float_bw = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Float,
                channels: ExrChannels::Grey,
                codec: ExrCodec::Piz,
                window: ExrWindow::full(8, 6),
            },
        )
        .unwrap();
        let meta_bw = MetaData::read_from_buffered(Cursor::new(&float_bw), false).unwrap();
        let hdr_bw = &meta_bw.headers[0];
        assert_eq!(hdr_bw.channels.list.len(), 1);
        assert_eq!(hdr_bw.channels.list[0].name.to_string(), "Y");
        assert_eq!(hdr_bw.channels.list[0].sample_type, SampleType::F32);
        assert_eq!(hdr_bw.compression, Compression::PIZ);
    }

    #[test]
    fn all_supported_codecs_roundtrip_header() {
        let px = gradient(16, 16);
        for (name, expected) in [
            ("NONE", Compression::Uncompressed),
            ("RLE", Compression::RLE),
            ("ZIPS", Compression::ZIP1),
            ("ZIP", Compression::ZIP16),
            ("PIZ", Compression::PIZ),
            ("PXR24", Compression::PXR24),
            ("B44", Compression::B44),
            ("B44A", Compression::B44A),
            ("DWAA", Compression::DWAA(None)),
            ("DWAB", Compression::DWAB(None)),
        ] {
            let codec = ExrCodec::parse(name).unwrap();
            let bytes = encode_exr_single(
                &px,
                ExrOptions {
                    depth: ExrDepth::Half,
                    channels: ExrChannels::Rgba,
                    codec,
                    window: ExrWindow::full(16, 16),
                },
            )
            .unwrap();
            let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
            assert_eq!(
                std::mem::discriminant(&meta.headers[0].compression),
                std::mem::discriminant(&expected),
                "codec {name}"
            );
        }
        assert!(ExrCodec::parse("HTJ2K").is_err());
    }

    #[test]
    fn uncropped_border_sets_distinct_data_window_and_display_window() {
        let px = gradient(8, 6);
        let bytes = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Float,
                channels: ExrChannels::Rgba,
                codec: ExrCodec::Zip,
                window: ExrWindow {
                    display_size: [32, 24],
                    data_origin: [4, 6],
                    data_size: [8, 6],
                },
            },
        )
        .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
        let hdr = &meta.headers[0];
        let disp = hdr.shared_attributes.display_window;
        let data = hdr.data_window();
        assert_eq!(
            [disp.position.x(), disp.position.y(), disp.max().x(), disp.max().y()],
            [0, 0, 31, 23]
        );
        assert_eq!(
            [data.position.x(), data.position.y(), data.max().x(), data.max().y()],
            [4, 6, 11, 11]
        );
    }

    #[test]
    fn multilayer_aov_passes_write_named_layers() {
        let n = 4 * 4;
        let passes = vec![
            ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![
                    ("R", vec![1.0; n]),
                    ("G", vec![0.5; n]),
                    ("B", vec![0.25; n]),
                    ("A", vec![1.0; n]),
                ],
            },
            ExrPass {
                name: "ViewLayer.Depth",
                channels: vec![("Z", vec![5.5; n])],
            },
            ExrPass {
                name: "ViewLayer.Normal",
                channels: vec![
                    ("X", vec![0.0; n]),
                    ("Y", vec![0.0; n]),
                    ("Z", vec![1.0; n]),
                ],
            },
        ];
        let bytes =
            encode_exr_multilayer(&passes, ExrDepth::Half, ExrCodec::Zip, ExrWindow::full(4, 4))
                .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
        assert_eq!(meta.headers.len(), 3);
        let names: Vec<_> = meta
            .headers
            .iter()
            .map(|h| h.own_attributes.layer_name.as_ref().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            vec!["ViewLayer.Combined", "ViewLayer.Depth", "ViewLayer.Normal"]
        );
    }
}
