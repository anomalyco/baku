//! Reconstruct the already validated zlib stream instead of inflating
//! a second time. Use the general decoder on any unsupported layout.
use image::{DynamicImage, RgbImage, RgbaImage};

pub(super) fn decode(data: &[u8], mut pixels: Vec<u8>) -> Option<DynamicImage> {
    let reader = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .ok()?;
    let info = reader.info();
    if info.trns.is_some() || info.animation_control.is_some() {
        return None;
    }
    let (w, h) = (info.width, info.height);
    match info.color_type {
        png::ColorType::Rgb => {
            unfilter::<3>(&mut pixels, w as usize * 3)?;
            Some(DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, pixels)?))
        }
        png::ColorType::Rgba => {
            unfilter::<4>(&mut pixels, w as usize * 4)?;
            Some(DynamicImage::ImageRgba8(RgbaImage::from_raw(w, h, pixels)?))
        }
        _ => None,
    }
}

fn unfilter<const C: usize>(pixels: &mut Vec<u8>, stride: usize) -> Option<()> {
    let height = pixels.len() / (stride + 1);
    for y in 0..height {
        let start = y * (stride + 1);
        let (prev, raw) = pixels.split_at_mut(start);
        let (&mut filter, row) = raw[..stride + 1].split_first_mut()?;
        let kind = match (y, filter) {
            (0, 2) => 0,
            (0, 4) => 1,
            _ => filter,
        };
        match kind {
            0 => {}
            1 => {
                let mut left = [0; C];
                for p in row.as_chunks_mut::<C>().0 {
                    for i in 0..C {
                        p[i] = p[i].wrapping_add(left[i]);
                    }
                    left = *p;
                }
            }
            2 => {
                for (p, &b) in row.iter_mut().zip(&prev[prev.len() - stride..]) {
                    *p = p.wrapping_add(b);
                }
            }
            3 | 4 => {
                let zero;
                let up = if y == 0 {
                    zero = vec![0; stride];
                    &zero[..]
                } else {
                    &prev[prev.len() - stride..]
                };
                let mut left = [0; C];
                let mut diag = [0; C];
                for (p, top) in row
                    .as_chunks_mut::<C>()
                    .0
                    .iter_mut()
                    .zip(up.as_chunks::<C>().0)
                {
                    for i in 0..C {
                        let (a, b, c) = (left[i], i16::from(top[i]), diag[i]);
                        let predict = if kind == 3 {
                            (a + b) >> 1
                        } else {
                            // Paeth: compare diagonal against trisections
                            // of [lo,hi]. Ties prefer left then top.
                            let bound = 3 * c - (a + b);
                            let (lo, hi) = (a.min(b), a.max(b));
                            let other = if bound >= hi { lo } else { c };
                            if bound <= lo { hi } else { other }
                        };
                        p[i] = p[i].wrapping_add(predict as u8);
                    }
                    left = p.map(i16::from);
                    diag = top.map(i16::from);
                }
            }
            _ => return None,
        }
    }
    // Compact only after reconstruction: upper neighbours still include
    // their filter-byte stride during the passes above.
    for y in 0..height {
        let start = y * (stride + 1) + 1;
        pixels.copy_within(start..start + stride, y * stride);
    }
    pixels.truncate(height * stride);
    Some(())
}

#[test]
fn rgb_and_rgba_restore_all_filters() {
    use png::{ColorType, Encoder, Filter};
    let size = [257, 19];
    let frozen = crate::Frozen::new(size, &"scene", &"renderer").unwrap();
    for color in [ColorType::Rgb, ColorType::Rgba] {
        let bytes: Vec<u8> = (0..257 * 19 * color.samples())
            .map(|i| ((i * 37) ^ (i >> 3)) as u8)
            .collect();
        for filter in [
            Filter::NoFilter,
            Filter::Sub,
            Filter::Up,
            Filter::Avg,
            Filter::Paeth,
            Filter::Adaptive,
        ] {
            let mut png = Vec::new();
            let mut enc = Encoder::new(&mut png, size[0], size[1]);
            enc.set_color(color);
            enc.set_filter(filter);
            enc.write_header()
                .unwrap()
                .write_image_data(&bytes)
                .unwrap();
            let decoded = crate::check_png(&png, size, true, |_| {}).unwrap().unwrap();
            assert_eq!(decoded.as_bytes(), bytes);
            assert_eq!(
                crate::verify(&frozen, 0, &png).unwrap().alpha,
                color == ColorType::Rgba
            );
        }
    }
}
