//! Inspect a flat OpenEXR v2 header before admitting the compressed payload.
//! The image crate's RGB decoder reports the display window, whereas OIIO
//! allocates the data window and decodes every stored channel.

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = bytes.split_at_checked(n)?;
    *bytes = tail;
    Some(head)
}

fn name<'a>(bytes: &mut &'a [u8]) -> Option<&'a [u8]> {
    let n = bytes.iter().take(256).position(|&c| c == 0)?;
    Some(&take(bytes, n + 1)?[..n])
}

fn word(bytes: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take(bytes, 4)?.try_into().ok()?))
}

fn channels(mut bytes: &[u8]) -> Option<u64> {
    let mut count = 0;
    let mut widest = 0;
    while !name(&mut bytes)?.is_empty() {
        count += 1;
        let size = match word(&mut bytes)? {
            1 => 2, // HALF
            2 => 4, // FLOAT
            _ => return None,
        };
        widest = widest.max(size);
        take(&mut bytes, 4)?; // pLinear and padding
        if word(&mut bytes)? != 1 || word(&mut bytes)? != 1 {
            return None;
        }
    }
    // OIIO promotes mixed formats to a common type for read_image.
    (bytes.is_empty() && count > 0).then_some(count * widest)
}

fn pixels(mut bytes: &[u8]) -> Option<u64> {
    let mut coord = || Some(i64::from(word(&mut bytes)? as i32));
    let (x, y) = (coord()?, coord()?);
    let (w, h) = (coord()? - x + 1, coord()? - y + 1);
    let allowed = 1..=i64::from(i32::MAX);
    (bytes.is_empty() && allowed.contains(&w) && allowed.contains(&h)).then(|| (w * h) as u64)
}

pub(super) fn layout(mut bytes: &[u8]) -> Option<u64> {
    if word(&mut bytes)? != 0x01312f76 || word(&mut bytes)? & !0x600 != 2 {
        return None;
    }
    let (mut stride, mut data, mut display) = (None, None, None);
    loop {
        let key = name(&mut bytes)?;
        if key.is_empty() {
            display?;
            let size = u64::checked_mul(data?, stride?)?;
            return (isize::try_from(size).is_ok() && !bytes.is_empty()).then_some(size);
        }
        let ty = name(&mut bytes)?;
        let len = word(&mut bytes)? as usize;
        let value = take(&mut bytes, len)?;
        match (key, ty) {
            (b"channels", b"chlist") if stride.is_none() => stride = Some(channels(value)?),
            (b"dataWindow", b"box2i") if data.is_none() => data = Some(pixels(value)?),
            (b"displayWindow", b"box2i") if display.is_none() => display = Some(pixels(value)?),
            (b"channels" | b"dataWindow" | b"displayWindow", _) => return None,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn header(width: u32, height: u32, count: u8, format: u32) -> Vec<u8> {
        let mut h = vec![0x76, 0x2f, 0x31, 1, 2, 0, 0, 0];
        let mut c = Vec::new();
        for i in 0..count {
            c.extend([b'A' + i, 0]);
            for v in [format, 0, 1, 1] {
                c.extend(v.to_le_bytes());
            }
        }
        c.push(0);
        h.extend(b"channels\0chlist\0");
        h.extend((c.len() as u32).to_le_bytes());
        h.extend(c);
        for (name, w, y) in [("displayWindow", 64, 64), ("dataWindow", width, height)] {
            h.extend(name.as_bytes());
            h.extend(b"\0box2i\0");
            for v in [16, 0, 0, w - 1, y - 1] {
                h.extend(v.to_le_bytes());
            }
        }
        h.extend([0, 1]);
        h
    }
    #[test]
    fn bounds_use_storage_not_the_display_crop() {
        assert_eq!(layout(&header(16384, 8192, 4, 2)), Some(2 << 30));
        assert_eq!(
            layout(&header(i32::MAX as u32, i32::MAX as u32, 4, 2)),
            None
        );
        assert_eq!(layout(&header(1, 1, 5, 1)), Some(10));
        assert_eq!(layout(&header(1, 1, 3, 0)), None);
        let single = header(32, 16, 1, 2);
        assert_eq!(layout(&single), Some(2048));
        for i in 0..single.len() {
            assert_eq!(layout(&single[..i]), None);
        }
    }
}
