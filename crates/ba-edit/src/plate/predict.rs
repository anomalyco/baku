//! ZIP16 predictor. The first byte in each channel follows the last
//! byte of the previous channel, including across the low/high seam.
use super::LINEAR;

fn pair(v: u8) -> [u8; 2] {
    LINEAR[v as usize].to_le_bytes()
}

pub(super) fn encode(width: usize, rgb: &[u8], out: &mut [u8]) {
    let (low, high) = out.split_at_mut(out.len() / 2);
    let mut prev = [128, pair(rgb[rgb.len() - 3])[0]];
    for ((src, lo), hi) in rgb
        .chunks_exact(3 * width)
        .zip(low.chunks_exact_mut(4 * width))
        .zip(high.chunks_exact_mut(4 * width))
    {
        let alpha = [0u8, 0x3c];
        for (c, plane) in [&mut *lo, &mut *hi].into_iter().enumerate() {
            plane[..width].fill(128);
            plane[0] = alpha[c].wrapping_sub(prev[c]).wrapping_add(128);
        }
        prev = alpha;
        for (c, (l, h)) in lo[width..]
            .chunks_exact_mut(width)
            .zip(hi[width..].chunks_exact_mut(width))
            .enumerate()
        {
            let channel = 2 - c;
            let done = vector(src, channel, l, h, prev);
            let lut = &*LINEAR;
            if done != 0 {
                prev = lut[src[3 * (done - 1) + channel] as usize].to_le_bytes();
            }
            for ((pixel, a), b) in src[3 * done..]
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&mut l[done..])
                .zip(&mut h[done..])
            {
                let next = lut[pixel[channel] as usize].to_le_bytes();
                *a = next[0].wrapping_sub(prev[0]).wrapping_add(128);
                *b = next[1].wrapping_sub(prev[1]).wrapping_add(128);
                prev = next;
            }
        }
    }
}

fn vector(src: &[u8], channel: usize, l: &mut [u8], h: &mut [u8], prev: [u8; 2]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: runtime dispatch; the caller supplies exactly three
        // source bytes per destination byte, and channel in 0..3.
        if std::is_x86_feature_detected!("avx512vbmi") && std::is_x86_feature_detected!("avx512bw")
        {
            return unsafe { x86::vbmi(src, channel, l, h, prev) };
        }
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { x86::avx2(src, channel, l, h, prev) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on supported Apple Silicon targets.
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon(src, channel, l, h, prev) };
        }
    }
    0
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static TABLE: std::sync::LazyLock<[[u8; 256]; 2]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|c| std::array::from_fn(|i| LINEAR[i].to_le_bytes()[c]))
});

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512vbmi,avx512bw")]
    pub(super) unsafe fn vbmi(
        src: &[u8],
        channel: usize,
        l: &mut [u8],
        h: &mut [u8],
        prev: [u8; 2],
    ) -> usize {
        let step: [u8; 64] = std::array::from_fn(|i| (3 * i) as u8);
        let left: [u8; 64] = std::array::from_fn(|i| (63 + i) as u8);
        // SAFETY: all loads and stores are unaligned. There are 192
        // readable source bytes and 64 writable bytes per iteration.
        unsafe {
            let pick = _mm512_add_epi8(
                _mm512_loadu_si512(step.as_ptr().cast()),
                _mm512_set1_epi8(channel as i8),
            );
            let left = _mm512_loadu_si512(left.as_ptr().cast());
            let lut = TABLE.each_ref().map(|t| {
                std::array::from_fn::<_, 4, _>(|i| {
                    _mm512_loadu_si512(t.as_ptr().add(i * 64).cast())
                })
            });
            let mut prior = prev.map(|x| _mm512_set1_epi8(x as i8));
            let dst = [l.as_mut_ptr(), h.as_mut_ptr()];
            for (i, chunk) in src.as_chunks::<192>().0.iter().enumerate() {
                let p = chunk.as_ptr();
                let a = _mm512_loadu_si512(p.cast());
                let b = _mm512_loadu_si512(p.add(64).cast());
                let c = _mm512_loadu_si512(p.add(128).cast());
                let idx = _mm512_mask_permutexvar_epi8(
                    _mm512_permutex2var_epi8(a, pick, b),
                    _mm512_movepi8_mask(pick),
                    pick,
                    c,
                );
                for j in 0..2 {
                    let [a, b, c, d] = lut[j];
                    let v = _mm512_mask_blend_epi8(
                        _mm512_movepi8_mask(idx),
                        _mm512_permutex2var_epi8(a, idx, b),
                        _mm512_permutex2var_epi8(c, idx, d),
                    );
                    let d = _mm512_sub_epi8(v, _mm512_permutex2var_epi8(prior[j], left, v));
                    _mm512_storeu_si512(
                        dst[j].add(i * 64).cast(),
                        _mm512_xor_si512(d, _mm512_set1_epi8(-128)),
                    );
                    prior[j] = v;
                }
            }
        }
        l.len() / 64 * 64
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(
        src: &[u8],
        channel: usize,
        l: &mut [u8],
        h: &mut [u8],
        prev: [u8; 2],
    ) -> usize {
        static WORDS: std::sync::LazyLock<[i32; 256]> =
            std::sync::LazyLock::new(|| LINEAR.map(i32::from));
        let table = WORDS.as_ptr();
        let mut prior = _mm256_set1_epi32(u16::from_le_bytes(prev) as i32);
        let mut x = 0;
        // SAFETY: leave at least one pixel after each group, so even
        // the final four-byte gather at blue fits. The second gather
        // indexes 256 words using zero-extended bytes.
        unsafe {
            while x + 8 < l.len() {
                let pixels = _mm256_i32gather_epi32::<1>(
                    src.as_ptr().add(3 * x + channel).cast(),
                    _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21),
                );
                let v = _mm256_i32gather_epi32::<4>(
                    table,
                    _mm256_and_si256(pixels, _mm256_set1_epi32(255)),
                );
                let left = _mm256_alignr_epi8::<12>(v, _mm256_permute2x128_si256::<0x21>(prior, v));
                let d = _mm256_xor_si256(_mm256_sub_epi8(v, left), _mm256_set1_epi8(-128));
                let packed = _mm256_shuffle_epi8(
                    d,
                    _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        0, 4, 8, 12, 1, 5, 9, 13, -1, -1, -1, -1, -1, -1, -1, -1,
                    )),
                );
                let interleaved = _mm_unpacklo_epi32(
                    _mm256_castsi256_si128(packed),
                    _mm256_extracti128_si256::<1>(packed),
                );
                _mm_storel_epi64(l.as_mut_ptr().add(x).cast(), interleaved);
                _mm_storel_epi64(
                    h.as_mut_ptr().add(x).cast(),
                    _mm_srli_si128::<8>(interleaved),
                );
                prior = v;
                x += 8;
            }
        }
        x
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(src: &[u8], channel: usize, l: &mut [u8], h: &mut [u8], prev: [u8; 2]) -> usize {
    use std::arch::aarch64::*;
    // SAFETY: every lookup table has four groups of 64 bytes. Each
    // complete 48-byte RGB group produces 16 bytes in each plane.
    unsafe {
        let lut = TABLE
            .each_ref()
            .map(|t| std::array::from_fn::<_, 4, _>(|i| vld1q_u8_x4(t.as_ptr().add(64 * i))));
        let mut prior = prev.map(|x| vdupq_n_u8(x));
        let dst = [l.as_mut_ptr(), h.as_mut_ptr()];
        for (i, chunk) in src.as_chunks::<48>().0.iter().enumerate() {
            let rgb = vld3q_u8(chunk.as_ptr());
            let idx = [rgb.0, rgb.1, rgb.2][channel];
            for j in 0..2 {
                let [a, b, c, d] = lut[j];
                let mut v = vqtbl4q_u8(a, idx);
                v = vqtbx4q_u8(v, b, vsubq_u8(idx, vdupq_n_u8(64)));
                v = vqtbx4q_u8(v, c, vsubq_u8(idx, vdupq_n_u8(128)));
                v = vqtbx4q_u8(v, d, vsubq_u8(idx, vdupq_n_u8(192)));
                let delta = vsubq_u8(v, vextq_u8::<15>(prior[j], v));
                vst1q_u8(dst[j].add(i * 16), veorq_u8(delta, vdupq_n_u8(128)));
                prior[j] = v;
            }
        }
    }
    l.len() / 16 * 16
}

#[test]
#[cfg(target_arch = "x86_64")]
fn avx2_matches_channel_differences_even_on_vbmi_hosts() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let src: Vec<u8> = (0..3 * 257).map(|i| (i * 67) as u8).collect();
    for c in 0..3 {
        let (mut lo, mut hi) = ([0; 257], [0; 257]);
        let mut prev = [201, 55];
        // SAFETY: AVX2 checked above; exactly 257 packed RGB pixels.
        let count = unsafe { x86::avx2(&src, c, &mut lo, &mut hi, prev) };
        assert_eq!(count, 256);
        for x in 0..count {
            let next = pair(src[3 * x + c]);
            for (i, code) in [lo[x], hi[x]].into_iter().enumerate() {
                assert_eq!(code, next[i].wrapping_sub(prev[i]).wrapping_add(128));
            }
            prev = next;
        }
    }
}
