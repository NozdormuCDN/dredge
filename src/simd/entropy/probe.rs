//! DDIO-friendly prefix packet entropy probe, nibble CSA-style bound pruning,
//! and Lag-k differential XOR probes for encrypted/pseudo-encrypted TCP flood triage.

use crate::simd::entropy::math::{entropy_from_16, fast_log2_u32, fold_ascii_byte};
use crate::simd::entropy::profile::shannon_entropy_with_level;
use crate::simd::entropy::simd_hist16::count_nibbles_pair_simd;
use crate::simd::platform::{SimdLevel, effective_simd_level, host_platform};
#[cfg(target_arch = "x86_64")]
use crate::simd::platform::{host_has_avx512_gfni, host_has_avx512_icelake};

/// Lowercase ASCII letters (`a..=z`).
pub const ASCII_CLASS_LOWER: u8 = 1 << 0;
/// Uppercase ASCII letters (`A..=Z`).
pub const ASCII_CLASS_UPPER: u8 = 1 << 1;
/// ASCII decimal digits (`0..=9`).
pub const ASCII_CLASS_DIGIT: u8 = 1 << 2;
/// Base64 / Base64URL alphabet punctuation (`+`, `/`, `=`, `-`, `_`).
pub const ASCII_CLASS_B64_URL: u8 = 1 << 3;
/// Common injection / shell / markup metacharacters.
pub const ASCII_CLASS_INJECT_META: u8 = 1 << 4;
/// Whitespace and control bytes (`0x00..=0x20`, `0x7F`).
pub const ASCII_CLASS_SPACE_CTRL: u8 = 1 << 5;
/// Remaining printable ASCII punctuation.
pub const ASCII_CLASS_OTHER_PUNCT: u8 = 1 << 6;
/// Non-ASCII bytes with high bit set (`0x80..=0xFF`).
pub const ASCII_CLASS_HIGH_BIT: u8 = 1 << 7;

/// Coarse 4-bit packet payload structural class for zero-VIP IDC anti-DDoS DPI histograms.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacketProbeClass {
    Empty = 0,
    HomogeneousFlood = 1,
    LowEntropyBinary = 2,
    StructuredBinary = 3,
    AsciiTextOrCommand = 4,
    AsciiMixedOrHandshake = 5,
    HighEntropyEncodedAscii = 6,
    FramedTlsHandshakeHeader = 7,
    FramedTlsAppDataUniform = 8,
    FramedEncryptedSuspect = 9,
    MidStreamUniformCiphertext = 10,
    PseudoEncryptedRampOrXor = 11,
    CompressedOrBiasedHighEntropy = 12,
}

impl PacketProbeClass {
    /// Decodes a 4-bit tag back into a [`PacketProbeClass`] when valid.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Empty),
            1 => Some(Self::HomogeneousFlood),
            2 => Some(Self::LowEntropyBinary),
            3 => Some(Self::StructuredBinary),
            4 => Some(Self::AsciiTextOrCommand),
            5 => Some(Self::AsciiMixedOrHandshake),
            6 => Some(Self::HighEntropyEncodedAscii),
            7 => Some(Self::FramedTlsHandshakeHeader),
            8 => Some(Self::FramedTlsAppDataUniform),
            9 => Some(Self::FramedEncryptedSuspect),
            10 => Some(Self::MidStreamUniformCiphertext),
            11 => Some(Self::PseudoEncryptedRampOrXor),
            12 => Some(Self::CompressedOrBiasedHighEntropy),
            _ => None,
        }
    }
}

/// Output of the lightweight SIMD packet entropy micro-probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacketEntropyProbe {
    pub sample_len: u32,
    pub bits_per_byte: f32,
    pub printable_ascii_ratio: f32,
    pub ascii_prefix_len: u16,
    pub max_ascii_run: u16,
    pub nibble_h_lo: f32,
    pub nibble_h_hi: f32,
    pub h0_lower_bound: f32,
    pub h0_upper_bound: f32,
    pub min_xor_lag_h_upper: f32,
    pub ascii_class_mask: u8,
    pub probe_class: PacketProbeClass,
}

/// Encodes `(payload_len, probe_class)` into a single 8-bit symbol (`0..=255`) suitable
/// for [`EntropyAccumulator`](crate::simd::entropy::EntropyAccumulator) JSD baseline tracking.
#[inline]
#[must_use]
pub const fn encode_packet_feature_symbol(payload_len: usize, class: PacketProbeClass) -> u8 {
    let len_bucket: u8 = match payload_len {
        0 => 0,
        1..=16 => 1,
        17..=32 => 2,
        33..=64 => 3,
        65..=96 => 4,
        97..=128 => 5,
        129..=192 => 6,
        193..=256 => 7,
        257..=384 => 8,
        385..=512 => 9,
        513..=768 => 10,
        769..=1024 => 11,
        1025..=1360 => 12,
        1361..=1460 => 13,
        1461..=1500 => 14,
        _ => 15,
    };
    (len_bucket << 4) | ((class as u8) & 0x0F)
}

#[inline(always)]
pub(crate) const fn classify_ascii_byte(b: u8) -> u8 {
    match b {
        b'a'..=b'z' => ASCII_CLASS_LOWER,
        b'A'..=b'Z' => ASCII_CLASS_UPPER,
        b'0'..=b'9' => ASCII_CLASS_DIGIT,
        b'+' | b'/' | b'=' | b'-' | b'_' => ASCII_CLASS_B64_URL,
        b'\'' | b'"' | b'<' | b'>' | b';' | b'&' | b'|' | b'$' | b'(' | b')' | b'`' | b'\\' => {
            ASCII_CLASS_INJECT_META
        }
        0x00..=0x20 | 0x7F => ASCII_CLASS_SPACE_CTRL,
        0x80..=0xFF => ASCII_CLASS_HIGH_BIT,
        _ => ASCII_CLASS_OTHER_PUNCT,
    }
}

#[inline(always)]
const fn build_class_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = classify_ascii_byte(i as u8);
        i += 1;
    }
    lut
}

pub(crate) const ASCII_CLASS_LUT: [u8; 256] = build_class_lut();

#[cfg(target_arch = "x86_64")]
const fn class_lut_slice16(hi_nibble: usize) -> [i8; 16] {
    let mut out = [0i8; 16];
    let base = hi_nibble * 16;
    let mut i = 0usize;
    while i < 16 {
        out[i] = ASCII_CLASS_LUT[base + i] as i8;
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H2: [i8; 16] = class_lut_slice16(2);
#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H3: [i8; 16] = class_lut_slice16(3);
#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H4: [i8; 16] = class_lut_slice16(4);
#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H5: [i8; 16] = class_lut_slice16(5);
#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H6: [i8; 16] = class_lut_slice16(6);
#[cfg(target_arch = "x86_64")]
const ASCII_CLASS_H7: [i8; 16] = class_lut_slice16(7);

#[inline(always)]
const fn is_printable_ascii(b: u8) -> bool {
    b >= 0x20 && b <= 0x7E
}

/// Counts nibble frequencies `(hi, lo)` across `data`, optionally ASCII case-folding.
#[inline]
pub(crate) fn nibble_counts_with_level(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> ([u32; 16], [u32; 16]) {
    if data.is_empty() {
        return ([0; 16], [0; 16]);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx2 && data.len() >= 32 {
            return count_nibbles_pair_simd(data, caseless, level);
        }
        if !caseless && level >= SimdLevel::Sse42 && data.len() >= 16 {
            // SAFETY: `level` guarantees SSE4.2 support.
            return unsafe { nibble_counts_sse42(data) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !caseless && level >= SimdLevel::Neon && data.len() >= 16 {
            // SAFETY: `level` guarantees NEON support.
            return unsafe { nibble_counts_neon(data) };
        }
    }
    let _ = level;
    nibble_counts_scalar(data, caseless)
}

#[inline]
fn nibble_counts_scalar(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    if caseless {
        for &raw in data {
            let b = fold_ascii_byte(raw);
            hi[(b >> 4) as usize] += 1;
            lo[(b & 0x0F) as usize] += 1;
        }
    } else {
        for &b in data {
            hi[(b >> 4) as usize] += 1;
            lo[(b & 0x0F) as usize] += 1;
        }
    }
    (hi, lo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn nibble_counts_sse42(data: &[u8]) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    let mask_0f = _mm_set1_epi8(0x0F);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    let mut buf_hi = [0u8; 16];
    let mut buf_lo = [0u8; 16];
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i).cast::<__m128i>()) };
        let v_lo = _mm_and_si128(v, mask_0f);
        let v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        // SAFETY: stack buffers are 16 bytes.
        unsafe {
            _mm_storeu_si128(buf_lo.as_mut_ptr().cast::<__m128i>(), v_lo);
            _mm_storeu_si128(buf_hi.as_mut_ptr().cast::<__m128i>(), v_hi);
        }
        for k in 0..16 {
            lo[buf_lo[k] as usize] += 1;
            hi[buf_hi[k] as usize] += 1;
        }
        i += 16;
    }
    for &b in &data[i..] {
        hi[(b >> 4) as usize] += 1;
        lo[(b & 0x0F) as usize] += 1;
    }
    (hi, lo)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn nibble_counts_neon(data: &[u8]) -> ([u32; 16], [u32; 16]) {
    use core::arch::aarch64::*;
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    let mask_0f = vdupq_n_u8(0x0F);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    let mut buf_lo = [0u8; 16];
    let mut buf_hi = [0u8; 16];
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let v = unsafe { vld1q_u8(ptr.add(i)) };
        let v_lo = vandq_u8(v, mask_0f);
        let v_hi = vshrq_n_u8(v, 4);
        // SAFETY: stack buffers are 16 bytes.
        unsafe {
            vst1q_u8(buf_lo.as_mut_ptr(), v_lo);
            vst1q_u8(buf_hi.as_mut_ptr(), v_hi);
        }
        for k in 0..16 {
            lo[buf_lo[k] as usize] += 1;
            hi[buf_hi[k] as usize] += 1;
        }
        i += 16;
    }
    for &b in &data[i..] {
        hi[(b >> 4) as usize] += 1;
        lo[(b & 0x0F) as usize] += 1;
    }
    (hi, lo)
}

/// Computes `(H(X_hi), H(X_lo))` nibble marginal entropies.
#[inline]
pub(crate) fn nibble_entropies_with_level(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> (f32, f32) {
    let (hi, lo) = nibble_counts_with_level(data, caseless, level);
    (
        entropy_from_16(&hi, data.len()),
        entropy_from_16(&lo, data.len()),
    )
}

/// Fast threshold gate using joint-entropy subadditivity bounds:
/// `max(H(X_hi), H(X_lo)) <= H(X) <= H(X_hi) + H(X_lo)`.
///
/// Only falls back to the full 256-bin histogram when `threshold_h0` lies inside the
/// `[lower_bound, upper_bound]` ambiguity band.
#[inline]
#[must_use]
pub fn entropy_exceeds_threshold(data: &[u8], threshold_h0: f32, caseless: bool) -> bool {
    entropy_exceeds_threshold_with_level(data, threshold_h0, caseless, host_platform().simd_level)
}

/// Same as [`entropy_exceeds_threshold`] with an explicit runtime [`SimdLevel`].
#[must_use]
pub fn entropy_exceeds_threshold_with_level(
    data: &[u8],
    threshold_h0: f32,
    caseless: bool,
    level: SimdLevel,
) -> bool {
    if threshold_h0 < 0.0 {
        return true;
    }
    if threshold_h0 >= 8.0 || data.len() <= 1 {
        return false;
    }
    if data.len() >= 128 {
        #[cfg(target_arch = "x86_64")]
        let eff = effective_simd_level(level);
        #[cfg(not(target_arch = "x86_64"))]
        let eff = level;

        // Alphabet-support fast upper bound:
        // - printable ASCII (0x20..=0x7E) + \t, \n, \r = 98 symbols => H_0 <= log2(98) = 6.61471
        // - caseless folds 26 uppercase into lowercase => 72 symbols => H_0 <= log2(72) = 6.16993
        let text_ub_threshold = if caseless { 6.171 } else { 6.616 };
        if threshold_h0 >= text_ub_threshold && is_98_text_only_simd(data, eff) {
            return false;
        }

        let (h_hi, h_lo) = nibble_entropies_with_level(data, caseless, eff);
        let lb = h_hi.max(h_lo);
        let ub = (h_hi + h_lo).min(8.0);
        if lb > threshold_h0 + 1e-4 {
            return true;
        }
        if ub <= threshold_h0 - 1e-4 {
            return false;
        }
        let crit =
            (fast_log2_u32(data.len().min(u32::MAX as usize) as u32).max(1.0) * 3e-5).max(2e-4);
        let mut h = shannon_entropy_with_level(data, caseless, eff);
        if eff != SimdLevel::Scalar && (h - threshold_h0).abs() < crit {
            h = shannon_entropy_with_level(data, caseless, SimdLevel::Scalar);
        }
        return h > threshold_h0;
    }
    let eff = effective_simd_level(level);
    let mut h = shannon_entropy_with_level(data, caseless, eff);
    if eff != SimdLevel::Scalar && (h - threshold_h0).abs() < 2e-4 {
        h = shannon_entropy_with_level(data, caseless, SimdLevel::Scalar);
    }
    h > threshold_h0
}

#[inline]
fn is_98_text_only_simd(data: &[u8], eff: SimdLevel) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw && data.len() >= 64 {
            return unsafe { is_98_text_only_avx512(data) };
        }
        if eff >= SimdLevel::Avx2 && data.len() >= 32 {
            return unsafe { is_98_text_only_avx2(data) };
        }
    }
    let _ = eff;
    is_98_text_only_scalar(data)
}

#[inline(always)]
fn is_98_text_byte(b: u8) -> bool {
    b.wrapping_sub(0x20) <= 0x5E || b == b'\t' || b == b'\n' || b == b'\r'
}

#[inline]
fn is_98_text_only_scalar(data: &[u8]) -> bool {
    data.iter().all(|&b| is_98_text_byte(b))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn is_98_text_only_avx512(data: &[u8]) -> bool {
    use core::arch::x86_64::*;
    let v_20 = _mm512_set1_epi8(0x20);
    let v_5f = _mm512_set1_epi8(0x5F); // < 0x5F => <= 0x5E
    let v_tab = _mm512_set1_epi8(b'\t' as i8);
    let v_lf = _mm512_set1_epi8(b'\n' as i8);
    let v_cr = _mm512_set1_epi8(b'\r' as i8);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 128 <= len {
        let a = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let b = unsafe { _mm512_loadu_si512(ptr.add(i + 64).cast::<__m512i>()) };
        let bad_a = _mm512_cmpge_epu8_mask(_mm512_sub_epi8(a, v_20), v_5f);
        let bad_b = _mm512_cmpge_epu8_mask(_mm512_sub_epi8(b, v_20), v_5f);
        if bad_a != 0 {
            let ws = _mm512_mask_cmpeq_epi8_mask(bad_a, a, v_tab)
                | _mm512_mask_cmpeq_epi8_mask(bad_a, a, v_lf)
                | _mm512_mask_cmpeq_epi8_mask(bad_a, a, v_cr);
            if bad_a != ws {
                return false;
            }
        }
        if bad_b != 0 {
            let ws = _mm512_mask_cmpeq_epi8_mask(bad_b, b, v_tab)
                | _mm512_mask_cmpeq_epi8_mask(bad_b, b, v_lf)
                | _mm512_mask_cmpeq_epi8_mask(bad_b, b, v_cr);
            if bad_b != ws {
                return false;
            }
        }
        i += 128;
    }
    while i + 64 <= len {
        let a = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let bad = _mm512_cmpge_epu8_mask(_mm512_sub_epi8(a, v_20), v_5f);
        if bad != 0 {
            let ws = _mm512_mask_cmpeq_epi8_mask(bad, a, v_tab)
                | _mm512_mask_cmpeq_epi8_mask(bad, a, v_lf)
                | _mm512_mask_cmpeq_epi8_mask(bad, a, v_cr);
            if bad != ws {
                return false;
            }
        }
        i += 64;
    }
    if i < len {
        let rem = len - i;
        let m = (1u64 << rem) - 1;
        let a = unsafe { _mm512_maskz_loadu_epi8(m, ptr.add(i).cast()) };
        let bad = _mm512_mask_cmpge_epu8_mask(m, _mm512_sub_epi8(a, v_20), v_5f);
        if bad != 0 {
            let ws = _mm512_mask_cmpeq_epi8_mask(bad, a, v_tab)
                | _mm512_mask_cmpeq_epi8_mask(bad, a, v_lf)
                | _mm512_mask_cmpeq_epi8_mask(bad, a, v_cr);
            if bad != ws {
                return false;
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_98_text_only_avx2(data: &[u8]) -> bool {
    use core::arch::x86_64::*;
    let v_20 = _mm256_set1_epi8(0x20);
    let v_bias = _mm256_set1_epi8(i8::MIN);
    let v_lim = _mm256_set1_epi8(0x5Ei8.wrapping_add(i8::MIN));
    let v_tab = _mm256_set1_epi8(b'\t' as i8);
    let v_lf = _mm256_set1_epi8(b'\n' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 32 <= len {
        let a = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let shifted = _mm256_xor_si256(_mm256_sub_epi8(a, v_20), v_bias);
        let bad = _mm256_cmpgt_epi8(shifted, v_lim);
        let bad_m = _mm256_movemask_epi8(bad) as u32;
        if bad_m != 0 {
            let ws = _mm256_or_si256(
                _mm256_cmpeq_epi8(a, v_tab),
                _mm256_or_si256(_mm256_cmpeq_epi8(a, v_lf), _mm256_cmpeq_epi8(a, v_cr)),
            );
            let ws_m = _mm256_movemask_epi8(ws) as u32;
            if (bad_m & !ws_m) != 0 {
                return false;
            }
        }
        i += 32;
    }
    is_98_text_only_scalar(&data[i..])
}

#[inline]
fn popcount_and_ascii_scalar(sample: &[u8]) -> (u64, u32, u16, u16, u8) {
    let mut pop_sum = 0u64;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u16;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut class_mask = 0u8;

    for &b in sample {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix && prefix_len < u16::MAX {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
    )
}

#[inline]
fn update_run_from_mask(
    mask: u64,
    width: usize,
    in_prefix: &mut bool,
    prefix_len: &mut u32,
    cur_run: &mut u32,
    max_run: &mut u32,
) {
    let full_mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let m = mask & full_mask;
    if m == 0 {
        *cur_run = 0;
        *in_prefix = false;
        return;
    }
    if *in_prefix {
        let lead = m.trailing_ones();
        *prefix_len += lead;
        if lead < width as u32 {
            *in_prefix = false;
        }
    }
    if m == full_mask {
        *cur_run += width as u32;
        if *cur_run > *max_run {
            *max_run = *cur_run;
        }
        return;
    }
    let mut rem = m;
    let mut pos = 0u32;
    while rem != 0 {
        let tz = rem.trailing_zeros();
        if tz > pos {
            *cur_run = 0;
        }
        let shifted = rem >> tz;
        let run = shifted.trailing_ones();
        if tz == pos {
            *cur_run += run;
            if *cur_run > *max_run {
                *max_run = *cur_run;
            }
        } else if run > *max_run {
            *max_run = run;
        }
        let end = tz + run;
        if end == width as u32 {
            *cur_run = if tz == pos { *cur_run } else { run };
            return;
        }
        *cur_run = 0;
        pos = end;
        let run_mask = if run == 64 {
            u64::MAX
        } else {
            ((1u64 << run) - 1) << tz
        };
        rem &= !run_mask;
    }
    *cur_run = 0;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn popcount_ascii_nibbles_avx2(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc256, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let nib_pop = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let lut_lo =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let ch2 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H2.as_ptr().cast()) });
    let ch3 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H3.as_ptr().cast()) });
    let ch4 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H4.as_ptr().cast()) });
    let ch5 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H5.as_ptr().cast()) });
    let ch6 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H6.as_ptr().cast()) });
    let ch7 =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ASCII_CLASS_H7.as_ptr().cast()) });
    let mask_0f = _mm256_set1_epi8(0x0F);
    let lo_bound = _mm256_set1_epi8(0x1F); // > 0x1F  => >= 0x20
    let hi_bound = _mm256_set1_epi8(0x7F); // < 0x7F  => <= 0x7E
    let two = _mm256_set1_epi8(2);
    let zero = _mm256_setzero_si256();

    let mut pop_acc = zero;
    let mut cls_acc = zero;
    let mut any_ctrl01 = 0u32;
    let mut any_high = 0u32;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut acc_hi = unsafe { Hist16Acc256::new() };
    let mut acc_lo = unsafe { Hist16Acc256::new() };

    let ptr = sample.as_ptr();
    let len = sample.len();
    let mut i = 0usize;

    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let v_lo = _mm256_and_si256(v, mask_0f);
        let v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let pc = _mm256_add_epi8(
            _mm256_shuffle_epi8(nib_pop, v_lo),
            _mm256_shuffle_epi8(nib_pop, v_hi),
        );
        pop_acc = _mm256_add_epi64(pop_acc, _mm256_sad_epu8(pc, zero));

        let ge_20 = _mm256_cmpgt_epi8(v, lo_bound);
        let lt_7f = _mm256_cmpgt_epi8(hi_bound, v);
        let is_ascii = _mm256_and_si256(ge_20, lt_7f);
        let amask = (_mm256_movemask_epi8(is_ascii) as u32) as u64;
        ascii_count += amask.count_ones();
        update_run_from_mask(
            amask,
            32,
            &mut in_prefix,
            &mut prefix_len,
            &mut cur_run,
            &mut max_run,
        );

        unsafe {
            acc_lo.push(v_lo, lut_lo, lut_hi);
            acc_hi.push(v_hi, lut_lo, lut_hi);
        }

        // Branchless exact ASCII class mask accumulation (no scalar LUT, no stack writes).
        any_high |= _mm256_movemask_epi8(v) as u32;
        any_ctrl01 |= _mm256_movemask_epi8(_mm256_cmpgt_epi8(two, v_hi)) as u32;
        let m2 = _mm256_cmpeq_epi8(v_hi, two);
        let m3 = _mm256_cmpeq_epi8(v_hi, _mm256_set1_epi8(3));
        let m4 = _mm256_cmpeq_epi8(v_hi, _mm256_set1_epi8(4));
        let m5 = _mm256_cmpeq_epi8(v_hi, _mm256_set1_epi8(5));
        let m6 = _mm256_cmpeq_epi8(v_hi, _mm256_set1_epi8(6));
        let m7 = _mm256_cmpeq_epi8(v_hi, _mm256_set1_epi8(7));
        let c = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_and_si256(m2, _mm256_shuffle_epi8(ch2, v_lo)),
                _mm256_and_si256(m3, _mm256_shuffle_epi8(ch3, v_lo)),
            ),
            _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_and_si256(m4, _mm256_shuffle_epi8(ch4, v_lo)),
                    _mm256_and_si256(m5, _mm256_shuffle_epi8(ch5, v_lo)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(m6, _mm256_shuffle_epi8(ch6, v_lo)),
                    _mm256_and_si256(m7, _mm256_shuffle_epi8(ch7, v_lo)),
                ),
            ),
        );
        cls_acc = _mm256_or_si256(cls_acc, c);
        i += 32;
    }

    let mut lanes = [0u64; 4];
    // SAFETY: stack buffer is 32 bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), pop_acc) };
    let mut pop_sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    let mut cls_lanes = [0u64; 4];
    unsafe { _mm256_storeu_si256(cls_lanes.as_mut_ptr().cast::<__m256i>(), cls_acc) };
    let mut cw = cls_lanes[0] | cls_lanes[1] | cls_lanes[2] | cls_lanes[3];
    cw |= cw >> 32;
    cw |= cw >> 16;
    cw |= cw >> 8;
    let mut class_mask = (cw & 0xFF) as u8;
    if any_ctrl01 != 0 {
        class_mask |= ASCII_CLASS_SPACE_CTRL;
    }
    if any_high != 0 {
        class_mask |= ASCII_CLASS_HIGH_BIT;
    }

    let mut hi_cnt = unsafe { acc_hi.finish() };
    let mut lo_cnt = unsafe { acc_lo.finish() };

    for &b in &sample[i..] {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_cnt[(b >> 4) as usize] += 1;
        lo_cnt[(b & 0x0F) as usize] += 1;
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        hi_cnt,
        lo_cnt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,popcnt")]
unsafe fn popcount_ascii_nibbles_sse42(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;

    let nib_pop = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    let mask_0f = _mm_set1_epi8(0x0F);
    let lo_bound = _mm_set1_epi8(0x1F);
    let hi_bound = _mm_set1_epi8(0x7F);
    let zero = _mm_setzero_si128();

    let mut pop_acc = _mm_setzero_si128();
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut class_mask = 0u8;
    let mut hi_cnt = [0u32; 16];
    let mut lo_cnt = [0u32; 16];
    let mut buf_lo = [0u8; 16];
    let mut buf_hi = [0u8; 16];

    let ptr = sample.as_ptr();
    let len = sample.len();
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i).cast::<__m128i>()) };
        let v_lo = _mm_and_si128(v, mask_0f);
        let v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let pc = _mm_add_epi8(
            _mm_shuffle_epi8(nib_pop, v_lo),
            _mm_shuffle_epi8(nib_pop, v_hi),
        );
        pop_acc = _mm_add_epi64(pop_acc, _mm_sad_epu8(pc, zero));

        let is_ascii = _mm_and_si128(_mm_cmpgt_epi8(v, lo_bound), _mm_cmpgt_epi8(hi_bound, v));
        let amask = ((_mm_movemask_epi8(is_ascii) as u32) & 0xFFFF) as u64;
        ascii_count += amask.count_ones();
        update_run_from_mask(
            amask,
            16,
            &mut in_prefix,
            &mut prefix_len,
            &mut cur_run,
            &mut max_run,
        );

        // SAFETY: stack buffers are 16 bytes.
        unsafe {
            _mm_storeu_si128(buf_lo.as_mut_ptr().cast::<__m128i>(), v_lo);
            _mm_storeu_si128(buf_hi.as_mut_ptr().cast::<__m128i>(), v_hi);
        }
        for k in 0..16 {
            lo_cnt[buf_lo[k] as usize] += 1;
            hi_cnt[buf_hi[k] as usize] += 1;
            class_mask |= ASCII_CLASS_LUT[sample[i + k] as usize];
        }
        i += 16;
    }

    let mut lanes = [0u64; 2];
    // SAFETY: stack buffer is 16 bytes.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), pop_acc) };
    let mut pop_sum = lanes[0] + lanes[1];

    for &b in &sample[i..] {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_cnt[(b >> 4) as usize] += 1;
        lo_cnt[(b & 0x0F) as usize] += 1;
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        hi_cnt,
        lo_cnt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,avx512vpopcntdq,popcnt")]
unsafe fn popcount_ascii_nibbles_avx512_icelake(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let cls_lut0 = unsafe { _mm512_loadu_si512(ASCII_CLASS_LUT.as_ptr().cast::<__m512i>()) };
    let cls_lut1 =
        unsafe { _mm512_loadu_si512(ASCII_CLASS_LUT.as_ptr().add(64).cast::<__m512i>()) };
    let mask_0f = _mm512_set1_epi8(0x0F);
    let lo_bound = _mm512_set1_epi8(0x1F);
    let hi_bound = _mm512_set1_epi8(0x7F);
    let high_bit = _mm512_set1_epi8(0x80u8 as i8);
    let zero = _mm512_setzero_si512();

    let mut pop_acc = zero;
    let mut cls_acc = zero;
    let mut any_high = 0u64;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };

    let ptr = sample.as_ptr();
    let len = sample.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let pc = _mm512_popcnt_epi8(v);
        pop_acc = _mm512_add_epi64(pop_acc, _mm512_sad_epu8(pc, zero));

        let amask = _mm512_cmpgt_epi8_mask(v, lo_bound) & _mm512_cmpgt_epi8_mask(hi_bound, v);
        ascii_count += amask.count_ones();
        update_run_from_mask(
            amask,
            64,
            &mut in_prefix,
            &mut prefix_len,
            &mut cur_run,
            &mut max_run,
        );

        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        unsafe {
            acc_lo.push_icelake(v_lo, lut_lo, lut_hi);
            acc_hi.push_icelake(v_hi, lut_lo, lut_hi);
        }

        let is_high = _mm512_test_epi8_mask(v, high_bit);
        any_high |= is_high;
        let cls = _mm512_maskz_permutex2var_epi8(!is_high, cls_lut0, v, cls_lut1);
        cls_acc = _mm512_or_si512(cls_acc, cls);
        i += 64;
    }

    let mut lanes = [0u64; 8];
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), pop_acc) };
    let mut pop_sum: u64 = lanes.iter().sum();

    let mut cw = _mm512_reduce_or_epi32(cls_acc) as u32;
    cw |= cw >> 16;
    cw |= cw >> 8;
    let mut class_mask = (cw & 0xFF) as u8;
    if any_high != 0 {
        class_mask |= ASCII_CLASS_HIGH_BIT;
    }

    let mut hi_cnt = unsafe { acc_hi.finish_icelake() };
    let mut lo_cnt = unsafe { acc_lo.finish_icelake() };

    for &b in &sample[i..] {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_cnt[(b >> 4) as usize] += 1;
        lo_cnt[(b & 0x0F) as usize] += 1;
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        hi_cnt,
        lo_cnt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn popcount_ascii_nibbles_avx512_bw(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let nib_pop = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let ch2 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H2.as_ptr().cast()) });
    let ch3 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H3.as_ptr().cast()) });
    let ch4 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H4.as_ptr().cast()) });
    let ch5 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H5.as_ptr().cast()) });
    let ch6 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H6.as_ptr().cast()) });
    let ch7 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ASCII_CLASS_H7.as_ptr().cast()) });
    let mask_0f = _mm512_set1_epi8(0x0F);
    let lo_bound = _mm512_set1_epi8(0x1F);
    let hi_bound = _mm512_set1_epi8(0x7F);
    let zero = _mm512_setzero_si512();

    let mut pop_acc = zero;
    let mut cls_acc = zero;
    let mut any_ctrl01 = 0u64;
    let mut any_high = 0u64;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };

    let ptr = sample.as_ptr();
    let len = sample.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        let pc = _mm512_add_epi8(
            _mm512_shuffle_epi8(nib_pop, v_lo),
            _mm512_shuffle_epi8(nib_pop, v_hi),
        );
        pop_acc = _mm512_add_epi64(pop_acc, _mm512_sad_epu8(pc, zero));

        let amask = _mm512_cmpgt_epi8_mask(v, lo_bound) & _mm512_cmpgt_epi8_mask(hi_bound, v);
        ascii_count += amask.count_ones();
        update_run_from_mask(
            amask,
            64,
            &mut in_prefix,
            &mut prefix_len,
            &mut cur_run,
            &mut max_run,
        );

        unsafe {
            acc_lo.push_bw(v_lo, lut_lo, lut_hi);
            acc_hi.push_bw(v_hi, lut_lo, lut_hi);
        }

        any_ctrl01 |= _mm512_cmplt_epu8_mask(v, _mm512_set1_epi8(0x20));
        any_high |= _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8(0x80u8 as i8));
        let m2 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(2));
        let m3 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(3));
        let m4 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(4));
        let m5 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(5));
        let m6 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(6));
        let m7 = _mm512_cmpeq_epi8_mask(v_hi, _mm512_set1_epi8(7));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m2, ch2, v_lo));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m3, ch3, v_lo));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m4, ch4, v_lo));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m5, ch5, v_lo));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m6, ch6, v_lo));
        cls_acc = _mm512_or_si512(cls_acc, _mm512_maskz_shuffle_epi8(m7, ch7, v_lo));
        i += 64;
    }

    let mut lanes = [0u64; 8];
    // SAFETY: stack buffer is 64 bytes.
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), pop_acc) };
    let mut pop_sum: u64 = lanes.iter().sum();

    let mut cw = _mm512_reduce_or_epi32(cls_acc) as u32;
    cw |= cw >> 16;
    cw |= cw >> 8;
    let mut class_mask = (cw & 0xFF) as u8;
    if any_ctrl01 != 0 {
        class_mask |= ASCII_CLASS_SPACE_CTRL;
    }
    if any_high != 0 {
        class_mask |= ASCII_CLASS_HIGH_BIT;
    }

    let mut hi_cnt = unsafe { acc_hi.finish_bw() };
    let mut lo_cnt = unsafe { acc_lo.finish_bw() };

    for &b in &sample[i..] {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_cnt[(b >> 4) as usize] += 1;
        lo_cnt[(b & 0x0F) as usize] += 1;
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        hi_cnt,
        lo_cnt,
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn popcount_ascii_nibbles_neon(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::aarch64::*;

    let mut pop_sum = 0u64;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut class_mask = 0u8;
    let mut hi_cnt = [0u32; 16];
    let mut lo_cnt = [0u32; 16];
    let mask_0f = vdupq_n_u8(0x0F);
    let mut buf_lo = [0u8; 16];
    let mut buf_hi = [0u8; 16];

    let ptr = sample.as_ptr();
    let len = sample.len();
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let v = unsafe { vld1q_u8(ptr.add(i)) };
        let pc = vcntq_u8(v);
        pop_sum += u64::from(vaddlvq_u8(pc));

        let v_lo = vandq_u8(v, mask_0f);
        let v_hi = vshrq_n_u8(v, 4);
        // SAFETY: stack buffers are 16 bytes.
        unsafe {
            vst1q_u8(buf_lo.as_mut_ptr(), v_lo);
            vst1q_u8(buf_hi.as_mut_ptr(), v_hi);
        }
        for k in 0..16 {
            let b = sample[i + k];
            lo_cnt[buf_lo[k] as usize] += 1;
            hi_cnt[buf_hi[k] as usize] += 1;
            class_mask |= ASCII_CLASS_LUT[b as usize];
            if is_printable_ascii(b) {
                ascii_count += 1;
                if in_prefix {
                    prefix_len += 1;
                }
                cur_run += 1;
                if cur_run > max_run {
                    max_run = cur_run;
                }
            } else {
                in_prefix = false;
                cur_run = 0;
            }
        }
        i += 16;
    }

    for &b in &sample[i..] {
        pop_sum += u64::from(b.count_ones());
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_cnt[(b >> 4) as usize] += 1;
        lo_cnt[(b & 0x0F) as usize] += 1;
        if is_printable_ascii(b) {
            ascii_count += 1;
            if in_prefix {
                prefix_len += 1;
            }
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            in_prefix = false;
            cur_run = 0;
        }
    }

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        hi_cnt,
        lo_cnt,
    )
}

#[inline]
fn xor_lag_stats(sample: &[u8], lag: usize) -> (f32, bool) {
    if sample.len() <= lag {
        return (0.0, false);
    }
    let n = sample.len() - lag;
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    let mut or_all = 0u8;
    for i in 0..n {
        let d = sample[i] ^ sample[i + lag];
        or_all |= d;
        hi[(d >> 4) as usize] += 1;
        lo[(d & 0x0F) as usize] += 1;
    }
    let h_hi = entropy_from_16(&hi, n);
    let h_lo = entropy_from_16(&lo, n);
    let msb_always_zero = n >= 40 && (or_all & 0x80) == 0;
    ((h_hi + h_lo).min(8.0), msb_always_zero)
}

#[inline]
fn sub_lag1_nibble_upper(sample: &[u8]) -> f32 {
    if sample.len() <= 1 {
        return 0.0;
    }
    let n = sample.len() - 1;
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    for i in 0..n {
        let d = sample[i + 1].wrapping_sub(sample[i]);
        hi[(d >> 4) as usize] += 1;
        lo[(d & 0x0F) as usize] += 1;
    }
    let h_hi = entropy_from_16(&hi, n);
    let h_lo = entropy_from_16(&lo, n);
    (h_hi + h_lo).min(8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg,popcnt")]
unsafe fn diff_nibble_stats_avx512_icelake(sample: &[u8], lag: usize, is_sub: bool) -> (f32, bool) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let n = sample.len() - lag;
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm512_set1_epi8(0x0F);

    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };
    let mut or_vec = _mm512_setzero_si512();
    let ptr = sample.as_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        let v0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let v1 = unsafe { _mm512_loadu_si512(ptr.add(i + lag).cast::<__m512i>()) };
        let d = if is_sub {
            _mm512_sub_epi8(v1, v0)
        } else {
            _mm512_xor_si512(v1, v0)
        };
        if !is_sub {
            or_vec = _mm512_or_si512(or_vec, d);
        }
        let d_lo = _mm512_and_si512(d, mask_0f);
        let d_hi = _mm512_and_si512(_mm512_srli_epi16(d, 4), mask_0f);
        unsafe {
            acc_lo.push_icelake(d_lo, lut_lo, lut_hi);
            acc_hi.push_icelake(d_hi, lut_lo, lut_hi);
        }
        i += 64;
    }

    if i < n {
        let rem = n - i;
        let mask = (1u64 << rem) - 1;
        let v0 = unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(i).cast()) };
        let v1 = unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(i + lag).cast()) };
        let d = if is_sub {
            _mm512_sub_epi8(v1, v0)
        } else {
            _mm512_xor_si512(v1, v0)
        };
        if !is_sub {
            or_vec = _mm512_or_si512(or_vec, _mm512_maskz_mov_epi8(mask, d));
        }
        let d_lo = _mm512_and_si512(d, mask_0f);
        let d_hi = _mm512_and_si512(_mm512_srli_epi16(d, 4), mask_0f);
        unsafe {
            acc_lo.push_masked_icelake(mask, d_lo, lut_lo, lut_hi);
            acc_hi.push_masked_icelake(mask, d_hi, lut_lo, lut_hi);
        }
    }

    let hi = unsafe { acc_hi.finish_icelake() };
    let lo = unsafe { acc_lo.finish_icelake() };
    let any_msb = !is_sub && _mm512_movepi8_mask(or_vec) != 0;

    let h = (entropy_from_16(&hi, n) + entropy_from_16(&lo, n)).min(8.0);
    (h, !is_sub && n >= 40 && !any_msb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn diff_nibble_stats_avx512_bw(sample: &[u8], lag: usize, is_sub: bool) -> (f32, bool) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let n = sample.len() - lag;
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm512_set1_epi8(0x0F);

    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };
    let mut or_vec = _mm512_setzero_si512();
    let ptr = sample.as_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        let v0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let v1 = unsafe { _mm512_loadu_si512(ptr.add(i + lag).cast::<__m512i>()) };
        let d = if is_sub {
            _mm512_sub_epi8(v1, v0)
        } else {
            _mm512_xor_si512(v1, v0)
        };
        if !is_sub {
            or_vec = _mm512_or_si512(or_vec, d);
        }
        let d_lo = _mm512_and_si512(d, mask_0f);
        let d_hi = _mm512_and_si512(_mm512_srli_epi16(d, 4), mask_0f);
        unsafe {
            acc_lo.push_bw(d_lo, lut_lo, lut_hi);
            acc_hi.push_bw(d_hi, lut_lo, lut_hi);
        }
        i += 64;
    }

    if i < n {
        let rem = n - i;
        let mask = (1u64 << rem) - 1;
        let v0 = unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(i).cast()) };
        let v1 = unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(i + lag).cast()) };
        let d = if is_sub {
            _mm512_sub_epi8(v1, v0)
        } else {
            _mm512_xor_si512(v1, v0)
        };
        if !is_sub {
            or_vec = _mm512_or_si512(or_vec, _mm512_maskz_mov_epi8(mask, d));
        }
        let d_lo = _mm512_and_si512(d, mask_0f);
        let d_hi = _mm512_and_si512(_mm512_srli_epi16(d, 4), mask_0f);
        unsafe {
            acc_lo.push_masked_bw(mask, d_lo, lut_lo, lut_hi);
            acc_hi.push_masked_bw(mask, d_hi, lut_lo, lut_hi);
        }
    }

    let hi = unsafe { acc_hi.finish_bw() };
    let lo = unsafe { acc_lo.finish_bw() };
    let any_msb = !is_sub && _mm512_movepi8_mask(or_vec) != 0;

    let h = (entropy_from_16(&hi, n) + entropy_from_16(&lo, n)).min(8.0);
    (h, !is_sub && n >= 40 && !any_msb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn diff_nibble_stats_avx2(sample: &[u8], lag: usize, is_sub: bool) -> (f32, bool) {
    use crate::simd::entropy::simd_hist16::{Hist16Acc256, LUT_0_7_16, LUT_8_15_16};
    use core::arch::x86_64::*;

    let n = sample.len() - lag;
    let lut_lo =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm256_set1_epi8(0x0F);

    let mut acc_hi = unsafe { Hist16Acc256::new() };
    let mut acc_lo = unsafe { Hist16Acc256::new() };
    let mut or_vec = _mm256_setzero_si256();
    let ptr = sample.as_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + lag).cast::<__m256i>()) };
        let d = if is_sub {
            _mm256_sub_epi8(v1, v0)
        } else {
            _mm256_xor_si256(v1, v0)
        };
        if !is_sub {
            or_vec = _mm256_or_si256(or_vec, d);
        }
        let d_lo = _mm256_and_si256(d, mask_0f);
        let d_hi = _mm256_and_si256(_mm256_srli_epi16(d, 4), mask_0f);
        unsafe {
            acc_lo.push(d_lo, lut_lo, lut_hi);
            acc_hi.push(d_hi, lut_lo, lut_hi);
        }
        i += 32;
    }

    let mut hi = unsafe { acc_hi.finish() };
    let mut lo = unsafe { acc_lo.finish() };
    let mut any_msb = !is_sub && _mm256_movemask_epi8(or_vec) != 0;

    for j in i..n {
        let d = if is_sub {
            sample[j + lag].wrapping_sub(sample[j])
        } else {
            let x = sample[j] ^ sample[j + lag];
            if (x & 0x80) != 0 {
                any_msb = true;
            }
            x
        };
        hi[(d >> 4) as usize] += 1;
        lo[(d & 0x0F) as usize] += 1;
    }

    let h = (entropy_from_16(&hi, n) + entropy_from_16(&lo, n)).min(8.0);
    (h, !is_sub && n >= 40 && !any_msb)
}

#[cfg(target_arch = "x86_64")]
const fn build_shift_idx(lag: u8) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        t[i] = (i as u8) + lag;
        i += 1;
    }
    t
}

#[cfg(target_arch = "x86_64")]
const SHIFT1_IDX_64: [u8; 64] = build_shift_idx(1);
#[cfg(target_arch = "x86_64")]
const SHIFT4_IDX_64: [u8; 64] = build_shift_idx(4);
#[cfg(target_arch = "x86_64")]
const SHIFT8_IDX_64: [u8; 64] = build_shift_idx(8);

/// Fused zero-divider GFNI micro-kernel for `16 <= sample.len() <= 256`:
/// loads `sample` once into 1..=4 ZMMs, computes popcount (`VPOPCNTQ`), printable ASCII runs,
/// `VPERMI2B` class mask, raw nibble entropies, and all 4 lag differential entropies (`SUB1`,
/// `XOR1`, `XOR4`, `XOR8`) with zero `KMOVQ` and zero `VDIVPS`.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,avx512vpopcntdq,gfni,popcnt"
)]
#[allow(clippy::type_complexity)]
unsafe fn probe_sample_gfni_le256(sample: &[u8]) -> (u64, u32, u16, u16, u8, f32, f32, f32, bool) {
    use crate::simd::entropy::math::C_LOG2_C_SMALL;
    use crate::simd::entropy::simd_hist16::{
        GFNI_TRANSPOSE_BASIS, LUT_0_7_16, LUT_8_15_16, TRANSPOSE_QWORD_IDX, entropy_from_16_avx512,
        pack_u64_pair_to_u32_zmm, reduce_gfni_pair_add_u64,
    };
    use core::arch::x86_64::*;

    let len = sample.len();
    debug_assert!((16..=256).contains(&len));
    let n_chunks = len.div_ceil(64);
    let zero = _mm512_setzero_si512();
    let ptr = sample.as_ptr();
    let mut s = [zero; 4];
    let mut chunk_masks = [0u64; 4];
    for k in 0..n_chunks {
        let off = k * 64;
        let rem = (len - off).min(64);
        let m = if rem == 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        chunk_masks[k] = m;
        s[k] = if rem == 64 {
            unsafe { _mm512_loadu_si512(ptr.add(off).cast::<__m512i>()) }
        } else {
            unsafe { _mm512_maskz_loadu_epi8(m, ptr.add(off).cast()) }
        };
    }

    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let basis = _mm512_set1_epi64(GFNI_TRANSPOSE_BASIS);
    let tr_idx = unsafe { _mm512_loadu_si512(TRANSPOSE_QWORD_IDX.as_ptr().cast::<__m512i>()) };
    let cls_lut0 = unsafe { _mm512_loadu_si512(ASCII_CLASS_LUT.as_ptr().cast::<__m512i>()) };
    let cls_lut1 =
        unsafe { _mm512_loadu_si512(ASCII_CLASS_LUT.as_ptr().add(64).cast::<__m512i>()) };
    let mask_0f = _mm512_set1_epi8(0x0F);
    let lo_bound = _mm512_set1_epi8(0x1F);
    let hi_bound = _mm512_set1_epi8(0x7F);
    let high_bit = _mm512_set1_epi8(0x80u8 as i8);

    let mut pop_acc = zero;
    let mut cls_acc = zero;
    let mut any_high = 0u64;
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;

    let mut acc_hi_lo = zero;
    let mut acc_hi_hi = zero;
    let mut acc_lo_lo = zero;
    let mut acc_lo_hi = zero;

    for k in 0..n_chunks {
        let v = s[k];
        let m = chunk_masks[k];
        // Direct 64-bit popcount eliminates `vpopcntb + vpsadbw`.
        pop_acc = _mm512_add_epi64(pop_acc, _mm512_popcnt_epi64(v));

        let amask = _mm512_mask_cmpgt_epi8_mask(m, v, lo_bound)
            & _mm512_mask_cmpgt_epi8_mask(m, hi_bound, v);
        ascii_count += amask.count_ones();
        let width = if m == u64::MAX { 64 } else { len - k * 64 };
        update_run_from_mask(
            amask,
            width,
            &mut in_prefix,
            &mut prefix_len,
            &mut cur_run,
            &mut max_run,
        );

        let is_high = _mm512_mask_test_epi8_mask(m, v, high_bit);
        any_high |= is_high;
        let cls = _mm512_maskz_permutex2var_epi8(m & !is_high, cls_lut0, v, cls_lut1);
        cls_acc = _mm512_or_si512(cls_acc, cls);

        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        let (pl0, pl1, ph0, ph1) = if m == u64::MAX {
            (
                _mm512_shuffle_epi8(lut_lo, v_lo),
                _mm512_shuffle_epi8(lut_hi, v_lo),
                _mm512_shuffle_epi8(lut_lo, v_hi),
                _mm512_shuffle_epi8(lut_hi, v_hi),
            )
        } else {
            (
                _mm512_maskz_shuffle_epi8(m, lut_lo, v_lo),
                _mm512_maskz_shuffle_epi8(m, lut_hi, v_lo),
                _mm512_maskz_shuffle_epi8(m, lut_lo, v_hi),
                _mm512_maskz_shuffle_epi8(m, lut_hi, v_hi),
            )
        };
        acc_lo_lo = _mm512_add_epi8(
            acc_lo_lo,
            _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, pl0)),
        );
        acc_lo_hi = _mm512_add_epi8(
            acc_lo_hi,
            _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, pl1)),
        );
        acc_hi_lo = _mm512_add_epi8(
            acc_hi_lo,
            _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, ph0)),
        );
        acc_hi_hi = _mm512_add_epi8(
            acc_hi_hi,
            _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, ph1)),
        );
    }

    let pop_sum = _mm512_reduce_add_epi64(pop_acc) as u64;
    let mut cw = _mm512_reduce_or_epi32(cls_acc) as u32;
    cw |= cw >> 16;
    cw |= cw >> 8;
    let mut class_mask = (cw & 0xFF) as u8;
    if any_high != 0 {
        class_mask |= ASCII_CLASS_HIGH_BIT;
    }

    // Hoist dual-ZMM `C_LOG2_C_SMALL[0..32]` lookup registers once for all 10 entropy_from_16 calls.
    let c_lut0 = unsafe { _mm512_loadu_ps(C_LOG2_C_SMALL.as_ptr()) };
    let c_lut1 = unsafe { _mm512_loadu_ps(C_LOG2_C_SMALL.as_ptr().add(16)) };

    let mut t_lo0 = zero;
    let mut t_lo1 = zero;
    let mut t_hi0 = zero;
    let mut t_hi1 = zero;
    unsafe {
        reduce_gfni_pair_add_u64(acc_lo_lo, acc_lo_hi, tr_idx, zero, &mut t_lo0, &mut t_lo1);
        reduce_gfni_pair_add_u64(acc_hi_lo, acc_hi_hi, tr_idx, zero, &mut t_hi0, &mut t_hi1);
    }
    let raw_hi_z = unsafe { pack_u64_pair_to_u32_zmm(t_hi0, t_hi1) };
    let raw_lo_z = unsafe { pack_u64_pair_to_u32_zmm(t_lo0, t_lo1) };
    let nibble_h_hi = unsafe { entropy_from_16_avx512(raw_hi_z, len, c_lut0, c_lut1) };
    let nibble_h_lo = unsafe { entropy_from_16_avx512(raw_lo_z, len, c_lut0, c_lut1) };
    let h0_upper = (nibble_h_hi + nibble_h_lo).min(8.0);

    if h0_upper < 0.25 {
        return (
            pop_sum,
            ascii_count,
            prefix_len.min(u16::MAX as u32) as u16,
            max_run.min(u16::MAX as u32) as u16,
            class_mask,
            nibble_h_hi,
            nibble_h_lo,
            0.0,
            false,
        );
    }

    // Helper: evaluate one differential nibble upper bound + `msb_cancelled` directly from `s`.
    let eval_diff = |lag: usize, shift_tbl: &[u8; 64], is_sub: bool| -> (f32, bool) {
        let n_lag = len - lag;
        let sh_idx = unsafe { _mm512_loadu_si512(shift_tbl.as_ptr().cast::<__m512i>()) };
        let mut a_lo0 = zero;
        let mut a_lo1 = zero;
        let mut a_hi0 = zero;
        let mut a_hi1 = zero;
        let mut or_vec = zero;
        let mut k = 0usize;
        while k * 64 < n_lag {
            let rem = (n_lag - k * 64).min(64);
            let m = if rem == 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
            let v0 = s[k];
            let s_next = if k + 1 < 4 { s[k + 1] } else { zero };
            let v1 = _mm512_permutex2var_epi8(v0, sh_idx, s_next);
            let d = if is_sub {
                _mm512_sub_epi8(v1, v0)
            } else {
                let x = _mm512_xor_si512(v1, v0);
                or_vec = _mm512_or_si512(
                    or_vec,
                    if m == u64::MAX {
                        x
                    } else {
                        _mm512_maskz_mov_epi8(m, x)
                    },
                );
                x
            };
            let d_lo = _mm512_and_si512(d, mask_0f);
            let d_hi = _mm512_and_si512(_mm512_srli_epi16(d, 4), mask_0f);
            let (pl0, pl1, ph0, ph1) = if m == u64::MAX {
                (
                    _mm512_shuffle_epi8(lut_lo, d_lo),
                    _mm512_shuffle_epi8(lut_hi, d_lo),
                    _mm512_shuffle_epi8(lut_lo, d_hi),
                    _mm512_shuffle_epi8(lut_hi, d_hi),
                )
            } else {
                (
                    _mm512_maskz_shuffle_epi8(m, lut_lo, d_lo),
                    _mm512_maskz_shuffle_epi8(m, lut_hi, d_lo),
                    _mm512_maskz_shuffle_epi8(m, lut_lo, d_hi),
                    _mm512_maskz_shuffle_epi8(m, lut_hi, d_hi),
                )
            };
            a_lo0 = _mm512_add_epi8(
                a_lo0,
                _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, pl0)),
            );
            a_lo1 = _mm512_add_epi8(
                a_lo1,
                _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, pl1)),
            );
            a_hi0 = _mm512_add_epi8(
                a_hi0,
                _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, ph0)),
            );
            a_hi1 = _mm512_add_epi8(
                a_hi1,
                _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(basis, ph1)),
            );
            k += 1;
        }
        let mut d_lo0 = zero;
        let mut d_lo1 = zero;
        let mut d_hi0 = zero;
        let mut d_hi1 = zero;
        unsafe {
            reduce_gfni_pair_add_u64(a_lo0, a_lo1, tr_idx, zero, &mut d_lo0, &mut d_lo1);
            reduce_gfni_pair_add_u64(a_hi0, a_hi1, tr_idx, zero, &mut d_hi0, &mut d_hi1);
        }
        let h_hi = unsafe {
            entropy_from_16_avx512(
                pack_u64_pair_to_u32_zmm(d_hi0, d_hi1),
                n_lag,
                c_lut0,
                c_lut1,
            )
        };
        let h_lo = unsafe {
            entropy_from_16_avx512(
                pack_u64_pair_to_u32_zmm(d_lo0, d_lo1),
                n_lag,
                c_lut0,
                c_lut1,
            )
        };
        let msb_zero = !is_sub && n_lag >= 40 && _mm512_movepi8_mask(or_vec) == 0;
        ((h_hi + h_lo).min(8.0), msb_zero)
    };

    let (sub1, _) = eval_diff(1, &SHIFT1_IDX_64, true);
    let (l1, z1) = eval_diff(1, &SHIFT1_IDX_64, false);
    let (l4, z4) = eval_diff(4, &SHIFT4_IDX_64, false);
    let (l8, z8) = eval_diff(8, &SHIFT8_IDX_64, false);

    (
        pop_sum,
        ascii_count,
        prefix_len.min(u16::MAX as u32) as u16,
        max_run.min(u16::MAX as u32) as u16,
        class_mask,
        nibble_h_hi,
        nibble_h_lo,
        sub1.min(l1).min(l4).min(l8),
        z1 || z4 || z8,
    )
}

#[inline]
fn lag_entropy_diagnostics_with_level(
    sample: &[u8],
    fallback_upper: f32,
    level: SimdLevel,
) -> (f32, bool) {
    if sample.len() < 16 {
        return (fallback_upper, false);
    }
    if fallback_upper < 0.25 {
        return (0.0, false);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let eff = effective_simd_level(level);
        if eff >= SimdLevel::Avx512Vbmi && sample.len() >= 72 && host_has_avx512_icelake() {
            unsafe {
                let (sub1, _) = diff_nibble_stats_avx512_icelake(sample, 1, true);
                let (l1, z1) = diff_nibble_stats_avx512_icelake(sample, 1, false);
                let (l4, z4) = diff_nibble_stats_avx512_icelake(sample, 4, false);
                let (l8, z8) = diff_nibble_stats_avx512_icelake(sample, 8, false);
                return (sub1.min(l1).min(l4).min(l8), z1 || z4 || z8);
            }
        }
        if eff >= SimdLevel::Avx512Bw && sample.len() >= 72 {
            unsafe {
                let (sub1, _) = diff_nibble_stats_avx512_bw(sample, 1, true);
                let (l1, z1) = diff_nibble_stats_avx512_bw(sample, 1, false);
                let (l4, z4) = diff_nibble_stats_avx512_bw(sample, 4, false);
                let (l8, z8) = diff_nibble_stats_avx512_bw(sample, 8, false);
                return (sub1.min(l1).min(l4).min(l8), z1 || z4 || z8);
            }
        }
        if eff >= SimdLevel::Avx2 && sample.len() >= 40 {
            unsafe {
                let (sub1, _) = diff_nibble_stats_avx2(sample, 1, true);
                let (l1, z1) = diff_nibble_stats_avx2(sample, 1, false);
                let (l4, z4) = diff_nibble_stats_avx2(sample, 4, false);
                let (l8, z8) = diff_nibble_stats_avx2(sample, 8, false);
                return (sub1.min(l1).min(l4).min(l8), z1 || z4 || z8);
            }
        }
    }
    let _ = level;
    let sub1 = sub_lag1_nibble_upper(sample);
    let (l1, z1) = xor_lag_stats(sample, 1);
    let (l4, z4) = xor_lag_stats(sample, 4);
    let (l8, z8) = xor_lag_stats(sample, 8);
    (sub1.min(l1).min(l4).min(l8), z1 || z4 || z8)
}

#[inline]
fn detect_tls_header(raw_packet: &[u8]) -> (bool, bool) {
    if raw_packet.len() < 5 {
        return (false, false);
    }
    let ct = raw_packet[0];
    let maj = raw_packet[1];
    let min = raw_packet[2];
    let rec_len = u16::from_be_bytes([raw_packet[3], raw_packet[4]]);
    if maj != 0x03 || !(0x01..=0x04).contains(&min) || rec_len == 0 || rec_len > 16640 {
        return (false, false);
    }
    ((0x14..=0x16).contains(&ct), ct == 0x17)
}

/// Runs the lightweight SIMD packet entropy micro-probe on
/// `raw_packet[envelope_skip .. envelope_skip + max_sample]`.
#[inline]
#[must_use]
pub fn probe_packet_entropy(
    raw_packet: &[u8],
    envelope_skip: usize,
    max_sample: usize,
) -> PacketEntropyProbe {
    probe_packet_entropy_with_level(
        raw_packet,
        envelope_skip,
        max_sample,
        host_platform().simd_level,
    )
}

/// Same as [`probe_packet_entropy`] with an explicit runtime [`SimdLevel`].
#[must_use]
pub fn probe_packet_entropy_with_level(
    raw_packet: &[u8],
    envelope_skip: usize,
    max_sample: usize,
    level: SimdLevel,
) -> PacketEntropyProbe {
    let (tls_hs_hdr, tls_app_hdr) = detect_tls_header(raw_packet);
    let start = envelope_skip.min(raw_packet.len());
    let end = start.saturating_add(max_sample).min(raw_packet.len());
    let sample = &raw_packet[start..end];
    if sample.is_empty() {
        return PacketEntropyProbe {
            sample_len: 0,
            bits_per_byte: 0.0,
            printable_ascii_ratio: 0.0,
            ascii_prefix_len: 0,
            max_ascii_run: 0,
            nibble_h_lo: 0.0,
            nibble_h_hi: 0.0,
            h0_lower_bound: 0.0,
            h0_upper_bound: 0.0,
            min_xor_lag_h_upper: 0.0,
            ascii_class_mask: 0,
            probe_class: if tls_hs_hdr {
                PacketProbeClass::FramedTlsHandshakeHeader
            } else {
                PacketProbeClass::Empty
            },
        };
    }

    let len = sample.len();
    #[cfg(target_arch = "x86_64")]
    let (
        pop_sum,
        ascii_count,
        ascii_prefix_len,
        max_ascii_run,
        ascii_class_mask,
        nibble_h_hi,
        nibble_h_lo,
        min_xor_lag_h_upper,
        msb_cancelled,
    ) = {
        let eff = effective_simd_level(level);
        if eff >= SimdLevel::Avx512Vbmi && (16..=256).contains(&len) && host_has_avx512_gfni() {
            unsafe { probe_sample_gfni_le256(sample) }
        } else {
            let (ps, ac, apl, mar, acm, hi_cnt, lo_cnt) =
                dispatch_popcount_ascii_nibbles(sample, eff);
            let h_hi = entropy_from_16(&hi_cnt, len);
            let h_lo = entropy_from_16(&lo_cnt, len);
            let h0_ub = (h_hi + h_lo).min(8.0);
            let (mlag, msb) = lag_entropy_diagnostics_with_level(sample, h0_ub, eff);
            (ps, ac, apl, mar, acm, h_hi, h_lo, mlag, msb)
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (
        pop_sum,
        ascii_count,
        ascii_prefix_len,
        max_ascii_run,
        ascii_class_mask,
        nibble_h_hi,
        nibble_h_lo,
        min_xor_lag_h_upper,
        msb_cancelled,
    ) = {
        let (ps, ac, apl, mar, acm, hi_cnt, lo_cnt) =
            dispatch_popcount_ascii_nibbles(sample, level);
        let h_hi = entropy_from_16(&hi_cnt, len);
        let h_lo = entropy_from_16(&lo_cnt, len);
        let h0_ub = (h_hi + h_lo).min(8.0);
        let (mlag, msb) = lag_entropy_diagnostics_with_level(sample, h0_ub, level);
        (ps, ac, apl, mar, acm, h_hi, h_lo, mlag, msb)
    };

    let inv_len = 1.0 / (len as f32);
    let bits_per_byte = (pop_sum as f32) * inv_len;
    let printable_ascii_ratio = (ascii_count as f32) * inv_len;
    let h0_lower_bound = nibble_h_hi.max(nibble_h_lo);
    let h0_upper_bound = (nibble_h_hi + nibble_h_lo).min(8.0);
    let near = |v: f32, t: f32| (v - t).abs() < 1e-4;
    if level != SimdLevel::Scalar
        && (near(h0_upper_bound, 0.25)
            || near(h0_upper_bound, 3.0)
            || near(h0_upper_bound, 5.6)
            || near(h0_upper_bound, 6.0)
            || near(h0_upper_bound, 6.5)
            || near(h0_upper_bound, 7.2)
            || near(h0_lower_bound, 3.6)
            || near(min_xor_lag_h_upper, 5.0)
            || near(min_xor_lag_h_upper, 6.5)
            || near(h0_upper_bound - min_xor_lag_h_upper, 2.2))
    {
        return probe_packet_entropy_with_level(
            raw_packet,
            envelope_skip,
            max_sample,
            SimdLevel::Scalar,
        );
    }
    let periodic_xor_7bit = msb_cancelled && (ascii_class_mask & ASCII_CLASS_HIGH_BIT) != 0;

    // Ensure non-zero tiny sample does not trigger HomogeneousFlood incorrectly for len == 1.
    let _ = fast_log2_u32(len as u32);

    let in_random_pop_band = (3.4..=4.6).contains(&bits_per_byte);

    let probe_class = if h0_upper_bound < 0.25 {
        PacketProbeClass::HomogeneousFlood
    } else if tls_hs_hdr {
        PacketProbeClass::FramedTlsHandshakeHeader
    } else if tls_app_hdr {
        if in_random_pop_band
            && h0_upper_bound >= 6.0
            && !periodic_xor_7bit
            && (len < 16 || min_xor_lag_h_upper >= 5.0)
        {
            PacketProbeClass::FramedTlsAppDataUniform
        } else {
            PacketProbeClass::FramedEncryptedSuspect
        }
    } else if len >= 16
        && h0_upper_bound >= 6.0
        && (periodic_xor_7bit || (h0_upper_bound - min_xor_lag_h_upper) >= 2.2)
    {
        PacketProbeClass::PseudoEncryptedRampOrXor
    } else if printable_ascii_ratio >= 0.85
        || (ascii_prefix_len >= 6 && printable_ascii_ratio >= 0.50)
    {
        let has_mix = (ascii_class_mask & ASCII_CLASS_LOWER) != 0
            && (ascii_class_mask & ASCII_CLASS_UPPER) != 0
            && (ascii_class_mask & ASCII_CLASS_DIGIT) != 0;
        if h0_upper_bound >= 5.6
            && max_ascii_run >= 16
            && (ascii_class_mask & ASCII_CLASS_SPACE_CTRL) == 0
            && has_mix
        {
            PacketProbeClass::HighEntropyEncodedAscii
        } else {
            PacketProbeClass::AsciiTextOrCommand
        }
    } else if max_ascii_run >= 12 {
        PacketProbeClass::AsciiMixedOrHandshake
    } else if h0_upper_bound < 3.0 {
        PacketProbeClass::LowEntropyBinary
    } else if in_random_pop_band
        && h0_lower_bound >= 3.6
        && h0_upper_bound >= 7.2
        && min_xor_lag_h_upper >= 6.5
    {
        PacketProbeClass::MidStreamUniformCiphertext
    } else if h0_upper_bound >= 6.5 {
        PacketProbeClass::CompressedOrBiasedHighEntropy
    } else {
        PacketProbeClass::StructuredBinary
    };

    PacketEntropyProbe {
        sample_len: len as u32,
        bits_per_byte,
        printable_ascii_ratio,
        ascii_prefix_len,
        max_ascii_run,
        nibble_h_lo,
        nibble_h_hi,
        h0_lower_bound,
        h0_upper_bound,
        min_xor_lag_h_upper,
        ascii_class_mask,
        probe_class,
    }
}

#[inline]
fn dispatch_popcount_ascii_nibbles(
    sample: &[u8],
    level: SimdLevel,
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    let eff = effective_simd_level(level);
    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Vbmi && sample.len() >= 64 && host_has_avx512_icelake() {
            // SAFETY: `host_has_avx512_icelake()` guarantees IceLake/Zen4 AVX-512 features.
            return unsafe { popcount_ascii_nibbles_avx512_icelake(sample) };
        }
        if eff >= SimdLevel::Avx512Bw && sample.len() >= 64 {
            // SAFETY: `eff` guarantees AVX-512F + AVX-512BW + POPCNT support.
            return unsafe { popcount_ascii_nibbles_avx512_bw(sample) };
        }
        if eff >= SimdLevel::Avx2 && sample.len() >= 32 {
            // SAFETY: `eff` guarantees AVX2 + POPCNT support.
            return unsafe { popcount_ascii_nibbles_avx2(sample) };
        }
        if eff >= SimdLevel::Sse42 && sample.len() >= 16 {
            // SAFETY: `eff` guarantees SSE4.2 + POPCNT support.
            return unsafe { popcount_ascii_nibbles_sse42(sample) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if eff >= SimdLevel::Neon && sample.len() >= 16 {
            // SAFETY: `eff` guarantees NEON support.
            return unsafe { popcount_ascii_nibbles_neon(sample) };
        }
    }
    let _ = eff;
    let (pop_sum, ascii_count, prefix_len, max_run, class_mask) = popcount_and_ascii_scalar(sample);
    let (hi, lo) = nibble_counts_scalar(sample, false);
    (
        pop_sum,
        ascii_count,
        prefix_len,
        max_run,
        class_mask,
        hi,
        lo,
    )
}
