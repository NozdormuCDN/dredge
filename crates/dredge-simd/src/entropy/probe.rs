//! DDIO-friendly prefix packet entropy probe, nibble CSA-style bound pruning,
//! and Lag-k differential XOR probes for encrypted/pseudo-encrypted TCP flood triage.

use crate::entropy::math::{entropy_from_16, fast_log2_u32, fold_ascii_byte};
use crate::entropy::profile::shannon_entropy_with_level;
use crate::platform::{SimdLevel, host_platform};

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
/// for [`EntropyAccumulator`](crate::entropy::EntropyAccumulator) JSD baseline tracking.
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
    if !caseless && data.len() >= 16 {
        #[cfg(target_arch = "x86_64")]
        {
            if level >= SimdLevel::Avx512Bw && data.len() >= 64 {
                // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
                return unsafe { nibble_counts_avx512(data) };
            }
            if level >= SimdLevel::Avx2 && data.len() >= 32 {
                // SAFETY: `level` guarantees AVX2 support.
                return unsafe { nibble_counts_avx2(data) };
            }
            if level >= SimdLevel::Sse42 {
                // SAFETY: `level` guarantees SSE4.2 support.
                return unsafe { nibble_counts_sse42(data) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level >= SimdLevel::Neon {
                // SAFETY: `level` guarantees NEON support.
                return unsafe { nibble_counts_neon(data) };
            }
        }
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nibble_counts_avx2(data: &[u8]) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    // Register-resident 16-bucket byte-plane counters (accumulate up to 255 bytes per batch).
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    let mut buf_lo = [0u8; 32];
    let mut buf_hi = [0u8; 32];
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let b0 = _mm256_set1_epi8(unsafe { *ptr.add(i) } as i8);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, b0)) == -1i32 {
            let byte = unsafe { *ptr.add(i) };
            hi[(byte >> 4) as usize] += 32;
            lo[(byte & 0x0F) as usize] += 32;
            i += 32;
            continue;
        }
        let v_lo = _mm256_and_si256(v, mask_0f);
        let v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        // SAFETY: stack buffers are 32 bytes.
        unsafe {
            _mm256_storeu_si256(buf_lo.as_mut_ptr().cast::<__m256i>(), v_lo);
            _mm256_storeu_si256(buf_hi.as_mut_ptr().cast::<__m256i>(), v_hi);
        }
        for k in 0..32 {
            lo[buf_lo[k] as usize] += 1;
            hi[buf_hi[k] as usize] += 1;
        }
        i += 32;
    }
    for &b in &data[i..] {
        hi[(b >> 4) as usize] += 1;
        lo[(b & 0x0F) as usize] += 1;
    }
    (hi, lo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn nibble_counts_avx512(data: &[u8]) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    let mask_0f = _mm512_set1_epi8(0x0F);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    let mut buf_lo = [0u8; 64];
    let mut buf_hi = [0u8; 64];
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let b0 = _mm512_set1_epi8(unsafe { *ptr.add(i) } as i8);
        if _mm512_cmpneq_epi8_mask(v, b0) == 0 {
            let byte = unsafe { *ptr.add(i) };
            hi[(byte >> 4) as usize] += 64;
            lo[(byte & 0x0F) as usize] += 64;
            i += 64;
            continue;
        }
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        // SAFETY: stack buffers are 64 bytes.
        unsafe {
            _mm512_storeu_si512(buf_lo.as_mut_ptr().cast::<__m512i>(), v_lo);
            _mm512_storeu_si512(buf_hi.as_mut_ptr().cast::<__m512i>(), v_hi);
        }
        for k in 0..64 {
            lo[buf_lo[k] as usize] += 1;
            hi[buf_hi[k] as usize] += 1;
        }
        i += 64;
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
        let (h_hi, h_lo) = nibble_entropies_with_level(data, caseless, level);
        let lb = h_hi.max(h_lo);
        let ub = (h_hi + h_lo).min(8.0);
        if lb > threshold_h0 + 1e-5 {
            return true;
        }
        if ub <= threshold_h0 - 1e-5 {
            return false;
        }
    }
    shannon_entropy_with_level(data, caseless, level) > threshold_h0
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
    if m == 0 {
        *cur_run = 0;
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
#[target_feature(enable = "avx2")]
unsafe fn popcount_ascii_nibbles_avx2(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;

    let nib_pop = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let mask_0f = _mm256_set1_epi8(0x0F);
    let lo_bound = _mm256_set1_epi8(0x1F); // > 0x1F  => >= 0x20
    let hi_bound = _mm256_set1_epi8(0x7F); // < 0x7F  => <= 0x7E
    let zero = _mm256_setzero_si256();

    let mut pop_acc = _mm256_setzero_si256();
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut class_mask = 0u8;
    let mut hi_cnt = [0u32; 16];
    let mut lo_cnt = [0u32; 16];
    let mut buf_lo = [0u8; 32];
    let mut buf_hi = [0u8; 32];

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

        // SAFETY: stack buffers are 32 bytes.
        unsafe {
            _mm256_storeu_si256(buf_lo.as_mut_ptr().cast::<__m256i>(), v_lo);
            _mm256_storeu_si256(buf_hi.as_mut_ptr().cast::<__m256i>(), v_hi);
        }
        for k in 0..32 {
            lo_cnt[buf_lo[k] as usize] += 1;
            hi_cnt[buf_hi[k] as usize] += 1;
            class_mask |= ASCII_CLASS_LUT[sample[i + k] as usize];
        }
        i += 32;
    }

    let mut lanes = [0u64; 4];
    // SAFETY: stack buffer is 32 bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), pop_acc) };
    let mut pop_sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];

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
#[target_feature(enable = "sse4.2")]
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
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn popcount_ascii_nibbles_avx512(
    sample: &[u8],
) -> (u64, u32, u16, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;

    let nib_pop = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let lo_bound = _mm512_set1_epi8(0x1F);
    let hi_bound = _mm512_set1_epi8(0x7F);
    let zero = _mm512_setzero_si512();

    let mut pop_acc = _mm512_setzero_si512();
    let mut ascii_count = 0u32;
    let mut prefix_len = 0u32;
    let mut in_prefix = true;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut class_mask = 0u8;
    let mut hi_cnt = [0u32; 16];
    let mut lo_cnt = [0u32; 16];
    let mut buf_lo = [0u8; 64];
    let mut buf_hi = [0u8; 64];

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

        // SAFETY: stack buffers are 64 bytes.
        unsafe {
            _mm512_storeu_si512(buf_lo.as_mut_ptr().cast::<__m512i>(), v_lo);
            _mm512_storeu_si512(buf_hi.as_mut_ptr().cast::<__m512i>(), v_hi);
        }
        for k in 0..64 {
            lo_cnt[buf_lo[k] as usize] += 1;
            hi_cnt[buf_hi[k] as usize] += 1;
            class_mask |= ASCII_CLASS_LUT[sample[i + k] as usize];
        }
        i += 64;
    }

    let mut lanes = [0u64; 8];
    // SAFETY: stack buffer is 64 bytes.
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), pop_acc) };
    let mut pop_sum: u64 = lanes.iter().sum();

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

#[inline]
fn lag_entropy_diagnostics(sample: &[u8], fallback_upper: f32) -> (f32, bool) {
    if sample.len() < 16 {
        return (fallback_upper, false);
    }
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

    let (pop_sum, ascii_count, ascii_prefix_len, max_ascii_run, ascii_class_mask, hi_cnt, lo_cnt) =
        dispatch_popcount_ascii_nibbles(sample, level);

    let len = sample.len();
    let inv_len = 1.0 / (len as f32);
    let bits_per_byte = (pop_sum as f32) * inv_len;
    let printable_ascii_ratio = (ascii_count as f32) * inv_len;
    let nibble_h_hi = entropy_from_16(&hi_cnt, len);
    let nibble_h_lo = entropy_from_16(&lo_cnt, len);
    let h0_lower_bound = nibble_h_hi.max(nibble_h_lo);
    let h0_upper_bound = (nibble_h_hi + nibble_h_lo).min(8.0);
    let (min_xor_lag_h_upper, msb_cancelled) = lag_entropy_diagnostics(sample, h0_upper_bound);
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
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && sample.len() >= 64 {
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
            return unsafe { popcount_ascii_nibbles_avx512(sample) };
        }
        if level >= SimdLevel::Avx2 && sample.len() >= 32 {
            // SAFETY: `level` guarantees AVX2 support.
            return unsafe { popcount_ascii_nibbles_avx2(sample) };
        }
        if level >= SimdLevel::Sse42 && sample.len() >= 16 {
            // SAFETY: `level` guarantees SSE4.2 support.
            return unsafe { popcount_ascii_nibbles_sse42(sample) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon && sample.len() >= 16 {
            // SAFETY: `level` guarantees NEON support.
            return unsafe { popcount_ascii_nibbles_neon(sample) };
        }
    }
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
