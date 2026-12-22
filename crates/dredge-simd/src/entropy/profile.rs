//! Dual-track adaptive byte entropy kernels:
//! - Short strings (`len <= 64`): zero-histogram SIMD bitmask uniqueness peeling.
//! - Medium/long payloads (`len > 64`): homogeneous-block skip + 4-bank striped histogram +
//!   sparse `c > 1` SIMD reduction.

use crate::entropy::math::{
    DELTA_C_LOG2_C_64, LOG2_SMALL, c_harmonic_div_ln2, c_log2_c, expected_uniform_entropy,
    fast_log2_f32, fast_log2_u32, fold_ascii_byte, harmonic_div_ln2,
};
use crate::entropy::probe::{
    ASCII_CLASS_B64_URL, ASCII_CLASS_DIGIT, ASCII_CLASS_HIGH_BIT, ASCII_CLASS_INJECT_META,
    ASCII_CLASS_LOWER, ASCII_CLASS_LUT, ASCII_CLASS_OTHER_PUNCT, ASCII_CLASS_SPACE_CTRL,
    ASCII_CLASS_UPPER,
};
#[cfg(target_arch = "x86_64")]
use crate::platform::host_has_avx512_icelake;
use crate::platform::{SimdLevel, host_platform};

/// Multi-dimensional entropy profile computed from a single histogram reduction pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EntropyProfile {
    pub len: usize,
    /// Exact first-order Shannon entropy `H_0` in `[0.0, 8.0]` bits/byte.
    pub shannon_h0: f32,
    /// `shannon_h0 / log2(min(len, 256))` in `[0.0, 1.0]` (`0.0` when `len <= 1`).
    pub normalized_h0: f32,
    /// Grassberger finite-sample bias-corrected entropy estimate in `[0.0, 8.0]`.
    pub finite_sample_h0: f32,
    /// Ratio of `shannon_h0` against expected uniform MLE entropy for the inferred alphabet.
    pub uniformity_score: f32,
    /// Second-order Rényi collision entropy `H_2 = 2 log2(N) - log2(sum c_b^2)`.
    pub collision_h2: f32,
    /// Min-entropy `H_inf = log2(N) - log2(max c_b)`.
    pub min_entropy_hinf: f32,
    /// Uniform-distribution Pearson chi-square statistic `(256 / N) * sum c_b^2 - N`.
    pub chi_square: f32,
    /// Nibble mutual information `I(X_hi; X_lo) = max(0, H(X_hi) + H(X_lo) - H_0(X))`.
    pub nibble_mutual_info: f32,
    /// Depth-1 4-class conditional transition entropy `H(C_t | C_{t-1})` in `[0.0, 2.0]`.
    pub class_cond_h1: f32,
    /// Number of distinct observed byte values (`0..=256`).
    pub unique_bytes: u16,
    /// Bitmask of observed ASCII character classes.
    pub ascii_class_mask: u8,
}

#[inline(always)]
fn coarse_char_class(b: u8) -> usize {
    match b {
        b'a'..=b'z' => 0,
        b'A'..=b'Z' => 1,
        b'0'..=b'9' => 2,
        _ => 3,
    }
}

#[inline]
fn inferred_alphabet_size(mask: u8, unique_bytes: u16) -> u32 {
    if (mask & ASCII_CLASS_HIGH_BIT) != 0 {
        return 256;
    }
    let only_hex_candidate = (mask
        & (ASCII_CLASS_B64_URL
            | ASCII_CLASS_INJECT_META
            | ASCII_CLASS_SPACE_CTRL
            | ASCII_CLASS_OTHER_PUNCT))
        == 0
        && unique_bytes <= 16
        && (mask & ASCII_CLASS_DIGIT) != 0;
    if only_hex_candidate {
        return 16;
    }
    let only_alnum = (mask
        & (ASCII_CLASS_B64_URL
            | ASCII_CLASS_INJECT_META
            | ASCII_CLASS_SPACE_CTRL
            | ASCII_CLASS_OTHER_PUNCT))
        == 0;
    if only_alnum {
        let has_lo = (mask & ASCII_CLASS_LOWER) != 0;
        let has_hi = (mask & ASCII_CLASS_UPPER) != 0;
        return if has_lo && has_hi { 62 } else { 36 };
    }
    if (mask & (ASCII_CLASS_INJECT_META | ASCII_CLASS_SPACE_CTRL | ASCII_CLASS_OTHER_PUNCT)) == 0 {
        return 64;
    }
    95
}

/// Computes exact first-order Shannon entropy `H_0` (`0.0..=8.0` bits/byte).
#[inline]
#[must_use]
pub fn shannon_entropy(data: &[u8]) -> f32 {
    shannon_entropy_with_level(data, false, host_platform().simd_level)
}

/// Computes ASCII case-folded first-order Shannon entropy `H_0` (`0.0..=8.0` bits/byte).
#[inline]
#[must_use]
pub fn shannon_entropy_caseless(data: &[u8]) -> f32 {
    shannon_entropy_with_level(data, true, host_platform().simd_level)
}

/// Computes first-order Shannon entropy with explicit `caseless` and runtime [`SimdLevel`].
#[inline]
#[must_use]
pub fn shannon_entropy_with_level(data: &[u8], caseless: bool, level: SimdLevel) -> f32 {
    if data.len() <= 1 {
        return 0.0;
    }
    if data.len() <= 64 {
        return short_shannon_with_level(data, caseless, level);
    }
    if data.len() >= 512 && crate::flood::detect_flood_end(data, 0, caseless, level) == data.len() {
        return 0.0;
    }
    let hist = build_histogram_with_level(data, caseless, level);
    reduce_shannon_with_level(&hist, data.len(), level)
}

/// Computes exact first-order Shannon entropy across two contiguous slices without heap
/// allocation (ideal for streaming history + chunk boundaries).
#[inline]
#[must_use]
pub fn shannon_entropy_slices(a: &[u8], b: &[u8], caseless: bool, level: SimdLevel) -> f32 {
    if a.is_empty() {
        return shannon_entropy_with_level(b, caseless, level);
    }
    if b.is_empty() {
        return shannon_entropy_with_level(a, caseless, level);
    }
    let total = a.len().saturating_add(b.len());
    if total <= 1 {
        return 0.0;
    }
    if total <= 64 {
        let mut buf = [0u8; 64];
        buf[..a.len()].copy_from_slice(a);
        buf[a.len()..total].copy_from_slice(b);
        return short_shannon_with_level(&buf[..total], caseless, level);
    }
    let mut banks = [[0u32; 256]; 4];
    accumulate_slice_into_banks(&mut banks, a, caseless, level);
    accumulate_slice_into_banks(&mut banks, b, caseless, level);
    let hist = merge_banks_with_level(&banks, level);
    reduce_shannon_with_level(&hist, total, level)
}

/// Computes the full multi-dimensional [`EntropyProfile`] for `data`.
#[inline]
#[must_use]
pub fn entropy_profile(data: &[u8], caseless: bool) -> EntropyProfile {
    entropy_profile_with_level(data, caseless, host_platform().simd_level)
}

/// Computes the full multi-dimensional [`EntropyProfile`] with an explicit [`SimdLevel`].
#[must_use]
pub fn entropy_profile_with_level(data: &[u8], caseless: bool, level: SimdLevel) -> EntropyProfile {
    if data.is_empty() {
        return EntropyProfile::default();
    }
    if data.len() == 1 {
        let b = if caseless {
            fold_ascii_byte(data[0])
        } else {
            data[0]
        };
        return EntropyProfile {
            len: 1,
            unique_bytes: 1,
            ascii_class_mask: ASCII_CLASS_LUT[b as usize],
            ..EntropyProfile::default()
        };
    }

    let (shannon_h0, finite_sample_h0, sum_c2, max_c, unique_bytes, class_mask, hi_nib, lo_nib) =
        if data.len() <= 64 {
            let (h0, h_psi, sc2, mc, uniq, cm, hi, lo) =
                short_profile_with_level(data, caseless, level);
            (h0, h_psi, sc2, mc, uniq, cm, hi, lo)
        } else {
            let hist = build_histogram_with_level(data, caseless, level);
            reduce_profile_from_hist(&hist, data.len(), level)
        };

    let class_cond_h1 = compute_class_cond_h1_with_level(data, caseless, level);
    finalize_profile(
        data.len(),
        shannon_h0,
        finite_sample_h0,
        sum_c2,
        max_c,
        unique_bytes,
        class_mask,
        hi_nib,
        lo_nib,
        class_cond_h1,
    )
}

/// Computes an [`EntropyProfile`] using DDIO-friendly head+tail sampling after skipping
/// `skip` bytes of protocol framing/envelope.
///
/// If the remaining payload fits inside `head_bytes + tail_bytes`, performs an exact
/// non-overlapping scan of `&data[skip..]`.
#[inline]
#[must_use]
pub fn entropy_profile_sampled(
    data: &[u8],
    skip: usize,
    head_bytes: usize,
    tail_bytes: usize,
    caseless: bool,
) -> EntropyProfile {
    entropy_profile_sampled_with_level(
        data,
        skip,
        head_bytes,
        tail_bytes,
        caseless,
        host_platform().simd_level,
    )
}

/// Same as [`entropy_profile_sampled`] with an explicit [`SimdLevel`].
#[must_use]
pub fn entropy_profile_sampled_with_level(
    data: &[u8],
    skip: usize,
    head_bytes: usize,
    tail_bytes: usize,
    caseless: bool,
    level: SimdLevel,
) -> EntropyProfile {
    let start = skip.min(data.len());
    let body = &data[start..];
    if body.is_empty() {
        return EntropyProfile::default();
    }
    if head_bytes.saturating_add(tail_bytes) >= body.len() {
        return entropy_profile_with_level(body, caseless, level);
    }
    let head = &body[..head_bytes];
    let tail = &body[body.len() - tail_bytes..];
    let total = head.len() + tail.len();
    if total == 0 {
        return EntropyProfile::default();
    }
    if total <= 64 {
        let mut buf = [0u8; 64];
        buf[..head.len()].copy_from_slice(head);
        buf[head.len()..total].copy_from_slice(tail);
        return entropy_profile_with_level(&buf[..total], caseless, level);
    }

    let mut banks = [[0u32; 256]; 4];
    accumulate_slice_into_banks(&mut banks, head, caseless, level);
    accumulate_slice_into_banks(&mut banks, tail, caseless, level);
    let hist = merge_banks_with_level(&banks, level);
    let (shannon_h0, finite_sample_h0, sum_c2, max_c, unique_bytes, class_mask, hi_nib, lo_nib) =
        reduce_profile_from_hist(&hist, total, level);

    // Compute depth-1 transitions within head and tail separately (no synthetic seam edge).
    let mut trans = [[0u32; 4]; 4];
    accumulate_transitions_with_level(&mut trans, head, caseless, level);
    accumulate_transitions_with_level(&mut trans, tail, caseless, level);
    let class_cond_h1 = finalize_class_cond_h1(&trans);

    finalize_profile(
        total,
        shannon_h0,
        finite_sample_h0,
        sum_c2,
        max_c,
        unique_bytes,
        class_mask,
        hi_nib,
        lo_nib,
        class_cond_h1,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_profile(
    len: usize,
    shannon_h0: f32,
    finite_sample_h0: f32,
    sum_c2: u64,
    max_c: u32,
    unique_bytes: u16,
    ascii_class_mask: u8,
    hi_nib: [u32; 16],
    lo_nib: [u32; 16],
    class_cond_h1: f32,
) -> EntropyProfile {
    let nf = len as f32;
    let log2_n = fast_log2_u32(len as u32);
    let max_possible = fast_log2_u32(len.min(256) as u32);
    let normalized_h0 = if max_possible > 0.0 {
        (shannon_h0 / max_possible).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let alpha_eff = inferred_alphabet_size(ascii_class_mask, unique_bytes);
    let exp_h = expected_uniform_entropy(alpha_eff, len);
    let uniformity_score = if exp_h > 1e-6 {
        (shannon_h0 / exp_h).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let log2_sum_c2 = if sum_c2 > 0 {
        crate::entropy::math::fast_log2_u64(sum_c2) as f32
    } else {
        0.0
    };
    let collision_h2 = (2.0 * log2_n - log2_sum_c2).clamp(0.0, 8.0);
    let min_entropy_hinf = if max_c > 0 {
        (log2_n - fast_log2_u32(max_c)).clamp(0.0, 8.0)
    } else {
        0.0
    };
    let chi_square = ((256.0 * (sum_c2 as f64) / (len as f64)) - (len as f64)).max(0.0) as f32;

    let h_hi = crate::entropy::math::entropy_from_16(&hi_nib, len);
    let h_lo = crate::entropy::math::entropy_from_16(&lo_nib, len);
    let nibble_mutual_info = (h_hi + h_lo - shannon_h0).max(0.0);
    let _ = nf;

    EntropyProfile {
        len,
        shannon_h0,
        normalized_h0,
        finite_sample_h0,
        uniformity_score,
        collision_h2,
        min_entropy_hinf,
        chi_square,
        nibble_mutual_info,
        class_cond_h1,
        unique_bytes,
        ascii_class_mask,
    }
}

#[inline]
fn accumulate_transitions(trans: &mut [[u32; 4]; 4], data: &[u8], caseless: bool) {
    if data.len() < 2 {
        return;
    }
    let mut prev = coarse_char_class(if caseless {
        fold_ascii_byte(data[0])
    } else {
        data[0]
    });
    for &raw in &data[1..] {
        let b = if caseless { fold_ascii_byte(raw) } else { raw };
        let curr = coarse_char_class(b);
        trans[prev][curr] += 1;
        prev = curr;
    }
}

#[inline]
fn finalize_class_cond_h1(trans: &[[u32; 4]; 4]) -> f32 {
    let mut total = 0u32;
    let mut row_sums = [0u32; 4];
    for i in 0..4 {
        let s: u32 = trans[i].iter().sum();
        row_sums[i] = s;
        total += s;
    }
    if total == 0 {
        return 0.0;
    }
    let mut h_sum = 0.0f32;
    for i in 0..4 {
        let rs = row_sums[i];
        if rs <= 1 {
            continue;
        }
        let mut inner = 0.0f32;
        for &c in &trans[i] {
            if c > 1 {
                inner += c_log2_c(c);
            }
        }
        h_sum += (rs as f32) * fast_log2_u32(rs) - inner;
    }
    (h_sum / (total as f32)).clamp(0.0, 2.0)
}

#[inline]
fn compute_class_cond_h1_with_level(data: &[u8], caseless: bool, level: SimdLevel) -> f32 {
    let mut trans = [[0u32; 4]; 4];
    accumulate_transitions_with_level(&mut trans, data, caseless, level);
    finalize_class_cond_h1(&trans)
}

#[inline]
fn accumulate_transitions_with_level(
    trans: &mut [[u32; 4]; 4],
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) {
    if data.len() < 2 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && data.len() >= 65 {
            if host_has_avx512_icelake() {
                unsafe { accumulate_transitions_avx512_icelake(trans, data, caseless) };
                return;
            }
            unsafe { accumulate_transitions_avx512_bw(trans, data, caseless) };
            return;
        }
        if level >= SimdLevel::Avx2 && data.len() >= 33 {
            unsafe { accumulate_transitions_avx2(trans, data, caseless) };
            return;
        }
    }
    let _ = level;
    accumulate_transitions(trans, data, caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
unsafe fn accumulate_transitions_avx512_icelake(
    trans: &mut [[u32; 4]; 4],
    data: &[u8],
    caseless: bool,
) {
    use crate::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16, fold_ascii_avx512};
    use core::arch::x86_64::*;

    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let gt_lo_sub1 = _mm512_set1_epi8((b'a' - 1) as i8);
    let lt_lo_add1 = _mm512_set1_epi8((b'z' + 1) as i8);
    let gt_dig_sub1 = _mm512_set1_epi8((b'0' - 1) as i8);
    let lt_dig_add1 = _mm512_set1_epi8((b'9' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);
    let c_lo = _mm512_set1_epi8(0);
    let c_hi = _mm512_set1_epi8(1);
    let c_dig = _mm512_set1_epi8(2);
    let c_oth = _mm512_set1_epi8(3);

    let classify = |v: __m512i| -> __m512i {
        let m_lo = _mm512_cmpgt_epi8_mask(v, gt_lo_sub1) & _mm512_cmpgt_epi8_mask(lt_lo_add1, v);
        let m_hi = _mm512_cmpgt_epi8_mask(v, gt_a_sub1) & _mm512_cmpgt_epi8_mask(lt_z_add1, v);
        let m_dig = _mm512_cmpgt_epi8_mask(v, gt_dig_sub1) & _mm512_cmpgt_epi8_mask(lt_dig_add1, v);
        let out = _mm512_mask_blend_epi8(m_dig, c_oth, c_dig);
        let out = _mm512_mask_blend_epi8(m_hi, out, c_hi);
        _mm512_mask_blend_epi8(m_lo, out, c_lo)
    };

    let mut acc = unsafe { Hist16Acc512::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    while i + 65 <= len {
        let mut v0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let mut v1 = unsafe { _mm512_loadu_si512(ptr.add(i + 1).cast::<__m512i>()) };
        if caseless {
            v0 = unsafe { fold_ascii_avx512(v0, gt_a_sub1, lt_z_add1, bit32) };
            v1 = unsafe { fold_ascii_avx512(v1, gt_a_sub1, lt_z_add1, bit32) };
        }
        let k0 = classify(v0);
        let k1 = classify(v1);
        let pair = _mm512_or_si512(_mm512_slli_epi16(k0, 2), k1);
        unsafe { acc.push_icelake(pair, lut_lo, lut_hi) };
        i += 64;
    }
    let flat = unsafe { acc.finish_icelake() };
    for r in 0..4 {
        for c in 0..4 {
            trans[r][c] += flat[(r << 2) | c];
        }
    }
    accumulate_transitions(trans, &data[i..], caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn accumulate_transitions_avx512_bw(trans: &mut [[u32; 4]; 4], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::{Hist16Acc512, LUT_0_7_16, LUT_8_15_16, fold_ascii_avx512};
    use core::arch::x86_64::*;

    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let gt_lo_sub1 = _mm512_set1_epi8((b'a' - 1) as i8);
    let lt_lo_add1 = _mm512_set1_epi8((b'z' + 1) as i8);
    let gt_dig_sub1 = _mm512_set1_epi8((b'0' - 1) as i8);
    let lt_dig_add1 = _mm512_set1_epi8((b'9' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);
    let c_lo = _mm512_set1_epi8(0);
    let c_hi = _mm512_set1_epi8(1);
    let c_dig = _mm512_set1_epi8(2);
    let c_oth = _mm512_set1_epi8(3);

    let classify = |v: __m512i| -> __m512i {
        let m_lo = _mm512_cmpgt_epi8_mask(v, gt_lo_sub1) & _mm512_cmpgt_epi8_mask(lt_lo_add1, v);
        let m_hi = _mm512_cmpgt_epi8_mask(v, gt_a_sub1) & _mm512_cmpgt_epi8_mask(lt_z_add1, v);
        let m_dig = _mm512_cmpgt_epi8_mask(v, gt_dig_sub1) & _mm512_cmpgt_epi8_mask(lt_dig_add1, v);
        let out = _mm512_mask_blend_epi8(m_dig, c_oth, c_dig);
        let out = _mm512_mask_blend_epi8(m_hi, out, c_hi);
        _mm512_mask_blend_epi8(m_lo, out, c_lo)
    };

    let mut acc = unsafe { Hist16Acc512::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    while i + 65 <= len {
        let mut v0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        let mut v1 = unsafe { _mm512_loadu_si512(ptr.add(i + 1).cast::<__m512i>()) };
        if caseless {
            v0 = unsafe { fold_ascii_avx512(v0, gt_a_sub1, lt_z_add1, bit32) };
            v1 = unsafe { fold_ascii_avx512(v1, gt_a_sub1, lt_z_add1, bit32) };
        }
        let k0 = classify(v0);
        let k1 = classify(v1);
        let pair = _mm512_or_si512(_mm512_slli_epi16(k0, 2), k1);
        unsafe { acc.push_bw(pair, lut_lo, lut_hi) };
        i += 64;
    }
    let flat = unsafe { acc.finish_bw() };
    for r in 0..4 {
        for c in 0..4 {
            trans[r][c] += flat[(r << 2) | c];
        }
    }
    accumulate_transitions(trans, &data[i..], caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_transitions_avx2(trans: &mut [[u32; 4]; 4], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::{Hist16Acc256, LUT_0_7_16, LUT_8_15_16, fold_ascii_avx2};
    use core::arch::x86_64::*;

    let lut_lo =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
    let gt_lo_sub1 = _mm256_set1_epi8((b'a' - 1) as i8);
    let lt_lo_add1 = _mm256_set1_epi8((b'z' + 1) as i8);
    let gt_dig_sub1 = _mm256_set1_epi8((b'0' - 1) as i8);
    let lt_dig_add1 = _mm256_set1_epi8((b'9' + 1) as i8);
    let bit32 = _mm256_set1_epi8(0x20);
    let c_lo = _mm256_set1_epi8(0);
    let c_hi = _mm256_set1_epi8(1);
    let c_dig = _mm256_set1_epi8(2);
    let c_oth = _mm256_set1_epi8(3);

    let classify = |v: __m256i| -> __m256i {
        let m_lo = _mm256_and_si256(
            _mm256_cmpgt_epi8(v, gt_lo_sub1),
            _mm256_cmpgt_epi8(lt_lo_add1, v),
        );
        let m_hi = _mm256_and_si256(
            _mm256_cmpgt_epi8(v, gt_a_sub1),
            _mm256_cmpgt_epi8(lt_z_add1, v),
        );
        let m_dig = _mm256_and_si256(
            _mm256_cmpgt_epi8(v, gt_dig_sub1),
            _mm256_cmpgt_epi8(lt_dig_add1, v),
        );
        let out = _mm256_blendv_epi8(c_oth, c_dig, m_dig);
        let out = _mm256_blendv_epi8(out, c_hi, m_hi);
        _mm256_blendv_epi8(out, c_lo, m_lo)
    };

    let mut acc = unsafe { Hist16Acc256::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    while i + 33 <= len {
        let mut v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let mut v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 1).cast::<__m256i>()) };
        if caseless {
            v0 = unsafe { fold_ascii_avx2(v0, gt_a_sub1, lt_z_add1, bit32) };
            v1 = unsafe { fold_ascii_avx2(v1, gt_a_sub1, lt_z_add1, bit32) };
        }
        let k0 = classify(v0);
        let k1 = classify(v1);
        let pair = _mm256_or_si256(_mm256_slli_epi16(k0, 2), k1);
        unsafe { acc.push(pair, lut_lo, lut_hi) };
        i += 32;
    }
    let flat = unsafe { acc.finish() };
    for r in 0..4 {
        for c in 0..4 {
            trans[r][c] += flat[(r << 2) | c];
        }
    }
    accumulate_transitions(trans, &data[i..], caseless);
}

// ---------------------------------------------------------------------------
// Short-string (`len <= 64`) zero-histogram SIMD bitmask peeling kernels
// ---------------------------------------------------------------------------

#[inline]
fn short_shannon_with_level(data: &[u8], caseless: bool, level: SimdLevel) -> f32 {
    let len = data.len();
    debug_assert!((2..=64).contains(&len));

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            if len <= 16 && host_has_avx512_icelake() {
                // SAFETY: IceLake feature set checked above; `len <= 16`.
                return unsafe { short_shannon_icelake_16(data, caseless) };
            }
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
            return unsafe { short_shannon_avx512_bw(data, caseless) };
        }
        if level >= SimdLevel::Avx2 {
            // SAFETY: `level` guarantees AVX2 support.
            return unsafe { short_shannon_avx2(data, caseless) };
        }
        if level >= SimdLevel::Sse42 {
            let mut buf = [0u8; 64];
            if caseless {
                for (i, &b) in data.iter().enumerate() {
                    buf[i] = fold_ascii_byte(b);
                }
            } else {
                buf[..len].copy_from_slice(data);
            }
            return unsafe { short_shannon_sse42(&buf, len) };
        }
    }
    let _ = level;
    let mut buf = [0u8; 64];
    if caseless {
        for (i, &b) in data.iter().enumerate() {
            buf[i] = fold_ascii_byte(b);
        }
    } else {
        buf[..len].copy_from_slice(data);
    }
    short_shannon_scalar(&buf, len)
}

#[inline]
fn short_shannon_scalar(buf: &[u8; 64], len: usize) -> f32 {
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let mut eq = 0u64;
        let mut scan = rem;
        while scan != 0 {
            let j = scan.trailing_zeros() as usize;
            if buf[j] == b {
                eq |= 1u64 << j;
            }
            scan &= scan - 1;
        }
        let c = eq.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
        }
        rem &= !eq;
    }
    (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,avx512vpopcntdq")]
unsafe fn short_shannon_icelake_16(data: &[u8], caseless: bool) -> f32 {
    use core::arch::x86_64::*;
    let len = data.len();
    debug_assert!((2..=16).contains(&len));
    let mask16 = ((1u32 << len) - 1) as u16;
    let mut v128 = unsafe { _mm_maskz_loadu_epi8(mask16, data.as_ptr().cast()) };
    if caseless {
        let gt_a_sub1 = _mm_set1_epi8((b'A' - 1) as i8);
        let lt_z_add1 = _mm_set1_epi8((b'Z' + 1) as i8);
        let bit32 = _mm_set1_epi8(0x20);
        let m = _mm_cmpgt_epi8_mask(v128, gt_a_sub1) & _mm_cmpgt_epi8_mask(lt_z_add1, v128);
        v128 = _mm_mask_blend_epi8(m, v128, _mm_or_si128(v128, bit32));
    }
    let v32 = _mm512_cvtepu8_epi32(v128);
    let conf = _mm512_maskz_conflict_epi32(mask16, v32);
    if _mm512_test_epi32_mask(conf, conf) == 0 {
        return LOG2_SMALL[len];
    }
    let m_prev = _mm512_popcnt_epi32(conf);
    let delta_vec = unsafe { _mm512_loadu_ps(DELTA_C_LOG2_C_64.as_ptr()) };
    let terms = _mm512_permutexvar_ps(m_prev, delta_vec);
    let sum_cl2 = _mm512_reduce_add_ps(terms);
    (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn short_shannon_avx512_bw(data: &[u8], caseless: bool) -> f32 {
    use crate::entropy::simd_hist16::fold_ascii_avx512;
    use core::arch::x86_64::*;
    let len = data.len();
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut v = unsafe { _mm512_maskz_loadu_epi8(rem, data.as_ptr().cast()) };
    if caseless {
        let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
        let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
        let bit32 = _mm512_set1_epi8(0x20);
        v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
    }
    let first = if caseless {
        fold_ascii_byte(data[0])
    } else {
        data[0]
    };
    if _mm512_mask_cmpneq_epi8_mask(rem, v, _mm512_set1_epi8(first as i8)) == 0 {
        return 0.0;
    }
    let mut buf = [0u8; 64];
    if caseless {
        unsafe { _mm512_storeu_si512(buf.as_mut_ptr().cast::<__m512i>(), v) };
    } else {
        buf[..len].copy_from_slice(data);
    }
    let mut sum_cl2 = 0.0f32;
    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let hits = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b as i8)) & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
        }
        rem &= !hits;
    }
    (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn short_shannon_avx2(data: &[u8], caseless: bool) -> f32 {
    use crate::entropy::simd_hist16::fold_ascii_avx2;
    use core::arch::x86_64::*;
    let len = data.len();
    let mut buf = [0u8; 64];
    let mut sum_cl2 = 0.0f32;
    if len <= 32 {
        buf[..len].copy_from_slice(data);
        let mut v0 = unsafe { _mm256_loadu_si256(buf.as_ptr().cast::<__m256i>()) };
        if caseless {
            let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
            let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
            let bit32 = _mm256_set1_epi8(0x20);
            v0 = unsafe { fold_ascii_avx2(v0, gt_a_sub1, lt_z_add1, bit32) };
            unsafe { _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), v0) };
        }
        let mut rem = if len == 32 {
            u32::MAX
        } else {
            (1u32 << len) - 1
        };
        let vb0 = _mm256_set1_epi8(buf[0] as i8);
        if ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vb0)) as u32) & rem) == rem {
            return 0.0;
        }
        while rem != 0 {
            let idx = rem.trailing_zeros() as usize;
            let b = buf[idx];
            let hits = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, _mm256_set1_epi8(b as i8)))
                as u32)
                & rem;
            let c = hits.count_ones();
            if c > 1 {
                sum_cl2 += c_log2_c(c);
            }
            rem &= !hits;
        }
        return (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0);
    }

    buf[..len].copy_from_slice(data);
    let mut v0 = unsafe { _mm256_loadu_si256(buf.as_ptr().cast::<__m256i>()) };
    let mut v1 = unsafe { _mm256_loadu_si256(buf.as_ptr().add(32).cast::<__m256i>()) };
    if caseless {
        let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
        let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
        let bit32 = _mm256_set1_epi8(0x20);
        v0 = unsafe { fold_ascii_avx2(v0, gt_a_sub1, lt_z_add1, bit32) };
        v1 = unsafe { fold_ascii_avx2(v1, gt_a_sub1, lt_z_add1, bit32) };
        unsafe {
            _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), v0);
            _mm256_storeu_si256(buf.as_mut_ptr().add(32).cast::<__m256i>(), v1);
        }
    }
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let vb = _mm256_set1_epi8(b as i8);
        let m0 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vb)) as u32) as u64;
        let m1 = ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vb)) as u32) as u64) << 32;
        let hits = (m0 | m1) & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
        }
        rem &= !hits;
    }
    (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn short_shannon_sse42(buf: &[u8; 64], len: usize) -> f32 {
    use core::arch::x86_64::*;
    let p = buf.as_ptr();
    let v0 = unsafe { _mm_loadu_si128(p.cast::<__m128i>()) };
    let v1 = unsafe { _mm_loadu_si128(p.add(16).cast::<__m128i>()) };
    let v2 = unsafe { _mm_loadu_si128(p.add(32).cast::<__m128i>()) };
    let v3 = unsafe { _mm_loadu_si128(p.add(48).cast::<__m128i>()) };
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let vb = _mm_set1_epi8(buf[idx] as i8);
        let mut eq = (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, vb)) as u32) as u64;
        if len > 16 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v1, vb)) as u32) as u64) << 16;
        }
        if len > 32 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v2, vb)) as u32) as u64) << 32;
        }
        if len > 48 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v3, vb)) as u32) as u64) << 48;
        }
        let hits = eq & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
        }
        rem &= !hits;
    }
    (LOG2_SMALL[len] - sum_cl2 / (len as f32)).clamp(0.0, 8.0)
}

#[inline]
fn short_profile_with_level(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    let len = data.len();
    debug_assert!((1..=64).contains(&len));
    let mut buf = [0u8; 64];
    if caseless {
        for (i, &b) in data.iter().enumerate() {
            buf[i] = fold_ascii_byte(b);
        }
    } else {
        buf[..len].copy_from_slice(data);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support and `buf` is 64 bytes.
            return unsafe { short_profile_avx512(&buf, len) };
        }
        if level >= SimdLevel::Avx2 {
            // SAFETY: `level` guarantees AVX2 support and `buf` is 64 bytes.
            return unsafe { short_profile_avx2(&buf, len) };
        }
        if level >= SimdLevel::Sse42 {
            // SAFETY: `level` guarantees SSE4.2 support and `buf` is 64 bytes.
            return unsafe { short_profile_sse42(&buf, len) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon {
            // SAFETY: `level` guarantees NEON support and `buf` is 64 bytes.
            return unsafe { short_profile_neon(&buf, len) };
        }
    }
    let _ = level;
    short_profile_scalar(&buf, len)
}

#[inline]
fn short_profile_scalar(
    buf: &[u8; 64],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let mut eq = 0u64;
        let mut scan = rem;
        while scan != 0 {
            let j = scan.trailing_zeros() as usize;
            if buf[j] == b {
                eq |= 1u64 << j;
            }
            scan &= scan - 1;
        }
        let c = eq.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_nib[(b >> 4) as usize] += c;
        lo_nib[(b & 0x0F) as usize] += c;
        rem &= !eq;
    }

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn short_profile_sse42(
    buf: &[u8; 64],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let p = buf.as_ptr();
    // SAFETY: `buf` is always 64 bytes.
    let v0 = unsafe { _mm_loadu_si128(p.cast::<__m128i>()) };
    let v1 = unsafe { _mm_loadu_si128(p.add(16).cast::<__m128i>()) };
    let v2 = unsafe { _mm_loadu_si128(p.add(32).cast::<__m128i>()) };
    let v3 = unsafe { _mm_loadu_si128(p.add(48).cast::<__m128i>()) };

    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let vb = _mm_set1_epi8(b as i8);
        let m0 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, vb)) as u32) as u64;
        let mut eq = m0;
        if len > 16 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v1, vb)) as u32) as u64) << 16;
        }
        if len > 32 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v2, vb)) as u32) as u64) << 32;
        }
        if len > 48 {
            eq |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v3, vb)) as u32) as u64) << 48;
        }
        let hits = eq & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_nib[(b >> 4) as usize] += c;
        lo_nib[(b & 0x0F) as usize] += c;
        rem &= !hits;
    }

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn short_profile_avx2(
    buf: &[u8; 64],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let p = buf.as_ptr();
    // SAFETY: `buf` is always 64 bytes.
    let v0 = unsafe { _mm256_loadu_si256(p.cast::<__m256i>()) };
    let v1 = unsafe { _mm256_loadu_si256(p.add(32).cast::<__m256i>()) };

    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let vb = _mm256_set1_epi8(b as i8);
        let m0 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vb)) as u32) as u64;
        let eq = if len > 32 {
            m0 | (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vb)) as u32) as u64) << 32)
        } else {
            m0
        };
        let hits = eq & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_nib[(b >> 4) as usize] += c;
        lo_nib[(b & 0x0F) as usize] += c;
        rem &= !hits;
    }

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn short_profile_avx512(
    buf: &[u8; 64],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    // SAFETY: `buf` is always 64 bytes.
    let v = unsafe { _mm512_loadu_si512(buf.as_ptr().cast::<__m512i>()) };
    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let vb = _mm512_set1_epi8(b as i8);
        let hits = _mm512_cmpeq_epi8_mask(v, vb) & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_nib[(b >> 4) as usize] += c;
        lo_nib[(b & 0x0F) as usize] += c;
        rem &= !hits;
    }

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn short_profile_neon(
    buf: &[u8; 64],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use core::arch::aarch64::*;
    let p = buf.as_ptr();
    // SAFETY: `buf` is always 64 bytes.
    let v0 = unsafe { vld1q_u8(p) };
    let v1 = unsafe { vld1q_u8(p.add(16)) };
    let v2 = unsafe { vld1q_u8(p.add(32)) };
    let v3 = unsafe { vld1q_u8(p.add(48)) };
    let bit_weights: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `bit_weights` is 16 bytes.
    let weights = unsafe { vld1q_u8(bit_weights.as_ptr()) };

    let mask16 = |eq: uint8x16_t| -> u64 {
        let masked = vandq_u8(eq, weights);
        let lo = u64::from(vaddv_u8(vget_low_u8(masked)));
        let hi = u64::from(vaddv_u8(vget_high_u8(masked)));
        lo | (hi << 8)
    };

    let mut rem = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        let b = buf[idx];
        let vb = vdupq_n_u8(b);
        let mut eq = mask16(vceqq_u8(v0, vb));
        if len > 16 {
            eq |= mask16(vceqq_u8(v1, vb)) << 16;
        }
        if len > 32 {
            eq |= mask16(vceqq_u8(v2, vb)) << 32;
        }
        if len > 48 {
            eq |= mask16(vceqq_u8(v3, vb)) << 48;
        }
        let hits = eq & rem;
        let c = hits.count_ones();
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b as usize];
        hi_nib[(b >> 4) as usize] += c;
        lo_nib[(b & 0x0F) as usize] += c;
        rem &= !hits;
    }

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

// ---------------------------------------------------------------------------
// Medium/long (`len > 64`) homogeneous-block skip + 4-bank histogram kernels
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn build_histogram_with_level(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> [u32; 256] {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 512 && level >= SimdLevel::Avx2 {
            // Fast-path homogeneous prefix before zero-initializing the 8 KB bank array.
            let prefix_end = crate::flood::detect_flood_end(data, 0, caseless, level);
            if prefix_end == data.len() {
                let first = if caseless {
                    fold_ascii_byte(data[0])
                } else {
                    data[0]
                };
                let mut hist = [0u32; 256];
                hist[first as usize] = data.len() as u32;
                return hist;
            }
            let mut banks = [[0u32; 256]; 8];
            if prefix_end > 0 {
                let first = if caseless {
                    fold_ascii_byte(data[0])
                } else {
                    data[0]
                };
                banks[0][first as usize] = prefix_end as u32;
            }
            let rest = &data[prefix_end..];
            if level >= SimdLevel::Avx512Bw {
                unsafe { accum_banks8_avx512(&mut banks, rest, caseless) };
                return unsafe { merge_banks8_avx512(&banks) };
            }
            unsafe { accum_banks8_avx2(&mut banks, rest, caseless) };
            return unsafe { merge_banks8_avx2(&banks) };
        }
    }
    let mut banks = [[0u32; 256]; 4];
    accumulate_slice_into_banks(&mut banks, data, caseless, level);
    merge_banks_with_level(&banks, level)
}

#[inline(always)]
fn accum_u64_8bank(banks: &mut [[u32; 256]; 8], w: u64) {
    banks[0][(w & 0xFF) as usize] += 1;
    banks[1][((w >> 8) & 0xFF) as usize] += 1;
    banks[2][((w >> 16) & 0xFF) as usize] += 1;
    banks[3][((w >> 24) & 0xFF) as usize] += 1;
    banks[4][((w >> 32) & 0xFF) as usize] += 1;
    banks[5][((w >> 40) & 0xFF) as usize] += 1;
    banks[6][((w >> 48) & 0xFF) as usize] += 1;
    banks[7][((w >> 56) & 0xFF) as usize] += 1;
}

#[inline]
fn accum_banks8_tail(banks: &mut [[u32; 256]; 8], data: &[u8], caseless: bool) {
    let mut i = 0usize;
    let len = data.len();
    if caseless {
        while i + 8 <= len {
            banks[0][fold_ascii_byte(data[i]) as usize] += 1;
            banks[1][fold_ascii_byte(data[i + 1]) as usize] += 1;
            banks[2][fold_ascii_byte(data[i + 2]) as usize] += 1;
            banks[3][fold_ascii_byte(data[i + 3]) as usize] += 1;
            banks[4][fold_ascii_byte(data[i + 4]) as usize] += 1;
            banks[5][fold_ascii_byte(data[i + 5]) as usize] += 1;
            banks[6][fold_ascii_byte(data[i + 6]) as usize] += 1;
            banks[7][fold_ascii_byte(data[i + 7]) as usize] += 1;
            i += 8;
        }
        for &b in &data[i..] {
            banks[0][fold_ascii_byte(b) as usize] += 1;
        }
    } else {
        while i + 8 <= len {
            let w = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            accum_u64_8bank(banks, w);
            i += 8;
        }
        for &b in &data[i..] {
            banks[0][b as usize] += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_banks8_avx2(banks: &mut [[u32; 256]; 8], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::fold_ascii_avx2;
    use core::arch::x86_64::*;
    let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm256_set1_epi8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let mut v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        if caseless {
            v0 = unsafe { fold_ascii_avx2(v0, gt_a_sub1, lt_z_add1, bit32) };
            v1 = unsafe { fold_ascii_avx2(v1, gt_a_sub1, lt_z_add1, bit32) };
            let first = fold_ascii_byte(unsafe { *ptr.add(i) });
            let b0 = _mm256_set1_epi8(first as i8);
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b0))
                & _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, b0)))
                == -1i32
            {
                banks[0][first as usize] += 64;
            } else {
                // Direct register extract avoids vector-store -> scalar-load STLF stall.
                accum_u64_8bank(banks, _mm256_extract_epi64(v0, 0) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v0, 1) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v0, 2) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v0, 3) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v1, 0) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v1, 1) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v1, 2) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(v1, 3) as u64);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = _mm256_set1_epi8(first as i8);
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b0))
                & _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, b0)))
                == -1i32
            {
                banks[0][first as usize] += 64;
            } else {
                let mut o = 0usize;
                while o < 64 {
                    let w = u64::from_le_bytes(data[i + o..i + o + 8].try_into().unwrap());
                    accum_u64_8bank(banks, w);
                    o += 8;
                }
            }
        }
        i += 64;
    }
    accum_banks8_tail(banks, &data[i..], caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn accum_banks8_avx512(banks: &mut [[u32; 256]; 8], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::fold_ascii_avx512;
    use core::arch::x86_64::*;
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
            let first = fold_ascii_byte(unsafe { *ptr.add(i) });
            let b0 = _mm512_set1_epi8(first as i8);
            if _mm512_cmpneq_epi8_mask(v, b0) == 0 {
                banks[0][first as usize] += 64;
            } else {
                let lo = _mm512_castsi512_si256(v);
                let hi = _mm512_extracti64x4_epi64(v, 1);
                accum_u64_8bank(banks, _mm256_extract_epi64(lo, 0) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(lo, 1) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(lo, 2) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(lo, 3) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(hi, 0) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(hi, 1) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(hi, 2) as u64);
                accum_u64_8bank(banks, _mm256_extract_epi64(hi, 3) as u64);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = _mm512_set1_epi8(first as i8);
            if _mm512_cmpneq_epi8_mask(v, b0) == 0 {
                banks[0][first as usize] += 64;
            } else {
                let mut o = 0usize;
                while o < 64 {
                    let w = u64::from_le_bytes(data[i + o..i + o + 8].try_into().unwrap());
                    accum_u64_8bank(banks, w);
                    o += 8;
                }
            }
        }
        i += 64;
    }
    accum_banks8_tail(banks, &data[i..], caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_banks8_avx2(banks: &[[u32; 256]; 8]) -> [u32; 256] {
    use core::arch::x86_64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            let b0 = _mm256_loadu_si256(banks[0].as_ptr().add(i).cast::<__m256i>());
            let b1 = _mm256_loadu_si256(banks[1].as_ptr().add(i).cast::<__m256i>());
            let b2 = _mm256_loadu_si256(banks[2].as_ptr().add(i).cast::<__m256i>());
            let b3 = _mm256_loadu_si256(banks[3].as_ptr().add(i).cast::<__m256i>());
            let b4 = _mm256_loadu_si256(banks[4].as_ptr().add(i).cast::<__m256i>());
            let b5 = _mm256_loadu_si256(banks[5].as_ptr().add(i).cast::<__m256i>());
            let b6 = _mm256_loadu_si256(banks[6].as_ptr().add(i).cast::<__m256i>());
            let b7 = _mm256_loadu_si256(banks[7].as_ptr().add(i).cast::<__m256i>());
            let s0 = _mm256_add_epi32(_mm256_add_epi32(b0, b1), _mm256_add_epi32(b2, b3));
            let s1 = _mm256_add_epi32(_mm256_add_epi32(b4, b5), _mm256_add_epi32(b6, b7));
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_add_epi32(s0, s1),
            );
        }
        i += 8;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn merge_banks8_avx512(banks: &[[u32; 256]; 8]) -> [u32; 256] {
    use core::arch::x86_64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            let b0 = _mm512_loadu_si512(banks[0].as_ptr().add(i).cast::<__m512i>());
            let b1 = _mm512_loadu_si512(banks[1].as_ptr().add(i).cast::<__m512i>());
            let b2 = _mm512_loadu_si512(banks[2].as_ptr().add(i).cast::<__m512i>());
            let b3 = _mm512_loadu_si512(banks[3].as_ptr().add(i).cast::<__m512i>());
            let b4 = _mm512_loadu_si512(banks[4].as_ptr().add(i).cast::<__m512i>());
            let b5 = _mm512_loadu_si512(banks[5].as_ptr().add(i).cast::<__m512i>());
            let b6 = _mm512_loadu_si512(banks[6].as_ptr().add(i).cast::<__m512i>());
            let b7 = _mm512_loadu_si512(banks[7].as_ptr().add(i).cast::<__m512i>());
            let s0 = _mm512_add_epi32(_mm512_add_epi32(b0, b1), _mm512_add_epi32(b2, b3));
            let s1 = _mm512_add_epi32(_mm512_add_epi32(b4, b5), _mm512_add_epi32(b6, b7));
            _mm512_storeu_si512(
                out.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_add_epi32(s0, s1),
            );
        }
        i += 16;
    }
    out
}

#[inline]
pub(crate) fn accumulate_slice_into_banks(
    banks: &mut [[u32; 256]; 4],
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) {
    if data.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && data.len() >= 64 {
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
            unsafe { accum_banks_avx512(banks, data, caseless) };
            return;
        }
        if level >= SimdLevel::Avx2 && data.len() >= 64 {
            // SAFETY: `level` guarantees AVX2 support.
            unsafe { accum_banks_avx2(banks, data, caseless) };
            return;
        }
        if level >= SimdLevel::Sse42 && data.len() >= 64 {
            // SAFETY: `level` guarantees SSE4.2 support.
            unsafe { accum_banks_sse42(banks, data, caseless) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon && data.len() >= 64 {
            // SAFETY: `level` guarantees NEON support.
            unsafe { accum_banks_neon(banks, data, caseless) };
            return;
        }
    }
    let _ = level;
    accum_banks_scalar(banks, data, caseless);
}

#[inline]
fn accum_chunk64_striped(banks: &mut [[u32; 256]; 4], chunk: &[u8; 64]) {
    let mut o = 0usize;
    while o < 64 {
        let w = u64::from_le_bytes(chunk[o..o + 8].try_into().unwrap());
        banks[0][(w & 0xFF) as usize] += 1;
        banks[1][((w >> 8) & 0xFF) as usize] += 1;
        banks[2][((w >> 16) & 0xFF) as usize] += 1;
        banks[3][((w >> 24) & 0xFF) as usize] += 1;
        banks[0][((w >> 32) & 0xFF) as usize] += 1;
        banks[1][((w >> 40) & 0xFF) as usize] += 1;
        banks[2][((w >> 48) & 0xFF) as usize] += 1;
        banks[3][((w >> 56) & 0xFF) as usize] += 1;
        o += 8;
    }
}

#[inline]
fn accum_banks_scalar(banks: &mut [[u32; 256]; 4], data: &[u8], caseless: bool) {
    let mut i = 0usize;
    let len = data.len();
    if caseless {
        while i + 8 <= len {
            banks[0][fold_ascii_byte(data[i]) as usize] += 1;
            banks[1][fold_ascii_byte(data[i + 1]) as usize] += 1;
            banks[2][fold_ascii_byte(data[i + 2]) as usize] += 1;
            banks[3][fold_ascii_byte(data[i + 3]) as usize] += 1;
            banks[0][fold_ascii_byte(data[i + 4]) as usize] += 1;
            banks[1][fold_ascii_byte(data[i + 5]) as usize] += 1;
            banks[2][fold_ascii_byte(data[i + 6]) as usize] += 1;
            banks[3][fold_ascii_byte(data[i + 7]) as usize] += 1;
            i += 8;
        }
        for &b in &data[i..] {
            banks[0][fold_ascii_byte(b) as usize] += 1;
        }
    } else {
        while i + 8 <= len {
            let w = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            banks[0][(w & 0xFF) as usize] += 1;
            banks[1][((w >> 8) & 0xFF) as usize] += 1;
            banks[2][((w >> 16) & 0xFF) as usize] += 1;
            banks[3][((w >> 24) & 0xFF) as usize] += 1;
            banks[0][((w >> 32) & 0xFF) as usize] += 1;
            banks[1][((w >> 40) & 0xFF) as usize] += 1;
            banks[2][((w >> 48) & 0xFF) as usize] += 1;
            banks[3][((w >> 56) & 0xFF) as usize] += 1;
            i += 8;
        }
        for &b in &data[i..] {
            banks[0][b as usize] += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn accum_banks_sse42(banks: &mut [[u32; 256]; 4], data: &[u8], caseless: bool) {
    use core::arch::x86_64::*;
    let gt_a_sub1 = _mm_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm_set1_epi8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    let mut folded = [0u8; 64];

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v0 = unsafe { _mm_loadu_si128(ptr.add(i).cast::<__m128i>()) };
        let mut v1 = unsafe { _mm_loadu_si128(ptr.add(i + 16).cast::<__m128i>()) };
        let mut v2 = unsafe { _mm_loadu_si128(ptr.add(i + 32).cast::<__m128i>()) };
        let mut v3 = unsafe { _mm_loadu_si128(ptr.add(i + 48).cast::<__m128i>()) };
        if caseless {
            let fold = |v: __m128i| -> __m128i {
                let m = _mm_and_si128(_mm_cmpgt_epi8(v, gt_a_sub1), _mm_cmpgt_epi8(lt_z_add1, v));
                _mm_or_si128(v, _mm_and_si128(m, bit32))
            };
            v0 = fold(v0);
            v1 = fold(v1);
            v2 = fold(v2);
            v3 = fold(v3);
            // SAFETY: `folded` is 64 bytes.
            unsafe {
                _mm_storeu_si128(folded.as_mut_ptr().cast::<__m128i>(), v0);
                _mm_storeu_si128(folded.as_mut_ptr().add(16).cast::<__m128i>(), v1);
                _mm_storeu_si128(folded.as_mut_ptr().add(32).cast::<__m128i>(), v2);
                _mm_storeu_si128(folded.as_mut_ptr().add(48).cast::<__m128i>(), v3);
            }
            let b0 = _mm_set1_epi8(folded[0] as i8);
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v1, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v2, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v3, b0)))
                == 0xFFFF
            {
                banks[0][folded[0] as usize] += 64;
            } else {
                accum_chunk64_striped(banks, &folded);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = _mm_set1_epi8(first as i8);
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v1, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v2, b0))
                & _mm_movemask_epi8(_mm_cmpeq_epi8(v3, b0)))
                == 0xFFFF
            {
                banks[0][first as usize] += 64;
            } else {
                let chunk: &[u8; 64] = data[i..i + 64].try_into().unwrap();
                accum_chunk64_striped(banks, chunk);
            }
        }
        i += 64;
    }
    accum_banks_scalar(banks, &data[i..], caseless);
}

#[inline(always)]
fn accum_u64_4bank(banks: &mut [[u32; 256]; 4], w: u64) {
    banks[0][(w & 0xFF) as usize] += 1;
    banks[1][((w >> 8) & 0xFF) as usize] += 1;
    banks[2][((w >> 16) & 0xFF) as usize] += 1;
    banks[3][((w >> 24) & 0xFF) as usize] += 1;
    banks[0][((w >> 32) & 0xFF) as usize] += 1;
    banks[1][((w >> 40) & 0xFF) as usize] += 1;
    banks[2][((w >> 48) & 0xFF) as usize] += 1;
    banks[3][((w >> 56) & 0xFF) as usize] += 1;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_banks_avx2(banks: &mut [[u32; 256]; 4], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::fold_ascii_avx2;
    use core::arch::x86_64::*;
    let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm256_set1_epi8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let mut v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        if caseless {
            v0 = unsafe { fold_ascii_avx2(v0, gt_a_sub1, lt_z_add1, bit32) };
            v1 = unsafe { fold_ascii_avx2(v1, gt_a_sub1, lt_z_add1, bit32) };
            let first = fold_ascii_byte(unsafe { *ptr.add(i) });
            let b0 = _mm256_set1_epi8(first as i8);
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b0))
                & _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, b0)))
                == -1i32
            {
                banks[0][first as usize] += 64;
            } else {
                accum_u64_4bank(banks, _mm256_extract_epi64(v0, 0) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v0, 1) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v0, 2) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v0, 3) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v1, 0) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v1, 1) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v1, 2) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(v1, 3) as u64);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = _mm256_set1_epi8(first as i8);
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b0))
                & _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, b0)))
                == -1i32
            {
                banks[0][first as usize] += 64;
            } else {
                let chunk: &[u8; 64] = data[i..i + 64].try_into().unwrap();
                accum_chunk64_striped(banks, chunk);
            }
        }
        i += 64;
    }
    accum_banks_scalar(banks, &data[i..], caseless);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn accum_banks_avx512(banks: &mut [[u32; 256]; 4], data: &[u8], caseless: bool) {
    use crate::entropy::simd_hist16::fold_ascii_avx512;
    use core::arch::x86_64::*;
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
            let first = fold_ascii_byte(unsafe { *ptr.add(i) });
            let b0 = _mm512_set1_epi8(first as i8);
            if _mm512_cmpneq_epi8_mask(v, b0) == 0 {
                banks[0][first as usize] += 64;
            } else {
                let lo = _mm512_castsi512_si256(v);
                let hi = _mm512_extracti64x4_epi64(v, 1);
                accum_u64_4bank(banks, _mm256_extract_epi64(lo, 0) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(lo, 1) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(lo, 2) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(lo, 3) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(hi, 0) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(hi, 1) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(hi, 2) as u64);
                accum_u64_4bank(banks, _mm256_extract_epi64(hi, 3) as u64);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = _mm512_set1_epi8(first as i8);
            if _mm512_cmpneq_epi8_mask(v, b0) == 0 {
                banks[0][first as usize] += 64;
            } else {
                let chunk: &[u8; 64] = data[i..i + 64].try_into().unwrap();
                accum_chunk64_striped(banks, chunk);
            }
        }
        i += 64;
    }
    accum_banks_scalar(banks, &data[i..], caseless);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accum_banks_neon(banks: &mut [[u32; 256]; 4], data: &[u8], caseless: bool) {
    use core::arch::aarch64::*;
    let va = vdupq_n_u8(b'A');
    let vz = vdupq_n_u8(b'Z');
    let bit32 = vdupq_n_u8(0x20);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;
    let mut folded = [0u8; 64];

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v0 = unsafe { vld1q_u8(ptr.add(i)) };
        let mut v1 = unsafe { vld1q_u8(ptr.add(i + 16)) };
        let mut v2 = unsafe { vld1q_u8(ptr.add(i + 32)) };
        let mut v3 = unsafe { vld1q_u8(ptr.add(i + 48)) };
        if caseless {
            let fold = |v: uint8x16_t| -> uint8x16_t {
                let m = vandq_u8(vcgeq_u8(v, va), vcleq_u8(v, vz));
                vorrq_u8(v, vandq_u8(m, bit32))
            };
            v0 = fold(v0);
            v1 = fold(v1);
            v2 = fold(v2);
            v3 = fold(v3);
            // SAFETY: `folded` is 64 bytes.
            unsafe {
                vst1q_u8(folded.as_mut_ptr(), v0);
                vst1q_u8(folded.as_mut_ptr().add(16), v1);
                vst1q_u8(folded.as_mut_ptr().add(32), v2);
                vst1q_u8(folded.as_mut_ptr().add(48), v3);
            }
            let b0 = vdupq_n_u8(folded[0]);
            let all_eq = vandq_u8(
                vandq_u8(vceqq_u8(v0, b0), vceqq_u8(v1, b0)),
                vandq_u8(vceqq_u8(v2, b0), vceqq_u8(v3, b0)),
            );
            if vminvq_u8(all_eq) != 0 {
                banks[0][folded[0] as usize] += 64;
            } else {
                accum_chunk64_striped(banks, &folded);
            }
        } else {
            let first = unsafe { *ptr.add(i) };
            let b0 = vdupq_n_u8(first);
            let all_eq = vandq_u8(
                vandq_u8(vceqq_u8(v0, b0), vceqq_u8(v1, b0)),
                vandq_u8(vceqq_u8(v2, b0), vceqq_u8(v3, b0)),
            );
            if vminvq_u8(all_eq) != 0 {
                banks[0][first as usize] += 64;
            } else {
                let chunk: &[u8; 64] = data[i..i + 64].try_into().unwrap();
                accum_chunk64_striped(banks, chunk);
            }
        }
        i += 64;
    }
    accum_banks_scalar(banks, &data[i..], caseless);
}

#[inline]
pub(crate) fn merge_banks_with_level(banks: &[[u32; 256]; 4], level: SimdLevel) -> [u32; 256] {
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
            return unsafe { merge_banks_avx512(banks) };
        }
        if level >= SimdLevel::Avx2 {
            // SAFETY: `level` guarantees AVX2 support.
            return unsafe { merge_banks_avx2(banks) };
        }
        if level >= SimdLevel::Sse42 {
            // SAFETY: `level` guarantees SSE4.2 support.
            return unsafe { merge_banks_sse42(banks) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon {
            // SAFETY: `level` guarantees NEON support.
            return unsafe { merge_banks_neon(banks) };
        }
    }
    let _ = level;
    let mut out = [0u32; 256];
    for i in 0..256 {
        out[i] = banks[0][i] + banks[1][i] + banks[2][i] + banks[3][i];
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn merge_banks_sse42(banks: &[[u32; 256]; 4]) -> [u32; 256] {
    use core::arch::x86_64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = _mm_loadu_si128(banks[0].as_ptr().add(i).cast::<__m128i>());
            let b = _mm_loadu_si128(banks[1].as_ptr().add(i).cast::<__m128i>());
            let c = _mm_loadu_si128(banks[2].as_ptr().add(i).cast::<__m128i>());
            let d = _mm_loadu_si128(banks[3].as_ptr().add(i).cast::<__m128i>());
            let s = _mm_add_epi32(_mm_add_epi32(a, b), _mm_add_epi32(c, d));
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), s);
        }
        i += 4;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_banks_avx2(banks: &[[u32; 256]; 4]) -> [u32; 256] {
    use core::arch::x86_64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 8 <= 256`.
        unsafe {
            let a = _mm256_loadu_si256(banks[0].as_ptr().add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(banks[1].as_ptr().add(i).cast::<__m256i>());
            let c = _mm256_loadu_si256(banks[2].as_ptr().add(i).cast::<__m256i>());
            let d = _mm256_loadu_si256(banks[3].as_ptr().add(i).cast::<__m256i>());
            let s = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), s);
        }
        i += 8;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn merge_banks_avx512(banks: &[[u32; 256]; 4]) -> [u32; 256] {
    use core::arch::x86_64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 16 <= 256`.
        unsafe {
            let a = _mm512_loadu_si512(banks[0].as_ptr().add(i).cast::<__m512i>());
            let b = _mm512_loadu_si512(banks[1].as_ptr().add(i).cast::<__m512i>());
            let c = _mm512_loadu_si512(banks[2].as_ptr().add(i).cast::<__m512i>());
            let d = _mm512_loadu_si512(banks[3].as_ptr().add(i).cast::<__m512i>());
            let s = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d));
            _mm512_storeu_si512(out.as_mut_ptr().add(i).cast::<__m512i>(), s);
        }
        i += 16;
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn merge_banks_neon(banks: &[[u32; 256]; 4]) -> [u32; 256] {
    use core::arch::aarch64::*;
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = vld1q_u32(banks[0].as_ptr().add(i));
            let b = vld1q_u32(banks[1].as_ptr().add(i));
            let c = vld1q_u32(banks[2].as_ptr().add(i));
            let d = vld1q_u32(banks[3].as_ptr().add(i));
            let s = vaddq_u32(vaddq_u32(a, b), vaddq_u32(c, d));
            vst1q_u32(out.as_mut_ptr().add(i), s);
        }
        i += 4;
    }
    out
}

#[inline]
pub(crate) fn reduce_shannon_with_level(hist: &[u32; 256], len: usize, level: SimdLevel) -> f32 {
    if len <= 1 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if len < (1usize << 31) {
            if level >= SimdLevel::Avx512Bw {
                // SAFETY: `level` guarantees AVX-512F support.
                return unsafe { reduce_shannon_avx512(hist, len) };
            }
            if level >= SimdLevel::Avx2 {
                // SAFETY: `level` guarantees AVX2 support.
                return unsafe { reduce_shannon_avx2(hist, len) };
            }
        }
    }
    let _ = level;
    reduce_shannon_scalar(hist, len)
}

#[inline]
fn reduce_shannon_scalar(hist: &[u32; 256], len: usize) -> f32 {
    let mut sum = 0.0f32;
    for &c in hist {
        if c > 1 {
            sum += c_log2_c(c);
        }
    }
    let log2_n = if len <= u32::MAX as usize {
        fast_log2_u32(len as u32)
    } else {
        fast_log2_f32(len as f32)
    };
    (log2_n - sum / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn reduce_shannon_avx512(hist: &[u32; 256], len: usize) -> f32 {
    use crate::entropy::simd_hist16::fast_log2_ps_avx512;
    use core::arch::x86_64::*;
    let one_i = _mm512_set1_epi32(1);
    let one_f = _mm512_set1_ps(1.0);
    let mut sum_v = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        let v = unsafe { _mm512_loadu_si512(hist.as_ptr().add(i).cast::<__m512i>()) };
        let gt1 = _mm512_cmpgt_epi32_mask(v, one_i);
        if gt1 != 0 {
            let cf = _mm512_cvtepi32_ps(v);
            let safe_cf = _mm512_mask_blend_ps(gt1, one_f, cf);
            let lg = unsafe { fast_log2_ps_avx512(safe_cf) };
            sum_v = _mm512_mask_add_ps(sum_v, gt1, sum_v, _mm512_mul_ps(cf, lg));
        }
        i += 16;
    }
    let sum = _mm512_reduce_add_ps(sum_v);
    (fast_log2_u32(len as u32) - sum / (len as f32)).clamp(0.0, 8.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_shannon_avx2(hist: &[u32; 256], len: usize) -> f32 {
    use crate::entropy::simd_hist16::fast_log2_ps_avx2;
    use core::arch::x86_64::*;
    let one_i = _mm256_set1_epi32(1);
    let one_f = _mm256_set1_ps(1.0);
    let mut sum_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        let v = unsafe { _mm256_loadu_si256(hist.as_ptr().add(i).cast::<__m256i>()) };
        let gt1 = _mm256_cmpgt_epi32(v, one_i);
        if _mm256_testz_si256(gt1, gt1) == 0 {
            let gt1_ps = _mm256_castsi256_ps(gt1);
            let cf = _mm256_cvtepi32_ps(v);
            let safe_cf = _mm256_blendv_ps(one_f, cf, gt1_ps);
            let lg = unsafe { fast_log2_ps_avx2(safe_cf) };
            let term = _mm256_and_ps(gt1_ps, _mm256_mul_ps(cf, lg));
            sum_v = _mm256_add_ps(sum_v, term);
        }
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum_v) };
    let sum = (lanes[0] + lanes[1])
        + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5])
        + (lanes[6] + lanes[7]);
    (fast_log2_u32(len as u32) - sum / (len as f32)).clamp(0.0, 8.0)
}

#[inline]
pub(crate) fn reduce_profile_from_hist(
    hist: &[u32; 256],
    len: usize,
    level: SimdLevel,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if len < (1usize << 31) {
            if level >= SimdLevel::Avx512Bw {
                return unsafe { reduce_profile_from_hist_avx512(hist, len) };
            }
            if level >= SimdLevel::Avx2 {
                return unsafe { reduce_profile_from_hist_avx2(hist, len) };
            }
        }
    }
    let _ = level;
    reduce_profile_from_hist_scalar(hist, len)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn reduce_profile_from_hist_avx512(
    hist: &[u32; 256],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use crate::entropy::simd_hist16::fast_log2_ps_avx512;
    use core::arch::x86_64::*;

    let zero_i = _mm512_setzero_si512();
    let one_i = _mm512_set1_epi32(1);
    let one_f = _mm512_set1_ps(1.0);
    let mut sum_cl2_v = _mm512_setzero_ps();
    let mut sum_c2_v = zero_i;
    let mut max_c_v = zero_i;
    let mut sum_ch = 0.0f32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    let mut i = 0usize;
    while i < 256 {
        let v = unsafe { _mm512_loadu_si512(hist.as_ptr().add(i).cast::<__m512i>()) };
        let gt0 = _mm512_cmpgt_epi32_mask(v, zero_i);
        if gt0 != 0 {
            unique += gt0.count_ones() as u16;
            max_c_v = _mm512_max_epu32(max_c_v, v);
            let sq_even = _mm512_mul_epu32(v, v);
            let v_odd = _mm512_srli_epi64(v, 32);
            let sq_odd = _mm512_mul_epu32(v_odd, v_odd);
            sum_c2_v = _mm512_add_epi64(sum_c2_v, _mm512_add_epi64(sq_even, sq_odd));

            let mut m0 = gt0;
            while m0 != 0 {
                let lane = m0.trailing_zeros() as usize;
                let b = i + lane;
                let c = hist[b];
                class_mask |= ASCII_CLASS_LUT[b];
                hi_nib[b >> 4] += c;
                lo_nib[b & 0x0F] += c;
                m0 &= m0 - 1;
            }

            let gt1 = _mm512_cmpgt_epi32_mask(v, one_i);
            if gt1 != 0 {
                let cf = _mm512_cvtepi32_ps(v);
                let safe_cf = _mm512_mask_blend_ps(gt1, one_f, cf);
                let lg = unsafe { fast_log2_ps_avx512(safe_cf) };
                sum_cl2_v = _mm512_mask_add_ps(sum_cl2_v, gt1, sum_cl2_v, _mm512_mul_ps(cf, lg));

                let mut m1 = gt1;
                while m1 != 0 {
                    let lane = m1.trailing_zeros() as usize;
                    sum_ch += c_harmonic_div_ln2(hist[i + lane]);
                    m1 &= m1 - 1;
                }
            }
        }
        i += 16;
    }

    let sum_cl2 = _mm512_reduce_add_ps(sum_cl2_v);
    let mut sq_lanes = [0u64; 8];
    unsafe { _mm512_storeu_si512(sq_lanes.as_mut_ptr().cast::<__m512i>(), sum_c2_v) };
    let sum_c2: u64 = sq_lanes.iter().sum();
    let max_c = _mm512_reduce_max_epu32(max_c_v);

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_profile_from_hist_avx2(
    hist: &[u32; 256],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    use crate::entropy::simd_hist16::fast_log2_ps_avx2;
    use core::arch::x86_64::*;

    let zero_i = _mm256_setzero_si256();
    let one_i = _mm256_set1_epi32(1);
    let one_f = _mm256_set1_ps(1.0);
    let mut sum_cl2_v = _mm256_setzero_ps();
    let mut sum_c2_v = zero_i;
    let mut max_c_v = zero_i;
    let mut sum_ch = 0.0f32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    let mut i = 0usize;
    while i < 256 {
        let v = unsafe { _mm256_loadu_si256(hist.as_ptr().add(i).cast::<__m256i>()) };
        let gt0 = _mm256_cmpgt_epi32(v, zero_i);
        let mut m0 = (_mm256_movemask_ps(_mm256_castsi256_ps(gt0)) as u32) & 0xFF;
        if m0 != 0 {
            unique += m0.count_ones() as u16;
            max_c_v = _mm256_max_epu32(max_c_v, v);
            let sq_even = _mm256_mul_epu32(v, v);
            let v_odd = _mm256_srli_epi64(v, 32);
            let sq_odd = _mm256_mul_epu32(v_odd, v_odd);
            sum_c2_v = _mm256_add_epi64(sum_c2_v, _mm256_add_epi64(sq_even, sq_odd));

            while m0 != 0 {
                let lane = m0.trailing_zeros() as usize;
                let b = i + lane;
                let c = hist[b];
                class_mask |= ASCII_CLASS_LUT[b];
                hi_nib[b >> 4] += c;
                lo_nib[b & 0x0F] += c;
                m0 &= m0 - 1;
            }

            let gt1 = _mm256_cmpgt_epi32(v, one_i);
            let mut m1 = (_mm256_movemask_ps(_mm256_castsi256_ps(gt1)) as u32) & 0xFF;
            if m1 != 0 {
                let gt1_ps = _mm256_castsi256_ps(gt1);
                let cf = _mm256_cvtepi32_ps(v);
                let safe_cf = _mm256_blendv_ps(one_f, cf, gt1_ps);
                let lg = unsafe { fast_log2_ps_avx2(safe_cf) };
                sum_cl2_v = _mm256_add_ps(sum_cl2_v, _mm256_and_ps(gt1_ps, _mm256_mul_ps(cf, lg)));

                while m1 != 0 {
                    let lane = m1.trailing_zeros() as usize;
                    sum_ch += c_harmonic_div_ln2(hist[i + lane]);
                    m1 &= m1 - 1;
                }
            }
        }
        i += 8;
    }

    let mut cl2_lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(cl2_lanes.as_mut_ptr(), sum_cl2_v) };
    let sum_cl2 = (cl2_lanes[0] + cl2_lanes[1])
        + (cl2_lanes[2] + cl2_lanes[3])
        + (cl2_lanes[4] + cl2_lanes[5])
        + (cl2_lanes[6] + cl2_lanes[7]);

    let mut sq_lanes = [0u64; 4];
    unsafe { _mm256_storeu_si256(sq_lanes.as_mut_ptr().cast::<__m256i>(), sum_c2_v) };
    let sum_c2 = sq_lanes[0] + sq_lanes[1] + sq_lanes[2] + sq_lanes[3];

    let mut max_lanes = [0u32; 8];
    unsafe { _mm256_storeu_si256(max_lanes.as_mut_ptr().cast::<__m256i>(), max_c_v) };
    let max_c = max_lanes.into_iter().max().unwrap_or(0);

    let nf = len as f32;
    let h0 = (fast_log2_u32(len as u32) - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0);
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}

#[inline]
fn reduce_profile_from_hist_scalar(
    hist: &[u32; 256],
    len: usize,
) -> (f32, f32, u64, u32, u16, u8, [u32; 16], [u32; 16]) {
    let mut sum_cl2 = 0.0f32;
    let mut sum_ch = 0.0f32;
    let mut sum_c2 = 0u64;
    let mut max_c = 0u32;
    let mut unique = 0u16;
    let mut class_mask = 0u8;
    let mut hi_nib = [0u32; 16];
    let mut lo_nib = [0u32; 16];

    for (b, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        unique += 1;
        class_mask |= ASCII_CLASS_LUT[b];
        hi_nib[b >> 4] += c;
        lo_nib[b & 0x0F] += c;
        sum_c2 += u64::from(c) * u64::from(c);
        if c > max_c {
            max_c = c;
        }
        if c > 1 {
            sum_cl2 += c_log2_c(c);
            sum_ch += c_harmonic_div_ln2(c);
        }
    }

    let nf = len as f32;
    let log2_n = if len <= u32::MAX as usize {
        fast_log2_u32(len as u32)
    } else {
        fast_log2_f32(len as f32)
    };
    let h0 = (log2_n - sum_cl2 / nf).clamp(0.0, 8.0);
    let h_psi = if len <= u32::MAX as usize {
        (harmonic_div_ln2(len as u32) - sum_ch / nf).clamp(0.0, 8.0)
    } else {
        h0
    };
    (h0, h_psi, sum_c2, max_c, unique, class_mask, hi_nib, lo_nib)
}
