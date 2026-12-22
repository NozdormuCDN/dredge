//! High-speed entropy engine, `tau = 8` synchronizing-set structural complexity estimator,
//! and re-exported SIMD primitives from [`dredge_simd::entropy`].

pub use dredge_simd::entropy::*;

use crate::lit::sync::{SYNC_KEY_LEN, sync_scan_blocks};
use dredge_simd::{SimdLevel, effective_simd_level, host_platform};

/// Output of [`sync_structural_complexity`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SyncComplexityReport {
    pub len: usize,
    pub total_sync_anchors: u32,
    pub distinct_sync_anchors: u32,
    /// `distinct_sync_anchors / total_sync_anchors` in `[0.0, 1.0]` (`0.0` when no anchors).
    pub uniqueness_ratio: f32,
    /// Normalized substring-complexity proxy `delta_tau` scaled by `tau = 8`.
    pub delta_proxy: f32,
    /// Strong 64-bit hash of the first observed 16-byte synchronizing window (for replay checks).
    pub first_anchor_hash: Option<u64>,
    /// Byte offset of the first observed synchronizing window.
    pub first_anchor_offset: u32,
}

/// 7-op branchless SWAR ASCII uppercase-to-lowercase fold (`A..=Z -> a..=z`).
///
/// Safe against inter-byte carry because `w7` clears every MSB before adding `0x3F` / `0x25`
/// (`0x7F + 0x3F = 0xBE < 0x100`).
#[inline(always)]
const fn fold_ascii_u64(w: u64) -> u64 {
    let w7 = w & 0x7F7F_7F7F_7F7F_7F7F;
    let ascii = !w & 0x8080_8080_8080_8080;
    let ge_a = w7.wrapping_add(0x3F3F_3F3F_3F3F_3F3F) & 0x8080_8080_8080_8080;
    let gt_z = w7.wrapping_add(0x2525_2525_2525_2525) & 0x8080_8080_8080_8080;
    w | ((ascii & ge_a & !gt_z) >> 2)
}

#[inline]
fn hash_sync_window_16(win: &[u8], caseless: bool) -> u64 {
    let mut w0 = u64::from_le_bytes(win[0..8].try_into().unwrap());
    let mut w1 = u64::from_le_bytes(win[8..16].try_into().unwrap());
    if caseless {
        w0 = fold_ascii_u64(w0);
        w1 = fold_ascii_u64(w1);
    }
    const K1: u64 = 0x9E37_79B9_7F4A_7C15;
    const K2: u64 = 0xBF58_476D_1CE4_E5B9;
    let prod = u128::from(w0 ^ K1) * u128::from(w1 ^ K2);
    let mut h = (prod as u64) ^ ((prod >> 64) as u64);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[repr(C, align(64))]
struct AlignedExact64([u64; 64]);

#[inline]
fn exact_contains_u64(exact: &[u64; 64], len: usize, target: u64, level: SimdLevel) -> bool {
    if len == 0 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            return unsafe { exact_contains_avx512(exact, len, target) };
        }
        if level >= SimdLevel::Avx2 {
            return unsafe { exact_contains_avx2(exact, len, target) };
        }
    }
    let _ = level;
    for &k in &exact[..len] {
        if k == target {
            return true;
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn exact_contains_avx512(exact: &[u64; 64], len: usize, target: u64) -> bool {
    use core::arch::x86_64::*;
    let vt = _mm512_set1_epi64(target as i64);
    let p = exact.as_ptr();
    let mut i = 0usize;
    while i < len {
        let v = unsafe { _mm512_load_si512(p.add(i).cast::<__m512i>()) };
        let m = _mm512_cmpeq_epi64_mask(v, vt);
        let rem = len - i;
        let valid = if rem >= 8 { 0xFF } else { (1u8 << rem) - 1 };
        if (m & valid) != 0 {
            return true;
        }
        i += 8;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exact_contains_avx2(exact: &[u64; 64], len: usize, target: u64) -> bool {
    use core::arch::x86_64::*;
    let vt = _mm256_set1_epi64x(target as i64);
    let p = exact.as_ptr();
    let mut i = 0usize;
    while i < len {
        let v = unsafe { _mm256_load_si256(p.add(i).cast::<__m256i>()) };
        let eq = _mm256_cmpeq_epi64(v, vt);
        let m = (_mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32) & 0x0F;
        let rem = len - i;
        let valid = if rem >= 4 { 0x0F } else { (1u32 << rem) - 1 };
        if (m & valid) != 0 {
            return true;
        }
        i += 4;
    }
    false
}

/// Estimates distinct-anchor structural complexity (`delta_tau`) over `data` by reusing
/// `dredge`'s `tau = 8` SIMD string synchronizing set kernel (`sync_mask_block`).
///
/// Defeats adversarial first-order entropy spoofing such as repeated `0x00..=0xFF` permutations
/// (`H_0 = 8.0`, `uniqueness_ratio ~ 0.005`) and repeated JSON/XML template floods.
///
/// Uses a zero-heap dual-tier stack tracker: exact deduplication up to 64 distinct anchors
/// seamlessly transitioning to a 256-register HyperLogLog sketch (`256 B` stack).
#[inline]
#[must_use]
pub fn sync_structural_complexity(data: &[u8], caseless: bool) -> SyncComplexityReport {
    sync_structural_complexity_with_level(data, caseless, host_platform().simd_level)
}

/// Same as [`sync_structural_complexity`] with an explicit runtime [`SimdLevel`].
#[must_use]
pub fn sync_structural_complexity_with_level(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> SyncComplexityReport {
    let len = data.len();
    if len < SYNC_KEY_LEN {
        return SyncComplexityReport {
            len,
            ..SyncComplexityReport::default()
        };
    }

    let eff = effective_simd_level(level);
    let valid_starts = len - SYNC_KEY_LEN + 1;
    let mut total_anchors = 0u32;
    let mut first_anchor_hash: Option<u64> = None;
    let mut first_anchor_offset = 0u32;

    // Exact tier for the first 64 distinct anchors (zero variance on small/medium packets).
    let mut exact = AlignedExact64([0u64; 64]);
    let mut exact_len = 0usize;
    let mut overflowed = false;

    // 256-bucket HyperLogLog sketch (`m = 256`, `alpha_m = 0.71827`).
    let mut hll = [0u8; 256];

    #[inline(always)]
    fn hll_update(hll: &mut [u8; 256], h: u64) {
        let bucket = (h >> 56) as usize;
        let rem = (h << 8) | 0x80; // guarantee rank <= 57
        let rank = (rem.leading_zeros() as u8).saturating_add(1);
        if rank > hll[bucket] {
            hll[bucket] = rank;
        }
    }

    sync_scan_blocks(data, valid_starts, eff, |base, mut mask| {
        if overflowed {
            // Fast steady-state HLL path: 4-way interleaved scalar `u128` hash ILP.
            total_anchors = total_anchors.saturating_add(mask.count_ones());
            if caseless {
                while mask.count_ones() >= 4 {
                    let p0 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p1 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p2 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p3 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let h0 = hash_sync_window_16(&data[p0..p0 + SYNC_KEY_LEN], true);
                    let h1 = hash_sync_window_16(&data[p1..p1 + SYNC_KEY_LEN], true);
                    let h2 = hash_sync_window_16(&data[p2..p2 + SYNC_KEY_LEN], true);
                    let h3 = hash_sync_window_16(&data[p3..p3 + SYNC_KEY_LEN], true);
                    hll_update(&mut hll, h0);
                    hll_update(&mut hll, h1);
                    hll_update(&mut hll, h2);
                    hll_update(&mut hll, h3);
                }
            } else {
                while mask.count_ones() >= 4 {
                    let p0 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p1 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p2 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let p3 = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let h0 = hash_sync_window_16(&data[p0..p0 + SYNC_KEY_LEN], false);
                    let h1 = hash_sync_window_16(&data[p1..p1 + SYNC_KEY_LEN], false);
                    let h2 = hash_sync_window_16(&data[p2..p2 + SYNC_KEY_LEN], false);
                    let h3 = hash_sync_window_16(&data[p3..p3 + SYNC_KEY_LEN], false);
                    hll_update(&mut hll, h0);
                    hll_update(&mut hll, h1);
                    hll_update(&mut hll, h2);
                    hll_update(&mut hll, h3);
                }
            }
            while mask != 0 {
                let pos = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let h = hash_sync_window_16(&data[pos..pos + SYNC_KEY_LEN], caseless);
                hll_update(&mut hll, h);
            }
            return;
        }

        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let pos = base + bit;
            mask &= mask - 1;
            if pos + SYNC_KEY_LEN > len {
                break;
            }
            let h = hash_sync_window_16(&data[pos..pos + SYNC_KEY_LEN], caseless);
            if first_anchor_hash.is_none() {
                first_anchor_hash = Some(h);
                first_anchor_offset = pos.min(u32::MAX as usize) as u32;
            }
            total_anchors = total_anchors.saturating_add(1);

            let bucket = (h >> 56) as usize;
            let prev_rank = hll[bucket];
            let rem = (h << 8) | 0x80; // guarantee rank <= 57
            let rank = (rem.leading_zeros() as u8).saturating_add(1);
            if rank > prev_rank {
                hll[bucket] = rank;
            }

            if !overflowed {
                let seen = prev_rank != 0 && exact_contains_u64(&exact.0, exact_len, h, eff);
                if !seen {
                    if exact_len < exact.0.len() {
                        exact.0[exact_len] = h;
                        exact_len += 1;
                    } else {
                        overflowed = true;
                    }
                }
            }
        }
    });

    if total_anchors == 0 {
        return SyncComplexityReport {
            len,
            ..SyncComplexityReport::default()
        };
    }

    let distinct_anchors = if !overflowed {
        exact_len as u32
    } else {
        estimate_hll_256(&hll).clamp(65, total_anchors)
    };

    let uniqueness_ratio = ((distinct_anchors as f32) / (total_anchors as f32)).clamp(0.0, 1.0);
    // Expected synchronizing-set spacing is roughly `tau / 2 .. tau`; normalize by window density.
    let expected_max = (len as f32 / (crate::lit::sync::SYNC_TAU as f32)).max(1.0);
    let delta_proxy = ((distinct_anchors as f32) / expected_max).clamp(0.0, 4.0);

    SyncComplexityReport {
        len,
        total_sync_anchors: total_anchors,
        distinct_sync_anchors: distinct_anchors,
        uniqueness_ratio,
        delta_proxy,
        first_anchor_hash,
        first_anchor_offset,
    }
}

#[inline]
fn estimate_hll_256(regs: &[u8; 256]) -> u32 {
    const M: f64 = 256.0;
    const ALPHA_M: f64 = 0.7213 / (1.0 + 1.079 / M);
    let mut inv_sum = 0.0f64;
    let mut zeros = 0usize;
    for &r in regs {
        if r == 0 {
            zeros += 1;
            inv_sum += 1.0;
        } else {
            inv_sum += f64::from_bits((1023u64 - u64::from(r)) << 52);
        }
    }
    let raw = ALPHA_M * M * M / inv_sum;
    let est = if raw <= 2.5 * M && zeros > 0 {
        // Linear counting for small cardinalities (`m * ln(m / zeros)`).
        M * (fast_log2_f64(M / (zeros as f64)) * core::f64::consts::LN_2)
    } else {
        raw
    };
    est.round().clamp(1.0, f64::from(u32::MAX)) as u32
}
