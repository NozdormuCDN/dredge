//! High-speed entropy engine, `tau = 8` synchronizing-set structural complexity estimator,
//! and re-exported SIMD primitives from [`dredge_simd::entropy`].

pub use dredge_simd::entropy::*;

use crate::lit::sync::{SYNC_KEY_LEN, SYNC_LOOKAHEAD, sync_mask_block};
use dredge_simd::{SimdLevel, host_platform};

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

#[inline(always)]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn fold_ascii_u64(mut w: u64) -> u64 {
    let mut out = 0u64;
    let mut shift = 0u32;
    while shift < 64 {
        let mut b = (w & 0xFF) as u8;
        if b.is_ascii_uppercase() {
            b += 32;
        }
        out |= u64::from(b) << shift;
        w >>= 8;
        shift += 8;
    }
    out
}

#[inline]
fn hash_sync_window_16(win: &[u8], caseless: bool) -> u64 {
    let mut w0 = u64::from_le_bytes(win[0..8].try_into().unwrap());
    let mut w1 = u64::from_le_bytes(win[8..16].try_into().unwrap());
    if caseless {
        w0 = fold_ascii_u64(w0);
        w1 = fold_ascii_u64(w1);
    }
    splitmix64(w0 ^ splitmix64(w1 ^ 0xA24B_AED4_963E_E407))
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

    let valid_starts = len - SYNC_KEY_LEN + 1;
    let mut total_anchors = 0u32;
    let mut first_anchor_hash: Option<u64> = None;
    let mut first_anchor_offset = 0u32;

    // Exact tier for the first 64 distinct anchors (zero variance on small/medium packets).
    let mut exact = [0u64; 64];
    let mut exact_len = 0usize;
    let mut overflowed = false;

    // 256-bucket HyperLogLog sketch (`m = 256`, `alpha_m = 0.71827`).
    let mut hll = [0u8; 256];

    let mut base = 0usize;
    while base < valid_starts {
        let max_by_la = len.saturating_sub(base + SYNC_LOOKAHEAD);
        if max_by_la == 0 {
            break;
        }
        let count = (valid_starts - base).min(64).min(max_by_la);
        let mut mask = sync_mask_block(&data[base..], count, level);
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

            // Always feed HLL so transitioning past 64 distinct anchors is seamless.
            let bucket = (h >> 56) as usize;
            let rem = (h << 8) | 0x80; // guarantee rank <= 57
            let rank = (rem.leading_zeros() as u8).saturating_add(1);
            if rank > hll[bucket] {
                hll[bucket] = rank;
            }

            if !overflowed {
                let mut seen = false;
                for &k in &exact[..exact_len] {
                    if k == h {
                        seen = true;
                        break;
                    }
                }
                if !seen {
                    if exact_len < exact.len() {
                        exact[exact_len] = h;
                        exact_len += 1;
                    } else {
                        overflowed = true;
                    }
                }
            }
        }
        base += count;
    }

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
