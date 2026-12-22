//! `O(1)` Q24 fixed-point sliding-window entropy extrema and early-stop scanners.

use crate::entropy::math::{TERM_Q24_SMALL, fast_log2_f64, fold_ascii_byte, term_q24};
use crate::entropy::profile::shannon_entropy_with_level;
use crate::flood::detect_flood_end;
use crate::platform::{SimdLevel, host_platform};

const Q24_SCALE_F64: f64 = (1u64 << 24) as f64;

/// Minimum and maximum sliding-window Shannon entropy observed across a buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlidingEntropyReport {
    pub window: usize,
    pub min_h0: f32,
    pub min_offset: usize,
    pub max_h0: f32,
    pub max_offset: usize,
}

#[inline]
fn build_delta_q24(window: usize) -> Vec<i64> {
    let mut delta = Vec::with_capacity(window);
    if window <= 256 {
        for c in 0..window {
            delta.push(TERM_Q24_SMALL[c + 1] as i64 - TERM_Q24_SMALL[c] as i64);
        }
    } else {
        let mut prev = 0u64;
        for c in 0..window {
            let next = term_q24(c + 1);
            delta.push(next as i64 - prev as i64);
            prev = next;
        }
    }
    delta
}

#[inline]
fn sum_q24_to_h0(sum_q24: u64, log2_w: f64, inv_w_q24: f64) -> f32 {
    (log2_w - (sum_q24 as f64) * inv_w_q24).clamp(0.0, 8.0) as f32
}

#[inline]
fn h0_threshold_to_sum_q24_max(threshold_h0: f32, window: usize, log2_w: f64) -> f64 {
    (log2_w - f64::from(threshold_h0)) * (window as f64) * Q24_SCALE_F64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn window_diff_mask_avx512(data: &[u8], pos: usize, window: usize, caseless: bool) -> u64 {
    use crate::entropy::simd_hist16::fold_ascii_avx512;
    use core::arch::x86_64::*;
    let p = data.as_ptr();
    let mut vo = unsafe { _mm512_loadu_si512(p.add(pos).cast::<__m512i>()) };
    let mut vi = unsafe { _mm512_loadu_si512(p.add(pos + window).cast::<__m512i>()) };
    if caseless {
        let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
        let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
        let bit32 = _mm512_set1_epi8(0x20);
        vo = unsafe { fold_ascii_avx512(vo, gt_a_sub1, lt_z_add1, bit32) };
        vi = unsafe { fold_ascii_avx512(vi, gt_a_sub1, lt_z_add1, bit32) };
    }
    _mm512_cmpneq_epi8_mask(vo, vi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn window_diff_mask_avx2(data: &[u8], pos: usize, window: usize, caseless: bool) -> u32 {
    use crate::entropy::simd_hist16::fold_ascii_avx2;
    use core::arch::x86_64::*;
    let p = data.as_ptr();
    let mut vo = unsafe { _mm256_loadu_si256(p.add(pos).cast::<__m256i>()) };
    let mut vi = unsafe { _mm256_loadu_si256(p.add(pos + window).cast::<__m256i>()) };
    if caseless {
        let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
        let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
        let bit32 = _mm256_set1_epi8(0x20);
        vo = unsafe { fold_ascii_avx2(vo, gt_a_sub1, lt_z_add1, bit32) };
        vi = unsafe { fold_ascii_avx2(vi, gt_a_sub1, lt_z_add1, bit32) };
    }
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vo, vi)) as u32)
}

/// Computes minimum and maximum sliding-window Shannon entropy across `data`.
///
/// Returns `None` if `window == 0` or `window > 4096`. If `data.len() <= window`, returns a
/// single-window report covering all of `data`.
#[inline]
#[must_use]
pub fn sliding_entropy_extrema(
    data: &[u8],
    window: usize,
    caseless: bool,
) -> Option<SlidingEntropyReport> {
    sliding_entropy_extrema_with_level(data, window, caseless, host_platform().simd_level)
}

/// Same as [`sliding_entropy_extrema`] with an explicit [`SimdLevel`].
#[must_use]
pub fn sliding_entropy_extrema_with_level(
    data: &[u8],
    window: usize,
    caseless: bool,
    level: SimdLevel,
) -> Option<SlidingEntropyReport> {
    if window == 0 || window > 4096 {
        return None;
    }
    if data.len() <= window {
        let h = shannon_entropy_with_level(data, caseless, level);
        return Some(SlidingEntropyReport {
            window,
            min_h0: h,
            min_offset: 0,
            max_h0: h,
            max_offset: 0,
        });
    }

    let log2_w = fast_log2_f64(window as f64);
    let inv_w_q24 = 1.0 / ((window as f64) * Q24_SCALE_F64);

    // Small-window fixed `[i64; 256]` stack table path (`<= 256` needs zero heap allocation).
    let mut stack_delta = [0i64; 256];
    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        for c in 0..window {
            stack_delta[c] = TERM_Q24_SMALL[c + 1] as i64 - TERM_Q24_SMALL[c] as i64;
        }
        &stack_delta[..]
    } else {
        heap_delta = build_delta_q24(window);
        &heap_delta
    };
    let delta_idx = |c: usize| -> i64 {
        if window <= 256 {
            delta[c & 0xFF]
        } else {
            delta[c]
        }
    };

    let mut counts = [0u16; 256];
    let mut sum_q24: u64 = 0;

    if caseless {
        for &raw in &data[..window] {
            let b = fold_ascii_byte(raw) as usize;
            let c = counts[b] as usize;
            sum_q24 = (sum_q24 as i64 + delta_idx(c)) as u64;
            counts[b] += 1;
        }
    } else {
        for &raw in &data[..window] {
            let b = raw as usize;
            let c = counts[b] as usize;
            sum_q24 = (sum_q24 as i64 + delta_idx(c)) as u64;
            counts[b] += 1;
        }
    }

    let mut min_sum_q24 = sum_q24;
    let mut max_sum_q24 = sum_q24;
    let mut max_offset = 0usize;
    let mut min_offset = 0usize;

    let mut pos = 0usize;
    let last_start = data.len() - window;

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            while pos + 64 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx512(data, pos, window, caseless) };
                if diff.count_ones() >= 48 {
                    let burst_end = (pos + 256).min(last_start);
                    while pos < burst_end {
                        let out_b = if caseless {
                            fold_ascii_byte(data[pos])
                        } else {
                            data[pos]
                        };
                        let in_b = if caseless {
                            fold_ascii_byte(data[pos + window])
                        } else {
                            data[pos + window]
                        };
                        pos += 1;
                        if out_b != in_b {
                            let oc = counts[out_b as usize] as usize - 1;
                            counts[out_b as usize] = oc as u16;
                            let ic = counts[in_b as usize] as usize;
                            counts[in_b as usize] = (ic + 1) as u16;
                            sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                            if sum_q24 < min_sum_q24 {
                                min_sum_q24 = sum_q24;
                                max_offset = pos;
                            }
                            if sum_q24 > max_sum_q24 {
                                max_sum_q24 = sum_q24;
                                min_offset = pos;
                            }
                        }
                    }
                    continue;
                }
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if sum_q24 < min_sum_q24 {
                        min_sum_q24 = sum_q24;
                        max_offset = step_pos;
                    }
                    if sum_q24 > max_sum_q24 {
                        max_sum_q24 = sum_q24;
                        min_offset = step_pos;
                    }
                }
                pos += 64;
            }
        } else if level >= SimdLevel::Avx2 {
            while pos + 32 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx2(data, pos, window, caseless) };
                if diff.count_ones() >= 24 {
                    let burst_end = (pos + 256).min(last_start);
                    while pos < burst_end {
                        let out_b = if caseless {
                            fold_ascii_byte(data[pos])
                        } else {
                            data[pos]
                        };
                        let in_b = if caseless {
                            fold_ascii_byte(data[pos + window])
                        } else {
                            data[pos + window]
                        };
                        pos += 1;
                        if out_b != in_b {
                            let oc = counts[out_b as usize] as usize - 1;
                            counts[out_b as usize] = oc as u16;
                            let ic = counts[in_b as usize] as usize;
                            counts[in_b as usize] = (ic + 1) as u16;
                            sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                            if sum_q24 < min_sum_q24 {
                                min_sum_q24 = sum_q24;
                                max_offset = pos;
                            }
                            if sum_q24 > max_sum_q24 {
                                max_sum_q24 = sum_q24;
                                min_offset = pos;
                            }
                        }
                    }
                    continue;
                }
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if sum_q24 < min_sum_q24 {
                        min_sum_q24 = sum_q24;
                        max_offset = step_pos;
                    }
                    if sum_q24 > max_sum_q24 {
                        max_sum_q24 = sum_q24;
                        min_offset = step_pos;
                    }
                }
                pos += 32;
            }
        }
    }

    while pos < last_start {
        let out_raw = data[pos];
        let in_raw = data[pos + window];
        let out_b = if caseless {
            fold_ascii_byte(out_raw)
        } else {
            out_raw
        };
        let in_b = if caseless {
            fold_ascii_byte(in_raw)
        } else {
            in_raw
        };
        pos += 1;

        if out_b != in_b {
            let oc = counts[out_b as usize] as usize - 1;
            counts[out_b as usize] = oc as u16;
            let ic = counts[in_b as usize] as usize;
            counts[in_b as usize] = (ic + 1) as u16;
            sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;

            if sum_q24 < min_sum_q24 {
                min_sum_q24 = sum_q24;
                max_offset = pos;
            }
            if sum_q24 > max_sum_q24 {
                max_sum_q24 = sum_q24;
                min_offset = pos;
            }
        } else if counts[in_b as usize] as usize == window && pos + window < data.len() {
            // Entire window is homogeneous: SIMD-skip the remaining identical run!
            let run_end = detect_flood_end(data, pos + window, caseless, level);
            let skip_to = (run_end - window).min(last_start);
            if skip_to > pos {
                pos = skip_to;
            }
        }
    }

    Some(SlidingEntropyReport {
        window,
        min_h0: sum_q24_to_h0(max_sum_q24, log2_w, inv_w_q24),
        min_offset,
        max_h0: sum_q24_to_h0(min_sum_q24, log2_w, inv_w_q24),
        max_offset,
    })
}

/// Scans `data` for the first window of size `window` whose Shannon entropy strictly exceeds
/// `threshold_h0`, returning `Some((window_start_offset, window_h0))` on immediate early-stop.
#[inline]
#[must_use]
pub fn find_window_entropy_above(
    data: &[u8],
    window: usize,
    threshold_h0: f32,
    caseless: bool,
) -> Option<(usize, f32)> {
    find_window_entropy_above_with_level(
        data,
        window,
        threshold_h0,
        caseless,
        host_platform().simd_level,
    )
}

/// Same as [`find_window_entropy_above`] with an explicit [`SimdLevel`].
#[must_use]
pub fn find_window_entropy_above_with_level(
    data: &[u8],
    window: usize,
    threshold_h0: f32,
    caseless: bool,
    level: SimdLevel,
) -> Option<(usize, f32)> {
    if window == 0 || window > 4096 || threshold_h0 >= 8.0 || data.is_empty() {
        return None;
    }
    if data.len() <= window {
        let h = shannon_entropy_with_level(data, caseless, level);
        return (h > threshold_h0).then_some((0, h));
    }

    let log2_w = fast_log2_f64(window as f64);
    let inv_w_q24 = 1.0 / ((window as f64) * Q24_SCALE_F64);
    let max_allowed_f = h0_threshold_to_sum_q24_max(threshold_h0, window, log2_w);
    if max_allowed_f <= 0.0 {
        return None;
    }

    let mut stack_delta = [0i64; 256];
    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        for c in 0..window {
            stack_delta[c] = TERM_Q24_SMALL[c + 1] as i64 - TERM_Q24_SMALL[c] as i64;
        }
        &stack_delta[..]
    } else {
        heap_delta = build_delta_q24(window);
        &heap_delta
    };
    let delta_idx = |c: usize| -> i64 {
        if window <= 256 {
            delta[c & 0xFF]
        } else {
            delta[c]
        }
    };

    let mut counts = [0u16; 256];
    let mut sum_q24: u64 = 0;
    for &raw in &data[..window] {
        let b = if caseless {
            fold_ascii_byte(raw) as usize
        } else {
            raw as usize
        };
        let c = counts[b] as usize;
        sum_q24 = (sum_q24 as i64 + delta_idx(c)) as u64;
        counts[b] += 1;
    }

    if (sum_q24 as f64) < max_allowed_f {
        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
        if h > threshold_h0 {
            return Some((0, h));
        }
    }

    let mut pos = 0usize;
    let last_start = data.len() - window;

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            while pos + 64 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx512(data, pos, window, caseless) };
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if (sum_q24 as f64) < max_allowed_f {
                        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                        if h > threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 64;
            }
        } else if level >= SimdLevel::Avx2 {
            while pos + 32 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx2(data, pos, window, caseless) };
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if (sum_q24 as f64) < max_allowed_f {
                        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                        if h > threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 32;
            }
        }
    }

    while pos < last_start {
        let out_b = if caseless {
            fold_ascii_byte(data[pos])
        } else {
            data[pos]
        };
        let in_b = if caseless {
            fold_ascii_byte(data[pos + window])
        } else {
            data[pos + window]
        };
        pos += 1;

        if out_b != in_b {
            let oc = counts[out_b as usize] as usize - 1;
            counts[out_b as usize] = oc as u16;
            let ic = counts[in_b as usize] as usize;
            counts[in_b as usize] = (ic + 1) as u16;
            sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
            if (sum_q24 as f64) < max_allowed_f {
                let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                if h > threshold_h0 {
                    return Some((pos, h));
                }
            }
        } else if counts[in_b as usize] as usize == window && pos + window < data.len() {
            let run_end = detect_flood_end(data, pos + window, caseless, level);
            let skip_to = (run_end - window).min(last_start);
            if skip_to > pos {
                pos = skip_to;
            }
        }
    }

    None
}

/// Scans `data` for the first window of size `window` whose Shannon entropy is strictly below
/// `threshold_h0`, returning `Some((window_start_offset, window_h0))` on immediate early-stop.
#[inline]
#[must_use]
pub fn find_window_entropy_below(
    data: &[u8],
    window: usize,
    threshold_h0: f32,
    caseless: bool,
) -> Option<(usize, f32)> {
    find_window_entropy_below_with_level(
        data,
        window,
        threshold_h0,
        caseless,
        host_platform().simd_level,
    )
}

/// Same as [`find_window_entropy_below`] with an explicit [`SimdLevel`].
#[must_use]
pub fn find_window_entropy_below_with_level(
    data: &[u8],
    window: usize,
    threshold_h0: f32,
    caseless: bool,
    level: SimdLevel,
) -> Option<(usize, f32)> {
    if window == 0 || window > 4096 || threshold_h0 <= 0.0 || data.is_empty() {
        return None;
    }
    if data.len() <= window {
        let h = shannon_entropy_with_level(data, caseless, level);
        return (h < threshold_h0).then_some((0, h));
    }

    let log2_w = fast_log2_f64(window as f64);
    let inv_w_q24 = 1.0 / ((window as f64) * Q24_SCALE_F64);
    let min_required_f = h0_threshold_to_sum_q24_max(threshold_h0, window, log2_w);

    let mut stack_delta = [0i64; 256];
    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        for c in 0..window {
            stack_delta[c] = TERM_Q24_SMALL[c + 1] as i64 - TERM_Q24_SMALL[c] as i64;
        }
        &stack_delta[..]
    } else {
        heap_delta = build_delta_q24(window);
        &heap_delta
    };
    let delta_idx = |c: usize| -> i64 {
        if window <= 256 {
            delta[c & 0xFF]
        } else {
            delta[c]
        }
    };

    let mut counts = [0u16; 256];
    let mut sum_q24: u64 = 0;
    for &raw in &data[..window] {
        let b = if caseless {
            fold_ascii_byte(raw) as usize
        } else {
            raw as usize
        };
        let c = counts[b] as usize;
        sum_q24 = (sum_q24 as i64 + delta_idx(c)) as u64;
        counts[b] += 1;
    }

    if (sum_q24 as f64) > min_required_f {
        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
        if h < threshold_h0 {
            return Some((0, h));
        }
    }

    let mut pos = 0usize;
    let last_start = data.len() - window;

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw {
            while pos + 64 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx512(data, pos, window, caseless) };
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if (sum_q24 as f64) > min_required_f {
                        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                        if h < threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 64;
            }
        } else if level >= SimdLevel::Avx2 {
            while pos + 32 <= last_start {
                let mut diff = unsafe { window_diff_mask_avx2(data, pos, window, caseless) };
                while diff != 0 {
                    let bit = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let step_pos = pos + bit + 1;
                    let out_b = if caseless {
                        fold_ascii_byte(data[pos + bit])
                    } else {
                        data[pos + bit]
                    };
                    let in_b = if caseless {
                        fold_ascii_byte(data[pos + bit + window])
                    } else {
                        data[pos + bit + window]
                    };
                    let oc = counts[out_b as usize] as usize - 1;
                    counts[out_b as usize] = oc as u16;
                    let ic = counts[in_b as usize] as usize;
                    counts[in_b as usize] = (ic + 1) as u16;
                    sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
                    if (sum_q24 as f64) > min_required_f {
                        let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                        if h < threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 32;
            }
        }
    }

    while pos < last_start {
        let out_b = if caseless {
            fold_ascii_byte(data[pos])
        } else {
            data[pos]
        };
        let in_b = if caseless {
            fold_ascii_byte(data[pos + window])
        } else {
            data[pos + window]
        };
        pos += 1;

        if out_b != in_b {
            let oc = counts[out_b as usize] as usize - 1;
            counts[out_b as usize] = oc as u16;
            let ic = counts[in_b as usize] as usize;
            counts[in_b as usize] = (ic + 1) as u16;
            sum_q24 = (sum_q24 as i64 - delta_idx(oc) + delta_idx(ic)) as u64;
            if (sum_q24 as f64) > min_required_f {
                let h = sum_q24_to_h0(sum_q24, log2_w, inv_w_q24);
                if h < threshold_h0 {
                    return Some((pos, h));
                }
            }
        } else if counts[in_b as usize] as usize == window && pos + window < data.len() {
            let run_end = detect_flood_end(data, pos + window, caseless, level);
            let skip_to = (run_end - window).min(last_start);
            if skip_to > pos {
                pos = skip_to;
            }
        }
    }

    None
}
