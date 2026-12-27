//! `O(1)` Q24 fixed-point sliding-window entropy extrema and early-stop scanners.

use crate::simd::entropy::math::{DELTA_Q24_SMALL, fast_log2_f64, fold_ascii_byte, term_q24};
use crate::simd::entropy::profile::shannon_entropy_with_level;
use crate::simd::flood::detect_flood_end;
use crate::simd::platform::{SimdLevel, host_platform};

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
        delta.extend_from_slice(&DELTA_Q24_SMALL[..window]);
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
fn sum_q24_to_h0(sum_q24: u64, window: usize, log2_w: f64, inv_w_q24: f64) -> f32 {
    if sum_q24 == term_q24(window) {
        return 0.0;
    }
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
    use crate::simd::entropy::simd_hist16::fold_ascii_avx512;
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
    use crate::simd::entropy::simd_hist16::fold_ascii_avx2;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn sliding_extrema_8stream_avx512(
    data: &[u8],
    window: usize,
    caseless: bool,
    delta: &[i64],
) -> (u64, usize, u64, usize) {
    use core::arch::x86_64::*;

    let last_start = data.len() - window;
    let total_positions = last_start + 1;
    let base_chunk = total_positions / 8;
    let rem_chunks = total_positions % 8;

    let mut starts = [0usize; 8];
    let mut ends = [0usize; 8];
    let mut cur = 0usize;
    for k in 0..8 {
        let sz = base_chunk + usize::from(k < rem_chunks);
        starts[k] = cur;
        ends[k] = cur + sz - 1;
        cur += sz;
    }

    let delta_idx = |c: usize| -> i64 {
        if window <= 256 {
            delta[c & 0xFF]
        } else {
            delta[c]
        }
    };

    let mut counts = [[0u16; 256]; 8];
    let mut init_sum = [0i64; 8];
    let mut init_off = [0i64; 8];
    for k in 0..8 {
        let st = starts[k];
        let mut s = 0i64;
        for &raw in &data[st..st + window] {
            let b = if caseless {
                fold_ascii_byte(raw) as usize
            } else {
                raw as usize
            };
            let c = counts[k][b] as usize;
            s += delta_idx(c);
            counts[k][b] = (c + 1) as u16;
        }
        init_sum[k] = s;
        init_off[k] = st as i64;
    }

    let min_steps = (0..8).map(|k| ends[k] - starts[k]).min().unwrap_or(0);
    let mut sum_v = unsafe { _mm512_loadu_si512(init_sum.as_ptr().cast::<__m512i>()) };
    let mut min_sum_v = sum_v;
    let mut max_sum_v = sum_v;
    let mut pos_v = unsafe { _mm512_loadu_si512(init_off.as_ptr().cast::<__m512i>()) };
    let mut max_off_v = pos_v;
    let mut min_off_v = pos_v;
    let one_i64 = _mm512_set1_epi64(1);

    let mut deltas = [0i64; 8];
    for step in 0..min_steps {
        for k in 0..8 {
            let p = starts[k] + step;
            let out_b = if caseless {
                fold_ascii_byte(data[p])
            } else {
                data[p]
            };
            let in_b = if caseless {
                fold_ascii_byte(data[p + window])
            } else {
                data[p + window]
            };
            deltas[k] = if out_b != in_b {
                let oc = counts[k][out_b as usize] as usize - 1;
                counts[k][out_b as usize] = oc as u16;
                let ic = counts[k][in_b as usize] as usize;
                counts[k][in_b as usize] = (ic + 1) as u16;
                delta_idx(ic) - delta_idx(oc)
            } else {
                0
            };
        }
        pos_v = _mm512_add_epi64(pos_v, one_i64);
        let dv = unsafe { _mm512_loadu_si512(deltas.as_ptr().cast::<__m512i>()) };
        sum_v = _mm512_add_epi64(sum_v, dv);
        let lt = _mm512_cmplt_epi64_mask(sum_v, min_sum_v);
        let gt = _mm512_cmpgt_epi64_mask(sum_v, max_sum_v);
        min_sum_v = _mm512_mask_mov_epi64(min_sum_v, lt, sum_v);
        max_off_v = _mm512_mask_mov_epi64(max_off_v, lt, pos_v);
        max_sum_v = _mm512_mask_mov_epi64(max_sum_v, gt, sum_v);
        min_off_v = _mm512_mask_mov_epi64(min_off_v, gt, pos_v);
    }

    let mut cur_sum = [0i64; 8];
    let mut min_sum = [0i64; 8];
    let mut max_sum = [0i64; 8];
    let mut min_off = [0i64; 8];
    let mut max_off = [0i64; 8];
    unsafe {
        _mm512_storeu_si512(cur_sum.as_mut_ptr().cast::<__m512i>(), sum_v);
        _mm512_storeu_si512(min_sum.as_mut_ptr().cast::<__m512i>(), min_sum_v);
        _mm512_storeu_si512(max_sum.as_mut_ptr().cast::<__m512i>(), max_sum_v);
        _mm512_storeu_si512(min_off.as_mut_ptr().cast::<__m512i>(), min_off_v);
        _mm512_storeu_si512(max_off.as_mut_ptr().cast::<__m512i>(), max_off_v);
    }

    for k in 0..8 {
        let mut p = starts[k] + min_steps;
        let end = ends[k];
        let mut s = cur_sum[k];
        while p < end {
            let out_b = if caseless {
                fold_ascii_byte(data[p])
            } else {
                data[p]
            };
            let in_b = if caseless {
                fold_ascii_byte(data[p + window])
            } else {
                data[p + window]
            };
            p += 1;
            if out_b != in_b {
                let oc = counts[k][out_b as usize] as usize - 1;
                counts[k][out_b as usize] = oc as u16;
                let ic = counts[k][in_b as usize] as usize;
                counts[k][in_b as usize] = (ic + 1) as u16;
                s += delta_idx(ic) - delta_idx(oc);
                if s < min_sum[k] {
                    min_sum[k] = s;
                    max_off[k] = p as i64;
                }
                if s > max_sum[k] {
                    max_sum[k] = s;
                    min_off[k] = p as i64;
                }
            }
        }
    }

    let mut g_min_sum = min_sum[0];
    let mut g_max_off = max_off[0] as usize;
    let mut g_max_sum = max_sum[0];
    let mut g_min_off = min_off[0] as usize;
    for k in 1..8 {
        if min_sum[k] < g_min_sum {
            g_min_sum = min_sum[k];
            g_max_off = max_off[k] as usize;
        }
        if max_sum[k] > g_max_sum {
            g_max_sum = max_sum[k];
            g_min_off = min_off[k] as usize;
        }
    }
    (g_min_sum as u64, g_max_off, g_max_sum as u64, g_min_off)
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
    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        &DELTA_Q24_SMALL
    } else {
        heap_delta = build_delta_q24(window);
        &heap_delta
    };

    let last_start = data.len() - window;
    #[cfg(target_arch = "x86_64")]
    let eff = crate::simd::platform::effective_simd_level(level);
    #[cfg(not(target_arch = "x86_64"))]
    let eff = level;

    // 8-stream Q24 AVX-512 path for non-trivial buffers.
    // Skip when the initial window is homogeneous so flood buffers keep the instant skip path.
    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw
            && last_start >= 2048
            && last_start >= 8 * window
            && detect_flood_end(data, 0, caseless, eff) < window
        {
            let (min_sum_q24, max_offset, max_sum_q24, min_offset) =
                unsafe { sliding_extrema_8stream_avx512(data, window, caseless, delta) };
            return Some(SlidingEntropyReport {
                window,
                min_h0: sum_q24_to_h0(max_sum_q24, window, log2_w, inv_w_q24),
                min_offset,
                max_h0: sum_q24_to_h0(min_sum_q24, window, log2_w, inv_w_q24),
                max_offset,
            });
        }
    }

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

    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw {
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
        } else if eff >= SimdLevel::Avx2 {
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
        } else if counts[in_b as usize] as usize == window && pos < last_start {
            // Entire window is homogeneous: seed at the LAST byte of the current window
            // (`pos + window - 1`, since `pos` was already incremented) so we never skip
            // the first differing byte entering at `pos + window`.
            let run_end = detect_flood_end(data, pos + window - 1, caseless, level);
            let skip_to = (run_end - window).min(last_start);
            if skip_to > pos {
                pos = skip_to;
            }
        }
    }

    Some(SlidingEntropyReport {
        window,
        min_h0: sum_q24_to_h0(max_sum_q24, window, log2_w, inv_w_q24),
        min_offset,
        max_h0: sum_q24_to_h0(min_sum_q24, window, log2_w, inv_w_q24),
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
    let level = crate::simd::platform::effective_simd_level(level);
    let eff = level;
    if window == 0 || window > 4096 || threshold_h0 >= 8.0 || data.is_empty() {
        return None;
    }
    if data.len() <= window {
        let mut h = shannon_entropy_with_level(data, caseless, level);
        if level != SimdLevel::Scalar && (h - threshold_h0).abs() < 2e-4 {
            h = shannon_entropy_with_level(data, caseless, SimdLevel::Scalar);
        }
        return (h > threshold_h0).then_some((0, h));
    }

    let log2_w = fast_log2_f64(window as f64);
    let inv_w_q24 = 1.0 / ((window as f64) * Q24_SCALE_F64);
    let max_allowed_f = h0_threshold_to_sum_q24_max(threshold_h0, window, log2_w);
    if max_allowed_f <= 0.0 {
        return None;
    }

    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        &DELTA_Q24_SMALL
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
        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
        if h > threshold_h0 {
            return Some((0, h));
        }
    }

    let mut pos = 0usize;
    let last_start = data.len() - window;

    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw {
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
                        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
                        if h > threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 64;
            }
        } else if eff >= SimdLevel::Avx2 {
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
                        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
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
                let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
                if h > threshold_h0 {
                    return Some((pos, h));
                }
            }
        } else if counts[in_b as usize] as usize == window && pos < last_start {
            let run_end = detect_flood_end(data, pos + window - 1, caseless, level);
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
    let level = crate::simd::platform::effective_simd_level(level);
    let eff = level;
    if window == 0 || window > 4096 || threshold_h0 <= 0.0 || data.is_empty() {
        return None;
    }
    if data.len() <= window {
        let mut h = shannon_entropy_with_level(data, caseless, level);
        if level != SimdLevel::Scalar && (h - threshold_h0).abs() < 2e-4 {
            h = shannon_entropy_with_level(data, caseless, SimdLevel::Scalar);
        }
        return (h < threshold_h0).then_some((0, h));
    }

    let log2_w = fast_log2_f64(window as f64);
    let inv_w_q24 = 1.0 / ((window as f64) * Q24_SCALE_F64);
    let min_required_f = h0_threshold_to_sum_q24_max(threshold_h0, window, log2_w);

    let heap_delta;
    let delta: &[i64] = if window <= 256 {
        &DELTA_Q24_SMALL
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
        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
        if h < threshold_h0 {
            return Some((0, h));
        }
    }

    let mut pos = 0usize;
    let last_start = data.len() - window;

    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw {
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
                        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
                        if h < threshold_h0 {
                            return Some((step_pos, h));
                        }
                    }
                }
                pos += 64;
            }
        } else if eff >= SimdLevel::Avx2 {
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
                        let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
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
                let h = sum_q24_to_h0(sum_q24, window, log2_w, inv_w_q24);
                if h < threshold_h0 {
                    return Some((pos, h));
                }
            }
        } else if counts[in_b as usize] as usize == window && pos < last_start {
            let run_end = detect_flood_end(data, pos + window - 1, caseless, level);
            let skip_to = (run_end - window).min(last_start);
            if skip_to > pos {
                pos = skip_to;
            }
        }
    }

    None
}
