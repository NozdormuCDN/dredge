//! Mergeable 256-bin entropy accumulator, zero-VIP SIMD Jensen-Shannon divergence (JSD),
//! CVM distinct-element sketch, and cross-flow AEAD ciphertext replay detector.

use crate::simd::entropy::math::{c_log2_c_f64, fast_log2_f64, fast_log2_u64};
use crate::simd::entropy::profile::{
    accumulate_slice_into_banks, build_histogram_with_level, merge_banks_with_level,
    reduce_shannon_with_level,
};
use crate::simd::platform::{SimdLevel, effective_simd_level, host_platform};

/// Output of [`EntropyAccumulator::js_divergence`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JsDivergenceReport {
    /// Symmetric Jensen-Shannon divergence in `[0.0, 1.0]` (base-2 logarithm).
    pub jsd: f32,
    /// Shannon entropy of the current distribution.
    pub current_h0: f32,
    /// Shannon entropy of the baseline distribution.
    pub baseline_h0: f32,
    /// Symbol bin (`0..=255`) with the largest positive probability surge `p_i - q_i`.
    pub top_surge_symbol: u8,
    /// Magnitude of the largest positive probability surge `max(0, p_i - q_i)`.
    pub top_surge_prob_delta: f32,
}

/// Cache-line-aligned 256-bin frequency accumulator for streaming payloads and
/// zero-VIP packet feature distributions.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct EntropyAccumulator {
    counts: [u32; 256],
    total_len: u64,
}

impl Default for EntropyAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl EntropyAccumulator {
    /// Creates an empty zeroed accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [0; 256],
            total_len: 0,
        }
    }

    /// Resets all bins and total count to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.counts = [0; 256];
        self.total_len = 0;
    }

    /// Total number of recorded symbols / bytes.
    #[inline]
    #[must_use]
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    /// Read-only view of the 256 frequency bins.
    #[inline]
    #[must_use]
    pub const fn counts(&self) -> &[u32; 256] {
        &self.counts
    }

    /// Records a single symbol observation (e.g. from `encode_packet_feature_symbol`).
    #[inline]
    pub fn record_symbol(&mut self, sym: u8) {
        self.record_symbol_n(sym, 1);
    }

    /// Records `n` occurrences of `sym`, automatically half-decaying before `u32` overflow.
    #[inline]
    pub fn record_symbol_n(&mut self, sym: u8, n: u32) {
        if self.counts[sym as usize] > u32::MAX - n {
            self.scale_decay(1);
        }
        self.counts[sym as usize] += n;
        self.total_len += u64::from(n);
    }

    /// Updates the accumulator with raw bytes using the host SIMD level.
    #[inline]
    pub fn update(&mut self, chunk: &[u8], caseless: bool) {
        self.update_with_level(chunk, caseless, host_platform().simd_level);
    }

    /// Updates the accumulator with raw bytes using an explicit [`SimdLevel`].
    #[inline]
    pub fn update_with_level(&mut self, chunk: &[u8], caseless: bool, level: SimdLevel) {
        if chunk.is_empty() {
            return;
        }
        let eff = effective_simd_level(level);
        if chunk.len() >= 512 {
            let merged = build_histogram_with_level(chunk, caseless, eff);
            self.add_bins_with_level(&merged, chunk.len() as u64, eff);
            return;
        }
        let mut banks = [[0u32; 256]; 4];
        accumulate_slice_into_banks(&mut banks, chunk, caseless, eff);
        let merged = merge_banks_with_level(&banks, eff);
        self.add_bins_with_level(&merged, chunk.len() as u64, eff);
    }

    /// Merges another accumulator into `self` via SIMD addition.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.merge_with_level(other, host_platform().simd_level);
    }

    /// Merges another accumulator into `self` using an explicit [`SimdLevel`].
    #[inline]
    pub fn merge_with_level(&mut self, other: &Self, level: SimdLevel) {
        if other.total_len == 0 {
            return;
        }
        self.add_bins_with_level(&other.counts, other.total_len, effective_simd_level(level));
    }

    #[inline]
    fn add_bins_with_level(&mut self, rhs: &[u32; 256], rhs_len: u64, level: SimdLevel) {
        let will_overflow = self.check_add_overflow_simd(rhs, level);
        if will_overflow {
            self.scale_decay_with_level(1, level);
            let mut tmp = [0u32; 256];
            for i in 0..256 {
                tmp[i] = rhs[i] >> 1;
            }
            let new_rhs_len: u64 = tmp.iter().map(|&c| u64::from(c)).sum();
            self.add_bins_unchecked_simd(&tmp, level);
            self.total_len += new_rhs_len;
            return;
        }
        self.add_bins_unchecked_simd(rhs, level);
        self.total_len += rhs_len;
    }

    #[inline]
    fn check_add_overflow_simd(&self, rhs: &[u32; 256], level: SimdLevel) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if level >= SimdLevel::Avx512Bw {
                return unsafe { check_add_overflow_avx512(&self.counts, rhs) };
            }
            if level >= SimdLevel::Avx2 {
                return unsafe { check_add_overflow_avx2(&self.counts, rhs) };
            }
        }
        let _ = level;
        for i in 0..256 {
            if self.counts[i] > u32::MAX - rhs[i] {
                return true;
            }
        }
        false
    }

    #[inline]
    fn add_bins_unchecked_simd(&mut self, rhs: &[u32; 256], level: SimdLevel) {
        #[cfg(target_arch = "x86_64")]
        {
            if level >= SimdLevel::Avx512Bw {
                // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
                unsafe { add_bins_avx512(&mut self.counts, rhs) };
                return;
            }
            if level >= SimdLevel::Avx2 {
                // SAFETY: `level` guarantees AVX2 support.
                unsafe { add_bins_avx2(&mut self.counts, rhs) };
                return;
            }
            if level >= SimdLevel::Sse42 {
                // SAFETY: `level` guarantees SSE4.2 support.
                unsafe { add_bins_sse42(&mut self.counts, rhs) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level >= SimdLevel::Neon {
                // SAFETY: `level` guarantees NEON support.
                unsafe { add_bins_neon(&mut self.counts, rhs) };
                return;
            }
        }
        let _ = level;
        for i in 0..256 {
            self.counts[i] += rhs[i];
        }
    }

    /// Exponentially decays all bins by right-shifting `shift` bits and recomputes `total_len`.
    #[inline]
    pub fn scale_decay(&mut self, shift: u32) {
        self.scale_decay_with_level(shift, host_platform().simd_level);
    }

    /// Same as [`Self::scale_decay`] with an explicit [`SimdLevel`].
    #[inline]
    pub fn scale_decay_with_level(&mut self, shift: u32, level: SimdLevel) {
        if shift == 0 {
            return;
        }
        if shift >= 32 {
            self.reset();
            return;
        }
        let level = effective_simd_level(level);
        #[cfg(target_arch = "x86_64")]
        {
            if level >= SimdLevel::Avx512Bw {
                // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
                unsafe { shift_bins_avx512(&mut self.counts, shift) };
            } else if level >= SimdLevel::Avx2 {
                // SAFETY: `level` guarantees AVX2 support.
                unsafe { shift_bins_avx2(&mut self.counts, shift) };
            } else if level >= SimdLevel::Sse42 {
                // SAFETY: `level` guarantees SSE4.2 support.
                unsafe { shift_bins_sse42(&mut self.counts, shift) };
            } else {
                for c in &mut self.counts {
                    *c >>= shift;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level >= SimdLevel::Neon {
                // SAFETY: `level` guarantees NEON support.
                unsafe { shift_bins_neon(&mut self.counts, shift) };
            } else {
                for c in &mut self.counts {
                    *c >>= shift;
                }
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = level;
            for c in &mut self.counts {
                *c >>= shift;
            }
        }
        self.total_len = self.counts.iter().map(|&c| u64::from(c)).sum();
    }

    /// Exact Shannon entropy `H_0` of the accumulated counts.
    #[inline]
    #[must_use]
    pub fn shannon_entropy(&self) -> f32 {
        self.shannon_entropy_with_level(host_platform().simd_level)
    }

    /// Same as [`Self::shannon_entropy`] with an explicit [`SimdLevel`].
    #[inline]
    #[must_use]
    pub fn shannon_entropy_with_level(&self, level: SimdLevel) -> f32 {
        if self.total_len <= 1 {
            return 0.0;
        }
        if self.total_len <= usize::MAX as u64 {
            reduce_shannon_with_level(&self.counts, self.total_len as usize, level)
        } else {
            self.shannon_entropy_f64() as f32
        }
    }

    #[inline]
    fn shannon_entropy_f64(&self) -> f64 {
        if self.total_len <= 1 {
            return 0.0;
        }
        let mut sum = 0.0f64;
        for &c in &self.counts {
            if u64::from(c) == self.total_len {
                return 0.0;
            }
            if c > 1 {
                sum += c_log2_c_f64(u64::from(c));
            }
        }
        (fast_log2_u64(self.total_len) - sum / (self.total_len as f64)).clamp(0.0, 8.0)
    }

    /// Second-order Rényi collision entropy `H_2`.
    #[inline]
    #[must_use]
    pub fn collision_entropy(&self) -> f32 {
        if self.total_len <= 1 {
            return 0.0;
        }
        let mut sum_c2 = 0.0f64;
        for &c in &self.counts {
            let cf = f64::from(c);
            sum_c2 += cf * cf;
        }
        let n = self.total_len as f64;
        (2.0 * fast_log2_f64(n) - fast_log2_f64(sum_c2)).clamp(0.0, 8.0) as f32
    }

    /// Min-entropy `H_inf = log2(N) - log2(max c_b)`.
    #[inline]
    #[must_use]
    pub fn min_entropy(&self) -> f32 {
        if self.total_len <= 1 {
            return 0.0;
        }
        let max_c = self.counts.iter().copied().max().unwrap_or(0);
        if max_c == 0 {
            return 0.0;
        }
        (fast_log2_u64(self.total_len) - fast_log2_u64(u64::from(max_c))).clamp(0.0, 8.0) as f32
    }

    /// Computes normalized symmetric Jensen-Shannon divergence `JSD(self || baseline)` in
    /// `[0.0, 1.0]` along with the symbol bin experiencing the largest positive probability surge.
    #[inline]
    #[must_use]
    pub fn js_divergence(&self, baseline: &Self) -> JsDivergenceReport {
        self.js_divergence_with_level(baseline, host_platform().simd_level)
    }

    /// Same as [`Self::js_divergence`] with an explicit [`SimdLevel`].
    #[must_use]
    pub fn js_divergence_with_level(
        &self,
        baseline: &Self,
        level: SimdLevel,
    ) -> JsDivergenceReport {
        if self.total_len == 0 || baseline.total_len == 0 {
            return JsDivergenceReport {
                jsd: 0.0,
                current_h0: self.shannon_entropy_f64() as f32,
                baseline_h0: baseline.shannon_entropy_f64() as f32,
                top_surge_symbol: 0,
                top_surge_prob_delta: 0.0,
            };
        }

        let eff = effective_simd_level(level);
        #[cfg(target_arch = "x86_64")]
        {
            if self.total_len <= (1u64 << 24) && baseline.total_len <= (1u64 << 24) {
                if eff >= SimdLevel::Avx512Bw {
                    return unsafe {
                        js_divergence_avx512(
                            &self.counts,
                            self.total_len,
                            &baseline.counts,
                            baseline.total_len,
                        )
                    };
                }
                if eff >= SimdLevel::Avx2 {
                    return unsafe {
                        js_divergence_avx2(
                            &self.counts,
                            self.total_len,
                            &baseline.counts,
                            baseline.total_len,
                        )
                    };
                }
            }
        }
        let _ = eff;

        let inv_p = 1.0 / (self.total_len as f64);
        let inv_q = 1.0 / (baseline.total_len as f64);
        let mut h_p = 0.0f64;
        let mut h_q = 0.0f64;
        let mut h_m = 0.0f64;
        let mut best_sym = 0u8;
        let mut best_delta = 0.0f64;

        for i in 0..256 {
            let cp = self.counts[i];
            let cq = baseline.counts[i];
            if cp == 0 && cq == 0 {
                continue;
            }
            let p = f64::from(cp) * inv_p;
            let q = f64::from(cq) * inv_q;
            let m = 0.5 * (p + q);
            if p > 0.0 {
                h_p -= p * fast_log2_f64(p);
            }
            if q > 0.0 {
                h_q -= q * fast_log2_f64(q);
            }
            if m > 0.0 {
                h_m -= m * fast_log2_f64(m);
            }
            let delta = p - q;
            if delta > best_delta {
                best_delta = delta;
                best_sym = i as u8;
            }
        }

        let jsd = (h_m - 0.5 * (h_p + h_q)).clamp(0.0, 1.0);
        JsDivergenceReport {
            jsd: jsd as f32,
            current_h0: h_p.clamp(0.0, 8.0) as f32,
            baseline_h0: h_q.clamp(0.0, 8.0) as f32,
            top_surge_symbol: best_sym,
            top_surge_prob_delta: best_delta.max(0.0) as f32,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,popcnt")]
unsafe fn js_divergence_avx512(
    p_counts: &[u32; 256],
    p_total: u64,
    q_counts: &[u32; 256],
    q_total: u64,
) -> JsDivergenceReport {
    use crate::simd::entropy::simd_hist16::fast_log2_ps_avx512;
    use core::arch::x86_64::*;

    let inv_p = _mm512_set1_ps(1.0 / (p_total as f32));
    let inv_q = _mm512_set1_ps(1.0 / (q_total as f32));
    let inv_p_d = 1.0 / (p_total as f64);
    let inv_q_d = 1.0 / (q_total as f64);
    let half = _mm512_set1_ps(0.5);
    let zero_i = _mm512_setzero_si512();
    let zero_f = _mm512_setzero_ps();
    let one_f = _mm512_set1_ps(1.0);
    let neg_one = _mm512_set1_ps(-1.0);
    // Conservative f32 candidate margin covering N <= 2^24 rounding before exact f64 tie-break.
    const SURGE_MARGIN_F32: f32 = 1.0 / ((1u32 << 20) as f32);

    let mut hp_v = zero_f;
    let mut hq_v = zero_f;
    let mut hm_v = zero_f;
    let mut best_f32_v = neg_one;
    let mut deltas = [0.0f32; 256];
    let mut active_chunks = 0u16;

    let mut i = 0usize;
    while i < 256 {
        let cp = unsafe { _mm512_loadu_si512(p_counts.as_ptr().add(i).cast::<__m512i>()) };
        let cq = unsafe { _mm512_loadu_si512(q_counts.as_ptr().add(i).cast::<__m512i>()) };
        let any = _mm512_or_si512(cp, cq);
        let m_any = _mm512_cmpgt_epi32_mask(any, zero_i);
        if m_any != 0 {
            let p = _mm512_mul_ps(_mm512_cvtepi32_ps(cp), inv_p);
            let q = _mm512_mul_ps(_mm512_cvtepi32_ps(cq), inv_q);
            let m = _mm512_mul_ps(_mm512_add_ps(p, q), half);

            let mp = _mm512_cmpgt_epi32_mask(cp, zero_i);
            if mp != 0 {
                let lgp = unsafe { fast_log2_ps_avx512(_mm512_mask_blend_ps(mp, one_f, p)) };
                hp_v = _mm512_mask_sub_ps(hp_v, mp, hp_v, _mm512_mul_ps(p, lgp));
            }
            let mq = _mm512_cmpgt_epi32_mask(cq, zero_i);
            if mq != 0 {
                let lgq = unsafe { fast_log2_ps_avx512(_mm512_mask_blend_ps(mq, one_f, q)) };
                hq_v = _mm512_mask_sub_ps(hq_v, mq, hq_v, _mm512_mul_ps(q, lgq));
            }
            let lgm = unsafe { fast_log2_ps_avx512(_mm512_mask_blend_ps(m_any, one_f, m)) };
            hm_v = _mm512_mask_sub_ps(hm_v, m_any, hm_v, _mm512_mul_ps(m, lgm));

            let d_masked = _mm512_mask_blend_ps(m_any, neg_one, _mm512_sub_ps(p, q));
            best_f32_v = _mm512_max_ps(best_f32_v, d_masked);
            unsafe { _mm512_storeu_ps(deltas.as_mut_ptr().add(i), d_masked) };
            active_chunks |= 1u16 << (i >> 4);
        }
        i += 16;
    }

    let max_f32 = _mm512_reduce_max_ps(best_f32_v);
    let mut best_delta = 0.0f64;
    let mut best_sym = 0u8;
    if max_f32 > -SURGE_MARGIN_F32 {
        let thresh = _mm512_set1_ps((max_f32 - SURGE_MARGIN_F32).max(-SURGE_MARGIN_F32));
        let mut ac = active_chunks;
        while ac != 0 {
            let chunk = ac.trailing_zeros() as usize;
            ac &= ac - 1;
            let base = chunk * 16;
            let dv = unsafe { _mm512_loadu_ps(deltas.as_ptr().add(base)) };
            let mut cand = _mm512_cmp_ps_mask(dv, thresh, _CMP_GE_OQ);
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let idx = base + lane;
                let d = f64::from(p_counts[idx]) * inv_p_d - f64::from(q_counts[idx]) * inv_q_d;
                if d > best_delta {
                    best_delta = d;
                    best_sym = idx as u8;
                }
            }
        }
    }

    let h_p = _mm512_reduce_add_ps(hp_v);
    let h_q = _mm512_reduce_add_ps(hq_v);
    let h_m = _mm512_reduce_add_ps(hm_v);
    let jsd = (h_m - 0.5 * (h_p + h_q)).clamp(0.0, 1.0);
    JsDivergenceReport {
        jsd,
        current_h0: h_p.clamp(0.0, 8.0),
        baseline_h0: h_q.clamp(0.0, 8.0),
        top_surge_symbol: best_sym,
        top_surge_prob_delta: best_delta.max(0.0) as f32,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn js_divergence_avx2(
    p_counts: &[u32; 256],
    p_total: u64,
    q_counts: &[u32; 256],
    q_total: u64,
) -> JsDivergenceReport {
    use crate::simd::entropy::simd_hist16::fast_log2_ps_avx2;
    use core::arch::x86_64::*;

    let inv_p = _mm256_set1_ps(1.0 / (p_total as f32));
    let inv_q = _mm256_set1_ps(1.0 / (q_total as f32));
    let inv_p_d = 1.0 / (p_total as f64);
    let inv_q_d = 1.0 / (q_total as f64);
    let half = _mm256_set1_ps(0.5);
    let zero_i = _mm256_setzero_si256();
    let zero_f = _mm256_setzero_ps();
    let one_f = _mm256_set1_ps(1.0);
    let neg_one = _mm256_set1_ps(-1.0);
    const SURGE_MARGIN_F32: f32 = 1.0 / ((1u32 << 20) as f32);

    let mut hp_v = zero_f;
    let mut hq_v = zero_f;
    let mut hm_v = zero_f;
    let mut best_f32_v = neg_one;
    let mut deltas = [0.0f32; 256];
    let mut active_chunks = 0u32;

    let mut i = 0usize;
    while i < 256 {
        let cp = unsafe { _mm256_loadu_si256(p_counts.as_ptr().add(i).cast::<__m256i>()) };
        let cq = unsafe { _mm256_loadu_si256(q_counts.as_ptr().add(i).cast::<__m256i>()) };
        let any = _mm256_or_si256(cp, cq);
        let m_any = _mm256_cmpgt_epi32(any, zero_i);
        if _mm256_testz_si256(m_any, m_any) == 0 {
            let m_any_ps = _mm256_castsi256_ps(m_any);
            let p = _mm256_mul_ps(_mm256_cvtepi32_ps(cp), inv_p);
            let q = _mm256_mul_ps(_mm256_cvtepi32_ps(cq), inv_q);
            let m = _mm256_mul_ps(_mm256_add_ps(p, q), half);

            let mp = _mm256_cmpgt_epi32(cp, zero_i);
            if _mm256_testz_si256(mp, mp) == 0 {
                let mp_ps = _mm256_castsi256_ps(mp);
                let lgp = unsafe { fast_log2_ps_avx2(_mm256_blendv_ps(one_f, p, mp_ps)) };
                hp_v = _mm256_sub_ps(hp_v, _mm256_and_ps(mp_ps, _mm256_mul_ps(p, lgp)));
            }
            let mq = _mm256_cmpgt_epi32(cq, zero_i);
            if _mm256_testz_si256(mq, mq) == 0 {
                let mq_ps = _mm256_castsi256_ps(mq);
                let lgq = unsafe { fast_log2_ps_avx2(_mm256_blendv_ps(one_f, q, mq_ps)) };
                hq_v = _mm256_sub_ps(hq_v, _mm256_and_ps(mq_ps, _mm256_mul_ps(q, lgq)));
            }
            let lgm = unsafe { fast_log2_ps_avx2(_mm256_blendv_ps(one_f, m, m_any_ps)) };
            hm_v = _mm256_sub_ps(hm_v, _mm256_and_ps(m_any_ps, _mm256_mul_ps(m, lgm)));

            let d_masked = _mm256_blendv_ps(neg_one, _mm256_sub_ps(p, q), m_any_ps);
            best_f32_v = _mm256_max_ps(best_f32_v, d_masked);
            unsafe { _mm256_storeu_ps(deltas.as_mut_ptr().add(i), d_masked) };
            active_chunks |= 1u32 << (i >> 3);
        }
        i += 8;
    }

    let m128 = _mm_max_ps(
        _mm256_castps256_ps128(best_f32_v),
        _mm256_extractf128_ps::<1>(best_f32_v),
    );
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    let max_f32 = _mm_cvtss_f32(m32);
    let mut best_delta = 0.0f64;
    let mut best_sym = 0u8;
    if max_f32 > -SURGE_MARGIN_F32 {
        let thresh = _mm256_set1_ps((max_f32 - SURGE_MARGIN_F32).max(-SURGE_MARGIN_F32));
        let mut ac = active_chunks;
        while ac != 0 {
            let chunk = ac.trailing_zeros() as usize;
            ac &= ac - 1;
            let base = chunk * 8;
            let dv = unsafe { _mm256_loadu_ps(deltas.as_ptr().add(base)) };
            let mut cand =
                (_mm256_movemask_ps(_mm256_cmp_ps(dv, thresh, _CMP_GE_OQ)) as u32) & 0xFF;
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let idx = base + lane;
                let d = f64::from(p_counts[idx]) * inv_p_d - f64::from(q_counts[idx]) * inv_q_d;
                if d > best_delta {
                    best_delta = d;
                    best_sym = idx as u8;
                }
            }
        }
    }

    let hsum = |v: __m256| -> f32 {
        let mut l = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(l.as_mut_ptr(), v) };
        (l[0] + l[1]) + (l[2] + l[3]) + (l[4] + l[5]) + (l[6] + l[7])
    };
    let h_p = hsum(hp_v);
    let h_q = hsum(hq_v);
    let h_m = hsum(hm_v);
    let jsd = (h_m - 0.5 * (h_p + h_q)).clamp(0.0, 1.0);
    JsDivergenceReport {
        jsd,
        current_h0: h_p.clamp(0.0, 8.0),
        baseline_h0: h_q.clamp(0.0, 8.0),
        top_surge_symbol: best_sym,
        top_surge_prob_delta: best_delta.max(0.0) as f32,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn check_add_overflow_avx512(a: &[u32; 256], b: &[u32; 256]) -> bool {
    use core::arch::x86_64::*;
    let mut ovf = 0u16;
    let mut i = 0usize;
    while i < 256 {
        let va = unsafe { _mm512_loadu_si512(a.as_ptr().add(i).cast::<__m512i>()) };
        let vb = unsafe { _mm512_loadu_si512(b.as_ptr().add(i).cast::<__m512i>()) };
        let sum = _mm512_add_epi32(va, vb);
        ovf |= _mm512_cmplt_epu32_mask(sum, va);
        i += 16;
    }
    ovf != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn check_add_overflow_avx2(a: &[u32; 256], b: &[u32; 256]) -> bool {
    use core::arch::x86_64::*;
    let sign = _mm256_set1_epi32(i32::MIN);
    let mut ovf = _mm256_setzero_si256();
    let mut i = 0usize;
    while i < 256 {
        let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>()) };
        let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>()) };
        let sum = _mm256_add_epi32(va, vb);
        // Unsigned `sum < va` <=> signed `(va ^ sign) > (sum ^ sign)`.
        let lt = _mm256_cmpgt_epi32(_mm256_xor_si256(va, sign), _mm256_xor_si256(sum, sign));
        ovf = _mm256_or_si256(ovf, lt);
        i += 8;
    }
    _mm256_testz_si256(ovf, ovf) == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn add_bins_sse42(dst: &mut [u32; 256], rhs: &[u32; 256]) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = _mm_loadu_si128(dst.as_ptr().add(i).cast::<__m128i>());
            let b = _mm_loadu_si128(rhs.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_add_epi32(a, b),
            );
        }
        i += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_bins_avx2(dst: &mut [u32; 256], rhs: &[u32; 256]) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 8 <= 256`.
        unsafe {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(rhs.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_add_epi32(a, b),
            );
        }
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn add_bins_avx512(dst: &mut [u32; 256], rhs: &[u32; 256]) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 16 <= 256`.
        unsafe {
            let a = _mm512_loadu_si512(dst.as_ptr().add(i).cast::<__m512i>());
            let b = _mm512_loadu_si512(rhs.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                dst.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_add_epi32(a, b),
            );
        }
        i += 16;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_bins_neon(dst: &mut [u32; 256], rhs: &[u32; 256]) {
    use core::arch::aarch64::*;
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = vld1q_u32(dst.as_ptr().add(i));
            let b = vld1q_u32(rhs.as_ptr().add(i));
            vst1q_u32(dst.as_mut_ptr().add(i), vaddq_u32(a, b));
        }
        i += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn shift_bins_sse42(dst: &mut [u32; 256], shift: u32) {
    use core::arch::x86_64::*;
    let cnt = _mm_cvtsi32_si128(shift as i32);
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = _mm_loadu_si128(dst.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_srl_epi32(a, cnt),
            );
        }
        i += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shift_bins_avx2(dst: &mut [u32; 256], shift: u32) {
    use core::arch::x86_64::*;
    let cnt = _mm_cvtsi32_si128(shift as i32);
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 8 <= 256`.
        unsafe {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_srl_epi32(a, cnt),
            );
        }
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn shift_bins_avx512(dst: &mut [u32; 256], shift: u32) {
    use core::arch::x86_64::*;
    let cnt = _mm_cvtsi32_si128(shift as i32);
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 16 <= 256`.
        unsafe {
            let a = _mm512_loadu_si512(dst.as_ptr().add(i).cast::<__m512i>());
            _mm512_storeu_si512(
                dst.as_mut_ptr().add(i).cast::<__m512i>(),
                _mm512_srl_epi32(a, cnt),
            );
        }
        i += 16;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn shift_bins_neon(dst: &mut [u32; 256], shift: u32) {
    use core::arch::aarch64::*;
    let cnt = vdupq_n_s32(-(shift as i32));
    let mut i = 0usize;
    while i < 256 {
        // SAFETY: `i + 4 <= 256`.
        unsafe {
            let a = vld1q_u32(dst.as_ptr().add(i));
            vst1q_u32(dst.as_mut_ptr().add(i), vshlq_u32(a, cnt));
        }
        i += 4;
    }
}

// ---------------------------------------------------------------------------
// CVM Distinct-Element Sketch (Chakraborty-Vinodchandran-Meel, ESA 2022)
// ---------------------------------------------------------------------------

#[inline(always)]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes_keyed(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = splitmix64(seed ^ (bytes.len() as u64));
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        h = splitmix64(h ^ w);
        i += 8;
    }
    if i < bytes.len() {
        let mut tail = 0u64;
        for (k, &b) in bytes[i..].iter().enumerate() {
            tail |= u64::from(b) << (k * 8);
        }
        h = splitmix64(h ^ tail);
    }
    h
}

/// Fixed-memory 64-slot CVM distinct-element estimator (zero heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct CvmDistinctSketch {
    keys: [u64; 64],
    len: usize,
    level_shift: u8,
    epoch_seed: u64,
}

impl Default for CvmDistinctSketch {
    fn default() -> Self {
        Self::new(0xD6E8_FEB8_6659_FD93)
    }
}

impl CvmDistinctSketch {
    /// Creates a new CVM sketch keyed by `epoch_seed`.
    #[inline]
    #[must_use]
    pub const fn new(epoch_seed: u64) -> Self {
        Self {
            keys: [0; 64],
            len: 0,
            level_shift: 0,
            epoch_seed,
        }
    }

    /// Clears the sketch and rotates its epoch seed (mitigates adaptive collision probing).
    #[inline]
    pub fn rotate_epoch(&mut self, new_seed: u64) {
        self.keys = [0; 64];
        self.len = 0;
        self.level_shift = 0;
        self.epoch_seed = new_seed;
    }

    /// Observes a 64-bit element key.
    #[inline]
    pub fn observe_u64(&mut self, key: u64) {
        let h = splitmix64(key ^ self.epoch_seed);
        self.observe_hashed(h);
    }

    /// Observes an arbitrary byte slice (e.g. URI path or DNS QNAME).
    #[inline]
    pub fn observe_bytes(&mut self, bytes: &[u8]) {
        let h = hash_bytes_keyed(self.epoch_seed, bytes);
        self.observe_hashed(h);
    }

    #[inline]
    fn observe_hashed(&mut self, h: u64) {
        let req = u32::from(self.level_shift);
        if h.trailing_zeros() < req {
            return;
        }
        // Idempotent duplicate check (remove/ignore if already present).
        for &existing in &self.keys[..self.len] {
            if existing == h {
                return;
            }
        }
        while self.len == self.keys.len() {
            if self.level_shift >= 63 {
                return;
            }
            self.level_shift += 1;
            let new_req = u32::from(self.level_shift);
            let mut w = 0usize;
            for r in 0..self.len {
                let k = self.keys[r];
                if k.trailing_zeros() >= new_req {
                    self.keys[w] = k;
                    w += 1;
                }
            }
            self.len = w;
            if h.trailing_zeros() < new_req {
                return;
            }
        }
        self.keys[self.len] = h;
        self.len += 1;
    }

    /// Unbiased estimate of the number of distinct elements observed in this epoch.
    #[inline]
    #[must_use]
    pub fn estimate_distinct(&self) -> f64 {
        (self.len as f64) * ((1u64 << self.level_shift) as f64)
    }

    /// Current sampling level shift (`p = 2^{-level_shift}`).
    #[inline]
    #[must_use]
    pub const fn level_shift(&self) -> u8 {
        self.level_shift
    }
}

// ---------------------------------------------------------------------------
// Cross-flow AEAD ciphertext replay detector (fixed 4-way set-associative)
// ---------------------------------------------------------------------------

/// Verdict returned by [`CrossFlowReplayDetector::observe_anchor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayVerdict {
    /// Anchor hash was not previously seen in the active set.
    Fresh,
    /// Anchor matched the same `flow_tag` (expected TCP retransmission).
    SameFlowRetransmit,
    /// Anchor matched a different `flow_tag` (impossible for valid AEAD traffic).
    CrossFlowCollision { hit_count: u16 },
}

#[derive(Clone, Copy, Debug, Default)]
struct ReplaySlot {
    anchor_hash: u64,
    flow_tag: u64,
    hits: u16,
    age: u16,
}

const REPLAY_SETS: usize = 256;
const REPLAY_WAYS: usize = 4;

/// Fixed-size 256-set × 4-way (`1024` slots, zero runtime allocation) detector for
/// pre-generated random/ciphertext pool replay floods across distinct flows.
#[derive(Clone, Debug)]
pub struct CrossFlowReplayDetector {
    sets: Box<[[ReplaySlot; REPLAY_WAYS]; REPLAY_SETS]>,
    tick: u16,
}

impl Default for CrossFlowReplayDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossFlowReplayDetector {
    /// Allocates a new empty 1024-slot replay detector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sets: Box::new([[ReplaySlot::default(); REPLAY_WAYS]; REPLAY_SETS]),
            tick: 1,
        }
    }

    /// Clears all tracked slots.
    pub fn reset(&mut self) {
        for set in self.sets.iter_mut() {
            *set = [ReplaySlot::default(); REPLAY_WAYS];
        }
        self.tick = 1;
    }

    /// Records a ciphertext sync-anchor hash associated with a coarse `(src_ip, src_port, tcp_seq)`
    /// `flow_tag`.
    pub fn observe_anchor(&mut self, anchor_hash: u64, flow_tag: u64) -> ReplayVerdict {
        // Reserve 0 internally as empty sentinel.
        let key = if anchor_hash == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            anchor_hash
        };
        let set_idx = (splitmix64(key) as usize) & (REPLAY_SETS - 1);
        let now = self.tick;
        self.tick = self.tick.wrapping_add(1).max(1);

        let set = &mut self.sets[set_idx];
        let mut victim = 0usize;
        let mut oldest_age = 0u16;
        let mut found_empty = false;

        for (way, slot) in set.iter_mut().enumerate() {
            if slot.anchor_hash == key {
                slot.age = now;
                if slot.flow_tag == flow_tag {
                    return ReplayVerdict::SameFlowRetransmit;
                }
                slot.hits = slot.hits.saturating_add(1);
                return ReplayVerdict::CrossFlowCollision {
                    hit_count: slot.hits,
                };
            }
            if !found_empty {
                if slot.anchor_hash == 0 {
                    victim = way;
                    found_empty = true;
                } else {
                    let delta = now.wrapping_sub(slot.age);
                    if way == 0 || delta > oldest_age {
                        oldest_age = delta;
                        victim = way;
                    }
                }
            }
        }

        set[victim] = ReplaySlot {
            anchor_hash: key,
            flow_tag,
            hits: 0,
            age: now,
        };
        ReplayVerdict::Fresh
    }
}
