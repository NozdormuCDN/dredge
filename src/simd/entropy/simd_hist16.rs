//! Shared register-resident 16-bin Harley–Seal CSA histogram kernels and SIMD `log2` helpers.
//!
//! Used by `probe` (nibble histograms & lag diagnostics), `profile` (short/long reduction and
//! 4×4 class transition entropy `H_1`), and `accumulator` (Jensen-Shannon divergence).

use crate::simd::entropy::math::fold_ascii_byte;
#[cfg(target_arch = "x86_64")]
use crate::simd::entropy::math::{
    C_LOG2_C_SMALL, LOG2_ATANH_C1, LOG2_ATANH_C3, LOG2_ATANH_C5, LOG2_ATANH_C7, fast_log2_u32,
};
use crate::simd::platform::SimdLevel;
#[cfg(target_arch = "x86_64")]
use crate::simd::platform::{effective_simd_level, host_has_avx512_gfni, host_has_avx512_icelake};

/// Identity-bit transposition basis for `VGF2P8AFFINEQB` (`x = basis, a = plane`).
#[cfg(target_arch = "x86_64")]
pub(crate) const GFNI_TRANSPOSE_BASIS: i64 = 0x8040_2010_0804_0201u64 as i64;

/// `VPERMB` index table grouping byte `j` from each of the 8 qwords into qword `j`.
#[cfg(target_arch = "x86_64")]
pub(crate) const TRANSPOSE_QWORD_IDX: [u8; 64] = [
    0, 8, 16, 24, 32, 40, 48, 56, 1, 9, 17, 25, 33, 41, 49, 57, 2, 10, 18, 26, 34, 42, 50, 58, 3,
    11, 19, 27, 35, 43, 51, 59, 4, 12, 20, 28, 36, 44, 52, 60, 5, 13, 21, 29, 37, 45, 53, 61, 6,
    14, 22, 30, 38, 46, 54, 62, 7, 15, 23, 31, 39, 47, 55, 63,
];

/// One-hot LUT mapping `0..=7 -> 1 << v`, `8..=15 -> 0`.
///
/// NOTE: `LUT_0_7[0] == 1`, so callers must only feed valid lanes (or mask tail lanes
/// to `>= 0x80` so `pshufb` outputs `0`).
#[cfg(target_arch = "x86_64")]
pub(crate) const LUT_0_7_16: [i8; 16] = [1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0];

/// One-hot LUT mapping `0..=7 -> 0`, `8..=15 -> 1 << (v - 8)`.
#[cfg(target_arch = "x86_64")]
pub(crate) const LUT_8_15_16: [i8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, -128];

/// Returns the `vpbitshuffle` index qword selecting bit `k` from each of the 8 bytes in a qword.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) const fn bitalg_idx(k: u8) -> i64 {
    (0x3830_2820_1810_0800u64 + (k as u64) * 0x0101_0101_0101_0101u64) as i64
}

// ---------------------------------------------------------------------------
// SIMD fast_log2_ps (exact at powers of two, max error < 1e-7)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn fast_log2_ps_avx512(
    x: core::arch::x86_64::__m512,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::*;
    let bits = _mm512_castps_si512(x);
    let exp_raw = _mm512_srli_epi32(bits, 23);
    let mut exp_i = _mm512_sub_epi32(exp_raw, _mm512_set1_epi32(127));
    let mant_bits = _mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi32(0x007F_FFFF)),
        _mm512_set1_epi32(0x3F80_0000),
    );
    let mut m = _mm512_castsi512_ps(mant_bits);
    let sqrt2 = _mm512_set1_ps(core::f32::consts::SQRT_2);
    let half = _mm512_set1_ps(0.5);
    let gt = _mm512_cmp_ps_mask(m, sqrt2, _CMP_GT_OQ);
    m = _mm512_mask_mul_ps(m, gt, m, half);
    exp_i = _mm512_mask_add_epi32(exp_i, gt, exp_i, _mm512_set1_epi32(1));
    let one = _mm512_set1_ps(1.0);
    let u = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    let u2 = _mm512_mul_ps(u, u);
    let poly = _mm512_fmadd_ps(
        _mm512_set1_ps(LOG2_ATANH_C7),
        u2,
        _mm512_set1_ps(LOG2_ATANH_C5),
    );
    let poly = _mm512_fmadd_ps(poly, u2, _mm512_set1_ps(LOG2_ATANH_C3));
    let poly = _mm512_fmadd_ps(poly, u2, _mm512_set1_ps(LOG2_ATANH_C1));
    _mm512_fmadd_ps(u, poly, _mm512_cvtepi32_ps(exp_i))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fast_log2_ps_avx2(
    x: core::arch::x86_64::__m256,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let bits = _mm256_castps_si256(x);
    let exp_raw = _mm256_srli_epi32(bits, 23);
    let mut exp_i = _mm256_sub_epi32(exp_raw, _mm256_set1_epi32(127));
    let mant_bits = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007F_FFFF)),
        _mm256_set1_epi32(0x3F80_0000),
    );
    let mut m = _mm256_castsi256_ps(mant_bits);
    let sqrt2 = _mm256_set1_ps(core::f32::consts::SQRT_2);
    let half = _mm256_set1_ps(0.5);
    let gt = _mm256_cmp_ps(m, sqrt2, _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, half), gt);
    // `gt` is `-1` where `m > sqrt(2)` and `0` otherwise.
    exp_i = _mm256_sub_epi32(exp_i, _mm256_castps_si256(gt));
    let one = _mm256_set1_ps(1.0);
    let u = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    let u2 = _mm256_mul_ps(u, u);
    let poly = _mm256_add_ps(
        _mm256_mul_ps(_mm256_set1_ps(LOG2_ATANH_C7), u2),
        _mm256_set1_ps(LOG2_ATANH_C5),
    );
    let poly = _mm256_add_ps(_mm256_mul_ps(poly, u2), _mm256_set1_ps(LOG2_ATANH_C3));
    let poly = _mm256_add_ps(_mm256_mul_ps(poly, u2), _mm256_set1_ps(LOG2_ATANH_C1));
    _mm256_add_ps(_mm256_mul_ps(u, poly), _mm256_cvtepi32_ps(exp_i))
}

// ---------------------------------------------------------------------------
// Register-resident 16-bin bitplane accumulators (zero stack writes)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg,popcnt")]
#[inline]
pub(crate) unsafe fn flush_plane8_icelake(
    plane: core::arch::x86_64::__m512i,
    weight: u32,
    out: &mut [u32; 8],
) {
    use core::arch::x86_64::*;
    // Unrolled across all 8 bitplanes for maximum ILP on IceLake / Zen4.
    macro_rules! step {
        ($k:expr) => {
            out[$k] += _mm512_bitshuffle_epi64_mask(plane, _mm512_set1_epi64(bitalg_idx($k)))
                .count_ones()
                * weight;
        };
    }
    step!(0);
    step!(1);
    step!(2);
    step!(3);
    step!(4);
    step!(5);
    step!(6);
    step!(7);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
#[inline]
pub(crate) unsafe fn flush_plane8_avx512bw(
    mut plane: core::arch::x86_64::__m512i,
    weight: u32,
    out: &mut [u32; 8],
) {
    use core::arch::x86_64::*;
    for k in (0..8).rev() {
        out[k] += _mm512_movepi8_mask(plane).count_ones() * weight;
        plane = _mm512_add_epi8(plane, plane);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
pub(crate) unsafe fn flush_plane8_avx2(
    mut plane: core::arch::x86_64::__m256i,
    weight: u32,
    out: &mut [u32; 8],
) {
    use core::arch::x86_64::*;
    for k in (0..8).rev() {
        out[k] += (_mm256_movemask_epi8(plane) as u32).count_ones() * weight;
        plane = _mm256_add_epi8(plane, plane);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct PlaneAcc512 {
    ones: core::arch::x86_64::__m512i,
    twos: core::arch::x86_64::__m512i,
    fours: core::arch::x86_64::__m512i,
    eights: core::arch::x86_64::__m512i,
    count: u32,
}

#[cfg(target_arch = "x86_64")]
impl PlaneAcc512 {
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        use core::arch::x86_64::*;
        let z = _mm512_setzero_si512();
        Self {
            ones: z,
            twos: z,
            fours: z,
            eights: z,
            count: 0,
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn push(&mut self, v: core::arch::x86_64::__m512i) {
        use core::arch::x86_64::*;
        let c2 = _mm512_and_si512(self.ones, v);
        self.ones = _mm512_xor_si512(self.ones, v);
        let c4 = _mm512_and_si512(self.twos, c2);
        self.twos = _mm512_xor_si512(self.twos, c2);
        let c8 = _mm512_and_si512(self.fours, c4);
        self.fours = _mm512_xor_si512(self.fours, c4);
        self.eights = _mm512_xor_si512(self.eights, c8);
        self.count += 1;
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn is_full(&self) -> bool {
        self.count == 15
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg,popcnt")]
    #[inline]
    pub(crate) unsafe fn flush_icelake(&mut self, out: &mut [u32; 8]) {
        use core::arch::x86_64::*;
        if self.count >= 1 {
            unsafe { flush_plane8_icelake(self.ones, 1, out) };
        }
        if self.count >= 2 {
            unsafe { flush_plane8_icelake(self.twos, 2, out) };
        }
        if self.count >= 4 {
            unsafe { flush_plane8_icelake(self.fours, 4, out) };
        }
        if self.count >= 8 {
            unsafe { flush_plane8_icelake(self.eights, 8, out) };
        }
        let z = _mm512_setzero_si512();
        self.ones = z;
        self.twos = z;
        self.fours = z;
        self.eights = z;
        self.count = 0;
    }

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    pub(crate) unsafe fn flush_bw(&mut self, out: &mut [u32; 8]) {
        use core::arch::x86_64::*;
        if self.count >= 1 {
            unsafe { flush_plane8_avx512bw(self.ones, 1, out) };
        }
        if self.count >= 2 {
            unsafe { flush_plane8_avx512bw(self.twos, 2, out) };
        }
        if self.count >= 4 {
            unsafe { flush_plane8_avx512bw(self.fours, 4, out) };
        }
        if self.count >= 8 {
            unsafe { flush_plane8_avx512bw(self.eights, 8, out) };
        }
        let z = _mm512_setzero_si512();
        self.ones = z;
        self.twos = z;
        self.fours = z;
        self.eights = z;
        self.count = 0;
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct PlaneAcc256 {
    ones: core::arch::x86_64::__m256i,
    twos: core::arch::x86_64::__m256i,
    fours: core::arch::x86_64::__m256i,
    eights: core::arch::x86_64::__m256i,
    count: u32,
}

#[cfg(target_arch = "x86_64")]
impl PlaneAcc256 {
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        use core::arch::x86_64::*;
        let z = _mm256_setzero_si256();
        Self {
            ones: z,
            twos: z,
            fours: z,
            eights: z,
            count: 0,
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn push(&mut self, v: core::arch::x86_64::__m256i) {
        use core::arch::x86_64::*;
        let c2 = _mm256_and_si256(self.ones, v);
        self.ones = _mm256_xor_si256(self.ones, v);
        let c4 = _mm256_and_si256(self.twos, c2);
        self.twos = _mm256_xor_si256(self.twos, c2);
        let c8 = _mm256_and_si256(self.fours, c4);
        self.fours = _mm256_xor_si256(self.fours, c4);
        self.eights = _mm256_xor_si256(self.eights, c8);
        self.count += 1;
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn is_full(&self) -> bool {
        self.count == 15
    }

    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    pub(crate) unsafe fn flush(&mut self, out: &mut [u32; 8]) {
        use core::arch::x86_64::*;
        if self.count >= 1 {
            unsafe { flush_plane8_avx2(self.ones, 1, out) };
        }
        if self.count >= 2 {
            unsafe { flush_plane8_avx2(self.twos, 2, out) };
        }
        if self.count >= 4 {
            unsafe { flush_plane8_avx2(self.fours, 4, out) };
        }
        if self.count >= 8 {
            unsafe { flush_plane8_avx2(self.eights, 8, out) };
        }
        let z = _mm256_setzero_si256();
        self.ones = z;
        self.twos = z;
        self.fours = z;
        self.eights = z;
        self.count = 0;
    }
}

/// 16-bucket register-resident accumulator for AVX-512 (`0..=7` and `8..=15`).
#[cfg(target_arch = "x86_64")]
pub(crate) struct Hist16Acc512 {
    lo: PlaneAcc512,
    hi: PlaneAcc512,
    counts: [u32; 16],
}

#[cfg(target_arch = "x86_64")]
impl Hist16Acc512 {
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        Self {
            lo: unsafe { PlaneAcc512::new() },
            hi: unsafe { PlaneAcc512::new() },
            counts: [0; 16],
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
    #[inline]
    pub(crate) unsafe fn push_icelake(
        &mut self,
        idx0_15: core::arch::x86_64::__m512i,
        lut_lo: core::arch::x86_64::__m512i,
        lut_hi: core::arch::x86_64::__m512i,
    ) {
        use core::arch::x86_64::*;
        unsafe {
            self.lo.push(_mm512_shuffle_epi8(lut_lo, idx0_15));
            self.hi.push(_mm512_shuffle_epi8(lut_hi, idx0_15));
            if self.lo.is_full() {
                self.flush_icelake();
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
    #[inline]
    pub(crate) unsafe fn push_masked_icelake(
        &mut self,
        mask: u64,
        idx0_15: core::arch::x86_64::__m512i,
        lut_lo: core::arch::x86_64::__m512i,
        lut_hi: core::arch::x86_64::__m512i,
    ) {
        use core::arch::x86_64::*;
        unsafe {
            self.lo
                .push(_mm512_maskz_shuffle_epi8(mask, lut_lo, idx0_15));
            self.hi
                .push(_mm512_maskz_shuffle_epi8(mask, lut_hi, idx0_15));
            if self.lo.is_full() {
                self.flush_icelake();
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
    #[inline]
    pub(crate) unsafe fn flush_icelake(&mut self) {
        let (lo_s, hi_s) = self.counts.split_at_mut(8);
        let lo_slice: &mut [u32; 8] = lo_s.try_into().unwrap();
        let hi_slice: &mut [u32; 8] = hi_s.try_into().unwrap();
        unsafe {
            self.lo.flush_icelake(lo_slice);
            self.hi.flush_icelake(hi_slice);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
    #[inline]
    pub(crate) unsafe fn finish_icelake(mut self) -> [u32; 16] {
        unsafe { self.flush_icelake() };
        self.counts
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) unsafe fn push_bw(
        &mut self,
        idx0_15: core::arch::x86_64::__m512i,
        lut_lo: core::arch::x86_64::__m512i,
        lut_hi: core::arch::x86_64::__m512i,
    ) {
        use core::arch::x86_64::*;
        unsafe {
            self.lo.push(_mm512_shuffle_epi8(lut_lo, idx0_15));
            self.hi.push(_mm512_shuffle_epi8(lut_hi, idx0_15));
            if self.lo.is_full() {
                self.flush_bw();
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) unsafe fn push_masked_bw(
        &mut self,
        mask: u64,
        idx0_15: core::arch::x86_64::__m512i,
        lut_lo: core::arch::x86_64::__m512i,
        lut_hi: core::arch::x86_64::__m512i,
    ) {
        use core::arch::x86_64::*;
        unsafe {
            self.lo
                .push(_mm512_maskz_shuffle_epi8(mask, lut_lo, idx0_15));
            self.hi
                .push(_mm512_maskz_shuffle_epi8(mask, lut_hi, idx0_15));
            if self.lo.is_full() {
                self.flush_bw();
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) unsafe fn flush_bw(&mut self) {
        let (lo_s, hi_s) = self.counts.split_at_mut(8);
        let lo_slice: &mut [u32; 8] = lo_s.try_into().unwrap();
        let hi_slice: &mut [u32; 8] = hi_s.try_into().unwrap();
        unsafe {
            self.lo.flush_bw(lo_slice);
            self.hi.flush_bw(hi_slice);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) unsafe fn finish_bw(mut self) -> [u32; 16] {
        unsafe { self.flush_bw() };
        self.counts
    }

    #[inline(always)]
    pub(crate) fn add_one(&mut self, idx: usize) {
        self.counts[idx] += 1;
    }

    #[inline(always)]
    pub(crate) fn add_n(&mut self, idx: usize, n: u32) {
        self.counts[idx] += n;
    }
}

/// 16-bucket register-resident accumulator for AVX2 (`0..=7` and `8..=15`).
#[cfg(target_arch = "x86_64")]
pub(crate) struct Hist16Acc256 {
    lo: PlaneAcc256,
    hi: PlaneAcc256,
    counts: [u32; 16],
}

#[cfg(target_arch = "x86_64")]
impl Hist16Acc256 {
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        Self {
            lo: unsafe { PlaneAcc256::new() },
            hi: unsafe { PlaneAcc256::new() },
            counts: [0; 16],
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn push(
        &mut self,
        idx0_15: core::arch::x86_64::__m256i,
        lut_lo: core::arch::x86_64::__m256i,
        lut_hi: core::arch::x86_64::__m256i,
    ) {
        use core::arch::x86_64::*;
        unsafe {
            self.lo.push(_mm256_shuffle_epi8(lut_lo, idx0_15));
            self.hi.push(_mm256_shuffle_epi8(lut_hi, idx0_15));
            if self.lo.is_full() {
                self.flush();
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn flush(&mut self) {
        let (lo_s, hi_s) = self.counts.split_at_mut(8);
        let lo_slice: &mut [u32; 8] = lo_s.try_into().unwrap();
        let hi_slice: &mut [u32; 8] = hi_s.try_into().unwrap();
        unsafe {
            self.lo.flush(lo_slice);
            self.hi.flush(hi_slice);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn finish(mut self) -> [u32; 16] {
        unsafe { self.flush() };
        self.counts
    }

    #[inline(always)]
    pub(crate) fn add_one(&mut self, idx: usize) {
        self.counts[idx] += 1;
    }

    #[inline(always)]
    pub(crate) fn add_n(&mut self, idx: usize, n: u32) {
        self.counts[idx] += n;
    }
}

/// Counts nibble frequencies `(hi, lo)` across `data` using direct GFNI byte accumulation
/// (IceLake + GFNI), register-resident bitplane CSA (IceLake / AVX-512BW), or AVX2 fallback.
#[inline]
pub(crate) fn count_nibbles_pair_simd(
    data: &[u8],
    caseless: bool,
    level: SimdLevel,
) -> ([u32; 16], [u32; 16]) {
    if data.is_empty() {
        return ([0; 16], [0; 16]);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let eff = effective_simd_level(level);
        if eff >= SimdLevel::Avx512Vbmi && data.len() >= 64 {
            if host_has_avx512_gfni() {
                // SAFETY: `host_has_avx512_gfni()` guarantees IceLake AVX-512 + GFNI + POPCNT.
                return unsafe { count_nibbles_pair_avx512_gfni(data, caseless) };
            }
            if host_has_avx512_icelake() {
                // SAFETY: `host_has_avx512_icelake()` guarantees AVX-512F/BW/VL/DQ/CD/VBMI/BITALG/VPOPCNTDQ/POPCNT.
                return unsafe { count_nibbles_pair_avx512_icelake(data, caseless) };
            }
        }
        if eff >= SimdLevel::Avx512Bw && data.len() >= 64 {
            // SAFETY: `eff` guarantees AVX-512F + AVX-512BW + POPCNT support.
            return unsafe { count_nibbles_pair_avx512_bw(data, caseless) };
        }
        if eff >= SimdLevel::Avx2 && data.len() >= 32 {
            // SAFETY: `eff` guarantees AVX2 + POPCNT support.
            return unsafe { count_nibbles_pair_avx2(data, caseless) };
        }
    }
    let _ = level;
    count_nibbles_pair_scalar(data, caseless)
}

/// Reduces a pair of GFNI byte-accumulated halves `(acc_lo, acc_hi)` (up to 31 vectors each)
/// into `tot_lo64` (`bins 0..8`) and `tot_hi64` (`bins 8..16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
pub(crate) unsafe fn reduce_gfni_pair_add_u64(
    acc_lo: core::arch::x86_64::__m512i,
    acc_hi: core::arch::x86_64::__m512i,
    transpose_idx: core::arch::x86_64::__m512i,
    zero: core::arch::x86_64::__m512i,
    tot_lo64: &mut core::arch::x86_64::__m512i,
    tot_hi64: &mut core::arch::x86_64::__m512i,
) {
    use core::arch::x86_64::*;
    let g_lo = _mm512_permutexvar_epi8(transpose_idx, acc_lo);
    let g_hi = _mm512_permutexvar_epi8(transpose_idx, acc_hi);
    *tot_lo64 = _mm512_add_epi64(*tot_lo64, _mm512_sad_epu8(g_lo, zero));
    *tot_hi64 = _mm512_add_epi64(*tot_hi64, _mm512_sad_epu8(g_hi, zero));
}

/// Packs `(tot_lo64, tot_hi64)` (`8 × u64` each) into a single `16 × u32` ZMM vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
pub(crate) unsafe fn pack_u64_pair_to_u32_zmm(
    tot_lo64: core::arch::x86_64::__m512i,
    tot_hi64: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    let lo256 = _mm512_cvtepi64_epi32(tot_lo64);
    let hi256 = _mm512_cvtepi64_epi32(tot_hi64);
    _mm512_inserti32x8::<1>(_mm512_castsi256_si512(lo256), hi256)
}

/// Zero-divider `entropy_from_16` on AVX-512: dual-ZMM `VPERMT2PS` lookup for `c <= 31`,
/// masked L1D gather for `32..=256`, and vectorized `fast_log2_ps_avx512` only for `c > 256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vbmi,popcnt")]
#[inline]
pub(crate) unsafe fn entropy_from_16_avx512(
    counts: core::arch::x86_64::__m512i,
    len: usize,
    lut0: core::arch::x86_64::__m512,
    lut1: core::arch::x86_64::__m512,
) -> f32 {
    use core::arch::x86_64::*;
    if len <= 1 {
        return 0.0;
    }
    if _mm512_cmpeq_epi32_mask(counts, _mm512_set1_epi32(len as i32)) != 0 {
        return 0.0;
    }
    let mut terms = _mm512_permutex2var_ps(lut0, counts, lut1);
    let gt31 = _mm512_cmpgt_epu32_mask(counts, _mm512_set1_epi32(31));
    if gt31 != 0 {
        let le256 = _mm512_cmple_epu32_mask(counts, _mm512_set1_epi32(256));
        let gather_m = gt31 & le256;
        if gather_m != 0 {
            terms = unsafe {
                _mm512_mask_i32gather_ps::<4>(terms, gather_m, counts, C_LOG2_C_SMALL.as_ptr())
            };
        }
        let gt256 = gt31 & !le256;
        if gt256 != 0 {
            let cf = _mm512_cvtepi32_ps(counts);
            let safe_cf = _mm512_mask_blend_ps(gt256, _mm512_set1_ps(1.0), cf);
            let lg = unsafe { fast_log2_ps_avx512(safe_cf) };
            terms = _mm512_mask_mul_ps(terms, gt256, cf, lg);
        }
    }
    let sum = _mm512_reduce_add_ps(terms);
    (fast_log2_u32(len as u32) - sum / (len as f32)).clamp(0.0, 4.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,gfni,popcnt")]
unsafe fn count_nibbles_pair_avx512_gfni(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let basis = _mm512_set1_epi64(GFNI_TRANSPOSE_BASIS);
    let tr_idx = unsafe { _mm512_loadu_si512(TRANSPOSE_QWORD_IDX.as_ptr().cast::<__m512i>()) };
    let mask_0f = _mm512_set1_epi8(0x0F);
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);
    let zero = _mm512_setzero_si512();

    let mut acc_lo_lo = zero;
    let mut acc_lo_hi = zero;
    let mut acc_hi_lo = zero;
    let mut acc_hi_hi = zero;
    let mut tot_lo_lo = zero;
    let mut tot_lo_hi = zero;
    let mut tot_hi_lo = zero;
    let mut tot_hi_hi = zero;
    let mut batch = 0u32;

    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
        }
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);

        let pl0 = _mm512_shuffle_epi8(lut_lo, v_lo);
        let pl1 = _mm512_shuffle_epi8(lut_hi, v_lo);
        let ph0 = _mm512_shuffle_epi8(lut_lo, v_hi);
        let ph1 = _mm512_shuffle_epi8(lut_hi, v_hi);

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

        batch += 1;
        if batch == 31 {
            unsafe {
                reduce_gfni_pair_add_u64(
                    acc_lo_lo,
                    acc_lo_hi,
                    tr_idx,
                    zero,
                    &mut tot_lo_lo,
                    &mut tot_lo_hi,
                );
                reduce_gfni_pair_add_u64(
                    acc_hi_lo,
                    acc_hi_hi,
                    tr_idx,
                    zero,
                    &mut tot_hi_lo,
                    &mut tot_hi_hi,
                );
            }
            acc_lo_lo = zero;
            acc_lo_hi = zero;
            acc_hi_lo = zero;
            acc_hi_hi = zero;
            batch = 0;
        }
        i += 64;
    }

    if i < len {
        let rem = len - i;
        let tail_m = (1u64 << rem) - 1;
        let mut v = unsafe { _mm512_maskz_loadu_epi8(tail_m, ptr.add(i).cast()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
        }
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);

        let pl0 = _mm512_maskz_shuffle_epi8(tail_m, lut_lo, v_lo);
        let pl1 = _mm512_maskz_shuffle_epi8(tail_m, lut_hi, v_lo);
        let ph0 = _mm512_maskz_shuffle_epi8(tail_m, lut_lo, v_hi);
        let ph1 = _mm512_maskz_shuffle_epi8(tail_m, lut_hi, v_hi);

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
        batch += 1;
    }

    if batch != 0 {
        unsafe {
            reduce_gfni_pair_add_u64(
                acc_lo_lo,
                acc_lo_hi,
                tr_idx,
                zero,
                &mut tot_lo_lo,
                &mut tot_lo_hi,
            );
            reduce_gfni_pair_add_u64(
                acc_hi_lo,
                acc_hi_hi,
                tr_idx,
                zero,
                &mut tot_hi_lo,
                &mut tot_hi_hi,
            );
        }
    }

    let hi_z = unsafe { pack_u64_pair_to_u32_zmm(tot_hi_lo, tot_hi_hi) };
    let lo_z = unsafe { pack_u64_pair_to_u32_zmm(tot_lo_lo, tot_lo_hi) };
    let mut hi = [0u32; 16];
    let mut lo = [0u32; 16];
    unsafe {
        _mm512_storeu_si512(hi.as_mut_ptr().cast::<__m512i>(), hi_z);
        _mm512_storeu_si512(lo.as_mut_ptr().cast::<__m512i>(), lo_z);
    }
    (hi, lo)
}

#[inline]
fn count_nibbles_pair_scalar(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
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
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(crate) unsafe fn fold_ascii_avx512(
    v: core::arch::x86_64::__m512i,
    gt_a_sub1: core::arch::x86_64::__m512i,
    lt_z_add1: core::arch::x86_64::__m512i,
    bit32: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    let m = _mm512_cmpgt_epi8_mask(v, gt_a_sub1) & _mm512_cmpgt_epi8_mask(lt_z_add1, v);
    _mm512_mask_blend_epi8(m, v, _mm512_or_si512(v, bit32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fold_ascii_avx2(
    v: core::arch::x86_64::__m256i,
    gt_a_sub1: core::arch::x86_64::__m256i,
    lt_z_add1: core::arch::x86_64::__m256i,
    bit32: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let m = _mm256_and_si256(
        _mm256_cmpgt_epi8(v, gt_a_sub1),
        _mm256_cmpgt_epi8(lt_z_add1, v),
    );
    _mm256_or_si256(v, _mm256_and_si256(m, bit32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg,popcnt")]
unsafe fn count_nibbles_pair_avx512_icelake(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm512_set1_epi8(0x0F);
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);

    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
        }
        let first = if caseless {
            fold_ascii_byte(unsafe { *ptr.add(i) })
        } else {
            unsafe { *ptr.add(i) }
        };
        if _mm512_cmpneq_epi8_mask(v, _mm512_set1_epi8(first as i8)) == 0 {
            acc_hi.add_n((first >> 4) as usize, 64);
            acc_lo.add_n((first & 0x0F) as usize, 64);
            i += 64;
            continue;
        }
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        unsafe {
            acc_lo.push_icelake(v_lo, lut_lo, lut_hi);
            acc_hi.push_icelake(v_hi, lut_lo, lut_hi);
        }
        i += 64;
    }
    for &raw in &data[i..] {
        let b = if caseless { fold_ascii_byte(raw) } else { raw };
        acc_hi.add_one((b >> 4) as usize);
        acc_lo.add_one((b & 0x0F) as usize);
    }
    unsafe { (acc_hi.finish_icelake(), acc_lo.finish_icelake()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn count_nibbles_pair_avx512_bw(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let lut_lo = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm512_set1_epi8(0x0F);
    let gt_a_sub1 = _mm512_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm512_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm512_set1_epi8(0x20);

    let mut acc_hi = unsafe { Hist16Acc512::new() };
    let mut acc_lo = unsafe { Hist16Acc512::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let mut v = unsafe { _mm512_loadu_si512(ptr.add(i).cast::<__m512i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx512(v, gt_a_sub1, lt_z_add1, bit32) };
        }
        let first = if caseless {
            fold_ascii_byte(unsafe { *ptr.add(i) })
        } else {
            unsafe { *ptr.add(i) }
        };
        if _mm512_cmpneq_epi8_mask(v, _mm512_set1_epi8(first as i8)) == 0 {
            acc_hi.add_n((first >> 4) as usize, 64);
            acc_lo.add_n((first & 0x0F) as usize, 64);
            i += 64;
            continue;
        }
        let v_lo = _mm512_and_si512(v, mask_0f);
        let v_hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
        unsafe {
            acc_lo.push_bw(v_lo, lut_lo, lut_hi);
            acc_hi.push_bw(v_hi, lut_lo, lut_hi);
        }
        i += 64;
    }
    for &raw in &data[i..] {
        let b = if caseless { fold_ascii_byte(raw) } else { raw };
        acc_hi.add_one((b >> 4) as usize);
        acc_lo.add_one((b & 0x0F) as usize);
    }
    unsafe { (acc_hi.finish_bw(), acc_lo.finish_bw()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn count_nibbles_pair_avx2(data: &[u8], caseless: bool) -> ([u32; 16], [u32; 16]) {
    use core::arch::x86_64::*;
    let lut_lo =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_0_7_16.as_ptr().cast()) });
    let lut_hi =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LUT_8_15_16.as_ptr().cast()) });
    let mask_0f = _mm256_set1_epi8(0x0F);
    let gt_a_sub1 = _mm256_set1_epi8((b'A' - 1) as i8);
    let lt_z_add1 = _mm256_set1_epi8((b'Z' + 1) as i8);
    let bit32 = _mm256_set1_epi8(0x20);

    let mut acc_hi = unsafe { Hist16Acc256::new() };
    let mut acc_lo = unsafe { Hist16Acc256::new() };
    let ptr = data.as_ptr();
    let len = data.len();
    let mut i = 0usize;

    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let mut v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if caseless {
            v = unsafe { fold_ascii_avx2(v, gt_a_sub1, lt_z_add1, bit32) };
        }
        let first = if caseless {
            fold_ascii_byte(unsafe { *ptr.add(i) })
        } else {
            unsafe { *ptr.add(i) }
        };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(first as i8))) == -1i32 {
            acc_hi.add_n((first >> 4) as usize, 32);
            acc_lo.add_n((first & 0x0F) as usize, 32);
            i += 32;
            continue;
        }
        let v_lo = _mm256_and_si256(v, mask_0f);
        let v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        unsafe {
            acc_lo.push(v_lo, lut_lo, lut_hi);
            acc_hi.push(v_hi, lut_lo, lut_hi);
        }
        i += 32;
    }
    for &raw in &data[i..] {
        let b = if caseless { fold_ascii_byte(raw) } else { raw };
        acc_hi.add_one((b >> 4) as usize);
        acc_lo.add_one((b & 0x0F) as usize);
    }
    unsafe { (acc_hi.finish(), acc_lo.finish()) }
}
