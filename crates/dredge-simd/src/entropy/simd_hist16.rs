//! Shared register-resident 16-bin Harley–Seal CSA histogram kernels and SIMD `log2` helpers.
//!
//! Used by `probe` (nibble histograms & lag diagnostics), `profile` (short/long reduction and
//! 4×4 class transition entropy `H_1`), and `accumulator` (Jensen-Shannon divergence).

use crate::entropy::math::fold_ascii_byte;
#[cfg(target_arch = "x86_64")]
use crate::entropy::math::{LOG2_ATANH_C1, LOG2_ATANH_C3, LOG2_ATANH_C5, LOG2_ATANH_C7};
use crate::platform::SimdLevel;
#[cfg(target_arch = "x86_64")]
use crate::platform::host_has_avx512_icelake;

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
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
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
#[target_feature(enable = "avx512f,avx512bw")]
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
#[target_feature(enable = "avx2")]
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

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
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

    #[target_feature(enable = "avx512f,avx512bw")]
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

    #[target_feature(enable = "avx2")]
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

/// Counts nibble frequencies `(hi, lo)` across `data` using register-resident CSA trees.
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
        if level >= SimdLevel::Avx512Bw && data.len() >= 64 {
            if host_has_avx512_icelake() {
                // SAFETY: `host_has_avx512_icelake()` guarantees AVX-512F/BW/VL/DQ/CD/VBMI/BITALG/VPOPCNTDQ.
                return unsafe { count_nibbles_pair_avx512_icelake(data, caseless) };
            }
            // SAFETY: `level` guarantees AVX-512F + AVX-512BW support.
            return unsafe { count_nibbles_pair_avx512_bw(data, caseless) };
        }
        if level >= SimdLevel::Avx2 && data.len() >= 32 {
            // SAFETY: `level` guarantees AVX2 support.
            return unsafe { count_nibbles_pair_avx2(data, caseless) };
        }
    }
    let _ = level;
    count_nibbles_pair_scalar(data, caseless)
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
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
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
#[target_feature(enable = "avx512f,avx512bw")]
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
#[target_feature(enable = "avx2")]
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
