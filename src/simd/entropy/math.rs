#![forbid(unsafe_code)]

//! Zero-`libm` floating-point and fixed-point math primitives for fast entropy calculation.

/// Scale factor for Q8.8 fixed-point entropy bounds (`1.0` bit/byte = `256`).
pub const ENTROPY_Q8_SCALE: u16 = 256;

/// Maximum representable entropy in Q8.8 fixed-point (`8.0` bits/byte = `2048`).
pub const MAX_ENTROPY_Q8: u16 = 8 * ENTROPY_Q8_SCALE;

const LN2_F64: f64 = core::f64::consts::LN_2;
const INV_LN2_F64: f64 = core::f64::consts::LOG2_E;
const INV_LN2_F32: f32 = core::f32::consts::LOG2_E;
const EULER_GAMMA_F64: f64 = core::f64::consts::EULER_GAMMA;
const SQRT2_F32: f32 = core::f32::consts::SQRT_2;

/// Converts a finite entropy value in `[0.0, 8.0]` bits/byte into rounded Q8.8 fixed-point.
#[inline]
#[must_use]
pub fn entropy_f32_to_q8(bits: f32) -> Option<u16> {
    if bits.is_finite() && (0.0..=8.0).contains(&bits) {
        Some((bits * f32::from(ENTROPY_Q8_SCALE)).round() as u16)
    } else {
        None
    }
}

/// Converts a Q8.8 fixed-point entropy value into `f32` bits/byte.
#[inline]
#[must_use]
pub const fn entropy_q8_to_f32(q8: u16) -> f32 {
    (q8 as f32) * (1.0 / (ENTROPY_Q8_SCALE as f32))
}

/// Rounds and clamps a measured entropy value into `0..=MAX_ENTROPY_Q8` (`0..=2048`).
///
/// Uses rounding rather than truncation so exact powers of two (e.g. `4.0`) do not drop
/// to `1023` under minor floating-point rounding drift.
#[inline]
#[must_use]
pub fn clamp_entropy_to_q8(bits: f32) -> u16 {
    if !bits.is_finite() || bits <= 0.0 {
        return 0;
    }
    if bits >= 8.0 {
        return MAX_ENTROPY_Q8;
    }
    (bits * f32::from(ENTROPY_Q8_SCALE))
        .round()
        .clamp(0.0, f32::from(MAX_ENTROPY_Q8)) as u16
}

/// Compile-time exact `log2(x)` for positive finite `f64` using range reduction + atanh series.
const fn const_log2_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut m = x;
    let mut exp: i32 = 0;
    while m >= 2.0 {
        m *= 0.5;
        exp += 1;
    }
    while m < 1.0 {
        m *= 2.0;
        exp -= 1;
    }
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut acc = 0.0;
    let mut pow = u;
    let mut k = 1usize;
    while k <= 25 {
        acc += pow / (k as f64);
        pow *= u2;
        k += 2;
    }
    (exp as f64) + 2.0 * acc * INV_LN2_F64
}

const fn build_log2_small() -> [f32; 257] {
    let mut t = [0.0f32; 257];
    let mut i = 1usize;
    while i <= 256 {
        t[i] = const_log2_f64(i as f64) as f32;
        i += 1;
    }
    t
}

const fn build_c_log2_c_small() -> [f32; 257] {
    let mut t = [0.0f32; 257];
    let mut i = 2usize;
    while i <= 256 {
        t[i] = ((i as f64) * const_log2_f64(i as f64)) as f32;
        i += 1;
    }
    t
}

const fn build_harmonic_div_ln2_small() -> [f32; 257] {
    let mut t = [0.0f32; 257];
    let mut h = 0.0f64;
    let mut i = 2usize;
    while i <= 256 {
        h += 1.0 / ((i - 1) as f64);
        t[i] = (h * INV_LN2_F64) as f32;
        i += 1;
    }
    t
}

const fn build_c_harmonic_log2_small() -> [f32; 257] {
    let mut t = [0.0f32; 257];
    let mut h = 0.0f64;
    let mut i = 2usize;
    while i <= 256 {
        h += 1.0 / ((i - 1) as f64);
        t[i] = ((i as f64) * h * INV_LN2_F64) as f32;
        i += 1;
    }
    t
}

const fn build_term_q24_small() -> [u64; 257] {
    let mut t = [0u64; 257];
    let scale = (1u64 << 24) as f64;
    let mut i = 2usize;
    while i <= 256 {
        let v = (i as f64) * const_log2_f64(i as f64) * scale;
        t[i] = (v + 0.5) as u64;
        i += 1;
    }
    t
}

const fn build_delta_c_log2_c_64() -> [f32; 64] {
    let mut t = [0.0f32; 64];
    let mut m = 1usize;
    while m < 64 {
        let a = ((m + 1) as f64) * const_log2_f64((m + 1) as f64);
        let b = (m as f64) * const_log2_f64(m as f64);
        t[m] = (a - b) as f32;
        m += 1;
    }
    t
}

/// Precomputed `log2(n)` for `0..=256` (`0 -> 0.0`).
pub const LOG2_SMALL: [f32; 257] = build_log2_small();

/// Precomputed `c * log2(c)` for `0..=256` (`0, 1 -> 0.0`).
pub const C_LOG2_C_SMALL: [f32; 257] = build_c_log2_c_small();

/// Precomputed first-difference `(m + 1) * log2(m + 1) - m * log2(m)` for `m in 0..64`
/// (`[0] = 0.0`), used by branchless AVX-512CD conflict-count short Shannon entropy.
pub const DELTA_C_LOG2_C_64: [f32; 64] = build_delta_c_log2_c_64();

/// Shared `atanh` series coefficients for scalar and SIMD `log2(x)` (`x in [sqrt(1/2), sqrt(2)]`).
pub const LOG2_ATANH_C1: f32 = 2.0 * INV_LN2_F32;
pub const LOG2_ATANH_C3: f32 = (2.0 / 3.0) * INV_LN2_F32;
pub const LOG2_ATANH_C5: f32 = (2.0 / 5.0) * INV_LN2_F32;
pub const LOG2_ATANH_C7: f32 = (2.0 / 7.0) * INV_LN2_F32;

/// Precomputed `H_{n-1} / ln(2)` for `0..=256` (`0, 1 -> 0.0`).
pub const HARMONIC_DIV_LN2_SMALL: [f32; 257] = build_harmonic_div_ln2_small();

/// Precomputed `c * H_{c-1} / ln(2)` for `0..=256` (`0, 1 -> 0.0`).
pub const C_HARMONIC_LOG2_SMALL: [f32; 257] = build_c_harmonic_log2_small();

const fn build_delta_q24_small() -> [i64; 256] {
    let mut t = [0i64; 256];
    let mut c = 0usize;
    while c < 256 {
        t[c] = TERM_Q24_SMALL[c + 1] as i64 - TERM_Q24_SMALL[c] as i64;
        c += 1;
    }
    t
}

/// Precomputed Q24-scaled `round(c * log2(c) * 2^24)` for `0..=256`.
pub const TERM_Q24_SMALL: [u64; 257] = build_term_q24_small();

/// Precomputed Q24 first differences `TERM_Q24_SMALL[c + 1] - TERM_Q24_SMALL[c]` for `0..256`.
pub const DELTA_Q24_SMALL: [i64; 256] = build_delta_q24_small();

/// High-accuracy zero-`libm` base-2 logarithm for positive finite `f32`.
///
/// Exact at powers of two; max relative error `< 1e-7`.
#[inline]
#[must_use]
pub fn fast_log2_f32(x: f32) -> f32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > SQRT2_F32 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly = LOG2_ATANH_C7.mul_add(u2, LOG2_ATANH_C5);
    let poly = poly.mul_add(u2, LOG2_ATANH_C3);
    let poly = poly.mul_add(u2, LOG2_ATANH_C1);
    u.mul_add(poly, exp as f32)
}

/// High-accuracy zero-`libm` base-2 logarithm for positive finite `f64`.
#[inline]
#[must_use]
pub fn fast_log2_f64(x: f64) -> f64 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i64) - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    const C1: f64 = 2.0 * INV_LN2_F64;
    const C3: f64 = (2.0 / 3.0) * INV_LN2_F64;
    const C5: f64 = (2.0 / 5.0) * INV_LN2_F64;
    const C7: f64 = (2.0 / 7.0) * INV_LN2_F64;
    const C9: f64 = (2.0 / 9.0) * INV_LN2_F64;
    const C11: f64 = (2.0 / 11.0) * INV_LN2_F64;
    const C13: f64 = (2.0 / 13.0) * INV_LN2_F64;
    let p = C13.mul_add(u2, C11);
    let p = p.mul_add(u2, C9);
    let p = p.mul_add(u2, C7);
    let p = p.mul_add(u2, C5);
    let p = p.mul_add(u2, C3);
    let p = p.mul_add(u2, C1);
    u.mul_add(p, exp as f64)
}

/// Fast zero-`libm` `log2(n)` for `u32` (`0 -> 0.0`).
#[inline]
#[must_use]
pub fn fast_log2_u32(n: u32) -> f32 {
    if n <= 256 {
        LOG2_SMALL[n as usize]
    } else {
        fast_log2_f32(n as f32)
    }
}

/// Fast zero-`libm` `log2(n)` for `u64` (`0 -> 0.0`).
#[inline]
#[must_use]
pub fn fast_log2_u64(n: u64) -> f64 {
    if n == 0 {
        0.0
    } else if n <= 256 {
        f64::from(LOG2_SMALL[n as usize])
    } else {
        fast_log2_f64(n as f64)
    }
}

/// Computes `c * log2(c)` with table lookup for `c <= 256` and zero-`libm` polynomial otherwise.
#[inline]
#[must_use]
pub fn c_log2_c(c: u32) -> f32 {
    if c <= 256 {
        C_LOG2_C_SMALL[c as usize]
    } else {
        (c as f32) * fast_log2_f32(c as f32)
    }
}

/// Computes `c * log2(c)` in `f64` for large-window and accumulator calculations.
#[inline]
#[must_use]
pub fn c_log2_c_f64(c: u64) -> f64 {
    if c <= 1 {
        0.0
    } else if c <= 256 {
        f64::from(C_LOG2_C_SMALL[c as usize])
    } else {
        (c as f64) * fast_log2_f64(c as f64)
    }
}

/// Computes `H_{n-1} / ln(2)` for Grassberger finite-sample entropy correction.
///
/// For `n <= 1`, returns `0.0`. For `n <= 256`, uses the exact precomputed table.
/// For `n > 256`, uses the Euler-Maclaurin asymptotic expansion (error `< 1e-7`).
#[inline]
#[must_use]
pub fn harmonic_div_ln2(n: u32) -> f32 {
    if n <= 256 {
        HARMONIC_DIV_LN2_SMALL[n as usize]
    } else {
        let nf = f64::from(n);
        let h_prev =
            (fast_log2_f64(nf) * LN2_F64) + EULER_GAMMA_F64 - (0.5 / nf) - (1.0 / (12.0 * nf * nf));
        (h_prev * INV_LN2_F64) as f32
    }
}

/// Computes `c * H_{c-1} / ln(2)` for Grassberger finite-sample entropy correction.
#[inline]
#[must_use]
pub fn c_harmonic_div_ln2(c: u32) -> f32 {
    if c <= 256 {
        C_HARMONIC_LOG2_SMALL[c as usize]
    } else {
        (c as f32) * harmonic_div_ln2(c)
    }
}

/// Computes Q24-scaled `round(c * log2(c) * 2^24)` for any count `c`.
#[inline]
#[must_use]
pub fn term_q24(c: usize) -> u64 {
    if c <= 256 {
        TERM_Q24_SMALL[c]
    } else {
        let cf = c as f64;
        let scale = (1u64 << 24) as f64;
        (cf * fast_log2_f64(cf) * scale + 0.5) as u64
    }
}

/// Exact expected MLE Shannon entropy (bits/byte) for `sample_len` i.i.d. uniform draws
/// from an alphabet of size `alpha_size`.
#[inline]
#[must_use]
pub fn expected_uniform_entropy(alpha_size: u32, sample_len: usize) -> f32 {
    if sample_len <= 1 || alpha_size <= 1 {
        return 0.0;
    }
    let k = f64::from(alpha_size);
    let n = sample_len;
    if n <= 64 {
        let nf = n as f64;
        let p = 1.0 / k;
        let q = 1.0 - p;
        // Start with P(X = 0) = q^n.
        let mut prob = 1.0f64;
        for _ in 0..n {
            prob *= q;
        }
        let ratio = p / q;
        let mut sum = 0.0f64;
        // Advance to X = 1
        prob *= nf * ratio;
        for c in 2..=n {
            prob *= ((n - c + 1) as f64) / (c as f64) * ratio;
            let cf = c as f64;
            sum += prob * cf * fast_log2_f64(cf);
        }
        let h = fast_log2_f64(nf) - (k / nf) * sum;
        h.clamp(0.0, 8.0) as f32
    } else {
        // Miller-Madow large-sample approximation: log2(K) - (K - 1) / (2 * N * ln 2)
        let nf = n as f64;
        let max_h = fast_log2_f64(k);
        let bias = (k - 1.0) / (2.0 * nf * LN2_F64);
        let ceiling = fast_log2_f64(nf).min(max_h);
        (max_h - bias).clamp(0.0, ceiling) as f32
    }
}

/// ASCII character-class fold for caseless byte entropy.
#[inline(always)]
pub(crate) const fn fold_ascii_byte(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

/// Computes `entropy` from raw nibble frequency array of length 16.
#[inline]
pub(crate) fn entropy_from_16(counts: &[u32; 16], len: usize) -> f32 {
    if len <= 1 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for &c in counts {
        if c as usize == len {
            return 0.0;
        }
        if c > 1 {
            sum += c_log2_c(c);
        }
    }
    let h = fast_log2_u32(len as u32) - sum / (len as f32);
    h.clamp(0.0, 4.0)
}
