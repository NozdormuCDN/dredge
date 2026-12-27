use crate::simd::platform::SimdLevel;

#[inline]
fn ascii_pair(b: u8, caseless: bool) -> (u8, u8) {
    if caseless && b.is_ascii_alphabetic() {
        (b.to_ascii_lowercase(), b.to_ascii_uppercase())
    } else {
        (b, b)
    }
}

pub fn vermicelli_find_byte(
    haystack: &[u8],
    needle: u8,
    caseless: bool,
    level: SimdLevel,
) -> Option<usize> {
    let (lo, hi) = ascii_pair(needle, caseless);
    if level == SimdLevel::Scalar {
        return haystack.iter().position(|&b| b == lo || b == hi);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(level, SimdLevel::Avx512Bw | SimdLevel::Avx512Vbmi) && haystack.len() >= 64 {
            return unsafe { find_byte_avx512(haystack, needle, caseless) };
        }
    }
    if lo == hi {
        memchr::memchr(lo, haystack)
    } else {
        memchr::memchr2(lo, hi, haystack)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_byte_avx512(haystack: &[u8], needle: u8, caseless: bool) -> Option<usize> {
    use core::arch::x86_64::*;
    let (t, m) = prep_case(needle, caseless);
    let v_t = _mm512_set1_epi8(t as i8);
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let mut i = 0usize;

    if m == 0xFF {
        while i + 128 <= len {
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(c0, v_t);
            let m1 = _mm512_cmpeq_epi8_mask(c1, v_t);
            if (m0 | m1) != 0 {
                return if m0 != 0 {
                    Some(i + m0.trailing_zeros() as usize)
                } else {
                    Some(i + 64 + m1.trailing_zeros() as usize)
                };
            }
            i += 128;
        }
        while i + 64 <= len {
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(c0, v_t);
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < len {
            let tail = len - 64;
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(c0, v_t);
            if m0 != 0 {
                return Some(tail + m0.trailing_zeros() as usize);
            }
        }
    } else {
        let v_m = _mm512_set1_epi8(m as i8);
        while i + 128 <= len {
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c0, v_m), v_t);
            let m1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1, v_m), v_t);
            if (m0 | m1) != 0 {
                return if m0 != 0 {
                    Some(i + m0.trailing_zeros() as usize)
                } else {
                    Some(i + 64 + m1.trailing_zeros() as usize)
                };
            }
            i += 128;
        }
        while i + 64 <= len {
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c0, v_m), v_t);
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < len {
            let tail = len - 64;
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
            let m0 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c0, v_m), v_t);
            if m0 != 0 {
                return Some(tail + m0.trailing_zeros() as usize);
            }
        }
    }
    None
}

pub fn vermicelli_rfind_byte(
    haystack: &[u8],
    needle: u8,
    caseless: bool,
    level: SimdLevel,
) -> Option<usize> {
    let (lo, hi) = ascii_pair(needle, caseless);
    if level == SimdLevel::Scalar {
        return haystack.iter().rposition(|&b| b == lo || b == hi);
    }
    if lo == hi {
        memchr::memrchr(lo, haystack)
    } else {
        memchr::memrchr2(lo, hi, haystack)
    }
}

pub fn vermicelli_find_double(
    haystack: &[u8],
    b1: u8,
    b2: u8,
    caseless: bool,
    level: SimdLevel,
) -> Option<usize> {
    if haystack.len() < 2 {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match level {
            SimdLevel::Avx512Bw | SimdLevel::Avx512Vbmi => {
                if haystack.len() >= 65 {
                    return unsafe { find_double_avx512(haystack, b1, b2, caseless) };
                }
                if haystack.len() >= 33 {
                    return unsafe { find_double_avx2(haystack, b1, b2, caseless) };
                }
                if haystack.len() >= 17 {
                    return unsafe { find_double_sse42(haystack, b1, b2, caseless) };
                }
            }
            SimdLevel::Avx2 => {
                if haystack.len() >= 33 {
                    return unsafe { find_double_avx2(haystack, b1, b2, caseless) };
                }
                if haystack.len() >= 17 {
                    return unsafe { find_double_sse42(haystack, b1, b2, caseless) };
                }
            }
            SimdLevel::Sse42 if haystack.len() >= 17 => {
                return unsafe { find_double_sse42(haystack, b1, b2, caseless) };
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon && haystack.len() >= 17 {
            return unsafe { find_double_neon(haystack, b1, b2, caseless) };
        }
    }
    find_double_scalar(haystack, b1, b2, caseless)
}

fn find_double_scalar(haystack: &[u8], b1: u8, b2: u8, caseless: bool) -> Option<usize> {
    let (l1, u1) = ascii_pair(b1, caseless);
    let (l2, u2) = ascii_pair(b2, caseless);
    haystack
        .windows(2)
        .position(|w| (w[0] == l1 || w[0] == u1) && (w[1] == l2 || w[1] == u2))
}

#[inline]
fn prep_case(b: u8, caseless: bool) -> (u8, u8) {
    if caseless && b.is_ascii_alphabetic() {
        (b & 0xDF, 0xDF)
    } else {
        (b, 0xFF)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn find_double_sse42(haystack: &[u8], b1: u8, b2: u8, caseless: bool) -> Option<usize> {
    use core::arch::x86_64::*;
    let (t1, m1) = prep_case(b1, caseless);
    let (t2, m2) = prep_case(b2, caseless);
    let v_t1 = _mm_set1_epi8(t1 as i8);
    let v_m1 = _mm_set1_epi8(m1 as i8);
    let v_t2 = _mm_set1_epi8(t2 as i8);
    let v_m2 = _mm_set1_epi8(m2 as i8);

    let ptr = haystack.as_ptr();
    let max_pos = haystack.len() - 1;
    let mut i = 0usize;
    while i + 16 <= max_pos {
        let c1 = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let c2 = unsafe { _mm_loadu_si128(ptr.add(i + 1) as *const __m128i) };
        let eq1 = _mm_cmpeq_epi8(_mm_and_si128(c1, v_m1), v_t1);
        let eq2 = _mm_cmpeq_epi8(_mm_and_si128(c2, v_m2), v_t2);
        let mask = _mm_movemask_epi8(_mm_and_si128(eq1, eq2)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < max_pos {
        let tail = max_pos - 16;
        let c1 = unsafe { _mm_loadu_si128(ptr.add(tail) as *const __m128i) };
        let c2 = unsafe { _mm_loadu_si128(ptr.add(tail + 1) as *const __m128i) };
        let eq1 = _mm_cmpeq_epi8(_mm_and_si128(c1, v_m1), v_t1);
        let eq2 = _mm_cmpeq_epi8(_mm_and_si128(c2, v_m2), v_t2);
        let mask = _mm_movemask_epi8(_mm_and_si128(eq1, eq2)) as u32;
        if mask != 0 {
            return Some(tail + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_double_avx2(haystack: &[u8], b1: u8, b2: u8, caseless: bool) -> Option<usize> {
    use core::arch::x86_64::*;
    let (t1, m1) = prep_case(b1, caseless);
    let (t2, m2) = prep_case(b2, caseless);
    let v_t1 = _mm256_set1_epi8(t1 as i8);
    let v_m1 = _mm256_set1_epi8(m1 as i8);
    let v_t2 = _mm256_set1_epi8(t2 as i8);
    let v_m2 = _mm256_set1_epi8(m2 as i8);

    let ptr = haystack.as_ptr();
    let max_pos = haystack.len() - 1;
    let mut i = 0usize;
    while i + 32 <= max_pos {
        let c1 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let c2 = unsafe { _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i) };
        let eq1 = _mm256_cmpeq_epi8(_mm256_and_si256(c1, v_m1), v_t1);
        let eq2 = _mm256_cmpeq_epi8(_mm256_and_si256(c2, v_m2), v_t2);
        let mask = _mm256_movemask_epi8(_mm256_and_si256(eq1, eq2)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < max_pos {
        let tail = max_pos - 32;
        let c1 = unsafe { _mm256_loadu_si256(ptr.add(tail) as *const __m256i) };
        let c2 = unsafe { _mm256_loadu_si256(ptr.add(tail + 1) as *const __m256i) };
        let eq1 = _mm256_cmpeq_epi8(_mm256_and_si256(c1, v_m1), v_t1);
        let eq2 = _mm256_cmpeq_epi8(_mm256_and_si256(c2, v_m2), v_t2);
        let mask = _mm256_movemask_epi8(_mm256_and_si256(eq1, eq2)) as u32;
        if mask != 0 {
            return Some(tail + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_double_avx512(haystack: &[u8], b1: u8, b2: u8, caseless: bool) -> Option<usize> {
    use core::arch::x86_64::*;
    let (t1, m1) = prep_case(b1, caseless);
    let (t2, m2) = prep_case(b2, caseless);
    let v_t1 = _mm512_set1_epi8(t1 as i8);
    let v_m1 = _mm512_set1_epi8(m1 as i8);
    let v_t2 = _mm512_set1_epi8(t2 as i8);
    let v_m2 = _mm512_set1_epi8(m2 as i8);

    let ptr = haystack.as_ptr();
    let max_pos = haystack.len() - 1;
    let mut i = 0usize;
    while i + 64 <= max_pos {
        let c1 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let c2 = unsafe { _mm512_loadu_si512(ptr.add(i + 1) as *const __m512i) };
        let eq1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1, v_m1), v_t1);
        let eq2 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2, v_m2), v_t2);
        let mask = eq1 & eq2;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    if i < max_pos {
        let tail = max_pos - 64;
        let c1 = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
        let c2 = unsafe { _mm512_loadu_si512(ptr.add(tail + 1) as *const __m512i) };
        let eq1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1, v_m1), v_t1);
        let eq2 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2, v_m2), v_t2);
        let mask = eq1 & eq2;
        if mask != 0 {
            return Some(tail + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_double_neon(haystack: &[u8], b1: u8, b2: u8, caseless: bool) -> Option<usize> {
    use core::arch::aarch64::*;
    let (t1, m1) = prep_case(b1, caseless);
    let (t2, m2) = prep_case(b2, caseless);
    let v_t1 = vdupq_n_u8(t1);
    let v_m1 = vdupq_n_u8(m1);
    let v_t2 = vdupq_n_u8(t2);
    let v_m2 = vdupq_n_u8(m2);

    let ptr = haystack.as_ptr();
    let max_pos = haystack.len() - 1;
    let mut i = 0usize;
    while i + 16 <= max_pos {
        let c1 = unsafe { vld1q_u8(ptr.add(i)) };
        let c2 = unsafe { vld1q_u8(ptr.add(i + 1)) };
        let eq1 = vceqq_u8(vandq_u8(c1, v_m1), v_t1);
        let eq2 = vceqq_u8(vandq_u8(c2, v_m2), v_t2);
        let both = vandq_u8(eq1, eq2);
        if vmaxvq_u8(both) != 0 {
            let mut lanes = [0u8; 16];
            unsafe { vst1q_u8(lanes.as_mut_ptr(), both) };
            for (k, &v) in lanes.iter().enumerate() {
                if v != 0 {
                    return Some(i + k);
                }
            }
        }
        i += 16;
    }
    find_double_scalar(&haystack[i..], b1, b2, caseless).map(|off| i + off)
}
