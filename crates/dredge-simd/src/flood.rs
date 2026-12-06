use crate::platform::SimdLevel;

pub fn detect_flood_end(
    haystack: &[u8],
    start: usize,
    caseless: bool,
    level: SimdLevel,
) -> usize {
    if start >= haystack.len() {
        return haystack.len();
    }
    let seed = haystack[start];
    let (target, mask) = if caseless && seed.is_ascii_alphabetic() {
        (seed & 0xDF, 0xDFu8)
    } else {
        (seed, 0xFFu8)
    };

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && haystack.len() - start >= 64 {
            return unsafe { flood_avx512(haystack, start, target, mask) };
        }
        if level >= SimdLevel::Avx2 && haystack.len() - start >= 32 {
            return unsafe { flood_avx2(haystack, start, target, mask) };
        }
        if level >= SimdLevel::Sse42 && haystack.len() - start >= 16 {
            return unsafe { flood_sse42(haystack, start, target, mask) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon && haystack.len() - start >= 16 {
            return unsafe { flood_neon(haystack, start, target, mask) };
        }
    }
    flood_scalar(haystack, start, target, mask)
}

#[inline]
fn flood_scalar(haystack: &[u8], start: usize, target: u8, mask: u8) -> usize {
    let mut pos = start;
    while pos < haystack.len() && (haystack[pos] & mask) == target {
        pos += 1;
    }
    pos
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn flood_sse42(haystack: &[u8], start: usize, target: u8, mask: u8) -> usize {
    use core::arch::x86_64::*;
    let v_t = _mm_set1_epi8(target as i8);
    let v_m = _mm_set1_epi8(mask as i8);
    let ptr = haystack.as_ptr();
    let mut i = start;
    while i + 16 <= haystack.len() {
        let c = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let eq = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(c, v_m), v_t)) as u32;
        if eq != 0xFFFF {
            let diff = (!eq) & 0xFFFF;
            return i + diff.trailing_zeros() as usize;
        }
        i += 16;
    }
    flood_scalar(haystack, i, target, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn flood_avx2(haystack: &[u8], start: usize, target: u8, mask: u8) -> usize {
    use core::arch::x86_64::*;
    let v_t = _mm256_set1_epi8(target as i8);
    let v_m = _mm256_set1_epi8(mask as i8);
    let ptr = haystack.as_ptr();
    let mut i = start;
    while i + 32 <= haystack.len() {
        let c = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(c, v_m), v_t)) as u32;
        if eq != u32::MAX {
            let diff = !eq;
            return i + diff.trailing_zeros() as usize;
        }
        i += 32;
    }
    flood_scalar(haystack, i, target, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn flood_avx512(haystack: &[u8], start: usize, target: u8, mask: u8) -> usize {
    use core::arch::x86_64::*;
    let v_t = _mm512_set1_epi8(target as i8);
    let v_m = _mm512_set1_epi8(mask as i8);
    let ptr = haystack.as_ptr();
    let mut i = start;
    while i + 64 <= haystack.len() {
        let c = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let neq = _mm512_cmpneq_epi8_mask(_mm512_and_si512(c, v_m), v_t);
        if neq != 0 {
            return i + neq.trailing_zeros() as usize;
        }
        i += 64;
    }
    flood_scalar(haystack, i, target, mask)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn flood_neon(haystack: &[u8], start: usize, target: u8, mask: u8) -> usize {
    use core::arch::aarch64::*;
    let v_t = vdupq_n_u8(target);
    let v_m = vdupq_n_u8(mask);
    let ptr = haystack.as_ptr();
    let mut i = start;
    while i + 16 <= haystack.len() {
        let c = unsafe { vld1q_u8(ptr.add(i)) };
        let eq = vceqq_u8(vandq_u8(c, v_m), v_t);
        if vminvq_u8(eq) == 0 {
            break;
        }
        i += 16;
    }
    flood_scalar(haystack, i, target, mask)
}
