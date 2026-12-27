use crate::simd::platform::SimdLevel;
use crate::simd::rarity::select_rare_pair;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedPairMask {
    pub needle_len: u16,
    pub offset1: u8,
    pub offset2: u8,
    pub target1: u8,
    pub mask1: u8,
    pub target2: u8,
    pub mask2: u8,
}

impl PackedPairMask {
    pub fn new(needle: &[u8], caseless: bool) -> Self {
        assert!(needle.len() >= 2);
        let prefix = &needle[..needle.len().min(256)];
        let (o1, o2) = select_rare_pair(prefix, caseless);
        let (target1, mask1) = encode_case(prefix[o1], caseless);
        let (target2, mask2) = encode_case(prefix[o2], caseless);
        Self {
            needle_len: needle.len().min(u16::MAX as usize) as u16,
            offset1: o1 as u8,
            offset2: o2 as u8,
            target1,
            mask1,
            target2,
            mask2,
        }
    }

    pub fn find_candidate(&self, haystack: &[u8], level: SimdLevel) -> Option<usize> {
        let min_len = (self.needle_len as usize).max(self.offset2 as usize + 1);
        if haystack.len() < min_len {
            return None;
        }
        let max_start = haystack.len() - min_len;
        #[cfg(target_arch = "x86_64")]
        {
            match level {
                SimdLevel::Avx512Bw | SimdLevel::Avx512Vbmi => {
                    if max_start + 1 >= 64 {
                        return unsafe { self.find_avx512(haystack, max_start) };
                    }
                    if max_start + 1 >= 32 {
                        return unsafe { self.find_avx2(haystack, max_start) };
                    }
                    if max_start + 1 >= 16 {
                        return unsafe { self.find_sse42(haystack, max_start) };
                    }
                }
                SimdLevel::Avx2 => {
                    if max_start + 1 >= 32 {
                        return unsafe { self.find_avx2(haystack, max_start) };
                    }
                    if max_start + 1 >= 16 {
                        return unsafe { self.find_sse42(haystack, max_start) };
                    }
                }
                SimdLevel::Sse42 if max_start + 1 >= 16 => {
                    return unsafe { self.find_sse42(haystack, max_start) };
                }
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level >= SimdLevel::Neon && max_start + 1 >= 16 {
                return unsafe { self.find_neon(haystack, max_start) };
            }
        }
        self.find_scalar(haystack, 0, max_start)
    }

    #[inline]
    fn find_scalar(&self, haystack: &[u8], start: usize, max_start: usize) -> Option<usize> {
        let o1 = self.offset1 as usize;
        let o2 = self.offset2 as usize;
        (start..=max_start).find(|&pos| {
            (haystack[pos + o1] & self.mask1) == self.target1
                && (haystack[pos + o2] & self.mask2) == self.target2
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    unsafe fn find_sse42(&self, haystack: &[u8], max_start: usize) -> Option<usize> {
        use core::arch::x86_64::*;
        let v_t1 = _mm_set1_epi8(self.target1 as i8);
        let v_m1 = _mm_set1_epi8(self.mask1 as i8);
        let v_t2 = _mm_set1_epi8(self.target2 as i8);
        let v_m2 = _mm_set1_epi8(self.mask2 as i8);
        let ptr = haystack.as_ptr();
        let o1 = self.offset1 as usize;
        let o2 = self.offset2 as usize;
        let count = max_start + 1;
        let mut i = 0usize;
        while i + 16 <= count {
            let c1 = unsafe { _mm_loadu_si128(ptr.add(i + o1) as *const __m128i) };
            let c2 = unsafe { _mm_loadu_si128(ptr.add(i + o2) as *const __m128i) };
            let m = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(c1, v_m1), v_t1),
                _mm_cmpeq_epi8(_mm_and_si128(c2, v_m2), v_t2),
            );
            let bits = _mm_movemask_epi8(m) as u32;
            if bits != 0 {
                return Some(i + bits.trailing_zeros() as usize);
            }
            i += 16;
        }
        if i < count {
            let tail = count - 16;
            let c1 = unsafe { _mm_loadu_si128(ptr.add(tail + o1) as *const __m128i) };
            let c2 = unsafe { _mm_loadu_si128(ptr.add(tail + o2) as *const __m128i) };
            let m = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(c1, v_m1), v_t1),
                _mm_cmpeq_epi8(_mm_and_si128(c2, v_m2), v_t2),
            );
            let bits = _mm_movemask_epi8(m) as u32;
            if bits != 0 {
                return Some(tail + bits.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn find_avx2(&self, haystack: &[u8], max_start: usize) -> Option<usize> {
        use core::arch::x86_64::*;
        let v_t1 = _mm256_set1_epi8(self.target1 as i8);
        let v_m1 = _mm256_set1_epi8(self.mask1 as i8);
        let v_t2 = _mm256_set1_epi8(self.target2 as i8);
        let v_m2 = _mm256_set1_epi8(self.mask2 as i8);
        let ptr = haystack.as_ptr();
        let o1 = self.offset1 as usize;
        let o2 = self.offset2 as usize;
        let count = max_start + 1;
        let mut i = 0usize;

        while i + 128 <= count {
            let mut combined = _mm256_setzero_si256();
            for step in [0usize, 32, 64, 96] {
                let c1 = unsafe { _mm256_loadu_si256(ptr.add(i + step + o1) as *const __m256i) };
                let c2 = unsafe { _mm256_loadu_si256(ptr.add(i + step + o2) as *const __m256i) };
                let hit = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(c1, v_m1), v_t1),
                    _mm256_cmpeq_epi8(_mm256_and_si256(c2, v_m2), v_t2),
                );
                combined = _mm256_or_si256(combined, hit);
            }
            if _mm256_movemask_epi8(combined) != 0 {
                break;
            }
            i += 128;
        }

        while i + 32 <= count {
            let c1 = unsafe { _mm256_loadu_si256(ptr.add(i + o1) as *const __m256i) };
            let c2 = unsafe { _mm256_loadu_si256(ptr.add(i + o2) as *const __m256i) };
            let m = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(c1, v_m1), v_t1),
                _mm256_cmpeq_epi8(_mm256_and_si256(c2, v_m2), v_t2),
            );
            let bits = _mm256_movemask_epi8(m) as u32;
            if bits != 0 {
                return Some(i + bits.trailing_zeros() as usize);
            }
            i += 32;
        }

        if i < count {
            let tail = count - 32;
            let c1 = unsafe { _mm256_loadu_si256(ptr.add(tail + o1) as *const __m256i) };
            let c2 = unsafe { _mm256_loadu_si256(ptr.add(tail + o2) as *const __m256i) };
            let m = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(c1, v_m1), v_t1),
                _mm256_cmpeq_epi8(_mm256_and_si256(c2, v_m2), v_t2),
            );
            let bits = _mm256_movemask_epi8(m) as u32;
            if bits != 0 {
                return Some(tail + bits.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn find_avx512(&self, haystack: &[u8], max_start: usize) -> Option<usize> {
        use core::arch::x86_64::*;
        let v_t1 = _mm512_set1_epi8(self.target1 as i8);
        let v_t2 = _mm512_set1_epi8(self.target2 as i8);
        let ptr = haystack.as_ptr();
        let o1 = self.offset1 as usize;
        let o2 = self.offset2 as usize;
        let count = max_start + 1;
        let mut i = 0usize;

        if self.mask1 == 0xFF && self.mask2 == 0xFF {
            while i + 128 <= count {
                let c1a = unsafe { _mm512_loadu_si512(ptr.add(i + o1) as *const __m512i) };
                let c2a = unsafe { _mm512_loadu_si512(ptr.add(i + o2) as *const __m512i) };
                let b0 = _mm512_cmpeq_epi8_mask(c1a, v_t1) & _mm512_cmpeq_epi8_mask(c2a, v_t2);
                let c1b = unsafe { _mm512_loadu_si512(ptr.add(i + 64 + o1) as *const __m512i) };
                let c2b = unsafe { _mm512_loadu_si512(ptr.add(i + 64 + o2) as *const __m512i) };
                let b1 = _mm512_cmpeq_epi8_mask(c1b, v_t1) & _mm512_cmpeq_epi8_mask(c2b, v_t2);
                if (b0 | b1) != 0 {
                    return if b0 != 0 {
                        Some(i + b0.trailing_zeros() as usize)
                    } else {
                        Some(i + 64 + b1.trailing_zeros() as usize)
                    };
                }
                i += 128;
            }
            while i + 64 <= count {
                let c1 = unsafe { _mm512_loadu_si512(ptr.add(i + o1) as *const __m512i) };
                let c2 = unsafe { _mm512_loadu_si512(ptr.add(i + o2) as *const __m512i) };
                let bits = _mm512_cmpeq_epi8_mask(c1, v_t1) & _mm512_cmpeq_epi8_mask(c2, v_t2);
                if bits != 0 {
                    return Some(i + bits.trailing_zeros() as usize);
                }
                i += 64;
            }
            if i < count {
                let tail = count - 64;
                let c1 = unsafe { _mm512_loadu_si512(ptr.add(tail + o1) as *const __m512i) };
                let c2 = unsafe { _mm512_loadu_si512(ptr.add(tail + o2) as *const __m512i) };
                let bits = _mm512_cmpeq_epi8_mask(c1, v_t1) & _mm512_cmpeq_epi8_mask(c2, v_t2);
                if bits != 0 {
                    return Some(tail + bits.trailing_zeros() as usize);
                }
            }
            return None;
        }

        let v_m1 = _mm512_set1_epi8(self.mask1 as i8);
        let v_m2 = _mm512_set1_epi8(self.mask2 as i8);
        while i + 128 <= count {
            let c1a = unsafe { _mm512_loadu_si512(ptr.add(i + o1) as *const __m512i) };
            let c2a = unsafe { _mm512_loadu_si512(ptr.add(i + o2) as *const __m512i) };
            let b0 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1a, v_m1), v_t1)
                & _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2a, v_m2), v_t2);
            let c1b = unsafe { _mm512_loadu_si512(ptr.add(i + 64 + o1) as *const __m512i) };
            let c2b = unsafe { _mm512_loadu_si512(ptr.add(i + 64 + o2) as *const __m512i) };
            let b1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1b, v_m1), v_t1)
                & _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2b, v_m2), v_t2);
            if (b0 | b1) != 0 {
                return if b0 != 0 {
                    Some(i + b0.trailing_zeros() as usize)
                } else {
                    Some(i + 64 + b1.trailing_zeros() as usize)
                };
            }
            i += 128;
        }
        while i + 64 <= count {
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(i + o1) as *const __m512i) };
            let c2 = unsafe { _mm512_loadu_si512(ptr.add(i + o2) as *const __m512i) };
            let eq1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1, v_m1), v_t1);
            let eq2 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2, v_m2), v_t2);
            let bits = eq1 & eq2;
            if bits != 0 {
                return Some(i + bits.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < count {
            let tail = count - 64;
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(tail + o1) as *const __m512i) };
            let c2 = unsafe { _mm512_loadu_si512(ptr.add(tail + o2) as *const __m512i) };
            let eq1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c1, v_m1), v_t1);
            let eq2 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(c2, v_m2), v_t2);
            let bits = eq1 & eq2;
            if bits != 0 {
                return Some(tail + bits.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn find_neon(&self, haystack: &[u8], max_start: usize) -> Option<usize> {
        use core::arch::aarch64::*;
        let v_t1 = vdupq_n_u8(self.target1);
        let v_m1 = vdupq_n_u8(self.mask1);
        let v_t2 = vdupq_n_u8(self.target2);
        let v_m2 = vdupq_n_u8(self.mask2);
        let ptr = haystack.as_ptr();
        let o1 = self.offset1 as usize;
        let o2 = self.offset2 as usize;
        let count = max_start + 1;
        let mut i = 0usize;
        while i + 16 <= count {
            let c1 = unsafe { vld1q_u8(ptr.add(i + o1)) };
            let c2 = unsafe { vld1q_u8(ptr.add(i + o2)) };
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
        self.find_scalar(haystack, i, max_start)
    }
}

#[inline]
const fn encode_case(b: u8, caseless: bool) -> (u8, u8) {
    if caseless && b >= b'A' && b <= b'Z' {
        (b, 0xDF)
    } else if caseless && b >= b'a' && b <= b'z' {
        (b & 0xDF, 0xDF)
    } else {
        (b, 0xFF)
    }
}
