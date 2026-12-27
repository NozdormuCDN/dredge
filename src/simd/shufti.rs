use crate::simd::platform::SimdLevel;
use bytemuck::{Pod, Zeroable};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ShuftiMask {
    pub lo: [u8; 16],
    pub hi: [u8; 16],
}

impl ShuftiMask {
    pub fn try_from_bits(bits: &[u64; 4]) -> Option<Self> {
        let mut by_hi = [0u16; 16];
        let mut any = false;
        let mut all = true;
        for b in 0..=255u8 {
            if (bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0 {
                by_hi[(b >> 4) as usize] |= 1u16 << (b & 0x0F);
                any = true;
            } else {
                all = false;
            }
        }
        if !any || all {
            return None;
        }

        let mut distinct_lo_sets = [0u16; 8];
        let mut hi_groups = [0u16; 8];
        let mut bucket_count = 0usize;

        for (hi_nib, &lo_set) in by_hi.iter().enumerate() {
            if lo_set == 0 {
                continue;
            }
            if let Some(pos) = distinct_lo_sets[..bucket_count]
                .iter()
                .position(|&s| s == lo_set)
            {
                hi_groups[pos] |= 1u16 << hi_nib;
            } else {
                if bucket_count >= 8 {
                    return None;
                }
                distinct_lo_sets[bucket_count] = lo_set;
                hi_groups[bucket_count] = 1u16 << hi_nib;
                bucket_count += 1;
            }
        }

        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        for bucket in 0..bucket_count {
            let bit = 1u8 << bucket;
            for nib in 0..16 {
                if (distinct_lo_sets[bucket] & (1u16 << nib)) != 0 {
                    lo[nib] |= bit;
                }
                if (hi_groups[bucket] & (1u16 << nib)) != 0 {
                    hi[nib] |= bit;
                }
            }
        }
        Some(Self { lo, hi })
    }

    #[inline]
    pub const fn matches_byte(&self, b: u8) -> bool {
        (self.lo[(b & 0x0F) as usize] & self.hi[(b >> 4) as usize]) != 0
    }

    pub fn find(&self, haystack: &[u8], level: SimdLevel) -> Option<usize> {
        if haystack.is_empty() {
            return None;
        }
        let level = crate::simd::platform::effective_simd_level(level);
        #[cfg(target_arch = "x86_64")]
        {
            match level {
                SimdLevel::Avx512Bw | SimdLevel::Avx512Vbmi => {
                    if haystack.len() >= 64 {
                        return unsafe { self.find_avx512(haystack) };
                    }
                    if haystack.len() >= 32 {
                        return unsafe { self.find_avx2(haystack) };
                    }
                    if haystack.len() >= 16 {
                        return unsafe { self.find_sse42(haystack) };
                    }
                }
                SimdLevel::Avx2 => {
                    if haystack.len() >= 32 {
                        return unsafe { self.find_avx2(haystack) };
                    }
                    if haystack.len() >= 16 {
                        return unsafe { self.find_sse42(haystack) };
                    }
                }
                SimdLevel::Sse42 if haystack.len() >= 16 => {
                    return unsafe { self.find_sse42(haystack) };
                }
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level >= SimdLevel::Neon && haystack.len() >= 16 {
                return unsafe { self.find_neon(haystack) };
            }
        }
        haystack.iter().position(|&b| self.matches_byte(b))
    }

    pub fn rfind(&self, haystack: &[u8], level: SimdLevel) -> Option<usize> {
        if haystack.is_empty() {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let eff = crate::simd::platform::effective_simd_level(level);
            if eff >= SimdLevel::Avx512Bw && haystack.len() >= 64 {
                return unsafe { self.rfind_avx512(haystack) };
            }
            if eff >= SimdLevel::Avx2 && haystack.len() >= 32 {
                return unsafe { self.rfind_avx2(haystack) };
            }
            if eff >= SimdLevel::Sse42 && haystack.len() >= 16 {
                return unsafe { self.rfind_sse42(haystack) };
            }
        }
        haystack.iter().rposition(|&b| self.matches_byte(b))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    unsafe fn find_sse42(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let v_lo = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let v_hi = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let low_mask = _mm_set1_epi8(0x0F);
        let zero = _mm_setzero_si128();
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 16 <= len {
            let c = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let lo = _mm_shuffle_epi8(v_lo, _mm_and_si128(c, low_mask));
            let hi = _mm_shuffle_epi8(v_hi, _mm_and_si128(_mm_srli_epi16(c, 4), low_mask));
            let non_zero = !_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(lo, hi), zero)) & 0xFFFF;
            if non_zero != 0 {
                return Some(i + (non_zero as u32).trailing_zeros() as usize);
            }
            i += 16;
        }
        if i < len {
            let tail = len - 16;
            let c = unsafe { _mm_loadu_si128(ptr.add(tail) as *const __m128i) };
            let lo = _mm_shuffle_epi8(v_lo, _mm_and_si128(c, low_mask));
            let hi = _mm_shuffle_epi8(v_hi, _mm_and_si128(_mm_srli_epi16(c, 4), low_mask));
            let non_zero = !_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(lo, hi), zero)) & 0xFFFF;
            if non_zero != 0 {
                return Some(tail + (non_zero as u32).trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    unsafe fn rfind_sse42(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let v_lo = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let v_hi = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let low_mask = _mm_set1_epi8(0x0F);
        let zero = _mm_setzero_si128();
        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 16 {
            let pos = end - 16;
            let c = unsafe { _mm_loadu_si128(ptr.add(pos) as *const __m128i) };
            let lo = _mm_shuffle_epi8(v_lo, _mm_and_si128(c, low_mask));
            let hi = _mm_shuffle_epi8(v_hi, _mm_and_si128(_mm_srli_epi16(c, 4), low_mask));
            let non_zero =
                (!_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(lo, hi), zero)) as u32) & 0xFFFF;
            if non_zero != 0 {
                let highest = 31 - non_zero.leading_zeros() as usize;
                return Some(pos + highest);
            }
            end -= 16;
        }
        if end > 0 {
            let c = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
            let lo = _mm_shuffle_epi8(v_lo, _mm_and_si128(c, low_mask));
            let hi = _mm_shuffle_epi8(v_hi, _mm_and_si128(_mm_srli_epi16(c, 4), low_mask));
            let valid_mask = (1u32 << end) - 1;
            let non_zero = (!_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(lo, hi), zero)) as u32)
                & valid_mask;
            if non_zero != 0 {
                let highest = 31 - non_zero.leading_zeros() as usize;
                return Some(highest);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn find_avx2(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let lo128 = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let hi128 = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let v_lo = _mm256_broadcastsi128_si256(lo128);
        let v_hi = _mm256_broadcastsi128_si256(hi128);
        let low_mask = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 32 <= len {
            let c = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
            let lo = _mm256_shuffle_epi8(v_lo, _mm256_and_si256(c, low_mask));
            let hi = _mm256_shuffle_epi8(v_hi, _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask));
            let eq_zero =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(lo, hi), zero)) as u32;
            let non_zero = !eq_zero;
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < len {
            let tail = len - 32;
            let c = unsafe { _mm256_loadu_si256(ptr.add(tail) as *const __m256i) };
            let lo = _mm256_shuffle_epi8(v_lo, _mm256_and_si256(c, low_mask));
            let hi = _mm256_shuffle_epi8(v_hi, _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask));
            let eq_zero =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(lo, hi), zero)) as u32;
            let non_zero = !eq_zero;
            if non_zero != 0 {
                return Some(tail + non_zero.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn rfind_avx2(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let lo128 = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let hi128 = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let v_lo = _mm256_broadcastsi128_si256(lo128);
        let v_hi = _mm256_broadcastsi128_si256(hi128);
        let low_mask = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();
        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 32 {
            let pos = end - 32;
            let c = unsafe { _mm256_loadu_si256(ptr.add(pos) as *const __m256i) };
            let lo = _mm256_shuffle_epi8(v_lo, _mm256_and_si256(c, low_mask));
            let hi = _mm256_shuffle_epi8(v_hi, _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask));
            let non_zero =
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(lo, hi), zero)) as u32);
            if non_zero != 0 {
                return Some(pos + (31 - non_zero.leading_zeros() as usize));
            }
            end -= 32;
        }
        if end > 0 {
            let c = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
            let lo = _mm256_shuffle_epi8(v_lo, _mm256_and_si256(c, low_mask));
            let hi = _mm256_shuffle_epi8(v_hi, _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask));
            let valid_mask = (1u32 << end) - 1;
            let non_zero = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(lo, hi), zero))
                as u32)
                & valid_mask;
            if non_zero != 0 {
                return Some(31 - non_zero.leading_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn find_avx512(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let lo128 = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let hi128 = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let v_lo = _mm512_broadcast_i32x4(lo128);
        let v_hi = _mm512_broadcast_i32x4(hi128);
        let low_mask = _mm512_set1_epi8(0x0F);
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        // 2× unrolled 128B loop reduces branch overhead on no-match scans.
        while i + 128 <= len {
            let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i) };
            let lo0 = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c0, low_mask));
            let hi0 =
                _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c0, 4), low_mask));
            let lo1 = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c1, low_mask));
            let hi1 =
                _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c1, 4), low_mask));
            let m0 = _mm512_test_epi8_mask(lo0, hi0);
            let m1 = _mm512_test_epi8_mask(lo1, hi1);
            if (m0 | m1) != 0 {
                if m0 != 0 {
                    return Some(i + m0.trailing_zeros() as usize);
                }
                return Some(i + 64 + m1.trailing_zeros() as usize);
            }
            i += 128;
        }
        while i + 64 <= len {
            let c = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let lo = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c, low_mask));
            let hi = _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask));
            let non_zero = _mm512_test_epi8_mask(lo, hi);
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < len {
            let tail = len - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
            let lo = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c, low_mask));
            let hi = _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask));
            let non_zero = _mm512_test_epi8_mask(lo, hi);
            if non_zero != 0 {
                return Some(tail + non_zero.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn rfind_avx512(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let lo128 = unsafe { _mm_loadu_si128(self.lo.as_ptr() as *const __m128i) };
        let hi128 = unsafe { _mm_loadu_si128(self.hi.as_ptr() as *const __m128i) };
        let v_lo = _mm512_broadcast_i32x4(lo128);
        let v_hi = _mm512_broadcast_i32x4(hi128);
        let low_mask = _mm512_set1_epi8(0x0F);
        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 64 {
            let pos = end - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(pos) as *const __m512i) };
            let lo = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c, low_mask));
            let hi = _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask));
            let non_zero = _mm512_test_epi8_mask(lo, hi);
            if non_zero != 0 {
                return Some(pos + (63 - non_zero.leading_zeros() as usize));
            }
            end -= 64;
        }
        if end > 0 {
            let valid = (1u64 << end) - 1;
            let c = unsafe { _mm512_maskz_loadu_epi8(valid, ptr.cast()) };
            let lo = _mm512_shuffle_epi8(v_lo, _mm512_and_si512(c, low_mask));
            let hi = _mm512_shuffle_epi8(v_hi, _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask));
            let non_zero = _mm512_test_epi8_mask(lo, hi) & valid;
            if non_zero != 0 {
                return Some(63 - non_zero.leading_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn find_neon(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::aarch64::*;
        let v_lo = unsafe { vld1q_u8(self.lo.as_ptr()) };
        let v_hi = unsafe { vld1q_u8(self.hi.as_ptr()) };
        let low_mask = vdupq_n_u8(0x0F);
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 16 <= len {
            let c = unsafe { vld1q_u8(ptr.add(i)) };
            let lo = vqtbl1q_u8(v_lo, vandq_u8(c, low_mask));
            let hi = vqtbl1q_u8(v_hi, vshrq_n_u8(c, 4));
            let hit = vandq_u8(lo, hi);
            if vmaxvq_u8(hit) != 0 {
                let mut lanes = [0u8; 16];
                unsafe { vst1q_u8(lanes.as_mut_ptr(), hit) };
                for (k, &v) in lanes.iter().enumerate() {
                    if v != 0 {
                        return Some(i + k);
                    }
                }
            }
            i += 16;
        }
        haystack[i..]
            .iter()
            .position(|&b| self.matches_byte(b))
            .map(|off| i + off)
    }
}
