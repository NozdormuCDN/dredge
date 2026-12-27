use crate::simd::platform::SimdLevel;
use bytemuck::{Pod, Zeroable};

const BIT_SELECT_TABLE: [u8; 16] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
];

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct TruffleMask {
    pub lo_highclear: [u8; 16],
    pub lo_highset: [u8; 16],
    pub wide_32: [u8; 32],
}

impl TruffleMask {
    pub fn from_bits(bits: &[u64; 4]) -> Self {
        let mut lo_highclear = [0u8; 16];
        let mut lo_highset = [0u8; 16];
        let mut wide_32 = [0u8; 32];
        for b in 0..=255u8 {
            if (bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0 {
                let lo_nib = (b & 0x0F) as usize;
                let mid_bits = (b >> 4) & 0x07;
                if (b & 0x80) != 0 {
                    lo_highset[lo_nib] |= 1u8 << mid_bits;
                } else {
                    lo_highclear[lo_nib] |= 1u8 << mid_bits;
                }
                wide_32[(b & 0x1F) as usize] |= 1u8 << (b >> 5);
            }
        }
        Self {
            lo_highclear,
            lo_highset,
            wide_32,
        }
    }

    #[inline]
    pub const fn matches_byte(&self, b: u8) -> bool {
        (self.wide_32[(b & 0x1F) as usize] & (1u8 << (b >> 5))) != 0
    }

    pub fn find(&self, haystack: &[u8], level: SimdLevel) -> Option<usize> {
        if haystack.is_empty() {
            return None;
        }
        let level = crate::simd::platform::effective_simd_level(level);
        #[cfg(target_arch = "x86_64")]
        {
            match level {
                SimdLevel::Avx512Vbmi => {
                    if haystack.len() >= 64 {
                        return unsafe { self.find_avx512vbmi(haystack) };
                    }
                    if haystack.len() >= 32 {
                        return unsafe { self.find_avx2(haystack) };
                    }
                    if haystack.len() >= 16 {
                        return unsafe { self.find_sse42(haystack) };
                    }
                }
                SimdLevel::Avx512Bw => {
                    if haystack.len() >= 64 {
                        return unsafe { self.find_avx512bw(haystack) };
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
            if eff >= SimdLevel::Avx512Vbmi && haystack.len() >= 64 {
                return unsafe { self.rfind_avx512vbmi(haystack) };
            }
            if eff >= SimdLevel::Avx512Bw && haystack.len() >= 64 {
                return unsafe { self.rfind_avx512bw(haystack) };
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
        let m_clear = unsafe { _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i) };
        let m_set = unsafe { _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i) };
        let bit_sel = unsafe { _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i) };
        let high_const = _mm_set1_epi8(-128i8);
        let nib_mask = _mm_set1_epi8(0x07);
        let zero = _mm_setzero_si128();

        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 16 <= len {
            let c = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let idx_clear = _mm_and_si128(c, _mm_set1_epi8(-113i8));
            let idx_set = _mm_and_si128(_mm_xor_si128(c, high_const), _mm_set1_epi8(-113i8));
            let s1 = _mm_shuffle_epi8(m_clear, idx_clear);
            let s2 = _mm_shuffle_epi8(m_set, idx_set);
            let s3 = _mm_shuffle_epi8(bit_sel, _mm_and_si128(_mm_srli_epi16(c, 4), nib_mask));
            let res = _mm_and_si128(_mm_or_si128(s1, s2), s3);
            let non_zero = (!_mm_movemask_epi8(_mm_cmpeq_epi8(res, zero)) as u32) & 0xFFFF;
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 16;
        }
        if i < len {
            let tail = len - 16;
            let c = unsafe { _mm_loadu_si128(ptr.add(tail) as *const __m128i) };
            let idx_clear = _mm_and_si128(c, _mm_set1_epi8(-113i8));
            let idx_set = _mm_and_si128(_mm_xor_si128(c, high_const), _mm_set1_epi8(-113i8));
            let s1 = _mm_shuffle_epi8(m_clear, idx_clear);
            let s2 = _mm_shuffle_epi8(m_set, idx_set);
            let s3 = _mm_shuffle_epi8(bit_sel, _mm_and_si128(_mm_srli_epi16(c, 4), nib_mask));
            let res = _mm_and_si128(_mm_or_si128(s1, s2), s3);
            let non_zero = (!_mm_movemask_epi8(_mm_cmpeq_epi8(res, zero)) as u32) & 0xFFFF;
            if non_zero != 0 {
                return Some(tail + non_zero.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    unsafe fn rfind_sse42(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let m_clear = unsafe { _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i) };
        let m_set = unsafe { _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i) };
        let bit_sel = unsafe { _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i) };
        let high_const = _mm_set1_epi8(-128i8);
        let nib_mask = _mm_set1_epi8(0x07);
        let zero = _mm_setzero_si128();
        let idx_mask = _mm_set1_epi8(-113i8);

        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 16 {
            let pos = end - 16;
            let c = unsafe { _mm_loadu_si128(ptr.add(pos) as *const __m128i) };
            let s1 = _mm_shuffle_epi8(m_clear, _mm_and_si128(c, idx_mask));
            let s2 = _mm_shuffle_epi8(m_set, _mm_and_si128(_mm_xor_si128(c, high_const), idx_mask));
            let s3 = _mm_shuffle_epi8(bit_sel, _mm_and_si128(_mm_srli_epi16(c, 4), nib_mask));
            let res = _mm_and_si128(_mm_or_si128(s1, s2), s3);
            let non_zero = (!_mm_movemask_epi8(_mm_cmpeq_epi8(res, zero)) as u32) & 0xFFFF;
            if non_zero != 0 {
                return Some(pos + (31 - non_zero.leading_zeros() as usize));
            }
            end -= 16;
        }
        haystack[..end].iter().rposition(|&b| self.matches_byte(b))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn find_avx2(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let m_clear = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i)
        });
        let m_set = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i)
        });
        let bit_sel = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let high_const = _mm256_set1_epi8(-128i8);
        let idx_mask = _mm256_set1_epi8(-113i8);
        let nib_mask = _mm256_set1_epi8(0x07);
        let zero = _mm256_setzero_si256();

        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 32 <= len {
            let c = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
            let s1 = _mm256_shuffle_epi8(m_clear, _mm256_and_si256(c, idx_mask));
            let s2 = _mm256_shuffle_epi8(
                m_set,
                _mm256_and_si256(_mm256_xor_si256(c, high_const), idx_mask),
            );
            let s3 =
                _mm256_shuffle_epi8(bit_sel, _mm256_and_si256(_mm256_srli_epi16(c, 4), nib_mask));
            let res = _mm256_and_si256(_mm256_or_si256(s1, s2), s3);
            let non_zero = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)) as u32);
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < len {
            let tail = len - 32;
            let c = unsafe { _mm256_loadu_si256(ptr.add(tail) as *const __m256i) };
            let s1 = _mm256_shuffle_epi8(m_clear, _mm256_and_si256(c, idx_mask));
            let s2 = _mm256_shuffle_epi8(
                m_set,
                _mm256_and_si256(_mm256_xor_si256(c, high_const), idx_mask),
            );
            let s3 =
                _mm256_shuffle_epi8(bit_sel, _mm256_and_si256(_mm256_srli_epi16(c, 4), nib_mask));
            let res = _mm256_and_si256(_mm256_or_si256(s1, s2), s3);
            let non_zero = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)) as u32);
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
        let m_clear = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i)
        });
        let m_set = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i)
        });
        let bit_sel = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let high_const = _mm256_set1_epi8(-128i8);
        let idx_mask = _mm256_set1_epi8(-113i8);
        let nib_mask = _mm256_set1_epi8(0x07);
        let zero = _mm256_setzero_si256();

        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 32 {
            let pos = end - 32;
            let c = unsafe { _mm256_loadu_si256(ptr.add(pos) as *const __m256i) };
            let s1 = _mm256_shuffle_epi8(m_clear, _mm256_and_si256(c, idx_mask));
            let s2 = _mm256_shuffle_epi8(
                m_set,
                _mm256_and_si256(_mm256_xor_si256(c, high_const), idx_mask),
            );
            let s3 =
                _mm256_shuffle_epi8(bit_sel, _mm256_and_si256(_mm256_srli_epi16(c, 4), nib_mask));
            let res = _mm256_and_si256(_mm256_or_si256(s1, s2), s3);
            let non_zero = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)) as u32);
            if non_zero != 0 {
                return Some(pos + (31 - non_zero.leading_zeros() as usize));
            }
            end -= 32;
        }
        haystack[..end].iter().rposition(|&b| self.matches_byte(b))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn find_avx512bw(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let m_clear = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i)
        });
        let m_set = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i)
        });
        let bit_sel = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let high_const = _mm512_set1_epi8(-128i8);
        let idx_mask = _mm512_set1_epi8(-113i8);
        let nib_mask = _mm512_set1_epi8(0x07);

        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 64 <= len {
            let c = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let s1 = _mm512_shuffle_epi8(m_clear, _mm512_and_si512(c, idx_mask));
            let s2 = _mm512_shuffle_epi8(
                m_set,
                _mm512_and_si512(_mm512_xor_si512(c, high_const), idx_mask),
            );
            let s3 =
                _mm512_shuffle_epi8(bit_sel, _mm512_and_si512(_mm512_srli_epi16(c, 4), nib_mask));
            let non_zero = _mm512_test_epi8_mask(_mm512_or_si512(s1, s2), s3);
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < len {
            let tail = len - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
            let s1 = _mm512_shuffle_epi8(m_clear, _mm512_and_si512(c, idx_mask));
            let s2 = _mm512_shuffle_epi8(
                m_set,
                _mm512_and_si512(_mm512_xor_si512(c, high_const), idx_mask),
            );
            let s3 =
                _mm512_shuffle_epi8(bit_sel, _mm512_and_si512(_mm512_srli_epi16(c, 4), nib_mask));
            let non_zero = _mm512_test_epi8_mask(_mm512_or_si512(s1, s2), s3);
            if non_zero != 0 {
                return Some(tail + non_zero.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn find_avx512vbmi(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let tbl = _mm512_broadcast_i64x4(unsafe {
            _mm256_loadu_si256(self.wide_32.as_ptr() as *const __m256i)
        });
        let bit_sel = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let top3_mask = _mm512_set1_epi8(0x07);

        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 64 <= len {
            let c = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            // `VPERMB` uses only index bits 0..5, and both 32B halves of `tbl` are identical.
            let col = _mm512_permutexvar_epi8(c, tbl);
            let bit = _mm512_permutexvar_epi8(
                _mm512_and_si512(_mm512_srli_epi16(c, 5), top3_mask),
                bit_sel,
            );
            let non_zero = _mm512_test_epi8_mask(col, bit);
            if non_zero != 0 {
                return Some(i + non_zero.trailing_zeros() as usize);
            }
            i += 64;
        }
        if i < len {
            let tail = len - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(tail) as *const __m512i) };
            let col = _mm512_permutexvar_epi8(c, tbl);
            let bit = _mm512_permutexvar_epi8(
                _mm512_and_si512(_mm512_srli_epi16(c, 5), top3_mask),
                bit_sel,
            );
            let non_zero = _mm512_test_epi8_mask(col, bit);
            if non_zero != 0 {
                return Some(tail + non_zero.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn rfind_avx512vbmi(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let tbl = _mm512_broadcast_i64x4(unsafe {
            _mm256_loadu_si256(self.wide_32.as_ptr() as *const __m256i)
        });
        let bit_sel = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let top3_mask = _mm512_set1_epi8(0x07);

        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 64 {
            let pos = end - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(pos) as *const __m512i) };
            let col = _mm512_permutexvar_epi8(c, tbl);
            let bit = _mm512_permutexvar_epi8(
                _mm512_and_si512(_mm512_srli_epi16(c, 5), top3_mask),
                bit_sel,
            );
            let non_zero = _mm512_test_epi8_mask(col, bit);
            if non_zero != 0 {
                return Some(pos + (63 - non_zero.leading_zeros() as usize));
            }
            end -= 64;
        }
        if end > 0 {
            let valid = (1u64 << end) - 1;
            let c = unsafe { _mm512_maskz_loadu_epi8(valid, ptr.cast()) };
            let col = _mm512_permutexvar_epi8(c, tbl);
            let bit = _mm512_permutexvar_epi8(
                _mm512_and_si512(_mm512_srli_epi16(c, 5), top3_mask),
                bit_sel,
            );
            let non_zero = _mm512_test_epi8_mask(col, bit) & valid;
            if non_zero != 0 {
                return Some(63 - non_zero.leading_zeros() as usize);
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn rfind_avx512bw(&self, haystack: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let m_clear = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(self.lo_highclear.as_ptr() as *const __m128i)
        });
        let m_set = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(self.lo_highset.as_ptr() as *const __m128i)
        });
        let bit_sel = _mm512_broadcast_i32x4(unsafe {
            _mm_loadu_si128(BIT_SELECT_TABLE.as_ptr() as *const __m128i)
        });
        let high_const = _mm512_set1_epi8(-128i8);
        let idx_mask = _mm512_set1_epi8(-113i8);
        let nib_mask = _mm512_set1_epi8(0x07);

        let ptr = haystack.as_ptr();
        let mut end = haystack.len();
        while end >= 64 {
            let pos = end - 64;
            let c = unsafe { _mm512_loadu_si512(ptr.add(pos) as *const __m512i) };
            let s1 = _mm512_shuffle_epi8(m_clear, _mm512_and_si512(c, idx_mask));
            let s2 = _mm512_shuffle_epi8(
                m_set,
                _mm512_and_si512(_mm512_xor_si512(c, high_const), idx_mask),
            );
            let s3 =
                _mm512_shuffle_epi8(bit_sel, _mm512_and_si512(_mm512_srli_epi16(c, 4), nib_mask));
            let non_zero = _mm512_test_epi8_mask(_mm512_or_si512(s1, s2), s3);
            if non_zero != 0 {
                return Some(pos + (63 - non_zero.leading_zeros() as usize));
            }
            end -= 64;
        }
        if end > 0 {
            let valid = (1u64 << end) - 1;
            let c = unsafe { _mm512_maskz_loadu_epi8(valid, ptr.cast()) };
            let s1 = _mm512_shuffle_epi8(m_clear, _mm512_and_si512(c, idx_mask));
            let s2 = _mm512_shuffle_epi8(
                m_set,
                _mm512_and_si512(_mm512_xor_si512(c, high_const), idx_mask),
            );
            let s3 =
                _mm512_shuffle_epi8(bit_sel, _mm512_and_si512(_mm512_srli_epi16(c, 4), nib_mask));
            let non_zero = _mm512_test_epi8_mask(_mm512_or_si512(s1, s2), s3) & valid;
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
        let m_clear = unsafe { vld1q_u8(self.lo_highclear.as_ptr()) };
        let m_set = unsafe { vld1q_u8(self.lo_highset.as_ptr()) };
        let bit_sel = unsafe { vld1q_u8(BIT_SELECT_TABLE.as_ptr()) };
        let idx_mask = vdupq_n_u8(0x8F);
        let high_const = vdupq_n_u8(0x80);
        let nib_mask = vdupq_n_u8(0x07);

        let ptr = haystack.as_ptr();
        let len = haystack.len();
        let mut i = 0usize;
        while i + 16 <= len {
            let c = unsafe { vld1q_u8(ptr.add(i)) };
            let s1 = vqtbl1q_u8(m_clear, vandq_u8(c, idx_mask));
            let s2 = vqtbl1q_u8(m_set, vandq_u8(veorq_u8(c, high_const), idx_mask));
            let s3 = vqtbl1q_u8(bit_sel, vandq_u8(vshrq_n_u8(c, 4), nib_mask));
            let hit = vandq_u8(vorrq_u8(s1, s2), s3);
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
