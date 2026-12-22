//! String synchronizing sets (`tau = 8`) long-literal engine with 16-byte `PtrHash` slots.

use crate::common::{
    AlignedSlab, BytecodeBuilder, MmBitLayout, MmBitView, Offset, Platform, ReportId, SimdLevel,
    SliceOffset,
};
use crate::lit::confirm::{ConfirmTarget, LiteralDef, canonical_lit_key, matches_cross_boundary};
use crate::lit::fdr::compile_fdr;
use crate::lit::hwlm::{HwlmEngineKind, HwlmHitCb, HwlmTable, compile_hwlm_auto, exec_hwlm_leaf};
use crate::lit::ptrhash::{
    BUCKET_FN_LINEAR, PtrHashMeta, PtrHashView, build_ptrhash_u128, ptr_hash_u128, ptr_tag_u8,
    write_ptrhash_meta,
};
use crate::nfa::accel::AccelScheme;
use bytemuck::{Pod, Zeroable};
use dredge_simd::byte_rank;
use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

pub const SYNC_MIN_LEN: usize = 24;
pub const SYNC_TAU: usize = 8;
pub const SYNC_KEY_LEN: usize = 16;
pub const SYNC_LOOKAHEAD: usize = 11;

const CASE_FOLD_U64: u64 = 0xDFDF_DFDF_DFDF_DFDF;
const SLOT_FLAG_CASELESS: u32 = 1 << 31;
const SLOT_FLAG_MULTI_TARGET: u32 = 1 << 30;
const SLOT_OVERFLOW_START_MASK: u32 = (1 << 30) - 1;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SyncSlot {
    pub groups: u64,
    pub w0_mask: u64,
    pub w0_val: u64,
    pub w1_mask: u64,
    pub w1_val: u64,
    pub full_bytes: SliceOffset<u8>,
    pub overflow_and_flags: u32,
    pub anchor_offset: u16,
    pub overflow_len: u16,
    pub report_id: ReportId,
    pub ekey: u32,
}

const _: () = assert!(core::mem::size_of::<SyncSlot>() == 64);
const _: () = assert!(core::mem::align_of::<SyncSlot>() == 64);

impl SyncSlot {
    #[inline(always)]
    pub const fn is_caseless(&self) -> bool {
        (self.overflow_and_flags & SLOT_FLAG_CASELESS) != 0
    }

    #[inline(always)]
    pub const fn is_multi_target(&self) -> bool {
        (self.overflow_and_flags & SLOT_FLAG_MULTI_TARGET) != 0
    }

    #[inline(always)]
    pub const fn overflow_start(&self) -> usize {
        (self.overflow_and_flags & SLOT_OVERFLOW_START_MASK) as usize
    }

    #[inline(always)]
    pub const fn target_start(&self) -> usize {
        self.report_id.0 as usize
    }

    #[inline(always)]
    pub const fn target_count(&self) -> usize {
        if self.is_multi_target() {
            self.ekey as usize
        } else {
            1
        }
    }

    #[inline(always)]
    pub const fn full_len(&self) -> usize {
        self.full_bytes.len()
    }
}

const SYNC_BLOOM_WORDS: usize = 1024; // 65,536-bit (8 KiB) L1d 2-hash Bloom filter

#[inline(always)]
fn sync_bloom_pair(key0: u64, key1: u64) -> (usize, u64) {
    let mix = (key0 ^ key1.rotate_left(29)).wrapping_mul(0x517c_c1b7_2722_0a95);
    let w_idx = ((mix >> 32) as usize) & (SYNC_BLOOM_WORDS - 1);
    let b0 = (mix as u32) & 63;
    let b1 = ((mix >> 16) as u32) & 63;
    (w_idx, (1u64 << b0) | (1u64 << b1))
}

#[inline(always)]
fn sync_bloom_may_contain(bloom: &[u64], key0: u64, key1: u64) -> bool {
    debug_assert_eq!(bloom.len(), SYNC_BLOOM_WORDS);
    let (w_idx, mask) = sync_bloom_pair(key0, key1);
    (unsafe { *bloom.get_unchecked(w_idx) } & mask) == mask
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SyncHeader {
    pub ptr_meta: PtrHashMeta,
    pub bloom: SliceOffset<u64>,
    pub slot_tags: SliceOffset<u8>,
    pub slots: SliceOffset<SyncSlot>,
    pub overflow_slots: SliceOffset<SyncSlot>,
    pub targets: SliceOffset<ConfirmTarget>,
    pub all_groups: u64,
    pub sync_groups: u64,
    pub sub_groups: u64,
    pub max_lit_len: u32,
    pub min_lit_len: u32,
    pub short_sub_offset: u32,
    pub ptr_bucket_fn: u8,
    pub has_short_sub: u8,
    pub short_sub_kind: u8,
    pub pad0: u8,
    pub pad: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<SyncHeader>() == 128);
const _: () = assert!(core::mem::align_of::<SyncHeader>() == 64);

/// Case-folded 16-bit local 4-gram rank (`0xFFFF` for period-1 / period-2 runs).
#[inline(always)]
pub const fn rank4(b0: u8, b1: u8, b2: u8, b3: u8) -> u16 {
    let u0 = b0 & 0xDF;
    let u1 = b1 & 0xDF;
    let u2 = b2 & 0xDF;
    let u3 = b3 & 0xDF;
    if u0 == u2 && u1 == u3 {
        0xFFFF
    } else {
        let h = (u0 as u16).wrapping_mul(0x9E37)
            ^ (u1 as u16).wrapping_mul(0x85EB)
            ^ (u2 as u16).wrapping_mul(0xC2B2)
            ^ (u3 as u16).wrapping_mul(0x27D4);
        if h == 0xFFFF { 0xFFFE } else { h }
    }
}

/// Checks whether position `x` is a `tau = 8` synchronizing position using `s[x .. x + 12]`.
#[inline]
pub fn is_sync_at_slice(s: &[u8], x: usize) -> bool {
    if x + 12 > s.len() {
        return false;
    }
    let mut r = [0u16; 9];
    let mut m9 = 0xFFFFu16;
    let mut d = 0usize;
    while d <= SYNC_TAU {
        let v = rank4(s[x + d], s[x + d + 1], s[x + d + 2], s[x + d + 3]);
        r[d] = v;
        if v < m9 {
            m9 = v;
        }
        d += 1;
    }
    m9 < 0xFFFF && (r[0] == m9 || r[SYNC_TAU] == m9)
}

/// Returns `true` iff `bytes` is at least `SYNC_MIN_LEN` bytes long and contains at least one
/// valid 16-byte synchronizing anchor window within `0..=(len - 16)` (fitting in `u16`).
#[inline]
pub fn has_sync_anchor(bytes: &[u8]) -> bool {
    if bytes.len() < SYNC_MIN_LEN {
        return false;
    }
    let max_d = (bytes.len() - SYNC_KEY_LEN).min(u16::MAX as usize);
    (0..=max_d).any(|d| is_sync_at_slice(bytes, d))
}

/// Deterministically partitions literals into `(sync_capable, residual_short_or_periodic)`.
pub fn partition_sync_literals(literals: Vec<LiteralDef>) -> (Vec<LiteralDef>, Vec<LiteralDef>) {
    let mut sync_capable = Vec::with_capacity(literals.len());
    let mut residual = Vec::new();
    for lit in literals {
        if lit.bytes.len() >= SYNC_MIN_LEN && has_sync_anchor(&lit.bytes) {
            sync_capable.push(lit);
        } else {
            residual.push(lit);
        }
    }
    (sync_capable, residual)
}

#[inline]
fn sync_mask_scalar(data: &[u8], count: usize) -> u64 {
    let mut r = [0u16; 72];
    let r_len = count + SYNC_TAU;
    for i in 0..r_len {
        r[i] = rank4(data[i], data[i + 1], data[i + 2], data[i + 3]);
    }
    let mut mask = 0u64;
    for x in 0..count {
        let r0 = r[x];
        let r8 = r[x + 8];
        let m9 = r0
            .min(r[x + 1])
            .min(r[x + 2])
            .min(r[x + 3])
            .min(r[x + 4])
            .min(r[x + 5])
            .min(r[x + 6])
            .min(r[x + 7])
            .min(r8);
        if m9 < 0xFFFF && (r0 == m9 || r8 == m9) {
            mask |= 1u64 << x;
        }
    }
    mask
}

/// Computes a 64-bit synchronizing bitmask over `0..count` (`count <= 64`), requiring
/// `data_with_11b_lookahead.len() >= count + 11` when `count > 0`.
#[inline]
pub fn sync_mask_block(data_with_11b_lookahead: &[u8], count: usize, level: SimdLevel) -> u64 {
    if count == 0 {
        return 0;
    }
    assert!(
        count <= 64 && data_with_11b_lookahead.len() >= count + SYNC_LOOKAHEAD,
        "sync_mask_block requires count <= 64 and len >= count + 11"
    );
    let level = dredge_simd::effective_simd_level(level);

    if level == SimdLevel::Scalar {
        return sync_mask_scalar(data_with_11b_lookahead, count);
    }

    let count_mask = if count == 64 {
        !0u64
    } else {
        (1u64 << count) - 1
    };

    #[cfg(target_arch = "x86_64")]
    {
        if count == 64 && data_with_11b_lookahead.len() >= 80 {
            let ptr = data_with_11b_lookahead.as_ptr();
            if level >= SimdLevel::Avx512Bw {
                // SAFETY: `level` guarantees AVX-512F + AVX-512BW support and `len >= 80`.
                return unsafe { sync_mask_64_avx512_ptr(ptr) };
            }
            if level >= SimdLevel::Avx2 {
                // SAFETY: `level` guarantees AVX2 support and `len >= 80`.
                return unsafe { sync_mask_64_avx2_ptr(ptr) };
            }
            if level >= SimdLevel::Sse42 {
                // SAFETY: `level` guarantees SSE4.2 support and `len >= 80`.
                return unsafe { sync_mask_64_sse42_ptr(ptr) };
            }
        } else {
            let mut pad = [0u8; 80];
            let copy_len = (count + SYNC_LOOKAHEAD).min(80);
            pad[..copy_len].copy_from_slice(&data_with_11b_lookahead[..copy_len]);
            let ptr = pad.as_ptr();
            if level >= SimdLevel::Avx512Bw {
                // SAFETY: `level` guarantees AVX-512F + AVX-512BW support and `pad` is 80 bytes.
                return unsafe { sync_mask_64_avx512_ptr(ptr) } & count_mask;
            }
            if level >= SimdLevel::Avx2 {
                // SAFETY: `level` guarantees AVX2 support and `pad` is 80 bytes.
                return unsafe { sync_mask_64_avx2_ptr(ptr) } & count_mask;
            }
            if level >= SimdLevel::Sse42 {
                // SAFETY: `level` guarantees SSE4.2 support and `pad` is 80 bytes.
                return unsafe { sync_mask_64_sse42_ptr(ptr) } & count_mask;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if level >= SimdLevel::Neon {
            if count == 64 && data_with_11b_lookahead.len() >= 80 {
                let ptr = data_with_11b_lookahead.as_ptr();
                // SAFETY: `level` guarantees NEON support and `len >= 80`.
                return unsafe { sync_mask_64_neon_ptr(ptr) };
            }
            let mut pad = [0u8; 80];
            let copy_len = (count + SYNC_LOOKAHEAD).min(80);
            pad[..copy_len].copy_from_slice(&data_with_11b_lookahead[..copy_len]);
            let ptr = pad.as_ptr();
            // SAFETY: `level` guarantees NEON support and `pad` is 80 bytes.
            return unsafe { sync_mask_64_neon_ptr(ptr) } & count_mask;
        }
    }

    sync_mask_scalar(data_with_11b_lookahead, count) & count_mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn sync_mask_64_sse42_ptr(ptr: *const u8) -> u64 {
    use core::arch::x86_64::*;

    let mask_df = _mm_set1_epi8(0xDFu8 as i8);
    let c0 = _mm_set1_epi16(0x9E37u16 as i16);
    let c1 = _mm_set1_epi16(0x85EBu16 as i16);
    let c2 = _mm_set1_epi16(0xC2B2u16 as i16);
    let c3 = _mm_set1_epi16(0x27D4u16 as i16);
    let max_non_per = _mm_set1_epi16(0xFFFEu16 as i16);
    let all_ones = _mm_set1_epi16(-1i16);

    let rank8 = |base: usize| -> __m128i {
        // SAFETY: `base <= 64` and `ptr` has at least 80 valid readable bytes.
        let raw = unsafe { _mm_loadu_si128(ptr.add(base).cast::<__m128i>()) };
        let u = _mm_and_si128(raw, mask_df);
        let u0 = _mm_cvtepu8_epi16(u);
        let u1 = _mm_cvtepu8_epi16(_mm_srli_si128::<1>(u));
        let u2 = _mm_cvtepu8_epi16(_mm_srli_si128::<2>(u));
        let u3 = _mm_cvtepu8_epi16(_mm_srli_si128::<3>(u));

        let h01 = _mm_xor_si128(_mm_mullo_epi16(u0, c0), _mm_mullo_epi16(u1, c1));
        let h23 = _mm_xor_si128(_mm_mullo_epi16(u2, c2), _mm_mullo_epi16(u3, c3));
        let h = _mm_xor_si128(h01, h23);
        let clamped = _mm_min_epu16(h, max_non_per);
        let is_per = _mm_and_si128(_mm_cmpeq_epi16(u0, u2), _mm_cmpeq_epi16(u1, u3));
        _mm_or_si128(clamped, is_per)
    };

    let r: [__m128i; 9] = [
        rank8(0),
        rank8(8),
        rank8(16),
        rank8(24),
        rank8(32),
        rank8(40),
        rank8(48),
        rank8(56),
        rank8(64),
    ];

    let mut m2 = [all_ones; 9];
    for k in 0..8 {
        m2[k] = _mm_min_epu16(r[k], _mm_alignr_epi8::<2>(r[k + 1], r[k]));
    }
    m2[8] = _mm_min_epu16(r[8], _mm_alignr_epi8::<2>(all_ones, r[8]));

    let mut m4 = [all_ones; 9];
    for k in 0..8 {
        m4[k] = _mm_min_epu16(m2[k], _mm_alignr_epi8::<4>(m2[k + 1], m2[k]));
    }
    m4[8] = _mm_min_epu16(m2[8], _mm_alignr_epi8::<4>(all_ones, m2[8]));

    let eval_pair = |k: usize| -> u16 {
        let vh_lo = {
            let m8 = _mm_min_epu16(m4[k], _mm_alignr_epi8::<8>(m4[k + 1], m4[k]));
            let m9 = _mm_min_epu16(m8, r[k + 1]);
            let is_ffff = _mm_cmpeq_epi16(m9, all_ones);
            let hit = _mm_or_si128(_mm_cmpeq_epi16(r[k], m9), _mm_cmpeq_epi16(r[k + 1], m9));
            _mm_andnot_si128(is_ffff, hit)
        };
        let vh_hi = {
            let j = k + 1;
            let m8 = _mm_min_epu16(m4[j], _mm_alignr_epi8::<8>(m4[j + 1], m4[j]));
            let m9 = _mm_min_epu16(m8, r[j + 1]);
            let is_ffff = _mm_cmpeq_epi16(m9, all_ones);
            let hit = _mm_or_si128(_mm_cmpeq_epi16(r[j], m9), _mm_cmpeq_epi16(r[j + 1], m9));
            _mm_andnot_si128(is_ffff, hit)
        };
        let packed = _mm_packs_epi16(vh_lo, vh_hi);
        _mm_movemask_epi8(packed) as u16
    };

    (eval_pair(0) as u64)
        | ((eval_pair(2) as u64) << 16)
        | ((eval_pair(4) as u64) << 32)
        | ((eval_pair(6) as u64) << 48)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sync_mask_64_avx2_ptr(ptr: *const u8) -> u64 {
    use core::arch::x86_64::*;

    let mask_df_128 = _mm_set1_epi8(0xDFu8 as i8);
    let c0 = _mm256_set1_epi16(0x9E37u16 as i16);
    let c1 = _mm256_set1_epi16(0x85EBu16 as i16);
    let c2 = _mm256_set1_epi16(0xC2B2u16 as i16);
    let c3 = _mm256_set1_epi16(0x27D4u16 as i16);
    let max_non_per = _mm256_set1_epi16(0xFFFEu16 as i16);
    let all_ones = _mm256_set1_epi16(-1i16);

    let load_fold16 = |off: usize| -> __m128i {
        // SAFETY: `off <= 64` and `ptr` has at least 80 valid readable bytes.
        let raw = unsafe { _mm_loadu_si128(ptr.add(off).cast::<__m128i>()) };
        _mm_and_si128(raw, mask_df_128)
    };

    let b0 = load_fold16(0);
    let b1 = load_fold16(16);
    let b2 = load_fold16(32);
    let b3 = load_fold16(48);
    let b4 = load_fold16(64);
    let zero128 = _mm_setzero_si128();

    let rank16 = |lo: __m128i, hi: __m128i| -> __m256i {
        let u0 = _mm256_cvtepu8_epi16(lo);
        let u1 = _mm256_cvtepu8_epi16(_mm_alignr_epi8::<1>(hi, lo));
        let u2 = _mm256_cvtepu8_epi16(_mm_alignr_epi8::<2>(hi, lo));
        let u3 = _mm256_cvtepu8_epi16(_mm_alignr_epi8::<3>(hi, lo));

        let h01 = _mm256_xor_si256(_mm256_mullo_epi16(u0, c0), _mm256_mullo_epi16(u1, c1));
        let h23 = _mm256_xor_si256(_mm256_mullo_epi16(u2, c2), _mm256_mullo_epi16(u3, c3));
        let h = _mm256_xor_si256(h01, h23);
        let clamped = _mm256_min_epu16(h, max_non_per);
        let is_per = _mm256_and_si256(_mm256_cmpeq_epi16(u0, u2), _mm256_cmpeq_epi16(u1, u3));
        _mm256_or_si256(clamped, is_per)
    };

    let r0 = rank16(b0, b1);
    let r1 = rank16(b1, b2);
    let r2 = rank16(b2, b3);
    let r3 = rank16(b3, b4);
    let r4 = rank16(b4, zero128);

    let shift1 = |cur: __m256i, nxt: __m256i| -> __m256i {
        let mid = _mm256_permute2x128_si256::<0x21>(cur, nxt);
        _mm256_alignr_epi8::<2>(mid, cur)
    };
    let shift2 = |cur: __m256i, nxt: __m256i| -> __m256i {
        let mid = _mm256_permute2x128_si256::<0x21>(cur, nxt);
        _mm256_alignr_epi8::<4>(mid, cur)
    };
    let shift4 = |cur: __m256i, nxt: __m256i| -> __m256i {
        let mid = _mm256_permute2x128_si256::<0x21>(cur, nxt);
        _mm256_alignr_epi8::<8>(mid, cur)
    };

    let r0_s8 = _mm256_permute2x128_si256::<0x21>(r0, r1);
    let r1_s8 = _mm256_permute2x128_si256::<0x21>(r1, r2);
    let r2_s8 = _mm256_permute2x128_si256::<0x21>(r2, r3);
    let r3_s8 = _mm256_permute2x128_si256::<0x21>(r3, r4);

    let m2_0 = _mm256_min_epu16(r0, _mm256_alignr_epi8::<2>(r0_s8, r0));
    let m2_1 = _mm256_min_epu16(r1, _mm256_alignr_epi8::<2>(r1_s8, r1));
    let m2_2 = _mm256_min_epu16(r2, _mm256_alignr_epi8::<2>(r2_s8, r2));
    let m2_3 = _mm256_min_epu16(r3, _mm256_alignr_epi8::<2>(r3_s8, r3));
    let m2_4 = _mm256_min_epu16(r4, shift1(r4, all_ones));

    let m4_0 = _mm256_min_epu16(m2_0, shift2(m2_0, m2_1));
    let m4_1 = _mm256_min_epu16(m2_1, shift2(m2_1, m2_2));
    let m4_2 = _mm256_min_epu16(m2_2, shift2(m2_2, m2_3));
    let m4_3 = _mm256_min_epu16(m2_3, shift2(m2_3, m2_4));
    let m4_4 = _mm256_min_epu16(m2_4, shift2(m2_4, all_ones));

    let eval16 = |r_cur: __m256i, r_s8: __m256i, m4_cur: __m256i, m4_nxt: __m256i| -> __m256i {
        let m8 = _mm256_min_epu16(m4_cur, shift4(m4_cur, m4_nxt));
        let m9 = _mm256_min_epu16(m8, r_s8);
        let is_ffff = _mm256_cmpeq_epi16(m9, all_ones);
        let hit = _mm256_or_si256(_mm256_cmpeq_epi16(r_cur, m9), _mm256_cmpeq_epi16(r_s8, m9));
        _mm256_andnot_si256(is_ffff, hit)
    };

    let vh0 = eval16(r0, r0_s8, m4_0, m4_1);
    let vh1 = eval16(r1, r1_s8, m4_1, m4_2);
    let vh2 = eval16(r2, r2_s8, m4_2, m4_3);
    let vh3 = eval16(r3, r3_s8, m4_3, m4_4);

    let pack32 = |lo: __m256i, hi: __m256i| -> u32 {
        let packed = _mm256_packs_epi16(lo, hi);
        let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
        _mm256_movemask_epi8(ordered) as u32
    };

    (pack32(vh0, vh1) as u64) | ((pack32(vh2, vh3) as u64) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn sync_mask_64_avx512_ptr(ptr: *const u8) -> u64 {
    use core::arch::x86_64::*;

    let mask_df_256 = _mm256_set1_epi8(0xDFu8 as i8);
    let mask_df_128 = _mm_set1_epi8(0xDFu8 as i8);
    let c0 = _mm512_set1_epi16(0x9E37u16 as i16);
    let c1 = _mm512_set1_epi16(0x85EBu16 as i16);
    let c2 = _mm512_set1_epi16(0xC2B2u16 as i16);
    let c3 = _mm512_set1_epi16(0x27D4u16 as i16);
    let max_non_per = _mm512_set1_epi16(0xFFFEu16 as i16);
    let all_ones = _mm512_set1_epi16(-1i16);

    let rank32 = |base: usize| -> __m512i {
        // SAFETY: `base <= 32`, so `base + 3 + 32 <= 67 <= 80` readable bytes at `ptr`.
        let (b0, b1, b2, b3) = unsafe {
            (
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(base).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(base + 1).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(base + 2).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(base + 3).cast::<__m256i>()),
                    mask_df_256,
                ),
            )
        };
        let u0 = _mm512_cvtepu8_epi16(b0);
        let u1 = _mm512_cvtepu8_epi16(b1);
        let u2 = _mm512_cvtepu8_epi16(b2);
        let u3 = _mm512_cvtepu8_epi16(b3);

        let h01 = _mm512_xor_si512(_mm512_mullo_epi16(u0, c0), _mm512_mullo_epi16(u1, c1));
        let h23 = _mm512_xor_si512(_mm512_mullo_epi16(u2, c2), _mm512_mullo_epi16(u3, c3));
        let h = _mm512_xor_si512(h01, h23);
        let clamped = _mm512_min_epu16(h, max_non_per);
        let per_mask = _mm512_cmpeq_epi16_mask(u0, u2) & _mm512_cmpeq_epi16_mask(u1, u3);
        _mm512_mask_mov_epi16(clamped, per_mask, all_ones)
    };

    let r0 = rank32(0);
    let r1 = rank32(32);

    let r2 = {
        // SAFETY: `64 + 16 == 80` readable bytes at `ptr`.
        let tail16 = _mm_and_si128(
            unsafe { _mm_loadu_si128(ptr.add(64).cast::<__m128i>()) },
            mask_df_128,
        );
        let u0 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(tail16));
        let u1 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_srli_si128::<1>(tail16)));
        let u2 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_srli_si128::<2>(tail16)));
        let u3 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_srli_si128::<3>(tail16)));
        let h01 = _mm512_xor_si512(_mm512_mullo_epi16(u0, c0), _mm512_mullo_epi16(u1, c1));
        let h23 = _mm512_xor_si512(_mm512_mullo_epi16(u2, c2), _mm512_mullo_epi16(u3, c3));
        let h = _mm512_xor_si512(h01, h23);
        let clamped = _mm512_min_epu16(h, max_non_per);
        let per_mask = _mm512_cmpeq_epi16_mask(u0, u2) & _mm512_cmpeq_epi16_mask(u1, u3);
        _mm512_mask_mov_epi16(clamped, per_mask, all_ones)
    };

    let r0_s8 = _mm512_alignr_epi32::<4>(r1, r0);
    let r1_s8 = _mm512_alignr_epi32::<4>(r2, r1);
    let r2_s8 = _mm512_alignr_epi32::<4>(all_ones, r2);

    let m2_0 = _mm512_min_epu16(r0, _mm512_alignr_epi8::<2>(r0_s8, r0));
    let m2_1 = _mm512_min_epu16(r1, _mm512_alignr_epi8::<2>(r1_s8, r1));
    let m2_2 = _mm512_min_epu16(r2, _mm512_alignr_epi8::<2>(r2_s8, r2));

    let m4_0 = _mm512_min_epu16(m2_0, _mm512_alignr_epi32::<1>(m2_1, m2_0));
    let m4_1 = _mm512_min_epu16(m2_1, _mm512_alignr_epi32::<1>(m2_2, m2_1));
    let m4_2 = _mm512_min_epu16(m2_2, _mm512_alignr_epi32::<1>(all_ones, m2_2));

    let eval32 = |r_cur: __m512i, r_s8: __m512i, m4_cur: __m512i, m4_nxt: __m512i| -> u32 {
        let m8 = _mm512_min_epu16(m4_cur, _mm512_alignr_epi32::<2>(m4_nxt, m4_cur));
        let m9 = _mm512_min_epu16(m8, r_s8);
        let valid = _mm512_cmpneq_epi16_mask(m9, all_ones);
        let eq0 = _mm512_cmpeq_epi16_mask(r_cur, m9);
        let eq8 = _mm512_cmpeq_epi16_mask(r_s8, m9);
        valid & (eq0 | eq8)
    };

    (eval32(r0, r0_s8, m4_0, m4_1) as u64) | ((eval32(r1, r1_s8, m4_1, m4_2) as u64) << 32)
}

/// Scans `data[..valid_starts]` in 64-position blocks, invoking `on_block(base, mask)` for each.
///
/// On AVX-512BW+, keeps `r0 = rank32(base)` rolled across block boundaries so steady-state
/// scanning computes only **2** `rank32` groups per 64 bytes instead of 3.
#[inline]
pub fn sync_scan_blocks<F>(data: &[u8], valid_starts: usize, level: SimdLevel, mut on_block: F)
where
    F: FnMut(usize, u64),
{
    let len = data.len();
    if valid_starts == 0 || len <= SYNC_LOOKAHEAD {
        return;
    }
    let eff = dredge_simd::effective_simd_level(level);
    let mut base = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        if eff >= SimdLevel::Avx512Bw && valid_starts >= 64 && len >= 99 {
            base = unsafe { sync_scan_blocks_avx512(data, valid_starts, &mut on_block) };
        }
    }

    while base < valid_starts {
        let max_by_la = len.saturating_sub(base + SYNC_LOOKAHEAD);
        if max_by_la == 0 {
            break;
        }
        let count = (valid_starts - base).min(64).min(max_by_la);
        let mask = sync_mask_block(&data[base..], count, eff);
        on_block(base, mask);
        base += count;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn sync_scan_blocks_avx512<F>(data: &[u8], valid_starts: usize, on_block: &mut F) -> usize
where
    F: FnMut(usize, u64),
{
    use core::arch::x86_64::*;

    let ptr = data.as_ptr();
    let len = data.len();
    let mask_df_256 = _mm256_set1_epi8(0xDFu8 as i8);
    let c0 = _mm512_set1_epi16(0x9E37u16 as i16);
    let c1 = _mm512_set1_epi16(0x85EBu16 as i16);
    let c2 = _mm512_set1_epi16(0xC2B2u16 as i16);
    let c3 = _mm512_set1_epi16(0x27D4u16 as i16);
    let max_non_per = _mm512_set1_epi16(0xFFFEu16 as i16);
    let all_ones = _mm512_set1_epi16(-1i16);

    let rank32 = |off: usize| -> __m512i {
        // SAFETY: callers guarantee `off + 35 <= len`.
        let (b0, b1, b2, b3) = unsafe {
            (
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(off + 1).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(off + 2).cast::<__m256i>()),
                    mask_df_256,
                ),
                _mm256_and_si256(
                    _mm256_loadu_si256(ptr.add(off + 3).cast::<__m256i>()),
                    mask_df_256,
                ),
            )
        };
        let u0 = _mm512_cvtepu8_epi16(b0);
        let u1 = _mm512_cvtepu8_epi16(b1);
        let u2 = _mm512_cvtepu8_epi16(b2);
        let u3 = _mm512_cvtepu8_epi16(b3);

        let h01 = _mm512_xor_si512(_mm512_mullo_epi16(u0, c0), _mm512_mullo_epi16(u1, c1));
        let h23 = _mm512_xor_si512(_mm512_mullo_epi16(u2, c2), _mm512_mullo_epi16(u3, c3));
        let h = _mm512_xor_si512(h01, h23);
        let clamped = _mm512_min_epu16(h, max_non_per);
        let per_mask = _mm512_cmpeq_epi16_mask(u0, u2) & _mm512_cmpeq_epi16_mask(u1, u3);
        _mm512_mask_mov_epi16(clamped, per_mask, all_ones)
    };

    let mut base = 0usize;
    let mut r0 = rank32(0);
    // For each 64B block, `r1 = rank32(base + 32)` and `r2 = rank32(base + 64)` need `base + 99 <= len`.
    while base + 64 <= valid_starts && base + 99 <= len {
        let r1 = rank32(base + 32);
        let r2 = rank32(base + 64);

        let r0_s8 = _mm512_alignr_epi32::<4>(r1, r0);
        let r1_s8 = _mm512_alignr_epi32::<4>(r2, r1);
        let r2_s8 = _mm512_alignr_epi32::<4>(all_ones, r2);

        let m2_0 = _mm512_min_epu16(r0, _mm512_alignr_epi8::<2>(r0_s8, r0));
        let m2_1 = _mm512_min_epu16(r1, _mm512_alignr_epi8::<2>(r1_s8, r1));
        let m2_2 = _mm512_min_epu16(r2, _mm512_alignr_epi8::<2>(r2_s8, r2));

        let m4_0 = _mm512_min_epu16(m2_0, _mm512_alignr_epi32::<1>(m2_1, m2_0));
        let m4_1 = _mm512_min_epu16(m2_1, _mm512_alignr_epi32::<1>(m2_2, m2_1));
        let m4_2 = _mm512_min_epu16(m2_2, _mm512_alignr_epi32::<1>(all_ones, m2_2));

        let m8_0 = _mm512_min_epu16(m4_0, _mm512_alignr_epi32::<2>(m4_1, m4_0));
        let m9_0 = _mm512_min_epu16(m8_0, r0_s8);
        let lo32 = _mm512_cmpneq_epi16_mask(m9_0, all_ones)
            & (_mm512_cmpeq_epi16_mask(r0, m9_0) | _mm512_cmpeq_epi16_mask(r0_s8, m9_0));

        let m8_1 = _mm512_min_epu16(m4_1, _mm512_alignr_epi32::<2>(m4_2, m4_1));
        let m9_1 = _mm512_min_epu16(m8_1, r1_s8);
        let hi32 = _mm512_cmpneq_epi16_mask(m9_1, all_ones)
            & (_mm512_cmpeq_epi16_mask(r1, m9_1) | _mm512_cmpeq_epi16_mask(r1_s8, m9_1));

        on_block(base, (lo32 as u64) | ((hi32 as u64) << 32));
        r0 = r2;
        base += 64;
    }
    base
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sync_mask_64_neon_ptr(ptr: *const u8) -> u64 {
    use core::arch::aarch64::*;

    static POW2_U16: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

    let mask_df = vdupq_n_u8(0xDF);
    let c0 = vdupq_n_u16(0x9E37);
    let c1 = vdupq_n_u16(0x85EB);
    let c2 = vdupq_n_u16(0xC2B2);
    let c3 = vdupq_n_u16(0x27D4);
    let max_non_per = vdupq_n_u16(0xFFFE);
    let all_ones = vdupq_n_u16(0xFFFF);
    // SAFETY: `POW2_U16` has 8 initialized `u16` lanes.
    let pow2 = unsafe { vld1q_u16(POW2_U16.as_ptr()) };

    let rank8 = |base: usize| -> uint16x8_t {
        // SAFETY: `base <= 64` and `ptr` has at least 80 valid readable bytes.
        let raw = unsafe { vld1q_u8(ptr.add(base)) };
        let u = vandq_u8(raw, mask_df);
        let u0 = vmovl_u8(vget_low_u8(u));
        let u1 = vmovl_u8(vget_low_u8(vextq_u8::<1>(u, u)));
        let u2 = vmovl_u8(vget_low_u8(vextq_u8::<2>(u, u)));
        let u3 = vmovl_u8(vget_low_u8(vextq_u8::<3>(u, u)));

        let h01 = veorq_u16(vmulq_u16(u0, c0), vmulq_u16(u1, c1));
        let h23 = veorq_u16(vmulq_u16(u2, c2), vmulq_u16(u3, c3));
        let h = veorq_u16(h01, h23);
        let clamped = vminq_u16(h, max_non_per);
        let is_per = vandq_u16(vceqq_u16(u0, u2), vceqq_u16(u1, u3));
        vorrq_u16(clamped, is_per)
    };

    let r: [uint16x8_t; 9] = [
        rank8(0),
        rank8(8),
        rank8(16),
        rank8(24),
        rank8(32),
        rank8(40),
        rank8(48),
        rank8(56),
        rank8(64),
    ];

    let mut m2 = [all_ones; 9];
    for k in 0..8 {
        m2[k] = vminq_u16(r[k], vextq_u16::<1>(r[k], r[k + 1]));
    }
    m2[8] = vminq_u16(r[8], vextq_u16::<1>(r[8], all_ones));

    let mut m4 = [all_ones; 9];
    for k in 0..8 {
        m4[k] = vminq_u16(m2[k], vextq_u16::<2>(m2[k], m2[k + 1]));
    }
    m4[8] = vminq_u16(m2[8], vextq_u16::<2>(m2[8], all_ones));

    let mut out = 0u64;
    for k in 0..8 {
        let m8 = vminq_u16(m4[k], vextq_u16::<4>(m4[k], m4[k + 1]));
        let m9 = vminq_u16(m8, r[k + 1]);
        let is_ffff = vceqq_u16(m9, all_ones);
        let hit = vorrq_u16(vceqq_u16(r[k], m9), vceqq_u16(r[k + 1], m9));
        let valid_hit = vbicq_u16(hit, is_ffff);
        let byte_bits = vaddvq_u16(vandq_u16(valid_hit, pow2)) as u64;
        out |= byte_bits << (k * 8);
    }
    out
}

#[inline(always)]
pub fn sync_key_u128(win16: &[u8]) -> (u64, u64) {
    let raw0 = u64::from_le_bytes(win16[0..8].try_into().unwrap());
    let raw1 = u64::from_le_bytes(win16[8..16].try_into().unwrap());
    (raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64)
}

#[inline(always)]
unsafe fn load_raw_u128_le(ptr: *const u8) -> (u64, u64) {
    let raw0 = unsafe { ptr.cast::<u64>().read_unaligned().to_le() };
    let raw1 = unsafe { ptr.add(8).cast::<u64>().read_unaligned().to_le() };
    (raw0, raw1)
}

fn compute_window_masks(win16: &[u8], caseless: bool) -> (u64, u64, u64, u64) {
    let mut w0_mask = 0u64;
    let mut w0_val = 0u64;
    for (k, &b) in win16[..8].iter().enumerate() {
        let (m, v) = if caseless && b.is_ascii_alphabetic() {
            (0xDFu64, (b & 0xDF) as u64)
        } else {
            (0xFFu64, b as u64)
        };
        w0_mask |= m << (k * 8);
        w0_val |= v << (k * 8);
    }
    let mut w1_mask = 0u64;
    let mut w1_val = 0u64;
    for k in 0..8 {
        let b = win16[8 + k];
        let (m, v) = if caseless && b.is_ascii_alphabetic() {
            (0xDFu64, (b & 0xDF) as u64)
        } else {
            (0xFFu64, b as u64)
        };
        w1_mask |= m << (k * 8);
        w1_val |= v << (k * 8);
    }
    (w0_mask, w0_val, w1_mask, w1_val)
}

#[inline]
fn window_rarity_score(win16: &[u8], caseless: bool) -> u32 {
    let mut sum = 0u32;
    let mut rarest_bonus = 0u32;
    for &b in win16 {
        let inv = 255u32 - (byte_rank(b, caseless) as u32);
        sum += inv;
        if inv > rarest_bonus {
            rarest_bonus = inv;
        }
    }
    sum + rarest_bonus * 4
}

fn select_best_sync_anchor(
    bytes: &[u8],
    caseless: bool,
    claimed_keys: &FxHashMap<(u64, u64), usize>,
) -> (u16, (u64, u64)) {
    let max_d = (bytes.len() - SYNC_KEY_LEN).min(u16::MAX as usize);
    let mut best_unclaimed: Option<(u32, u16, (u64, u64))> = None;
    let mut best_any: Option<(u32, u16, (u64, u64))> = None;

    for d in 0..=max_d {
        if !is_sync_at_slice(bytes, d) {
            continue;
        }
        let win = &bytes[d..d + SYNC_KEY_LEN];
        let score = window_rarity_score(win, caseless);
        let key = sync_key_u128(win);
        let d_u16 = d as u16;

        if best_any.is_none_or(|(s, _, _)| score > s) {
            best_any = Some((score, d_u16, key));
        }
        if !claimed_keys.contains_key(&key) && best_unclaimed.is_none_or(|(s, _, _)| score > s) {
            best_unclaimed = Some((score, d_u16, key));
        }
    }

    let (_, d_best, key) = best_unclaimed
        .or(best_any)
        .expect("sync-capable literal must contain at least one synchronizing anchor");
    (d_best, key)
}

struct PreparedSyncPattern {
    bytes: Vec<u8>,
    eff_ci: bool,
    union_groups: u64,
    anchor_offset: u16,
    w0_mask: u64,
    w0_val: u64,
    w1_mask: u64,
    w1_val: u64,
    single_report: ReportId,
    single_ekey: u32,
    multi_targets: Vec<ConfirmTarget>,
}

impl PreparedSyncPattern {
    fn into_slot(
        self,
        builder: &mut BytecodeBuilder,
        targets_out: &mut Vec<ConfirmTarget>,
        overflow_start: u32,
        overflow_len: u16,
    ) -> SyncSlot {
        debug_assert!(overflow_start <= SLOT_OVERFLOW_START_MASK);
        let full_bytes = builder.push_slice(&self.bytes);
        let mut overflow_and_flags = overflow_start & SLOT_OVERFLOW_START_MASK;
        if self.eff_ci {
            overflow_and_flags |= SLOT_FLAG_CASELESS;
        }
        let (report_id, ekey) = if self.multi_targets.is_empty() {
            (self.single_report, self.single_ekey)
        } else {
            overflow_and_flags |= SLOT_FLAG_MULTI_TARGET;
            let t_start = u32::try_from(targets_out.len()).expect("targets exceed u32");
            let t_count =
                u32::try_from(self.multi_targets.len()).expect("target_count exceeds u32");
            targets_out.extend(self.multi_targets);
            (ReportId(t_start), t_count)
        };
        SyncSlot {
            groups: self.union_groups,
            w0_mask: self.w0_mask,
            w0_val: self.w0_val,
            w1_mask: self.w1_mask,
            w1_val: self.w1_val,
            full_bytes,
            overflow_and_flags,
            anchor_offset: self.anchor_offset,
            overflow_len,
            report_id,
            ekey,
        }
    }
}

struct PreparedSyncSet {
    unique_keys: Vec<(u64, u64)>,
    buckets: Vec<Vec<PreparedSyncPattern>>,
    sync_groups: u64,
    max_lit_len: u32,
    min_lit_len: u32,
}

fn prepare_sync_set(sync_literals: Vec<LiteralDef>) -> PreparedSyncSet {
    let mut dedup_map: IndexMap<(Vec<u8>, bool), Vec<LiteralDef>> =
        IndexMap::with_capacity(sync_literals.len());
    for lit in sync_literals {
        if lit.groups == 0 {
            continue;
        }
        let key = canonical_lit_key(&lit.bytes, lit.caseless);
        dedup_map.entry(key).or_default().push(lit);
    }

    let mut unique_keys: Vec<(u64, u64)> = Vec::with_capacity(dedup_map.len());
    let mut buckets: Vec<Vec<PreparedSyncPattern>> = Vec::with_capacity(dedup_map.len());
    let mut key_to_bucket: FxHashMap<(u64, u64), usize> =
        FxHashMap::with_capacity_and_hasher(dedup_map.len(), Default::default());

    let mut sync_groups = 0u64;
    let mut max_lit_len = 0u32;
    let mut min_lit_len = u32::MAX;

    for ((_, eff_ci), group) in dedup_map {
        let first = &group[0];
        let nlen = first.bytes.len() as u32;
        max_lit_len = max_lit_len.max(nlen);
        min_lit_len = min_lit_len.min(nlen);

        let mut union_groups = 0u64;
        for item in &group {
            union_groups |= item.groups;
        }
        sync_groups |= union_groups;

        let (anchor_offset, key) = select_best_sync_anchor(&first.bytes, eff_ci, &key_to_bucket);
        let d = anchor_offset as usize;
        let win16 = &first.bytes[d..d + SYNC_KEY_LEN];
        let (w0_mask, w0_val, w1_mask, w1_val) = compute_window_masks(win16, eff_ci);

        let (single_report, single_ekey, multi_targets) = if group.len() == 1 {
            (first.report_id, first.ekey, Vec::new())
        } else {
            let tgts = group
                .iter()
                .map(|item| ConfirmTarget {
                    groups: item.groups,
                    report_id: item.report_id,
                    ekey: item.ekey,
                })
                .collect();
            (first.report_id, u32::MAX, tgts)
        };

        let pat = PreparedSyncPattern {
            bytes: first.bytes.clone(),
            eff_ci,
            union_groups,
            anchor_offset,
            w0_mask,
            w0_val,
            w1_mask,
            w1_val,
            single_report,
            single_ekey,
            multi_targets,
        };

        if let Some(&b_idx) = key_to_bucket.get(&key) {
            buckets[b_idx].push(pat);
        } else {
            let b_idx = unique_keys.len();
            unique_keys.push(key);
            buckets.push(vec![pat]);
            key_to_bucket.insert(key, b_idx);
        }
    }

    if min_lit_len == u32::MAX {
        min_lit_len = SYNC_MIN_LEN as u32;
    }

    PreparedSyncSet {
        unique_keys,
        buckets,
        sync_groups,
        max_lit_len,
        min_lit_len,
    }
}

/// Compiles a pre-partitioned `sync_literals` set together with an optional `short_sub` sub-table.
pub fn compile_sync_with_sub(
    builder: &mut BytecodeBuilder,
    sync_literals: Vec<LiteralDef>,
    short_sub: Option<(Offset<HwlmTable>, u64)>,
) -> Offset<SyncHeader> {
    let prepared = prepare_sync_set(sync_literals);
    let built = build_ptrhash_u128(&prepared.unique_keys)
        .expect("PtrHash construction failed on deduplicated 128-bit sync keys");

    emit_sync_header(builder, prepared, &built, short_sub)
}

/// Compiles an arbitrary literal set into a `SyncHeader`, automatically routing `< 24B` or
/// purely periodic literals into an embedded `short_sub` `HwlmTable` (`HybridSync`).
pub fn compile_sync(
    builder: &mut BytecodeBuilder,
    literals: Vec<LiteralDef>,
    platform: Platform,
) -> Offset<SyncHeader> {
    assert!(!literals.is_empty());
    let (sync_lits, mut residual_lits) = partition_sync_literals(literals);

    if sync_lits.is_empty() {
        let mut sub_groups = 0u64;
        for l in &residual_lits {
            sub_groups |= l.groups;
        }
        let sub_off = compile_hwlm_auto(builder, residual_lits, platform);
        return compile_sync_with_sub(builder, Vec::new(), Some((sub_off, sub_groups)));
    }

    let prepared = prepare_sync_set(sync_lits.clone());
    if let Some(built) = build_ptrhash_u128(&prepared.unique_keys) {
        let short_sub = if residual_lits.is_empty() {
            None
        } else {
            let mut sub_groups = 0u64;
            for l in &residual_lits {
                sub_groups |= l.groups;
            }
            let sub_off = compile_hwlm_auto(builder, residual_lits, platform);
            Some((sub_off, sub_groups))
        };
        emit_sync_header(builder, prepared, &built, short_sub)
    } else {
        // Fallback without recursion: merge everything into an FDR-backed HwlmTable.
        residual_lits.extend(sync_lits);
        let mut sub_groups = 0u64;
        let mut max_len = 0u32;
        for l in &residual_lits {
            sub_groups |= l.groups;
            max_len = max_len.max(l.bytes.len() as u32);
        }
        let fdr_off = compile_fdr(builder, residual_lits);
        let sub_off = builder.push_pod(&HwlmTable {
            accel1: AccelScheme::none(),
            accel0: AccelScheme::none(),
            accel1_groups: 1,
            max_lit_len: max_len,
            engine_offset: fdr_off.raw_offset(),
            kind: HwlmEngineKind::Fdr as u8,
            accel1_offset: 0,
            accel0_offset: 0,
            pad0: [0; 13],
        });
        let empty_prep = prepare_sync_set(Vec::new());
        let empty_built = build_ptrhash_u128(&[]).unwrap();
        emit_sync_header(
            builder,
            empty_prep,
            &empty_built,
            Some((sub_off, sub_groups)),
        )
    }
}

fn emit_sync_header(
    builder: &mut BytecodeBuilder,
    prepared: PreparedSyncSet,
    built: &crate::lit::ptrhash::BuiltPtrHash,
    short_sub: Option<(Offset<HwlmTable>, u64)>,
) -> Offset<SyncHeader> {
    let ptr_meta = write_ptrhash_meta(builder, built);
    let num_slots = built.num_slots as usize;

    let mut bloom_words = if num_slots == 0 {
        Vec::new()
    } else {
        vec![0u64; SYNC_BLOOM_WORDS]
    };
    let mut slot_tags = vec![0u8; num_slots];
    let mut slots = vec![SyncSlot::zeroed(); num_slots];
    let mut overflow_slots = Vec::<SyncSlot>::new();
    let mut targets = Vec::<ConfirmTarget>::new();

    for (key_idx, bucket_pats) in prepared.buckets.into_iter().enumerate() {
        let (k0, k1) = prepared.unique_keys[key_idx];
        let (bw_idx, bmask) = sync_bloom_pair(k0, k1);
        bloom_words[bw_idx] |= bmask;

        let slot_idx = built.key_slots[key_idx] as usize;
        let (hx_lo, _) = ptr_hash_u128(k0, k1, built.seed);
        slot_tags[slot_idx] = ptr_tag_u8(hx_lo);

        let mut pat_iter = bucket_pats.into_iter();
        let primary = pat_iter.next().expect("sync key bucket must be non-empty");
        let rem_len = pat_iter.len();
        let (ov_start, ov_len) = if rem_len == 0 {
            (0u32, 0u16)
        } else {
            let start = u32::try_from(overflow_slots.len()).expect("overflow_slots exceeds u32");
            let len = u16::try_from(rem_len).expect("overflow chain exceeds u16");
            for ov_pat in pat_iter {
                let ov_slot = ov_pat.into_slot(builder, &mut targets, 0, 0);
                overflow_slots.push(ov_slot);
            }
            (start, len)
        };
        slots[slot_idx] = primary.into_slot(builder, &mut targets, ov_start, ov_len);
    }

    let bloom_off = builder.push_slice(&bloom_words);
    let tags_off = builder.push_aligned_bytes(8, &slot_tags);
    let slots_off = builder.push_slice(&slots);
    let overflow_off = builder.push_slice(&overflow_slots);
    let targets_off = builder.push_slice(&targets);

    let (has_short_sub, short_sub_kind, short_sub_offset, sub_groups, sub_max_len) =
        if let Some((sub_off, sg)) = short_sub {
            let sub_tbl = builder.read_pod(sub_off);
            (
                1u8,
                sub_tbl.kind,
                sub_off.raw_offset(),
                sg,
                sub_tbl.max_lit_len,
            )
        } else {
            (0u8, 0u8, 0u32, 0u64, 0u32)
        };

    let all_groups = prepared.sync_groups | sub_groups;
    let max_lit_len = prepared.max_lit_len.max(sub_max_len);
    let ptr_bucket_fn = if num_slots == 0 {
        BUCKET_FN_LINEAR
    } else {
        built.bucket_fn_kind
    };

    builder.push_pod(&SyncHeader {
        ptr_meta,
        bloom: bloom_off,
        slot_tags: tags_off,
        slots: slots_off,
        overflow_slots: overflow_off,
        targets: targets_off,
        all_groups,
        sync_groups: prepared.sync_groups,
        sub_groups,
        max_lit_len,
        min_lit_len: prepared.min_lit_len,
        short_sub_offset,
        ptr_bucket_fn,
        has_short_sub,
        short_sub_kind,
        pad0: 0,
        pad: [0; 16],
    })
}

#[derive(Clone, Copy)]
struct PendingSyncHit<'a> {
    end_pos: usize,
    seq: u32,
    slot: &'a SyncSlot,
}

#[inline(always)]
fn prefetch_slot(slots: &[SyncSlot], idx: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let ptr = slots.as_ptr().wrapping_add(idx).cast::<i8>();
        // SAFETY: `_mm_prefetch` is an advisory cache hint that never faults.
        unsafe {
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (slots, idx);
    }
}

#[inline]
fn fire_slot_hit(
    slot: &SyncSlot,
    targets: &[ConfirmTarget],
    end_pos: usize,
    active_groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    if (slot.groups & *active_groups) == 0 {
        return true;
    }
    let n_len = slot.full_len();
    if !slot.is_multi_target() {
        let ekey = slot.ekey;
        if ekey != u32::MAX {
            if *last_ekey == ekey {
                return true;
            }
            if let Some((layout, ref ex_bytes)) = *exhausted
                && MmBitView::new(layout, ex_bytes).contains(ekey)
            {
                *last_ekey = ekey;
                return true;
            }
        }
        let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
        if !on_hit(slot.report_id, end_pos, n_len, active_groups, ex_slice) {
            return false;
        }
        if ekey != u32::MAX
            && let Some((layout, ref ex_bytes)) = *exhausted
            && MmBitView::new(layout, ex_bytes).contains(ekey)
        {
            *last_ekey = ekey;
        }
    } else {
        let t_start = slot.target_start();
        let t_end = t_start + slot.target_count();
        for tgt in &targets[t_start..t_end] {
            if (tgt.groups & *active_groups) == 0 {
                continue;
            }
            let ekey = tgt.ekey;
            if ekey != u32::MAX {
                if *last_ekey == ekey {
                    continue;
                }
                if let Some((layout, ref ex_bytes)) = *exhausted
                    && MmBitView::new(layout, ex_bytes).contains(ekey)
                {
                    *last_ekey = ekey;
                    continue;
                }
            }
            let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
            if !on_hit(tgt.report_id, end_pos, n_len, active_groups, ex_slice) {
                return false;
            }
            if ekey != u32::MAX
                && let Some((layout, ref ex_bytes)) = *exhausted
                && MmBitView::new(layout, ex_bytes).contains(ekey)
            {
                *last_ekey = ekey;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn verify_one_slot<'a>(
    raw_slab: &'a [u8],
    slot: &'a SyncSlot,
    raw_w0: u64,
    raw_w1: u64,
    v_sync: usize,
    hist_len: usize,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    group_filter: Option<u64>,
    seq_counter: &mut u32,
    out_hits: &mut SmallVec<[PendingSyncHit<'a>; 8]>,
) {
    if let Some(gf) = group_filter
        && (slot.groups & gf) == 0
    {
        return;
    }
    if ((raw_w0 & slot.w0_mask) != slot.w0_val) | ((raw_w1 & slot.w1_mask) != slot.w1_val) {
        return;
    }
    let d = slot.anchor_offset as usize;
    if v_sync < d {
        return;
    }
    let nlen = slot.full_len();
    let v_start = v_sync - d;
    let v_end = v_start + nlen - 1;
    if v_end < hist_len || v_end >= hist_len + buf.len() {
        return;
    }
    let end_pos = v_end - hist_len;
    if end_pos < start_offset {
        return;
    }
    let b_off = slot.full_bytes.raw_offset() as usize;
    let needle = &raw_slab[b_off..b_off + nlen];
    if matches_cross_boundary(history, buf, end_pos, needle, slot.is_caseless()) {
        let seq = *seq_counter;
        *seq_counter = seq.wrapping_add(1);
        out_hits.push(PendingSyncHit { end_pos, seq, slot });
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn probe_slot_chain<'a>(
    raw_slab: &'a [u8],
    slot_tags: &'a [u8],
    slots: &'a [SyncSlot],
    overflow_slots: &'a [SyncSlot],
    slot_idx: usize,
    raw_w0: u64,
    raw_w1: u64,
    key_w0: u64,
    key_w1: u64,
    v_sync: usize,
    hist_len: usize,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    group_filter: Option<u64>,
    seq_counter: &mut u32,
    out_hits: &mut SmallVec<[PendingSyncHit<'a>; 8]>,
) {
    if slot_tags.get(slot_idx).copied().unwrap_or(0) == 0 {
        return;
    }
    let Some(slot) = slots.get(slot_idx) else {
        return;
    };
    let folded_ok = (slot.groups != 0)
        & ((slot.w0_val & CASE_FOLD_U64) == key_w0)
        & ((slot.w1_val & CASE_FOLD_U64) == key_w1);
    if !folded_ok {
        return;
    }
    verify_one_slot(
        raw_slab,
        slot,
        raw_w0,
        raw_w1,
        v_sync,
        hist_len,
        history,
        buf,
        start_offset,
        group_filter,
        seq_counter,
        out_hits,
    );
    let ov_len = slot.overflow_len as usize;
    if ov_len > 0 {
        let ov_start = slot.overflow_start();
        for ov in &overflow_slots[ov_start..ov_start + ov_len] {
            verify_one_slot(
                raw_slab,
                ov,
                raw_w0,
                raw_w1,
                v_sync,
                hist_len,
                history,
                buf,
                start_offset,
                group_filter,
                seq_counter,
                out_hits,
            );
        }
    }
}

struct SyncBatcher {
    v_syncs: [usize; 16],
    raws: [(u64, u64); 16],
    keys: [(u64, u64); 16],
    len: usize,
}

impl SyncBatcher {
    #[inline]
    const fn new() -> Self {
        Self {
            v_syncs: [0; 16],
            raws: [(0, 0); 16],
            keys: [(0, 0); 16],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, v_sync: usize, raw0: u64, raw1: u64) -> bool {
        let idx = self.len;
        self.v_syncs[idx] = v_sync;
        self.raws[idx] = (raw0, raw1);
        self.keys[idx] = (raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64);
        self.len = idx + 1;
        self.len == 16
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn flush_16<'a>(
        &mut self,
        ptr_view: &PtrHashView<'a>,
        raw_slab: &'a [u8],
        slot_tags: &'a [u8],
        slots: &'a [SyncSlot],
        overflow_slots: &'a [SyncSlot],
        hist_len: usize,
        history: &[u8],
        buf: &[u8],
        start_offset: usize,
        group_filter: Option<u64>,
        seq_counter: &mut u32,
        out_hits: &mut SmallVec<[PendingSyncHit<'a>; 8]>,
    ) -> usize {
        debug_assert_eq!(self.len, 16);
        let keys0: &[(u64, u64); 8] = self.keys[0..8].try_into().unwrap();
        let keys1: &[(u64, u64); 8] = self.keys[8..16].try_into().unwrap();

        let idx0 = ptr_view.index_batch_u128::<8>(keys0);
        for &si in &idx0 {
            prefetch_slot(slots, si);
        }
        let idx1 = ptr_view.index_batch_u128::<8>(keys1);
        for &si in &idx1 {
            prefetch_slot(slots, si);
        }

        for (k, &slot_i) in idx0.iter().enumerate() {
            let (raw0, raw1) = self.raws[k];
            let (key0, key1) = self.keys[k];
            probe_slot_chain(
                raw_slab,
                slot_tags,
                slots,
                overflow_slots,
                slot_i,
                raw0,
                raw1,
                key0,
                key1,
                self.v_syncs[k],
                hist_len,
                history,
                buf,
                start_offset,
                group_filter,
                seq_counter,
                out_hits,
            );
        }
        for (k, &slot_i) in idx1.iter().enumerate() {
            let j = 8 + k;
            let (raw0, raw1) = self.raws[j];
            let (key0, key1) = self.keys[j];
            probe_slot_chain(
                raw_slab,
                slot_tags,
                slots,
                overflow_slots,
                slot_i,
                raw0,
                raw1,
                key0,
                key1,
                self.v_syncs[j],
                hist_len,
                history,
                buf,
                start_offset,
                group_filter,
                seq_counter,
                out_hits,
            );
        }

        let last_v_sync = self.v_syncs[15];
        self.len = 0;
        last_v_sync
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn flush_tail<'a>(
        &mut self,
        ptr_view: &PtrHashView<'a>,
        raw_slab: &'a [u8],
        slot_tags: &'a [u8],
        slots: &'a [SyncSlot],
        overflow_slots: &'a [SyncSlot],
        hist_len: usize,
        history: &[u8],
        buf: &[u8],
        start_offset: usize,
        group_filter: Option<u64>,
        seq_counter: &mut u32,
        out_hits: &mut SmallVec<[PendingSyncHit<'a>; 8]>,
    ) {
        let rem = self.len;
        if rem == 0 {
            return;
        }
        let mut start = 0usize;
        if rem >= 8 {
            let keys0: &[(u64, u64); 8] = self.keys[0..8].try_into().unwrap();
            let idx0 = ptr_view.index_batch_u128::<8>(keys0);
            for &si in &idx0 {
                prefetch_slot(slots, si);
            }
            for (k, &slot_i) in idx0.iter().enumerate() {
                let (raw0, raw1) = self.raws[k];
                let (key0, key1) = self.keys[k];
                probe_slot_chain(
                    raw_slab,
                    slot_tags,
                    slots,
                    overflow_slots,
                    slot_i,
                    raw0,
                    raw1,
                    key0,
                    key1,
                    self.v_syncs[k],
                    hist_len,
                    history,
                    buf,
                    start_offset,
                    group_filter,
                    seq_counter,
                    out_hits,
                );
            }
            start = 8;
        }
        for j in start..rem {
            let (raw0, raw1) = self.raws[j];
            let (key0, key1) = self.keys[j];
            let si = ptr_view.index_u128(key0, key1);
            probe_slot_chain(
                raw_slab,
                slot_tags,
                slots,
                overflow_slots,
                si,
                raw0,
                raw1,
                key0,
                key1,
                self.v_syncs[j],
                hist_len,
                history,
                buf,
                start_offset,
                group_filter,
                seq_counter,
                out_hits,
            );
        }
        self.len = 0;
    }
}

#[inline]
fn drain_ready_pending(
    pending: &mut SmallVec<[PendingSyncHit<'_>; 8]>,
    hist_len: usize,
    max_safe_v_end: Option<usize>,
    targets: &[ConfirmTarget],
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    if pending.is_empty() {
        return true;
    }
    pending.sort_unstable_by_key(|h| (h.end_pos, h.seq));

    let drain_cnt = if let Some(limit_v_end) = max_safe_v_end {
        pending.partition_point(|h| hist_len + h.end_pos <= limit_v_end)
    } else {
        pending.len()
    };

    for idx in 0..drain_cnt {
        let h = pending[idx];
        if !fire_slot_hit(
            h.slot, targets, h.end_pos, groups, exhausted, last_ekey, on_hit,
        ) {
            pending.drain(..drain_cnt);
            return false;
        }
    }
    if drain_cnt > 0 {
        pending.drain(..drain_cnt);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn exec_sync_only(
    slab: &AlignedSlab,
    header: &SyncHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    if (*groups & header.sync_groups) == 0 {
        return true;
    }
    let hist_len = history.len();
    if hist_len + buf.len() < header.min_lit_len as usize {
        return true;
    }

    let raw_slab = slab.as_bytes();
    let ptr_view = PtrHashView::new(slab, &header.ptr_meta, header.ptr_bucket_fn);
    if ptr_view.is_empty() {
        return true;
    }
    let bloom = slab.get_slice(header.bloom).unwrap();
    let slot_tags = slab.get_slice(header.slot_tags).unwrap();
    let slots = slab.get_slice(header.slots).unwrap();
    let overflow_slots = slab.get_slice(header.overflow_slots).unwrap();
    let targets = slab.get_slice(header.targets).unwrap();

    let mut batcher = SyncBatcher::new();
    let mut pending: SmallVec<[PendingSyncHit<'_>; 8]> = SmallVec::new();
    let mut seq_counter = 0u32;
    let mut last_ekey = u32::MAX;

    if hist_len > 0 {
        let max_len = header.max_lit_len as usize;
        let h_take = hist_len.min(max_len.saturating_sub(1));
        let b_take = buf.len().min(SYNC_KEY_LEN - 1);
        let seam_total = h_take + b_take;
        if seam_total >= SYNC_KEY_LEN {
            let seam_count = h_take.min(seam_total - (SYNC_KEY_LEN - 1));
            let v_base = hist_len - h_take;
            let mut stack_seam = [0u8; 272];
            let mut heap_seam = Vec::new();
            let seam: &[u8] = if seam_total <= stack_seam.len() {
                stack_seam[..h_take].copy_from_slice(&history[hist_len - h_take..]);
                stack_seam[h_take..seam_total].copy_from_slice(&buf[..b_take]);
                &stack_seam[..seam_total]
            } else {
                heap_seam.reserve_exact(seam_total);
                heap_seam.extend_from_slice(&history[hist_len - h_take..]);
                heap_seam.extend_from_slice(&buf[..b_take]);
                &heap_seam
            };

            let seam_ptr = seam.as_ptr();
            let mut s_pos = 0usize;
            while s_pos < seam_count {
                let cnt = (seam_count - s_pos).min(64);
                let mut mask = sync_mask_block(&seam[s_pos..], cnt, level);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = s_pos + bit;
                    // SAFETY: `idx < seam_count <= seam_total - 15`, so `idx + 16 <= seam_total`.
                    let (raw0, raw1) = unsafe { load_raw_u128_le(seam_ptr.add(idx)) };
                    if !sync_bloom_may_contain(bloom, raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64) {
                        continue;
                    }
                    if batcher.push(v_base + idx, raw0, raw1) {
                        let gf = if pending.is_empty() {
                            Some(*groups)
                        } else {
                            None
                        };
                        let last_v = batcher.flush_16(
                            &ptr_view,
                            raw_slab,
                            slot_tags,
                            slots,
                            overflow_slots,
                            hist_len,
                            history,
                            buf,
                            start_offset,
                            gf,
                            &mut seq_counter,
                            &mut pending,
                        );
                        if !pending.is_empty() {
                            if !drain_ready_pending(
                                &mut pending,
                                hist_len,
                                Some(last_v + 15),
                                targets,
                                groups,
                                exhausted,
                                &mut last_ekey,
                                on_hit,
                            ) {
                                return false;
                            }
                            if (*groups & header.sync_groups) == 0 && pending.is_empty() {
                                return true;
                            }
                        }
                    }
                }
                s_pos += cnt;
            }
        }
    }

    if buf.len() >= SYNC_KEY_LEN {
        let buf_sync_start = if hist_len == 0 { start_offset } else { 0 };
        let buf_sync_limit = buf.len() - (SYNC_KEY_LEN - 1);
        let buf_ptr = buf.as_ptr();
        let mut b_pos = buf_sync_start;

        while b_pos < buf_sync_limit {
            let cnt = (buf_sync_limit - b_pos).min(64);
            let mut mask = sync_mask_block(&buf[b_pos..], cnt, level);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = b_pos + bit;
                // SAFETY: `idx < buf_sync_limit == buf.len() - 15`, so `idx + 16 <= buf.len()`.
                let (raw0, raw1) = unsafe { load_raw_u128_le(buf_ptr.add(idx)) };
                if !sync_bloom_may_contain(bloom, raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64) {
                    continue;
                }
                if batcher.push(hist_len + idx, raw0, raw1) {
                    let gf = if pending.is_empty() {
                        Some(*groups)
                    } else {
                        None
                    };
                    let last_v = batcher.flush_16(
                        &ptr_view,
                        raw_slab,
                        slot_tags,
                        slots,
                        overflow_slots,
                        hist_len,
                        history,
                        buf,
                        start_offset,
                        gf,
                        &mut seq_counter,
                        &mut pending,
                    );
                    if !pending.is_empty() {
                        if !drain_ready_pending(
                            &mut pending,
                            hist_len,
                            Some(last_v + 15),
                            targets,
                            groups,
                            exhausted,
                            &mut last_ekey,
                            on_hit,
                        ) {
                            return false;
                        }
                        if (*groups & header.sync_groups) == 0 && pending.is_empty() {
                            return true;
                        }
                    }
                }
            }
            b_pos += cnt;
        }
    }

    let gf = if pending.is_empty() {
        Some(*groups)
    } else {
        None
    };
    batcher.flush_tail(
        &ptr_view,
        raw_slab,
        slot_tags,
        slots,
        overflow_slots,
        hist_len,
        history,
        buf,
        start_offset,
        gf,
        &mut seq_counter,
        &mut pending,
    );

    drain_ready_pending(
        &mut pending,
        hist_len,
        None,
        targets,
        groups,
        exhausted,
        &mut last_ekey,
        on_hit,
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_all_sync_hits<'a>(
    slab: &'a AlignedSlab,
    header: &SyncHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    group_filter: Option<u64>,
    level: SimdLevel,
    out_hits: &mut SmallVec<[PendingSyncHit<'a>; 8]>,
) {
    let hist_len = history.len();
    if hist_len + buf.len() < header.min_lit_len as usize {
        return;
    }
    let ptr_view = PtrHashView::new(slab, &header.ptr_meta, header.ptr_bucket_fn);
    if ptr_view.is_empty() {
        return;
    }
    let raw_slab = slab.as_bytes();
    let bloom = slab.get_slice(header.bloom).unwrap();
    let slot_tags = slab.get_slice(header.slot_tags).unwrap();
    let slots = slab.get_slice(header.slots).unwrap();
    let overflow_slots = slab.get_slice(header.overflow_slots).unwrap();

    let mut batcher = SyncBatcher::new();
    let mut seq_counter = 0u32;

    if hist_len > 0 {
        let max_len = header.max_lit_len as usize;
        let h_take = hist_len.min(max_len.saturating_sub(1));
        let b_take = buf.len().min(SYNC_KEY_LEN - 1);
        let seam_total = h_take + b_take;
        if seam_total >= SYNC_KEY_LEN {
            let seam_count = h_take.min(seam_total - (SYNC_KEY_LEN - 1));
            let v_base = hist_len - h_take;
            let mut stack_seam = [0u8; 272];
            let mut heap_seam = Vec::new();
            let seam: &[u8] = if seam_total <= stack_seam.len() {
                stack_seam[..h_take].copy_from_slice(&history[hist_len - h_take..]);
                stack_seam[h_take..seam_total].copy_from_slice(&buf[..b_take]);
                &stack_seam[..seam_total]
            } else {
                heap_seam.reserve_exact(seam_total);
                heap_seam.extend_from_slice(&history[hist_len - h_take..]);
                heap_seam.extend_from_slice(&buf[..b_take]);
                &heap_seam
            };

            let seam_ptr = seam.as_ptr();
            let mut s_pos = 0usize;
            while s_pos < seam_count {
                let cnt = (seam_count - s_pos).min(64);
                let mut mask = sync_mask_block(&seam[s_pos..], cnt, level);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = s_pos + bit;
                    // SAFETY: `idx + 16 <= seam_total`.
                    let (raw0, raw1) = unsafe { load_raw_u128_le(seam_ptr.add(idx)) };
                    if !sync_bloom_may_contain(bloom, raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64) {
                        continue;
                    }
                    if batcher.push(v_base + idx, raw0, raw1) {
                        batcher.flush_16(
                            &ptr_view,
                            raw_slab,
                            slot_tags,
                            slots,
                            overflow_slots,
                            hist_len,
                            history,
                            buf,
                            start_offset,
                            group_filter,
                            &mut seq_counter,
                            out_hits,
                        );
                    }
                }
                s_pos += cnt;
            }
        }
    }

    if buf.len() >= SYNC_KEY_LEN {
        let buf_sync_start = if hist_len == 0 { start_offset } else { 0 };
        let buf_sync_limit = buf.len() - (SYNC_KEY_LEN - 1);
        let buf_ptr = buf.as_ptr();
        let mut b_pos = buf_sync_start;

        while b_pos < buf_sync_limit {
            let cnt = (buf_sync_limit - b_pos).min(64);
            let mut mask = sync_mask_block(&buf[b_pos..], cnt, level);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = b_pos + bit;
                // SAFETY: `idx + 16 <= buf.len()`.
                let (raw0, raw1) = unsafe { load_raw_u128_le(buf_ptr.add(idx)) };
                if !sync_bloom_may_contain(bloom, raw0 & CASE_FOLD_U64, raw1 & CASE_FOLD_U64) {
                    continue;
                }
                if batcher.push(hist_len + idx, raw0, raw1) {
                    batcher.flush_16(
                        &ptr_view,
                        raw_slab,
                        slot_tags,
                        slots,
                        overflow_slots,
                        hist_len,
                        history,
                        buf,
                        start_offset,
                        group_filter,
                        &mut seq_counter,
                        out_hits,
                    );
                }
            }
            b_pos += cnt;
        }
    }

    batcher.flush_tail(
        &ptr_view,
        raw_slab,
        slot_tags,
        slots,
        overflow_slots,
        hist_len,
        history,
        buf,
        start_offset,
        group_filter,
        &mut seq_counter,
        out_hits,
    );

    if out_hits.len() > 1 {
        out_hits.sort_unstable_by_key(|h| (h.end_pos, h.seq));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sub_segment(
    slab: &AlignedSlab,
    sub_table: &HwlmTable,
    history: &[u8],
    buf: &[u8],
    seg_start: usize,
    seg_end_excl: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    if seg_start >= seg_end_excl {
        return true;
    }
    let sub_buf = &buf[seg_start..seg_end_excl];
    let ex_reborrow = exhausted.as_mut().map(|(l, b)| (*l, &mut **b));

    if seg_start == 0 {
        return exec_hwlm_leaf(
            slab,
            sub_table,
            history,
            sub_buf,
            groups,
            ex_reborrow,
            level,
            on_hit,
        );
    }

    let need_hist = (sub_table.max_lit_len as usize).saturating_sub(1);
    let mut adj =
        |rep: ReportId, rel_end: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
            on_hit(rep, seg_start + rel_end, mlen, g, ex)
        };

    if need_hist == 0 {
        return exec_hwlm_leaf(
            slab,
            sub_table,
            &[],
            sub_buf,
            groups,
            ex_reborrow,
            level,
            &mut adj,
        );
    }

    if seg_start >= need_hist {
        let sub_hist = &buf[seg_start - need_hist..seg_start];
        return exec_hwlm_leaf(
            slab,
            sub_table,
            sub_hist,
            sub_buf,
            groups,
            ex_reborrow,
            level,
            &mut adj,
        );
    }

    if history.is_empty() {
        return exec_hwlm_leaf(
            slab,
            sub_table,
            &buf[..seg_start],
            sub_buf,
            groups,
            ex_reborrow,
            level,
            &mut adj,
        );
    }

    let from_orig_hist = (need_hist - seg_start).min(history.len());
    let total_hist = from_orig_hist + seg_start;
    let mut stack_hist = [0u8; 256];
    let mut heap_hist = Vec::new();
    let sub_hist: &[u8] = if total_hist <= stack_hist.len() {
        if from_orig_hist > 0 {
            stack_hist[..from_orig_hist]
                .copy_from_slice(&history[history.len() - from_orig_hist..]);
        }
        stack_hist[from_orig_hist..total_hist].copy_from_slice(&buf[..seg_start]);
        &stack_hist[..total_hist]
    } else {
        heap_hist.reserve_exact(total_hist);
        if from_orig_hist > 0 {
            heap_hist.extend_from_slice(&history[history.len() - from_orig_hist..]);
        }
        heap_hist.extend_from_slice(&buf[..seg_start]);
        &heap_hist
    };

    exec_hwlm_leaf(
        slab,
        sub_table,
        sub_hist,
        sub_buf,
        groups,
        ex_reborrow,
        level,
        &mut adj,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_short_sub_only(
    slab: &AlignedSlab,
    sub_table: &HwlmTable,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    let ex_reborrow = exhausted.as_mut().map(|(l, b)| (*l, &mut **b));
    if history.is_empty() && start_offset > 0 {
        let mut adj =
            |rep: ReportId, rel_end: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                on_hit(rep, start_offset + rel_end, mlen, g, ex)
            };
        return exec_hwlm_leaf(
            slab,
            sub_table,
            &[],
            &buf[start_offset..],
            groups,
            ex_reborrow,
            level,
            &mut adj,
        );
    }
    let mut filter =
        |rep: ReportId, end_pos: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
            if end_pos < start_offset {
                return true;
            }
            on_hit(rep, end_pos, mlen, g, ex)
        };
    exec_hwlm_leaf(
        slab,
        sub_table,
        history,
        buf,
        groups,
        ex_reborrow,
        level,
        &mut filter,
    )
}

/// Executes the `Sync` long-literal engine (and any attached `short_sub` residual sub-table)
/// across optional `history` and `buf`, delivering matches in non-decreasing `end_pos` order.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn exec_sync<F>(
    slab: &AlignedSlab,
    header: &SyncHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    exec_sync_dyn(
        slab,
        header,
        history,
        buf,
        start_offset,
        groups,
        exhausted,
        level,
        on_hit,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_sync_dyn(
    slab: &AlignedSlab,
    header: &SyncHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut HwlmHitCb<'_>,
) -> bool {
    if buf.is_empty() || (*groups & header.all_groups) == 0 || start_offset >= buf.len() {
        return true;
    }

    if header.has_short_sub == 0 || header.sub_groups == 0 {
        return exec_sync_only(
            slab,
            header,
            history,
            buf,
            start_offset,
            groups,
            exhausted,
            level,
            on_hit,
        );
    }

    let sub_table = slab
        .get_pod(Offset::<HwlmTable>::from_raw(header.short_sub_offset))
        .unwrap();

    if header.slots.is_empty() || header.sync_groups == 0 {
        if (*groups & header.sub_groups) == 0 {
            return true;
        }
        return run_short_sub_only(
            slab,
            sub_table,
            history,
            buf,
            start_offset,
            groups,
            exhausted,
            level,
            on_hit,
        );
    }

    let all_sync_groups_active = (*groups & header.sync_groups) == header.sync_groups;
    let collect_gf = if all_sync_groups_active {
        Some(*groups)
    } else {
        None
    };

    let mut sync_hits: SmallVec<[PendingSyncHit<'_>; 8]> = SmallVec::new();
    collect_all_sync_hits(
        slab,
        header,
        history,
        buf,
        start_offset,
        collect_gf,
        level,
        &mut sync_hits,
    );

    if sync_hits.is_empty() {
        if (*groups & header.sub_groups) == 0 {
            return true;
        }
        return run_short_sub_only(
            slab,
            sub_table,
            history,
            buf,
            start_offset,
            groups,
            exhausted,
            level,
            on_hit,
        );
    }

    let targets = slab.get_slice(header.targets).unwrap();
    let mut last_ekey = u32::MAX;

    // Fast merge path when all `short_sub` groups are already active (e.g. Block pure-literal or single-group).
    if (*groups & header.sub_groups) == header.sub_groups {
        let has_exhausted = exhausted.is_some();
        let ex_layout = exhausted
            .as_ref()
            .map(|(l, _)| *l)
            .unwrap_or_else(|| MmBitLayout::new(0));
        let mut sync_cursor = 0usize;
        let mut terminated = false;

        let sub_cont = if history.is_empty() && start_offset > 0 {
            let ex_reborrow = exhausted.as_mut().map(|(l, b)| (*l, &mut **b));
            let mut merge_cb = |rep: ReportId,
                                rel_end: usize,
                                mlen: usize,
                                g: &mut u64,
                                mut ex_opt: Option<&mut [u8]>|
             -> bool {
                let sub_end = start_offset + rel_end;
                while sync_cursor < sync_hits.len() && sync_hits[sync_cursor].end_pos <= sub_end {
                    let sh = sync_hits[sync_cursor];
                    sync_cursor += 1;
                    let mut tmp_ex = if has_exhausted {
                        ex_opt.as_deref_mut().map(|s| (ex_layout, s))
                    } else {
                        None
                    };
                    if !fire_slot_hit(
                        sh.slot,
                        targets,
                        sh.end_pos,
                        g,
                        &mut tmp_ex,
                        &mut last_ekey,
                        on_hit,
                    ) {
                        terminated = true;
                        return false;
                    }
                }
                if !on_hit(rep, sub_end, mlen, g, ex_opt) {
                    terminated = true;
                    return false;
                }
                true
            };
            exec_hwlm_leaf(
                slab,
                sub_table,
                &[],
                &buf[start_offset..],
                groups,
                ex_reborrow,
                level,
                &mut merge_cb,
            )
        } else {
            let ex_reborrow = exhausted.as_mut().map(|(l, b)| (*l, &mut **b));
            let mut merge_cb = |rep: ReportId,
                                sub_end: usize,
                                mlen: usize,
                                g: &mut u64,
                                mut ex_opt: Option<&mut [u8]>|
             -> bool {
                if sub_end < start_offset {
                    return true;
                }
                while sync_cursor < sync_hits.len() && sync_hits[sync_cursor].end_pos <= sub_end {
                    let sh = sync_hits[sync_cursor];
                    sync_cursor += 1;
                    let mut tmp_ex = if has_exhausted {
                        ex_opt.as_deref_mut().map(|s| (ex_layout, s))
                    } else {
                        None
                    };
                    if !fire_slot_hit(
                        sh.slot,
                        targets,
                        sh.end_pos,
                        g,
                        &mut tmp_ex,
                        &mut last_ekey,
                        on_hit,
                    ) {
                        terminated = true;
                        return false;
                    }
                }
                if !on_hit(rep, sub_end, mlen, g, ex_opt) {
                    terminated = true;
                    return false;
                }
                true
            };
            exec_hwlm_leaf(
                slab,
                sub_table,
                history,
                buf,
                groups,
                ex_reborrow,
                level,
                &mut merge_cb,
            )
        };

        if !sub_cont || terminated {
            return false;
        }
        while sync_cursor < sync_hits.len() {
            let sh = sync_hits[sync_cursor];
            sync_cursor += 1;
            if !fire_slot_hit(
                sh.slot,
                targets,
                sh.end_pos,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
        }
        return true;
    }

    // General multi-group path: segment `buf` at `sync_hits` positions so dynamic `*groups`
    // transitions propagate bidirectionally in exact `end_pos` order.
    let mut seg_start = if history.is_empty() { start_offset } else { 0 };
    let mut idx = 0usize;
    while idx < sync_hits.len() {
        let sync_end = sync_hits[idx].end_pos;
        if sync_end >= seg_start && (*groups & header.sub_groups) != 0 {
            let mut seg_cb =
                |rep: ReportId, ep: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                    if ep < start_offset {
                        return true;
                    }
                    on_hit(rep, ep, mlen, g, ex)
                };
            if !run_sub_segment(
                slab,
                sub_table,
                history,
                buf,
                seg_start,
                sync_end + 1,
                groups,
                exhausted,
                level,
                &mut seg_cb,
            ) {
                return false;
            }
            seg_start = sync_end + 1;
        }

        while idx < sync_hits.len() && sync_hits[idx].end_pos == sync_end {
            let sh = sync_hits[idx];
            idx += 1;
            if !fire_slot_hit(
                sh.slot,
                targets,
                sh.end_pos,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
        }

        if seg_start <= sync_end && (*groups & header.sub_groups) != 0 {
            seg_start = sync_end + 1;
        }
    }

    if seg_start < buf.len() && (*groups & header.sub_groups) != 0 {
        let mut seg_cb =
            |rep: ReportId, ep: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                if ep < start_offset {
                    return true;
                }
                on_hit(rep, ep, mlen, g, ex)
            };
        if !run_sub_segment(
            slab,
            sub_table,
            history,
            buf,
            seg_start,
            buf.len(),
            groups,
            exhausted,
            level,
            &mut seg_cb,
        ) {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{MmBitMut, ModeTag, host_platform};
    use crate::lit::fdr::{compile_fdr, exec_fdr};

    struct TestRng(u64);

    impl TestRng {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_u8(&mut self) -> u8 {
            (self.next_u64() >> 56) as u8
        }
    }

    fn available_simd_levels() -> Vec<SimdLevel> {
        let host = host_platform();
        let mut out = vec![SimdLevel::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            for cand in [
                SimdLevel::Sse42,
                SimdLevel::Avx2,
                SimdLevel::Avx512Bw,
                SimdLevel::Avx512Vbmi,
            ] {
                if cand <= host.simd_level {
                    out.push(cand);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if SimdLevel::Neon <= host.simd_level {
                out.push(SimdLevel::Neon);
            }
        }
        out
    }

    #[test]
    fn sync_mask_block_matches_is_sync_at_slice_bit_exact() {
        let levels = available_simd_levels();
        let mut rng = TestRng::new(0xD2ED_6E59_2026_0001);

        for iter in 0..1024usize {
            let mut buf = [0u8; 96];
            match iter % 8 {
                0..=2 => {
                    for b in &mut buf {
                        *b = rng.next_u8();
                    }
                }
                3 => {
                    // Full ASCII space flood: period-1 -> zero sync points
                    buf.fill(b' ');
                }
                4 => {
                    // Caseless period-2 flood ("aBaBaB..."): rank4 == 0xFFFF -> zero sync points
                    for (i, b) in buf.iter_mut().enumerate() {
                        *b = match i & 3 {
                            0 => b'a',
                            1 => b'B',
                            2 => b'A',
                            _ => b'b',
                        };
                    }
                }
                5 => {
                    // Alternating tie-heavy 4-grams
                    let pat = b"abcdEFGHabcdEFGH12341234";
                    for (i, b) in buf.iter_mut().enumerate() {
                        *b = pat[i % pat.len()];
                    }
                }
                6 => {
                    // Period-3 tie region
                    let pat = b"xYzXyZ";
                    for (i, b) in buf.iter_mut().enumerate() {
                        *b = pat[i % pat.len()];
                    }
                }
                _ => {
                    // High-bit bytes >= 0x80 to test unsigned zero-extension and epu16 min
                    for b in &mut buf {
                        *b = 0x80 | (rng.next_u8() & 0x7F);
                    }
                }
            }

            assert_eq!(sync_mask_block(&buf, 0, SimdLevel::Scalar), 0);

            for count in [1usize, 2, 7, 8, 12, 15, 16, 23, 31, 32, 33, 47, 63, 64] {
                let exact_slice = &buf[..count + SYNC_LOOKAHEAD];
                let wide_slice = &buf[..96];

                let mut expected = 0u64;
                for x in 0..count {
                    if is_sync_at_slice(exact_slice, x) {
                        expected |= 1u64 << x;
                    }
                }
                if matches!(iter % 8, 3 | 4) {
                    assert_eq!(expected, 0, "periodic flood must produce zero sync bits");
                }

                for &lvl in &levels {
                    let got_exact = sync_mask_block(exact_slice, count, lvl);
                    let got_wide = sync_mask_block(wide_slice, count, lvl);
                    assert_eq!(
                        got_exact, expected,
                        "exact slice mismatch at iter={iter} count={count} level={lvl:?}"
                    );
                    assert_eq!(
                        got_wide, expected,
                        "wide slice mismatch at iter={iter} count={count} level={lvl:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn partition_sync_literals_separates_short_and_periodic() {
        let lits = vec![
            LiteralDef {
                bytes: b"short_under_24_bytes".to_vec(), // 20B
                caseless: false,
                groups: 1,
                report_id: ReportId(0),
                ekey: u32::MAX,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"exactly_twenty_three_23".to_vec(), // 23B
                caseless: true,
                groups: 1,
                report_id: ReportId(1),
                ekey: u32::MAX,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"                        ".to_vec(), // 24B spaces (period 1)
                caseless: false,
                groups: 1,
                report_id: ReportId(2),
                ekey: u32::MAX,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"AbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAb".to_vec(), // 32B caseless period 2
                caseless: true,
                groups: 1,
                report_id: ReportId(3),
                ekey: u32::MAX,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"exactly_twenty_four_24!!".to_vec(), // 24B non-periodic
                caseless: false,
                groups: 1,
                report_id: ReportId(4),
                ekey: u32::MAX,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"/api/v2/admin/credentials/export_json".to_vec(),
                caseless: true,
                groups: 1,
                report_id: ReportId(5),
                ekey: u32::MAX,
                bucket: 0,
            },
        ];

        let (sync_ok, residual) = partition_sync_literals(lits);
        let sync_ids: Vec<u32> = sync_ok.iter().map(|l| l.report_id.0).collect();
        let res_ids: Vec<u32> = residual.iter().map(|l| l.report_id.0).collect();
        assert_eq!(sync_ids, vec![4, 5]);
        assert_eq!(res_ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn sync_block_and_streaming_exact_across_splits_and_overflow_chains() {
        let mut lits = Vec::new();
        let mut next_id = 0u32;
        let mut push_lit = |bytes: &[u8], caseless: bool| {
            let id = next_id;
            next_id += 1;
            lits.push(LiteralDef {
                bytes: bytes.to_vec(),
                caseless,
                groups: 1,
                report_id: ReportId(id),
                ekey: u32::MAX,
                bucket: 0,
            });
        };

        // 1. Force deterministic 16B key collision into `overflow_slots` by pigeonhole:
        // Each 24B literal has `"Q9z!7"` (5B) + 15 spaces + 4B suffix. Offsets `d in 5..=8`
        // read only spaces (`rank4 == 0xFFFF`), so valid anchors are restricted to `d in 0..=4`
        // inside the identical 20B prefix. With 8 distinct literals across <= 5 possible anchors,
        // at least 3 literals must chain into `overflow_slots`.
        let ov_lits: [(&[u8], bool); 8] = [
            (b"Q9z!7               SUF1", false),
            (b"Q9z!7               SUF2", false),
            (b"Q9z!7               SUF3", false),
            (b"Q9z!7               SUF4", false),
            (b"Q9z!7               SUF5", false),
            (b"q9z!7               suf6", true),
            (b"q9z!7               suf7", true),
            (b"Q9z!7               SUF8", false),
        ];
        for (b, ci) in ov_lits {
            assert_eq!(b.len(), SYNC_MIN_LEN);
            push_lit(b, ci);
        }

        // 2. Shared 16B core with distinct prefixes AND suffixes (both CS and CASELESS):
        push_lit(b"PRE_ALPHA_K7m9P2x4Z8q1W3r5_SUF_ONE", false);
        push_lit(b"PRE_BETA__K7m9P2x4Z8q1W3r5_SUF_TWO", false);
        push_lit(b"pre_gamma_k7m9p2x4z8q1w3r5_suf_thr", true);

        // 3. Duplicate canonical literal (exercises multi-target `ConfirmTarget` list):
        push_lit(b"X-Forwarded-Custom-Security-Token: secret_v1", true);
        push_lit(b"x-forwarded-custom-security-token: SECRET_V1", true);

        // 4. Case-sensitive vs ASCII punctuation (`[` = 0x5B vs `{` = 0x7B share `& 0xDF`!):
        push_lit(b" bracket_check_[0123456789]_exact ", true);
        push_lit(b"CaseSensitive_Token_AbCdEfGhIjKlMnOpQrStUv", false);

        // 5. Periodic long literals + short literals (exercising `HybridSync` `short_sub`):
        push_lit(b"================================", false); // 32B period-1
        push_lit(b"abababababababababababababababab", true); // 32B period-2
        push_lit(b"GET /", false);
        push_lit(b"cmd.exe", true);

        // 6. Scale batching (200 additional long signatures to exercise 16-way batching):
        for i in 0..200u32 {
            let s = format!("sig_rule_{i:04}_long_payload_marker_v2");
            push_lit(s.as_bytes(), (i & 1) == 0);
        }

        let plat = host_platform();
        let mut b_sync = BytecodeBuilder::new(ModeTag::Streaming, plat);
        let sync_off = compile_sync(&mut b_sync, lits.clone(), plat);
        let s_sync = b_sync.finish(sync_off.raw_offset());
        let sync_hdr = s_sync.get_pod(sync_off).unwrap();

        // Confirm overflow_slots and targets were both populated:
        assert!(
            !sync_hdr.overflow_slots.is_empty(),
            "expected shared-window 24B literals to populate overflow_slots"
        );
        assert!(
            !sync_hdr.targets.is_empty(),
            "expected duplicate canonical literals to populate targets"
        );
        assert_eq!(sync_hdr.has_short_sub, 1);

        let mut b_fdr = BytecodeBuilder::new(ModeTag::Streaming, plat);
        let fdr_off = compile_fdr(&mut b_fdr, lits);
        let s_fdr = b_fdr.finish(fdr_off.raw_offset());
        let fdr_hdr = s_fdr.get_pod(fdr_off).unwrap();

        let mut corpus = Vec::new();
        corpus.extend_from_slice(b"GET /index.html HTTP/1.1\r\n");
        corpus.extend_from_slice(&[b' '; 150]); // whitespace flood
        corpus.extend_from_slice(b"Q9z!7               SUF1");
        corpus.extend_from_slice(b"q9z!7               suf1"); // wrong case for SUF1 (CS) -> must NOT match!
        corpus.extend_from_slice(b"Q9z!7               SUF4");
        corpus.extend_from_slice(b"Q9Z!7               SUF6"); // uppercase match for suf6 (CASELESS)
        corpus.extend_from_slice(b"q9z!7               SUF7"); // mixed-case match for suf7 (CASELESS)
        corpus.extend_from_slice(b"Q9z!7               SUF8");
        corpus.extend_from_slice(b"__PRE_ALPHA_K7m9P2x4Z8q1W3r5_SUF_ONE__");
        corpus.extend_from_slice(b"__PRE_BETA__K7m9P2x4Z8q1W3r5_SUF_TWO__");
        corpus.extend_from_slice(b"__PRE_GAMMA_K7M9P2X4Z8Q1W3R5_SUF_THR__");
        corpus.extend_from_slice(b"hdr: X-FORWARDED-CUSTOM-SECURITY-TOKEN: secret_v1\r\n");
        corpus.extend_from_slice(b" bracket_check_{0123456789}_exact "); // `{` != `[` even under CASELESS!
        corpus.extend_from_slice(b" BRACKET_CHECK_[0123456789]_EXACT "); // true match
        corpus.extend_from_slice(b"casesensitive_token_abcdefghijklmnopqrstuv"); // wrong case decoy
        corpus.extend_from_slice(b"CaseSensitive_Token_AbCdEfGhIjKlMnOpQrStUv"); // exact CS match
        corpus.extend_from_slice(b"================================____");
        corpus.extend_from_slice(b"AbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAb!CMD.EXE!");
        corpus.extend_from_slice(
            b"mid=sig_rule_0042_long_payload_marker_v2&end=SIG_RULE_0198_LONG_PAYLOAD_MARKER_V2!",
        );

        // Reference hits from FDR on the full block:
        let mut expected_hits: Vec<(ReportId, usize, usize)> = Vec::new();
        {
            let mut g = 1u64;
            exec_fdr(
                &s_fdr,
                fdr_hdr,
                &[],
                &corpus,
                0,
                &mut g,
                &mut None,
                plat.simd_level,
                &mut |rep, end_pos, mlen, _, _| {
                    expected_hits.push((rep, end_pos, mlen));
                    true
                },
            );
        }
        assert!(!expected_hits.is_empty());
        let mut expected_sorted = expected_hits.clone();
        expected_sorted.sort_by_key(|x| (x.1, x.0.0));

        // 1. Block mode across all available SimdLevels:
        for lvl in available_simd_levels() {
            let mut got = Vec::new();
            let mut g = 1u64;
            let mut prev_end = 0usize;
            exec_sync(
                &s_sync,
                sync_hdr,
                &[],
                &corpus,
                0,
                &mut g,
                &mut None,
                lvl,
                &mut |rep, end_pos, mlen, _, _| {
                    assert!(
                        end_pos >= prev_end,
                        "block hits must arrive in non-decreasing end_pos order"
                    );
                    prev_end = end_pos;
                    got.push((rep, end_pos, mlen));
                    true
                },
            );
            got.sort_by_key(|x| (x.1, x.0.0));
            assert_eq!(got, expected_sorted, "Block mode mismatch at level={lvl:?}");
        }

        // 2. Streaming mode across 1B, 7B, 19B, 64B, and prime-cycling chunk sizes:
        let max_hist = sync_hdr.max_lit_len as usize;
        for &chunk_size in &[1usize, 7, 19, 24, 64] {
            for lvl in available_simd_levels() {
                let mut stream_hits = Vec::new();
                let mut history_ring = Vec::<u8>::new();
                let mut offset = 0usize;

                while offset < corpus.len() {
                    let end = (offset + chunk_size).min(corpus.len());
                    let chunk = &corpus[offset..end];
                    let mut g = 1u64;
                    let mut prev_chunk_end = 0usize;

                    exec_sync(
                        &s_sync,
                        sync_hdr,
                        &history_ring,
                        chunk,
                        0,
                        &mut g,
                        &mut None,
                        lvl,
                        &mut |rep, rel_end, mlen, _, _| {
                            assert!(
                                rel_end < chunk.len() && rel_end >= prev_chunk_end,
                                "streaming hit out of bounds or out of order"
                            );
                            prev_chunk_end = rel_end;
                            stream_hits.push((rep, offset + rel_end, mlen));
                            true
                        },
                    );

                    history_ring.extend_from_slice(chunk);
                    if history_ring.len() > max_hist {
                        let drop_n = history_ring.len() - max_hist;
                        history_ring.drain(..drop_n);
                    }
                    offset = end;
                }

                stream_hits.sort_by_key(|x| (x.1, x.0.0));
                assert_eq!(
                    stream_hits, expected_sorted,
                    "Streaming mismatch for chunk_size={chunk_size} level={lvl:?}"
                );
            }
        }
    }

    #[test]
    fn sync_singlematch_exhaustion_and_early_termination() {
        let lits = vec![
            LiteralDef {
                bytes: b"alpha_long_sync_signature_0001".to_vec(),
                caseless: false,
                groups: 1,
                report_id: ReportId(10),
                ekey: 0,
                bucket: 0,
            },
            LiteralDef {
                bytes: b"beta__long_sync_signature_0002".to_vec(),
                caseless: true,
                groups: 1,
                report_id: ReportId(20),
                ekey: 1,
                bucket: 0,
            },
        ];

        let plat = host_platform();
        let mut builder = BytecodeBuilder::new(ModeTag::Block, plat);
        let off = compile_sync(&mut builder, lits, plat);
        let slab = builder.finish(off.raw_offset());
        let hdr = slab.get_pod(off).unwrap();

        let data = b"xx_alpha_long_sync_signature_0001_yy_alpha_long_sync_signature_0001_zz_BETA__LONG_SYNC_SIGNATURE_0002_ww_beta__long_sync_signature_0002";

        let layout = MmBitLayout::new(2);
        let mut ex_storage = vec![0u8; layout.byte_len()];
        let mut hits = Vec::new();
        {
            let mut g = 1u64;
            let mut ex_opt = Some((layout, &mut ex_storage[..]));
            let cont = exec_sync(
                &slab,
                hdr,
                &[],
                data,
                0,
                &mut g,
                &mut ex_opt,
                plat.simd_level,
                &mut |rep, end_pos, _mlen, _g, ex_slice| {
                    let ekey = if rep.0 == 10 { 0 } else { 1 };
                    MmBitMut::new(layout, ex_slice.unwrap()).set(ekey);
                    hits.push((rep.0, end_pos));
                    true
                },
            );
            assert!(cont);
        }
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 10);
        assert_eq!(hits[1].0, 20);

        // Verify early termination stops immediately at the first match:
        let mut term_hits = Vec::new();
        let mut g = 1u64;
        let cont = exec_sync(
            &slab,
            hdr,
            &[],
            data,
            0,
            &mut g,
            &mut None,
            plat.simd_level,
            &mut |rep, end_pos, _, _, _| {
                term_hits.push((rep.0, end_pos));
                false
            },
        );
        assert!(!cont);
        assert_eq!(term_hits.len(), 1);
        assert_eq!(term_hits[0], hits[0]);
    }
}
