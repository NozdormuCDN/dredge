use crate::common::{AlignedSlab, BytecodeBuilder, MmBitLayout, Offset, ReportId, SimdLevel};
use crate::lit::confirm::{
    ConfirmHeader, ConfirmView, LiteralDef, canonical_lit_key, compile_confirm,
};
use bytemuck::{Pod, Zeroable};
use indexmap::IndexMap;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TeddySlimHeader {
    pub bucket_groups: [u64; 8],
    pub lo_masks: [[u8; 16]; 4],
    pub hi_masks: [[u8; 16]; 4],
    pub confirm: Offset<ConfirmHeader>,
    pub mask_len: u8,
    pub pad: [u8; 27],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TeddyFatHeader {
    pub bucket_groups: [u64; 16],
    pub lo_masks: [[u8; 32]; 4],
    pub hi_masks: [[u8; 32]; 4],
    pub confirm: Offset<ConfirmHeader>,
    pub mask_len: u8,
    pub pad: [u8; 27],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TeddyFat512Header {
    pub bucket_groups: [u64; 32],
    pub lo_masks: [[u8; 64]; 4],
    pub hi_masks: [[u8; 64]; 4],
    pub confirm: Offset<ConfirmHeader>,
    pub mask_len: u8,
    pub pad0: [u8; 27],
    pub pad1: [u8; 32],
}

#[inline]
fn bucket_cost(lo: &[u16; 4], hi: &[u16; 4], mask_len: usize) -> u64 {
    let mut cost = 1u64;
    for pos in 0..mask_len {
        let lo_c = u64::from(lo[pos].count_ones()).max(1);
        let hi_c = u64::from(hi[pos].count_ones()).max(1);
        cost = cost.saturating_mul(lo_c.saturating_mul(hi_c));
    }
    cost
}

#[inline]
fn add_byte_to_u16_nibbles(b: u8, caseless: bool, lo: &mut u16, hi: &mut u16) {
    *lo |= 1u16 << (b & 0x0F);
    *hi |= 1u16 << (b >> 4);
    if caseless && b.is_ascii_alphabetic() {
        let alt = b ^ 0x20;
        *lo |= 1u16 << (alt & 0x0F);
        *hi |= 1u16 << (alt >> 4);
    }
}

fn assign_buckets(
    raw_literals: Vec<LiteralDef>,
    bucket_count: usize,
    mask_len: usize,
) -> Vec<LiteralDef> {
    debug_assert!((1..=32).contains(&bucket_count));
    debug_assert!((1..=4).contains(&mask_len));

    let mut grouped: IndexMap<(Vec<u8>, bool), Vec<LiteralDef>> =
        IndexMap::with_capacity(raw_literals.len());
    for lit in raw_literals {
        let key = canonical_lit_key(&lit.bytes, lit.caseless);
        grouped.entry(key).or_default().push(lit);
    }

    // Group patterns sharing identical canonicalized `mask_len`-byte suffix masks so they
    // coalesce into the same Teddy bucket instead of colliding with unrelated suffixes.
    let mut clusters: IndexMap<([u8; 4], bool), Vec<Vec<LiteralDef>>> =
        IndexMap::with_capacity(grouped.len());
    for ((canon_bytes, caseless), items) in grouped {
        let mut suf = [0u8; 4];
        let n = canon_bytes.len();
        for pos in 0..mask_len {
            let b = canon_bytes[n - mask_len + pos];
            suf[pos] = if caseless { b.to_ascii_lowercase() } else { b };
        }
        clusters.entry((suf, caseless)).or_default().push(items);
    }

    let mut sorted_clusters: Vec<(([u8; 4], bool), Vec<Vec<LiteralDef>>)> =
        clusters.into_iter().collect();
    sorted_clusters.sort_by(|(a, _), (b, _)| {
        for pos in (0..mask_len).rev() {
            let ord = a.0[pos].cmp(&b.0[pos]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        a.1.cmp(&b.1)
    });

    let mut lo_bits = [[0u16; 4]; 32];
    let mut hi_bits = [[0u16; 4]; 32];
    let mut cur_costs = [0u64; 32];
    let mut counts = [0usize; 32];
    let mut out = Vec::with_capacity(sorted_clusters.len());

    for ((suf, caseless), groups) in sorted_clusters {
        let mut c_lo = [0u16; 4];
        let mut c_hi = [0u16; 4];
        for pos in 0..mask_len {
            add_byte_to_u16_nibbles(suf[pos], caseless, &mut c_lo[pos], &mut c_hi[pos]);
        }
        let cluster_len: usize = groups.iter().map(Vec::len).sum();

        let mut best_b = 0usize;
        let mut best_key = (u64::MAX, usize::MAX);
        for b in 0..bucket_count {
            let delta = if counts[b] == 0 {
                // Prefer zero-delta coalescing into an existing bucket before consuming an empty
                // bucket; otherwise place into an empty bucket with cost delta equal to cluster cost.
                bucket_cost(&c_lo, &c_hi, mask_len)
            } else {
                let mut n_lo = lo_bits[b];
                let mut n_hi = hi_bits[b];
                for pos in 0..mask_len {
                    n_lo[pos] |= c_lo[pos];
                    n_hi[pos] |= c_hi[pos];
                }
                bucket_cost(&n_lo, &n_hi, mask_len).saturating_sub(cur_costs[b])
            };
            let key = (delta, counts[b]);
            if key < best_key {
                best_key = key;
                best_b = b;
            }
        }

        for pos in 0..mask_len {
            lo_bits[best_b][pos] |= c_lo[pos];
            hi_bits[best_b][pos] |= c_hi[pos];
        }
        cur_costs[best_b] = bucket_cost(&lo_bits[best_b], &hi_bits[best_b], mask_len);
        counts[best_b] += cluster_len;

        let b_u8 = best_b as u8;
        for mut items in groups {
            for item in &mut items {
                item.bucket = b_u8;
            }
            out.extend(items);
        }
    }
    out
}

fn add_byte_to_nibbles(b: u8, caseless: bool, bit: u8, lo: &mut [u8], hi: &mut [u8]) {
    lo[(b & 0x0F) as usize] |= bit;
    hi[(b >> 4) as usize] |= bit;
    if caseless && b.is_ascii_alphabetic() {
        let alt = b ^ 0x20;
        lo[(alt & 0x0F) as usize] |= bit;
        hi[(alt >> 4) as usize] |= bit;
    }
}

pub fn compile_teddy_slim(
    builder: &mut BytecodeBuilder,
    raw_literals: Vec<LiteralDef>,
) -> Offset<TeddySlimHeader> {
    let min_len = raw_literals.iter().map(|l| l.bytes.len()).min().unwrap_or(1);
    let mask_len = min_len.min(4);
    let literals = assign_buckets(raw_literals, 8, mask_len);

    let mut bucket_groups = [0u64; 8];
    let mut lo_masks = [[0u8; 16]; 4];
    let mut hi_masks = [[0u8; 16]; 4];

    for lit in &literals {
        let b_idx = lit.bucket as usize;
        bucket_groups[b_idx] |= lit.groups;
        let bit = 1u8 << b_idx;
        let n = lit.bytes.len();
        for pos in 0..mask_len {
            let byte = lit.bytes[n - mask_len + pos];
            add_byte_to_nibbles(
                byte,
                lit.caseless,
                bit,
                &mut lo_masks[pos],
                &mut hi_masks[pos],
            );
        }
    }

    let confirm = compile_confirm(builder, &literals);
    builder.push_pod(&TeddySlimHeader {
        bucket_groups,
        lo_masks,
        hi_masks,
        confirm,
        mask_len: mask_len as u8,
        pad: [0; 27],
    })
}

pub fn compile_teddy_fat(
    builder: &mut BytecodeBuilder,
    raw_literals: Vec<LiteralDef>,
) -> Offset<TeddyFatHeader> {
    let min_len = raw_literals.iter().map(|l| l.bytes.len()).min().unwrap_or(1);
    let mask_len = min_len.min(4);
    let literals = assign_buckets(raw_literals, 16, mask_len);

    let mut bucket_groups = [0u64; 16];
    let mut lo_masks = [[0u8; 32]; 4];
    let mut hi_masks = [[0u8; 32]; 4];

    for lit in &literals {
        let b_idx = lit.bucket as usize;
        bucket_groups[b_idx] |= lit.groups;
        let lane_offset = if b_idx < 8 { 0 } else { 16 };
        let bit = 1u8 << (b_idx & 7);
        let n = lit.bytes.len();
        for pos in 0..mask_len {
            let byte = lit.bytes[n - mask_len + pos];
            add_byte_to_nibbles(
                byte,
                lit.caseless,
                bit,
                &mut lo_masks[pos][lane_offset..lane_offset + 16],
                &mut hi_masks[pos][lane_offset..lane_offset + 16],
            );
        }
    }

    let confirm = compile_confirm(builder, &literals);
    builder.push_pod(&TeddyFatHeader {
        bucket_groups,
        lo_masks,
        hi_masks,
        confirm,
        mask_len: mask_len as u8,
        pad: [0; 27],
    })
}

pub fn compile_teddy_fat512(
    builder: &mut BytecodeBuilder,
    raw_literals: Vec<LiteralDef>,
) -> Offset<TeddyFat512Header> {
    let min_len = raw_literals.iter().map(|l| l.bytes.len()).min().unwrap_or(1);
    let mask_len = min_len.min(4);
    let literals = assign_buckets(raw_literals, 32, mask_len);

    let mut bucket_groups = [0u64; 32];
    let mut lo_masks = [[0u8; 64]; 4];
    let mut hi_masks = [[0u8; 64]; 4];

    for lit in &literals {
        let b_idx = lit.bucket as usize;
        bucket_groups[b_idx] |= lit.groups;
        let lane_offset = (b_idx >> 3) * 16;
        let bit = 1u8 << (b_idx & 7);
        let n = lit.bytes.len();
        for pos in 0..mask_len {
            let byte = lit.bytes[n - mask_len + pos];
            add_byte_to_nibbles(
                byte,
                lit.caseless,
                bit,
                &mut lo_masks[pos][lane_offset..lane_offset + 16],
                &mut hi_masks[pos][lane_offset..lane_offset + 16],
            );
        }
    }

    let confirm = compile_confirm(builder, &literals);
    builder.push_pod(&TeddyFat512Header {
        bucket_groups,
        lo_masks,
        hi_masks,
        confirm,
        mask_len: mask_len as u8,
        pad0: [0; 27],
        pad1: [0; 32],
    })
}

#[inline]
fn compute_active_bucket_mask_8(bucket_groups: &[u64; 8], groups: u64) -> u8 {
    let mut mask = 0u8;
    for (i, &bg) in bucket_groups.iter().enumerate() {
        if (bg & groups) != 0 {
            mask |= 1u8 << i;
        }
    }
    mask
}

#[inline]
fn compute_active_bucket_mask_16(bucket_groups: &[u64; 16], groups: u64) -> u16 {
    let mut mask = 0u16;
    for (i, &bg) in bucket_groups.iter().enumerate() {
        if (bg & groups) != 0 {
            mask |= 1u16 << i;
        }
    }
    mask
}

#[inline]
fn compute_active_bucket_mask_32(bucket_groups: &[u64; 32], groups: u64) -> u32 {
    let mut mask = 0u32;
    for (i, &bg) in bucket_groups.iter().enumerate() {
        if (bg & groups) != 0 {
            mask |= 1u32 << i;
        }
    }
    mask
}

pub fn exec_teddy_slim<F>(
    slab: &AlignedSlab,
    header: &TeddySlimHeader,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
    if active_bmask == 0 || buf.is_empty() {
        return true;
    }
    let confirm_hdr = slab.get_pod(header.confirm).unwrap();
    let cview = ConfirmView::new(slab, confirm_hdr);
    let mlen = header.mask_len as usize;
    let mut last_ekey = u32::MAX;

    let prefix_end = (mlen - 1).min(buf.len());
    if !history.is_empty() {
        for end_pos in 0..prefix_end {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history,
                buf,
                end_pos,
                active_bmask as u64,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
                if active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    if buf.len() < mlen {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && buf.len() >= 64 + mlen - 1 {
            return unsafe {
                exec_slim_avx512(
                    header,
                    &cview,
                    history,
                    buf,
                    &mut active_bmask,
                    groups,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                )
            };
        }
        if level >= SimdLevel::Avx2 && buf.len() >= 32 + mlen - 1 {
            return unsafe {
                exec_slim_avx2(
                    header,
                    &cview,
                    history,
                    buf,
                    &mut active_bmask,
                    groups,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                )
            };
        }
        if level >= SimdLevel::Sse42 && buf.len() >= 16 + mlen - 1 {
            return unsafe {
                exec_slim_sse42(
                    header,
                    &cview,
                    history,
                    buf,
                    &mut active_bmask,
                    groups,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                )
            };
        }
    }
    exec_slim_scalar(
        header,
        &cview,
        history,
        buf,
        mlen - 1,
        &mut active_bmask,
        groups,
        exhausted,
        &mut last_ekey,
        on_hit,
    )
}

fn exec_slim_scalar<F>(
    header: &TeddySlimHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    start_end_pos: usize,
    active_bmask: &mut u8,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mlen = header.mask_len as usize;
    for end_pos in start_end_pos..buf.len() {
        let mut m = *active_bmask;
        for pos in 0..mlen {
            let b = buf[end_pos + 1 - mlen + pos];
            m &=
                header.lo_masks[pos][(b & 0x0F) as usize] & header.hi_masks[pos][(b >> 4) as usize];
        }
        if m != 0 {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history, buf, end_pos, m as u64, groups, exhausted, last_ekey, on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                *active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
                if *active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn exec_slim_sse42<F>(
    header: &TeddySlimHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    active_bmask: &mut u8,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;
    let mlen = header.mask_len as usize;
    let low_nib = _mm_set1_epi8(0x0F);
    let zero = _mm_setzero_si128();
    let mut v_active = _mm_set1_epi8(*active_bmask as i8);
    let load128 = |arr: &[u8; 16]| unsafe { _mm_loadu_si128(arr.as_ptr() as *const __m128i) };

    let lo0 = load128(&header.lo_masks[mlen - 1]);
    let hi0 = load128(&header.hi_masks[mlen - 1]);
    let lo1 = if mlen >= 2 {
        load128(&header.lo_masks[mlen - 2])
    } else {
        zero
    };
    let hi1 = if mlen >= 2 {
        load128(&header.hi_masks[mlen - 2])
    } else {
        zero
    };
    let lo2 = if mlen >= 3 {
        load128(&header.lo_masks[mlen - 3])
    } else {
        zero
    };
    let hi2 = if mlen >= 3 {
        load128(&header.hi_masks[mlen - 3])
    } else {
        zero
    };
    let lo3 = if mlen >= 4 {
        load128(&header.lo_masks[0])
    } else {
        zero
    };
    let hi3 = if mlen >= 4 {
        load128(&header.hi_masks[0])
    } else {
        zero
    };

    let ptr = buf.as_ptr();
    let mut i = mlen - 1;
    let mut lanes = [0u8; 16];

    'vec_loop: while i + 16 <= buf.len() {
        let c0 = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let mut res = _mm_and_si128(
            v_active,
            _mm_and_si128(
                _mm_shuffle_epi8(lo0, _mm_and_si128(c0, low_nib)),
                _mm_shuffle_epi8(hi0, _mm_and_si128(_mm_srli_epi16(c0, 4), low_nib)),
            ),
        );
        if mlen >= 2 {
            let c1 = unsafe { _mm_loadu_si128(ptr.add(i - 1) as *const __m128i) };
            res = _mm_and_si128(
                res,
                _mm_and_si128(
                    _mm_shuffle_epi8(lo1, _mm_and_si128(c1, low_nib)),
                    _mm_shuffle_epi8(hi1, _mm_and_si128(_mm_srli_epi16(c1, 4), low_nib)),
                ),
            );
        }
        if mlen >= 3 {
            let c2 = unsafe { _mm_loadu_si128(ptr.add(i - 2) as *const __m128i) };
            res = _mm_and_si128(
                res,
                _mm_and_si128(
                    _mm_shuffle_epi8(lo2, _mm_and_si128(c2, low_nib)),
                    _mm_shuffle_epi8(hi2, _mm_and_si128(_mm_srli_epi16(c2, 4), low_nib)),
                ),
            );
        }
        if mlen >= 4 {
            let c3 = unsafe { _mm_loadu_si128(ptr.add(i - 3) as *const __m128i) };
            res = _mm_and_si128(
                res,
                _mm_and_si128(
                    _mm_shuffle_epi8(lo3, _mm_and_si128(c3, low_nib)),
                    _mm_shuffle_epi8(hi3, _mm_and_si128(_mm_srli_epi16(c3, 4), low_nib)),
                ),
            );
        }

        let mut mask = (!_mm_movemask_epi8(_mm_cmpeq_epi8(res, zero)) as u32) & 0xFFFF;
        if mask != 0 {
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, res) };
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let prev_g = *groups;
                if !cview.verify_at_end(
                    history,
                    buf,
                    i + bit,
                    lanes[bit] as u64,
                    groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if *groups != prev_g {
                    *active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
                    if *active_bmask == 0 {
                        return true;
                    }
                    v_active = _mm_set1_epi8(*active_bmask as i8);
                    i = i + bit + 1;
                    continue 'vec_loop;
                }
            }
        }
        i += 16;
    }

    exec_slim_scalar(
        header,
        cview,
        history,
        buf,
        i,
        active_bmask,
        groups,
        exhausted,
        last_ekey,
        on_hit,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exec_slim_avx2<F>(
    header: &TeddySlimHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    active_bmask: &mut u8,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;
    let mlen = header.mask_len as usize;
    let low_nib = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut v_active = _mm256_set1_epi8(*active_bmask as i8);
    let load_dup = |arr: &[u8; 16]| unsafe {
        _mm256_broadcastsi128_si256(_mm_loadu_si128(arr.as_ptr() as *const __m128i))
    };

    let lo0 = load_dup(&header.lo_masks[mlen - 1]);
    let hi0 = load_dup(&header.hi_masks[mlen - 1]);
    let lo1 = if mlen >= 2 {
        load_dup(&header.lo_masks[mlen - 2])
    } else {
        zero
    };
    let hi1 = if mlen >= 2 {
        load_dup(&header.hi_masks[mlen - 2])
    } else {
        zero
    };
    let lo2 = if mlen >= 3 {
        load_dup(&header.lo_masks[mlen - 3])
    } else {
        zero
    };
    let hi2 = if mlen >= 3 {
        load_dup(&header.hi_masks[mlen - 3])
    } else {
        zero
    };
    let lo3 = if mlen >= 4 {
        load_dup(&header.lo_masks[0])
    } else {
        zero
    };
    let hi3 = if mlen >= 4 {
        load_dup(&header.hi_masks[0])
    } else {
        zero
    };

    let ptr = buf.as_ptr();
    let mut i = mlen - 1;
    let mut lanes = [0u8; 32];

    'vec_loop: while i + 32 <= buf.len() {
        let c0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mut res = _mm256_and_si256(
            v_active,
            _mm256_and_si256(
                _mm256_shuffle_epi8(lo0, _mm256_and_si256(c0, low_nib)),
                _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(c0, 4), low_nib)),
            ),
        );
        if mlen >= 2 {
            let c1 = unsafe { _mm256_loadu_si256(ptr.add(i - 1) as *const __m256i) };
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo1, _mm256_and_si256(c1, low_nib)),
                    _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), low_nib)),
                ),
            );
        }
        if mlen >= 3 {
            let c2 = unsafe { _mm256_loadu_si256(ptr.add(i - 2) as *const __m256i) };
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo2, _mm256_and_si256(c2, low_nib)),
                    _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(c2, 4), low_nib)),
                ),
            );
        }
        if mlen >= 4 {
            let c3 = unsafe { _mm256_loadu_si256(ptr.add(i - 3) as *const __m256i) };
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo3, _mm256_and_si256(c3, low_nib)),
                    _mm256_shuffle_epi8(hi3, _mm256_and_si256(_mm256_srli_epi16(c3, 4), low_nib)),
                ),
            );
        }

        let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)) as u32);
        if mask != 0 {
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, res) };
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let prev_g = *groups;
                if !cview.verify_at_end(
                    history,
                    buf,
                    i + bit,
                    lanes[bit] as u64,
                    groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if *groups != prev_g {
                    *active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
                    if *active_bmask == 0 {
                        return true;
                    }
                    v_active = _mm256_set1_epi8(*active_bmask as i8);
                    i = i + bit + 1;
                    continue 'vec_loop;
                }
            }
        }
        i += 32;
    }

    exec_slim_scalar(
        header,
        cview,
        history,
        buf,
        i,
        active_bmask,
        groups,
        exhausted,
        last_ekey,
        on_hit,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn exec_slim_avx512<F>(
    header: &TeddySlimHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    active_bmask: &mut u8,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;
    let mlen = header.mask_len as usize;
    let low_nib = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let mut v_active = _mm512_set1_epi8(*active_bmask as i8);
    let load_dup = |arr: &[u8; 16]| unsafe {
        _mm512_broadcast_i32x4(_mm_loadu_si128(arr.as_ptr() as *const __m128i))
    };

    let lo0 = load_dup(&header.lo_masks[mlen - 1]);
    let hi0 = load_dup(&header.hi_masks[mlen - 1]);
    let lo1 = if mlen >= 2 {
        load_dup(&header.lo_masks[mlen - 2])
    } else {
        zero
    };
    let hi1 = if mlen >= 2 {
        load_dup(&header.hi_masks[mlen - 2])
    } else {
        zero
    };
    let lo2 = if mlen >= 3 {
        load_dup(&header.lo_masks[mlen - 3])
    } else {
        zero
    };
    let hi2 = if mlen >= 3 {
        load_dup(&header.hi_masks[mlen - 3])
    } else {
        zero
    };
    let lo3 = if mlen >= 4 {
        load_dup(&header.lo_masks[0])
    } else {
        zero
    };
    let hi3 = if mlen >= 4 {
        load_dup(&header.hi_masks[0])
    } else {
        zero
    };

    let ptr = buf.as_ptr();
    let mut i = mlen - 1;
    let mut lanes = [0u8; 64];

    'vec_loop: while i + 64 <= buf.len() {
        let c0 = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let mut res = _mm512_and_si512(
            v_active,
            _mm512_and_si512(
                _mm512_shuffle_epi8(lo0, _mm512_and_si512(c0, low_nib)),
                _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(c0, 4), low_nib)),
            ),
        );
        if mlen >= 2 {
            let c1 = unsafe { _mm512_loadu_si512(ptr.add(i - 1) as *const __m512i) };
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo1, _mm512_and_si512(c1, low_nib)),
                    _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(c1, 4), low_nib)),
                ),
            );
        }
        if mlen >= 3 {
            let c2 = unsafe { _mm512_loadu_si512(ptr.add(i - 2) as *const __m512i) };
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo2, _mm512_and_si512(c2, low_nib)),
                    _mm512_shuffle_epi8(hi2, _mm512_and_si512(_mm512_srli_epi16(c2, 4), low_nib)),
                ),
            );
        }
        if mlen >= 4 {
            let c3 = unsafe { _mm512_loadu_si512(ptr.add(i - 3) as *const __m512i) };
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo3, _mm512_and_si512(c3, low_nib)),
                    _mm512_shuffle_epi8(hi3, _mm512_and_si512(_mm512_srli_epi16(c3, 4), low_nib)),
                ),
            );
        }

        let mut mask = _mm512_test_epi8_mask(res, res);
        if mask != 0 {
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, res) };
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let prev_g = *groups;
                if !cview.verify_at_end(
                    history,
                    buf,
                    i + bit,
                    lanes[bit] as u64,
                    groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if *groups != prev_g {
                    *active_bmask = compute_active_bucket_mask_8(&header.bucket_groups, *groups);
                    if *active_bmask == 0 {
                        return true;
                    }
                    v_active = _mm512_set1_epi8(*active_bmask as i8);
                    i = i + bit + 1;
                    continue 'vec_loop;
                }
            }
        }
        i += 64;
    }

    exec_slim_scalar(
        header,
        cview,
        history,
        buf,
        i,
        active_bmask,
        groups,
        exhausted,
        last_ekey,
        on_hit,
    )
}

pub fn exec_teddy_fat<F>(
    slab: &AlignedSlab,
    header: &TeddyFatHeader,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut active_bmask = compute_active_bucket_mask_16(&header.bucket_groups, *groups);
    if active_bmask == 0 || buf.is_empty() {
        return true;
    }
    let confirm_hdr = slab.get_pod(header.confirm).unwrap();
    let cview = ConfirmView::new(slab, confirm_hdr);
    let mlen = header.mask_len as usize;
    let mut last_ekey = u32::MAX;

    let prefix_end = (mlen - 1).min(buf.len());
    if !history.is_empty() {
        for end_pos in 0..prefix_end {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history,
                buf,
                end_pos,
                active_bmask as u64,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                active_bmask = compute_active_bucket_mask_16(&header.bucket_groups, *groups);
                if active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    if buf.len() < mlen {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx2 && buf.len() >= 16 + mlen - 1 {
            return unsafe {
                exec_fat_avx2(
                    header,
                    &cview,
                    history,
                    buf,
                    &mut active_bmask,
                    groups,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                )
            };
        }
    }
    exec_fat_scalar(
        header,
        &cview,
        history,
        buf,
        mlen - 1,
        &mut active_bmask,
        groups,
        exhausted,
        &mut last_ekey,
        on_hit,
    )
}

fn exec_fat_scalar<F>(
    header: &TeddyFatHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    start_end_pos: usize,
    active_bmask: &mut u16,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mlen = header.mask_len as usize;
    for end_pos in start_end_pos..buf.len() {
        let mut m_lo = (*active_bmask & 0xFF) as u8;
        let mut m_hi = (*active_bmask >> 8) as u8;
        for pos in 0..mlen {
            let b = buf[end_pos + 1 - mlen + pos];
            let ln = (b & 0x0F) as usize;
            let hn = (b >> 4) as usize;
            m_lo &= header.lo_masks[pos][ln] & header.hi_masks[pos][hn];
            m_hi &= header.lo_masks[pos][16 + ln] & header.hi_masks[pos][16 + hn];
        }
        let m16 = (m_lo as u16) | ((m_hi as u16) << 8);
        if m16 != 0 {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history, buf, end_pos, m16 as u64, groups, exhausted, last_ekey, on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                *active_bmask = compute_active_bucket_mask_16(&header.bucket_groups, *groups);
                if *active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exec_fat_avx2<F>(
    header: &TeddyFatHeader,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    active_bmask: &mut u16,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;
    let mlen = header.mask_len as usize;
    let low_nib = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let make_active = |bm: u16| -> __m256i {
        let mut act = [0u8; 32];
        act[..16].fill((bm & 0xFF) as u8);
        act[16..].fill((bm >> 8) as u8);
        unsafe { _mm256_loadu_si256(act.as_ptr() as *const __m256i) }
    };
    let mut v_active = make_active(*active_bmask);

    let load256 = |arr: &[u8; 32]| unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) };
    let lo0 = load256(&header.lo_masks[mlen - 1]);
    let hi0 = load256(&header.hi_masks[mlen - 1]);
    let lo1 = if mlen >= 2 {
        load256(&header.lo_masks[mlen - 2])
    } else {
        zero
    };
    let hi1 = if mlen >= 2 {
        load256(&header.hi_masks[mlen - 2])
    } else {
        zero
    };
    let lo2 = if mlen >= 3 {
        load256(&header.lo_masks[mlen - 3])
    } else {
        zero
    };
    let hi2 = if mlen >= 3 {
        load256(&header.hi_masks[mlen - 3])
    } else {
        zero
    };
    let lo3 = if mlen >= 4 {
        load256(&header.lo_masks[0])
    } else {
        zero
    };
    let hi3 = if mlen >= 4 {
        load256(&header.hi_masks[0])
    } else {
        zero
    };

    let ptr = buf.as_ptr();
    let mut i = mlen - 1;
    let mut lanes = [0u8; 32];

    'vec_loop: while i + 16 <= buf.len() {
        let c0 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) });
        let mut res = _mm256_and_si256(
            v_active,
            _mm256_and_si256(
                _mm256_shuffle_epi8(lo0, _mm256_and_si256(c0, low_nib)),
                _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(c0, 4), low_nib)),
            ),
        );
        if mlen >= 2 {
            let c1 = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(ptr.add(i - 1) as *const __m128i)
            });
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo1, _mm256_and_si256(c1, low_nib)),
                    _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), low_nib)),
                ),
            );
        }
        if mlen >= 3 {
            let c2 = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(ptr.add(i - 2) as *const __m128i)
            });
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo2, _mm256_and_si256(c2, low_nib)),
                    _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(c2, 4), low_nib)),
                ),
            );
        }
        if mlen >= 4 {
            let c3 = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(ptr.add(i - 3) as *const __m128i)
            });
            res = _mm256_and_si256(
                res,
                _mm256_and_si256(
                    _mm256_shuffle_epi8(lo3, _mm256_and_si256(c3, low_nib)),
                    _mm256_shuffle_epi8(hi3, _mm256_and_si256(_mm256_srli_epi16(c3, 4), low_nib)),
                ),
            );
        }

        let raw_mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)) as u32);
        let mut pos_mask = (raw_mask | (raw_mask >> 16)) & 0xFFFF;
        if pos_mask != 0 {
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, res) };
            while pos_mask != 0 {
                let bit = pos_mask.trailing_zeros() as usize;
                pos_mask &= pos_mask - 1;
                let bmask = (lanes[bit] as u64) | ((lanes[16 + bit] as u64) << 8);
                let prev_g = *groups;
                if !cview.verify_at_end(
                    history,
                    buf,
                    i + bit,
                    bmask,
                    groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if *groups != prev_g {
                    *active_bmask = compute_active_bucket_mask_16(&header.bucket_groups, *groups);
                    if *active_bmask == 0 {
                        return true;
                    }
                    v_active = make_active(*active_bmask);
                    i = i + bit + 1;
                    continue 'vec_loop;
                }
            }
        }
        i += 16;
    }

    exec_fat_scalar(
        header,
        cview,
        history,
        buf,
        i,
        active_bmask,
        groups,
        exhausted,
        last_ekey,
        on_hit,
    )
}

pub fn exec_teddy_fat512<F>(
    slab: &AlignedSlab,
    header: &TeddyFat512Header,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut active_bmask = compute_active_bucket_mask_32(&header.bucket_groups, *groups);
    if active_bmask == 0 || buf.is_empty() {
        return true;
    }
    let confirm_hdr = slab.get_pod(header.confirm).unwrap();
    let cview = ConfirmView::new(slab, confirm_hdr);
    let mlen = header.mask_len as usize;
    let mut last_ekey = u32::MAX;

    let prefix_end = (mlen - 1).min(buf.len());
    if !history.is_empty() {
        for end_pos in 0..prefix_end {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history,
                buf,
                end_pos,
                active_bmask as u64,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                active_bmask = compute_active_bucket_mask_32(&header.bucket_groups, *groups);
                if active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    if buf.len() < mlen {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Bw && buf.len() >= 16 + mlen - 1 {
            return unsafe {
                exec_fat512_avx512(
                    header,
                    &cview,
                    history,
                    buf,
                    &mut active_bmask,
                    groups,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                )
            };
        }
    }
    exec_fat512_scalar(
        header,
        &cview,
        history,
        buf,
        mlen - 1,
        &mut active_bmask,
        groups,
        exhausted,
        &mut last_ekey,
        on_hit,
    )
}

fn exec_fat512_scalar<F>(
    header: &TeddyFat512Header,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    start_end_pos: usize,
    active_bmask: &mut u32,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mlen = header.mask_len as usize;
    for end_pos in start_end_pos..buf.len() {
        let mut m0 = (*active_bmask & 0xFF) as u8;
        let mut m1 = ((*active_bmask >> 8) & 0xFF) as u8;
        let mut m2 = ((*active_bmask >> 16) & 0xFF) as u8;
        let mut m3 = ((*active_bmask >> 24) & 0xFF) as u8;
        for pos in 0..mlen {
            let b = buf[end_pos + 1 - mlen + pos];
            let ln = (b & 0x0F) as usize;
            let hn = (b >> 4) as usize;
            m0 &= header.lo_masks[pos][ln] & header.hi_masks[pos][hn];
            m1 &= header.lo_masks[pos][16 + ln] & header.hi_masks[pos][16 + hn];
            m2 &= header.lo_masks[pos][32 + ln] & header.hi_masks[pos][32 + hn];
            m3 &= header.lo_masks[pos][48 + ln] & header.hi_masks[pos][48 + hn];
        }
        let m32 = (m0 as u32) | ((m1 as u32) << 8) | ((m2 as u32) << 16) | ((m3 as u32) << 24);
        if m32 != 0 {
            let prev_g = *groups;
            if !cview.verify_at_end(
                history, buf, end_pos, m32 as u64, groups, exhausted, last_ekey, on_hit,
            ) {
                return false;
            }
            if *groups != prev_g {
                *active_bmask = compute_active_bucket_mask_32(&header.bucket_groups, *groups);
                if *active_bmask == 0 {
                    return true;
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn exec_fat512_avx512<F>(
    header: &TeddyFat512Header,
    cview: &ConfirmView<'_>,
    history: &[u8],
    buf: &[u8],
    active_bmask: &mut u32,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;
    let mlen = header.mask_len as usize;
    let low_nib = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let make_active = |bm: u32| -> __m512i {
        let mut act = [0u8; 64];
        act[0..16].fill((bm & 0xFF) as u8);
        act[16..32].fill(((bm >> 8) & 0xFF) as u8);
        act[32..48].fill(((bm >> 16) & 0xFF) as u8);
        act[48..64].fill(((bm >> 24) & 0xFF) as u8);
        unsafe { _mm512_loadu_si512(act.as_ptr() as *const __m512i) }
    };
    let mut v_active = make_active(*active_bmask);

    let load512 = |arr: &[u8; 64]| unsafe { _mm512_loadu_si512(arr.as_ptr() as *const __m512i) };
    let lo0 = load512(&header.lo_masks[mlen - 1]);
    let hi0 = load512(&header.hi_masks[mlen - 1]);
    let lo1 = if mlen >= 2 {
        load512(&header.lo_masks[mlen - 2])
    } else {
        zero
    };
    let hi1 = if mlen >= 2 {
        load512(&header.hi_masks[mlen - 2])
    } else {
        zero
    };
    let lo2 = if mlen >= 3 {
        load512(&header.lo_masks[mlen - 3])
    } else {
        zero
    };
    let hi2 = if mlen >= 3 {
        load512(&header.hi_masks[mlen - 3])
    } else {
        zero
    };
    let lo3 = if mlen >= 4 {
        load512(&header.lo_masks[0])
    } else {
        zero
    };
    let hi3 = if mlen >= 4 {
        load512(&header.hi_masks[0])
    } else {
        zero
    };

    let ptr = buf.as_ptr();
    let mut i = mlen - 1;
    let mut lanes = [0u8; 64];

    'vec_loop: while i + 16 <= buf.len() {
        let c0 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) });
        let mut res = _mm512_and_si512(
            v_active,
            _mm512_and_si512(
                _mm512_shuffle_epi8(lo0, _mm512_and_si512(c0, low_nib)),
                _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(c0, 4), low_nib)),
            ),
        );
        if mlen >= 2 {
            let c1 = _mm512_broadcast_i32x4(unsafe {
                _mm_loadu_si128(ptr.add(i - 1) as *const __m128i)
            });
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo1, _mm512_and_si512(c1, low_nib)),
                    _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(c1, 4), low_nib)),
                ),
            );
        }
        if mlen >= 3 {
            let c2 = _mm512_broadcast_i32x4(unsafe {
                _mm_loadu_si128(ptr.add(i - 2) as *const __m128i)
            });
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo2, _mm512_and_si512(c2, low_nib)),
                    _mm512_shuffle_epi8(hi2, _mm512_and_si512(_mm512_srli_epi16(c2, 4), low_nib)),
                ),
            );
        }
        if mlen >= 4 {
            let c3 = _mm512_broadcast_i32x4(unsafe {
                _mm_loadu_si128(ptr.add(i - 3) as *const __m128i)
            });
            res = _mm512_and_si512(
                res,
                _mm512_and_si512(
                    _mm512_shuffle_epi8(lo3, _mm512_and_si512(c3, low_nib)),
                    _mm512_shuffle_epi8(hi3, _mm512_and_si512(_mm512_srli_epi16(c3, 4), low_nib)),
                ),
            );
        }

        let raw_mask = _mm512_test_epi8_mask(res, res);
        let mut pos_mask =
            ((raw_mask | (raw_mask >> 16) | (raw_mask >> 32) | (raw_mask >> 48)) as u32) & 0xFFFF;
        if pos_mask != 0 {
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, res) };
            while pos_mask != 0 {
                let bit = pos_mask.trailing_zeros() as usize;
                pos_mask &= pos_mask - 1;
                let bmask = (lanes[bit] as u64)
                    | ((lanes[16 + bit] as u64) << 8)
                    | ((lanes[32 + bit] as u64) << 16)
                    | ((lanes[48 + bit] as u64) << 24);
                let prev_g = *groups;
                if !cview.verify_at_end(
                    history,
                    buf,
                    i + bit,
                    bmask,
                    groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if *groups != prev_g {
                    *active_bmask = compute_active_bucket_mask_32(&header.bucket_groups, *groups);
                    if *active_bmask == 0 {
                        return true;
                    }
                    v_active = make_active(*active_bmask);
                    i = i + bit + 1;
                    continue 'vec_loop;
                }
            }
        }
        i += 16;
    }

    exec_fat512_scalar(
        header,
        cview,
        history,
        buf,
        i,
        active_bmask,
        groups,
        exhausted,
        last_ekey,
        on_hit,
    )
}
