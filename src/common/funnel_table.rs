//! Cache-line-aligned SIMD Funnel Hashing table and flat zero-allocation state arena.
//!
//! The open-addressing layout and probing strategy follow the non-reordering funnel
//! hashing construction of Farach-Colton, Krapivin & Kuszmaul (2025),
//! *"Optimal Bounds for Open Addressing Without Reordering"* (Section 2).

use crate::common::report::ReportId;

const BUCKET_WIDTH: usize = 8;
const MUL_HASH_CONST: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const SPECIAL_SEED_1: u64 = splitmix64(0x50EC_1A10_0000_0001);
const SPECIAL_SEED_2: u64 = splitmix64(0x50EC_1A10_0000_0002);

/// A 64-byte cache-line-aligned 8-slot micro-bucket ($\beta = 8$,
/// Farach-Colton, Krapivin & Kuszmaul 2025, Section 2).
///
/// - `tags[i] == 0` denotes an empty lane.
/// - `tags[i] != 0` stores `(hash as u32) | 1`, a 31-bit fingerprint with
///   false-positive probability $2^{-31} < 5 \times 10^{-10}$.
/// - `values[i]` stores the associated 32-bit state identifier or slot index.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FunnelBucket {
    pub tags: [u32; 8],
    pub values: [u32; 8],
}

const _: () = assert!(
    core::mem::size_of::<FunnelBucket>() == 64 && core::mem::align_of::<FunnelBucket>() == 64
);

impl FunnelBucket {
    pub const EMPTY: Self = Self {
        tags: [0; BUCKET_WIDTH],
        values: [0; BUCKET_WIDTH],
    };
}

/// Returns an 8-bit lane mask where bit `i` is `1` iff `bucket.tags[i] == tag32`.
#[inline]
pub fn match_tag_mask(bucket: &FunnelBucket, tag32: u32) -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { match_tag_mask_avx2(bucket, tag32) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { match_tag_mask_avx2(bucket, tag32) }
        } else if std::arch::is_x86_feature_detected!("sse2") {
            unsafe { match_tag_mask_sse2(bucket, tag32) }
        } else {
            match_tag_mask_scalar(bucket, tag32)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { match_tag_mask_neon(bucket, tag32) }
        } else {
            match_tag_mask_scalar(bucket, tag32)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        match_tag_mask_scalar(bucket, tag32)
    }
}

/// Returns an 8-bit lane mask where bit `i` is `1` iff `bucket.tags[i] == 0`.
#[inline]
pub fn empty_slot_mask(bucket: &FunnelBucket) -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { empty_slot_mask_avx2(bucket) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { empty_slot_mask_avx2(bucket) }
        } else if std::arch::is_x86_feature_detected!("sse2") {
            unsafe { empty_slot_mask_sse2(bucket) }
        } else {
            empty_slot_mask_scalar(bucket)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { empty_slot_mask_neon(bucket) }
        } else {
            empty_slot_mask_scalar(bucket)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        empty_slot_mask_scalar(bucket)
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
fn match_tag_mask_scalar(bucket: &FunnelBucket, tag32: u32) -> u8 {
    let mut mask = 0u8;
    let mut i = 0usize;
    while i < BUCKET_WIDTH {
        if bucket.tags[i] == tag32 {
            mask |= 1u8 << i;
        }
        i += 1;
    }
    mask
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
fn empty_slot_mask_scalar(bucket: &FunnelBucket) -> u8 {
    match_tag_mask_scalar(bucket, 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_tag_mask_avx2(bucket: &FunnelBucket, tag32: u32) -> u8 {
    use core::arch::x86_64::*;
    let tags = unsafe { _mm256_load_si256(bucket.tags.as_ptr() as *const __m256i) };
    let needle = _mm256_set1_epi32(tag32 as i32);
    let cmp = _mm256_cmpeq_epi32(tags, needle);
    _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn empty_slot_mask_avx2(bucket: &FunnelBucket) -> u8 {
    use core::arch::x86_64::*;
    let tags = unsafe { _mm256_load_si256(bucket.tags.as_ptr() as *const __m256i) };
    let zero = _mm256_setzero_si256();
    let cmp = _mm256_cmpeq_epi32(tags, zero);
    _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u8
}

#[cfg(all(target_arch = "x86_64", any(test, not(target_feature = "avx2"))))]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn match_tag_mask_sse2(bucket: &FunnelBucket, tag32: u32) -> u8 {
    use core::arch::x86_64::*;
    let ptr = bucket.tags.as_ptr() as *const __m128i;
    let lo = unsafe { _mm_load_si128(ptr) };
    let hi = unsafe { _mm_load_si128(ptr.add(1)) };
    let needle = _mm_set1_epi32(tag32 as i32);
    let cmp_lo = _mm_cmpeq_epi32(lo, needle);
    let cmp_hi = _mm_cmpeq_epi32(hi, needle);
    let mask_lo = _mm_movemask_ps(_mm_castsi128_ps(cmp_lo)) as u8;
    let mask_hi = _mm_movemask_ps(_mm_castsi128_ps(cmp_hi)) as u8;
    mask_lo | (mask_hi << 4)
}

#[cfg(all(target_arch = "x86_64", any(test, not(target_feature = "avx2"))))]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn empty_slot_mask_sse2(bucket: &FunnelBucket) -> u8 {
    use core::arch::x86_64::*;
    let ptr = bucket.tags.as_ptr() as *const __m128i;
    let lo = unsafe { _mm_load_si128(ptr) };
    let hi = unsafe { _mm_load_si128(ptr.add(1)) };
    let zero = _mm_setzero_si128();
    let cmp_lo = _mm_cmpeq_epi32(lo, zero);
    let cmp_hi = _mm_cmpeq_epi32(hi, zero);
    let mask_lo = _mm_movemask_ps(_mm_castsi128_ps(cmp_lo)) as u8;
    let mask_hi = _mm_movemask_ps(_mm_castsi128_ps(cmp_hi)) as u8;
    mask_lo | (mask_hi << 4)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn match_tag_mask_neon(bucket: &FunnelBucket, tag32: u32) -> u8 {
    use core::arch::aarch64::*;
    const WEIGHTS_LO: [u32; 4] = [1, 2, 4, 8];
    let ptr = bucket.tags.as_ptr();
    let lo = unsafe { vld1q_u32(ptr) };
    let hi = unsafe { vld1q_u32(ptr.add(4)) };
    let needle = vdupq_n_u32(tag32);
    let cmp_lo = vceqq_u32(lo, needle);
    let cmp_hi = vceqq_u32(hi, needle);
    let w_lo = unsafe { vld1q_u32(WEIGHTS_LO.as_ptr()) };
    let w_hi = vshlq_n_u32::<4>(w_lo);
    let combined = vorrq_u32(vandq_u32(cmp_lo, w_lo), vandq_u32(cmp_hi, w_hi));
    vaddvq_u32(combined) as u8
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn empty_slot_mask_neon(bucket: &FunnelBucket) -> u8 {
    use core::arch::aarch64::*;
    const WEIGHTS_LO: [u32; 4] = [1, 2, 4, 8];
    let ptr = bucket.tags.as_ptr();
    let lo = unsafe { vld1q_u32(ptr) };
    let hi = unsafe { vld1q_u32(ptr.add(4)) };
    let cmp_lo = vceqzq_u32(lo);
    let cmp_hi = vceqzq_u32(hi);
    let w_lo = unsafe { vld1q_u32(WEIGHTS_LO.as_ptr()) };
    let w_hi = vshlq_n_u32::<4>(w_lo);
    let combined = vorrq_u32(vandq_u32(cmp_lo, w_lo), vandq_u32(cmp_hi, w_hi));
    vaddvq_u32(combined) as u8
}

/// Metadata describing one level slice of the primary funnel array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelMeta {
    pub bucket_offset: u32,
    pub bucket_count: u32,
    pub seed: u64,
}

#[inline(always)]
fn map_bucket(hash: u64, seed: u64, bucket_count: u32) -> usize {
    (((hash ^ seed).wrapping_mul(MUL_HASH_CONST) as u128 * bucket_count as u128) >> 64) as usize
}

#[inline(always)]
fn tag_from_hash(hash: u64) -> u32 {
    (hash as u32) | 1
}

/// Zero-reordering hierarchical Funnel Hash Table (Farach-Colton, Krapivin & Kuszmaul 2025).
///
/// Items are never moved or deleted once inserted; `clear()` resets only the active
/// levels' tag words in place with zero heap deallocation or reallocation.
#[derive(Clone, Debug, Default)]
pub struct FunnelTable {
    buckets: Vec<FunnelBucket>,
    levels: Vec<LevelMeta>,
    special_buckets: Vec<FunnelBucket>,
    max_items: usize,
    len: usize,
    active_levels: usize,
    special_used: bool,
}

impl FunnelTable {
    /// Creates an empty unallocated table (`capacity == 0`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates a funnel hash table sized for `max_items` insertions without reordering.
    ///
    /// Uses primary slack $\delta \approx 0.06$ partitioned geometrically with
    /// $|A_{l+1}| \approx \frac{3}{4} |A_l|$ into a single contiguous `Vec<FunnelBucket>`,
    /// backed by a small two-choice overflow array `special_buckets` for total slot capacity
    /// $\approx \lceil 1.08 \cdot \text{max\_items} \rceil$.
    pub fn with_capacity(max_items: usize) -> Self {
        if max_items == 0 {
            return Self::default();
        }

        let total_slots = ((max_items as u128 * 108).div_ceil(100)) as usize;
        let primary_slots = ((max_items as u128 * 106).div_ceil(100)) as usize;
        let primary_buckets = primary_slots.div_ceil(BUCKET_WIDTH).max(1);

        let special_slots = total_slots.saturating_sub(primary_slots).max(16);
        let special_bucket_count = special_slots.div_ceil(BUCKET_WIDTH).max(2);

        let mut levels = Vec::with_capacity(28);
        let mut rem = primary_buckets;
        let mut offset = 0u32;
        let mut lvl_idx = 0u64;

        while rem > 0 {
            let count = if rem <= 4 {
                rem
            } else {
                let b = rem.div_ceil(4);
                if rem - b < 2 { rem } else { b }
            };
            let count_u32 = u32::try_from(count).expect("funnel level bucket count overflow");
            levels.push(LevelMeta {
                bucket_offset: offset,
                bucket_count: count_u32,
                seed: splitmix64(lvl_idx + 1),
            });
            offset = offset
                .checked_add(count_u32)
                .expect("funnel bucket offset overflow");
            rem -= count;
            lvl_idx += 1;
        }

        Self {
            buckets: vec![FunnelBucket::EMPTY; primary_buckets],
            levels,
            special_buckets: vec![FunnelBucket::EMPTY; special_bucket_count],
            max_items,
            len: 0,
            active_levels: 0,
            special_used: false,
        }
    }

    /// Resets the table for reuse up to `max_items`, allocating only if current capacity is smaller.
    #[inline]
    pub fn reset(&mut self, max_items: usize) {
        if self.max_items < max_items {
            *self = Self::with_capacity(max_items);
        } else {
            self.clear();
        }
    }

    /// Returns the configured item capacity of this table.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.max_items
    }

    /// Returns the number of items currently stored in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the table contains no items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears all stored entries in place by zeroing only `tags` of active levels,
    /// performing zero heap deallocations or reallocations.
    #[inline]
    pub fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        if self.active_levels > 0 {
            let last = &self.levels[self.active_levels - 1];
            let used_end = (last.bucket_offset + last.bucket_count) as usize;
            for bucket in &mut self.buckets[..used_end] {
                bucket.tags = [0; BUCKET_WIDTH];
            }
            self.active_levels = 0;
        }
        if self.special_used {
            for bucket in &mut self.special_buckets {
                bucket.tags = [0; BUCKET_WIDTH];
            }
            self.special_used = false;
        }
        self.len = 0;
    }

    /// Looks up a key matching `hash` and `eq_fn` without modifying the table.
    ///
    /// Exploits Funnel Hashing's no-deletion / no-reordering invariant for Early Negative
    /// Termination: as soon as any probed micro-bucket has an empty slot, the search stops.
    #[inline]
    pub fn get<EqFn>(&self, hash: u64, mut eq_fn: EqFn) -> Option<u32>
    where
        EqFn: FnMut(u32) -> bool,
    {
        if self.len == 0 {
            return None;
        }
        let tag32 = tag_from_hash(hash);

        for level in &self.levels[..self.active_levels] {
            let b = map_bucket(hash, level.seed, level.bucket_count);
            let bucket = &self.buckets[level.bucket_offset as usize + b];

            let mut hit_mask = match_tag_mask(bucket, tag32);
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                let val = bucket.values[lane];
                if eq_fn(val) {
                    return Some(val);
                }
                hit_mask &= hit_mask - 1;
            }

            if empty_slot_mask(bucket) != 0 {
                return None;
            }
        }

        if !self.special_used {
            return None;
        }
        let special_len = self.special_buckets.len() as u32;
        if special_len == 0 {
            return None;
        }

        let b1 = map_bucket(hash, SPECIAL_SEED_1, special_len);
        let b2 = map_bucket(hash, SPECIAL_SEED_2, special_len);

        let bucket1 = &self.special_buckets[b1];
        let mut hit1 = match_tag_mask(bucket1, tag32);
        while hit1 != 0 {
            let lane = hit1.trailing_zeros() as usize;
            let val = bucket1.values[lane];
            if eq_fn(val) {
                return Some(val);
            }
            hit1 &= hit1 - 1;
        }

        if b2 != b1 {
            let bucket2 = &self.special_buckets[b2];
            let mut hit2 = match_tag_mask(bucket2, tag32);
            while hit2 != 0 {
                let lane = hit2.trailing_zeros() as usize;
                let val = bucket2.values[lane];
                if eq_fn(val) {
                    return Some(val);
                }
                hit2 &= hit2 - 1;
            }
        }

        if empty_slot_mask(&self.special_buckets[b1]) != 0
            || empty_slot_mask(&self.special_buckets[b2]) != 0
        {
            return None;
        }

        let sp_len_usize = special_len as usize;
        for step in 1..sp_len_usize {
            let idx = (b1 + step) % sp_len_usize;
            if idx == b2 {
                continue;
            }
            let bucket = &self.special_buckets[idx];
            let mut hit = match_tag_mask(bucket, tag32);
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                let val = bucket.values[lane];
                if eq_fn(val) {
                    return Some(val);
                }
                hit &= hit - 1;
            }
            if empty_slot_mask(bucket) != 0 {
                return None;
            }
        }

        None
    }

    /// Probes for an existing entry matching `hash` and `eq_fn`, or inserts `make_val()`
    /// into the shallowest non-full bucket without moving any existing entry.
    ///
    /// Returns `Some((value, false))` on a cache hit, `Some((new_value, true))` on a newly
    /// inserted entry, or `None` if all funnel levels and overflow buckets are exhausted.
    #[inline]
    pub fn get_or_insert_with<EqFn, MakeFn>(
        &mut self,
        hash: u64,
        mut eq_fn: EqFn,
        mut make_val: MakeFn,
    ) -> Option<(u32, bool)>
    where
        EqFn: FnMut(u32) -> bool,
        MakeFn: FnMut() -> u32,
    {
        let tag32 = tag_from_hash(hash);

        for (lvl_idx, level) in self.levels.iter().enumerate() {
            let b = map_bucket(hash, level.seed, level.bucket_count);
            let bucket_idx = level.bucket_offset as usize + b;
            let bucket = &self.buckets[bucket_idx];

            let mut hit_mask = match_tag_mask(bucket, tag32);
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                let val = bucket.values[lane];
                if eq_fn(val) {
                    return Some((val, false));
                }
                hit_mask &= hit_mask - 1;
            }

            // Early Negative Termination: because elements are never deleted or moved,
            // any empty lane at this level proves the key never overflowed deeper.
            let empty_mask = empty_slot_mask(bucket);
            if empty_mask != 0 {
                let lane = empty_mask.trailing_zeros() as usize;
                let new_val = make_val();
                let bucket_mut = &mut self.buckets[bucket_idx];
                bucket_mut.tags[lane] = tag32;
                bucket_mut.values[lane] = new_val;
                self.len += 1;
                if lvl_idx >= self.active_levels {
                    self.active_levels = lvl_idx + 1;
                }
                return Some((new_val, true));
            }
        }

        let special_len = self.special_buckets.len() as u32;
        if special_len == 0 {
            return None;
        }

        let b1 = map_bucket(hash, SPECIAL_SEED_1, special_len);
        let b2 = map_bucket(hash, SPECIAL_SEED_2, special_len);

        {
            let bucket1 = &self.special_buckets[b1];
            let mut hit1 = match_tag_mask(bucket1, tag32);
            while hit1 != 0 {
                let lane = hit1.trailing_zeros() as usize;
                let val = bucket1.values[lane];
                if eq_fn(val) {
                    return Some((val, false));
                }
                hit1 &= hit1 - 1;
            }
        }

        if b2 != b1 {
            let bucket2 = &self.special_buckets[b2];
            let mut hit2 = match_tag_mask(bucket2, tag32);
            while hit2 != 0 {
                let lane = hit2.trailing_zeros() as usize;
                let val = bucket2.values[lane];
                if eq_fn(val) {
                    return Some((val, false));
                }
                hit2 &= hit2 - 1;
            }
        }

        let empty1 = empty_slot_mask(&self.special_buckets[b1]);
        let empty2 = empty_slot_mask(&self.special_buckets[b2]);
        if empty1 != 0 || empty2 != 0 {
            let (target_b, target_mask) = if empty1.count_ones() >= empty2.count_ones() {
                (b1, empty1)
            } else {
                (b2, empty2)
            };
            let lane = target_mask.trailing_zeros() as usize;
            let new_val = make_val();
            let bucket_mut = &mut self.special_buckets[target_b];
            bucket_mut.tags[lane] = tag32;
            bucket_mut.values[lane] = new_val;
            self.len += 1;
            self.special_used = true;
            return Some((new_val, true));
        }

        // Fallback linear probe over `special_buckets` when both two-choice candidates are full.
        let sp_len_usize = special_len as usize;
        for step in 1..sp_len_usize {
            let idx = (b1 + step) % sp_len_usize;
            if idx == b2 {
                continue;
            }
            let bucket = &self.special_buckets[idx];
            let mut hit = match_tag_mask(bucket, tag32);
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                let val = bucket.values[lane];
                if eq_fn(val) {
                    return Some((val, false));
                }
                hit &= hit - 1;
            }

            let empty = empty_slot_mask(bucket);
            if empty != 0 {
                let lane = empty.trailing_zeros() as usize;
                let new_val = make_val();
                let bucket_mut = &mut self.special_buckets[idx];
                bucket_mut.tags[lane] = tag32;
                bucket_mut.values[lane] = new_val;
                self.len += 1;
                self.special_used = true;
                return Some((new_val, true));
            }
        }

        None
    }
}

/// Compact 20-byte descriptor indexing into `FlatLazyStateArena`'s contiguous buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyStateRecord {
    pub cand_off: u32,
    pub eod_ent_off: u32,
    pub acc_off: u32,
    pub acc_len: u16,
    pub eod_len: u16,
    pub eod_off: u32,
}

/// Zero-reallocation flat arena storing lazy DFA state bitvectors and report slices.
#[derive(Clone, Debug, Default)]
pub struct FlatLazyStateArena {
    words: Vec<u64>,
    reports: Vec<ReportId>,
    records: Vec<LazyStateRecord>,
    word_count: usize,
}

#[inline(always)]
fn fold_mix(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

impl FlatLazyStateArena {
    /// Creates an empty unallocated state arena.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all states and prepares contiguous buffers for `word_count`-word bitvectors
    /// and `reserve_states` states, reusing existing heap capacity without reallocation.
    #[inline]
    pub fn reset(&mut self, word_count: usize, reserve_states: usize) {
        self.records.clear();
        self.words.clear();
        self.reports.clear();
        self.word_count = word_count;

        self.records.reserve(reserve_states);
        self.words
            .reserve(reserve_states.saturating_mul(word_count).saturating_mul(2));
        self.reports.reserve(reserve_states);
    }

    /// Returns the number of interned states currently stored in the arena.
    #[inline]
    pub fn state_count(&self) -> usize {
        self.records.len()
    }

    /// Returns the configured `u64` word count per state bitvector.
    #[inline]
    pub fn word_count(&self) -> usize {
        self.word_count
    }

    /// Appends a state's `(candidates, accepts, eods, eod_entered)` slices to the flat
    /// buffers and returns its 0-based `state_id`.
    #[inline]
    pub fn push_state(
        &mut self,
        candidates: &[u64],
        accepts: &[ReportId],
        eods: &[ReportId],
        eod_entered: &[u64],
    ) -> u32 {
        if self.records.is_empty() && self.word_count == 0 && !candidates.is_empty() {
            self.word_count = candidates.len();
        }
        assert_eq!(
            candidates.len(),
            self.word_count,
            "candidates length must match arena word_count"
        );
        assert_eq!(
            eod_entered.len(),
            self.word_count,
            "eod_entered length must match arena word_count"
        );

        let id = u32::try_from(self.records.len()).expect("lazy state count overflow");
        let cand_off = u32::try_from(self.words.len()).expect("arena words offset overflow");
        let eod_ent_off = cand_off
            .checked_add(u32::try_from(self.word_count).expect("word_count overflow"))
            .expect("arena words offset overflow");

        let acc_off = u32::try_from(self.reports.len()).expect("arena reports offset overflow");
        let acc_len = u16::try_from(accepts.len()).expect("state accepts length exceeds u16::MAX");
        let eod_off = acc_off
            .checked_add(u32::from(acc_len))
            .expect("arena reports offset overflow");
        let eod_len = u16::try_from(eods.len()).expect("state eods length exceeds u16::MAX");

        self.words.extend_from_slice(candidates);
        self.words.extend_from_slice(eod_entered);
        self.reports.extend_from_slice(accepts);
        self.reports.extend_from_slice(eods);

        self.records.push(LazyStateRecord {
            cand_off,
            eod_ent_off,
            acc_off,
            acc_len,
            eod_len,
            eod_off,
        });

        id
    }

    /// Returns the `candidates` bitvector slice for state `id`.
    #[inline(always)]
    pub fn candidates(&self, id: u32) -> &[u64] {
        let rec = &self.records[id as usize];
        let start = rec.cand_off as usize;
        unsafe { self.words.get_unchecked(start..start + self.word_count) }
    }

    /// Returns the `eod_entered` bitvector slice for state `id`.
    #[inline(always)]
    pub fn eod_entered(&self, id: u32) -> &[u64] {
        let rec = &self.records[id as usize];
        let start = rec.eod_ent_off as usize;
        unsafe { self.words.get_unchecked(start..start + self.word_count) }
    }

    /// Returns the `accepts` report slice for state `id`.
    #[inline(always)]
    pub fn accepts(&self, id: u32) -> &[ReportId] {
        let rec = &self.records[id as usize];
        let start = rec.acc_off as usize;
        let len = rec.acc_len as usize;
        unsafe { self.reports.get_unchecked(start..start + len) }
    }

    /// Returns the `eods` report slice for state `id`.
    #[inline(always)]
    pub fn eods(&self, id: u32) -> &[ReportId] {
        let rec = &self.records[id as usize];
        let start = rec.eod_off as usize;
        let len = rec.eod_len as usize;
        unsafe { self.reports.get_unchecked(start..start + len) }
    }

    /// Returns `true` iff state `id`'s `(candidates, accepts, eod_entered)` tuple equals the arguments.
    #[inline(always)]
    pub fn matches_tuple(
        &self,
        id: u32,
        candidates: &[u64],
        accepts: &[ReportId],
        eod_entered: &[u64],
    ) -> bool {
        let rec = &self.records[id as usize];
        let wc = self.word_count;
        if rec.acc_len as usize != accepts.len()
            || wc != candidates.len()
            || wc != eod_entered.len()
        {
            return false;
        }
        let cand_start = rec.cand_off as usize;
        let cands_slice = unsafe { self.words.get_unchecked(cand_start..cand_start + wc) };
        if cands_slice != candidates {
            return false;
        }
        let eod_ent_start = rec.eod_ent_off as usize;
        let eod_ent_slice = unsafe { self.words.get_unchecked(eod_ent_start..eod_ent_start + wc) };
        if eod_ent_slice != eod_entered {
            return false;
        }
        let acc_len = rec.acc_len as usize;
        if acc_len == 0 {
            return true;
        }
        let acc_start = rec.acc_off as usize;
        let acc_slice = unsafe { self.reports.get_unchecked(acc_start..acc_start + acc_len) };
        acc_slice == accepts
    }

    /// Computes a fast allocation-free 64-bit folded hash of `(candidates, accepts, eod_entered)`.
    #[inline]
    pub fn hash_tuple(candidates: &[u64], accepts: &[ReportId], eod_entered: &[u64]) -> u64 {
        const K0: u64 = 0x9e37_79b9_7f4a_7c15;
        const K1: u64 = 0xbf58_476d_1ce4_e5b9;
        const K2: u64 = 0x94d0_49bb_1331_11eb;
        const K3: u64 = 0x517c_c1b7_2722_0a95;

        let mut acc0 = K0 ^ (candidates.len() as u64).wrapping_mul(K1);
        let mut acc1 =
            K2 ^ (((accepts.len() as u64) << 32) ^ (eod_entered.len() as u64)).wrapping_mul(K3);

        if candidates.len() == eod_entered.len() {
            for i in 0..candidates.len() {
                acc0 = fold_mix(acc0 ^ candidates[i], K1);
                acc1 = fold_mix(acc1 ^ eod_entered[i], K2);
            }
        } else {
            for &w in candidates {
                acc0 = fold_mix(acc0 ^ w, K1);
            }
            for &w in eod_entered {
                acc1 = fold_mix(acc1 ^ w, K2);
            }
        }

        if !accepts.is_empty() {
            let mut i = 0usize;
            while i + 2 <= accepts.len() {
                let packed = (accepts[i].0 as u64) | ((accepts[i + 1].0 as u64) << 32);
                acc0 = fold_mix(acc0 ^ packed, K3);
                i += 2;
            }
            if i < accepts.len() {
                acc1 = fold_mix(acc1 ^ (accepts[i].0 as u64), K1);
            }
        }

        let merged = fold_mix(acc0.wrapping_add(K3), acc1 ^ K0);
        fold_mix(merged, K2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SlotLocation {
        Primary { bucket_idx: usize, lane: usize },
        Special { bucket_idx: usize, lane: usize },
    }

    fn locate_value(table: &FunnelTable, target_val: u32) -> Option<SlotLocation> {
        for (b_idx, bucket) in table.buckets.iter().enumerate() {
            for lane in 0..BUCKET_WIDTH {
                if bucket.tags[lane] != 0 && bucket.values[lane] == target_val {
                    return Some(SlotLocation::Primary {
                        bucket_idx: b_idx,
                        lane,
                    });
                }
            }
        }
        for (b_idx, bucket) in table.special_buckets.iter().enumerate() {
            for lane in 0..BUCKET_WIDTH {
                if bucket.tags[lane] != 0 && bucket.values[lane] == target_val {
                    return Some(SlotLocation::Special {
                        bucket_idx: b_idx,
                        lane,
                    });
                }
            }
        }
        None
    }

    #[test]
    fn test_funnel_bucket_simd_masks() {
        assert_eq!(core::mem::size_of::<FunnelBucket>(), 64);
        assert_eq!(core::mem::align_of::<FunnelBucket>(), 64);

        let empty = FunnelBucket::EMPTY;
        assert_eq!(empty_slot_mask(&empty), 0xFF);
        assert_eq!(match_tag_mask(&empty, 1), 0x00);

        let mut bucket = FunnelBucket::EMPTY;
        bucket.tags = [
            0x8000_0001,
            0,
            0xDEAD_BEEF,
            0x8000_0001,
            0,
            0xFFFF_FFFF,
            0x0000_0001,
            0x8000_0001,
        ];

        let expected_empty = (1u8 << 1) | (1u8 << 4);
        let expected_hit = (1u8 << 0) | (1u8 << 3) | (1u8 << 7);

        assert_eq!(empty_slot_mask(&bucket), expected_empty);
        assert_eq!(empty_slot_mask_scalar(&bucket), expected_empty);
        assert_eq!(match_tag_mask(&bucket, 0x8000_0001), expected_hit);
        assert_eq!(match_tag_mask_scalar(&bucket, 0x8000_0001), expected_hit);
        assert_eq!(match_tag_mask(&bucket, 0xFFFF_FFFF), 1u8 << 5);
        assert_eq!(match_tag_mask(&bucket, 0x1234_5679), 0);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse2") {
                assert_eq!(unsafe { empty_slot_mask_sse2(&bucket) }, expected_empty);
                assert_eq!(
                    unsafe { match_tag_mask_sse2(&bucket, 0x8000_0001) },
                    expected_hit
                );
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(unsafe { empty_slot_mask_avx2(&bucket) }, expected_empty);
                assert_eq!(
                    unsafe { match_tag_mask_avx2(&bucket, 0x8000_0001) },
                    expected_hit
                );
            }
        }
    }

    #[test]
    fn test_funnel_table_high_load_no_reordering_and_clear_reuse() {
        const MAX_ITEMS: usize = 16_384;
        const INSERT_COUNT: usize = 15_800; // ~96.4% of max_items!
        const NEGATIVE_QUERIES: usize = 20_000;

        let mut table = FunnelTable::with_capacity(MAX_ITEMS);
        assert_eq!(table.capacity(), MAX_ITEMS);
        assert!(table.is_empty());

        let initial_buckets_ptr = table.buckets.as_ptr();
        let initial_buckets_cap = table.buckets.capacity();
        let initial_special_ptr = table.special_buckets.as_ptr();
        let initial_special_cap = table.special_buckets.capacity();

        let mut keys = Vec::with_capacity(INSERT_COUNT);
        let mut initial_locations = Vec::with_capacity(INSERT_COUNT);

        for i in 0..INSERT_COUNT {
            let key = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xA5A5_5A5A_F0F0_0F0F;
            let hash = splitmix64(key);
            keys.push((key, hash));

            let res = table.get_or_insert_with(
                hash,
                |existing_id| keys[existing_id as usize].0 == key,
                || i as u32,
            );
            assert_eq!(res, Some((i as u32, true)), "insertion {i} failed");

            let loc = locate_value(&table, i as u32).expect("inserted value must exist in bucket");
            initial_locations.push(loc);
        }

        assert_eq!(table.len(), INSERT_COUNT);

        // 1) Verify 100% exact lookup hit for all 15,800 inserted keys + duplicate idempotence.
        for (i, &(key, hash)) in keys.iter().enumerate() {
            let found = table.get(hash, |id| keys[id as usize].0 == key);
            assert_eq!(found, Some(i as u32), "lookup missed key {i}");

            let dup = table.get_or_insert_with(
                hash,
                |id| keys[id as usize].0 == key,
                || panic!("make_val must not run on existing key"),
            );
            assert_eq!(dup, Some((i as u32, false)));
        }
        assert_eq!(table.len(), INSERT_COUNT);

        // 2) Verify zero slot movement (0 reordering across all 15,800 insertions).
        for (i, &expected_loc) in initial_locations.iter().enumerate() {
            let current_loc = locate_value(&table, i as u32).expect("slot disappeared");
            assert_eq!(
                current_loc, expected_loc,
                "entry {i} moved after subsequent insertions"
            );
        }

        // 3) Verify 20,000 negative queries 100% return None.
        for q in 0..NEGATIVE_QUERIES {
            let neg_key =
                ((INSERT_COUNT + 1_000_000 + q) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let neg_hash = splitmix64(neg_key);
            let found = table.get(neg_hash, |id| keys[id as usize].0 == neg_key);
            assert_eq!(found, None, "false positive on negative query {q}");
        }

        // 4) Verify clear() + full re-insertion performs zero heap allocations / reallocations.
        table.clear();
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.get(keys[0].1, |_| true), None);

        // Second clear on empty table is an O(1) no-op.
        table.clear();
        assert_eq!(table.buckets.as_ptr(), initial_buckets_ptr);
        assert_eq!(table.buckets.capacity(), initial_buckets_cap);
        assert_eq!(table.special_buckets.as_ptr(), initial_special_ptr);
        assert_eq!(table.special_buckets.capacity(), initial_special_cap);

        let mut keys_round2 = Vec::with_capacity(INSERT_COUNT);
        for i in 0..INSERT_COUNT {
            let key = (i as u64 + 5_000_000).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let hash = splitmix64(key);
            keys_round2.push((key, hash));

            let res =
                table.get_or_insert_with(hash, |id| keys_round2[id as usize].0 == key, || i as u32);
            assert_eq!(res, Some((i as u32, true)));
        }
        assert_eq!(table.len(), INSERT_COUNT);
        assert_eq!(table.buckets.as_ptr(), initial_buckets_ptr);
        assert_eq!(table.buckets.capacity(), initial_buckets_cap);
        assert_eq!(table.special_buckets.as_ptr(), initial_special_ptr);
        assert_eq!(table.special_buckets.capacity(), initial_special_cap);

        for (i, &(key, hash)) in keys_round2.iter().enumerate() {
            assert_eq!(
                table.get(hash, |id| keys_round2[id as usize].0 == key),
                Some(i as u32)
            );
        }
    }

    #[test]
    fn test_funnel_table_hash_collision_and_special_overflow() {
        let mut empty_tbl = FunnelTable::new();
        assert_eq!(empty_tbl.get(42, |_| true), None);
        assert_eq!(empty_tbl.get_or_insert_with(42, |_| true, || 0), None);

        // Stress-test identical 64-bit hash collisions through primary levels, two-choice
        // special buckets, and linear-probe fallback until physical exhaustion.
        let mut table = FunnelTable::with_capacity(8);
        let fixed_hash = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut inserted_ids = Vec::new();

        for k in 0u32..64 {
            match table.get_or_insert_with(fixed_hash, |id| id == k, || k) {
                Some((id, true)) => {
                    assert_eq!(id, k);
                    inserted_ids.push(k);
                }
                Some((_, false)) => panic!("unexpected duplicate hit for distinct key {k}"),
                None => break,
            }
        }

        // At least 1 primary bucket (8) + 2 special buckets (16) = 24 colliding keys must fit.
        assert!(inserted_ids.len() >= 24);
        assert!(table.special_used);

        for &k in &inserted_ids {
            assert_eq!(table.get(fixed_hash, |id| id == k), Some(k));
            assert_eq!(
                table.get_or_insert_with(fixed_hash, |id| id == k, || unreachable!()),
                Some((k, false))
            );
        }
        assert_eq!(table.get(fixed_hash, |id| id == 999_999), None);
    }

    #[test]
    fn test_flat_lazy_state_arena_storage_equality_and_reset_reuse() {
        let mut arena = FlatLazyStateArena::new();
        arena.reset(3, 32);
        assert_eq!(arena.state_count(), 0);
        assert_eq!(arena.word_count(), 3);

        let words_ptr = arena.words.as_ptr();
        let words_cap = arena.words.capacity();
        let reports_ptr = arena.reports.as_ptr();
        let reports_cap = arena.reports.capacity();
        let records_ptr = arena.records.as_ptr();
        let records_cap = arena.records.capacity();

        let id0 = arena.push_state(&[0, 0, 0], &[], &[], &[0, 0, 0]);
        let id1 = arena.push_state(
            &[0x11, 0x22, 0x33],
            &[ReportId(3), ReportId(9)],
            &[ReportId(12)],
            &[0, 0x44, 0],
        );
        let id2 = arena.push_state(
            &[u64::MAX, 0, 42],
            &[ReportId(7)],
            &[ReportId(1), ReportId(2), ReportId(8)],
            &[1, 2, 3],
        );

        assert_eq!((id0, id1, id2), (0, 1, 2));
        assert_eq!(arena.state_count(), 3);

        assert_eq!(arena.candidates(id0), &[0, 0, 0]);
        assert_eq!(arena.accepts(id0), &[]);
        assert_eq!(arena.eods(id0), &[]);
        assert_eq!(arena.eod_entered(id0), &[0, 0, 0]);

        assert_eq!(arena.candidates(id1), &[0x11, 0x22, 0x33]);
        assert_eq!(arena.accepts(id1), &[ReportId(3), ReportId(9)]);
        assert_eq!(arena.eods(id1), &[ReportId(12)]);
        assert_eq!(arena.eod_entered(id1), &[0, 0x44, 0]);

        assert_eq!(arena.candidates(id2), &[u64::MAX, 0, 42]);
        assert_eq!(arena.accepts(id2), &[ReportId(7)]);
        assert_eq!(arena.eods(id2), &[ReportId(1), ReportId(2), ReportId(8)]);
        assert_eq!(arena.eod_entered(id2), &[1, 2, 3]);

        // Tuple equivalence checks.
        assert!(arena.matches_tuple(
            id1,
            &[0x11, 0x22, 0x33],
            &[ReportId(3), ReportId(9)],
            &[0, 0x44, 0]
        ));
        assert!(!arena.matches_tuple(
            id1,
            &[0x11, 0x22, 0x34],
            &[ReportId(3), ReportId(9)],
            &[0, 0x44, 0]
        ));
        assert!(!arena.matches_tuple(id1, &[0x11, 0x22, 0x33], &[ReportId(3)], &[0, 0x44, 0]));
        assert!(!arena.matches_tuple(
            id1,
            &[0x11, 0x22, 0x33],
            &[ReportId(3), ReportId(10)],
            &[0, 0x44, 0]
        ));
        assert!(!arena.matches_tuple(
            id1,
            &[0x11, 0x22, 0x33],
            &[ReportId(3), ReportId(9)],
            &[0, 0x45, 0]
        ));

        // Hash determinism & sensitivity.
        let h_base = FlatLazyStateArena::hash_tuple(
            &[0x11, 0x22, 0x33],
            &[ReportId(3), ReportId(9)],
            &[0, 0x44, 0],
        );
        assert_eq!(
            h_base,
            FlatLazyStateArena::hash_tuple(
                &[0x11, 0x22, 0x33],
                &[ReportId(3), ReportId(9)],
                &[0, 0x44, 0],
            )
        );
        assert_ne!(
            h_base,
            FlatLazyStateArena::hash_tuple(
                &[0x11, 0x22, 0x34],
                &[ReportId(3), ReportId(9)],
                &[0, 0x44, 0],
            )
        );
        assert_ne!(
            h_base,
            FlatLazyStateArena::hash_tuple(
                &[0x11, 0x22, 0x33],
                &[ReportId(3), ReportId(10)],
                &[0, 0x44, 0],
            )
        );
        assert_ne!(
            h_base,
            FlatLazyStateArena::hash_tuple(
                &[0x11, 0x22, 0x33],
                &[ReportId(3), ReportId(9)],
                &[0, 0x45, 0],
            )
        );

        // Verify reset() reuses underlying Vec allocations with zero heap reallocation.
        arena.reset(3, 32);
        assert_eq!(arena.state_count(), 0);
        assert_eq!(arena.words.as_ptr(), words_ptr);
        assert_eq!(arena.words.capacity(), words_cap);
        assert_eq!(arena.reports.as_ptr(), reports_ptr);
        assert_eq!(arena.reports.capacity(), reports_cap);
        assert_eq!(arena.records.as_ptr(), records_ptr);
        assert_eq!(arena.records.capacity(), records_cap);

        for s in 0..32u64 {
            let new_id = arena.push_state(&[s, s + 1, s + 2], &[], &[], &[0, 0, s & 1]);
            assert_eq!(new_id, s as u32);
        }
        assert_eq!(arena.words.as_ptr(), words_ptr);
        assert_eq!(arena.words.capacity(), words_cap);
        assert_eq!(arena.records.as_ptr(), records_ptr);
        assert_eq!(arena.records.capacity(), records_cap);
    }

    #[test]
    fn test_combined_funnel_table_and_flat_arena_interning() {
        const MAX_STATES: usize = 16_384;
        const WORDS: usize = 4;

        let mut table = FunnelTable::with_capacity(MAX_STATES);
        let mut arena = FlatLazyStateArena::new();
        arena.reset(WORDS, MAX_STATES);

        for i in 0..MAX_STATES {
            let w0 = splitmix64(i as u64);
            let w1 = splitmix64((i as u64) ^ 0x1111_2222_3333_4444);
            let cands = [w0, w1, i as u64, 0];
            let eod_ent = [0, (i as u64) & 3, 0, 0];
            let acc_buf = [ReportId((i % 7) as u32)];
            let accepts: &[ReportId] = if i % 16 == 0 { &acc_buf } else { &[] };
            let eods: &[ReportId] = if i % 32 == 0 { &acc_buf } else { &[] };

            let hash = FlatLazyStateArena::hash_tuple(&cands, accepts, &eod_ent);
            let next_id = arena.state_count() as u32;
            let (id, inserted) = table
                .get_or_insert_with(
                    hash,
                    |existing| arena.matches_tuple(existing, &cands, accepts, &eod_ent),
                    || next_id,
                )
                .expect("100% capacity interning must succeed");
            assert!(inserted);
            assert_eq!(id, next_id);
            let pushed = arena.push_state(&cands, accepts, eods, &eod_ent);
            assert_eq!(pushed, id);
        }

        assert_eq!(table.len(), MAX_STATES);
        assert_eq!(arena.state_count(), MAX_STATES);

        // Re-querying existing state tuples must hit without inserting.
        for i in (0..MAX_STATES).step_by(37) {
            let w0 = splitmix64(i as u64);
            let w1 = splitmix64((i as u64) ^ 0x1111_2222_3333_4444);
            let cands = [w0, w1, i as u64, 0];
            let eod_ent = [0, (i as u64) & 3, 0, 0];
            let acc_buf = [ReportId((i % 7) as u32)];
            let accepts: &[ReportId] = if i % 16 == 0 { &acc_buf } else { &[] };

            let hash = FlatLazyStateArena::hash_tuple(&cands, accepts, &eod_ent);
            let res = table.get_or_insert_with(
                hash,
                |existing| arena.matches_tuple(existing, &cands, accepts, &eod_ent),
                || unreachable!(),
            );
            assert_eq!(res, Some((i as u32, false)));
        }
    }
}
