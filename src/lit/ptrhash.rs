//! Zero-copy non-minimal perfect hash table (`SINGLE_PART = true`, `REMAP = false`),
//! adapted from the `PTRHash v2.1.5` (MIT) algorithm.

use crate::common::{AlignedSlab, BytecodeBuilder, SliceOffset};
use bytemuck::{Pod, Zeroable};
use std::collections::BinaryHeap;

pub const PTR_MIX_C: u64 = 0x517c_c1b7_2722_0a95;
pub const BUCKET_FN_LINEAR: u8 = 0;
pub const BUCKET_FN_CUBIC_EPS: u8 = 1;

const NONE_BUCKET: u32 = u32::MAX;
const MAX_SEED_TRIES: usize = 100;

#[inline(always)]
pub fn mul_high(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

#[inline(always)]
pub fn ptr_hash_u64(key: u64, seed: u64) -> u64 {
    let r = (key ^ seed) as u128 * (PTR_MIX_C as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

#[inline(always)]
pub const fn ptr_tag_u8(hx: u64) -> u8 {
    ((hx >> 29) as u8) | 1
}

#[inline(always)]
pub fn ptr_hash_u128(w0: u64, w1: u64, seed: u64) -> (u64, u64) {
    let h0 = ptr_hash_u64(w0, seed);
    let h1 = ptr_hash_u64(w1, seed.wrapping_add(PTR_MIX_C));
    (h0 ^ h1.rotate_left(23), h1 ^ h0.rotate_right(19))
}

#[inline(always)]
pub fn ptr_bucket(hx_hi: u64, num_buckets: u32, bucket_fn_kind: u8) -> usize {
    if bucket_fn_kind == BUCKET_FN_LINEAR {
        mul_high(hx_hi, num_buckets as u64) as usize
    } else {
        debug_assert_eq!(bucket_fn_kind, BUCKET_FN_CUBIC_EPS);
        let x =
            mul_high(mul_high(hx_hi, hx_hi), (hx_hi >> 1) | (1u64 << 63)) / 256 * 255 + hx_hi / 256;
        mul_high(x, num_buckets as u64) as usize
    }
}

#[inline(always)]
pub fn ptr_pilot_hash(pilot: u8, seed: u64) -> u64 {
    PTR_MIX_C.wrapping_mul((pilot as u64) ^ seed)
}

#[inline(always)]
pub fn ptr_slot(hx_lo: u64, hp: u64, rem_slots_m: u64, num_slots: u32) -> usize {
    let lowbits = rem_slots_m.wrapping_mul(hx_lo ^ hp);
    ((lowbits as u128 * num_slots as u128) >> 64) as usize
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PtrHashMeta {
    pub seed: u64,
    pub rem_slots_m: u64,
    pub pilots: SliceOffset<u8>,
    pub num_buckets: u32,
    pub num_slots: u32,
}

const _: () = assert!(core::mem::size_of::<PtrHashMeta>() == 32);

#[derive(Clone, Copy, Debug)]
pub struct PtrHashView<'a> {
    pub seed: u64,
    pub rem_slots_m: u64,
    pub pilots: &'a [u8],
    pub num_buckets: u32,
    pub num_slots: u32,
    pub bucket_fn_kind: u8,
}

impl<'a> PtrHashView<'a> {
    #[inline]
    pub fn new(slab: &'a AlignedSlab, meta: &PtrHashMeta, bucket_fn_kind: u8) -> Self {
        let pilots = slab.get_slice(meta.pilots).unwrap();
        assert!(
            meta.num_slots == 0
                || (meta.num_buckets > 0 && pilots.len() >= meta.num_buckets as usize),
            "invalid PtrHashMeta: num_buckets={} pilots_len={} num_slots={}",
            meta.num_buckets,
            pilots.len(),
            meta.num_slots,
        );
        Self {
            seed: meta.seed,
            rem_slots_m: meta.rem_slots_m,
            pilots,
            num_buckets: meta.num_buckets,
            num_slots: meta.num_slots,
            bucket_fn_kind,
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn new_unchecked(
        raw_slab: &'a [u8],
        meta: &PtrHashMeta,
        bucket_fn_kind: u8,
    ) -> Self {
        let p_off = meta.pilots.raw_offset() as usize;
        let p_len = meta.pilots.len();
        let pilots = unsafe { core::slice::from_raw_parts(raw_slab.as_ptr().add(p_off), p_len) };
        Self {
            seed: meta.seed,
            rem_slots_m: meta.rem_slots_m,
            pilots,
            num_buckets: meta.num_buckets,
            num_slots: meta.num_slots,
            bucket_fn_kind,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.num_slots == 0
    }

    #[inline(always)]
    pub fn index_with_hx_linear(&self, hx: u64) -> usize {
        debug_assert!(self.num_slots > 0 && self.bucket_fn_kind == BUCKET_FN_LINEAR);
        let b = mul_high(hx, self.num_buckets as u64) as usize;
        debug_assert!(b < self.pilots.len());
        // SAFETY: `pilots.len() >= num_buckets` and `b < num_buckets`.
        let pilot = unsafe { *self.pilots.get_unchecked(b) };
        ptr_slot(
            hx,
            ptr_pilot_hash(pilot, self.seed),
            self.rem_slots_m,
            self.num_slots,
        )
    }

    #[inline(always)]
    pub fn index_with_hx_cubic(&self, hx: u64) -> usize {
        debug_assert!(self.num_slots > 0 && self.bucket_fn_kind == BUCKET_FN_CUBIC_EPS);
        let x = mul_high(mul_high(hx, hx), (hx >> 1) | (1u64 << 63)) / 256 * 255 + hx / 256;
        let b = mul_high(x, self.num_buckets as u64) as usize;
        debug_assert!(b < self.pilots.len());
        // SAFETY: `pilots.len() >= num_buckets` and `b < num_buckets`.
        let pilot = unsafe { *self.pilots.get_unchecked(b) };
        ptr_slot(
            hx,
            ptr_pilot_hash(pilot, self.seed),
            self.rem_slots_m,
            self.num_slots,
        )
    }

    #[inline(always)]
    pub fn index_with_hx(&self, hx: u64) -> usize {
        if self.num_slots == 0 {
            return 0;
        }
        if self.bucket_fn_kind == BUCKET_FN_LINEAR {
            self.index_with_hx_linear(hx)
        } else {
            self.index_with_hx_cubic(hx)
        }
    }

    #[inline(always)]
    pub fn index_u64(&self, key: u64) -> usize {
        self.index_with_hx(ptr_hash_u64(key, self.seed))
    }

    #[inline(always)]
    pub fn index_u128(&self, w0: u64, w1: u64) -> usize {
        if self.num_slots == 0 {
            return 0;
        }
        let (hx_lo, hx_hi) = ptr_hash_u128(w0, w1, self.seed);
        let b = ptr_bucket(hx_hi, self.num_buckets, self.bucket_fn_kind);
        debug_assert!(b < self.pilots.len());
        // SAFETY: `PtrHashView::new` enforces `pilots.len() >= num_buckets`, and
        // `ptr_bucket` returns `b < num_buckets` whenever `num_buckets > 0`.
        let pilot = unsafe { *self.pilots.get_unchecked(b) };
        ptr_slot(
            hx_lo,
            ptr_pilot_hash(pilot, self.seed),
            self.rem_slots_m,
            self.num_slots,
        )
    }

    #[inline(always)]
    pub fn prefetch_pilot_by_bucket(&self, bucket: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            debug_assert!(bucket <= self.pilots.len());
            let ptr = self.pilots.as_ptr().wrapping_add(bucket).cast::<i8>();
            // SAFETY: `_mm_prefetch` is an advisory cache-line hint that never faults.
            unsafe {
                _mm_prefetch(ptr, _MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = bucket;
        }
    }

    #[inline]
    pub fn index_batch_u128<const K: usize>(&self, keys: &[(u64, u64); K]) -> [usize; K] {
        if self.num_slots == 0 {
            return [0usize; K];
        }
        let mut hx_los = [0u64; K];
        let mut buckets = [0usize; K];
        for ((&(w0, w1), hx_lo_out), bucket_out) in keys.iter().zip(&mut hx_los).zip(&mut buckets) {
            let (hx_lo, hx_hi) = ptr_hash_u128(w0, w1, self.seed);
            let b = ptr_bucket(hx_hi, self.num_buckets, self.bucket_fn_kind);
            *hx_lo_out = hx_lo;
            *bucket_out = b;
            self.prefetch_pilot_by_bucket(b);
        }
        core::array::from_fn(|i| {
            let b = buckets[i];
            debug_assert!(b < self.pilots.len());
            // SAFETY: `PtrHashView::new` enforces `pilots.len() >= num_buckets`, and
            // `ptr_bucket` returns `b < num_buckets` whenever `num_buckets > 0`.
            let pilot = unsafe { *self.pilots.get_unchecked(b) };
            ptr_slot(
                hx_los[i],
                ptr_pilot_hash(pilot, self.seed),
                self.rem_slots_m,
                self.num_slots,
            )
        })
    }
}

#[derive(Clone, Debug)]
pub struct BuiltPtrHash {
    pub seed: u64,
    pub rem_slots_m: u64,
    pub num_buckets: u32,
    pub num_slots: u32,
    pub bucket_fn_kind: u8,
    pub pilots: Vec<u8>,
    pub key_slots: Vec<u32>,
}

pub fn write_ptrhash_meta(builder: &mut BytecodeBuilder, built: &BuiltPtrHash) -> PtrHashMeta {
    let pilots = builder.push_aligned_bytes(8, &built.pilots);
    PtrHashMeta {
        seed: built.seed,
        rem_slots_m: built.rem_slots_m,
        pilots,
        num_buckets: built.num_buckets,
        num_slots: built.num_slots,
    }
}

pub fn build_ptrhash_u64(keys: &[u64]) -> Option<BuiltPtrHash> {
    if keys.is_empty() {
        return Some(empty_built());
    }
    let mut sorted = keys.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    drop(sorted);

    build_core(keys.len(), |idx, seed| {
        let hx = ptr_hash_u64(keys[idx], seed);
        (hx, hx)
    })
}

pub fn build_ptrhash_u128(keys: &[(u64, u64)]) -> Option<BuiltPtrHash> {
    if keys.is_empty() {
        return Some(empty_built());
    }
    let mut sorted = keys.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    drop(sorted);

    build_core(keys.len(), |idx, seed| {
        let (w0, w1) = keys[idx];
        ptr_hash_u128(w0, w1, seed)
    })
}

#[inline]
fn empty_built() -> BuiltPtrHash {
    BuiltPtrHash {
        seed: 0,
        rem_slots_m: 0,
        num_buckets: 0,
        num_slots: 0,
        bucket_fn_kind: BUCKET_FN_LINEAR,
        pilots: Vec::new(),
        key_slots: Vec::new(),
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

fn build_core<F>(n: usize, mut hash_at: F) -> Option<BuiltPtrHash>
where
    F: FnMut(usize, u64) -> (u64, u64),
{
    let (bucket_fn_kind, lambda) = if n <= 16_384 {
        (BUCKET_FN_LINEAR, 3.0_f64)
    } else {
        (BUCKET_FN_CUBIC_EPS, 3.5_f64)
    };

    let mut s = ((n as f64 / 0.99_f64).ceil() as usize).max(n + 1).max(7);
    while s.is_multiple_of(2) || s.is_multiple_of(3) {
        s += 1;
    }

    let num_buckets = (((n as f64 / lambda).ceil() as usize) + 8) | 1;
    if num_buckets >= NONE_BUCKET as usize {
        return None;
    }
    let num_slots_u32 = u32::try_from(s).ok()?;
    let num_buckets_u32 = u32::try_from(num_buckets).ok()?;
    let rem_slots_m = (u64::MAX / (num_slots_u32 as u64)).wrapping_add(1);

    let mut key_hx_lo = vec![0u64; n];
    let mut key_bucket = vec![0u32; n];
    let mut bucket_counts = vec![0u32; num_buckets];
    let mut starts = vec![0u32; num_buckets + 1];
    let mut write_pos = vec![0u32; num_buckets];
    let mut bucket_hashes = vec![0u64; n];
    let mut bucket_order = vec![0u32; num_buckets];
    let mut len_counts = Vec::<u32>::new();

    let mut pilots = vec![0u8; num_buckets];
    let mut taken = vec![0u8; s];
    let mut slot_owner = vec![NONE_BUCKET; s];
    let mut stack = BinaryHeap::<(usize, u32)>::new();
    let mut slots_tmp = Vec::<u32>::new();

    let mut seed_rng = SplitMix64::new(0x7074_7268_6173_6831);
    let max_evictions = 10usize.saturating_mul(s);

    'seed: for _ in 0..MAX_SEED_TRIES {
        let seed = seed_rng.next_u64();

        bucket_counts.fill(0);
        for i in 0..n {
            let (hx_lo, hx_hi) = hash_at(i, seed);
            let b = ptr_bucket(hx_hi, num_buckets_u32, bucket_fn_kind);
            key_hx_lo[i] = hx_lo;
            key_bucket[i] = b as u32;
            bucket_counts[b] += 1;
        }

        starts[0] = 0;
        let mut max_bucket_len = 0usize;
        for b in 0..num_buckets {
            let c = bucket_counts[b];
            starts[b + 1] = starts[b] + c;
            if (c as usize) > max_bucket_len {
                max_bucket_len = c as usize;
            }
        }

        write_pos.copy_from_slice(&starts[..num_buckets]);
        for i in 0..n {
            let b = key_bucket[i] as usize;
            let dst = write_pos[b] as usize;
            bucket_hashes[dst] = key_hx_lo[i];
            write_pos[b] = (dst + 1) as u32;
        }

        for b in 0..num_buckets {
            let start = starts[b] as usize;
            let end = starts[b + 1] as usize;
            if end - start >= 2 {
                let slice = &mut bucket_hashes[start..end];
                slice.sort_unstable();
                if slice.windows(2).any(|w| w[0] == w[1]) {
                    continue 'seed;
                }
            }
        }

        // O(n + B) counting sort of buckets in descending order of size.
        len_counts.clear();
        len_counts.resize(max_bucket_len + 1, 0);
        for &c in &bucket_counts {
            len_counts[c as usize] += 1;
        }
        let mut acc = 0u32;
        for l in (0..=max_bucket_len).rev() {
            let cnt = len_counts[l];
            len_counts[l] = acc;
            acc += cnt;
        }
        for (b, &c) in bucket_counts.iter().enumerate() {
            let l = c as usize;
            let dst = len_counts[l] as usize;
            bucket_order[dst] = b as u32;
            len_counts[l] = (dst + 1) as u32;
        }

        pilots.fill(0);
        taken.fill(0);
        slot_owner.fill(NONE_BUCKET);
        if slots_tmp.capacity() < max_bucket_len {
            slots_tmp.reserve(max_bucket_len - slots_tmp.capacity());
        }

        let mut recent_buf = [NONE_BUCKET; 16];
        let recent_len = (num_buckets / 4).min(16);
        let recent = &mut recent_buf[..recent_len];
        let mut evict_rng = SplitMix64::new(seed ^ 0xd1b5_4a32_d192_ed03);

        for &new_b in &bucket_order {
            let new_b_u = new_b as usize;
            let new_start = starts[new_b_u] as usize;
            let new_end = starts[new_b_u + 1] as usize;
            let new_b_len = new_end - new_start;
            if new_b_len == 0 {
                break;
            }

            let mut evictions = 0usize;
            stack.clear();
            stack.push((new_b_len, new_b));
            recent.fill(NONE_BUCKET);
            let mut recent_idx = 0usize;
            if !recent.is_empty() {
                recent[0] = new_b;
            }

            'b: while let Some((_b_len, b)) = stack.pop() {
                if evictions >= max_evictions {
                    continue 'seed;
                }

                let b_u = b as usize;
                let b_start = starts[b_u] as usize;
                let b_end = starts[b_u + 1] as usize;
                let bucket = &bucket_hashes[b_start..b_end];

                if let Some((pilot, hp)) =
                    find_pilot(bucket, seed, rem_slots_m, num_slots_u32, &mut taken)
                {
                    pilots[b_u] = pilot;
                    for &hx_lo in bucket {
                        let slot = ptr_slot(hx_lo, hp, rem_slots_m, num_slots_u32);
                        debug_assert!(slot < slot_owner.len());
                        // SAFETY: `ptr_slot` always returns `< num_slots == slot_owner.len()`.
                        unsafe {
                            *slot_owner.get_unchecked_mut(slot) = b;
                        }
                    }
                    continue 'b;
                }

                let p0 = evict_rng.next_u8();
                let mut best_score = usize::MAX;
                let mut best_pilot = 0u8;
                let mut found_best = false;

                'p: for delta in 0u16..256 {
                    let pilot = p0.wrapping_add(delta as u8);
                    let hp = ptr_pilot_hash(pilot, seed);
                    let mut collision_score = 0usize;

                    for &hx_lo in bucket {
                        let slot = ptr_slot(hx_lo, hp, rem_slots_m, num_slots_u32);
                        debug_assert!(slot < slot_owner.len());
                        // SAFETY: `ptr_slot` always returns `< num_slots == slot_owner.len()`.
                        let owner = unsafe { *slot_owner.get_unchecked(slot) };
                        if owner == NONE_BUCKET {
                            continue;
                        }
                        if recent.contains(&owner) {
                            continue 'p;
                        }
                        let owner_u = owner as usize;
                        let owner_len = (starts[owner_u + 1] - starts[owner_u]) as usize;
                        collision_score += owner_len * owner_len;
                        if collision_score >= best_score {
                            continue 'p;
                        }
                    }

                    if !has_duplicate_slots(bucket, hp, rem_slots_m, num_slots_u32, &mut slots_tmp)
                    {
                        best_score = collision_score;
                        best_pilot = pilot;
                        found_best = true;
                        if collision_score == new_b_len * new_b_len {
                            break 'p;
                        }
                    }
                }

                if !found_best {
                    continue 'seed;
                }

                pilots[b_u] = best_pilot;
                let hp = ptr_pilot_hash(best_pilot, seed);

                for &hx_lo in bucket {
                    let slot = ptr_slot(hx_lo, hp, rem_slots_m, num_slots_u32);
                    debug_assert!(slot < slot_owner.len());
                    // SAFETY: `ptr_slot` always returns `< num_slots == slot_owner.len()`.
                    let b2 = unsafe { *slot_owner.get_unchecked(slot) };
                    if b2 != NONE_BUCKET {
                        debug_assert_ne!(b2, b);
                        let b2_u = b2 as usize;
                        let b2_start = starts[b2_u] as usize;
                        let b2_end = starts[b2_u + 1] as usize;
                        stack.push((b2_end - b2_start, b2));
                        evictions += 1;

                        let hp2 = ptr_pilot_hash(pilots[b2_u], seed);
                        for &hx2 in &bucket_hashes[b2_start..b2_end] {
                            let s2 = ptr_slot(hx2, hp2, rem_slots_m, num_slots_u32);
                            debug_assert!(s2 < slot_owner.len());
                            // SAFETY: `ptr_slot` always returns `< num_slots`.
                            unsafe {
                                *slot_owner.get_unchecked_mut(s2) = NONE_BUCKET;
                                *taken.get_unchecked_mut(s2) = 0;
                            }
                        }
                    }
                    // SAFETY: `ptr_slot` always returns `< num_slots`.
                    unsafe {
                        *slot_owner.get_unchecked_mut(slot) = b;
                        *taken.get_unchecked_mut(slot) = 1;
                    }
                }

                if !recent.is_empty() {
                    recent_idx = (recent_idx + 1) % recent.len();
                    recent[recent_idx] = b;
                }
            }
        }

        debug_assert_eq!(taken.iter().map(|&t| t as usize).sum::<usize>(), n);

        let mut key_slots = Vec::with_capacity(n);
        for i in 0..n {
            let b = key_bucket[i] as usize;
            let pilot = pilots[b];
            let slot = ptr_slot(
                key_hx_lo[i],
                ptr_pilot_hash(pilot, seed),
                rem_slots_m,
                num_slots_u32,
            );
            debug_assert!(slot < s);
            debug_assert_eq!(taken[slot], 1);
            key_slots.push(slot as u32);
        }

        return Some(BuiltPtrHash {
            seed,
            rem_slots_m,
            num_buckets: num_buckets_u32,
            num_slots: num_slots_u32,
            bucket_fn_kind,
            pilots,
            key_slots,
        });
    }

    None
}

#[inline]
fn find_pilot(
    bucket: &[u64],
    seed: u64,
    rem_slots_m: u64,
    num_slots: u32,
    taken: &mut [u8],
) -> Option<(u8, u64)> {
    match bucket.len() {
        1 => find_pilot_fixed::<1>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        2 => find_pilot_fixed::<2>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        3 => find_pilot_fixed::<3>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        4 => find_pilot_fixed::<4>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        5 => find_pilot_fixed::<5>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        6 => find_pilot_fixed::<6>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        7 => find_pilot_fixed::<7>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        8 => find_pilot_fixed::<8>(
            bucket.try_into().unwrap(),
            seed,
            rem_slots_m,
            num_slots,
            taken,
        ),
        _ => find_pilot_slice(bucket, seed, rem_slots_m, num_slots, taken),
    }
}

#[inline]
fn find_pilot_fixed<const L: usize>(
    bucket: &[u64; L],
    seed: u64,
    rem_slots_m: u64,
    num_slots: u32,
    taken: &mut [u8],
) -> Option<(u8, u64)> {
    find_pilot_slice(bucket.as_slice(), seed, rem_slots_m, num_slots, taken)
}

#[inline(always)]
fn find_pilot_slice(
    bucket: &[u64],
    seed: u64,
    rem_slots_m: u64,
    num_slots: u32,
    taken: &mut [u8],
) -> Option<(u8, u64)> {
    let r = bucket.len() & !3;
    'p: for p in 0u16..256 {
        let pilot = p as u8;
        let hp = ptr_pilot_hash(pilot, seed);

        let mut i = 0usize;
        while i < r {
            // SAFETY: `i + 3 < r <= bucket.len()`, and `ptr_slot` always returns
            // `< num_slots == taken.len()`.
            let checks: [u8; 4] = unsafe {
                let s0 = ptr_slot(*bucket.get_unchecked(i), hp, rem_slots_m, num_slots);
                let s1 = ptr_slot(*bucket.get_unchecked(i + 1), hp, rem_slots_m, num_slots);
                let s2 = ptr_slot(*bucket.get_unchecked(i + 2), hp, rem_slots_m, num_slots);
                let s3 = ptr_slot(*bucket.get_unchecked(i + 3), hp, rem_slots_m, num_slots);
                [
                    *taken.get_unchecked(s0),
                    *taken.get_unchecked(s1),
                    *taken.get_unchecked(s2),
                    *taken.get_unchecked(s3),
                ]
            };
            if (checks[0] | checks[1] | checks[2] | checks[3]) != 0 {
                continue 'p;
            }
            i += 4;
        }

        let mut bad = 0u8;
        for &hx_lo in &bucket[r..] {
            let s = ptr_slot(hx_lo, hp, rem_slots_m, num_slots);
            debug_assert!(s < taken.len());
            // SAFETY: `ptr_slot` always returns `< num_slots == taken.len()`.
            bad |= unsafe { *taken.get_unchecked(s) };
        }
        if bad != 0 {
            continue 'p;
        }

        if try_take_pilot(bucket, hp, rem_slots_m, num_slots, taken) {
            return Some((pilot, hp));
        }
    }
    None
}

#[inline]
fn try_take_pilot(
    bucket: &[u64],
    hp: u64,
    rem_slots_m: u64,
    num_slots: u32,
    taken: &mut [u8],
) -> bool {
    for (i, &hx_lo) in bucket.iter().enumerate() {
        let slot = ptr_slot(hx_lo, hp, rem_slots_m, num_slots);
        debug_assert!(slot < taken.len());
        // SAFETY: `ptr_slot` always returns `< num_slots == taken.len()`.
        let already_taken = unsafe { *taken.get_unchecked(slot) } != 0;
        if already_taken {
            for &prev_hx in &bucket[..i] {
                let prev_slot = ptr_slot(prev_hx, hp, rem_slots_m, num_slots);
                // SAFETY: `ptr_slot` always returns `< num_slots == taken.len()`.
                unsafe {
                    *taken.get_unchecked_mut(prev_slot) = 0;
                }
            }
            return false;
        }
        // SAFETY: `ptr_slot` always returns `< num_slots == taken.len()`.
        unsafe {
            *taken.get_unchecked_mut(slot) = 1;
        }
    }
    true
}

#[inline]
fn has_duplicate_slots(
    bucket: &[u64],
    hp: u64,
    rem_slots_m: u64,
    num_slots: u32,
    slots_tmp: &mut Vec<u32>,
) -> bool {
    match bucket.len() {
        0 | 1 => false,
        2 => {
            ptr_slot(bucket[0], hp, rem_slots_m, num_slots)
                == ptr_slot(bucket[1], hp, rem_slots_m, num_slots)
        }
        _ => {
            slots_tmp.clear();
            for &hx_lo in bucket {
                slots_tmp.push(ptr_slot(hx_lo, hp, rem_slots_m, num_slots) as u32);
            }
            slots_tmp.sort_unstable();
            slots_tmp.windows(2).any(|w| w[0] == w[1])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{ModeTag, host_platform};

    const SIZES: [usize; 9] = [0, 1, 2, 5, 17, 64, 500, 5009, 18000];

    fn make_slab_and_meta(built: &BuiltPtrHash) -> (AlignedSlab, PtrHashMeta) {
        let mut builder = BytecodeBuilder::new(ModeTag::Block, host_platform());
        let meta = write_ptrhash_meta(&mut builder, built);
        let meta_off = builder.push_pod(&meta);
        let slab = builder.finish(meta_off.raw_offset());
        let loaded = *slab.get_pod(meta_off).unwrap();
        (slab, loaded)
    }

    #[test]
    fn ptrhash_u64_bijection_and_negative_queries() {
        for &n in &SIZES {
            let mut rng = SplitMix64::new(0x1234_5678_9abc_def0 ^ (n as u64));
            let keys: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();

            let built = build_ptrhash_u64(&keys).expect("u64 PtrHash build must succeed");
            assert_eq!(built.key_slots.len(), n);

            if n == 0 {
                assert_eq!(built.num_slots, 0);
                assert_eq!(built.num_buckets, 0);
            } else {
                assert!(built.num_slots as usize > n);
                assert_ne!(built.num_slots % 2, 0);
                assert_ne!(built.num_slots % 3, 0);
                assert_eq!(built.num_buckets & 1, 1);
                let expected_kind = if n <= 16_384 {
                    BUCKET_FN_LINEAR
                } else {
                    BUCKET_FN_CUBIC_EPS
                };
                assert_eq!(built.bucket_fn_kind, expected_kind);
            }

            let (slab, meta) = make_slab_and_meta(&built);
            let view = PtrHashView::new(&slab, &meta, built.bucket_fn_kind);
            assert_eq!(view.is_empty(), n == 0);

            if n > 0 {
                let mut seen = vec![false; built.num_slots as usize];
                for (i, &k) in keys.iter().enumerate() {
                    let slot = view.index_u64(k);
                    assert!(slot < built.num_slots as usize);
                    assert_eq!(slot, built.key_slots[i] as usize);
                    assert!(!seen[slot], "duplicate slot {slot} at n={n}");
                    seen[slot] = true;
                }
            }

            for _ in 0..20_000 {
                let neg_key = rng.next_u64() ^ 0xa5a5_5a5a_f0f0_0f0f;
                let slot = view.index_u64(neg_key);
                if n == 0 {
                    assert_eq!(slot, 0);
                } else {
                    assert!(slot < built.num_slots as usize);
                }
            }
        }
    }

    #[test]
    fn ptrhash_u128_bijection_batch_and_negative_queries() {
        for &n in &SIZES {
            let mut rng = SplitMix64::new(0xfedc_ba98_7654_3210 ^ (n as u64));
            let keys: Vec<(u64, u64)> = (0..n).map(|_| (rng.next_u64(), rng.next_u64())).collect();

            let built = build_ptrhash_u128(&keys).expect("u128 PtrHash build must succeed");
            assert_eq!(built.key_slots.len(), n);

            let (slab, meta) = make_slab_and_meta(&built);
            let view = PtrHashView::new(&slab, &meta, built.bucket_fn_kind);

            if n > 0 {
                let mut seen = vec![false; built.num_slots as usize];
                for (i, &(w0, w1)) in keys.iter().enumerate() {
                    let slot = view.index_u128(w0, w1);
                    assert!(slot < built.num_slots as usize);
                    assert_eq!(slot, built.key_slots[i] as usize);
                    assert!(!seen[slot], "duplicate slot {slot} at n={n}");
                    seen[slot] = true;
                }

                for batch in keys.as_chunks::<8>().0 {
                    let slots = view.index_batch_u128(batch);
                    for (j, &(bw0, bw1)) in batch.iter().enumerate() {
                        assert_eq!(slots[j], view.index_u128(bw0, bw1));
                    }
                }
            } else {
                let batch = [(1u64, 2u64); 4];
                assert_eq!(view.index_batch_u128(&batch), [0usize; 4]);
            }

            for _ in 0..20_000 {
                let w0 = rng.next_u64() ^ 0x55aa_55aa_55aa_55aa;
                let w1 = rng.next_u64() ^ 0xaa55_aa55_aa55_aa55;
                let slot = view.index_u128(w0, w1);
                if n == 0 {
                    assert_eq!(slot, 0);
                } else {
                    assert!(slot < built.num_slots as usize);
                }
            }
        }
    }

    #[test]
    fn small_n_sweep_and_duplicate_rejection() {
        for n in 1..=100 {
            let keys: Vec<u64> = (0..n as u64).collect();
            let built =
                build_ptrhash_u64(&keys).unwrap_or_else(|| panic!("failed for small n={n}"));
            let (slab, meta) = make_slab_and_meta(&built);
            let view = PtrHashView::new(&slab, &meta, built.bucket_fn_kind);
            let mut seen = vec![false; built.num_slots as usize];
            for (i, &k) in keys.iter().enumerate() {
                let slot = view.index_u64(k);
                assert_eq!(slot, built.key_slots[i] as usize);
                assert!(!seen[slot]);
                seen[slot] = true;
            }
        }

        assert!(build_ptrhash_u64(&[10, 20, 10]).is_none());
        assert!(build_ptrhash_u128(&[(1, 2), (3, 4), (1, 2)]).is_none());
    }
}
