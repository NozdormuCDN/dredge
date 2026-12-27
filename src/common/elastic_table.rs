//! Elastic Hashing zero-reordering open-addressing map and lock-free concurrent set.
//!
//! Implements the layered subarray decomposition, 2D-to-1D bit-interleaving injection,
//! and non-greedy dynamic probe truncation of Farach-Colton, Krapivin & Kuszmaul (2025),
//! *"Optimal Bounds for Open Addressing Without Reordering"*, Section 3 (Elastic Hashing).

use core::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};

/// Default target vacancy lower bound $\delta = 0.05$ (supports up to 95% effective load).
pub const DEFAULT_DELTA: f64 = 0.05;

/// Minimum supported vacancy parameter $\delta$.
pub const MIN_DELTA: f64 = 0.02;

/// Maximum supported vacancy parameter $\delta$.
pub const MAX_DELTA: f64 = 0.25;

/// Minimum slot count per geometric level $A_l$.
pub const MIN_LEVEL_LEN: usize = 16;

/// Seed XORed prior to bijective mixing so `key = 0` maps to a non-zero encoded word.
const KEY_MIX_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const PHI_MIX_CONST: u64 = 0x9E37_79B9_7F4A_7C15;

/// Inline 64-bit slot metadata bit layout for [`ElasticU64Map`]:
/// - Bit `0`: occupied flag (`0` = empty, `1` = valid key/value present).
/// - Bits `1..=16`: 16-bit key hash fingerprint for fast mismatch filtering.
/// - Bits `17..=37`: 21-bit 2-hash target-level routing Bloom filter anchored at $A_0$.
/// - Bits `38..=63`: 26-bit 2-hash intra-level probe continuation Bloom filter.
const TAG_OCCUPIED: u64 = 1;
const FP_SHIFT: u32 = 1;
const FP_MASK: u64 = 0xFFFF;
const LVL_BLOOM_BASE: u64 = 17;
const LVL_BLOOM_BITS: u64 = 21;
const STEP_BLOOM_BASE: u64 = 38;
const STEP_BLOOM_BITS: u64 = 26;

/// Spreads the 32 bits of `x` into even bit positions `0, 2, 4, ..., 62` of a `u64`.
#[inline]
const fn spread_bits_u32(x: u32) -> u64 {
    let mut v = x as u64;
    v = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF;
    v = (v | (v << 8)) & 0x00FF_00FF_00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333_3333_3333;
    v = (v | (v << 1)) & 0x5555_5555_5555_5555;
    v
}

/// 2D-to-1D Morton bit-interleaving injection $\phi(i, j)$ (Farach-Colton, Krapivin &
/// Kuszmaul 2025, Section 3, Lemma 1).
///
/// Places the binary bits of `i + 1` in even bit positions and the binary bits of `j`
/// in odd bit positions. For all `i < u32::MAX` and `j <= u32::MAX`, the mapping is
/// strictly increasing in `j` for fixed `i`, strictly increasing in `i` for fixed `j`,
/// always non-zero, and pairwise injective.
#[inline]
pub const fn phi_interleave(i: u32, j: u32) -> u64 {
    spread_bits_u32(i.saturating_add(1)) | (spread_bits_u32(j) << 1)
}

/// Bijective 64-bit Stafford Mix13 finalizer over $\mathbb{Z}/2^{64}\mathbb{Z}$.
#[inline]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Computes the bijective 64-bit hash of `key`.
///
/// Because `mix64` is a bijection on `u64`, distinct keys never collide in `hash_key`,
/// and `key = KEY_MIX_SEED` is the unique `u64` input that maps to `0`.
#[inline]
pub const fn hash_key(key: u64) -> u64 {
    mix64(key ^ KEY_MIX_SEED)
}

/// Maps `(key_hash, level_i, attempt_j)` to a slot in `0..level_len` using $\phi(i, j)$
/// and 128-bit `mul_high` (`FastReduce`).
#[inline]
pub const fn probe_slot(key_hash: u64, level_i: u32, attempt_j: u32, level_len: usize) -> usize {
    if level_len <= 1 {
        return 0;
    }
    let phi = phi_interleave(level_i, attempt_j);
    let h = mix64(key_hash ^ phi.wrapping_mul(PHI_MIX_CONST));
    ((h as u128 * level_len as u128) >> 64) as usize
}

/// Integer-only non-greedy dynamic probe budget $f(\epsilon_1)$ (Farach-Colton, Krapivin
/// & Kuszmaul 2025, Section 3).
///
/// Approximates $\lceil \log_2(\epsilon_1^{-1}) \rceil$ via `ilog2` without floating-point
/// arithmetic, bounding probes in subarray $A_i$ before non-greedily advancing to $A_{i+1}$.
#[inline]
pub fn probe_budget(free_slots: usize, level_cap: usize, log_inv_delta: u32) -> u32 {
    let lg_eps = (level_cap / free_slots.max(1)).max(1).ilog2() + 1;
    let c = 4u32;
    c * (lg_eps * lg_eps).min(log_inv_delta).max(1)
}

#[inline]
const fn key_fingerprint_bits(key_hash: u64) -> u64 {
    ((key_hash >> 48) & FP_MASK) << FP_SHIFT
}

#[inline]
const fn level_routing_bloom(key_hash: u64, target_level: usize) -> u64 {
    let h = mix64(
        key_hash ^ ((target_level as u64).wrapping_add(0x9E37)).wrapping_mul(0xBF58_476D_1CE4_E5B9),
    );
    let b1 = LVL_BLOOM_BASE + (h % LVL_BLOOM_BITS);
    let b2 = LVL_BLOOM_BASE + ((h >> 16) % LVL_BLOOM_BITS);
    (1u64 << b1) | (1u64 << b2)
}

#[inline]
const fn step_continuation_bloom(key_hash: u64, attempt_j: u32) -> u64 {
    let h = mix64(
        key_hash ^ ((attempt_j as u64).wrapping_add(0x517C_C1B7)).wrapping_mul(PHI_MIX_CONST),
    );
    let b1 = STEP_BLOOM_BASE + (h % STEP_BLOOM_BITS);
    let b2 = STEP_BLOOM_BASE + ((h >> 16) % STEP_BLOOM_BITS);
    (1u64 << b1) | (1u64 << b2)
}

/// Static geometric subarray partition $A_0, A_1, \dots, A_{L-1}$ shared by
/// [`ElasticU64Map`] and [`AtomicElasticSet`].
#[derive(Clone, Debug)]
struct ElasticLayout {
    capacity: usize,
    total_slots: usize,
    log_inv_delta: u32,
    level_offsets: Box<[usize]>,
    level_caps: Box<[usize]>,
    /// Precomputed $\lfloor |A_l| \cdot (\delta / 2) \rfloor$ so $\epsilon_1 \le \delta / 2$
    /// reduces to a pure integer comparison `free_slots <= min_free_thresholds[l]`.
    min_free_thresholds: Box<[u32]>,
}

impl ElasticLayout {
    fn from_capacity_and_delta(capacity: usize, delta: f64) -> Self {
        let clamped_delta = delta.clamp(MIN_DELTA, MAX_DELTA);
        let eff_cap = capacity.max(1);
        let target_slots = ((eff_cap as f64) / (1.0 - clamped_delta)).ceil() as usize;
        Self::build(eff_cap, target_slots.max(MIN_LEVEL_LEN), clamped_delta)
    }

    fn from_total_slots(total_slots: usize, delta: f64) -> Self {
        let clamped_delta = delta.clamp(MIN_DELTA, MAX_DELTA);
        let s_total = total_slots.max(MIN_LEVEL_LEN);
        let eff_cap = ((s_total as f64) * (1.0 - clamped_delta)).floor() as usize;
        Self::build(eff_cap.max(1), s_total, clamped_delta)
    }

    fn build(capacity: usize, s_total: usize, delta: f64) -> Self {
        let inv_delta = (1.0 / delta).ceil() as u32;
        let log_inv_delta = inv_delta.max(2).ilog2();

        let mut offsets = Vec::with_capacity(12);
        let mut caps = Vec::with_capacity(12);
        let mut thresholds = Vec::with_capacity(12);

        let mut rem = s_total;
        let mut offset = 0usize;
        let mut cur = ((s_total as f64) * 0.53).ceil() as usize;

        while rem > 0 {
            let mut take = cur.max(MIN_LEVEL_LEN).min(rem);
            if rem - take > 0 && rem - take < MIN_LEVEL_LEN {
                take = rem;
            }
            let min_free = ((take as f64) * (delta * 0.5)).floor() as u32;
            offsets.push(offset);
            caps.push(take);
            thresholds.push(min_free);
            offset += take;
            rem -= take;
            cur = (cur / 2).max(MIN_LEVEL_LEN);
        }

        Self {
            capacity,
            total_slots: offset,
            log_inv_delta,
            level_offsets: offsets.into_boxed_slice(),
            level_caps: caps.into_boxed_slice(),
            min_free_thresholds: thresholds.into_boxed_slice(),
        }
    }

    #[inline]
    fn num_levels(&self) -> usize {
        self.level_caps.len()
    }
}

/// Single-threaded high-load open-addressing hash map (`u64 -> V`) without element
/// reordering (Farach-Colton, Krapivin & Kuszmaul 2025, Section 3).
///
/// Once a key is inserted at physical index `abs_slot`, it never moves for the lifetime
/// of the table (until [`clear`](Self::clear)), guaranteeing stable external slot
/// references while achieving $O(1)$ amortized positive query probes and
/// $O(\log \delta^{-1})$ worst-case expected probe depth up to $1 - \delta$ load.
#[derive(Clone, Debug)]
pub struct ElasticU64Map<V: Copy> {
    layout: ElasticLayout,
    tags: Box<[u64]>,
    keys: Box<[u64]>,
    vals: Box<[Option<V>]>,
    level_used: Vec<u32>,
    max_probe_used: Vec<u32>,
    active_level: usize,
    max_populated_level: usize,
    len: usize,
}

impl<V: Copy> ElasticU64Map<V> {
    /// Creates an [`ElasticU64Map`] sized for `capacity` keys with default $\delta = 0.05$.
    pub fn new(capacity: usize) -> Self {
        Self::with_capacity(capacity)
    }

    /// Creates an [`ElasticU64Map`] sized for `capacity` keys with default $\delta = 0.05$.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_delta(capacity, DEFAULT_DELTA)
    }

    /// Creates an [`ElasticU64Map`] sized for `capacity` keys with target vacancy
    /// floor `delta` clamped to `[0.02, 0.25]`.
    pub fn with_capacity_and_delta(capacity: usize, delta: f64) -> Self {
        Self::from_layout(ElasticLayout::from_capacity_and_delta(capacity, delta))
    }

    /// Creates an [`ElasticU64Map`] with an explicit physical slot budget `total_slots`
    /// and target vacancy floor `delta` clamped to `[0.02, 0.25]`.
    pub fn with_total_slots(total_slots: usize, delta: f64) -> Self {
        Self::from_layout(ElasticLayout::from_total_slots(total_slots, delta))
    }

    fn from_layout(layout: ElasticLayout) -> Self {
        let total = layout.total_slots;
        let num_levels = layout.num_levels();
        Self {
            layout,
            tags: vec![0u64; total].into_boxed_slice(),
            keys: vec![0u64; total].into_boxed_slice(),
            vals: vec![None; total].into_boxed_slice(),
            level_used: vec![0u32; num_levels],
            max_probe_used: vec![0u32; num_levels],
            active_level: 0,
            max_populated_level: 0,
            len: 0,
        }
    }

    /// Returns the number of stored key-value pairs.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the map contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the design key capacity at target load $1 - \delta$.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.layout.capacity
    }

    /// Returns the total physical slot count $\sum_{l=0}^{L-1} |A_l|$.
    #[inline]
    pub fn total_slots(&self) -> usize {
        self.layout.total_slots
    }

    /// Returns the current physical slot occupancy ratio `len / total_slots`.
    #[inline]
    pub fn load_factor(&self) -> f64 {
        self.len as f64 / self.layout.total_slots as f64
    }

    /// Returns the number of geometric levels $L$.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.layout.num_levels()
    }

    /// Returns the current active insertion batch level index.
    #[inline]
    pub fn active_level(&self) -> usize {
        self.active_level
    }

    /// Returns the highest level index that currently holds at least one element.
    #[inline]
    pub fn max_populated_level(&self) -> usize {
        self.max_populated_level
    }

    /// Returns per-level slot capacities $|A_0|, \dots, |A_{L-1}|$.
    #[inline]
    pub fn level_caps(&self) -> &[usize] {
        &self.layout.level_caps
    }

    /// Returns per-level occupied slot counts.
    #[inline]
    pub fn level_used(&self) -> &[u32] {
        &self.level_used
    }

    /// Returns per-level maximum insertion probe depths recorded so far.
    #[inline]
    pub fn max_probe_used(&self) -> &[u32] {
        &self.max_probe_used
    }

    /// Inspects the entry stored at a physical `abs_slot` returned by [`insert`](Self::insert).
    #[inline]
    pub fn slot_entry(&self, abs_slot: usize) -> Option<(u64, &V)> {
        if abs_slot >= self.layout.total_slots || (self.tags[abs_slot] & TAG_OCCUPIED) == 0 {
            return None;
        }
        self.vals[abs_slot]
            .as_ref()
            .map(|v| (self.keys[abs_slot], v))
    }

    /// Resets the map in-place with zero heap allocations.
    pub fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        self.tags.fill(0);
        self.level_used.fill(0);
        self.max_probe_used.fill(0);
        self.active_level = 0;
        self.max_populated_level = 0;
        self.len = 0;
    }

    /// Internal lookup returning `(Option<abs_slot>, probes_performed)`.
    #[inline]
    fn find_slot_with_probes(&self, key: u64) -> (Option<usize>, u32) {
        if self.len == 0 {
            return (None, 0);
        }

        let key_hash = hash_key(key);
        let fp_bits = key_fingerprint_bits(key_hash);
        let expected_low = TAG_OCCUPIED | fp_bits;
        let low_mask = TAG_OCCUPIED | (FP_MASK << FP_SHIFT);

        let mut probes = 0u32;
        let mut t0_anchor = 0u64;

        for l in 0..=self.max_populated_level {
            let max_p = self.max_probe_used[l];
            let base = self.layout.level_offsets[l];
            let cap = self.layout.level_caps[l];

            if max_p == 0 {
                if l == 0 && self.max_populated_level > 0 {
                    probes += 1;
                    let s0 = probe_slot(key_hash, 0, 0, cap);
                    t0_anchor = self.tags[base + s0];
                }
                continue;
            }

            if l > 0 {
                let lb = level_routing_bloom(key_hash, l);
                if (t0_anchor & lb) != lb {
                    continue;
                }
            }

            for j in 0..max_p {
                probes += 1;
                let s = probe_slot(key_hash, l as u32, j, cap);
                let abs_slot = base + s;
                let tag = self.tags[abs_slot];

                if l == 0 && j == 0 {
                    t0_anchor = tag;
                }

                if (tag & low_mask) == expected_low && self.keys[abs_slot] == key {
                    return (Some(abs_slot), probes);
                }

                if (tag & TAG_OCCUPIED) == 0 {
                    break;
                }

                let sb = step_continuation_bloom(key_hash, j);
                if (tag & sb) != sb {
                    break;
                }
            }
        }

        (None, probes)
    }

    /// Looks up `key` without modifying the table.
    #[inline]
    pub fn get(&self, key: u64) -> Option<&V> {
        let (slot, _) = self.find_slot_with_probes(key);
        slot.and_then(|abs| self.vals[abs].as_ref())
    }

    /// Looks up a mutable reference to the value associated with `key`.
    #[inline]
    pub fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let (slot, _) = self.find_slot_with_probes(key);
        slot.and_then(|abs| self.vals[abs].as_mut())
    }

    /// Looks up `key` and returns `(value_ref, probe_count)` for probe complexity auditing.
    #[inline]
    pub fn get_with_probes(&self, key: u64) -> (Option<&V>, u32) {
        let (slot, probes) = self.find_slot_with_probes(key);
        (slot.and_then(|abs| self.vals[abs].as_ref()), probes)
    }

    /// Returns `true` if `key` is present in the map.
    #[inline]
    pub fn contains_key(&self, key: u64) -> bool {
        self.find_slot_with_probes(key).0.is_some()
    }

    /// Advances `active_level` whenever $\epsilon_1 \le \delta / 2$ and $\epsilon_2 \le 0.25$.
    #[inline]
    fn advance_active_level_if_ready(&mut self) {
        let num_levels = self.layout.num_levels();
        while self.active_level + 1 < num_levels {
            let i = self.active_level;
            let cap1 = self.layout.level_caps[i];
            let free1 = cap1.saturating_sub(self.level_used[i] as usize);
            let eps1_exhausted = free1 <= self.layout.min_free_thresholds[i] as usize;

            let cap2 = self.layout.level_caps[i + 1];
            let free2 = cap2.saturating_sub(self.level_used[i + 1] as usize);
            let eps2_le_quarter = free2 * 4 <= cap2;

            if eps1_exhausted && eps2_le_quarter {
                self.active_level += 1;
            } else {
                break;
            }
        }
    }

    /// Attempts to place a new key into subarray `level_i` within `budget` probes.
    #[inline]
    fn try_place_in_level(
        &mut self,
        key: u64,
        val: V,
        key_hash: u64,
        level_i: usize,
        budget: u32,
    ) -> Option<usize> {
        let cap = self.layout.level_caps[level_i];
        if self.level_used[level_i] as usize >= cap {
            return None;
        }
        let base = self.layout.level_offsets[level_i];
        let fp_bits = key_fingerprint_bits(key_hash);

        for j in 0..budget {
            let s = probe_slot(key_hash, level_i as u32, j, cap);
            let abs_slot = base + s;
            if (self.tags[abs_slot] & TAG_OCCUPIED) == 0 {
                self.keys[abs_slot] = key;
                self.vals[abs_slot] = Some(val);
                self.tags[abs_slot] |= TAG_OCCUPIED | fp_bits;

                for pj in 0..j {
                    let ps = probe_slot(key_hash, level_i as u32, pj, cap);
                    self.tags[base + ps] |= step_continuation_bloom(key_hash, pj);
                }

                if level_i > 0 {
                    let s0 = probe_slot(key_hash, 0, 0, self.layout.level_caps[0]);
                    let abs0 = self.layout.level_offsets[0] + s0;
                    self.tags[abs0] |= level_routing_bloom(key_hash, level_i);
                }

                self.level_used[level_i] += 1;
                if j + 1 > self.max_probe_used[level_i] {
                    self.max_probe_used[level_i] = j + 1;
                }
                if level_i > self.max_populated_level {
                    self.max_populated_level = level_i;
                }
                self.len += 1;
                return Some(abs_slot);
            }
        }
        None
    }

    /// Non-greedy Elastic Hashing insertion.
    ///
    /// - If `key` already exists, updates its value in-place and returns
    ///   `Some((abs_slot, Some(old_val)))` without changing `abs_slot`.
    /// - Otherwise inserts `(key, val)` without moving any existing entry and returns
    ///   `Some((abs_slot, None))`, or `None` if all levels are saturated.
    pub fn insert(&mut self, key: u64, val: V) -> Option<(usize, Option<V>)> {
        if let (Some(existing_slot), _) = self.find_slot_with_probes(key) {
            let old = self.vals[existing_slot].replace(val);
            return Some((existing_slot, old));
        }

        if self.len >= self.layout.total_slots {
            return None;
        }

        self.advance_active_level_if_ready();

        let key_hash = hash_key(key);
        let num_levels = self.layout.num_levels();
        let i = self.active_level;

        if i + 1 < num_levels {
            let cap1 = self.layout.level_caps[i];
            let free1 = cap1.saturating_sub(self.level_used[i] as usize);
            let eps1_gt_half_delta = free1 > self.layout.min_free_thresholds[i] as usize;

            if eps1_gt_half_delta {
                let budget1 = probe_budget(free1, cap1, self.layout.log_inv_delta);
                if let Some(abs_slot) = self.try_place_in_level(key, val, key_hash, i, budget1) {
                    return Some((abs_slot, None));
                }
            }

            // Non-greedy leap into A_{i+1} (and deeper overflow levels if A_{i+1} is > 75% full).
            for nxt in (i + 1)..num_levels {
                let cap_n = self.layout.level_caps[nxt];
                let free_n = cap_n.saturating_sub(self.level_used[nxt] as usize);
                if free_n == 0 {
                    continue;
                }
                let budget_n = if nxt + 1 < num_levels {
                    probe_budget(free_n, cap_n, self.layout.log_inv_delta)
                } else {
                    (cap_n.saturating_mul(8).clamp(32, 1024)) as u32
                };
                if let Some(abs_slot) = self.try_place_in_level(key, val, key_hash, nxt, budget_n) {
                    return Some((abs_slot, None));
                }
            }
        } else {
            let cap_last = self.layout.level_caps[i];
            let budget_last = (cap_last.saturating_mul(8).clamp(32, 1024)) as u32;
            if let Some(abs_slot) = self.try_place_in_level(key, val, key_hash, i, budget_last) {
                return Some((abs_slot, None));
            }
        }

        None
    }
}

/// Lock-free `AtomicU64` CAS concurrent deduplication and state-residency set built on
/// Elastic Hashing (Farach-Colton, Krapivin & Kuszmaul 2025, Section 3).
///
/// - Maps every `u64` key via a 64-bit bijection onto `0..=u64::MAX`: `1..=u64::MAX` are
///   stored directly in `slots` (`0` = empty), while the single preimage mapping to `0` is
///   tracked in `has_raw_zero_mapped`, guaranteeing 100% coverage of the full `u64` domain.
/// - Performs lock-free `AcqRel` / `Acquire` atomic transitions without locks, element
///   relocation, or ABA hazards.
#[derive(Debug)]
pub struct AtomicElasticSet {
    layout: ElasticLayout,
    slots: Box<[AtomicU64]>,
    /// Per-slot primary-claim state (`0` = unclaimed, `1` = primary winner, `2` = secondary
    /// duplicate) resolving concurrent identical-key insertions across non-greedy levels.
    winner: Box<[AtomicU8]>,
    level_used: Box<[AtomicU32]>,
    max_probe_used: Box<[AtomicU32]>,
    active_level: AtomicUsize,
    len: AtomicUsize,
    has_raw_zero_mapped: AtomicBool,
}

impl AtomicElasticSet {
    /// Creates a lock-free [`AtomicElasticSet`] sized for `capacity` keys with default $\delta = 0.05$.
    pub fn new(capacity: usize) -> Self {
        Self::with_capacity(capacity)
    }

    /// Creates a lock-free [`AtomicElasticSet`] sized for `capacity` keys with default $\delta = 0.05$.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_delta(capacity, DEFAULT_DELTA)
    }

    /// Creates a lock-free [`AtomicElasticSet`] sized for `capacity` keys with target
    /// vacancy floor `delta` clamped to `[0.02, 0.25]`.
    pub fn with_capacity_and_delta(capacity: usize, delta: f64) -> Self {
        Self::from_layout(ElasticLayout::from_capacity_and_delta(capacity, delta))
    }

    /// Creates a lock-free [`AtomicElasticSet`] with an explicit total slot count.
    pub fn with_total_slots(total_slots: usize, delta: f64) -> Self {
        Self::from_layout(ElasticLayout::from_total_slots(total_slots, delta))
    }

    fn from_layout(layout: ElasticLayout) -> Self {
        let total = layout.total_slots;
        let num_levels = layout.num_levels();
        let slots = (0..total)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let winner = (0..total)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let level_used = (0..num_levels)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let max_probe_used = (0..num_levels)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            layout,
            slots,
            winner,
            level_used,
            max_probe_used,
            active_level: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            has_raw_zero_mapped: AtomicBool::new(false),
        }
    }

    /// Returns the exact count of unique keys currently stored in the set.
    #[inline]
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    /// Returns `true` if no keys are stored in the set.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the design key capacity at target load $1 - \delta$.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.layout.capacity
    }

    /// Returns the total physical `AtomicU64` slot count.
    #[inline]
    pub fn total_slots(&self) -> usize {
        self.layout.total_slots
    }

    /// Returns `true` if `key` is present in the set.
    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        let encoded = hash_key(key);
        if encoded == 0 {
            return self.has_raw_zero_mapped.load(Ordering::Acquire);
        }

        let num_levels = self.layout.num_levels();
        for l in 0..num_levels {
            let max_p = self.max_probe_used[l].load(Ordering::Acquire);
            if max_p == 0 {
                continue;
            }
            let base = self.layout.level_offsets[l];
            let cap = self.layout.level_caps[l];
            for j in 0..max_p {
                let s = probe_slot(encoded, l as u32, j, cap);
                let v = self.slots[base + s].load(Ordering::Acquire);
                if v == encoded {
                    return true;
                }
                if v == 0 {
                    break;
                }
            }
        }
        false
    }

    #[inline]
    fn advance_active_level_if_ready(&self) {
        let num_levels = self.layout.num_levels();
        loop {
            let cur = self.active_level.load(Ordering::Acquire);
            if cur + 1 >= num_levels {
                return;
            }
            let cap1 = self.layout.level_caps[cur];
            let used1 = self.level_used[cur].load(Ordering::Acquire) as usize;
            let free1 = cap1.saturating_sub(used1);
            if free1 > self.layout.min_free_thresholds[cur] as usize {
                return;
            }

            let cap2 = self.layout.level_caps[cur + 1];
            let used2 = self.level_used[cur + 1].load(Ordering::Acquire) as usize;
            let free2 = cap2.saturating_sub(used2);
            if free2 * 4 > cap2 {
                return;
            }

            let _ = self.active_level.compare_exchange(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Wait-free tie-breaker ensuring that if two threads concurrently place the same
    /// `encoded` key into distinct non-greedy levels/slots, strictly one thread claims
    /// primary insertion ownership (`true`) while all others return `false`.
    fn resolve_concurrent_winner(&self, encoded: u64, my_idx: usize) -> bool {
        fence(Ordering::SeqCst);

        let mut matches = [0usize; 16];
        let mut count = 0usize;
        let num_levels = self.layout.num_levels();

        'scan: for l in 0..num_levels {
            let max_p = self.max_probe_used[l].load(Ordering::Acquire);
            if max_p == 0 {
                continue;
            }
            let base = self.layout.level_offsets[l];
            let cap = self.layout.level_caps[l];
            for j in 0..max_p {
                let s = probe_slot(encoded, l as u32, j, cap);
                let idx = base + s;
                let v = self.slots[idx].load(Ordering::Acquire);
                if v == encoded {
                    if !matches[..count].contains(&idx) {
                        matches[count] = idx;
                        count += 1;
                        if count == matches.len() {
                            break 'scan;
                        }
                    }
                } else if v == 0 {
                    break;
                }
            }
        }

        if !matches[..count].contains(&my_idx) && count < matches.len() {
            matches[count] = my_idx;
            count += 1;
        }

        if count == 1 {
            if self.winner[my_idx]
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.len.fetch_add(1, Ordering::AcqRel);
                return true;
            }
            return false;
        }

        matches[..count].sort_unstable();
        for &idx in &matches[1..count] {
            match self.winner[idx].compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) | Err(2) => {}
                Err(_) => {
                    let _ = self.winner[matches[0]].compare_exchange(
                        0,
                        2,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    return false;
                }
            }
        }

        if self.winner[matches[0]]
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.len.fetch_add(1, Ordering::AcqRel);
            return true;
        }
        false
    }

    /// Lock-free concurrent insertion.
    ///
    /// Returns `true` iff `key` was newly inserted by this call, `false` if `key` was
    /// already present or if the set has reached physical capacity.
    pub fn insert(&self, key: u64) -> bool {
        let encoded = hash_key(key);
        if encoded == 0 {
            if !self.has_raw_zero_mapped.swap(true, Ordering::AcqRel) {
                self.len.fetch_add(1, Ordering::AcqRel);
                return true;
            }
            return false;
        }

        if self.contains(key) {
            return false;
        }

        self.advance_active_level_if_ready();

        let num_levels = self.layout.num_levels();
        let start_lvl = self.active_level.load(Ordering::Acquire);

        for l in start_lvl..num_levels {
            let cap = self.layout.level_caps[l];
            let used = self.level_used[l].load(Ordering::Acquire) as usize;
            if used >= cap {
                continue;
            }
            let free = cap - used;
            if l == start_lvl
                && l + 1 < num_levels
                && free <= self.layout.min_free_thresholds[l] as usize
            {
                continue;
            }

            let budget = if l + 1 < num_levels {
                probe_budget(free, cap, self.layout.log_inv_delta)
            } else {
                (cap.saturating_mul(8).clamp(32, 1024)) as u32
            };

            let base = self.layout.level_offsets[l];
            for j in 0..budget {
                let s = probe_slot(encoded, l as u32, j, cap);
                let abs_idx = base + s;

                let cur = self.slots[abs_idx].load(Ordering::Acquire);
                if cur == encoded {
                    return false;
                }
                if cur != 0 {
                    continue;
                }

                // Publish probe depth prior to CAS so concurrent readers cannot miss `abs_idx`.
                self.max_probe_used[l].fetch_max(j + 1, Ordering::AcqRel);

                match self.slots[abs_idx].compare_exchange(
                    0,
                    encoded,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        self.level_used[l].fetch_add(1, Ordering::AcqRel);
                        return self.resolve_concurrent_winner(encoded, abs_idx);
                    }
                    Err(actual) if actual == encoded => return false,
                    Err(_) => continue,
                }
            }
        }

        false
    }

    /// Resets all levels and atomic counters without reallocating backing storage.
    ///
    /// Callers should invoke `clear` between quiescent epochs (when no concurrent `insert`
    /// is in flight) to recycle the set with zero heap allocations.
    pub fn clear(&self) {
        self.has_raw_zero_mapped.store(false, Ordering::Release);
        for w in &self.winner {
            w.store(0, Ordering::Release);
        }
        for s in &self.slots {
            s.store(0, Ordering::Release);
        }
        for u in &self.level_used {
            u.store(0, Ordering::Release);
        }
        for m in &self.max_probe_used {
            m.store(0, Ordering::Release);
        }
        self.active_level.store(0, Ordering::Release);
        self.len.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Barrier;

    #[test]
    fn test_phi_interleave_injectivity_and_monotonicity() {
        let mut seen = HashSet::with_capacity(128 * 256);
        for i in 0..128u32 {
            let mut prev_j = 0u64;
            for j in 0..256u32 {
                let val = phi_interleave(i, j);
                assert!(val > 0, "phi_interleave must always be non-zero");
                if j > 0 {
                    assert!(
                        val > prev_j,
                        "phi_interleave must strictly increase with j (i={i}, j={j})"
                    );
                }
                prev_j = val;
                assert!(
                    seen.insert(val),
                    "phi_interleave collision at (i={i}, j={j}) -> {val}"
                );
            }
        }

        for j in [0u32, 1, 7, 64, 1024, u32::MAX] {
            let mut prev_i = 0u64;
            for i in 0..256u32 {
                let val = phi_interleave(i, j);
                if i > 0 {
                    assert!(
                        val > prev_i,
                        "phi_interleave must strictly increase with i (i={i}, j={j})"
                    );
                }
                prev_i = val;
            }
        }
    }

    #[test]
    fn test_elastic_u64_map_high_load_94_percent_zero_reordering() {
        const NUM_KEYS: usize = 15_000;
        // 15,000 / 15,950 = 94.04% physical slot occupancy.
        let mut map = ElasticU64Map::<u64>::with_total_slots(15_950, DEFAULT_DELTA);
        let mut recorded = Vec::with_capacity(NUM_KEYS);

        for idx in 0..NUM_KEYS {
            let key = match idx {
                0 => 0u64,
                1 => u64::MAX,
                2 => KEY_MIX_SEED,
                _ => (idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA5A5_5A5A_F0F0_0F0F,
            };
            let val = (idx as u64) * 7 + 3;
            let (abs_slot, old) = map
                .insert(key, val)
                .unwrap_or_else(|| panic!("insert failed at idx={idx}, key={key}"));
            assert!(old.is_none(), "unexpected duplicate key at idx={idx}");
            recorded.push((key, val, abs_slot));
        }

        assert_eq!(map.len(), NUM_KEYS);
        assert!(
            map.load_factor() >= 0.94,
            "expected >= 94% physical load, got {:.4}",
            map.load_factor()
        );

        // 1) Verify zero reordering: every recorded physical `abs_slot` still holds its exact key & value.
        for &(key, expected_val, abs_slot) in &recorded {
            assert_eq!(
                map.slot_entry(abs_slot),
                Some((key, &expected_val)),
                "slot moved or corrupted for key={key} at abs_slot={abs_slot}"
            );
        }

        // 2) Verify 100% positive query hit rate, amortized probes < 3.5, and worst-case probes < 24.
        let mut total_probes = 0u64;
        let mut max_probes = 0u32;
        for &(key, expected_val, _) in &recorded {
            let (got, probes) = map.get_with_probes(key);
            assert_eq!(got, Some(&expected_val), "missing positive key={key}");
            total_probes += probes as u64;
            if probes > max_probes {
                max_probes = probes;
            }
        }
        let avg_probes = (total_probes as f64) / (NUM_KEYS as f64);
        assert!(
            avg_probes < 3.5,
            "expected amortized probes < 3.5 at 94% load, got {avg_probes:.3}"
        );
        assert!(
            max_probes < 24,
            "expected max single-key probes < 24 at 94% load, got {max_probes}"
        );

        // 3) Verify 10,000 negative queries 100% return None.
        let inserted_keys: HashSet<u64> = recorded.iter().map(|&(k, _, _)| k).collect();
        let mut neg_checked = 0usize;
        let mut candidate = 1_000_000_007u64;
        while neg_checked < 10_000 {
            candidate = candidate.wrapping_add(0x9E37_79B9_7F4A_7C15);
            if inserted_keys.contains(&candidate) {
                continue;
            }
            assert_eq!(
                map.get(candidate),
                None,
                "false positive on key={candidate}"
            );
            neg_checked += 1;
        }

        // 4) Verify boundary keys 0 and u64::MAX read & in-place overwrite without slot movement.
        let slot_zero = recorded[0].2;
        let slot_max = recorded[1].2;
        assert_eq!(map.get(0), Some(&3));
        assert_eq!(map.get(u64::MAX), Some(&10));
        assert_eq!(map.insert(0, 999_000), Some((slot_zero, Some(3))));
        assert_eq!(map.insert(u64::MAX, 888_000), Some((slot_max, Some(10))));
        assert_eq!(map.get(0), Some(&999_000));
        assert_eq!(map.get(u64::MAX), Some(&888_000));

        // Verify zero-allocation clear() and reuse.
        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.get(0), None);
        assert_eq!(map.get(u64::MAX), None);
        let (_, old_after_clear) = map.insert(0, 42).unwrap();
        assert!(old_after_clear.is_none());
        assert_eq!(map.get(0), Some(&42));
    }

    #[test]
    fn test_elastic_u64_map_default_capacity_95_percent_load() {
        const CAP: usize = 15_000;
        let mut map = ElasticU64Map::<u32>::with_capacity(CAP);
        for k in 0..(CAP as u64) {
            assert!(map.insert(k, k as u32).is_some());
        }
        assert_eq!(map.len(), CAP);

        let mut sum_probes = 0u64;
        let mut max_probes = 0u32;
        for k in 0..(CAP as u64) {
            let (v, p) = map.get_with_probes(k);
            assert_eq!(v, Some(&(k as u32)));
            sum_probes += p as u64;
            max_probes = max_probes.max(p);
        }
        assert!((sum_probes as f64) / (CAP as f64) < 3.5);
        assert!(max_probes < 24);
    }

    #[test]
    fn test_atomic_elastic_set_concurrent_overlapping_inserts() {
        const NUM_THREADS: usize = 4;
        const KEYS_PER_THREAD: usize = 4_000;
        const STRIDE: usize = 2_000;
        // Thread t inserts [t * 2000 .. t * 2000 + 4000), plus shared boundary keys:
        // 0, u64::MAX, and KEY_MIX_SEED (the exact preimage mapped to raw 0).
        let mut expected = HashSet::new();
        for t in 0..NUM_THREADS {
            let start = t * STRIDE;
            for k in start..(start + KEYS_PER_THREAD) {
                expected.insert((k as u64).wrapping_mul(2654435761) ^ 0xDEAD_BEEF_CAFE_BABE);
            }
        }
        expected.insert(0);
        expected.insert(u64::MAX);
        expected.insert(KEY_MIX_SEED);

        let set = AtomicElasticSet::with_capacity(expected.len() + 512);
        let barrier = Barrier::new(NUM_THREADS);

        let total_new_inserts: usize = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(NUM_THREADS);
            for t in 0..NUM_THREADS {
                let set_ref = &set;
                let bar_ref = &barrier;
                handles.push(s.spawn(move || {
                    let mut local_new = 0usize;
                    bar_ref.wait();

                    for special in [0u64, u64::MAX, KEY_MIX_SEED] {
                        if set_ref.insert(special) {
                            local_new += 1;
                        }
                    }

                    let start = t * STRIDE;
                    for k in start..(start + KEYS_PER_THREAD) {
                        let key = (k as u64).wrapping_mul(2654435761) ^ 0xDEAD_BEEF_CAFE_BABE;
                        if set_ref.insert(key) {
                            local_new += 1;
                        }
                    }
                    local_new
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });

        assert_eq!(
            total_new_inserts,
            expected.len(),
            "concurrent new-insert count must strictly equal unique key count"
        );
        assert_eq!(set.len(), expected.len());

        for &k in &expected {
            assert!(set.contains(k), "missing concurrently inserted key={k}");
        }

        for miss in 0..2_000u64 {
            let candidate = miss.wrapping_add(0x7777_7777_7777_7777);
            if !expected.contains(&candidate) {
                assert!(!set.contains(candidate));
            }
        }

        set.clear();
        assert!(set.is_empty());
        assert!(!set.contains(0));
        assert!(!set.contains(u64::MAX));
        assert!(!set.contains(KEY_MIX_SEED));
    }
}
