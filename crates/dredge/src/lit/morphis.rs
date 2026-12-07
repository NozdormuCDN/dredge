//! Ultra-compact zero-copy static minimal perfect hash function (`MorphisHash-Flat`),
//! combining monotonic Elias-Fano bucket partitioning, bipartite pseudoforest seed
//! search with cycle-redundancy elimination (`AHx = d`), affine-proportional
//! Golomb-Rice seed coding, and 1-bit banded Ribbon retrieval over GF(2).

use crate::common::{AlignedSlab, BytecodeBuilder, SliceOffset};
use bytemuck::{Pod, Zeroable};

const MIX_C: u64 = 0x517c_c1b7_2722_0a95;
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const SILVER: u64 = 0xbf58_476d_1ce4_e5b9;
const SIDE0_XOR: u64 = 0x1234_5678_9abc_def0;
const SIDE1_XOR: u64 = 0xfedc_ba98_7654_3210;

const TARGET_LAMBDA: f64 = 41.0;
const SMALL_SINGLE_BUCKET_MAX: usize = 44;
const MAX_BUCKET_LEN: usize = 96;
const MAX_GLOBAL_SEED_TRIES: usize = 64;
const MAX_RIBBON_TRIES: u8 = 64;
const MAX_SIDE_SEED: u32 = 32_768;
const SELECT_SAMPLE_RATE: usize = 512;
const GR_ESCAPE_Q: usize = 31;

#[inline(always)]
fn mul_high(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(SILVER);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn morphis_hash_pair(key: u64, seed: u64) -> (u64, u64) {
    let h0 = mix64(key ^ seed);
    let h1 = mix64(key.wrapping_mul(MIX_C) ^ seed.wrapping_add(GOLDEN));
    (h0, h1)
}

#[inline(always)]
fn derive_rib_seed(seed: u64, rib_try: u8) -> u64 {
    mix64(seed ^ (rib_try as u64).wrapping_add(1).wrapping_mul(GOLDEN))
}

#[inline(always)]
fn side_vertex(hx_lo: u64, side_seed: u64, m_half: u64) -> usize {
    let r = (hx_lo ^ side_seed) as u128 * (MIX_C as u128);
    let h = ((r as u64) ^ ((r >> 64) as u64)).wrapping_mul(MIX_C);
    mul_high(h, m_half) as usize
}

/// Exact bijection from `(s0, s1)` with `s0, s1 < 65_536` into `u32` via max-shell pairing.
#[inline(always)]
fn pair_encode(s0: u32, s1: u32) -> u32 {
    if s0 >= s1 {
        s0 * s0 + s0 + s1
    } else {
        s1 * s1 + s0
    }
}

/// Inverse of [`pair_encode`], valid and panic-free for every `u32`.
#[inline(always)]
fn pair_decode(code: u32) -> (u32, u32) {
    let k = code.isqrt();
    let rem = code - k * k;
    if rem < k {
        (rem, k)
    } else {
        (k, rem - k)
    }
}

#[inline(always)]
fn ribbon_row_params(
    start_b: u32,
    m: u32,
    hx_lo: u64,
    rib_seed: u64,
    col_mul_fp31: u32,
) -> (usize, u64) {
    let mul = col_mul_fp31 as u64;
    let base_col = ((start_b as u64 * mul) >> 31) as usize;
    let span = ((m as u64 * mul) >> 31).clamp(1, 64);
    let h = mix64(hx_lo ^ rib_seed);
    let local_off = mul_high(h, span) as usize;
    let mask = mix64(h.wrapping_add(GOLDEN)) | 1;
    (base_col + local_off, mask)
}

/// Fallback seed entry for rare outlier buckets whose Golomb-Rice quotient reaches [`GR_ESCAPE_Q`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GrEscape {
    pub bucket: u32,
    pub code: u32,
}

const _: () = assert!(core::mem::size_of::<GrEscape>() == 8);

/// Zero-copy `AlignedSlab` descriptor for `MorphisHash-Flat`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MorphisMeta {
    pub seed: u64,
    pub ef_low_words: SliceOffset<u64>,
    pub ef_high_words: SliceOffset<u64>,
    pub ef_select1_samples: SliceOffset<u32>,
    pub gr_unary_words: SliceOffset<u64>,
    pub gr_rem_words: SliceOffset<u64>,
    pub gr_select1_samples: SliceOffset<u32>,
    pub gr_escapes: SliceOffset<GrEscape>,
    pub ribbon_words: SliceOffset<u64>,
    pub col_mul_fp31: u32,
    pub num_keys: u32,
    pub num_buckets: u32,
    pub ef_low_width: u8,
    pub gr_k: u8,
    pub gr_sub: u8,
    pub rib_try: u8,
}

const _: () = assert!(core::mem::size_of::<MorphisMeta>() == 88);

/// Compiled `MorphisHash-Flat` tables prior to slab serialization.
#[derive(Clone, Debug)]
pub struct BuiltMorphis {
    pub seed: u64,
    pub col_mul_fp31: u32,
    pub num_keys: u32,
    pub num_buckets: u32,
    pub ef_low_width: u8,
    pub gr_k: u8,
    pub gr_sub: u8,
    pub rib_try: u8,
    pub ef_low_words: Vec<u64>,
    pub ef_high_words: Vec<u64>,
    pub ef_select1_samples: Vec<u32>,
    pub gr_unary_words: Vec<u64>,
    pub gr_rem_words: Vec<u64>,
    pub gr_select1_samples: Vec<u32>,
    pub gr_escapes: Vec<GrEscape>,
    pub ribbon_words: Vec<u64>,
    /// Assigned minimal perfect slot in `0..keys.len()` for each input key.
    pub key_slots: Vec<u32>,
}

impl BuiltMorphis {
    #[inline]
    pub fn len(&self) -> usize {
        self.num_keys as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Total serialized metadata footprint in bytes (including `MorphisMeta` header and all slices).
    #[inline]
    pub fn metadata_bytes(&self) -> usize {
        if self.num_keys == 0 {
            return 0;
        }
        core::mem::size_of::<MorphisMeta>()
            + self.ef_low_words.len() * core::mem::size_of::<u64>()
            + self.ef_high_words.len() * core::mem::size_of::<u64>()
            + self.ef_select1_samples.len() * core::mem::size_of::<u32>()
            + self.gr_unary_words.len() * core::mem::size_of::<u64>()
            + self.gr_rem_words.len() * core::mem::size_of::<u64>()
            + self.gr_select1_samples.len() * core::mem::size_of::<u32>()
            + self.gr_escapes.len() * core::mem::size_of::<GrEscape>()
            + self.ribbon_words.len() * core::mem::size_of::<u64>()
    }

    /// Total serialized metadata footprint in bits per key.
    #[inline]
    pub fn bits_per_key(&self) -> f64 {
        if self.num_keys == 0 {
            return 0.0;
        }
        (self.metadata_bytes() as f64 * 8.0) / (self.num_keys as f64)
    }
}

/// Serializes `BuiltMorphis` arrays into a `BytecodeBuilder` and returns the root `MorphisMeta`.
pub fn write_morphis_meta(builder: &mut BytecodeBuilder, built: &BuiltMorphis) -> MorphisMeta {
    let ef_low_words = builder.push_slice(&built.ef_low_words);
    let ef_high_words = builder.push_slice(&built.ef_high_words);
    let ef_select1_samples = builder.push_slice(&built.ef_select1_samples);
    let gr_unary_words = builder.push_slice(&built.gr_unary_words);
    let gr_rem_words = builder.push_slice(&built.gr_rem_words);
    let gr_select1_samples = builder.push_slice(&built.gr_select1_samples);
    let gr_escapes = builder.push_slice(&built.gr_escapes);
    let ribbon_words = builder.push_slice(&built.ribbon_words);

    MorphisMeta {
        seed: built.seed,
        ef_low_words,
        ef_high_words,
        ef_select1_samples,
        gr_unary_words,
        gr_rem_words,
        gr_select1_samples,
        gr_escapes,
        ribbon_words,
        col_mul_fp31: built.col_mul_fp31,
        num_keys: built.num_keys,
        num_buckets: built.num_buckets,
        ef_low_width: built.ef_low_width,
        gr_k: built.gr_k,
        gr_sub: built.gr_sub,
        rib_try: built.rib_try,
    }
}

/// Zero-copy runtime query view over a serialized [`MorphisMeta`] in an [`AlignedSlab`].
#[derive(Clone, Copy, Debug)]
pub struct MorphisView<'a> {
    seed: u64,
    rib_seed: u64,
    ef_low_words: &'a [u64],
    ef_high_words: &'a [u64],
    ef_select1_samples: &'a [u32],
    gr_unary_words: &'a [u64],
    gr_rem_words: &'a [u64],
    gr_select1_samples: &'a [u32],
    gr_escapes: &'a [GrEscape],
    ribbon_words: &'a [u64],
    col_mul_fp31: u32,
    num_keys: u32,
    num_buckets: u32,
    ef_low_width: u8,
    gr_k: u8,
    gr_sub: u8,
}

impl<'a> MorphisView<'a> {
    #[inline]
    pub fn new(slab: &'a AlignedSlab, meta: &MorphisMeta) -> Self {
        let ef_low_words = slab.get_slice(meta.ef_low_words).unwrap();
        let ef_high_words = slab.get_slice(meta.ef_high_words).unwrap();
        let ef_select1_samples = slab.get_slice(meta.ef_select1_samples).unwrap();
        let gr_unary_words = slab.get_slice(meta.gr_unary_words).unwrap();
        let gr_rem_words = slab.get_slice(meta.gr_rem_words).unwrap();
        let gr_select1_samples = slab.get_slice(meta.gr_select1_samples).unwrap();
        let gr_escapes = slab.get_slice(meta.gr_escapes).unwrap();
        let ribbon_words = slab.get_slice(meta.ribbon_words).unwrap();

        if meta.num_keys >= 2 {
            let nb = meta.num_buckets as usize;
            let n_ef = nb + 1;
            assert!(
                nb > 0,
                "MorphisMeta with num_keys >= 2 requires num_buckets > 0"
            );
            assert!(
                meta.ef_low_width <= 24,
                "invalid ef_low_width={}",
                meta.ef_low_width
            );
            let min_low_words = (n_ef * meta.ef_low_width as usize).div_ceil(64);
            assert!(
                ef_low_words.len() >= min_low_words,
                "ef_low_words too short: {} < {}",
                ef_low_words.len(),
                min_low_words
            );
            let expected_samples = nb / SELECT_SAMPLE_RATE;
            assert!(
                ef_select1_samples.len() >= expected_samples
                    && gr_select1_samples.len() >= expected_samples,
                "select1 sample slice too short"
            );
            assert!(
                !ef_high_words.is_empty()
                    && !gr_unary_words.is_empty()
                    && (ef_high_words[0] & 1) == 1
                    && (gr_unary_words[0] & 1) == 1,
                "missing initial sentinel bit in Elias-Fano or Golomb-Rice bitvector"
            );
            let ef_ones: usize = ef_high_words.iter().map(|w| w.count_ones() as usize).sum();
            let gr_ones: usize = gr_unary_words.iter().map(|w| w.count_ones() as usize).sum();
            assert!(
                ef_ones >= n_ef && gr_ones >= n_ef,
                "insufficient set bits in Elias-Fano or Golomb-Rice bitvectors"
            );
            let total_rem_bits = ((meta.num_keys as usize * meta.gr_k as usize) >> 6)
                .saturating_sub(meta.gr_sub as usize * nb);
            let min_rem_words = total_rem_bits.div_ceil(64);
            assert!(
                gr_rem_words.len() >= min_rem_words,
                "gr_rem_words too short: {} < {}",
                gr_rem_words.len(),
                min_rem_words
            );
            if !ribbon_words.is_empty() {
                let max_st =
                    (((meta.num_keys as u64 * meta.col_mul_fp31 as u64) >> 31) as usize) + 64;
                let min_rib_words = (max_st + 64).div_ceil(64);
                assert!(
                    ribbon_words.len() >= min_rib_words,
                    "ribbon_words too short: {} < {}",
                    ribbon_words.len(),
                    min_rib_words
                );
            }
        }

        Self {
            seed: meta.seed,
            rib_seed: derive_rib_seed(meta.seed, meta.rib_try),
            ef_low_words,
            ef_high_words,
            ef_select1_samples,
            gr_unary_words,
            gr_rem_words,
            gr_select1_samples,
            gr_escapes,
            ribbon_words,
            col_mul_fp31: meta.col_mul_fp31,
            num_keys: meta.num_keys,
            num_buckets: meta.num_buckets,
            ef_low_width: meta.ef_low_width,
            gr_k: meta.gr_k,
            gr_sub: meta.gr_sub,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.num_keys as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Evaluates the minimal perfect hash function on `key`.
    ///
    /// Returns `0` if empty, and strictly `< self.len()` for every `u64` (including non-members).
    #[inline]
    pub fn index_u64(&self, key: u64) -> usize {
        if self.num_keys <= 1 {
            return 0;
        }
        let n = self.num_keys as usize;
        let (hx_lo, hx_hi) = morphis_hash_pair(key, self.seed);
        let b = mul_high(hx_hi, self.num_buckets as u64) as usize;

        let (start_b, start_b1) = self.decode_bucket_range(b);
        if start_b1 <= start_b + 1 {
            return (start_b as usize).min(n - 1);
        }

        let m = (start_b1 - start_b) as usize;
        let m0 = m.div_ceil(2);
        let m1 = m - m0;

        let code = self.decode_bucket_seed(b, start_b, start_b1);
        let (s0, s1) = pair_decode(code);

        let dir = if self.ribbon_words.is_empty() {
            0
        } else {
            let (st, mask) =
                ribbon_row_params(start_b, m as u32, hx_lo, self.rib_seed, self.col_mul_fp31);
            query_ribbon_bit(self.ribbon_words, st, mask)
        };

        let local = if dir == 0 {
            let seed0 = (s0 as u64).wrapping_mul(GOLDEN) ^ SIDE0_XOR;
            side_vertex(hx_lo, seed0, m0 as u64)
        } else {
            let seed1 = (s1 as u64).wrapping_mul(SILVER) ^ SIDE1_XOR;
            m0 + side_vertex(hx_lo, seed1, m1 as u64)
        };

        (start_b as usize + local).min(n - 1)
    }

    #[inline(always)]
    fn decode_bucket_range(&self, b: usize) -> (u32, u32) {
        let l = self.ef_low_width as usize;
        let (low_b, low_b1) = if l == 0 {
            (0u32, 0u32)
        } else {
            let pair = read_bits_u64(self.ef_low_words, b * l, 2 * l);
            let mask = (1u64 << l) - 1;
            ((pair & mask) as u32, ((pair >> l) & mask) as u32)
        };

        let (pos_b, pos_b1) = select1_pair(self.ef_high_words, self.ef_select1_samples, b);
        let high_b = (pos_b - b) as u32;
        let high_b1 = (pos_b1 - (b + 1)) as u32;
        ((high_b << l) | low_b, (high_b1 << l) | low_b1)
    }

    #[inline(always)]
    fn decode_bucket_seed(&self, b: usize, start_b: u32, start_b1: u32) -> u32 {
        let (u_pos_b, u_pos_b1) = select1_pair(self.gr_unary_words, self.gr_select1_samples, b);
        let q = (u_pos_b1 - u_pos_b) - 1;
        if q >= GR_ESCAPE_Q {
            let b_u32 = b as u32;
            return match self.gr_escapes.binary_search_by_key(&b_u32, |e| e.bucket) {
                Ok(idx) => self.gr_escapes[idx].code,
                Err(_) => 0,
            };
        }

        let gr_k = self.gr_k as usize;
        let gr_sub = self.gr_sub as usize;
        let r_start = ((start_b as usize * gr_k) >> 6).saturating_sub(gr_sub * b);
        let r_end = ((start_b1 as usize * gr_k) >> 6).saturating_sub(gr_sub * (b + 1));
        let r_len = (r_end - r_start).min(56);
        let rem = read_bits_u64(self.gr_rem_words, r_start, r_len);

        if r_len >= 32 {
            rem as u32
        } else {
            ((q as u32) << r_len) | (rem as u32)
        }
    }
}

#[inline(always)]
fn read_bits_u64(words: &[u64], bit_pos: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let w = bit_pos >> 6;
    let shift = bit_pos & 63;
    let lo = words[w] >> shift;
    let hi = if shift + len <= 64 {
        0
    } else {
        words[w + 1] << (64 - shift)
    };
    let mask = (1u64 << len) - 1;
    (lo | hi) & mask
}

#[inline(always)]
fn write_bits_u64(words: &mut [u64], bit_pos: usize, len: usize, val: u64) {
    if len == 0 {
        return;
    }
    let w = bit_pos >> 6;
    let shift = bit_pos & 63;
    let masked = val & ((1u64 << len) - 1);
    words[w] |= masked << shift;
    if shift + len > 64 {
        words[w + 1] |= masked >> (64 - shift);
    }
}

#[inline(always)]
fn select_in_u64(mut word: u64, mut rank: usize) -> usize {
    while rank > 0 {
        word &= word - 1;
        rank -= 1;
    }
    word.trailing_zeros() as usize
}

/// Returns the bit positions `(pos_b, pos_{b+1})` of the `b`-th and `(b+1)`-th set bits (`0`-indexed).
#[inline(always)]
fn select1_pair(words: &[u64], samples: &[u32], b: usize) -> (usize, usize) {
    let sample_idx = b / SELECT_SAMPLE_RATE;
    let mut rem = b % SELECT_SAMPLE_RATE;
    let start_bit = if sample_idx == 0 {
        0usize
    } else {
        samples[sample_idx - 1] as usize
    };
    let mut w_idx = start_bit >> 6;
    let mut word = words[w_idx] & (!0u64 << (start_bit & 63));

    loop {
        let ones = word.count_ones() as usize;
        if rem < ones {
            break;
        }
        rem -= ones;
        w_idx += 1;
        word = words[w_idx];
    }

    let in_word = select_in_u64(word, rem);
    let pos_b = (w_idx << 6) + in_word;

    let mut next_word = if in_word == 63 {
        0
    } else {
        word & (!0u64 << (in_word + 1))
    };
    let mut next_w_idx = w_idx;
    while next_word == 0 {
        next_w_idx += 1;
        next_word = words[next_w_idx];
    }
    let pos_b1 = (next_w_idx << 6) + next_word.trailing_zeros() as usize;

    (pos_b, pos_b1)
}

#[inline(always)]
fn query_ribbon_bit(sol: &[u64], start: usize, mask: u64) -> u8 {
    let w = start >> 6;
    let shift = start & 63;
    let lo = sol[w] >> shift;
    let hi = if shift == 0 || w + 1 >= sol.len() {
        0
    } else {
        sol[w + 1] << (64 - shift)
    };
    (((lo | hi) & mask).count_ones() as u8) & 1
}

/// Builds a `MorphisHash-Flat` minimal perfect hash function over distinct `u64` keys.
///
/// Returns `None` if `keys` contains duplicates or exceeds `u32::MAX` elements.
pub fn build_morphis_u64(keys: &[u64]) -> Option<BuiltMorphis> {
    let n = keys.len();
    if n == 0 {
        return Some(empty_built());
    }
    let num_keys_u32 = u32::try_from(n).ok()?;

    if n == 1 {
        return Some(singleton_built());
    }

    let mut sorted = keys.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    drop(sorted);

    let num_buckets = if n <= SMALL_SINGLE_BUCKET_MAX {
        1usize
    } else {
        ((n as f64 / TARGET_LAMBDA).ceil() as usize).max(2)
    };
    let num_buckets_u32 = u32::try_from(num_buckets).ok()?;

    let mut seed_rng_state = 0x6d6f_7270_6869_7331u64 ^ (n as u64);

    let mut key_hx_lo = vec![0u64; n];
    let mut key_bucket = vec![0u32; n];
    let mut bucket_counts = vec![0u32; num_buckets];
    let mut starts = vec![0u32; num_buckets + 1];
    let mut write_pos = vec![0u32; num_buckets];
    let mut grouped_hx = vec![0u64; n];
    let mut grouped_orig_idx = vec![0u32; n];

    'seed: for _ in 0..MAX_GLOBAL_SEED_TRIES {
        seed_rng_state = seed_rng_state.wrapping_add(GOLDEN);
        let seed = mix64(seed_rng_state);

        bucket_counts.fill(0);
        for (i, &k) in keys.iter().enumerate() {
            let (hx_lo, hx_hi) = morphis_hash_pair(k, seed);
            let b = mul_high(hx_hi, num_buckets as u64) as usize;
            key_hx_lo[i] = hx_lo;
            key_bucket[i] = b as u32;
            bucket_counts[b] += 1;
        }

        starts[0] = 0;
        let mut max_m = 0usize;
        let mut min_m = usize::MAX;
        for b in 0..num_buckets {
            let c = bucket_counts[b] as usize;
            max_m = max_m.max(c);
            min_m = min_m.min(c);
            starts[b + 1] = starts[b] + c as u32;
        }

        if max_m > MAX_BUCKET_LEN {
            continue 'seed;
        }

        write_pos.copy_from_slice(&starts[..num_buckets]);
        for i in 0..n {
            let b = key_bucket[i] as usize;
            let dst = write_pos[b] as usize;
            grouped_hx[dst] = key_hx_lo[i];
            grouped_orig_idx[dst] = i as u32;
            write_pos[b] = (dst + 1) as u32;
        }

        // Reject seed if any bucket suffers an internal 64-bit hx_lo collision.
        let mut hx_check = Vec::with_capacity(max_m);
        for b in 0..num_buckets {
            let s = starts[b] as usize;
            let e = starts[b + 1] as usize;
            if e - s >= 2 {
                hx_check.clear();
                hx_check.extend_from_slice(&grouped_hx[s..e]);
                hx_check.sort_unstable();
                if hx_check.windows(2).any(|w| w[0] == w[1]) {
                    continue 'seed;
                }
            }
        }

        // Solve bipartite pseudoforest + peel trees & disjoint cycles per bucket.
        let mut codes = vec![0u32; num_buckets];
        let mut solves: Vec<Option<BucketSolve>> = Vec::with_capacity(num_buckets);
        let mut active_keys = 0usize;
        let mut total_cycles = 0usize;

        for b in 0..num_buckets {
            let s = starts[b] as usize;
            let e = starts[b + 1] as usize;
            let m = e - s;
            if m <= 1 {
                solves.push(None);
                continue;
            }
            active_keys += m;
            let m0 = m.div_ceil(2);
            let m1 = m - m0;
            let Some(solved) = solve_bucket_pseudoforest(&grouped_hx[s..e], m0, m1) else {
                continue 'seed;
            };
            codes[b] = solved.code;
            total_cycles += solved.cycles.len();
            solves.push(Some(solved));
        }

        // Solve global 1-bit banded Ribbon with MorphisHash cycle-degree elimination (AHx = d).
        let (rib_try, col_mul_fp31, ribbon_words) = if active_keys == 0 {
            (0u8, 0u32, Vec::new())
        } else {
            let effective_eqs = active_keys - total_cycles;
            let target_span_cols = ((effective_eqs as f64 * 1.014).ceil() as usize).max(1);
            let Ok(col_mul) = u32::try_from(((target_span_cols as u128) << 31) / (n as u128))
            else {
                return None;
            };
            let max_key_st = (((n as u64 * col_mul as u64) >> 31) as usize) + 64;
            let num_cols = (max_key_st + 64).next_multiple_of(64);

            let mut solved_rib = None;
            for r_try in 0..MAX_RIBBON_TRIES {
                let r_seed = derive_rib_seed(seed, r_try);
                if let Some(words) = try_solve_morphis_ribbon(
                    num_buckets,
                    &starts,
                    &grouped_hx,
                    &solves,
                    r_seed,
                    col_mul,
                    num_cols,
                    effective_eqs,
                ) {
                    solved_rib = Some((r_try, words));
                    break;
                }
            }
            let Some((r_try, words)) = solved_rib else {
                continue 'seed;
            };
            (r_try, col_mul, words)
        };

        let rib_seed = derive_rib_seed(seed, rib_try);

        // Encode Elias-Fano bucket starts.
        let (ef_low_width, ef_low_words, ef_high_words, ef_select1_samples) =
            encode_elias_fano_starts(&starts, n);

        // Choose optimal affine-proportional Golomb-Rice parameters (gr_k, gr_sub) and encode seeds.
        let (gr_k, gr_sub, gr_unary_words, gr_rem_words, gr_select1_samples, gr_escapes) =
            encode_optimal_golomb_rice(&starts, &codes, n, min_m);

        // Populate key_slots in input key order.
        let mut key_slots = vec![0u32; n];
        for b in 0..num_buckets {
            let start_b = starts[b];
            let start_b1 = starts[b + 1];
            let m = (start_b1 - start_b) as usize;
            if m == 0 {
                continue;
            }
            if m == 1 {
                let orig = grouped_orig_idx[start_b as usize] as usize;
                key_slots[orig] = start_b;
                continue;
            }
            let m0 = m.div_ceil(2);
            let m1 = m - m0;
            let (s0, s1) = pair_decode(codes[b]);
            let seed0 = (s0 as u64).wrapping_mul(GOLDEN) ^ SIDE0_XOR;
            let seed1 = (s1 as u64).wrapping_mul(SILVER) ^ SIDE1_XOR;

            for pos in (start_b as usize)..(start_b1 as usize) {
                let hx_lo = grouped_hx[pos];
                let orig = grouped_orig_idx[pos] as usize;
                let (st, mask) =
                    ribbon_row_params(start_b, m as u32, hx_lo, rib_seed, col_mul_fp31);
                let dir = query_ribbon_bit(&ribbon_words, st, mask);
                let local = if dir == 0 {
                    side_vertex(hx_lo, seed0, m0 as u64)
                } else {
                    m0 + side_vertex(hx_lo, seed1, m1 as u64)
                };
                key_slots[orig] = start_b + local as u32;
            }
        }

        return Some(BuiltMorphis {
            seed,
            col_mul_fp31,
            num_keys: num_keys_u32,
            num_buckets: num_buckets_u32,
            ef_low_width,
            gr_k,
            gr_sub,
            rib_try,
            ef_low_words,
            ef_high_words,
            ef_select1_samples,
            gr_unary_words,
            gr_rem_words,
            gr_select1_samples,
            gr_escapes,
            ribbon_words,
            key_slots,
        });
    }

    None
}

#[inline]
fn empty_built() -> BuiltMorphis {
    BuiltMorphis {
        seed: 0,
        col_mul_fp31: 0,
        num_keys: 0,
        num_buckets: 0,
        ef_low_width: 0,
        gr_k: 0,
        gr_sub: 0,
        rib_try: 0,
        ef_low_words: Vec::new(),
        ef_high_words: Vec::new(),
        ef_select1_samples: Vec::new(),
        gr_unary_words: Vec::new(),
        gr_rem_words: Vec::new(),
        gr_select1_samples: Vec::new(),
        gr_escapes: Vec::new(),
        ribbon_words: Vec::new(),
        key_slots: Vec::new(),
    }
}

#[inline]
fn singleton_built() -> BuiltMorphis {
    BuiltMorphis {
        seed: 0,
        col_mul_fp31: 0,
        num_keys: 1,
        num_buckets: 1,
        ef_low_width: 0,
        gr_k: 0,
        gr_sub: 0,
        rib_try: 0,
        ef_low_words: Vec::new(),
        ef_high_words: Vec::new(),
        ef_select1_samples: Vec::new(),
        gr_unary_words: Vec::new(),
        gr_rem_words: Vec::new(),
        gr_select1_samples: Vec::new(),
        gr_escapes: Vec::new(),
        ribbon_words: Vec::new(),
        key_slots: vec![0],
    }
}

struct BucketSolve {
    code: u32,
    dirs: Vec<u8>,
    cycles: Vec<Vec<usize>>,
}

#[inline]
fn is_bipartite_pseudoforest(m: usize, m0: usize, us: &[u8], vs: &[u8]) -> bool {
    let mut parent = [0u8; MAX_BUCKET_LEN];
    let mut verts = [1u8; MAX_BUCKET_LEN];
    let mut edges = [0u8; MAX_BUCKET_LEN];
    for (i, p) in parent[..m].iter_mut().enumerate() {
        *p = i as u8;
    }

    for i in 0..m {
        let mut a = us[i] as usize;
        let mut b = m0 + vs[i] as usize;
        while parent[a] as usize != a {
            parent[a] = parent[parent[a] as usize];
            a = parent[a] as usize;
        }
        while parent[b] as usize != b {
            parent[b] = parent[parent[b] as usize];
            b = parent[b] as usize;
        }
        if a == b {
            if edges[a] >= verts[a] {
                return false;
            }
            edges[a] += 1;
        } else {
            let total_e = edges[a] + edges[b] + 1;
            let total_v = verts[a] + verts[b];
            if total_e > total_v {
                return false;
            }
            parent[b] = a as u8;
            verts[a] = total_v;
            edges[a] = total_e;
        }
    }
    true
}

#[inline]
fn eval_side_surjective(
    keys_hx: &[u64],
    side_seed: u64,
    m_half: usize,
    full_mask: u64,
    out: &mut [u8; MAX_BUCKET_LEN],
) -> Option<u128> {
    let m = keys_hx.len();
    let m_half_u64 = m_half as u64;
    let c1 = m.saturating_sub((m_half * 3) >> 2);
    let c2 = m.saturating_sub(4).max(c1);
    let mut seen1 = 0u64;
    let mut seen2 = 0u64;

    for i in 0..c1 {
        let u = side_vertex(keys_hx[i], side_seed, m_half_u64) as u8;
        out[i] = u;
        let bit = 1u64 << u;
        seen2 |= seen1 & bit;
        seen1 |= bit;
    }
    if (m_half - seen1.count_ones() as usize) > (m - c1) {
        return None;
    }

    for i in c1..c2 {
        let u = side_vertex(keys_hx[i], side_seed, m_half_u64) as u8;
        out[i] = u;
        let bit = 1u64 << u;
        seen2 |= seen1 & bit;
        seen1 |= bit;
    }
    if (m_half - seen1.count_ones() as usize) > (m - c2) {
        return None;
    }

    for i in c2..m {
        let u = side_vertex(keys_hx[i], side_seed, m_half_u64) as u8;
        out[i] = u;
        let bit = 1u64 << u;
        seen2 |= seen1 & bit;
        seen1 |= bit;
    }
    if seen1 != full_mask {
        return None;
    }

    let unique_verts = seen1 & !seen2;
    let mut solo_edges = 0u128;
    for (i, &u) in out[..m].iter().enumerate() {
        if (unique_verts >> u) & 1 != 0 {
            solo_edges |= 1u128 << i;
        }
    }
    Some(solo_edges)
}

fn solve_bucket_pseudoforest(keys_hx: &[u64], m0: usize, m1: usize) -> Option<BucketSolve> {
    let m = keys_hx.len();
    if m > MAX_BUCKET_LEN || m0 > 64 || m1 > 64 {
        return None;
    }
    let full0 = if m0 == 64 { u64::MAX } else { (1u64 << m0) - 1 };
    let full1 = if m1 == 64 { u64::MAX } else { (1u64 << m1) - 1 };

    let mut valid_s0: Vec<(u32, u128, [u8; MAX_BUCKET_LEN])> = Vec::new();
    let mut valid_s1: Vec<(u32, u128, [u8; MAX_BUCKET_LEN])> = Vec::new();

    let mut found = None;
    'search: for s in 0..MAX_SIDE_SEED {
        let mut us = [0u8; MAX_BUCKET_LEN];
        let seed0 = (s as u64).wrapping_mul(GOLDEN) ^ SIDE0_XOR;
        if let Some(solo0) = eval_side_surjective(keys_hx, seed0, m0, full0, &mut us) {
            for &(s1, solo1, ref vs) in &valid_s1 {
                if (solo0 & solo1) == 0 && is_bipartite_pseudoforest(m, m0, &us, vs) {
                    found = Some((s, s1, us, *vs));
                    break 'search;
                }
            }
            valid_s0.push((s, solo0, us));
        }

        let mut vs = [0u8; MAX_BUCKET_LEN];
        let seed1 = (s as u64).wrapping_mul(SILVER) ^ SIDE1_XOR;
        if let Some(solo1) = eval_side_surjective(keys_hx, seed1, m1, full1, &mut vs) {
            for &(s0, solo0, ref us_prev) in &valid_s0 {
                if (solo0 & solo1) == 0 && is_bipartite_pseudoforest(m, m0, us_prev, &vs) {
                    found = Some((s0, s, *us_prev, vs));
                    break 'search;
                }
            }
            valid_s1.push((s, solo1, vs));
        }
    }

    let (s0, s1, us, vs) = found?;
    let code = pair_encode(s0, s1);

    // Peel degree-1 tree vertices first (orienting each tree edge uniquely towards its leaf).
    let mut deg = [0u8; MAX_BUCKET_LEN];
    let mut xor_edge = [0u8; MAX_BUCKET_LEN];
    for e in 0..m {
        let u = us[e] as usize;
        let v = m0 + vs[e] as usize;
        deg[u] += 1;
        deg[v] += 1;
        xor_edge[u] ^= e as u8;
        xor_edge[v] ^= e as u8;
    }

    let mut queue = [0u8; MAX_BUCKET_LEN];
    let mut q_head = 0usize;
    let mut q_tail = 0usize;
    for (v, &d) in deg[..m].iter().enumerate() {
        if d == 1 {
            queue[q_tail] = v as u8;
            q_tail += 1;
        }
    }

    let mut edge_done = [false; MAX_BUCKET_LEN];
    let mut dirs = vec![0u8; m];

    while q_head < q_tail {
        let leaf = queue[q_head] as usize;
        q_head += 1;
        if deg[leaf] != 1 {
            continue;
        }
        let e = xor_edge[leaf] as usize;
        edge_done[e] = true;
        let u = us[e] as usize;
        let v = m0 + vs[e] as usize;
        let parent_v = if leaf == u {
            dirs[e] = 0;
            v
        } else {
            dirs[e] = 1;
            u
        };
        deg[leaf] = 0;
        deg[parent_v] -= 1;
        xor_edge[parent_v] ^= e as u8;
        if deg[parent_v] == 1 {
            queue[q_tail] = parent_v as u8;
            q_tail += 1;
        }
    }

    // Remaining active vertices all have degree 2 and form vertex-disjoint even cycles.
    let mut adj = [[u8::MAX; 2]; MAX_BUCKET_LEN];
    let mut adj_len = [0u8; MAX_BUCKET_LEN];
    for (e, &done) in edge_done[..m].iter().enumerate() {
        if !done {
            let u = us[e] as usize;
            let v = m0 + vs[e] as usize;
            adj[u][adj_len[u] as usize] = e as u8;
            adj_len[u] += 1;
            adj[v][adj_len[v] as usize] = e as u8;
            adj_len[v] += 1;
        }
    }

    let mut cycles = Vec::new();
    for start_e in 0..m {
        if edge_done[start_e] {
            continue;
        }
        let mut cyc = Vec::new();
        let mut curr_e = start_e;
        let mut curr_v = us[start_e] as usize;
        loop {
            edge_done[curr_e] = true;
            cyc.push(curr_e);
            let u = us[curr_e] as usize;
            let v = m0 + vs[curr_e] as usize;
            let next_v = if curr_v == u {
                dirs[curr_e] = 0;
                v
            } else {
                dirs[curr_e] = 1;
                u
            };
            let e0 = adj[next_v][0] as usize;
            let e1 = adj[next_v][1] as usize;
            let next_edge = if !edge_done[e0] {
                Some(e0)
            } else if !edge_done[e1] {
                Some(e1)
            } else {
                None
            };
            match next_edge {
                Some(ne) => {
                    curr_e = ne;
                    curr_v = next_v;
                }
                None => break,
            }
        }
        cycles.push(cyc);
    }

    Some(BucketSolve { code, dirs, cycles })
}

fn try_solve_morphis_ribbon(
    num_buckets: usize,
    starts: &[u32],
    grouped_hx: &[u64],
    solves: &[Option<BucketSolve>],
    rib_seed: u64,
    col_mul_fp31: u32,
    num_cols: usize,
    effective_eqs: usize,
) -> Option<Vec<u64>> {
    let mut eqs: Vec<(usize, u128, u8)> = Vec::with_capacity(effective_eqs);
    let mut in_cycle = [false; MAX_BUCKET_LEN];

    for b in 0..num_buckets {
        let Some(ref solved) = solves[b] else {
            continue;
        };
        let sb = starts[b];
        let sb1 = starts[b + 1];
        let m = (sb1 - sb) as usize;
        let m_u32 = m as u32;
        let bk = &grouped_hx[sb as usize..sb1 as usize];

        in_cycle[..m].fill(false);

        for cyc in &solved.cycles {
            let mut min_st = usize::MAX;
            let mut base_e = cyc[0];
            for &e in cyc {
                in_cycle[e] = true;
                let (st, _) = ribbon_row_params(sb, m_u32, bk[e], rib_seed, col_mul_fp31);
                if st < min_st {
                    min_st = st;
                    base_e = e;
                }
            }

            let (base_st, base_mask) =
                ribbon_row_params(sb, m_u32, bk[base_e], rib_seed, col_mul_fp31);
            let base_dir = solved.dirs[base_e];

            for &e in cyc {
                if e == base_e {
                    continue;
                }
                let (st, mask) = ribbon_row_params(sb, m_u32, bk[e], rib_seed, col_mul_fp31);
                let delta = st - base_st;
                debug_assert!(delta < 64);
                let comb = (base_mask as u128) ^ ((mask as u128) << delta);
                let rhs = base_dir ^ solved.dirs[e];
                if comb == 0 {
                    if rhs != 0 {
                        return None;
                    }
                    continue;
                }
                let tz = comb.trailing_zeros() as usize;
                eqs.push((base_st + tz, comb >> tz, rhs));
            }
        }

        for (e, &is_cyc) in in_cycle[..m].iter().enumerate() {
            if !is_cyc {
                let (st, mask) = ribbon_row_params(sb, m_u32, bk[e], rib_seed, col_mul_fp31);
                eqs.push((st, mask as u128, solved.dirs[e]));
            }
        }
    }

    solve_banded_gf2_128(num_cols, &mut eqs)
}

fn solve_banded_gf2_128(num_cols: usize, eqs: &mut [(usize, u128, u8)]) -> Option<Vec<u64>> {
    eqs.sort_unstable_by_key(|e| e.0);
    let mut pivots = vec![0u128; num_cols];
    let mut rhs = vec![0u8; num_cols];

    for &(mut col, mut mask, mut b) in eqs.iter() {
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            col += tz;
            mask >>= tz;
            if col >= num_cols {
                return None;
            }
            let p = pivots[col];
            if p == 0 {
                pivots[col] = mask;
                rhs[col] = b;
                break;
            }
            mask ^= p;
            b ^= rhs[col];
        }
        if mask == 0 && b != 0 {
            return None;
        }
    }

    let out_words = num_cols.div_ceil(64);
    let mut sol = vec![0u64; out_words + 2];

    for c in (0..num_cols).rev() {
        let p = pivots[c];
        if p == 0 {
            continue;
        }
        let w = c >> 6;
        let shift = c & 63;
        let lo0 = sol[w] >> shift;
        let hi0 = if shift == 0 {
            0
        } else {
            sol[w + 1] << (64 - shift)
        };
        let win_lo = lo0 | hi0;

        let lo1 = sol[w + 1] >> shift;
        let hi1 = if shift == 0 {
            0
        } else {
            sol[w + 2] << (64 - shift)
        };
        let win_hi = lo1 | hi1;

        let win = (win_lo as u128) | ((win_hi as u128) << 64);
        let parity = ((win & (p & !1u128)).count_ones() as u8) & 1;
        if (rhs[c] ^ parity) != 0 {
            sol[w] |= 1u64 << shift;
        }
    }

    sol.truncate(out_words);
    Some(sol)
}

fn encode_elias_fano_starts(starts: &[u32], n: usize) -> (u8, Vec<u64>, Vec<u64>, Vec<u32>) {
    let num_buckets = starts.len() - 1;
    let n_ef = starts.len();
    let avg = n / num_buckets.max(1);
    let l = if avg <= 1 {
        0usize
    } else {
        (avg.ilog2() as usize).min(24)
    };

    let low_words_len = (n_ef * l).div_ceil(64);
    let mut low_words = vec![0u64; low_words_len];
    if l > 0 {
        for (i, &val) in starts.iter().enumerate() {
            write_bits_u64(&mut low_words, i * l, l, (val as u64) & ((1u64 << l) - 1));
        }
    }

    let max_pos = (n >> l) + n_ef;
    let high_words_len = max_pos.div_ceil(64);
    let mut high_words = vec![0u64; high_words_len];
    let mut samples = Vec::with_capacity(num_buckets / SELECT_SAMPLE_RATE);

    for (i, &val) in starts.iter().enumerate() {
        let pos = ((val as usize) >> l) + i;
        if i > 0 && i % SELECT_SAMPLE_RATE == 0 {
            samples.push(pos as u32);
        }
        high_words[pos >> 6] |= 1u64 << (pos & 63);
    }

    (l as u8, low_words, high_words, samples)
}

fn encode_optimal_golomb_rice(
    starts: &[u32],
    codes: &[u32],
    n: usize,
    min_m: usize,
) -> (u8, u8, Vec<u64>, Vec<u64>, Vec<u32>, Vec<GrEscape>) {
    let num_buckets = codes.len();
    let mut best_cost_bits = usize::MAX;
    let mut best_k = 0usize;
    let mut best_sub = 0usize;

    for k in 0usize..=32 {
        let max_sub = ((min_m * k) >> 6).min(8);
        for c_sub in 0..=max_sub {
            let total_rem_bits = ((n * k) >> 6) - c_sub * num_buckets;
            let mut unary_bits = 1usize; // initial sentinel 1-bit at pos 0
            let mut escapes = 0usize;
            for b in 0..num_buckets {
                let r_start = ((starts[b] as usize * k) >> 6) - c_sub * b;
                let r_end = ((starts[b + 1] as usize * k) >> 6) - c_sub * (b + 1);
                let r_len = (r_end - r_start).min(56);
                let q = if r_len >= 32 {
                    0usize
                } else {
                    (codes[b] >> r_len) as usize
                };
                if q < GR_ESCAPE_Q {
                    unary_bits += q + 1;
                } else {
                    unary_bits += GR_ESCAPE_Q + 1;
                    escapes += 1;
                }
            }
            let sel_bits = (num_buckets / SELECT_SAMPLE_RATE) * 32;
            let esc_bits = escapes * 64;
            let cost = total_rem_bits + unary_bits + sel_bits + esc_bits;
            if cost < best_cost_bits {
                best_cost_bits = cost;
                best_k = k;
                best_sub = c_sub;
            }
        }
    }

    let total_rem_bits = ((n * best_k) >> 6) - best_sub * num_buckets;
    let mut rem_words = vec![0u64; total_rem_bits.div_ceil(64)];
    let mut escapes = Vec::new();
    let mut unary_positions = Vec::with_capacity(num_buckets + 1);
    let mut curr_pos = 0usize;
    unary_positions.push(0usize);

    for b in 0..num_buckets {
        let r_start = ((starts[b] as usize * best_k) >> 6) - best_sub * b;
        let r_end = ((starts[b + 1] as usize * best_k) >> 6) - best_sub * (b + 1);
        let r_len = (r_end - r_start).min(56);
        let code = codes[b];
        let q = if r_len >= 32 {
            0usize
        } else {
            (code >> r_len) as usize
        };

        if q < GR_ESCAPE_Q {
            write_bits_u64(&mut rem_words, r_start, r_len, code as u64);
            curr_pos += q + 1;
        } else {
            escapes.push(GrEscape {
                bucket: b as u32,
                code,
            });
            curr_pos += GR_ESCAPE_Q + 1;
        }
        unary_positions.push(curr_pos);
    }

    let unary_words_len = (curr_pos + 1).div_ceil(64);
    let mut unary_words = vec![0u64; unary_words_len];
    let mut samples = Vec::with_capacity(num_buckets / SELECT_SAMPLE_RATE);

    for (i, &pos) in unary_positions.iter().enumerate() {
        if i > 0 && i % SELECT_SAMPLE_RATE == 0 {
            samples.push(pos as u32);
        }
        unary_words[pos >> 6] |= 1u64 << (pos & 63);
    }

    (
        best_k as u8,
        best_sub as u8,
        unary_words,
        rem_words,
        samples,
        escapes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{ModeTag, Offset, host_platform};

    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(GOLDEN);
            mix64(self.state)
        }
    }

    fn roundtrip_slab_and_meta(built: &BuiltMorphis) -> (AlignedSlab, MorphisMeta) {
        let mut builder = BytecodeBuilder::new(ModeTag::Block, host_platform());
        let meta = write_morphis_meta(&mut builder, built);
        let meta_off: Offset<MorphisMeta> = builder.push_pod(&meta);
        let slab = builder.finish(meta_off.raw_offset());
        let reserialized =
            AlignedSlab::from_serialized(slab.as_bytes(), ModeTag::Block, host_platform())
                .expect("slab CRC32 and header roundtrip must succeed");
        let loaded = *reserialized.get_pod(meta_off).unwrap();
        (reserialized, loaded)
    }

    fn verify_mphf_set(keys: &[u64], neg_queries: usize) -> BuiltMorphis {
        let n = keys.len();
        let built = build_morphis_u64(keys).unwrap_or_else(|| panic!("build failed for n={n}"));
        assert_eq!(built.len(), n);
        assert_eq!(built.is_empty(), n == 0);
        assert_eq!(built.key_slots.len(), n);

        let (slab, meta) = roundtrip_slab_and_meta(&built);
        let view = MorphisView::new(&slab, &meta);
        assert_eq!(view.len(), n);
        assert_eq!(view.is_empty(), n == 0);

        if n > 0 {
            let mut seen = vec![false; n];
            for (i, &k) in keys.iter().enumerate() {
                let slot = view.index_u64(k);
                assert!(slot < n, "slot {slot} >= n={n}");
                assert_eq!(slot, built.key_slots[i] as usize);
                assert!(!seen[slot], "duplicate slot {slot} at n={n}");
                seen[slot] = true;
            }
            assert!(seen.into_iter().all(|x| x));
        }

        let mut rng = SplitMix64::new(0xa5a5_5a5a_f0f0_0f0f ^ (n as u64));
        for _ in 0..neg_queries {
            let neg = rng.next_u64();
            let slot = view.index_u64(neg);
            if n == 0 {
                assert_eq!(slot, 0);
            } else {
                assert!(slot < n, "negative query returned {slot} >= n={n}");
            }
        }

        built
    }

    #[test]
    fn empty_singleton_and_small_sweep() {
        let empty = verify_mphf_set(&[], 1_000);
        assert_eq!(empty.metadata_bytes(), 0);
        assert_eq!(empty.bits_per_key(), 0.0);

        let single = verify_mphf_set(&[0xdead_beef_cafe_babe], 1_000);
        assert_eq!(single.key_slots, vec![0]);

        for n in 2..=100 {
            let mut rng = SplitMix64::new(0x1122_3344_5566_7788 ^ (n as u64));
            let keys: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
            verify_mphf_set(&keys, 500);
        }
    }

    #[test]
    fn medium_and_large_space_and_negative_queries() {
        let mut rng_med = SplitMix64::new(0x5009_5009_1234_5678);
        let keys_med: Vec<u64> = (0..5_009).map(|_| rng_med.next_u64()).collect();
        let built_med = verify_mphf_set(&keys_med, 25_000);
        assert!(
            built_med.bits_per_key() < 1.80,
            "unexpected medium bpk: {}",
            built_med.bits_per_key()
        );

        let mut rng_10k = SplitMix64::new(0x1000_0000_abcd_ef01);
        let keys_10k: Vec<u64> = (0..10_000).map(|_| rng_10k.next_u64()).collect();
        let built_10k = verify_mphf_set(&keys_10k, 25_000);
        assert!(
            built_10k.bits_per_key() < 1.72,
            "expected bits_per_key < 1.72 on 10,000 keys (including 88B header), got {:.4}",
            built_10k.bits_per_key()
        );

        let mut rng_large = SplitMix64::new(0x5000_0000_9abc_def0);
        let keys_large: Vec<u64> = (0..50_000).map(|_| rng_large.next_u64()).collect();
        let built_large = verify_mphf_set(&keys_large, 100_000);
        let bpk = built_large.bits_per_key();
        assert!(
            bpk < 1.68,
            "expected bits_per_key < 1.68 on 50,000 keys, got {bpk:.4}"
        );
    }

    #[test]
    fn duplicate_key_rejection_and_pair_bijection() {
        assert!(build_morphis_u64(&[42, 42]).is_none());
        assert!(build_morphis_u64(&[1, 2, 3, 4, 2]).is_none());

        for s0 in [0u32, 1, 2, 7, 255, 4095, 32_767, 65_535] {
            for s1 in [0u32, 1, 2, 7, 255, 4095, 32_767, 65_535] {
                let code = pair_encode(s0, s1);
                assert_eq!(pair_decode(code), (s0, s1));
            }
        }
        let _ = pair_decode(u32::MAX);
    }
}
