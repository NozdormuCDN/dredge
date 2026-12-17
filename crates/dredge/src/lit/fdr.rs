use crate::common::{
    AlignedSlab, BytecodeBuilder, MmBitLayout, Offset, ReportId, SimdLevel, SliceOffset,
};
use crate::lit::confirm::{
    ConfirmHeader, ConfirmView, LiteralDef, canonical_lit_key, compile_confirm, fold_ascii_upper,
};
use crate::lit::hwlm::{HwlmTable, compile_hwlm_auto, exec_hwlm_leaf};
use bytemuck::{Pod, Zeroable};
use dredge_simd::detect_flood_end;
use indexmap::{IndexMap, IndexSet};
use smallvec::SmallVec;

pub const FDR_HASH_BIGRAM: u8 = 0;
pub const FDR_HASH_TRIGRAM: u8 = 1;
const FDR_TRIGRAM_CUTOFF: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FdrHeader {
    pub bucket_groups: [u64; 8],
    pub start_mask: u64,
    pub table: SliceOffset<u64>,
    pub confirms: [Offset<ConfirmHeader>; 8],
    pub short_sub: Offset<HwlmTable>,
    pub domain_mask: u32,
    pub max_lit_len: u32,
    pub flood_unsafe: [u8; 256],
    pub stride: u8,
    pub num_buckets: u8,
    pub hash_mode: u8,
    pub pad: [u8; 1],
}

static ZONE_OR_MASK: [[u8; 16]; 17] = [
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0x00,
    ],
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff,
    ],
];

const FDR_CASE_FOLD_U64: u64 = 0xDFDF_DFDF_DFDF_DFDF;

/// Full-rank-12 $\mathbb{F}_2$ case-folded bigram hash over an 8-byte word.
///
/// For any lane `k <= 6` and `dmask <= 0x1FFF`, `(fdr_fold_word(w) >> (8 * k)) & dmask`
/// equals `fdr_pair_index(b_k, b_{k+1}, dmask)` with zero bit leakage from `b_{k+2}`
/// (`12 + 3 = 15 < 16`) and maps all $64 \times 64 = 4,096$ case-folded printable ASCII
/// bigrams bijectively into `0..4096` (`32 KB` L1d-resident table).
#[inline(always)]
fn fdr_fold_word(w: u64) -> u64 {
    let wf = w & FDR_CASE_FOLD_U64;
    wf ^ (wf >> 1) ^ (wf >> 3)
}

#[inline(always)]
fn fdr_pair_index(b0: u8, b1: u8, dmask: u32) -> usize {
    let p16 = ((b0 & 0xDF) as u32) | (((b1 & 0xDF) as u32) << 8);
    ((p16 ^ (p16 >> 1) ^ (p16 >> 3)) & dmask) as usize
}

/// Word-parallel zero-multiply 3-byte backward trigram hash over an 8-byte word.
///
/// For any lane `k <= 5` and `dmask <= 0x1FFF`, `(fdr_trigram_fold64(w) >> (8 * k)) & dmask`
/// equals `fdr_trigram_index(b_k, b_{k+1}, b_{k+2}, dmask)` with zero bit leakage from `b_{k+3}`
/// (`12 + 10 = 22 < 24`).
#[inline(always)]
fn fdr_trigram_fold64(w: u64) -> u64 {
    let wf = w & FDR_CASE_FOLD_U64;
    wf ^ (wf >> 2) ^ (wf >> 6) ^ (wf >> 10)
}

#[inline(always)]
fn fdr_trigram_index(b0: u8, b1: u8, b2: u8, dmask: u32) -> usize {
    let t24 = ((b0 & 0xDF) as u32) | (((b1 & 0xDF) as u32) << 8) | (((b2 & 0xDF) as u32) << 16);
    ((t24 ^ (t24 >> 2) ^ (t24 >> 6) ^ (t24 >> 10)) & dmask) as usize
}

pub(crate) fn is_uniform_caseless(bytes: &[u8]) -> Option<u8> {
    let first = fold_ascii_upper(*bytes.first()?);
    if bytes.iter().all(|&b| fold_ascii_upper(b) == first) {
        Some(first)
    } else {
        None
    }
}

struct LitCluster {
    eff_len: usize,
    rev_tail: [u8; 8],
    items: Vec<LiteralDef>,
}

fn dp_partition_clusters(
    mut clusters: Vec<LitCluster>,
    bucket_base: usize,
    bucket_count: usize,
    out_buckets: &mut [Vec<LiteralDef>; 8],
    out_mins: &mut [usize; 8],
) -> usize {
    if clusters.is_empty() || bucket_count == 0 {
        return 0;
    }
    clusters.sort_by_key(|c| (c.eff_len, c.rev_tail));
    if clusters.len() <= bucket_count {
        let used = clusters.len();
        for (i, cl) in clusters.into_iter().enumerate() {
            let b = bucket_base + (used - 1 - i);
            out_mins[b] = cl.eff_len;
            out_buckets[b] = cl.items;
        }
        return used;
    }

    let max_per_macro = (clusters.len() / 512).max(1);
    let mut macros: Vec<(usize, usize, Vec<LitCluster>)> = Vec::new();
    for cl in clusters {
        let start_new = match macros.last() {
            None => true,
            Some((cur_len, cnt, _)) => *cur_len != cl.eff_len || *cnt >= max_per_macro,
        };
        if start_new {
            macros.push((cl.eff_len, 1, vec![cl]));
        } else {
            let last = macros.last_mut().unwrap();
            last.1 += 1;
            last.2.push(cl);
        }
    }

    let m = macros.len();
    let k_buckets = bucket_count.min(m);
    let mut prefix_counts = vec![0usize; m + 1];
    for i in 0..m {
        prefix_counts[i + 1] = prefix_counts[i] + macros[i].1;
    }

    let bucket_cost = |start: usize, end: usize| -> f64 {
        let cnt = (prefix_counts[end] - prefix_counts[start]) as f64;
        let len = macros[start].0 as f64;
        cnt.powi(2) * len.powi(-5)
    };

    let mut dp = vec![vec![f64::INFINITY; k_buckets + 1]; m + 1];
    let mut next_split = vec![vec![m; k_buckets + 1]; m + 1];
    dp[m][0] = 0.0;

    for b in 1..=k_buckets {
        for i in 0..=(m - b) {
            let mut best = f64::INFINITY;
            let mut best_j = i + 1;
            for (j, dp_j) in dp.iter().enumerate().take((m - (b - 1)) + 1).skip(i + 1) {
                let rem = dp_j[b - 1];
                if rem.is_infinite() {
                    continue;
                }
                let c = bucket_cost(i, j) + rem;
                if c < best {
                    best = c;
                    best_j = j;
                }
            }
            dp[i][b] = best;
            next_split[i][b] = best_j;
        }
    }

    let mut cur = 0usize;
    for step in 0..k_buckets {
        let nxt = next_split[cur][k_buckets - step];
        let b = bucket_base + (k_buckets - 1 - step);
        out_mins[b] = macros[cur].0;
        for (_, _, cl_list) in &mut macros[cur..nxt] {
            for cl in cl_list.drain(..) {
                out_buckets[b].extend(cl.items);
            }
        }
        cur = nxt;
    }
    k_buckets
}

pub(crate) fn build_clusters_and_partition(
    literals: Vec<LiteralDef>,
) -> (
    usize,
    [usize; 8],
    [Vec<LiteralDef>; 8],
    usize,
    usize,
    usize,
    usize,
) {
    let mut map: IndexMap<(Vec<u8>, bool), Vec<LiteralDef>> =
        IndexMap::with_capacity(literals.len());
    for lit in literals {
        let key = canonical_lit_key(&lit.bytes, lit.caseless);
        map.entry(key).or_default().push(lit);
    }
    let unique_count = map.len();
    let mut root_clusters = Vec::new();
    let mut down_clusters = Vec::new();
    let mut root_min_len = usize::MAX;
    let mut len2_count = 0usize;

    for ((norm, _), items) in map {
        let eff_len = norm.len().min(8);
        if eff_len <= 2 {
            len2_count += 1;
        }
        let mut rev_tail = [0u8; 8];
        for k in 0..eff_len {
            rev_tail[k] = norm[norm.len() - 1 - k];
        }
        let is_root = items.iter().any(|l| (l.groups & 1) != 0);
        let cl = LitCluster {
            eff_len,
            rev_tail,
            items,
        };
        if is_root {
            root_min_len = root_min_len.min(eff_len);
            root_clusters.push(cl);
        } else {
            down_clusters.push(cl);
        }
    }
    let root_unique_count = root_clusters.len();

    let mut out_buckets: [Vec<LiteralDef>; 8] = Default::default();
    let mut out_mins = [usize::MAX; 8];

    let num_buckets = if root_clusters.is_empty() || down_clusters.is_empty() {
        let mut all = root_clusters;
        all.extend(down_clusters);
        dp_partition_clusters(all, 0, 8, &mut out_buckets, &mut out_mins)
    } else if root_clusters.len() + down_clusters.len() <= 8 {
        let used_r = dp_partition_clusters(root_clusters, 0, 8, &mut out_buckets, &mut out_mins);
        let used_d = dp_partition_clusters(
            down_clusters,
            used_r,
            8 - used_r,
            &mut out_buckets,
            &mut out_mins,
        );
        used_r + used_d
    } else {
        let r_cnt = root_clusters.len();
        let total = r_cnt + down_clusters.len();
        let r_buckets = ((r_cnt * 8 + total / 2) / total).clamp(2, 6);
        let used_r =
            dp_partition_clusters(root_clusters, 0, r_buckets, &mut out_buckets, &mut out_mins);
        let used_d = dp_partition_clusters(
            down_clusters,
            used_r,
            8 - used_r,
            &mut out_buckets,
            &mut out_mins,
        );
        used_r + used_d
    };

    for (b, list) in out_buckets.iter_mut().enumerate().take(num_buckets) {
        for lit in list {
            lit.bucket = b as u8;
        }
    }

    let eff_root_min = if root_min_len == usize::MAX {
        out_mins[..num_buckets].iter().copied().min().unwrap_or(1)
    } else {
        root_min_len
    };

    (
        num_buckets,
        out_mins,
        out_buckets,
        unique_count,
        root_unique_count,
        eff_root_min,
        len2_count,
    )
}

pub fn compile_fdr(builder: &mut BytecodeBuilder, literals: Vec<LiteralDef>) -> Offset<FdrHeader> {
    let all_groups_unit = literals.iter().all(|l| l.groups == 1);
    if literals.len() >= 400 {
        let mut short_keys = IndexSet::new();
        let mut long_keys = IndexSet::new();
        for lit in &literals {
            let key = canonical_lit_key(&lit.bytes, lit.caseless);
            if lit.bytes.len() < FDR_TRIGRAM_CUTOFF {
                short_keys.insert(key);
            } else {
                long_keys.insert(key);
            }
        }
        if long_keys.len() >= 400
            && (short_keys.is_empty() || (all_groups_unit && short_keys.len() <= 256))
        {
            let (short_lits, long_lits): (Vec<LiteralDef>, Vec<LiteralDef>) = literals
                .into_iter()
                .partition(|l| l.bytes.len() < FDR_TRIGRAM_CUTOFF);
            let short_sub = if short_lits.is_empty() {
                Offset::null()
            } else {
                let platform = builder.platform();
                compile_hwlm_auto(builder, short_lits, platform)
            };
            return compile_fdr_trigram(builder, long_lits, short_sub);
        }
    }

    compile_fdr_bigram(builder, literals)
}

fn compile_fdr_trigram(
    builder: &mut BytecodeBuilder,
    literals: Vec<LiteralDef>,
    short_sub: Offset<HwlmTable>,
) -> Offset<FdrHeader> {
    let mut map: IndexMap<(Vec<u8>, bool), Vec<LiteralDef>> =
        IndexMap::with_capacity(literals.len());
    for lit in literals {
        debug_assert!(lit.bytes.len() >= FDR_TRIGRAM_CUTOFF);
        let key = canonical_lit_key(&lit.bytes, lit.caseless);
        map.entry(key).or_default().push(lit);
    }
    let unique_count = map.len();

    let mut clusters = Vec::with_capacity(unique_count);
    for ((norm, _), items) in map {
        let eff_len = norm.len().min(10);
        let rt_len = norm.len().min(8);
        let mut rev_tail = [0u8; 8];
        for k in 0..rt_len {
            rev_tail[k] = norm[norm.len() - 1 - k];
        }
        clusters.push(LitCluster {
            eff_len,
            rev_tail,
            items,
        });
    }

    let mut per_bucket_lits: [Vec<LiteralDef>; 8] = Default::default();
    let mut bucket_mins = [usize::MAX; 8];
    let num_buckets = dp_partition_clusters(clusters, 0, 8, &mut per_bucket_lits, &mut bucket_mins);

    for (b, list) in per_bucket_lits.iter_mut().enumerate().take(num_buckets) {
        for lit in list {
            lit.bucket = b as u8;
        }
    }

    let global_min = bucket_mins[..num_buckets]
        .iter()
        .copied()
        .min()
        .unwrap_or(FDR_TRIGRAM_CUTOFF);
    let stride = if unique_count <= 900 && global_min >= 6 {
        4usize
    } else {
        2usize
    };
    let domain_bits = if unique_count >= 3500 { 14u32 } else { 13u32 };
    let domain_mask = (1u32 << domain_bits) - 1;
    let table_len = 1usize << domain_bits;

    let mut folded_reps = [0u8; 128];
    let mut rep_cnt = 0usize;
    for b in 0..=255u8 {
        if (b & 0x20) == 0 {
            folded_reps[rep_cnt] = b;
            rep_cnt += 1;
        }
    }

    let mut default_mask = !0u64;
    let mut table = vec![!0u64; table_len];
    let mut bucket_groups = [0u64; 8];
    let mut flood_unsafe = [0u8; 256];
    let mut max_lit_len = 0u32;
    let mut start_mask = 0u64;

    for b in 0..num_buckets {
        let min_l = bucket_mins[b];
        for pos in 0..min_l.saturating_sub(1).min(8) {
            start_mask |= 1u64 << (pos * 8 + b);
        }

        let mut unique_tails: IndexSet<([u8; 10], u8)> =
            IndexSet::with_capacity(per_bucket_lits[b].len());
        for lit in &per_bucket_lits[b] {
            bucket_groups[b] |= lit.groups;
            max_lit_len = max_lit_len.max(lit.bytes.len() as u32);
            if let Some(u) = is_uniform_caseless(&lit.bytes) {
                flood_unsafe[u as usize] = 1;
            }
            let sz = lit.bytes.len().min(10);
            let mut tail_arr = [0u8; 10];
            for (dst, &src) in tail_arr[..sz]
                .iter_mut()
                .zip(&lit.bytes[lit.bytes.len() - sz..])
            {
                *dst = src & 0xDF;
            }
            unique_tails.insert((tail_arr, sz as u8));
        }

        let mut exact_indices: IndexSet<usize> = IndexSet::with_capacity(unique_tails.len());
        let mut wild2_pairs: IndexSet<(u8, u8)> = IndexSet::new();

        for pos in 0..8usize {
            let bit = 1u64 << (pos * 8 + b);
            let inv_bit = !bit;
            exact_indices.clear();
            wild2_pairs.clear();
            let mut all_dc = false;

            for &(ref tail, sz_u8) in &unique_tails {
                let sz = sz_u8 as usize;
                if pos + 2 < sz {
                    exact_indices.insert(fdr_trigram_index(
                        tail[sz - 3 - pos],
                        tail[sz - 2 - pos],
                        tail[sz - 1 - pos],
                        domain_mask,
                    ));
                } else if pos + 1 < sz {
                    wild2_pairs.insert((tail[0], tail[1]));
                } else {
                    all_dc = true;
                    break;
                }
            }

            if all_dc {
                default_mask &= inv_bit;
                continue;
            }

            for &idx in &exact_indices {
                table[idx] &= inv_bit;
            }
            for &(t0, t1) in &wild2_pairs {
                for &c0 in &folded_reps {
                    table[fdr_trigram_index(c0, t0, t1, domain_mask)] &= inv_bit;
                }
            }
        }
    }

    for entry in &mut table {
        *entry &= default_mask;
    }

    let mut confirms = [Offset::null(); 8];
    for b in 0..num_buckets {
        confirms[b] = compile_confirm(builder, &per_bucket_lits[b]);
    }
    let table_off = builder.push_slice(&table);
    builder.push_pod(&FdrHeader {
        bucket_groups,
        start_mask,
        table: table_off,
        confirms,
        short_sub,
        domain_mask,
        max_lit_len,
        flood_unsafe,
        stride: stride as u8,
        num_buckets: num_buckets as u8,
        hash_mode: FDR_HASH_TRIGRAM,
        pad: [0; 1],
    })
}

fn compile_fdr_bigram(
    builder: &mut BytecodeBuilder,
    literals: Vec<LiteralDef>,
) -> Offset<FdrHeader> {
    let (
        num_buckets,
        bucket_mins,
        per_bucket_lits,
        unique_count,
        root_unique_count,
        root_min_len,
        len2_count,
    ) = build_clusters_and_partition(literals);
    let global_min = bucket_mins[..num_buckets]
        .iter()
        .copied()
        .min()
        .unwrap_or(1);

    let _ = (root_unique_count, root_min_len, len2_count);
    let stride = if global_min <= 1 {
        1usize
    } else if global_min >= 4 && unique_count <= 450 {
        4usize
    } else if global_min >= 2 && unique_count <= 1_600 {
        2usize
    } else {
        1usize
    };

    let domain_bits = if unique_count < 150 {
        11u32
    } else if unique_count <= 6_000 {
        12u32
    } else {
        13u32
    };

    let domain_mask = (1u32 << domain_bits) - 1;
    let table_len = 1usize << domain_bits;

    let mut folded_reps = [0u8; 128];
    let mut rep_cnt = 0usize;
    for b in 0..=255u8 {
        if (b & 0x20) == 0 {
            folded_reps[rep_cnt] = b;
            rep_cnt += 1;
        }
    }
    debug_assert_eq!(rep_cnt, 128);

    let mut default_mask = !0u64;
    let mut table = vec![!0u64; table_len];
    let mut bucket_groups = [0u64; 8];
    let mut flood_unsafe = [0u8; 256];
    let mut max_lit_len = 0u32;
    let mut start_mask = 0u64;

    for b in 0..num_buckets {
        let min_l = bucket_mins[b];
        for pos in 0..min_l.saturating_sub(1).min(8) {
            start_mask |= 1u64 << (pos * 8 + b);
        }

        let mut unique_tails: IndexSet<([u8; 8], u8)> =
            IndexSet::with_capacity(per_bucket_lits[b].len());
        for lit in &per_bucket_lits[b] {
            bucket_groups[b] |= lit.groups;
            max_lit_len = max_lit_len.max(lit.bytes.len() as u32);
            if let Some(u) = is_uniform_caseless(&lit.bytes) {
                flood_unsafe[u as usize] = 1;
            }
            let sz = lit.bytes.len().min(8);
            let mut tail_arr = [0u8; 8];
            for (dst, &src) in tail_arr[..sz]
                .iter_mut()
                .zip(&lit.bytes[lit.bytes.len() - sz..])
            {
                *dst = src & 0xDF;
            }
            unique_tails.insert((tail_arr, sz as u8));
        }

        let mut exact_indices: IndexSet<usize> = IndexSet::with_capacity(unique_tails.len());
        let mut wildcard_c0: [bool; 256] = [false; 256];
        let mut wildcard_c1: [bool; 256] = [false; 256];

        for pos in 0..8usize {
            let bit = 1u64 << (pos * 8 + b);
            let inv_bit = !bit;
            exact_indices.clear();
            wildcard_c0.fill(false);
            wildcard_c1.fill(false);
            let mut all_dc = false;

            for &(ref tail, sz_u8) in &unique_tails {
                let sz = sz_u8 as usize;
                if pos > sz {
                    all_dc = true;
                    break;
                } else if pos == sz {
                    wildcard_c1[tail[0] as usize] = true;
                } else if pos == 0 {
                    wildcard_c0[tail[sz - 1] as usize] = true;
                } else {
                    exact_indices.insert(fdr_pair_index(
                        tail[sz - 1 - pos],
                        tail[sz - pos],
                        domain_mask,
                    ));
                }
            }

            if all_dc {
                default_mask &= inv_bit;
                continue;
            }

            for &idx in &exact_indices {
                table[idx] &= inv_bit;
            }
            for (c0, &need) in wildcard_c0.iter().enumerate() {
                if need {
                    let c0_u8 = c0 as u8;
                    for &c1_u8 in &folded_reps {
                        table[fdr_pair_index(c0_u8, c1_u8, domain_mask)] &= inv_bit;
                    }
                }
            }
            for (c1, &need) in wildcard_c1.iter().enumerate() {
                if need {
                    let c1_u8 = c1 as u8;
                    for &c0_u8 in &folded_reps {
                        table[fdr_pair_index(c0_u8, c1_u8, domain_mask)] &= inv_bit;
                    }
                }
            }
        }
    }

    for entry in &mut table {
        *entry &= default_mask;
    }

    let mut confirms = [Offset::null(); 8];
    for b in 0..num_buckets {
        confirms[b] = compile_confirm(builder, &per_bucket_lits[b]);
    }
    let table_off = builder.push_slice(&table);
    builder.push_pod(&FdrHeader {
        bucket_groups,
        start_mask,
        table: table_off,
        confirms,
        short_sub: Offset::null(),
        domain_mask,
        max_lit_len,
        flood_unsafe,
        stride: stride as u8,
        num_buckets: num_buckets as u8,
        hash_mode: FDR_HASH_BIGRAM,
        pad: [0; 1],
    })
}

#[inline(always)]
fn compute_active_bmask(header: &FdrHeader, groups: u64) -> (u8, u64) {
    let nb = header.num_buckets as usize;
    let mut m = 0u8;
    for (b, &bg) in header.bucket_groups.iter().enumerate().take(nb) {
        if (bg & groups) != 0 {
            m |= 1u8 << b;
        }
    }
    (m, (m as u64) * 0x0101_0101_0101_0101u64)
}

#[inline]
fn first_flood_probe_offset(buf: &[u8]) -> usize {
    if buf.len() < 256 {
        return usize::MAX;
    }
    let check_at = |off: usize| -> bool {
        let a = u128::from_le_bytes(buf[off..off + 16].try_into().unwrap());
        let b = u128::from_le_bytes(buf[off + 16..off + 32].try_into().unwrap());
        a == b
    };
    let mid = (buf.len() / 2) & !15;
    let tail = (buf.len() - 32) & !15;
    if check_at(0) {
        16
    } else if check_at(mid) {
        mid.max(16)
    } else if check_at(tail) {
        tail.max(16)
    } else {
        usize::MAX
    }
}

#[inline(always)]
fn byte_shift_left_u128(v: u128, shift_bytes: usize) -> u128 {
    if shift_bytes >= 16 {
        0
    } else {
        v << (shift_bytes * 8)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn drain_zone_conf<F>(
    slab: &AlignedSlab,
    raw_conf: u64,
    half_off: usize,
    zone_ptr: *const u8,
    real_base_pos: isize,
    hist_len: usize,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    active_bmask: &mut u8,
    active_x8: &mut u64,
    header: &FdrHeader,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut conf = raw_conf & *active_x8;
    while conf != 0 {
        let bit = conf.trailing_zeros() as usize;
        conf &= conf - 1;
        let b_idx = bit & 7;
        if (*active_bmask & (1u8 << b_idx)) == 0 {
            continue;
        }
        let chdr = slab.get_pod(header.confirms[b_idx]).unwrap();
        let cv = ConfirmView::new(slab, chdr);
        let byte_in_iter = half_off + (bit >> 3);
        let end_pos = (real_base_pos + (byte_in_iter as isize)) as usize;
        let raw_u64 = unsafe {
            (zone_ptr.add(byte_in_iter).sub(7) as *const u64)
                .read_unaligned()
                .to_le()
        };
        let total_avail = hist_len + end_pos + 1;
        let prev_groups = *groups;
        if !cv.verify_raw_u64(
            raw_u64,
            total_avail,
            history,
            buf,
            end_pos,
            1u64 << b_idx,
            groups,
            exhausted,
            last_ekey,
            on_hit,
        ) {
            return false;
        }
        if *groups != prev_groups {
            let (nbm, nx8) = compute_active_bmask(header, *groups);
            *active_bmask = nbm;
            *active_x8 = nx8;
            if bit < 63 {
                conf |= raw_conf & nx8 & (!0u64 << (bit + 1));
            }
        }
    }
    true
}

#[inline(always)]
fn step_16_u128(
    it_ptr: *const u8,
    stride: usize,
    hash_mode: u8,
    dmask: u64,
    ft_ptr: *const u64,
    state: &mut u128,
) -> (u64, u64) {
    let l = |idx: u64| -> u128 { unsafe { *ft_ptr.add(idx as usize) as u128 } };

    if hash_mode == FDR_HASH_TRIGRAM {
        let raw_lo = unsafe { (it_ptr.sub(2) as *const u64).read_unaligned().to_le() };
        let w_lo = fdr_trigram_fold64(raw_lo);

        if stride == 4 {
            let raw_hi4 = unsafe { (it_ptr.add(6) as *const u64).read_unaligned().to_le() };
            let w_hi4 = fdr_trigram_fold64(raw_hi4);
            let st0 = l(w_lo & dmask);
            let st4 = l((w_lo >> 32) & dmask) << 32;
            let st8 = l(w_hi4 & dmask);
            let st12 = l((w_hi4 >> 32) & dmask) << 32;
            let half0 = *state | st0 | st4;
            let conf0 = !(half0 as u64);
            let half1 = (half0 >> 64) | st8 | st12;
            let conf8 = !(half1 as u64);
            *state = half1 >> 64;
            return (conf0, conf8);
        }

        let raw_mid = unsafe { (it_ptr.add(4) as *const u64).read_unaligned().to_le() };
        let raw_hi = unsafe { (it_ptr.add(8) as *const u64).read_unaligned().to_le() };
        let w_mid = fdr_trigram_fold64(raw_mid);
        let w_hi = fdr_trigram_fold64(raw_hi);

        let st0 = l(w_lo & dmask);
        let st2 = l((w_lo >> 16) & dmask) << 16;
        let st4 = l((w_lo >> 32) & dmask) << 32;
        let st6 = l(w_mid & dmask) << 48;
        let st8 = l((w_mid >> 16) & dmask);
        let st10 = l((w_mid >> 32) & dmask) << 16;
        let st12 = l((w_hi >> 16) & dmask) << 32;
        let st14 = l((w_hi >> 32) & dmask) << 48;

        let even0 = st0 | st2 | st4 | st6;
        let even8 = st8 | st10 | st12 | st14;
        let half0 = *state | even0;
        let conf0 = !(half0 as u64);
        let half1 = (half0 >> 64) | even8;
        let conf8 = !(half1 as u64);
        *state = half1 >> 64;
        return (conf0, conf8);
    }

    let raw0 = unsafe { (it_ptr as *const u64).read_unaligned().to_le() };
    let raw1 = unsafe { (it_ptr.add(8) as *const u64).read_unaligned().to_le() };
    let w0 = fdr_fold_word(raw0);
    let w1 = fdr_fold_word(raw1);
    let lu = l;

    let st0 = lu(w0 & dmask);
    let st4 = lu((w0 >> 32) & dmask) << 32;
    let st8 = lu(w1 & dmask);
    let st12 = lu((w1 >> 32) & dmask) << 32;

    if stride == 4 {
        let half0 = *state | st0 | st4;
        let conf0 = !(half0 as u64);
        let half1 = (half0 >> 64) | st8 | st12;
        let conf8 = !(half1 as u64);
        *state = half1 >> 64;
        return (conf0, conf8);
    }

    let st2 = lu((w0 >> 16) & dmask) << 16;
    let st6 = lu((w0 >> 48) & dmask) << 48;
    let st10 = lu((w1 >> 16) & dmask) << 16;
    let st14 = lu((w1 >> 48) & dmask) << 48;

    let even0 = st0 | st2 | st4 | st6;
    let even8 = st8 | st10 | st12 | st14;

    if stride == 2 {
        let half0 = *state | even0;
        let conf0 = !(half0 as u64);
        let half1 = (half0 >> 64) | even8;
        let conf8 = !(half1 as u64);
        *state = half1 >> 64;
        return (conf0, conf8);
    }

    let h7 = fdr_pair_index((raw0 >> 56) as u8, raw1 as u8, dmask as u32) as u64;
    let b16 = unsafe { *it_ptr.add(16) };
    let tail15 = fdr_pair_index((raw1 >> 56) as u8, b16, dmask as u32) as u64;

    let odd0 = (lu((w0 >> 8) & dmask) << 8)
        | (lu((w0 >> 24) & dmask) << 24)
        | (lu((w0 >> 40) & dmask) << 40)
        | (lu(h7) << 56);
    let odd8 = (lu((w1 >> 8) & dmask) << 8)
        | (lu((w1 >> 24) & dmask) << 24)
        | (lu((w1 >> 40) & dmask) << 40)
        | (lu(tail15) << 56);

    let half0 = *state | even0 | odd0;
    let conf0 = !(half0 as u64);
    let half1 = (half0 >> 64) | even8 | odd8;
    let conf8 = !(half1 as u64);
    *state = half1 >> 64;
    (conf0, conf8)
}

macro_rules! impl_step_16_x86 {
    ($fn_name:ident, $feat:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn $fn_name<const STRIDE: usize, const TRIGRAM: bool>(
            it_ptr: *const u8,
            dmask: u64,
            ft_ptr: *const u64,
            s: &mut core::arch::x86_64::__m128i,
        ) -> (u64, u64) {
            use core::arch::x86_64::*;

            let load_ft = |idx: u64| -> __m128i {
                unsafe { _mm_loadl_epi64(ft_ptr.add(idx as usize) as *const __m128i) }
            };

            if TRIGRAM {
                let raw_lo = unsafe { (it_ptr.sub(2) as *const u64).read_unaligned().to_le() };
                let w_lo = fdr_trigram_fold64(raw_lo);

                if STRIDE == 4 {
                    let raw_hi4 = unsafe { (it_ptr.add(6) as *const u64).read_unaligned().to_le() };
                    let w_hi4 = fdr_trigram_fold64(raw_hi4);
                    let st0 = load_ft(w_lo & dmask);
                    let st4 = _mm_bslli_si128(load_ft((w_lo >> 32) & dmask), 4);
                    let st8 = load_ft(w_hi4 & dmask);
                    let st12 = _mm_bslli_si128(load_ft((w_hi4 >> 32) & dmask), 4);

                    let half0 = _mm_or_si128(*s, _mm_or_si128(st0, st4));
                    let conf0 = !(_mm_cvtsi128_si64(half0) as u64);
                    let half1 = _mm_or_si128(_mm_bsrli_si128(half0, 8), _mm_or_si128(st8, st12));
                    let conf8 = !(_mm_cvtsi128_si64(half1) as u64);
                    *s = _mm_bsrli_si128(half1, 8);
                    return (conf0, conf8);
                }

                let raw_mid = unsafe { (it_ptr.add(4) as *const u64).read_unaligned().to_le() };
                let raw_hi = unsafe { (it_ptr.add(8) as *const u64).read_unaligned().to_le() };
                let w_mid = fdr_trigram_fold64(raw_mid);
                let w_hi = fdr_trigram_fold64(raw_hi);

                let st0 = load_ft(w_lo & dmask);
                let st2 = _mm_bslli_si128(load_ft((w_lo >> 16) & dmask), 2);
                let st4 = _mm_bslli_si128(load_ft((w_lo >> 32) & dmask), 4);
                let st6 = _mm_bslli_si128(load_ft(w_mid & dmask), 6);
                let st8 = load_ft((w_mid >> 16) & dmask);
                let st10 = _mm_bslli_si128(load_ft((w_mid >> 32) & dmask), 2);
                let st12 = _mm_bslli_si128(load_ft((w_hi >> 16) & dmask), 4);
                let st14 = _mm_bslli_si128(load_ft((w_hi >> 32) & dmask), 6);

                let even0 = _mm_or_si128(_mm_or_si128(st0, st2), _mm_or_si128(st4, st6));
                let even8 = _mm_or_si128(_mm_or_si128(st8, st10), _mm_or_si128(st12, st14));
                let half0 = _mm_or_si128(*s, even0);
                let conf0 = !(_mm_cvtsi128_si64(half0) as u64);
                let half1 = _mm_or_si128(_mm_bsrli_si128(half0, 8), even8);
                let conf8 = !(_mm_cvtsi128_si64(half1) as u64);
                *s = _mm_bsrli_si128(half1, 8);
                return (conf0, conf8);
            }

            let raw0 = unsafe { (it_ptr as *const u64).read_unaligned().to_le() };
            let raw1 = unsafe { (it_ptr.add(8) as *const u64).read_unaligned().to_le() };
            let w0 = fdr_fold_word(raw0);
            let w1 = fdr_fold_word(raw1);

            let st0 = load_ft(w0 & dmask);
            let st4 = _mm_bslli_si128(load_ft((w0 >> 32) & dmask), 4);
            let st8 = load_ft(w1 & dmask);
            let st12 = _mm_bslli_si128(load_ft((w1 >> 32) & dmask), 4);

            if STRIDE == 4 {
                let half0 = _mm_or_si128(*s, _mm_or_si128(st0, st4));
                let conf0 = !(_mm_cvtsi128_si64(half0) as u64);
                let half1 = _mm_or_si128(_mm_bsrli_si128(half0, 8), _mm_or_si128(st8, st12));
                let conf8 = !(_mm_cvtsi128_si64(half1) as u64);
                *s = _mm_bsrli_si128(half1, 8);
                return (conf0, conf8);
            }

            let st2 = _mm_bslli_si128(load_ft((w0 >> 16) & dmask), 2);
            let st6 = _mm_bslli_si128(load_ft((w0 >> 48) & dmask), 6);
            let st10 = _mm_bslli_si128(load_ft((w1 >> 16) & dmask), 2);
            let st14 = _mm_bslli_si128(load_ft((w1 >> 48) & dmask), 6);

            let even0 = _mm_or_si128(_mm_or_si128(st0, st2), _mm_or_si128(st4, st6));
            let even8 = _mm_or_si128(_mm_or_si128(st8, st10), _mm_or_si128(st12, st14));

            if STRIDE == 2 {
                let half0 = _mm_or_si128(*s, even0);
                let conf0 = !(_mm_cvtsi128_si64(half0) as u64);
                let half1 = _mm_or_si128(_mm_bsrli_si128(half0, 8), even8);
                let conf8 = !(_mm_cvtsi128_si64(half1) as u64);
                *s = _mm_bsrli_si128(half1, 8);
                return (conf0, conf8);
            }

            let h7 = fdr_pair_index((raw0 >> 56) as u8, raw1 as u8, dmask as u32) as u64;
            let b16 = unsafe { *it_ptr.add(16) };
            let tail15 = fdr_pair_index((raw1 >> 56) as u8, b16, dmask as u32) as u64;

            let st1 = _mm_bslli_si128(load_ft((w0 >> 8) & dmask), 1);
            let st3 = _mm_bslli_si128(load_ft((w0 >> 24) & dmask), 3);
            let st5 = _mm_bslli_si128(load_ft((w0 >> 40) & dmask), 5);
            let st7 = _mm_bslli_si128(load_ft(h7), 7);

            let st9 = _mm_bslli_si128(load_ft((w1 >> 8) & dmask), 1);
            let st11 = _mm_bslli_si128(load_ft((w1 >> 24) & dmask), 3);
            let st13 = _mm_bslli_si128(load_ft((w1 >> 40) & dmask), 5);
            let st15 = _mm_bslli_si128(load_ft(tail15), 7);

            let odd0 = _mm_or_si128(_mm_or_si128(st1, st3), _mm_or_si128(st5, st7));
            let odd8 = _mm_or_si128(_mm_or_si128(st9, st11), _mm_or_si128(st13, st15));

            let half0 = _mm_or_si128(*s, _mm_or_si128(even0, odd0));
            let conf0 = !(_mm_cvtsi128_si64(half0) as u64);
            let half1 = _mm_or_si128(_mm_bsrli_si128(half0, 8), _mm_or_si128(even8, odd8));
            let conf8 = !(_mm_cvtsi128_si64(half1) as u64);
            *s = _mm_bsrli_si128(half1, 8);
            (conf0, conf8)
        }
    };
}

impl_step_16_x86!(step_16_sse42, "sse4.2");
impl_step_16_x86!(step_16_avx2, "avx2");

fn collect_short_sub_hits(
    slab: &AlignedSlab,
    sub_table: &HwlmTable,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: u64,
    level: SimdLevel,
    out: &mut SmallVec<[(usize, usize, ReportId); 8]>,
) {
    let mut g_copy = groups;
    if history.is_empty() && start_offset > 0 {
        let mut cb =
            |rep: ReportId, rel_end: usize, mlen: usize, _g: &mut u64, _ex: Option<&mut [u8]>| {
                out.push((start_offset + rel_end, mlen, rep));
                true
            };
        let _ = exec_hwlm_leaf(
            slab,
            sub_table,
            &[],
            &buf[start_offset..],
            &mut g_copy,
            None,
            level,
            &mut cb,
        );
    } else {
        let mut cb =
            |rep: ReportId, end_pos: usize, mlen: usize, _g: &mut u64, _ex: Option<&mut [u8]>| {
                if end_pos >= start_offset {
                    out.push((end_pos, mlen, rep));
                }
                true
            };
        let _ = exec_hwlm_leaf(
            slab,
            sub_table,
            history,
            buf,
            &mut g_copy,
            None,
            level,
            &mut cb,
        );
    }
    if out.len() > 1 {
        out.sort_by_key(|&(ep, _, _)| ep);
    }
}

pub fn exec_fdr<F>(
    slab: &AlignedSlab,
    header: &FdrHeader,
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
    if start_offset >= buf.len() {
        return true;
    }
    if header.short_sub.is_null() {
        return exec_fdr_core(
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

    let sub_table = slab.get_pod(header.short_sub).unwrap();
    let mut short_hits: SmallVec<[(usize, usize, ReportId); 8]> = SmallVec::new();
    collect_short_sub_hits(
        slab,
        sub_table,
        history,
        buf,
        start_offset,
        *groups,
        level,
        &mut short_hits,
    );

    if short_hits.is_empty() {
        return exec_fdr_core(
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

    let mut cursor = 0usize;
    let mut terminated = false;
    {
        let mut merged_cb = |rep: ReportId,
                             end_pos: usize,
                             mlen: usize,
                             g: &mut u64,
                             mut ex: Option<&mut [u8]>|
         -> bool {
            while cursor < short_hits.len() && short_hits[cursor].0 <= end_pos {
                let (sh_end, sh_len, sh_rep) = short_hits[cursor];
                cursor += 1;
                let ex_re = ex.as_deref_mut();
                if !on_hit(sh_rep, sh_end, sh_len, g, ex_re) {
                    terminated = true;
                    return false;
                }
            }
            if !on_hit(rep, end_pos, mlen, g, ex) {
                terminated = true;
                return false;
            }
            true
        };
        let _ = exec_fdr_core(
            slab,
            header,
            history,
            buf,
            start_offset,
            groups,
            exhausted,
            level,
            &mut merged_cb,
        );
    }

    if terminated {
        return false;
    }
    while cursor < short_hits.len() {
        let (sh_end, sh_len, sh_rep) = short_hits[cursor];
        cursor += 1;
        let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
        if !on_hit(sh_rep, sh_end, sh_len, groups, ex_slice) {
            return false;
        }
    }
    true
}

fn exec_fdr_core<F>(
    slab: &AlignedSlab,
    header: &FdrHeader,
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
    let (mut active_bmask, mut active_x8) = compute_active_bmask(header, *groups);
    if active_bmask == 0 {
        return true;
    }

    let table = slab.get_slice(header.table).unwrap();
    let is_trigram = header.hash_mode == FDR_HASH_TRIGRAM;

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx2 {
            return unsafe {
                match (is_trigram, header.stride) {
                    (false, 1) => exec_fdr_zones_x86_avx2::<1, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (false, 2) => exec_fdr_zones_x86_avx2::<2, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (false, _) => exec_fdr_zones_x86_avx2::<4, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (true, 2) => exec_fdr_zones_x86_avx2::<2, true, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (true, _) => exec_fdr_zones_x86_avx2::<4, true, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                }
            };
        }
        if level >= SimdLevel::Sse42 {
            return unsafe {
                match (is_trigram, header.stride) {
                    (false, 1) => exec_fdr_zones_x86_sse42::<1, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (false, 2) => exec_fdr_zones_x86_sse42::<2, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (false, _) => exec_fdr_zones_x86_sse42::<4, false, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (true, 2) => exec_fdr_zones_x86_sse42::<2, true, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                    (true, _) => exec_fdr_zones_x86_sse42::<4, true, F>(
                        slab,
                        header,
                        table,
                        history,
                        buf,
                        start_offset,
                        &mut active_bmask,
                        &mut active_x8,
                        groups,
                        exhausted,
                        level,
                        on_hit,
                    ),
                }
            };
        }
    }

    exec_fdr_zones_portable(
        slab,
        header,
        table,
        history,
        buf,
        start_offset,
        &mut active_bmask,
        &mut active_x8,
        groups,
        exhausted,
        level,
        on_hit,
    )
}

#[derive(Clone, Copy)]
enum ZoneKind {
    Short {
        z_start: usize,
        shift: usize,
        real_base: isize,
    },
    Start {
        z_start: usize,
        real_base: isize,
    },
    Main {
        main_start: usize,
        main_end: usize,
    },
    End {
        z_start: usize,
        z_end: usize,
        shift: usize,
        real_base: isize,
    },
}

fn prepare_zones(
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    zbuf_start: &mut [u8; 64],
    zbuf_end: &mut [u8; 64],
) -> ([ZoneKind; 3], usize, u16, [u8; 4]) {
    let rem_total = buf.len() - start_offset;
    let mut zones = [ZoneKind::Main {
        main_start: 0,
        main_end: 0,
    }; 3];

    if rem_total <= 16 {
        let hist_take = history.len().min(16);
        if hist_take > 0 {
            zbuf_start[24 - hist_take..24].copy_from_slice(&history[history.len() - hist_take..]);
        }
        let copy_len = buf.len().min(24);
        let src_start = buf.len() - copy_len;
        zbuf_start[24..24 + copy_len].copy_from_slice(&buf[src_start..]);
        let z_end = 24 + copy_len;
        let z_start = z_end - 16;
        let shift = 16 - rem_total;
        let real_base = (buf.len() as isize) - 16;
        let pair_pos = z_start + shift - 1;
        let init_pair = u16::from_le_bytes([zbuf_start[pair_pos], zbuf_start[pair_pos + 1]]);
        let init_quad = [
            zbuf_start[pair_pos - 3],
            zbuf_start[pair_pos - 2],
            zbuf_start[pair_pos - 1],
            zbuf_start[pair_pos],
        ];
        zones[0] = ZoneKind::Short {
            z_start,
            shift,
            real_base,
        };
        return (zones, 1, init_pair, init_quad);
    }

    let hist_take = history.len().min(8);
    if hist_take > 0 {
        zbuf_start[8 - hist_take..8].copy_from_slice(&history[history.len() - hist_take..]);
    }
    let end0 = start_offset + 16;
    let copy_len0 = end0.min(24);
    zbuf_start[8..8 + copy_len0].copy_from_slice(&buf[end0 - copy_len0..end0]);
    zbuf_start[8 + copy_len0] = buf[end0];
    let z0_end = 8 + copy_len0;
    let z0_start = z0_end - 16;
    let p0 = z0_start - 1;
    let init_pair = u16::from_le_bytes([zbuf_start[p0], zbuf_start[z0_start]]);
    let init_quad = [
        zbuf_start[p0 - 3],
        zbuf_start[p0 - 2],
        zbuf_start[p0 - 1],
        zbuf_start[p0],
    ];
    zones[0] = ZoneKind::Start {
        z_start: z0_start,
        real_base: start_offset as isize,
    };

    let mut nz = 1usize;
    let mut cur = end0;
    let main_end = start_offset + ((rem_total - 3) & !15);
    if main_end > cur {
        zones[nz] = ZoneKind::Main {
            main_start: cur,
            main_end,
        };
        nz += 1;
        cur = main_end;
    }

    let end_rem = buf.len() - cur;
    let (rem_first, second_bytes) = if end_rem > 16 {
        (end_rem - 16, 16usize)
    } else {
        (end_rem, 0usize)
    };
    let shift_end = 16 - rem_first;
    let end_first = buf.len() - second_bytes;
    let copy_first = end_first.min(24);
    let total_copy = copy_first + second_bytes;
    if total_copy == buf.len() && !history.is_empty() {
        let h_end = history.len().min(8);
        zbuf_end[8 - h_end..8].copy_from_slice(&history[history.len() - h_end..]);
    }
    zbuf_end[8..8 + total_copy].copy_from_slice(&buf[buf.len() - total_copy..]);
    let ze_end = 8 + total_copy;
    let ze_start = ze_end - 16 - second_bytes;
    let real_base_end = (buf.len() as isize) - ((16 + second_bytes) as isize);
    zones[nz] = ZoneKind::End {
        z_start: ze_start,
        z_end: ze_end,
        shift: shift_end,
        real_base: real_base_end,
    };
    nz += 1;

    (zones, nz, init_pair, init_quad)
}

#[allow(clippy::too_many_arguments)]
fn exec_fdr_zones_portable<F>(
    slab: &AlignedSlab,
    header: &FdrHeader,
    table: &[u64],
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    active_bmask: &mut u8,
    active_x8: &mut u64,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut zbuf_start = [0u8; 64];
    let mut zbuf_end = [0u8; 64];
    let (zones, num_zones, init_pair, init_quad) =
        prepare_zones(history, buf, start_offset, &mut zbuf_start, &mut zbuf_end);

    let dmask = header.domain_mask as u64;
    let stride = header.stride as usize;
    let hash_mode = header.hash_mode;
    let ft_ptr = table.as_ptr();
    let hist_len = history.len();
    let mut last_ekey = u32::MAX;

    let mut state: u128 = if !history.is_empty() || start_offset > 0 {
        let idx = if hash_mode == FDR_HASH_TRIGRAM {
            fdr_trigram_index(init_quad[1], init_quad[2], init_quad[3], header.domain_mask)
        } else {
            fdr_pair_index(init_pair as u8, (init_pair >> 8) as u8, header.domain_mask)
        };
        (table[idx] as u128) >> 8
    } else {
        header.start_mask as u128
    };

    let mut flood_probe = first_flood_probe_offset(buf);
    let safe_margin = (header.max_lit_len as usize).max(16);

    for z in &zones[..num_zones] {
        match *z {
            ZoneKind::Short {
                z_start,
                shift,
                real_base,
            } => {
                let zmask = u128::from_le_bytes(ZONE_OR_MASK[shift]);
                state = byte_shift_left_u128(state, shift) | zmask;
                let z_ptr = unsafe { zbuf_start.as_ptr().add(z_start) };
                let (c0, c8) = step_16_u128(z_ptr, stride, hash_mode, dmask, ft_ptr, &mut state);
                let m0 = c0 & *active_x8;
                if m0 != 0
                    && !drain_zone_conf(
                        slab,
                        c0,
                        0,
                        z_ptr,
                        real_base,
                        hist_len,
                        history,
                        buf,
                        groups,
                        active_bmask,
                        active_x8,
                        header,
                        exhausted,
                        &mut last_ekey,
                        on_hit,
                    )
                {
                    return false;
                }
                let m8 = c8 & *active_x8;
                if m8 != 0
                    && !drain_zone_conf(
                        slab,
                        c8,
                        8,
                        z_ptr,
                        real_base,
                        hist_len,
                        history,
                        buf,
                        groups,
                        active_bmask,
                        active_x8,
                        header,
                        exhausted,
                        &mut last_ekey,
                        on_hit,
                    )
                {
                    return false;
                }
            }
            ZoneKind::Start { z_start, real_base } => {
                let z_ptr = unsafe { zbuf_start.as_ptr().add(z_start) };
                let (c0, c8) = step_16_u128(z_ptr, stride, hash_mode, dmask, ft_ptr, &mut state);
                let m0 = c0 & *active_x8;
                if m0 != 0
                    && !drain_zone_conf(
                        slab,
                        c0,
                        0,
                        z_ptr,
                        real_base,
                        hist_len,
                        history,
                        buf,
                        groups,
                        active_bmask,
                        active_x8,
                        header,
                        exhausted,
                        &mut last_ekey,
                        on_hit,
                    )
                {
                    return false;
                }
                let m8 = c8 & *active_x8;
                if m8 != 0
                    && !drain_zone_conf(
                        slab,
                        c8,
                        8,
                        z_ptr,
                        real_base,
                        hist_len,
                        history,
                        buf,
                        groups,
                        active_bmask,
                        active_x8,
                        header,
                        exhausted,
                        &mut last_ekey,
                        on_hit,
                    )
                {
                    return false;
                }
            }
            ZoneKind::Main {
                main_start,
                main_end,
            } => {
                let base_ptr = buf.as_ptr();
                let mut off = main_start;
                while off + 16 <= main_end {
                    if off >= flood_probe {
                        let b_cur = fold_ascii_upper(buf[off]);
                        if b_cur == fold_ascii_upper(buf[off - 1])
                            && header.flood_unsafe[b_cur as usize] == 0
                        {
                            let run_end = detect_flood_end(buf, off, true, level);
                            if run_end > off + safe_margin + 32 {
                                let safe_limit = (off + safe_margin).min(main_end);
                                while off + 16 <= safe_limit {
                                    let it_ptr = unsafe { base_ptr.add(off) };
                                    let (c0, c8) = step_16_u128(
                                        it_ptr, stride, hash_mode, dmask, ft_ptr, &mut state,
                                    );
                                    let m0 = c0 & *active_x8;
                                    if m0 != 0
                                        && !drain_zone_conf(
                                            slab,
                                            c0,
                                            0,
                                            it_ptr,
                                            off as isize,
                                            hist_len,
                                            history,
                                            buf,
                                            groups,
                                            active_bmask,
                                            active_x8,
                                            header,
                                            exhausted,
                                            &mut last_ekey,
                                            on_hit,
                                        )
                                    {
                                        return false;
                                    }
                                    let m8 = c8 & *active_x8;
                                    if m8 != 0
                                        && !drain_zone_conf(
                                            slab,
                                            c8,
                                            8,
                                            it_ptr,
                                            off as isize,
                                            hist_len,
                                            history,
                                            buf,
                                            groups,
                                            active_bmask,
                                            active_x8,
                                            header,
                                            exhausted,
                                            &mut last_ekey,
                                            on_hit,
                                        )
                                    {
                                        return false;
                                    }
                                    off += 16;
                                }
                                let target = run_end.saturating_sub(8).min(main_end);
                                if target > off + 16 {
                                    let skip_blocks = (target - off) >> 4;
                                    off += skip_blocks << 4;
                                    state = 0;
                                }
                            }
                            flood_probe = run_end + 128;
                            if off + 16 > main_end {
                                break;
                            }
                        } else {
                            flood_probe = off + 256;
                        }
                    }

                    let it_ptr = unsafe { base_ptr.add(off) };
                    let (c0, c8) =
                        step_16_u128(it_ptr, stride, hash_mode, dmask, ft_ptr, &mut state);
                    let m0 = c0 & *active_x8;
                    if m0 != 0
                        && !drain_zone_conf(
                            slab,
                            c0,
                            0,
                            it_ptr,
                            off as isize,
                            hist_len,
                            history,
                            buf,
                            groups,
                            active_bmask,
                            active_x8,
                            header,
                            exhausted,
                            &mut last_ekey,
                            on_hit,
                        )
                    {
                        return false;
                    }
                    let m8 = c8 & *active_x8;
                    if m8 != 0
                        && !drain_zone_conf(
                            slab,
                            c8,
                            8,
                            it_ptr,
                            off as isize,
                            hist_len,
                            history,
                            buf,
                            groups,
                            active_bmask,
                            active_x8,
                            header,
                            exhausted,
                            &mut last_ekey,
                            on_hit,
                        )
                    {
                        return false;
                    }
                    off += 16;
                }
            }
            ZoneKind::End {
                z_start,
                z_end,
                shift,
                real_base,
            } => {
                let zmask = u128::from_le_bytes(ZONE_OR_MASK[shift]);
                state = byte_shift_left_u128(state, shift) | zmask;
                let mut z_off = z_start;
                let mut r_base = real_base;
                while z_off + 16 <= z_end {
                    let z_ptr = unsafe { zbuf_end.as_ptr().add(z_off) };
                    let (c0, c8) =
                        step_16_u128(z_ptr, stride, hash_mode, dmask, ft_ptr, &mut state);
                    let m0 = c0 & *active_x8;
                    if m0 != 0
                        && !drain_zone_conf(
                            slab,
                            c0,
                            0,
                            z_ptr,
                            r_base,
                            hist_len,
                            history,
                            buf,
                            groups,
                            active_bmask,
                            active_x8,
                            header,
                            exhausted,
                            &mut last_ekey,
                            on_hit,
                        )
                    {
                        return false;
                    }
                    let m8 = c8 & *active_x8;
                    if m8 != 0
                        && !drain_zone_conf(
                            slab,
                            c8,
                            8,
                            z_ptr,
                            r_base,
                            hist_len,
                            history,
                            buf,
                            groups,
                            active_bmask,
                            active_x8,
                            header,
                            exhausted,
                            &mut last_ekey,
                            on_hit,
                        )
                    {
                        return false;
                    }
                    z_off += 16;
                    r_base += 16;
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn shift_left_m128_var(
    v: core::arch::x86_64::__m128i,
    shift: usize,
) -> core::arch::x86_64::__m128i {
    let raw: u128 = unsafe { core::mem::transmute(v) };
    let shifted = byte_shift_left_u128(raw, shift);
    unsafe { core::mem::transmute(shifted) }
}

macro_rules! impl_exec_fdr_x86 {
    ($fn_name:ident, $feat:literal, $step_fn:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_name<const STRIDE: usize, const TRIGRAM: bool, F>(
            slab: &AlignedSlab,
            header: &FdrHeader,
            table: &[u64],
            history: &[u8],
            buf: &[u8],
            start_offset: usize,
            active_bmask: &mut u8,
            active_x8: &mut u64,
            groups: &mut u64,
            exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
            level: SimdLevel,
            on_hit: &mut F,
        ) -> bool
        where
            F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
        {
            use core::arch::x86_64::*;

            let mut zbuf_start = [0u8; 64];
            let mut zbuf_end = [0u8; 64];
            let (zones, num_zones, init_pair, init_quad) =
                prepare_zones(history, buf, start_offset, &mut zbuf_start, &mut zbuf_end);

            let dmask = header.domain_mask as u64;
            let ft_ptr = table.as_ptr();
            let hist_len = history.len();
            let mut last_ekey = u32::MAX;

            let mut state: __m128i = if !history.is_empty() || start_offset > 0 {
                let idx = if TRIGRAM {
                    fdr_trigram_index(init_quad[1], init_quad[2], init_quad[3], header.domain_mask)
                } else {
                    fdr_pair_index(init_pair as u8, (init_pair >> 8) as u8, header.domain_mask)
                };
                let v = unsafe { _mm_loadl_epi64(ft_ptr.add(idx) as *const __m128i) };
                _mm_bsrli_si128(v, 1)
            } else {
                _mm_cvtsi64_si128(header.start_mask as i64)
            };

            let mut flood_probe = first_flood_probe_offset(buf);
            let safe_margin = (header.max_lit_len as usize).max(16);

            for z in &zones[..num_zones] {
                match *z {
                    ZoneKind::Short {
                        z_start,
                        shift,
                        real_base,
                    } => {
                        let zmask = unsafe {
                            _mm_loadu_si128(ZONE_OR_MASK[shift].as_ptr() as *const __m128i)
                        };
                        state = _mm_or_si128(unsafe { shift_left_m128_var(state, shift) }, zmask);
                        let z_ptr = unsafe { zbuf_start.as_ptr().add(z_start) };
                        let (c0, c8) = unsafe {
                            $step_fn::<STRIDE, TRIGRAM>(z_ptr, dmask, ft_ptr, &mut state)
                        };
                        let m0 = c0 & *active_x8;
                        if m0 != 0
                            && !drain_zone_conf(
                                slab,
                                c0,
                                0,
                                z_ptr,
                                real_base,
                                hist_len,
                                history,
                                buf,
                                groups,
                                active_bmask,
                                active_x8,
                                header,
                                exhausted,
                                &mut last_ekey,
                                on_hit,
                            )
                        {
                            return false;
                        }
                        let m8 = c8 & *active_x8;
                        if m8 != 0
                            && !drain_zone_conf(
                                slab,
                                c8,
                                8,
                                z_ptr,
                                real_base,
                                hist_len,
                                history,
                                buf,
                                groups,
                                active_bmask,
                                active_x8,
                                header,
                                exhausted,
                                &mut last_ekey,
                                on_hit,
                            )
                        {
                            return false;
                        }
                    }
                    ZoneKind::Start { z_start, real_base } => {
                        let z_ptr = unsafe { zbuf_start.as_ptr().add(z_start) };
                        let (c0, c8) = unsafe {
                            $step_fn::<STRIDE, TRIGRAM>(z_ptr, dmask, ft_ptr, &mut state)
                        };
                        let m0 = c0 & *active_x8;
                        if m0 != 0
                            && !drain_zone_conf(
                                slab,
                                c0,
                                0,
                                z_ptr,
                                real_base,
                                hist_len,
                                history,
                                buf,
                                groups,
                                active_bmask,
                                active_x8,
                                header,
                                exhausted,
                                &mut last_ekey,
                                on_hit,
                            )
                        {
                            return false;
                        }
                        let m8 = c8 & *active_x8;
                        if m8 != 0
                            && !drain_zone_conf(
                                slab,
                                c8,
                                8,
                                z_ptr,
                                real_base,
                                hist_len,
                                history,
                                buf,
                                groups,
                                active_bmask,
                                active_x8,
                                header,
                                exhausted,
                                &mut last_ekey,
                                on_hit,
                            )
                        {
                            return false;
                        }
                    }
                    ZoneKind::Main {
                        main_start,
                        main_end,
                    } => {
                        let base_ptr = buf.as_ptr();
                        let mut off = main_start;
                        while off + 16 <= main_end {
                            if off >= flood_probe {
                                let b_cur = fold_ascii_upper(buf[off]);
                                if b_cur == fold_ascii_upper(buf[off - 1])
                                    && header.flood_unsafe[b_cur as usize] == 0
                                {
                                    let run_end = detect_flood_end(buf, off, true, level);
                                    if run_end > off + safe_margin + 32 {
                                        let safe_limit = (off + safe_margin).min(main_end);
                                        while off + 16 <= safe_limit {
                                            let it_ptr = unsafe { base_ptr.add(off) };
                                            let (c0, c8) = unsafe {
                                                $step_fn::<STRIDE, TRIGRAM>(
                                                    it_ptr, dmask, ft_ptr, &mut state,
                                                )
                                            };
                                            let m0 = c0 & *active_x8;
                                            if m0 != 0
                                                && !drain_zone_conf(
                                                    slab,
                                                    c0,
                                                    0,
                                                    it_ptr,
                                                    off as isize,
                                                    hist_len,
                                                    history,
                                                    buf,
                                                    groups,
                                                    active_bmask,
                                                    active_x8,
                                                    header,
                                                    exhausted,
                                                    &mut last_ekey,
                                                    on_hit,
                                                )
                                            {
                                                return false;
                                            }
                                            let m8 = c8 & *active_x8;
                                            if m8 != 0
                                                && !drain_zone_conf(
                                                    slab,
                                                    c8,
                                                    8,
                                                    it_ptr,
                                                    off as isize,
                                                    hist_len,
                                                    history,
                                                    buf,
                                                    groups,
                                                    active_bmask,
                                                    active_x8,
                                                    header,
                                                    exhausted,
                                                    &mut last_ekey,
                                                    on_hit,
                                                )
                                            {
                                                return false;
                                            }
                                            off += 16;
                                        }
                                        let target = run_end.saturating_sub(8).min(main_end);
                                        if target > off + 16 {
                                            let skip_blocks = (target - off) >> 4;
                                            off += skip_blocks << 4;
                                            state = _mm_setzero_si128();
                                        }
                                    }
                                    flood_probe = run_end + 128;
                                    if off + 16 > main_end {
                                        break;
                                    }
                                } else {
                                    flood_probe = off + 256;
                                }
                            }

                            if off + 32 <= main_end && off + 16 < flood_probe {
                                while off + 32 <= main_end && off + 16 < flood_probe {
                                    if (off & 63) == 0 && off + 96 <= main_end {
                                        unsafe {
                                            _mm_prefetch(
                                                base_ptr.add(off + 64) as *const i8,
                                                _MM_HINT_T0,
                                            );
                                        }
                                    }
                                    let p0 = unsafe { base_ptr.add(off) };
                                    let p16 = unsafe { base_ptr.add(off + 16) };
                                    let (c0, c8) = unsafe {
                                        $step_fn::<STRIDE, TRIGRAM>(p0, dmask, ft_ptr, &mut state)
                                    };
                                    let (c16, c24) = unsafe {
                                        $step_fn::<STRIDE, TRIGRAM>(p16, dmask, ft_ptr, &mut state)
                                    };
                                    if ((c0 | c8 | c16 | c24) & *active_x8) != 0 {
                                        if (c0 & *active_x8) != 0
                                            && !drain_zone_conf(
                                                slab,
                                                c0,
                                                0,
                                                p0,
                                                off as isize,
                                                hist_len,
                                                history,
                                                buf,
                                                groups,
                                                active_bmask,
                                                active_x8,
                                                header,
                                                exhausted,
                                                &mut last_ekey,
                                                on_hit,
                                            )
                                        {
                                            return false;
                                        }
                                        if (c8 & *active_x8) != 0
                                            && !drain_zone_conf(
                                                slab,
                                                c8,
                                                8,
                                                p0,
                                                off as isize,
                                                hist_len,
                                                history,
                                                buf,
                                                groups,
                                                active_bmask,
                                                active_x8,
                                                header,
                                                exhausted,
                                                &mut last_ekey,
                                                on_hit,
                                            )
                                        {
                                            return false;
                                        }
                                        if (c16 & *active_x8) != 0
                                            && !drain_zone_conf(
                                                slab,
                                                c16,
                                                0,
                                                p16,
                                                (off + 16) as isize,
                                                hist_len,
                                                history,
                                                buf,
                                                groups,
                                                active_bmask,
                                                active_x8,
                                                header,
                                                exhausted,
                                                &mut last_ekey,
                                                on_hit,
                                            )
                                        {
                                            return false;
                                        }
                                        if (c24 & *active_x8) != 0
                                            && !drain_zone_conf(
                                                slab,
                                                c24,
                                                8,
                                                p16,
                                                (off + 16) as isize,
                                                hist_len,
                                                history,
                                                buf,
                                                groups,
                                                active_bmask,
                                                active_x8,
                                                header,
                                                exhausted,
                                                &mut last_ekey,
                                                on_hit,
                                            )
                                        {
                                            return false;
                                        }
                                    }
                                    off += 32;
                                }
                                if off + 16 > main_end {
                                    break;
                                }
                            }

                            if off + 80 <= main_end {
                                unsafe {
                                    _mm_prefetch(base_ptr.add(off + 64) as *const i8, _MM_HINT_T0);
                                }
                            }

                            let it_ptr = unsafe { base_ptr.add(off) };
                            let (c0, c8) = unsafe {
                                $step_fn::<STRIDE, TRIGRAM>(it_ptr, dmask, ft_ptr, &mut state)
                            };
                            let m0 = c0 & *active_x8;
                            if m0 != 0
                                && !drain_zone_conf(
                                    slab,
                                    c0,
                                    0,
                                    it_ptr,
                                    off as isize,
                                    hist_len,
                                    history,
                                    buf,
                                    groups,
                                    active_bmask,
                                    active_x8,
                                    header,
                                    exhausted,
                                    &mut last_ekey,
                                    on_hit,
                                )
                            {
                                return false;
                            }
                            let m8 = c8 & *active_x8;
                            if m8 != 0
                                && !drain_zone_conf(
                                    slab,
                                    c8,
                                    8,
                                    it_ptr,
                                    off as isize,
                                    hist_len,
                                    history,
                                    buf,
                                    groups,
                                    active_bmask,
                                    active_x8,
                                    header,
                                    exhausted,
                                    &mut last_ekey,
                                    on_hit,
                                )
                            {
                                return false;
                            }
                            off += 16;
                        }
                    }
                    ZoneKind::End {
                        z_start,
                        z_end,
                        shift,
                        real_base,
                    } => {
                        let zmask = unsafe {
                            _mm_loadu_si128(ZONE_OR_MASK[shift].as_ptr() as *const __m128i)
                        };
                        state = _mm_or_si128(unsafe { shift_left_m128_var(state, shift) }, zmask);
                        let mut z_off = z_start;
                        let mut r_base = real_base;
                        while z_off + 16 <= z_end {
                            let z_ptr = unsafe { zbuf_end.as_ptr().add(z_off) };
                            let (c0, c8) = unsafe {
                                $step_fn::<STRIDE, TRIGRAM>(z_ptr, dmask, ft_ptr, &mut state)
                            };
                            let m0 = c0 & *active_x8;
                            if m0 != 0
                                && !drain_zone_conf(
                                    slab,
                                    c0,
                                    0,
                                    z_ptr,
                                    r_base,
                                    hist_len,
                                    history,
                                    buf,
                                    groups,
                                    active_bmask,
                                    active_x8,
                                    header,
                                    exhausted,
                                    &mut last_ekey,
                                    on_hit,
                                )
                            {
                                return false;
                            }
                            let m8 = c8 & *active_x8;
                            if m8 != 0
                                && !drain_zone_conf(
                                    slab,
                                    c8,
                                    8,
                                    z_ptr,
                                    r_base,
                                    hist_len,
                                    history,
                                    buf,
                                    groups,
                                    active_bmask,
                                    active_x8,
                                    header,
                                    exhausted,
                                    &mut last_ekey,
                                    on_hit,
                                )
                            {
                                return false;
                            }
                            z_off += 16;
                            r_base += 16;
                        }
                    }
                }
                if *active_bmask == 0 {
                    return true;
                }
            }
            true
        }
    };
}

impl_exec_fdr_x86!(exec_fdr_zones_x86_sse42, "sse4.2", step_16_sse42);
impl_exec_fdr_x86!(exec_fdr_zones_x86_avx2, "avx2", step_16_avx2);
