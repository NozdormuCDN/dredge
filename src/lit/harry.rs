use crate::common::{AlignedSlab, BytecodeBuilder, MmBitLayout, Offset, ReportId, SimdLevel};
use crate::lit::confirm::{
    ConfirmHeader, ConfirmView, LiteralDef, canonical_lit_key, compile_confirm, fold_ascii_upper,
};
use crate::lit::fdr::is_uniform_caseless;
use bytemuck::{Pod, Zeroable};
use indexmap::{IndexMap, IndexSet};

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HarryHeader {
    pub cols_low: [[u8; 64]; 8],
    pub cols_high: [[u8; 64]; 8],
    pub avx2_lo0: [[u8; 32]; 8],
    pub avx2_lo1: [[u8; 32]; 8],
    pub avx2_hi: [[u8; 32]; 8],
    pub bucket_groups: [u64; 8],
    pub confirms: [Offset<ConfirmHeader>; 8],
    pub flood_unsafe: [u8; 256],
    pub max_lit_len: u32,
    pub vbmi_mode: u8, // 1 = Harry6b, 2 = Harry12b
    pub avx2_mode: u8, // 1 = HarryAvx2_5b, 2 = HarryAvx2_9b
    pub num_buckets: u8,
    pub global_min_len: u8,
    pub pad: [u8; 24],
}

#[inline(always)]
fn compute_active_bmask(header: &HarryHeader, groups: u64) -> u8 {
    let nb = header.num_buckets as usize;
    let mut m = 0u8;
    let mut b = 0usize;
    while b < nb {
        if (header.bucket_groups[b] & groups) != 0 {
            m |= 1u8 << b;
        }
        b += 1;
    }
    m
}

struct HarryCluster {
    eff_len: usize,
    rev_tail: [u8; 8],
    items: Vec<LiteralDef>,
}

fn dp_partition_harry(
    mut clusters: Vec<HarryCluster>,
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

    let max_per_macro = (clusters.len() / 256).max(1);
    let mut macros: Vec<(usize, usize, Vec<HarryCluster>)> = Vec::new();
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

    // Quadratic count penalty keeps 64-row Harry column masks balanced across buckets
    let bucket_cost = |start: usize, end: usize| -> f64 {
        let cnt = (prefix_counts[end] - prefix_counts[start]) as f64;
        let len = macros[start].0.min(8) as f64;
        cnt.powi(2) * len.powi(-2)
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

fn partition_for_harry(literals: Vec<LiteralDef>) -> (usize, [usize; 8], [Vec<LiteralDef>; 8]) {
    let mut map: IndexMap<(Vec<u8>, bool), Vec<LiteralDef>> =
        IndexMap::with_capacity(literals.len());
    for lit in literals {
        let key = canonical_lit_key(&lit.bytes, lit.caseless);
        map.entry(key).or_default().push(lit);
    }
    let mut root_clusters = Vec::new();
    let mut down_clusters = Vec::new();
    for ((norm, _), items) in map {
        let eff_len = norm.len().min(8);
        let mut rev_tail = [0u8; 8];
        for k in 0..eff_len {
            rev_tail[k] = norm[norm.len() - 1 - k];
        }
        let is_root = items.iter().any(|l| (l.groups & 1) != 0);
        let cl = HarryCluster {
            eff_len,
            rev_tail,
            items,
        };
        if is_root {
            root_clusters.push(cl);
        } else {
            down_clusters.push(cl);
        }
    }

    let mut out_buckets: [Vec<LiteralDef>; 8] = Default::default();
    let mut out_mins = [usize::MAX; 8];
    let num_buckets = if root_clusters.is_empty() || down_clusters.is_empty() {
        let mut all = root_clusters;
        all.extend(down_clusters);
        dp_partition_harry(all, 0, 8, &mut out_buckets, &mut out_mins)
    } else if root_clusters.len() + down_clusters.len() <= 8 {
        let ur = dp_partition_harry(root_clusters, 0, 8, &mut out_buckets, &mut out_mins);
        let ud = dp_partition_harry(down_clusters, ur, 8 - ur, &mut out_buckets, &mut out_mins);
        ur + ud
    } else {
        let r_cnt = root_clusters.len();
        let total = r_cnt + down_clusters.len();
        let r_buckets = ((r_cnt * 8 + total / 2) / total).clamp(2, 6);
        let ur = dp_partition_harry(root_clusters, 0, r_buckets, &mut out_buckets, &mut out_mins);
        let ud = dp_partition_harry(down_clusters, ur, 8 - ur, &mut out_buckets, &mut out_mins);
        ur + ud
    };
    for (b, list) in out_buckets.iter_mut().enumerate().take(num_buckets) {
        for lit in list {
            lit.bucket = b as u8;
        }
    }
    (num_buckets, out_mins, out_buckets)
}

#[inline(always)]
fn harry12_indices(cur: u8, nxt: u8) -> (usize, usize) {
    let u = (cur & 0xDF) as usize;
    let w = (nxt & 0xDF) as usize;
    let idx_l = (u ^ (w << 3)) & 0x3F;
    let idx_h = (w ^ (u << 2)) & 0x3F;
    (idx_l, idx_h)
}

pub fn compile_harry(
    builder: &mut BytecodeBuilder,
    literals: Vec<LiteralDef>,
) -> Offset<HarryHeader> {
    let (num_buckets, bucket_mins, per_bucket_lits) = partition_for_harry(literals);

    let global_min = bucket_mins[..num_buckets]
        .iter()
        .copied()
        .min()
        .unwrap_or(1)
        .min(255) as u8;

    let mut cols_6b = [[0xFFu8; 64]; 8];
    let mut cols_12l = [[0xFFu8; 64]; 8];
    let mut cols_12h = [[0xFFu8; 64]; 8];
    let mut lo5_raw = [[0xFFu8; 32]; 8];
    let mut hi4_raw = [[0xFFu8; 16]; 8];

    let mut bucket_groups = [0u64; 8];
    let mut flood_unsafe = [0u8; 256];
    let mut max_lit_len = 0u32;

    for b in 0..num_buckets {
        let bit = 1u8 << b;
        let inv_bit = !bit;
        let mut unique_tails: IndexSet<([u8; 8], u8, bool)> =
            IndexSet::with_capacity(per_bucket_lits[b].len());

        for lit in &per_bucket_lits[b] {
            bucket_groups[b] |= lit.groups;
            max_lit_len = max_lit_len.max(lit.bytes.len() as u32);
            if let Some(u) = is_uniform_caseless(&lit.bytes) {
                flood_unsafe[u as usize] = 1;
            }
            let sz = lit.bytes.len().min(8);
            let mut tail_arr = [0u8; 8];
            tail_arr[..sz].copy_from_slice(&lit.bytes[lit.bytes.len() - sz..]);
            let eff_ci = lit.caseless && tail_arr[..sz].iter().any(|x| x.is_ascii_alphabetic());
            if eff_ci {
                for x in &mut tail_arr[..sz] {
                    *x = fold_ascii_upper(*x);
                }
            }
            unique_tails.insert((tail_arr, sz as u8, eff_ci));
        }

        for k in 0..8usize {
            let any_shorter_or_eq = unique_tails.iter().any(|&(_, sz, _)| k >= (sz as usize));
            let any_strictly_shorter = unique_tails.iter().any(|&(_, sz, _)| k > (sz as usize));

            if any_shorter_or_eq {
                for slot in &mut cols_6b[k] {
                    *slot &= inv_bit;
                }
                for slot in &mut lo5_raw[k] {
                    *slot &= inv_bit;
                }
            } else {
                for &(ref tail, sz_u8, eff_ci) in &unique_tails {
                    let sz = sz_u8 as usize;
                    let c = tail[sz - 1 - k];
                    cols_6b[k][(c & 0x3F) as usize] &= inv_bit;
                    lo5_raw[k][(c & 0x1F) as usize] &= inv_bit;
                    if eff_ci && c.is_ascii_alphabetic() {
                        let cl = c ^ 0x20;
                        cols_6b[k][(cl & 0x3F) as usize] &= inv_bit;
                        lo5_raw[k][(cl & 0x1F) as usize] &= inv_bit;
                    }
                }
            }

            if k == 0 {
                for &(ref tail, sz_u8, eff_ci) in &unique_tails {
                    let sz = sz_u8 as usize;
                    let c = tail[sz - 1];
                    cols_12l[0][(c & 0x3F) as usize] &= inv_bit;
                    cols_12h[0][(c >> 6) as usize] &= inv_bit;
                    hi4_raw[0][(c >> 4) as usize] &= inv_bit;
                    if eff_ci && c.is_ascii_alphabetic() {
                        let cl = c ^ 0x20;
                        cols_12l[0][(cl & 0x3F) as usize] &= inv_bit;
                        cols_12h[0][(cl >> 6) as usize] &= inv_bit;
                        hi4_raw[0][(cl >> 4) as usize] &= inv_bit;
                    }
                }
            } else if any_strictly_shorter {
                for r in 0..64 {
                    cols_12l[k][r] &= inv_bit;
                    cols_12h[k][r] &= inv_bit;
                }
                for slot in &mut hi4_raw[k] {
                    *slot &= inv_bit;
                }
            } else {
                for &(ref tail, sz_u8, _eff_ci) in &unique_tails {
                    let sz = sz_u8 as usize;
                    let nxt = tail[sz - k];
                    let n4 = (nxt & 0x0F) as usize;
                    hi4_raw[k][n4] &= inv_bit;
                    if k == sz {
                        for slot in &mut cols_12l[k] {
                            *slot &= inv_bit;
                        }
                        let w = (nxt & 0xDF) as usize;
                        for m in 0..16usize {
                            cols_12h[k][(w ^ (m << 2)) & 0x3F] &= inv_bit;
                        }
                    } else {
                        let c = tail[sz - 1 - k];
                        // Both upper & lower ASCII letters share identical (byte & 0xDF)!
                        let (il, ih) = harry12_indices(c, nxt);
                        cols_12l[k][il] &= inv_bit;
                        cols_12h[k][ih] &= inv_bit;
                    }
                }
            }
        }
    }

    let mut fp_6b = 0.0f64;
    let mut fp_5b = 0.0f64;
    for b in 0..num_buckets {
        let bit = 1u8 << b;
        let mut p6 = 1.0f64;
        let mut p5 = 1.0f64;
        for k in 0..8usize {
            let mut z6 = 0u32;
            let mut z5 = 0u32;
            for c in 32u8..=126u8 {
                if (cols_6b[k][(c & 0x3F) as usize] & bit) == 0 {
                    z6 += 1;
                }
                if (lo5_raw[k][(c & 0x1F) as usize] & bit) == 0 {
                    z5 += 1;
                }
            }
            p6 *= (z6 as f64) / 95.0;
            p5 *= (z5 as f64) / 95.0;
        }
        fp_6b += p6;
        fp_5b += p5;
    }

    let vbmi_mode = if global_min >= 2 && fp_6b <= 0.004 {
        1
    } else {
        2
    };
    let avx2_mode = if global_min >= 2 && fp_5b <= 0.004 {
        1
    } else {
        2
    };
    let cols_low = if vbmi_mode == 1 { cols_6b } else { cols_12l };
    let cols_high = cols_12h;

    let mut avx2_lo0 = [[0xFFu8; 32]; 8];
    let mut avx2_lo1 = [[0xFFu8; 32]; 8];
    let mut avx2_hi = [[0xFFu8; 32]; 8];
    for k in 0..8usize {
        avx2_lo0[k][..16].copy_from_slice(&lo5_raw[k][..16]);
        avx2_lo0[k][16..].copy_from_slice(&lo5_raw[k][..16]);
        avx2_lo1[k][..16].copy_from_slice(&lo5_raw[k][16..32]);
        avx2_lo1[k][16..].copy_from_slice(&lo5_raw[k][16..32]);
        avx2_hi[k][..16].copy_from_slice(&hi4_raw[k]);
        avx2_hi[k][16..].copy_from_slice(&hi4_raw[k]);
    }

    let mut confirms = [Offset::null(); 8];
    for b in 0..num_buckets {
        confirms[b] = compile_confirm(builder, &per_bucket_lits[b]);
    }

    builder.push_pod(&HarryHeader {
        cols_low,
        cols_high,
        avx2_lo0,
        avx2_lo1,
        avx2_hi,
        bucket_groups,
        confirms,
        flood_unsafe,
        max_lit_len,
        vbmi_mode,
        avx2_mode,
        num_buckets: num_buckets as u8,
        global_min_len: global_min,
        pad: [0; 24],
    })
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn drain_hits_block<const W: usize, F>(
    slab: &AlignedSlab,
    header: &HarryHeader,
    raw_inv: &[u8; W],
    mut lane_mask: u64,
    valid_lanes_mask: u64,
    base_ptr: *const u8,
    base_end_pos: usize,
    hist_len: usize,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    active_bmask: &mut u8,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    last_ekey: &mut u32,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    lane_mask &= valid_lanes_mask;
    while lane_mask != 0 {
        let lane = lane_mask.trailing_zeros() as usize;
        lane_mask &= lane_mask - 1;
        let mut b_hits = raw_inv[lane] & *active_bmask;
        if b_hits == 0 {
            continue;
        }
        let end_pos = base_end_pos + lane;
        let total_avail = hist_len + end_pos + 1;
        let raw_u64 = unsafe {
            (base_ptr.add(lane).sub(7) as *const u64)
                .read_unaligned()
                .to_le()
        };
        while b_hits != 0 {
            let b_idx = b_hits.trailing_zeros() as usize;
            b_hits &= b_hits - 1;
            if (*active_bmask & (1u8 << b_idx)) == 0 {
                continue;
            }
            let chdr = slab.get_pod(header.confirms[b_idx]).unwrap();
            let cv = ConfirmView::new(slab, chdr);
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
                *active_bmask = compute_active_bmask(header, *groups);
                if *active_bmask == 0 {
                    return true;
                }
                b_hits |= raw_inv[lane] & *active_bmask & (!0u8 << (b_idx + 1));
                for (rem_lane, &inv_b) in raw_inv.iter().enumerate().take(W).skip(lane + 1) {
                    if (valid_lanes_mask & (1u64 << rem_lane)) != 0 && (inv_b & *active_bmask) != 0
                    {
                        lane_mask |= 1u64 << rem_lane;
                    }
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_harry_vbmi<const IS_12B: bool, F>(
    slab: &AlignedSlab,
    header: &HarryHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;

    let mut active_bmask = compute_active_bmask(header, *groups);
    if active_bmask == 0 || buf.is_empty() || start_offset >= buf.len() {
        return true;
    }

    let hist_len = history.len();
    let mut last_ekey = u32::MAX;

    let mask_df = _mm512_set1_epi8(0xDFu8 as i8);
    let mask_3f = _mm512_set1_epi8(0x3F);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_07 = _mm512_set1_epi8(0x07);
    let mask_03 = _mm512_set1_epi8(0x03);
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi8(-1);

    let cl0 = unsafe { _mm512_load_si512(header.cols_low[0].as_ptr() as *const __m512i) };
    let cl1 = unsafe { _mm512_load_si512(header.cols_low[1].as_ptr() as *const __m512i) };
    let cl2 = unsafe { _mm512_load_si512(header.cols_low[2].as_ptr() as *const __m512i) };
    let cl3 = unsafe { _mm512_load_si512(header.cols_low[3].as_ptr() as *const __m512i) };
    let cl4 = unsafe { _mm512_load_si512(header.cols_low[4].as_ptr() as *const __m512i) };
    let cl5 = unsafe { _mm512_load_si512(header.cols_low[5].as_ptr() as *const __m512i) };
    let cl6 = unsafe { _mm512_load_si512(header.cols_low[6].as_ptr() as *const __m512i) };
    let cl7 = unsafe { _mm512_load_si512(header.cols_low[7].as_ptr() as *const __m512i) };

    let ch0 = unsafe { _mm512_load_si512(header.cols_high[0].as_ptr() as *const __m512i) };
    let ch1 = unsafe { _mm512_load_si512(header.cols_high[1].as_ptr() as *const __m512i) };
    let ch2 = unsafe { _mm512_load_si512(header.cols_high[2].as_ptr() as *const __m512i) };
    let ch3 = unsafe { _mm512_load_si512(header.cols_high[3].as_ptr() as *const __m512i) };
    let ch4 = unsafe { _mm512_load_si512(header.cols_high[4].as_ptr() as *const __m512i) };
    let ch5 = unsafe { _mm512_load_si512(header.cols_high[5].as_ptr() as *const __m512i) };
    let ch6 = unsafe { _mm512_load_si512(header.cols_high[6].as_ptr() as *const __m512i) };
    let ch7 = unsafe { _mm512_load_si512(header.cols_high[7].as_ptr() as *const __m512i) };

    let eval_64 = |ptr: *const u8| -> __m512i {
        let v0 = unsafe { _mm512_loadu_si512(ptr as *const __m512i) };
        let v1 = unsafe { _mm512_loadu_si512(ptr.sub(1) as *const __m512i) };
        let v2 = unsafe { _mm512_loadu_si512(ptr.sub(2) as *const __m512i) };
        let v3 = unsafe { _mm512_loadu_si512(ptr.sub(3) as *const __m512i) };
        let v4 = unsafe { _mm512_loadu_si512(ptr.sub(4) as *const __m512i) };
        let v5 = unsafe { _mm512_loadu_si512(ptr.sub(5) as *const __m512i) };
        let v6 = unsafe { _mm512_loadu_si512(ptr.sub(6) as *const __m512i) };
        let v7 = unsafe { _mm512_loadu_si512(ptr.sub(7) as *const __m512i) };

        let state = if IS_12B {
            let u0 = _mm512_and_si512(v0, mask_df);
            let u1 = _mm512_and_si512(v1, mask_df);
            let u2 = _mm512_and_si512(v2, mask_df);
            let u3 = _mm512_and_si512(v3, mask_df);
            let u4 = _mm512_and_si512(v4, mask_df);
            let u5 = _mm512_and_si512(v5, mask_df);
            let u6 = _mm512_and_si512(v6, mask_df);
            let u7 = _mm512_and_si512(v7, mask_df);

            let m0 = _mm512_permutexvar_epi8(_mm512_and_si512(v0, mask_3f), cl0);
            let h0 =
                _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(v0, 6), mask_03), ch0);

            let pair_step = |u: __m512i, w: __m512i, cl: __m512i, ch: __m512i| -> __m512i {
                let il = _mm512_and_si512(
                    _mm512_xor_si512(u, _mm512_slli_epi16(_mm512_and_si512(w, mask_07), 3)),
                    mask_3f,
                );
                let ih = _mm512_and_si512(
                    _mm512_xor_si512(w, _mm512_slli_epi16(_mm512_and_si512(u, mask_0f), 2)),
                    mask_3f,
                );
                _mm512_or_si512(
                    _mm512_permutexvar_epi8(il, cl),
                    _mm512_permutexvar_epi8(ih, ch),
                )
            };

            let p0 = _mm512_or_si512(m0, h0);
            let p1 = pair_step(u1, u0, cl1, ch1);
            let p2 = pair_step(u2, u1, cl2, ch2);
            let p3 = pair_step(u3, u2, cl3, ch3);
            let p4 = pair_step(u4, u3, cl4, ch4);
            let p5 = pair_step(u5, u4, cl5, ch5);
            let p6 = pair_step(u6, u5, cl6, ch6);
            let p7 = pair_step(u7, u6, cl7, ch7);

            _mm512_or_si512(
                _mm512_or_si512(_mm512_or_si512(p0, p1), _mm512_or_si512(p2, p3)),
                _mm512_or_si512(_mm512_or_si512(p4, p5), _mm512_or_si512(p6, p7)),
            )
        } else {
            let m0 = _mm512_permutexvar_epi8(_mm512_and_si512(v0, mask_3f), cl0);
            let m1 = _mm512_permutexvar_epi8(_mm512_and_si512(v1, mask_3f), cl1);
            let m2 = _mm512_permutexvar_epi8(_mm512_and_si512(v2, mask_3f), cl2);
            let m3 = _mm512_permutexvar_epi8(_mm512_and_si512(v3, mask_3f), cl3);
            let m4 = _mm512_permutexvar_epi8(_mm512_and_si512(v4, mask_3f), cl4);
            let m5 = _mm512_permutexvar_epi8(_mm512_and_si512(v5, mask_3f), cl5);
            let m6 = _mm512_permutexvar_epi8(_mm512_and_si512(v6, mask_3f), cl6);
            let m7 = _mm512_permutexvar_epi8(_mm512_and_si512(v7, mask_3f), cl7);
            _mm512_or_si512(
                _mm512_or_si512(_mm512_or_si512(m0, m1), _mm512_or_si512(m2, m3)),
                _mm512_or_si512(_mm512_or_si512(m4, m5), _mm512_or_si512(m6, m7)),
            )
        };

        _mm512_xor_si512(state, ones)
    };

    let min_req = header.global_min_len as usize;
    let first_possible = min_req.saturating_sub(hist_len + 1);
    let eff_start = start_offset.max(first_possible);
    if eff_start >= buf.len() {
        return true;
    }

    let mut pos = eff_start;
    if buf.len() <= 64 || pos < 8 {
        let mut zone = [0u8; 80];
        let h_take = hist_len.min(16);
        if h_take > 0 {
            zone[16 - h_take..16].copy_from_slice(&history[hist_len - h_take..]);
        }
        let copy_n = buf.len().min(64);
        zone[16..16 + copy_n].copy_from_slice(&buf[..copy_n]);
        let z_ptr = unsafe { zone.as_ptr().add(16) };
        let inv = eval_64(z_ptr);
        let valid_mask = if copy_n == 64 {
            !0u64 << pos
        } else {
            ((1u64 << copy_n) - 1) & (!0u64 << pos)
        };
        let active_vec = _mm512_set1_epi8(active_bmask as i8);
        let hit_mask =
            _mm512_cmpneq_epi8_mask(_mm512_and_si512(inv, active_vec), zero) & valid_mask;
        if hit_mask != 0 {
            let mut raw_inv = [0u8; 64];
            unsafe { _mm512_storeu_si512(raw_inv.as_mut_ptr() as *mut __m512i, inv) };
            if !drain_hits_block(
                slab,
                header,
                &raw_inv,
                hit_mask,
                valid_mask,
                z_ptr,
                0,
                hist_len,
                history,
                buf,
                groups,
                &mut active_bmask,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if active_bmask == 0 {
                return true;
            }
        }
        if buf.len() <= 64 {
            return true;
        }
        pos = 64;
    }

    let buf_ptr = buf.as_ptr();
    while pos + 64 <= buf.len() {
        let cur_ptr = unsafe { buf_ptr.add(pos) };
        let inv = eval_64(cur_ptr);
        let active_vec = _mm512_set1_epi8(active_bmask as i8);
        let hit_mask = _mm512_cmpneq_epi8_mask(_mm512_and_si512(inv, active_vec), zero);
        if hit_mask != 0 {
            let mut raw_inv = [0u8; 64];
            unsafe { _mm512_storeu_si512(raw_inv.as_mut_ptr() as *mut __m512i, inv) };
            if !drain_hits_block(
                slab,
                header,
                &raw_inv,
                hit_mask,
                !0u64,
                cur_ptr,
                pos,
                hist_len,
                history,
                buf,
                groups,
                &mut active_bmask,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if active_bmask == 0 {
                return true;
            }
        }
        pos += 64;
    }

    if pos < buf.len() {
        if buf.len() >= 71 {
            let tail_base = buf.len() - 64;
            let skip = pos - tail_base;
            let valid_mask = !0u64 << skip;
            let cur_ptr = unsafe { buf_ptr.add(tail_base) };
            let inv = eval_64(cur_ptr);
            let active_vec = _mm512_set1_epi8(active_bmask as i8);
            let hit_mask =
                _mm512_cmpneq_epi8_mask(_mm512_and_si512(inv, active_vec), zero) & valid_mask;
            if hit_mask != 0 {
                let mut raw_inv = [0u8; 64];
                unsafe { _mm512_storeu_si512(raw_inv.as_mut_ptr() as *mut __m512i, inv) };
                if !drain_hits_block(
                    slab,
                    header,
                    &raw_inv,
                    hit_mask,
                    valid_mask,
                    cur_ptr,
                    tail_base,
                    hist_len,
                    history,
                    buf,
                    groups,
                    &mut active_bmask,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                ) {
                    return false;
                }
            }
        } else {
            let rem = buf.len() - pos;
            let mut zone = [0u8; 80];
            zone[8..16].copy_from_slice(&buf[pos - 8..pos]);
            zone[16..16 + rem].copy_from_slice(&buf[pos..]);
            let z_ptr = unsafe { zone.as_ptr().add(16) };
            let inv = eval_64(z_ptr);
            let valid_mask = (1u64 << rem) - 1;
            let active_vec = _mm512_set1_epi8(active_bmask as i8);
            let hit_mask =
                _mm512_cmpneq_epi8_mask(_mm512_and_si512(inv, active_vec), zero) & valid_mask;
            if hit_mask != 0 {
                let mut raw_inv = [0u8; 64];
                unsafe { _mm512_storeu_si512(raw_inv.as_mut_ptr() as *mut __m512i, inv) };
                if !drain_hits_block(
                    slab,
                    header,
                    &raw_inv,
                    hit_mask,
                    valid_mask,
                    z_ptr,
                    pos,
                    hist_len,
                    history,
                    buf,
                    groups,
                    &mut active_bmask,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                ) {
                    return false;
                }
            }
        }
    }

    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_harry_avx2<const IS_9B: bool, F>(
    slab: &AlignedSlab,
    header: &HarryHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    use core::arch::x86_64::*;

    let mut active_bmask = compute_active_bmask(header, *groups);
    if active_bmask == 0 || buf.is_empty() || start_offset >= buf.len() {
        return true;
    }

    let hist_len = history.len();
    let mut last_ekey = u32::MAX;

    let mask_1f = _mm256_set1_epi8(0x1F);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let add_70 = _mm256_set1_epi8(0x70);
    let sub_10 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi8(-1);

    let lookup_32 = |v: __m256i, t0: __m256i, t1: __m256i| -> __m256i {
        let idx5 = _mm256_and_si256(v, mask_1f);
        let a = _mm256_add_epi8(idx5, add_70);
        let b = _mm256_sub_epi8(idx5, sub_10);
        _mm256_or_si256(_mm256_shuffle_epi8(t0, a), _mm256_shuffle_epi8(t1, b))
    };

    let eval_32 = |ptr: *const u8| -> __m256i {
        let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.sub(1) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.sub(2) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.sub(3) as *const __m256i) };
        let v4 = unsafe { _mm256_loadu_si256(ptr.sub(4) as *const __m256i) };
        let v5 = unsafe { _mm256_loadu_si256(ptr.sub(5) as *const __m256i) };
        let v6 = unsafe { _mm256_loadu_si256(ptr.sub(6) as *const __m256i) };
        let v7 = unsafe { _mm256_loadu_si256(ptr.sub(7) as *const __m256i) };

        let load_tbl =
            |arr: &[u8; 32]| unsafe { _mm256_load_si256(arr.as_ptr() as *const __m256i) };

        let m0 = lookup_32(
            v0,
            load_tbl(&header.avx2_lo0[0]),
            load_tbl(&header.avx2_lo1[0]),
        );
        let m1 = lookup_32(
            v1,
            load_tbl(&header.avx2_lo0[1]),
            load_tbl(&header.avx2_lo1[1]),
        );
        let m2 = lookup_32(
            v2,
            load_tbl(&header.avx2_lo0[2]),
            load_tbl(&header.avx2_lo1[2]),
        );
        let m3 = lookup_32(
            v3,
            load_tbl(&header.avx2_lo0[3]),
            load_tbl(&header.avx2_lo1[3]),
        );
        let m4 = lookup_32(
            v4,
            load_tbl(&header.avx2_lo0[4]),
            load_tbl(&header.avx2_lo1[4]),
        );
        let m5 = lookup_32(
            v5,
            load_tbl(&header.avx2_lo0[5]),
            load_tbl(&header.avx2_lo1[5]),
        );
        let m6 = lookup_32(
            v6,
            load_tbl(&header.avx2_lo0[6]),
            load_tbl(&header.avx2_lo1[6]),
        );
        let m7 = lookup_32(
            v7,
            load_tbl(&header.avx2_lo0[7]),
            load_tbl(&header.avx2_lo1[7]),
        );

        let low_or = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3)),
            _mm256_or_si256(_mm256_or_si256(m4, m5), _mm256_or_si256(m6, m7)),
        );

        let state = if IS_9B {
            let h0 = _mm256_shuffle_epi8(
                load_tbl(&header.avx2_hi[0]),
                _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f),
            );
            let h1 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[1]), _mm256_and_si256(v0, mask_0f));
            let h2 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[2]), _mm256_and_si256(v1, mask_0f));
            let h3 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[3]), _mm256_and_si256(v2, mask_0f));
            let h4 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[4]), _mm256_and_si256(v3, mask_0f));
            let h5 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[5]), _mm256_and_si256(v4, mask_0f));
            let h6 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[6]), _mm256_and_si256(v5, mask_0f));
            let h7 =
                _mm256_shuffle_epi8(load_tbl(&header.avx2_hi[7]), _mm256_and_si256(v6, mask_0f));

            let high_or = _mm256_or_si256(
                _mm256_or_si256(_mm256_or_si256(h0, h1), _mm256_or_si256(h2, h3)),
                _mm256_or_si256(_mm256_or_si256(h4, h5), _mm256_or_si256(h6, h7)),
            );
            _mm256_or_si256(low_or, high_or)
        } else {
            low_or
        };

        _mm256_xor_si256(state, ones)
    };

    let hit_mask_32 = |inv: __m256i, abm: u8| -> u64 {
        let active_vec = _mm256_set1_epi8(abm as i8);
        let masked = _mm256_and_si256(inv, active_vec);
        let eq_zero = _mm256_cmpeq_epi8(masked, zero);
        (!(_mm256_movemask_epi8(eq_zero) as u32)) as u64
    };

    let min_req = header.global_min_len as usize;
    let first_possible = min_req.saturating_sub(hist_len + 1);
    let eff_start = start_offset.max(first_possible);
    if eff_start >= buf.len() {
        return true;
    }

    let mut pos = eff_start;
    if buf.len() <= 32 || pos < 8 {
        let mut zone = [0u8; 48];
        let h_take = hist_len.min(16);
        if h_take > 0 {
            zone[16 - h_take..16].copy_from_slice(&history[hist_len - h_take..]);
        }
        let copy_n = buf.len().min(32);
        zone[16..16 + copy_n].copy_from_slice(&buf[..copy_n]);
        let z_ptr = unsafe { zone.as_ptr().add(16) };
        let inv = eval_32(z_ptr);
        let valid_mask = (((1u64 << copy_n) - 1) & (!0u64 << pos)) & 0xFFFF_FFFF;
        let hit_mask = hit_mask_32(inv, active_bmask) & valid_mask;
        if hit_mask != 0 {
            let mut raw_inv = [0u8; 32];
            unsafe { _mm256_storeu_si256(raw_inv.as_mut_ptr() as *mut __m256i, inv) };
            if !drain_hits_block(
                slab,
                header,
                &raw_inv,
                hit_mask,
                valid_mask,
                z_ptr,
                0,
                hist_len,
                history,
                buf,
                groups,
                &mut active_bmask,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if active_bmask == 0 {
                return true;
            }
        }
        if buf.len() <= 32 {
            return true;
        }
        pos = 32;
    }

    let buf_ptr = buf.as_ptr();
    while pos + 32 <= buf.len() {
        let cur_ptr = unsafe { buf_ptr.add(pos) };
        let inv = eval_32(cur_ptr);
        let hit_mask = hit_mask_32(inv, active_bmask);
        if hit_mask != 0 {
            let mut raw_inv = [0u8; 32];
            unsafe { _mm256_storeu_si256(raw_inv.as_mut_ptr() as *mut __m256i, inv) };
            if !drain_hits_block(
                slab,
                header,
                &raw_inv,
                hit_mask,
                0xFFFF_FFFF,
                cur_ptr,
                pos,
                hist_len,
                history,
                buf,
                groups,
                &mut active_bmask,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if active_bmask == 0 {
                return true;
            }
        }
        pos += 32;
    }

    if pos < buf.len() {
        if buf.len() >= 39 {
            let tail_base = buf.len() - 32;
            let skip = pos - tail_base;
            let valid_mask = (!0u64 << skip) & 0xFFFF_FFFF;
            let cur_ptr = unsafe { buf_ptr.add(tail_base) };
            let inv = eval_32(cur_ptr);
            let hit_mask = hit_mask_32(inv, active_bmask) & valid_mask;
            if hit_mask != 0 {
                let mut raw_inv = [0u8; 32];
                unsafe { _mm256_storeu_si256(raw_inv.as_mut_ptr() as *mut __m256i, inv) };
                if !drain_hits_block(
                    slab,
                    header,
                    &raw_inv,
                    hit_mask,
                    valid_mask,
                    cur_ptr,
                    tail_base,
                    hist_len,
                    history,
                    buf,
                    groups,
                    &mut active_bmask,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                ) {
                    return false;
                }
            }
        } else {
            let rem = buf.len() - pos;
            let mut zone = [0u8; 48];
            zone[8..16].copy_from_slice(&buf[pos - 8..pos]);
            zone[16..16 + rem].copy_from_slice(&buf[pos..]);
            let z_ptr = unsafe { zone.as_ptr().add(16) };
            let inv = eval_32(z_ptr);
            let valid_mask = (1u64 << rem) - 1;
            let hit_mask = hit_mask_32(inv, active_bmask) & valid_mask;
            if hit_mask != 0 {
                let mut raw_inv = [0u8; 32];
                unsafe { _mm256_storeu_si256(raw_inv.as_mut_ptr() as *mut __m256i, inv) };
                if !drain_hits_block(
                    slab,
                    header,
                    &raw_inv,
                    hit_mask,
                    valid_mask,
                    z_ptr,
                    pos,
                    hist_len,
                    history,
                    buf,
                    groups,
                    &mut active_bmask,
                    exhausted,
                    &mut last_ekey,
                    on_hit,
                ) {
                    return false;
                }
            }
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn exec_harry_scalar<F>(
    slab: &AlignedSlab,
    header: &HarryHeader,
    history: &[u8],
    buf: &[u8],
    start_offset: usize,
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    let mut active_bmask = compute_active_bmask(header, *groups);
    if active_bmask == 0 || buf.is_empty() || start_offset >= buf.len() {
        return true;
    }
    let hist_len = history.len();
    let min_req = header.global_min_len as usize;
    let first_possible = min_req.saturating_sub(hist_len + 1);
    let eff_start = start_offset.max(first_possible);
    let mut last_ekey = u32::MAX;

    let get_byte = |end_pos: usize, back: usize| -> u8 {
        if end_pos >= back {
            buf[end_pos - back]
        } else {
            let h_back = back - end_pos;
            if hist_len >= h_back {
                history[hist_len - h_back]
            } else {
                0
            }
        }
    };

    for end_pos in eff_start..buf.len() {
        let mut st = 0u8;
        let b0 = get_byte(end_pos, 0);
        if header.vbmi_mode == 1 {
            st |= header.cols_low[0][(b0 & 0x3F) as usize];
            for (k, col) in header.cols_low.iter().enumerate().skip(1) {
                let cur = get_byte(end_pos, k);
                st |= col[(cur & 0x3F) as usize];
            }
        } else {
            st |=
                header.cols_low[0][(b0 & 0x3F) as usize] | header.cols_high[0][(b0 >> 6) as usize];
            let mut prev_nxt = b0;
            for k in 1..8usize {
                let cur = get_byte(end_pos, k);
                let (il, ih) = harry12_indices(cur, prev_nxt);
                st |= header.cols_low[k][il] | header.cols_high[k][ih];
                prev_nxt = cur;
            }
        }
        let raw_inv = !st;
        let mut b_hits = raw_inv & active_bmask;
        while b_hits != 0 {
            let b_idx = b_hits.trailing_zeros() as usize;
            b_hits &= b_hits - 1;
            if (active_bmask & (1u8 << b_idx)) == 0 {
                continue;
            }
            let chdr = slab.get_pod(header.confirms[b_idx]).unwrap();
            let cv = ConfirmView::new(slab, chdr);
            let prev_groups = *groups;
            if !cv.verify_at_end(
                history,
                buf,
                end_pos,
                1u64 << b_idx,
                groups,
                exhausted,
                &mut last_ekey,
                on_hit,
            ) {
                return false;
            }
            if *groups != prev_groups {
                active_bmask = compute_active_bmask(header, *groups);
                if active_bmask == 0 {
                    return true;
                }
                b_hits |= raw_inv & active_bmask & (!0u8 << (b_idx + 1));
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn exec_harry<F>(
    slab: &AlignedSlab,
    header: &HarryHeader,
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
    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Vbmi {
            return unsafe {
                if header.vbmi_mode == 1 {
                    exec_harry_vbmi::<false, F>(
                        slab,
                        header,
                        history,
                        buf,
                        start_offset,
                        groups,
                        exhausted,
                        on_hit,
                    )
                } else {
                    exec_harry_vbmi::<true, F>(
                        slab,
                        header,
                        history,
                        buf,
                        start_offset,
                        groups,
                        exhausted,
                        on_hit,
                    )
                }
            };
        }
        if level >= SimdLevel::Avx2 {
            return unsafe {
                if header.avx2_mode == 1 {
                    exec_harry_avx2::<false, F>(
                        slab,
                        header,
                        history,
                        buf,
                        start_offset,
                        groups,
                        exhausted,
                        on_hit,
                    )
                } else {
                    exec_harry_avx2::<true, F>(
                        slab,
                        header,
                        history,
                        buf,
                        start_offset,
                        groups,
                        exhausted,
                        on_hit,
                    )
                }
            };
        }
    }
    let _ = level;
    exec_harry_scalar(
        slab,
        header,
        history,
        buf,
        start_offset,
        groups,
        exhausted,
        on_hit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{Arch, ModeTag, Platform};
    use crate::lit::fdr::{compile_fdr, exec_fdr};

    #[test]
    fn harry_eight_byte_matches_at_block_boundaries() {
        let host = crate::common::host_platform();
        let needle = b"abcdefgh";
        let lits = vec![LiteralDef {
            bytes: needle.to_vec(),
            caseless: false,
            groups: 1,
            report_id: ReportId(1),
            ekey: u32::MAX,
            bucket: 0,
        }];
        let mut builder = BytecodeBuilder::new(ModeTag::Block, host);
        let off = compile_harry(&mut builder, lits.clone());
        let harry = builder.finish(off.raw_offset());
        let header = harry.get_pod(off).unwrap();
        let mut builder = BytecodeBuilder::new(ModeTag::Block, host);
        let off = compile_fdr(&mut builder, lits);
        let fdr = builder.finish(off.raw_offset());
        let fdr_header = fdr.get_pod(off).unwrap();

        for len in (32..=39).chain(64..=71) {
            let mut buf = vec![0; len];
            buf[..8].copy_from_slice(needle);
            buf[len - 8..].copy_from_slice(needle);
            let mut expected = Vec::new();
            exec_fdr(
                &fdr,
                fdr_header,
                &[],
                &buf,
                0,
                &mut 1,
                &mut None,
                SimdLevel::Scalar,
                &mut |r, e, l, _, _| {
                    expected.push((r, e, l));
                    true
                },
            );
            assert_eq!(expected, [(ReportId(1), 7, 8), (ReportId(1), len - 1, 8)]);

            // Both start offsets include the first legal match end (7).
            for start in [0, 7] {
                for level in [SimdLevel::Scalar, SimdLevel::Avx2, SimdLevel::Avx512Vbmi] {
                    if level > host.simd_level {
                        continue;
                    }
                    let mut hits = Vec::new();
                    exec_harry(
                        &harry,
                        header,
                        &[],
                        &buf,
                        start,
                        &mut 1,
                        &mut None,
                        level,
                        &mut |r, e, l, _, _| {
                            hits.push((r, e, l));
                            true
                        },
                    );
                    assert_eq!(hits, expected, "len={len} start={start} level={level:?}");
                }
            }
        }
    }

    #[test]
    fn harry_matches_fdr_across_boundaries_and_scales() {
        let mut lits = Vec::new();
        for i in 0..800u32 {
            let s = format!("crs_sig_rule_{i:04}_payload");
            lits.push(LiteralDef {
                bytes: s.into_bytes(),
                caseless: (i % 2) == 0,
                groups: 1,
                report_id: ReportId(i),
                ekey: u32::MAX,
                bucket: 0,
            });
        }
        for (idx, short) in [
            "ab", "xyz", "SELECT", "UNION", "<?php", "/bin/sh", "cmd.exe",
        ]
        .iter()
        .enumerate()
        {
            lits.push(LiteralDef {
                bytes: short.as_bytes().to_vec(),
                caseless: true,
                groups: 1,
                report_id: ReportId(1000 + idx as u32),
                ekey: u32::MAX,
                bucket: 0,
            });
        }

        let plat = Platform {
            arch: Arch::X86_64,
            simd_level: SimdLevel::Avx2,
        };
        let mut b_harry = BytecodeBuilder::new(ModeTag::Block, plat);
        let h_off = compile_harry(&mut b_harry, lits.clone());
        let s_harry = b_harry.finish(h_off.raw_offset());
        let h_hdr = s_harry.get_pod(h_off).unwrap();

        let mut b_fdr = BytecodeBuilder::new(ModeTag::Block, plat);
        let f_off = compile_fdr(&mut b_fdr, lits);
        let s_fdr = b_fdr.finish(f_off.raw_offset());
        let f_hdr = s_fdr.get_pod(f_off).unwrap();

        let sample = b"GET /index.php?q=union+select+1,2,3&cmd=/BIN/SH&x=ab&tail=crs_sig_rule_0420_payload_end_xyz_<?PHP_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_crs_sig_rule_0799_payload!";

        for len in [
            1usize,
            2,
            7,
            15,
            31,
            32,
            33,
            38,
            39,
            40,
            63,
            64,
            65,
            70,
            71,
            72,
            sample.len(),
        ] {
            let sub = &sample[..len.min(sample.len())];
            let mut hits_fdr = Vec::new();
            let mut g1 = 1u64;
            exec_fdr(
                &s_fdr,
                f_hdr,
                &[],
                sub,
                0,
                &mut g1,
                &mut None,
                SimdLevel::Avx2,
                &mut |r, e, l, _, _| {
                    hits_fdr.push((r, e, l));
                    true
                },
            );

            for lvl in [SimdLevel::Scalar, crate::common::host_platform().simd_level] {
                let mut hits_h = Vec::new();
                let mut g2 = 1u64;
                exec_harry(
                    &s_harry,
                    h_hdr,
                    &[],
                    sub,
                    0,
                    &mut g2,
                    &mut None,
                    lvl,
                    &mut |r, e, l, _, _| {
                        hits_h.push((r, e, l));
                        true
                    },
                );
                hits_fdr.sort_by_key(|x| (x.1, x.0.0));
                hits_h.sort_by_key(|x| (x.1, x.0.0));
                assert_eq!(hits_h, hits_fdr, "mismatch on len={len} level={lvl:?}");
            }
        }

        // Also test streaming cross-history split at every offset
        for split in [1usize, 3, 7, 16, 31, 32, 35, 64, 70] {
            let (h_part, c_part) = sample.split_at(split);
            let mut hits_fdr = Vec::new();
            let mut g1 = 1u64;
            exec_fdr(
                &s_fdr,
                f_hdr,
                h_part,
                c_part,
                0,
                &mut g1,
                &mut None,
                SimdLevel::Scalar,
                &mut |r, e, l, _, _| {
                    hits_fdr.push((r, e, l));
                    true
                },
            );
            let mut hits_h = Vec::new();
            let mut g2 = 1u64;
            exec_harry(
                &s_harry,
                h_hdr,
                h_part,
                c_part,
                0,
                &mut g2,
                &mut None,
                crate::common::host_platform().simd_level,
                &mut |r, e, l, _, _| {
                    hits_h.push((r, e, l));
                    true
                },
            );
            hits_fdr.sort_by_key(|x| (x.1, x.0.0));
            hits_h.sort_by_key(|x| (x.1, x.0.0));
            assert_eq!(hits_h, hits_fdr, "stream split={split} mismatch");
        }
    }
}
