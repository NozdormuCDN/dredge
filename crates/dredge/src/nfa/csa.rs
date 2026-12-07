use crate::common::{
    AlignedSlab, AutomatonBackend, ByteClassMap, BytecodeBuilder, CharReach, Offset, ReportId,
    SimdLevel, SliceOffset,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::accel::AccelScheme;
use crate::nfa::hyperflex::{
    HyperflexHeader, advance_hyperflex_hot_only, try_compile_hyperflex_with_map,
};
use crate::nfa::mcclellan::{RawDfa, StateReportRange};
use bytemuck::{Pod, Zeroable};
use fixedbitset::FixedBitSet;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::VecDeque;

pub const MAX_CSA_COUNTERS: usize = 8;

pub const CSA_REG_MASK64: u8 = 1;
pub const CSA_REG_INTERVAL: u8 = 2;
pub const CSA_REG_MASK256: u8 = 3;

/// 40-byte POD interval clock register for bounded counting sets `n > 64`.
/// Exact without overflow under Gap-W Coalescence (`3n + 8 >= 4m`) or disjoint/contiguous entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CountingSetReg {
    pub clock: u32,
    pub head: u8,
    pub len: u8,
    pub pad: u16,
    pub spans: [[u32; 2]; 4],
}

impl CountingSetReg {
    #[inline(always)]
    pub fn clear(&mut self) {
        *self = Self::zeroed();
    }

    #[inline(always)]
    pub fn can_exit(&self, min_c: u32) -> bool {
        self.len > 0 && self.clock.wrapping_sub(self.spans[(self.head & 3) as usize][0]) >= min_c
    }

    #[inline(always)]
    pub fn step(&mut self, in_reach: bool, enter_one: bool, min_c: u32, max_c: u32) {
        if !in_reach {
            if enter_one {
                self.clock = 1;
                self.head = 0;
                self.len = 1;
                self.pad = 0;
                self.spans = [[0, 0]; 4];
            } else if self.len != 0 {
                self.clear();
            }
            return;
        }

        if self.len == 0 {
            if enter_one {
                self.clock = 1;
                self.head = 0;
                self.len = 1;
                self.pad = 0;
                self.spans = [[0, 0]; 4];
            }
            return;
        }

        let clk = self.clock.wrapping_add(1);
        self.clock = clk;

        // 1. Prune ages `> max_c` from oldest end.
        while self.len > 0 {
            let h_idx = (self.head & 3) as usize;
            let oldest_age = clk.wrapping_sub(self.spans[h_idx][0]);
            if oldest_age <= max_c {
                break;
            }
            let newest_in_span = clk.wrapping_sub(self.spans[h_idx][1]);
            if newest_in_span > max_c {
                self.spans[h_idx] = [0, 0];
                self.head = self.head.wrapping_add(1) & 3;
                self.len -= 1;
            } else {
                self.spans[h_idx][0] = clk.wrapping_sub(max_c);
                break;
            }
        }

        // 2. Prefix-subsumption: if the second-oldest span has already reached `min_c`,
        // the oldest span is strictly dominated for all future steps.
        while self.len >= 2 {
            let next_idx = (self.head.wrapping_add(1) & 3) as usize;
            if clk.wrapping_sub(self.spans[next_idx][0]) >= min_c {
                let h_idx = (self.head & 3) as usize;
                self.spans[h_idx] = [0, 0];
                self.head = self.head.wrapping_add(1) & 3;
                self.len -= 1;
            } else {
                break;
            }
        }

        // 3. Insert new age `1` (`birth = clk - 1`) with exact Gap-W Coalescence.
        if enter_one {
            let birth_new = clk.wrapping_sub(1);
            if self.len == 0 {
                self.clock = 1;
                self.head = 0;
                self.len = 1;
                self.spans = [[0, 0]; 4];
            } else {
                let tail_idx = (self.head.wrapping_add(self.len - 1) & 3) as usize;
                let youngest_age = clk.wrapping_sub(self.spans[tail_idx][1]);
                let w_plus_1 = (max_c - min_c).saturating_add(2);
                if youngest_age <= w_plus_1 {
                    self.spans[tail_idx][1] = birth_new;
                } else if self.len < 4 {
                    let ins_idx = (self.head.wrapping_add(self.len) & 3) as usize;
                    self.spans[ins_idx] = [birth_new, birth_new];
                    self.len += 1;
                } else {
                    // Fallback safety (unreachable under compile-time guard).
                    self.spans[tail_idx][1] = birth_new;
                }
            }
        } else if self.len == 0 {
            self.clear();
        }
    }
}

const _: () = assert!(core::mem::size_of::<CountingSetReg>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CsaCounterSpec {
    pub reach: CharReach,
    pub keep_mask64: u64,
    pub exit_mask64: u64,
    pub min_count: u32,
    pub max_count: u32,
    pub accept_start: u32,
    pub accept_len: u32,
    pub eod_start: u32,
    pub eod_len: u32,
    pub state_byte_off: u16,
    pub reg_kind: u8,
    pub has_all_reach: u8,
    pub pad: [u32; 5],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CsaHeader {
    pub reset_reach: CharReach,
    pub skel_transitions: SliceOffset<u16>,
    pub skel_accels: SliceOffset<AccelScheme>,
    pub skel_reports: SliceOffset<StateReportRange>,
    pub v0_masks: SliceOffset<u8>,
    pub exit_row_idx: SliceOffset<u16>,
    pub exit_union_table: SliceOffset<u16>,
    pub counters: SliceOffset<CsaCounterSpec>,
    pub report_pool: SliceOffset<ReportId>,
    pub hyperflex_off: Offset<HyperflexHeader>,
    pub classes: ByteClassMap,
    pub state_count: u16,
    pub anchored_start: u16,
    pub unanchored_start: u16,
    pub accel_min_id: u16,
    pub accept_min_id: u16,
    pub total_state_bytes: u16,
    pub num_counters: u8,
    pub stride_shift: u8,
    pub chain_accept_mask: u8,
    pub chain_eod_mask: u8,
    pub pad: [u8; 8],
}

#[derive(Clone)]
struct ExtractedChain {
    v0: usize,
    removed_interior: Vec<usize>,
    reach: CharReach,
    min_count: u32,
    max_count: u32,
    reg_kind: u8,
    tail_succs: Vec<usize>,
    tail_accepts: SmallVec<[ReportId; 2]>,
    tail_eods: SmallVec<[ReportId; 2]>,
}

fn classify_counter_reg(
    ng: &NgGraph,
    preds: &[Vec<usize>],
    v0: usize,
    reach: CharReach,
    min_c: u32,
    max_c: u32,
) -> Option<u8> {
    if min_c == 0 || min_c > max_c {
        return None;
    }
    if max_c <= 64 {
        return Some(CSA_REG_MASK64);
    }
    // Theorem 2 (Gap-W Coalescence): `3 * max_c + 8 >= 4 * min_c` guarantees `<= 4` spans for ALL inputs.
    if 3 * (max_c as u64) + 8 >= 4 * (min_c as u64) {
        return Some(CSA_REG_INTERVAL);
    }
    if max_c <= 256 {
        return Some(CSA_REG_MASK256);
    }
    // Check single-entry / disjoint-entry / contiguous-unanchored-run invariants for `max_c > 256`.
    let v0_preds = &preds[v0];
    if v0_preds.is_empty() {
        return None;
    }
    // Strictly start-anchored acyclic prefix into `v0` with `<= 4` distinct path lengths from `NG_START`:
    // `v0` can be entered at most 4 times across the entire input!
    {
        let mut vis = vec![false; ng.vertices.len()];
        let mut stack = vec![v0];
        vis[v0] = true;
        let mut has_ds_or_cycle = false;
        let mut anc_nodes = Vec::new();
        while let Some(u) = stack.pop() {
            anc_nodes.push(u);
            for &p in &preds[u] {
                if p == NG_START_DS {
                    has_ds_or_cycle = true;
                    break;
                }
                if p == NG_START {
                    continue;
                }
                if ng.vertices[p].succs.contains(&p) || p == v0 {
                    has_ds_or_cycle = true;
                    break;
                }
                if !vis[p] {
                    vis[p] = true;
                    stack.push(p);
                }
            }
            if has_ds_or_cycle {
                break;
            }
        }
        if !has_ds_or_cycle && anc_nodes.len() <= 64 {
            // Check topological acyclicity on `vis` subgraph.
            let mut indeg = vec![0u32; ng.vertices.len()];
            for &u in &anc_nodes {
                for &p in &preds[u] {
                    if p >= NG_NUM_SPECIALS && vis[p] {
                        indeg[u] += 1;
                    }
                }
            }
            let mut q = VecDeque::new();
            let mut depths: Vec<SmallVec<[u16; 4]>> = vec![SmallVec::new(); ng.vertices.len()];
            for &u in &anc_nodes {
                if preds[u].contains(&NG_START) {
                    depths[u].push(1);
                }
                if indeg[u] == 0 {
                    q.push_back(u);
                }
            }
            let mut popped = 0usize;
            let mut too_many = false;
            while let Some(u) = q.pop_front() {
                popped += 1;
                let du = depths[u].clone();
                for &w in &ng.vertices[u].succs {
                    if w < ng.vertices.len() && vis[w] {
                        for &d in &du {
                            let nd = d.saturating_add(1);
                            if !depths[w].contains(&nd) {
                                if depths[w].len() >= 4 {
                                    too_many = true;
                                } else {
                                    depths[w].push(nd);
                                }
                            }
                        }
                        indeg[w] -= 1;
                        if indeg[w] == 0 {
                            q.push_back(w);
                        }
                    }
                }
            }
            if popped == anc_nodes.len() && !too_many && !depths[v0].is_empty() && depths[v0].len() <= 4 {
                return Some(CSA_REG_INTERVAL);
            }
        }
    }
    // Disjoint predecessor reach from `reach`: `v0` cannot re-trigger without clearing `reach`!
    let mut pred_reach = CharReach::empty();
    let mut has_ds = false;
    for &p in v0_preds {
        if p == NG_START_DS {
            has_ds = true;
        } else if p >= NG_NUM_SPECIALS {
            pred_reach |= ng.vertices[p].reach;
        }
    }
    if !has_ds && (pred_reach & reach).is_empty() {
        return Some(CSA_REG_INTERVAL);
    }
    // Unanchored contiguous run (`NG_START_DS -> v0` directly, or `NG_START_DS -> first_b -> v0`
    // where `first_b.reach == reach`): every consecutive byte in `reach` enters `v0` with gap 1!
    if has_ds
        || v0_preds.iter().any(|&p| {
            p >= NG_NUM_SPECIALS
                && ng.vertices[p].reach == reach
                && preds[p].contains(&NG_START_DS)
        })
    {
        return Some(CSA_REG_INTERVAL);
    }
    None
}

pub(crate) fn can_compile_symbolic_chains(ng: &NgGraph) -> bool {
    if ng.chains.is_empty() {
        return true;
    }
    if ng.chains.len() > MAX_CSA_COUNTERS {
        return false;
    }
    let n = ng.vertices.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, vert) in ng.vertices.iter().enumerate() {
        for &v in &vert.succs {
            if !(u == NG_START_DS && v == NG_START_DS) {
                preds[v].push(u);
            }
        }
    }
    ng.chains.iter().all(|c| {
        c.v0 >= NG_NUM_SPECIALS
            && c.v0 < n
            && classify_counter_reg(
                ng,
                &preds,
                c.v0,
                ng.vertices[c.v0].reach,
                c.min_count,
                c.max_count,
            )
            .is_some()
    })
}

fn extract_csa_chains(ng: &NgGraph, min_unrolled_len: usize) -> Option<Vec<ExtractedChain>> {
    let n = ng.vertices.len();
    if n <= NG_NUM_SPECIALS {
        return None;
    }
    if ng.chains.len() > MAX_CSA_COUNTERS {
        return None;
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, vert) in ng.vertices.iter().enumerate() {
        for &v in &vert.succs {
            if !(u == NG_START_DS && v == NG_START_DS) {
                preds[v].push(u);
            }
        }
    }

    let mut claimed = vec![false; n];
    let mut out: Vec<ExtractedChain> = Vec::new();

    // 1. Symbolic chains (`max_count > 4096` lowered by `ng.rs`).
    for sym in &ng.chains {
        let v0 = sym.v0;
        if v0 < NG_NUM_SPECIALS || v0 >= n || claimed[v0] {
            return None;
        }
        let vert = &ng.vertices[v0];
        let reg_kind =
            classify_counter_reg(ng, &preds, v0, vert.reach, sym.min_count, sym.max_count)?;
        claimed[v0] = true;
        out.push(ExtractedChain {
            v0,
            removed_interior: Vec::new(),
            reach: vert.reach,
            min_count: sym.min_count,
            max_count: sym.max_count,
            reg_kind,
            tail_succs: vert.succs.clone(),
            tail_accepts: vert.accept_reports.clone(),
            tail_eods: vert.eod_reports.clone(),
        });
    }

    // 2. Unrolled homogeneous linear chains `v_0 -> v_1 -> ... -> v_{L-1}` in `ng.vertices`.
    let is_cont = |u: usize, w: usize, claimed_slice: &[bool]| -> bool {
        w >= NG_NUM_SPECIALS
            && w != u
            && !claimed_slice[w]
            && preds[w].as_slice() == [u]
            && !ng.vertices[u].succs.contains(&u)
            && !ng.vertices[w].succs.contains(&w)
            && !ng.vertices[u].som_reset
            && !ng.vertices[w].som_reset
            && ng.vertices[w].reach == ng.vertices[u].reach
    };

    let mut candidates: Vec<ExtractedChain> = Vec::new();
    for start_v in NG_NUM_SPECIALS..n {
        if claimed[start_v] || ng.vertices[start_v].som_reset {
            continue;
        }
        // Skip if `start_v` is itself an interior continuation of a predecessor!
        if preds[start_v].len() == 1 {
            let p = preds[start_v][0];
            if p >= NG_NUM_SPECIALS && is_cont(p, start_v, &claimed) {
                continue;
            }
        }

        let mut chain = vec![start_v];
        let mut cur = start_v;
        loop {
            let mut next_cand = None;
            for &w in &ng.vertices[cur].succs {
                if is_cont(cur, w, &claimed) && !chain.contains(&w) {
                    next_cand = Some(w);
                    break;
                }
            }
            if let Some(nxt) = next_cand {
                chain.push(nxt);
                cur = nxt;
            } else {
                break;
            }
        }

        if chain.len() < min_unrolled_len {
            continue;
        }

        // Verify uniform tail exit profile `[m_idx .. end_len)` on maximal prefix of `chain`.
        // Note: work from the full `chain`; if the very last vertex was modified or split, check `chain`.
        let l = chain.len();
        let last_v = chain[l - 1];
        let tail_succs = ng.vertices[last_v].succs.clone();
        if tail_succs.iter().any(|s| chain[1..].contains(s)) {
            continue;
        }
        let tail_accepts = ng.vertices[last_v].accept_reports.clone();
        let tail_eods = ng.vertices[last_v].eod_reports.clone();
        if tail_succs.is_empty() && tail_accepts.is_empty() && tail_eods.is_empty() {
            continue;
        }

        let mut valid = true;
        let mut m_idx = l - 1;
        for i in (0..l - 1).rev() {
            let vi = chain[i];
            let next_vi = chain[i + 1];
            let mut ext_succs: Vec<usize> = ng.vertices[vi]
                .succs
                .iter()
                .copied()
                .filter(|&x| x != next_vi)
                .collect();
            ext_succs.sort_unstable();
            let is_empty_exit = ext_succs.is_empty()
                && ng.vertices[vi].accept_reports.is_empty()
                && ng.vertices[vi].eod_reports.is_empty();
            let matches_tail = ext_succs == tail_succs
                && ng.vertices[vi].accept_reports == tail_accepts
                && ng.vertices[vi].eod_reports == tail_eods;

            if m_idx == i + 1 && matches_tail {
                m_idx = i;
            } else if !is_empty_exit {
                valid = false;
                break;
            }
        }
        if !valid {
            continue;
        }

        let min_c = (m_idx + 1) as u32;
        let max_c = l as u32;
        let reach = ng.vertices[start_v].reach;
        let Some(reg_kind) = classify_counter_reg(ng, &preds, start_v, reach, min_c, max_c) else {
            continue;
        };

        for &v in &chain {
            claimed[v] = true;
        }
        candidates.push(ExtractedChain {
            v0: start_v,
            removed_interior: chain[1..].to_vec(),
            reach,
            min_count: min_c,
            max_count: max_c,
            reg_kind,
            tail_succs,
            tail_accepts,
            tail_eods,
        });
    }

    // Prioritize longest chains first within `MAX_CSA_COUNTERS`.
    candidates.sort_by_key(|c| core::cmp::Reverse(c.max_count));
    let rem_slots = MAX_CSA_COUNTERS.saturating_sub(out.len());
    candidates.truncate(rem_slots);
    out.extend(candidates);

    // Ensure no retained chain's `tail_succs` points into another retained chain's `removed_interior`!
    let mut is_removed = vec![false; n];
    for c in &out {
        for &rv in &c.removed_interior {
            is_removed[rv] = true;
        }
    }
    out.retain(|c| c.tail_succs.iter().all(|&s| !is_removed[s]));

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

pub(crate) fn has_beneficial_csa_chain(ng: &NgGraph) -> bool {
    !ng.chains.is_empty() || extract_csa_chains(ng, 20).is_some()
}

pub fn try_compile_csa(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    max_states: usize,
    allow_direct: bool,
) -> Option<(Offset<CsaHeader>, u32)> {
    let min_chain = if ng.chains.is_empty() { 8 } else { 4 };
    let chains = extract_csa_chains(ng, min_chain)?;
    let num_counters = chains.len();
    debug_assert!((1..=MAX_CSA_COUNTERS).contains(&num_counters));

    // Build reduced skeleton `NgGraph`: remove `removed_interior`, strip `v0` outgoing edges/reports.
    let orig_n = ng.vertices.len();
    let mut removed = vec![false; orig_n];
    let mut v0_chain_idx = vec![usize::MAX; orig_n];
    for (k, ch) in chains.iter().enumerate() {
        v0_chain_idx[ch.v0] = k;
        for &rv in &ch.removed_interior {
            removed[rv] = true;
        }
    }

    let mut old_to_skel = vec![usize::MAX; orig_n];
    let mut skel_verts: Vec<crate::compile::NgVertex> = Vec::with_capacity(orig_n);
    for sp in 0..NG_NUM_SPECIALS {
        old_to_skel[sp] = sp;
        skel_verts.push(ng.vertices[sp].clone());
        skel_verts[sp].succs.clear();
    }
    let mut skel_v0 = vec![0usize; num_counters];
    for old_u in NG_NUM_SPECIALS..orig_n {
        if removed[old_u] {
            continue;
        }
        let new_u = skel_verts.len();
        old_to_skel[old_u] = new_u;
        let mut vert = ng.vertices[old_u].clone();
        vert.succs.clear();
        if v0_chain_idx[old_u] != usize::MAX {
            let k = v0_chain_idx[old_u];
            skel_v0[k] = new_u;
            vert.accept_reports.clear();
            vert.eod_reports.clear();
            vert.pinned = true;
        }
        skel_verts.push(vert);
    }

    for old_u in 0..orig_n {
        let su = old_to_skel[old_u];
        if su == usize::MAX || (old_u >= NG_NUM_SPECIALS && v0_chain_idx[old_u] != usize::MAX) {
            continue;
        }
        for &old_v in &ng.vertices[old_u].succs {
            let sv = old_to_skel[old_v];
            if sv != usize::MAX && !skel_verts[su].succs.contains(&sv) {
                skel_verts[su].succs.push(sv);
            }
        }
    }

    let skel_vcount = skel_verts.len();
    let mut reaches: Vec<CharReach> = skel_verts
        .iter()
        .skip(NG_NUM_SPECIALS)
        .map(|v| v.reach)
        .collect();
    for ch in &chains {
        reaches.push(ch.reach);
    }
    let classes = ByteClassMap::from_reaches(&reaches);
    let alpha = classes.alphabet_len();
    let stride = classes.stride();

    let mut rep_byte = vec![0u8; alpha];
    let mut seen_cls = vec![false; alpha];
    for b in 0..=255u8 {
        let c = classes.classify(b);
        if !seen_cls[c] {
            seen_cls[c] = true;
            rep_byte[c] = b;
        }
    }

    // Precompute `Y_k(cls)` (skeleton vertices in `tail_succs[k]` matching `rep_byte[cls]`).
    let mut exit_sets: Vec<Option<FixedBitSet>> = vec![None; num_counters * stride];
    for (k, ch) in chains.iter().enumerate() {
        for cls in 0..alpha {
            let b = rep_byte[cls];
            let mut y = FixedBitSet::with_capacity(skel_vcount);
            let mut any = false;
            for &old_dst in &ch.tail_succs {
                let sd = old_to_skel[old_dst];
                if sd >= NG_NUM_SPECIALS && skel_verts[sd].reach.contains(b) {
                    y.insert(sd);
                    any = true;
                }
            }
            if any {
                exit_sets[k * stride + cls] = Some(y);
            }
        }
    }

    // Powerset determinization of `skel_verts` closed under `Z -> Z ∪ Y_k(cls)`.
    let cap = max_states.min(4096);
    if cap < 4 {
        return None;
    }

    let mut state_map: FxHashMap<FixedBitSet, usize> = FxHashMap::default();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut state_sets: Vec<FixedBitSet> = Vec::new();
    let mut transitions: Vec<Vec<usize>> = Vec::new();

    let empty_set = FixedBitSet::with_capacity(skel_vcount);
    state_map.insert(empty_set.clone(), 0);
    state_sets.push(empty_set);
    transitions.push(vec![0; alpha]);

    let insert_set = |set: FixedBitSet,
                      map: &mut FxHashMap<FixedBitSet, usize>,
                      sets: &mut Vec<FixedBitSet>,
                      trans: &mut Vec<Vec<usize>>,
                      q: &mut VecDeque<usize>|
     -> Option<usize> {
        if let Some(&id) = map.get(&set) {
            return Some(id);
        }
        let id = sets.len();
        if id >= cap {
            return None;
        }
        map.insert(set.clone(), id);
        sets.push(set);
        trans.push(vec![0; alpha]);
        q.push_back(id);
        Some(id)
    };

    let mut unanch = FixedBitSet::with_capacity(skel_vcount);
    if skel_verts[NG_START_DS].succs.contains(&NG_START_DS) {
        unanch.insert(NG_START_DS);
    }
    let mut anch = unanch.clone();
    anch.insert(NG_START);

    let unanchored_start = insert_set(
        unanch,
        &mut state_map,
        &mut state_sets,
        &mut transitions,
        &mut queue,
    )?;
    let anchored_start = insert_set(
        anch,
        &mut state_map,
        &mut state_sets,
        &mut transitions,
        &mut queue,
    )?;

    // Also pre-register pure `Y_k(cls)` states and close every discovered state under union with `Y_k(cls)`.
    let mut active_exit_rows: Vec<(usize, usize, FixedBitSet)> = Vec::new();
    let mut exit_row_idx = vec![u16::MAX; num_counters * stride];
    for k in 0..num_counters {
        for cls in 0..alpha {
            if let Some(ref y) = exit_sets[k * stride + cls] {
                let row_id = u16::try_from(active_exit_rows.len()).ok()?;
                exit_row_idx[k * stride + cls] = row_id;
                active_exit_rows.push((k, cls, y.clone()));
            }
        }
    }

    let mut exit_union_rows: Vec<Vec<u16>> = vec![Vec::new(); active_exit_rows.len()];

    while let Some(sid) = queue.pop_front() {
        // Ensure `exit_union_rows[r][sid]` is populated for all active exit rows!
        for (r_idx, (_, _, y_set)) in active_exit_rows.iter().enumerate() {
            let mut merged_set = state_sets[sid].clone();
            merged_set.union_with(y_set);
            let mid = insert_set(
                merged_set,
                &mut state_map,
                &mut state_sets,
                &mut transitions,
                &mut queue,
            )?;
            if exit_union_rows[r_idx].len() <= sid {
                exit_union_rows[r_idx].resize(sid + 1, 0);
            }
            exit_union_rows[r_idx][sid] = mid as u16;
        }

        let mut cand_union = FixedBitSet::with_capacity(skel_vcount);
        for v in state_sets[sid].ones() {
            for &succ in &skel_verts[v].succs {
                cand_union.insert(succ);
            }
        }

        for cls in 0..alpha {
            let b = rep_byte[cls];
            let mut next_set = FixedBitSet::with_capacity(skel_vcount);
            if cand_union.contains(NG_START_DS) {
                next_set.insert(NG_START_DS);
            }
            for u in cand_union.ones() {
                if u >= NG_NUM_SPECIALS && skel_verts[u].reach.contains(b) {
                    next_set.insert(u);
                }
            }
            let next_id = insert_set(
                next_set,
                &mut state_map,
                &mut state_sets,
                &mut transitions,
                &mut queue,
            )?;
            transitions[sid][cls] = next_id;
        }
    }

    let raw_total = state_sets.len();
    if raw_total > max_states {
        return None;
    }

    let mut accepts: Vec<Vec<ReportId>> = vec![Vec::new(); raw_total];
    let mut eods: Vec<Vec<ReportId>> = vec![Vec::new(); raw_total];
    let mut accels: Vec<AccelScheme> = vec![AccelScheme::none(); raw_total];
    let mut raw_v0_masks = vec![0u8; raw_total];

    for sid in 1..raw_total {
        let mut acc = Vec::new();
        let mut eod = Vec::new();
        for v in state_sets[sid].ones() {
            if v >= NG_NUM_SPECIALS {
                acc.extend_from_slice(&skel_verts[v].accept_reports);
                eod.extend_from_slice(&skel_verts[v].eod_reports);
            }
        }
        acc.sort_unstable();
        acc.dedup();
        eod.sort_unstable();
        eod.dedup();
        accepts[sid] = acc;
        eods[sid] = eod;

        let mut v0m = 0u8;
        for (k, &sv0) in skel_v0.iter().enumerate() {
            if state_sets[sid].contains(sv0) {
                v0m |= 1u8 << k;
            }
        }
        raw_v0_masks[sid] = v0m;

        if accepts[sid].is_empty() && v0m == 0 {
            let mut exit_reach = CharReach::empty();
            for (cls, &dst_s) in transitions[sid].iter().enumerate().take(alpha) {
                if dst_s != sid {
                    let b_cls = cls as u8;
                    for b in 0..=255u8 {
                        if classes.classes[b as usize] == b_cls {
                            exit_reach.set(b);
                        }
                    }
                }
            }
            accels[sid] = AccelScheme::from_exit_reach(&exit_reach);
        }
    }

    let raw_dfa = RawDfa {
        classes,
        transitions,
        accepts,
        eods,
        accels,
        anchored_start,
        unanchored_start,
    };

    // Force `v0_masks[s] != 0` states to be cold in Hyperflex so SIMD never skips seeding a counter!
    let forced_cold: Vec<bool> = raw_v0_masks.iter().map(|&m| m != 0).collect();
    let hf_compiled = if builder.automaton_backend() != AutomatonBackend::Legacy {
        let force_hf = builder.automaton_backend() == AutomatonBackend::Hyperflex;
        try_compile_hyperflex_with_map(
            builder,
            &raw_dfa,
            allow_direct,
            force_hf,
            Some(&forced_cold),
        )
    } else {
        None
    };

    // Order states consistently (`old_to_new`).
    let (hyperflex_off, old_to_new, accel_min_id, accept_min_id, ordered_accels) =
        if let Some((hf_off, o2n)) = hf_compiled {
            let hh = builder.read_pod(hf_off);
            // Note: when `active_mask == 0` in scalar fallback, we also provide a clean `ordered_accels` slice.
            let mut new_to_old = vec![0usize; raw_total];
            for (old_s, &ns) in o2n.iter().enumerate() {
                new_to_old[ns as usize] = old_s;
            }
            // Build per-state accel table indexed directly by `new_s` for simplicity when `new_s < accept_min_id`.
            let mut full_accels = vec![AccelScheme::none(); hh.accept_min_id as usize];
            for ns in 1..(hh.accept_min_id as usize) {
                full_accels[ns] = raw_dfa.accels[new_to_old[ns]];
            }
            (hf_off, o2n, 1u16, hh.accept_min_id, full_accels)
        } else {
            let mut normal_st = Vec::new();
            let mut accel_st = Vec::new();
            let mut accept_st = Vec::new();
            for s in 1..raw_total {
                if !raw_dfa.accepts[s].is_empty() {
                    accept_st.push(s);
                } else if raw_dfa.accels[s].is_active() {
                    accel_st.push(s);
                } else {
                    normal_st.push(s);
                }
            }
            let mut n2o = Vec::with_capacity(raw_total);
            n2o.push(0usize);
            n2o.extend_from_slice(&normal_st);
            let acc_min = n2o.len() as u16;
            n2o.extend_from_slice(&accel_st);
            let acp_min = n2o.len() as u16;
            n2o.extend_from_slice(&accept_st);
            let mut o2n = vec![0u16; raw_total];
            for (ni, &oi) in n2o.iter().enumerate() {
                o2n[oi] = ni as u16;
            }
            let ord_acc: Vec<AccelScheme> = accel_st.iter().map(|&oi| raw_dfa.accels[oi]).collect();
            (Offset::null(), o2n, acc_min, acp_min, ord_acc)
        };

    let mut new_to_old = vec![0usize; raw_total];
    for (old_s, &ns) in old_to_new.iter().enumerate() {
        new_to_old[ns as usize] = old_s;
    }

    let mut skel_trans = vec![0u16; raw_total * stride];
    let mut v0_masks = vec![0u8; raw_total];
    let mut skel_reports = vec![
        StateReportRange {
            accept_start: 0,
            accept_len: 0,
            eod_start: 0,
            eod_len: 0,
        };
        raw_total
    ];
    let mut report_pool: Vec<ReportId> = Vec::new();

    for new_s in 0..raw_total {
        let old_s = new_to_old[new_s];
        v0_masks[new_s] = raw_v0_masks[old_s];
        for cls in 0..alpha {
            skel_trans[new_s * stride + cls] = old_to_new[raw_dfa.transitions[old_s][cls]];
        }
        let acc_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw_dfa.accepts[old_s]);
        let acc_len = (report_pool.len() as u32) - acc_start;
        let eod_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw_dfa.eods[old_s]);
        let eod_len = (report_pool.len() as u32) - eod_start;
        skel_reports[new_s] = StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        };
    }

    let mut flat_exit_union = Vec::with_capacity(active_exit_rows.len() * raw_total);
    for row in &exit_union_rows {
        for &old_s in new_to_old.iter().take(raw_total) {
            let merged_old = row[old_s] as usize;
            flat_exit_union.push(old_to_new[merged_old]);
        }
    }

    // Stream state layout: [q: u16, active_mask: u8, pad: 5B] (8 bytes) + aligned counter registers.
    let mut state_cursor = 8u16;
    let mut counter_specs = Vec::with_capacity(num_counters);
    let mut chain_accept_mask = 0u8;
    let mut chain_eod_mask = 0u8;

    for (k, ch) in chains.iter().enumerate() {
        state_cursor = state_cursor.next_multiple_of(8);
        let state_byte_off = state_cursor;
        let reg_bytes: u16 = match ch.reg_kind {
            CSA_REG_MASK64 => 8,
            CSA_REG_MASK256 => 32,
            CSA_REG_INTERVAL => 40,
            _ => unreachable!(),
        };
        state_cursor += reg_bytes;

        let (keep_mask64, exit_mask64) = if ch.reg_kind == CSA_REG_MASK64 {
            let keep = if ch.max_count == 64 {
                !0u64
            } else {
                (1u64 << ch.max_count) - 1
            };
            let below_min = if ch.min_count <= 1 {
                0u64
            } else {
                (1u64 << (ch.min_count - 1)) - 1
            };
            (keep, keep & !below_min)
        } else {
            (0, 0)
        };

        let acc_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&ch.tail_accepts);
        let acc_len = (report_pool.len() as u32) - acc_start;
        if acc_len > 0 {
            chain_accept_mask |= 1u8 << k;
        }

        let eod_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&ch.tail_eods);
        let eod_len = (report_pool.len() as u32) - eod_start;
        if eod_len > 0 {
            chain_eod_mask |= 1u8 << k;
        }

        counter_specs.push(CsaCounterSpec {
            reach: ch.reach,
            keep_mask64,
            exit_mask64,
            min_count: ch.min_count,
            max_count: ch.max_count,
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
            state_byte_off,
            reg_kind: ch.reg_kind,
            has_all_reach: u8::from(ch.reach.count() == 256),
            pad: [0; 5],
        });
    }
    let total_state_bytes = state_cursor.next_multiple_of(8);

    let mut reset_reach = CharReach::empty();
    let unanch_new = old_to_new[unanchored_start];
    let anch_new = old_to_new[anchored_start];
    if unanch_new != 0
        && raw_dfa.accepts[unanchored_start].is_empty()
        && raw_v0_masks[unanchored_start] == 0
    {
        for b in 0..=255u8 {
            let cls = raw_dfa.classes.classify(b);
            let clears_all_chains = chains.iter().all(|c| !c.reach.contains(b));
            if !clears_all_chains {
                continue;
            }
            let resets_all = (1..raw_total).all(|ns| {
                let dst = skel_trans[ns * stride + cls];
                dst == unanch_new || dst == 0
            });
            if resets_all {
                reset_reach.set(b);
            }
        }
    }

    let trans_off = builder.push_slice(&skel_trans);
    let accels_off = builder.push_slice(&ordered_accels);
    let sr_off = builder.push_slice(&skel_reports);
    let v0_off = builder.push_slice(&v0_masks);
    let erow_off = builder.push_slice(&exit_row_idx);
    let eunion_off = builder.push_slice(&flat_exit_union);
    let cspecs_off = builder.push_slice(&counter_specs);
    let pool_off = builder.push_slice(&report_pool);

    let off = builder.push_pod(&CsaHeader {
        reset_reach,
        skel_transitions: trans_off,
        skel_accels: accels_off,
        skel_reports: sr_off,
        v0_masks: v0_off,
        exit_row_idx: erow_off,
        exit_union_table: eunion_off,
        counters: cspecs_off,
        report_pool: pool_off,
        hyperflex_off,
        classes: raw_dfa.classes,
        state_count: raw_total as u16,
        anchored_start: anch_new,
        unanchored_start: unanch_new,
        accel_min_id,
        accept_min_id,
        total_state_bytes,
        num_counters: num_counters as u8,
        stride_shift: raw_dfa.classes.stride_shift(),
        chain_accept_mask,
        chain_eod_mask,
        pad: [0; 8],
    });

    Some((off, total_state_bytes as u32))
}

#[inline(always)]
fn reg_can_exit(state_buf: &[u8], spec: &CsaCounterSpec) -> bool {
    let off = spec.state_byte_off as usize;
    match spec.reg_kind {
        CSA_REG_MASK64 => {
            let bits = u64::from_ne_bytes(state_buf[off..off + 8].try_into().unwrap());
            (bits & spec.exit_mask64) != 0
        }
        CSA_REG_INTERVAL => {
            let reg: &CountingSetReg = bytemuck::from_bytes(&state_buf[off..off + 40]);
            reg.can_exit(spec.min_count)
        }
        CSA_REG_MASK256 => {
            let words: &[u64; 4] = bytemuck::from_bytes(&state_buf[off..off + 32]);
            let min_idx = (spec.min_count - 1) as usize;
            let max_idx = (spec.max_count - 1) as usize;
            for (wi, &w) in words.iter().enumerate() {
                let lo = wi * 64;
                let hi = lo + 63;
                if hi < min_idx || lo > max_idx || w == 0 {
                    continue;
                }
                let m_lo = if min_idx > lo {
                    !((1u64 << (min_idx - lo)) - 1)
                } else {
                    !0u64
                };
                let m_hi = if max_idx < hi {
                    if max_idx - lo == 63 {
                        !0u64
                    } else {
                        (1u64 << (max_idx - lo + 1)) - 1
                    }
                } else {
                    !0u64
                };
                if (w & m_lo & m_hi) != 0 {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Step counter `spec` in `state_buf`, returning `true` iff counter remains non-empty.
#[inline(always)]
fn reg_step(state_buf: &mut [u8], spec: &CsaCounterSpec, in_reach: bool, enter_one: bool) -> bool {
    let off = spec.state_byte_off as usize;
    match spec.reg_kind {
        CSA_REG_MASK64 => {
            let prev = u64::from_ne_bytes(state_buf[off..off + 8].try_into().unwrap());
            let next = (if in_reach {
                (prev << 1) & spec.keep_mask64
            } else {
                0
            }) | u64::from(enter_one);
            state_buf[off..off + 8].copy_from_slice(&next.to_ne_bytes());
            next != 0
        }
        CSA_REG_INTERVAL => {
            let reg: &mut CountingSetReg = bytemuck::from_bytes_mut(&mut state_buf[off..off + 40]);
            reg.step(in_reach, enter_one, spec.min_count, spec.max_count);
            reg.len > 0
        }
        CSA_REG_MASK256 => {
            let words: &mut [u64; 4] = bytemuck::from_bytes_mut(&mut state_buf[off..off + 32]);
            if !in_reach {
                *words = [u64::from(enter_one), 0, 0, 0];
                return enter_one;
            }
            let c0 = words[0] >> 63;
            let c1 = words[1] >> 63;
            let c2 = words[2] >> 63;
            words[3] = (words[3] << 1) | c2;
            words[2] = (words[2] << 1) | c1;
            words[1] = (words[1] << 1) | c0;
            words[0] = (words[0] << 1) | u64::from(enter_one);
            let top_w = ((spec.max_count - 1) >> 6) as usize;
            let top_bits = spec.max_count & 63;
            if top_bits != 0 {
                words[top_w] &= (1u64 << top_bits) - 1;
            }
            for slot in words.iter_mut().skip(top_w + 1) {
                *slot = 0;
            }
            (words[0] | words[1] | words[2] | words[3]) != 0
        }
        _ => false,
    }
}

#[inline]
pub fn init_csa_state(hdr: &CsaHeader, anchored_at_zero: bool, state_buf: &mut [u8]) {
    let total_b = hdr.total_state_bytes as usize;
    state_buf[..total_b].fill(0);
    let q = if anchored_at_zero {
        hdr.anchored_start
    } else {
        hdr.unanchored_start
    };
    state_buf[..2].copy_from_slice(&q.to_ne_bytes());
}

pub fn exec_csa_slice<F>(
    slab: &AlignedSlab,
    hdr: &CsaHeader,
    anchored_at_zero: bool,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    let mut local_words = [0u64; 44]; // up to 352 bytes stack-resident (`8 + 8 * 40 = 328B`)
    let state_buf: &mut [u8] = bytemuck::cast_slice_mut(&mut local_words);
    init_csa_state(hdr, anchored_at_zero, state_buf);
    exec_csa(slab, hdr, state_buf, buf, is_eod, level, on_report)
}

pub fn exec_csa<F>(
    slab: &AlignedSlab,
    hdr: &CsaHeader,
    state_buf: &mut [u8],
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    let mut q = u16::from_ne_bytes(state_buf[..2].try_into().unwrap());
    let mut active_mask = state_buf[2];
    if q == 0 && active_mask == 0 {
        return true;
    }

    let skel_trans = slab.get_slice(hdr.skel_transitions).unwrap();
    let skel_accels = slab.get_slice(hdr.skel_accels).unwrap();
    let skel_reports = slab.get_slice(hdr.skel_reports).unwrap();
    let v0_masks = slab.get_slice(hdr.v0_masks).unwrap();
    let exit_row_idx = slab.get_slice(hdr.exit_row_idx).unwrap();
    let exit_union = slab.get_slice(hdr.exit_union_table).unwrap();
    let counters = slab.get_slice(hdr.counters).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();
    let hf_hdr = if hdr.hyperflex_off.is_null() {
        None
    } else {
        Some(slab.get_pod(hdr.hyperflex_off).unwrap())
    };

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let accel_min = hdr.accel_min_id;
    let accept_min = hdr.accept_min_id;
    let state_count = hdr.state_count as usize;
    let chain_acc_mask = hdr.chain_accept_mask;
    let ec_map = &hdr.classes.classes;

    while pos < len {
        // Fast path when ALL counters are idle (`active_mask == 0`):
        if active_mask == 0 {
            if q == 0 {
                state_buf[..2].copy_from_slice(&0u16.to_ne_bytes());
                state_buf[2] = 0;
                return true;
            }
            if let Some(hh) = hf_hdr {
                if q < hh.hot_limit {
                    let (nq, npos, nmin) = advance_hyperflex_hot_only(
                        slab,
                        hh,
                        q,
                        buf,
                        pos,
                        min_accel_offset,
                        level,
                    );
                    q = nq;
                    pos = npos;
                    min_accel_offset = nmin;
                    if q == 0 {
                        state_buf[..2].copy_from_slice(&0u16.to_ne_bytes());
                        state_buf[2] = 0;
                        return true;
                    }
                    if pos >= len {
                        break;
                    }
                }
            } else if q >= accel_min
                && q < accept_min
                && pos >= min_accel_offset
                && pos + 16 <= len
            {
                let a_idx = (q - accel_min) as usize;
                let new_pos = skel_accels[a_idx].accelerate(buf, pos, level);
                min_accel_offset = if new_pos < pos + 4 {
                    new_pos + 32
                } else {
                    new_pos + 4
                };
                pos = new_pos;
                if pos >= len {
                    break;
                }
            }
        }

        let b = unsafe { *buf.get_unchecked(pos) };
        let cls = unsafe { *ec_map.get_unchecked(b as usize) } as usize;

        // Step A: evaluate pre-byte pulses from active counters.
        let mut pulse_mask = 0u8;
        if active_mask != 0 {
            let mut m = active_mask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                if reg_can_exit(state_buf, &counters[k]) {
                    pulse_mask |= 1u8 << k;
                }
                m &= m - 1;
            }
        }

        // Step B: advance skeleton state and apply sparse post-transition exit unions.
        let mut q_next = unsafe { *skel_trans.get_unchecked(((q as usize) << shift) + cls) };
        if pulse_mask != 0 {
            let mut pm = pulse_mask;
            while pm != 0 {
                let k = pm.trailing_zeros() as usize;
                let row = exit_row_idx[(k << shift) + cls];
                if row != u16::MAX {
                    q_next = exit_union[(row as usize) * state_count + (q_next as usize)];
                }
                pm &= pm - 1;
            }
        }
        q = q_next;

        // Step C: advance active counters and seed `v0` triggers.
        let trig_mask = unsafe { *v0_masks.get_unchecked(q as usize) };
        let work_mask = active_mask | trig_mask;
        if work_mask != 0 {
            let mut new_active = 0u8;
            let mut wm = work_mask;
            while wm != 0 {
                let k = wm.trailing_zeros() as usize;
                let bit = 1u8 << k;
                let spec = &counters[k];
                let in_reach = if (active_mask & bit) != 0 {
                    spec.has_all_reach != 0 || spec.reach.contains(b)
                } else {
                    false
                };
                let enter_one = (trig_mask & bit) != 0;
                if reg_step(state_buf, spec, in_reach, enter_one) {
                    new_active |= bit;
                }
                wm &= wm - 1;
            }
            active_mask = new_active;
        }

        pos += 1;

        // Step D: fire deduplicated accept reports at `pos`.
        let skel_acc = q >= accept_min;
        let cand_chain_acc = active_mask & chain_acc_mask;
        if skel_acc || cand_chain_acc != 0 {
            let mut fired: SmallVec<[ReportId; 4]> = SmallVec::new();
            if skel_acc {
                let sr = skel_reports[q as usize];
                let s = sr.accept_start as usize;
                for &rep in &pool[s..s + sr.accept_len as usize] {
                    fired.push(rep);
                    if !on_report(rep, pos) {
                        state_buf[..2].copy_from_slice(&q.to_ne_bytes());
                        state_buf[2] = active_mask;
                        return false;
                    }
                }
            }
            let mut cm = cand_chain_acc;
            while cm != 0 {
                let k = cm.trailing_zeros() as usize;
                let spec = &counters[k];
                if reg_can_exit(state_buf, spec) {
                    let s = spec.accept_start as usize;
                    for &rep in &pool[s..s + spec.accept_len as usize] {
                        if !fired.contains(&rep) {
                            fired.push(rep);
                            if !on_report(rep, pos) {
                                state_buf[..2].copy_from_slice(&q.to_ne_bytes());
                                state_buf[2] = active_mask;
                                return false;
                            }
                        }
                    }
                }
                cm &= cm - 1;
            }
        }
    }

    state_buf[..2].copy_from_slice(&q.to_ne_bytes());
    state_buf[2] = active_mask;

    if is_eod {
        let mut fired_eod: SmallVec<[ReportId; 4]> = SmallVec::new();
        if q != 0 {
            let sr = skel_reports[q as usize];
            if sr.eod_len > 0 {
                let s = sr.eod_start as usize;
                for &rep in &pool[s..s + sr.eod_len as usize] {
                    fired_eod.push(rep);
                    if !on_report(rep, len) {
                        return false;
                    }
                }
            }
        }
        let mut em = active_mask & hdr.chain_eod_mask;
        while em != 0 {
            let k = em.trailing_zeros() as usize;
            let spec = &counters[k];
            if reg_can_exit(state_buf, spec) {
                let s = spec.eod_start as usize;
                for &rep in &pool[s..s + spec.eod_len as usize] {
                    if !fired_eod.contains(&rep) {
                        fired_eod.push(rep);
                        if !on_report(rep, len) {
                            return false;
                        }
                    }
                }
            }
            em &= em - 1;
        }
    }

    true
}

pub fn check_csa_accepts_at_end(
    slab: &AlignedSlab,
    hdr: &CsaHeader,
    window: &[u8],
    anchored_at_zero: bool,
    level: SimdLevel,
) -> bool {
    if window.is_empty() {
        return false;
    }
    let len = window.len();
    let mut start_pos = 0usize;
    let mut start_anch = anchored_at_zero;
    if !hdr.reset_reach.is_empty() && len > 8 {
        let scan_back = (len - 1).min(4096);
        for idx in (len - 1 - scan_back..len - 1).rev() {
            if hdr.reset_reach.contains(window[idx]) {
                start_pos = idx + 1;
                start_anch = false;
                break;
            }
        }
    }
    let sub = &window[start_pos..];
    let target_end = sub.len();
    let mut matched_at_end = false;
    let _ = exec_csa_slice(slab, hdr, start_anch, sub, true, level, &mut |_rep, pos| {
        if pos == target_end {
            matched_at_end = true;
            return false;
        }
        true
    });
    matched_at_end
}

#[cfg(test)]
mod tests {
    use super::CountingSetReg;
    use crate::{
        Arch, AutomatonBackend, Compiler, Pattern, PatternFlags, Platform, ScanControl, SimdLevel,
        SomHorizon, host_platform,
    };
    use std::collections::BTreeSet;

    #[test]
    fn counting_set_reg_matches_btreeset_oracle() {
        let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || -> u64 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };

        for &(min_c, max_c) in &[(1u32, 100u32), (10, 200), (50, 200), (80, 150), (2000, 5000)] {
            assert!(3 * (max_c as u64) + 8 >= 4 * (min_c as u64));
            let mut reg = CountingSetReg {
                clock: 0,
                head: 0,
                len: 0,
                pad: 0,
                spans: [[0, 0]; 4],
            };
            let mut exact: BTreeSet<u32> = BTreeSet::new();

            for step_i in 0..5000 {
                let r = next_u64();
                let in_reach = (r & 0xFF) < 235; // high probability of staying in reach
                let enter_one = ((r >> 8) & 0xFF) < 40;

                reg.step(in_reach, enter_one, min_c, max_c);

                if !in_reach {
                    exact.clear();
                    if enter_one {
                        exact.insert(1);
                    }
                } else {
                    let mut next_set = BTreeSet::new();
                    for &age in &exact {
                        if age < max_c {
                            next_set.insert(age + 1);
                        }
                    }
                    if enter_one {
                        next_set.insert(1);
                    }
                    exact = next_set;
                }

                let exp_exit = exact.range(min_c..=max_c).next().is_some();
                let act_exit = reg.can_exit(min_c);
                assert_eq!(
                    act_exit, exp_exit,
                    "mismatch at ({min_c}, {max_c}) step {step_i}: reg={reg:?}, exact={exact:?}"
                );
            }
        }
    }

    #[test]
    fn csa_matches_legacy_and_supports_gt4096_repeats_across_modes() {
        let host = host_platform();
        let mut platforms = vec![Platform {
            arch: host.arch,
            simd_level: SimdLevel::Scalar,
        }];
        if host.arch == Arch::X86_64 {
            for lvl in [SimdLevel::Sse42, SimdLevel::Avx2, SimdLevel::Avx512Vbmi] {
                let p = Platform {
                    arch: Arch::X86_64,
                    simd_level: lvl,
                };
                if p.is_supported_on(host) {
                    platforms.push(p);
                }
            }
        }

        let patterns = vec![
            Pattern::regex(
                1,
                r"(?i)\bgroup\b.*?\bby\b.{1,100}?\bhav",
                PatternFlags::empty(),
            ),
            Pattern::regex(
                2,
                r"(?i)\r\n.*?\b(?:EHLO [\-\.a-z]{1,255}|EXPN .{1,64}|HELO [\-\.a-z]{1,255})",
                PatternFlags::empty(),
            ),
            Pattern::regex(
                3,
                r"`(?:[\s\(\)\+\-0-9<=@-Z_a-\{\}]{2,29}|abcd)`",
                PatternFlags::empty(),
            ),
            Pattern::regex(4, r"[a-z]_[0-9]{120,125}_[a-z]", PatternFlags::empty()),
            Pattern::regex(5, r"ab.{10,45}cd.{15,60}ef", PatternFlags::DOTALL),
        ];

        let mut big_payload = Vec::new();
        big_payload.extend_from_slice(b"SELECT * FROM t GROUP BY a, b, c HAV");
        big_payload.extend_from_slice(b" group by x by y by z by w hav ");
        big_payload.extend_from_slice(b"\r\n250-test EHLO mail.example.org\r\nEXPN root\r\n");
        big_payload.extend_from_slice(b"test `hello_world_12345` and `x` and `abcd` ");
        big_payload.push(b'k');
        big_payload.push(b'_');
        big_payload.extend(core::iter::repeat_n(b'7', 123));
        big_payload.extend_from_slice(b"_m zz ab");
        big_payload.extend(core::iter::repeat_n(b'x', 20));
        big_payload.extend_from_slice(b"cd");
        big_payload.extend(core::iter::repeat_n(b'y', 30));
        big_payload.extend_from_slice(b"ef!");

        for &plat in &platforms {
            let db_leg = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Legacy)
                .compile_block(&patterns)
                .unwrap();
            let db_auto = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Auto)
                .compile_block(&patterns)
                .unwrap();

            let run_blk = |db: &crate::Database<crate::Block>| {
                let mut sc = db.alloc_scratch();
                let mut hits = Vec::new();
                db.scan(&big_payload, &mut sc, |ev| {
                    hits.push(ev);
                    ScanControl::Continue
                })
                .unwrap();
                hits.sort_by_key(|e| (e.to, e.id.0));
                hits
            };
            let ref_hits = run_blk(&db_leg);
            assert!(!ref_hits.is_empty());
            assert_eq!(run_blk(&db_auto), ref_hits, "block mismatch on {plat:?}");

            // Streaming + mid-stream RLE compress/expand test!
            let st_leg = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Legacy)
                .compile_streaming(&patterns, SomHorizon::Large)
                .unwrap();
            let st_auto = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Auto)
                .compile_streaming(&patterns, SomHorizon::Large)
                .unwrap();

            for csz in [1usize, 5, 13, 64] {
                let mut sc_l = st_leg.alloc_scratch();
                let mut s_l = st_leg.open_stream();
                let mut hits_l = Vec::new();

                let mut sc_a = st_auto.alloc_scratch();
                let mut s_a = st_auto.open_stream();
                let mut hits_a = Vec::new();

                let mut pos = 0usize;
                let mut step = 0usize;
                while pos < big_payload.len() {
                    let end = (pos + csz).min(big_payload.len());
                    st_leg
                        .scan_stream(&mut s_l, &big_payload[pos..end], &mut sc_l, |ev| {
                            hits_l.push(ev);
                            ScanControl::Continue
                        })
                        .unwrap();
                    st_auto
                        .scan_stream(&mut s_a, &big_payload[pos..end], &mut sc_a, |ev| {
                            hits_a.push(ev);
                            ScanControl::Continue
                        })
                        .unwrap();
                    if step % 3 == 1 {
                        let comp = s_a.compress();
                        s_a = st_auto.expand_stream(&comp).unwrap();
                    }
                    pos = end;
                    step += 1;
                }
                st_leg
                    .close_stream(&mut s_l, &mut sc_l, |ev| {
                        hits_l.push(ev);
                        ScanControl::Continue
                    })
                    .unwrap();
                st_auto
                    .close_stream(&mut s_a, &mut sc_a, |ev| {
                        hits_a.push(ev);
                        ScanControl::Continue
                    })
                    .unwrap();
                hits_l.sort_by_key(|e| (e.to, e.id.0));
                hits_a.sort_by_key(|e| (e.to, e.id.0));
                assert_eq!(hits_a, hits_l, "stream mismatch on {plat:?} csz={csz}");
            }
        }

        // Test >4096 bounded repeat compilation (`{5000, 10000}` without literal triggers!).
        let gt_pats = vec![
            Pattern::regex(10, r"^<[0-9]{5000,6000}>$", PatternFlags::empty()),
            Pattern::regex(11, r"[a-z]:[0-9]{4500,9000}:[a-z]", PatternFlags::empty()),
        ];
        let db_gt = Compiler::new().compile_block(&gt_pats).unwrap();
        let mut sc_gt = db_gt.alloc_scratch();
        let mut buf1 = Vec::with_capacity(5502);
        buf1.push(b'<');
        buf1.extend(core::iter::repeat_n(b'9', 5500));
        buf1.push(b'>');
        let mut gt_hits = Vec::new();
        db_gt
            .scan(&buf1, &mut sc_gt, |ev| {
                gt_hits.push((ev.id.0, ev.to));
                ScanControl::Continue
            })
            .unwrap();
        assert_eq!(gt_hits, vec![(10, 5502)]);

        let mut buf2 = b"zzz q:".to_vec();
        buf2.extend(core::iter::repeat_n(b'4', 5000));
        buf2.extend_from_slice(b":w trailing");
        gt_hits.clear();
        db_gt
            .scan(&buf2, &mut sc_gt, |ev| {
                gt_hits.push((ev.id.0, ev.to));
                ScanControl::Continue
            })
            .unwrap();
        assert_eq!(gt_hits, vec![(11, 5008)]);
    }
}
