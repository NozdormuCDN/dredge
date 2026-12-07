use crate::common::{
    AlignedSlab, ByteClassMap, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel,
    SliceOffset,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::accel::AccelScheme;
use bytemuck::{Pod, Zeroable};
use fixedbitset::FixedBitSet;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StateReportRange {
    pub accept_start: u32,
    pub accept_len: u32,
    pub eod_start: u32,
    pub eod_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct McClellanHeader {
    pub reset_reach: CharReach,
    pub transitions: SliceOffset<u16>,
    pub accels: SliceOffset<AccelScheme>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub classes: ByteClassMap,
    pub state_count: u16,
    pub anchored_start: u16,
    pub unanchored_start: u16,
    pub max_normal_id: u16,
    pub accel_min_id: u16,
    pub accept_min_id: u16,
    pub pad: [u16; 8],
}

pub(crate) struct RawDfa {
    pub classes: ByteClassMap,
    pub transitions: Vec<Vec<usize>>,
    pub accepts: Vec<Vec<ReportId>>,
    pub eods: Vec<Vec<ReportId>>,
    pub accels: Vec<AccelScheme>,
    pub anchored_start: usize,
    pub unanchored_start: usize,
}

pub(crate) fn determinize_ng(ng: &NgGraph, max_states: usize) -> Option<RawDfa> {
    if !ng.chains.is_empty() {
        return None;
    }
    let cap = max_states.min(65534);
    let vcount = ng.vertices.len();
    let reaches: Vec<CharReach> = ng
        .vertices
        .iter()
        .skip(NG_NUM_SPECIALS)
        .map(|v| v.reach)
        .collect();
    let classes = ByteClassMap::from_reaches(&reaches);
    let alpha = classes.alphabet_len();

    let mut rep_byte = vec![0u8; alpha];
    let mut seen_cls = vec![false; alpha];
    for b in 0..=255u8 {
        let c = classes.classify(b);
        if !seen_cls[c] {
            seen_cls[c] = true;
            rep_byte[c] = b;
        }
    }

    let mut state_map: FxHashMap<FixedBitSet, usize> = FxHashMap::default();
    let mut queue: VecDeque<FixedBitSet> = VecDeque::new();
    let mut state_sets: Vec<FixedBitSet> = Vec::new();
    let mut transitions: Vec<Vec<usize>> = Vec::new();

    let empty_set = FixedBitSet::with_capacity(vcount);
    state_map.insert(empty_set.clone(), 0);
    state_sets.push(empty_set);
    transitions.push(vec![0; alpha]);

    let mut unanch = FixedBitSet::with_capacity(vcount);
    unanch.insert(NG_START_DS);
    let mut anch = unanch.clone();
    anch.insert(NG_START);

    let get_or_insert = |set: FixedBitSet,
                         map: &mut FxHashMap<FixedBitSet, usize>,
                         sets: &mut Vec<FixedBitSet>,
                         q: &mut VecDeque<FixedBitSet>|
     -> Option<usize> {
        if let Some(&id) = map.get(&set) {
            return Some(id);
        }
        if sets.len() >= cap {
            return None;
        }
        let id = sets.len();
        map.insert(set.clone(), id);
        sets.push(set.clone());
        q.push_back(set);
        Some(id)
    };

    let unanchored_start = get_or_insert(unanch, &mut state_map, &mut state_sets, &mut queue)?;
    let anchored_start = get_or_insert(anch, &mut state_map, &mut state_sets, &mut queue)?;

    while let Some(cur_set) = queue.pop_front() {
        let cur_id = state_map[&cur_set];
        while transitions.len() <= cur_id {
            transitions.push(vec![0; alpha]);
        }

        for cls in 0..alpha {
            let b = rep_byte[cls];
            let mut next_set = FixedBitSet::with_capacity(vcount);
            for u in cur_set.ones() {
                for &v in &ng.vertices[u].succs {
                    if v == NG_START_DS || ng.vertices[v].reach.contains(b) {
                        next_set.insert(v);
                    }
                }
            }
            let next_id = get_or_insert(next_set, &mut state_map, &mut state_sets, &mut queue)?;
            transitions[cur_id][cls] = next_id;
        }
    }

    let total = state_sets.len();
    let mut accepts = vec![Vec::new(); total];
    let mut eods = vec![Vec::new(); total];
    let mut accels = vec![AccelScheme::none(); total];

    for (sid, set) in state_sets.iter().enumerate() {
        let mut acc = Vec::new();
        let mut eod = Vec::new();
        for u in set.ones() {
            acc.extend_from_slice(&ng.vertices[u].accept_reports);
            eod.extend_from_slice(&ng.vertices[u].eod_reports);
        }
        acc.sort_unstable();
        acc.dedup();
        eod.sort_unstable();
        eod.dedup();
        accepts[sid] = acc;
        eods[sid] = eod;

        if sid != 0 && accepts[sid].is_empty() {
            let mut exit_reach = CharReach::empty();
            for b in 0..=255u8 {
                let c = classes.classify(b);
                if transitions[sid][c] != sid {
                    exit_reach.set(b);
                }
            }
            accels[sid] = AccelScheme::from_exit_reach(&exit_reach);
        }
    }

    Some(RawDfa {
        classes,
        transitions,
        accepts,
        eods,
        accels,
        anchored_start,
        unanchored_start,
    })
}

pub(crate) fn determinize_ng_minimized(ng: &NgGraph, max_states: usize) -> Option<RawDfa> {
    determinize_ng(ng, max_states).map(minimize_raw_dfa)
}

pub(crate) fn minimize_raw_dfa(raw: RawDfa) -> RawDfa {
    let total = raw.transitions.len();
    if total <= 1 {
        return raw;
    }
    let alpha = raw.classes.alphabet_len();

    // 1. Forward reachability from {anchored_start, unanchored_start}.
    let mut reachable = vec![false; total];
    let mut q = VecDeque::new();
    reachable[0] = true;
    for &st in &[raw.unanchored_start, raw.anchored_start] {
        if st < total && !reachable[st] {
            reachable[st] = true;
            q.push_back(st);
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &raw.transitions[u][..alpha] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }

    // 2. Backward productivity from reachable accepting / EOD states.
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); total];
    for u in 1..total {
        if !reachable[u] {
            continue;
        }
        for &v in &raw.transitions[u][..alpha] {
            if v != 0 && reachable[v] {
                rev_adj[v].push(u);
            }
        }
    }
    let mut productive = vec![false; total];
    for s in 1..total {
        if reachable[s] && (!raw.accepts[s].is_empty() || !raw.eods[s].is_empty()) {
            productive[s] = true;
            q.push_back(s);
        }
    }
    while let Some(v) = q.pop_front() {
        for &u in &rev_adj[v] {
            if !productive[u] {
                productive[u] = true;
                q.push_back(u);
            }
        }
    }

    // Compact live states: 0 is dead, 1..n_live are reachable & productive.
    let mut old_to_live = vec![0usize; total];
    let mut live_to_old = vec![0usize];
    for s in 1..total {
        if reachable[s] && productive[s] {
            old_to_live[s] = live_to_old.len();
            live_to_old.push(s);
        }
    }
    let n = live_to_old.len();
    if n <= 1 {
        let classes = compress_byte_classes(&raw.classes, &[vec![0usize; alpha]]);
        let new_alpha = classes.alphabet_len();
        return RawDfa {
            classes,
            transitions: vec![vec![0; new_alpha]],
            accepts: vec![Vec::new()],
            eods: vec![Vec::new()],
            accels: vec![AccelScheme::none()],
            anchored_start: 0,
            unanchored_start: 0,
        };
    }

    let mut live_trans = vec![vec![0usize; alpha]; n];
    for (ls, &os) in live_to_old.iter().enumerate().skip(1) {
        for c in 0..alpha {
            live_trans[ls][c] = old_to_live[raw.transitions[os][c]];
        }
    }

    // 3. Hopcroft partition refinement on 0..n (partition 0 = {0}).
    // Build CSR inverse transitions inv_edges[c][target] -> list of source states.
    let mut inv_counts = vec![0u32; alpha * n];
    for row in &live_trans {
        for (c, &v) in row.iter().enumerate() {
            inv_counts[c * n + v] += 1;
        }
    }
    let mut inv_offsets = vec![0u32; alpha * n + 1];
    for i in 0..(alpha * n) {
        inv_offsets[i + 1] = inv_offsets[i] + inv_counts[i];
    }
    let mut inv_data = vec![0u32; inv_offsets[alpha * n] as usize];
    inv_counts.copy_from_slice(&inv_offsets[..alpha * n]);
    for (u, row) in live_trans.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let pos = inv_counts[c * n + v] as usize;
            inv_data[pos] = u as u32;
            inv_counts[c * n + v] += 1;
        }
    }

    let mut elems: Vec<usize> = (0..n).collect();
    let mut elem_pos: Vec<usize> = (0..n).collect();
    let mut state_block = vec![0usize; n];
    let mut block_start = vec![0usize];
    let mut block_end = vec![1usize];

    // Group 1..n by (accepts, eods) signature.
    let mut sig_map: FxHashMap<(&[ReportId], &[ReportId]), Vec<usize>> = FxHashMap::default();
    let mut sig_order: Vec<(&[ReportId], &[ReportId])> = Vec::new();
    for (ls, &os) in live_to_old.iter().enumerate().take(n).skip(1) {
        let key = (raw.accepts[os].as_slice(), raw.eods[os].as_slice());
        if let Some(list) = sig_map.get_mut(&key) {
            list.push(ls);
        } else {
            sig_order.push(key);
            sig_map.insert(key, vec![ls]);
        }
    }

    let mut cursor = 1usize;
    for key in sig_order {
        let list = &sig_map[&key];
        let b_id = block_start.len();
        block_start.push(cursor);
        for &ls in list {
            elems[cursor] = ls;
            elem_pos[ls] = cursor;
            state_block[ls] = b_id;
            cursor += 1;
        }
        block_end.push(cursor);
    }

    let mut in_worklist = vec![true; block_start.len()];
    let mut worklist: VecDeque<usize> = (0..block_start.len()).collect();
    let mut touched_blocks: Vec<usize> = Vec::new();
    let mut block_hit_count = vec![0usize; n + 1];
    let mut involved_states: Vec<usize> = Vec::new();

    while let Some(splitter) = worklist.pop_front() {
        in_worklist[splitter] = false;
        let sp_s = block_start[splitter];
        let sp_e = block_end[splitter];
        let splitter_snapshot: Vec<usize> = elems[sp_s..sp_e].to_vec();

        for c in 0..alpha {
            involved_states.clear();
            for &target in &splitter_snapshot {
                let off0 = inv_offsets[c * n + target] as usize;
                let off1 = inv_offsets[c * n + target + 1] as usize;
                for &src_u32 in &inv_data[off0..off1] {
                    let src = src_u32 as usize;
                    let b = state_block[src];
                    if block_end[b] - block_start[b] <= 1 {
                        continue;
                    }
                    if block_hit_count[b] == 0 {
                        touched_blocks.push(b);
                    }
                    block_hit_count[b] += 1;
                    involved_states.push(src);
                }
            }
            if touched_blocks.is_empty() {
                continue;
            }

            // Move hit elements of each split block to the end of their block.
            for &src in &involved_states {
                let b = state_block[src];
                let len_b = block_end[b] - block_start[b];
                if block_hit_count[b] == len_b {
                    continue;
                }
                // Swap `src` into `block_end[b] - 1` using a moving boundary? We can use a per-block cursor!
                let _ = src;
            }

            // Clean per-block split using block_cursor initialized lazily.
            // Reset hit counts and split blocks where 0 < hit_count < len_b.
            // To do O(|involved|) swaps without extra full arrays:
            for &b in &touched_blocks {
                let len_b = block_end[b] - block_start[b];
                if block_hit_count[b] == len_b {
                    block_hit_count[b] = 0;
                }
            }
            for &src in &involved_states {
                let b = state_block[src];
                let hits_rem = block_hit_count[b];
                if hits_rem == 0 {
                    continue;
                }
                // `block_end[b] - hits_rem` not yet used: swap `src` with `block_start[b]`-side?
                // Even simpler: swap `src` into `block_end[b] - 1` and decrement `block_end[b]` temporarily!
                let swap_idx = block_end[b] - 1;
                let cur_idx = elem_pos[src];
                let other = elems[swap_idx];
                elems.swap(cur_idx, swap_idx);
                elem_pos[src] = swap_idx;
                elem_pos[other] = cur_idx;
                block_end[b] -= 1;
            }

            for &b in &touched_blocks {
                let hits = block_hit_count[b];
                if hits == 0 {
                    continue;
                }
                block_hit_count[b] = 0;
                // Currently `block_start[b] .. block_end[b]` has non-hit elements,
                // and `block_end[b] .. block_end[b] + hits` has the hit elements!
                let split_mid = block_end[b];
                let orig_end = split_mid + hits;
                let new_b = block_start.len();
                block_start.push(split_mid);
                block_end.push(orig_end);
                in_worklist.push(false);
                for &el in &elems[split_mid..orig_end] {
                    state_block[el] = new_b;
                }

                let left_len = split_mid - block_start[b];
                let right_len = hits;
                if in_worklist[b] {
                    in_worklist[new_b] = true;
                    worklist.push_back(new_b);
                } else if left_len <= right_len {
                    in_worklist[b] = true;
                    worklist.push_back(b);
                } else {
                    in_worklist[new_b] = true;
                    worklist.push_back(new_b);
                }
            }
            touched_blocks.clear();
        }
    }

    // Order blocks canonically: block of state 0 is 0; BFS order from starts for locality.
    let num_blocks = block_start.len();
    let mut block_to_min = vec![usize::MAX; num_blocks];
    let mut min_rep_live = Vec::with_capacity(num_blocks);
    block_to_min[state_block[0]] = 0;
    min_rep_live.push(0usize);

    let u_start_live = old_to_live[raw.unanchored_start];
    let a_start_live = old_to_live[raw.anchored_start];
    let mut bfs_blocks = VecDeque::new();
    for &st in &[u_start_live, a_start_live] {
        let b = state_block[st];
        if block_to_min[b] == usize::MAX {
            block_to_min[b] = min_rep_live.len();
            min_rep_live.push(elems[block_start[b]]);
            bfs_blocks.push_back(b);
        }
    }
    while let Some(b) = bfs_blocks.pop_front() {
        let rep = elems[block_start[b]];
        for c in 0..alpha {
            let nb = state_block[live_trans[rep][c]];
            if block_to_min[nb] == usize::MAX {
                block_to_min[nb] = min_rep_live.len();
                min_rep_live.push(elems[block_start[nb]]);
                bfs_blocks.push_back(nb);
            }
        }
    }
    for b in 0..num_blocks {
        if block_to_min[b] == usize::MAX {
            block_to_min[b] = min_rep_live.len();
            min_rep_live.push(elems[block_start[b]]);
        }
    }

    let min_n = min_rep_live.len();
    let mut min_trans_old_alpha = vec![vec![0usize; alpha]; min_n];
    for (ms, &rep_ls) in min_rep_live.iter().enumerate() {
        for c in 0..alpha {
            min_trans_old_alpha[ms][c] = block_to_min[state_block[live_trans[rep_ls][c]]];
        }
    }

    // 4. Re-compress equivalence classes by deduplicating identical columns across `0..min_n`.
    let new_classes = compress_byte_classes(&raw.classes, &min_trans_old_alpha);
    let new_alpha = new_classes.alphabet_len();
    let mut rep_old_cls = vec![0usize; new_alpha];
    for b in 0..=255u8 {
        let nc = new_classes.classify(b);
        rep_old_cls[nc] = raw.classes.classify(b);
    }

    let mut transitions = vec![vec![0usize; new_alpha]; min_n];
    let mut accepts = Vec::with_capacity(min_n);
    let mut eods = Vec::with_capacity(min_n);
    let mut accels = vec![AccelScheme::none(); min_n];

    for (ms, &rep_ls) in min_rep_live.iter().enumerate() {
        for nc in 0..new_alpha {
            transitions[ms][nc] = min_trans_old_alpha[ms][rep_old_cls[nc]];
        }
        let os = live_to_old[rep_ls];
        accepts.push(raw.accepts[os].clone());
        eods.push(raw.eods[os].clone());
        if ms != 0 && accepts[ms].is_empty() {
            let mut exit_reach = CharReach::empty();
            for b in 0..=255u8 {
                let nc = new_classes.classify(b);
                if transitions[ms][nc] != ms {
                    exit_reach.set(b);
                }
            }
            accels[ms] = AccelScheme::from_exit_reach(&exit_reach);
        }
    }

    RawDfa {
        classes: new_classes,
        transitions,
        accepts,
        eods,
        accels,
        anchored_start: block_to_min[state_block[a_start_live]],
        unanchored_start: block_to_min[state_block[u_start_live]],
    }
}

fn compress_byte_classes(old_map: &ByteClassMap, trans: &[Vec<usize>]) -> ByteClassMap {
    let old_alpha = old_map.alphabet_len();
    let mut col_to_new: FxHashMap<Vec<usize>, u8> = FxHashMap::default();
    let mut old_cls_to_new = vec![0u8; old_alpha];
    let mut next_cls = 0u16;
    for oc in 0..old_alpha {
        let col: Vec<usize> = trans.iter().map(|row| row[oc]).collect();
        let assigned = if let Some(&id) = col_to_new.get(&col) {
            id
        } else {
            let id = next_cls as u8;
            next_cls += 1;
            col_to_new.insert(col, id);
            id
        };
        old_cls_to_new[oc] = assigned;
    }
    let mut classes = [0u8; 256];
    for b in 0..256 {
        classes[b] = old_cls_to_new[old_map.classes[b] as usize];
    }
    let alphabet_len = next_cls.max(1);
    let stride = (alphabet_len as usize).next_power_of_two();
    let stride_shift = stride.trailing_zeros() as u8;
    ByteClassMap {
        classes,
        alphabet_len,
        stride_shift,
        pad: 0,
    }
}

pub fn try_compile_mcclellan(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    max_states: usize,
) -> Option<Offset<McClellanHeader>> {
    let raw = determinize_ng(ng, max_states)?;
    Some(compile_mcclellan_from_raw(builder, &raw))
}

pub(crate) fn compile_mcclellan_from_raw(
    builder: &mut BytecodeBuilder,
    raw: &RawDfa,
) -> Offset<McClellanHeader> {
    let total = raw.transitions.len();
    let mut normal_states = Vec::new();
    let mut accel_only_states = Vec::new();
    let mut accept_states = Vec::new();

    for sid in 1..total {
        if !raw.accepts[sid].is_empty() {
            accept_states.push(sid);
        } else if raw.accels[sid].is_active() {
            accel_only_states.push(sid);
        } else {
            normal_states.push(sid);
        }
    }

    let mut new_to_old = Vec::with_capacity(total);
    new_to_old.push(0usize);
    new_to_old.extend_from_slice(&normal_states);
    let accel_min_idx = new_to_old.len();
    new_to_old.extend_from_slice(&accel_only_states);
    let accept_min_idx = new_to_old.len();
    new_to_old.extend_from_slice(&accept_states);

    let mut old_to_new = vec![0u16; total];
    for (new_idx, &old_idx) in new_to_old.iter().enumerate() {
        old_to_new[old_idx] = new_idx as u16;
    }

    let stride = raw.classes.stride();
    let alpha = raw.classes.alphabet_len();
    let unanch_new = old_to_new[raw.unanchored_start];

    let mut reset_reach = CharReach::empty();
    if unanch_new != 0 && raw.accepts[raw.unanchored_start].is_empty() {
        for b in 0..=255u8 {
            let c = raw.classes.classify(b);
            let resets_all = (1..total).all(|old_s| {
                let dst = old_to_new[raw.transitions[old_s][c]];
                dst == unanch_new || dst == 0
            });
            if resets_all {
                reset_reach.set(b);
            }
        }
    }

    let mut flat_trans = vec![0u16; total * stride];
    let mut ordered_accels = Vec::new();
    let mut state_reports = vec![
        StateReportRange {
            accept_start: 0,
            accept_len: 0,
            eod_start: 0,
            eod_len: 0,
        };
        total
    ];
    let mut report_pool: Vec<ReportId> = Vec::new();

    for (new_idx, &old_idx) in new_to_old.iter().enumerate() {
        let base = new_idx * stride;
        for cls in 0..alpha {
            flat_trans[base + cls] = old_to_new[raw.transitions[old_idx][cls]];
        }
        if new_idx >= accel_min_idx && new_idx < accept_min_idx {
            ordered_accels.push(raw.accels[old_idx]);
        }
        let acc_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw.accepts[old_idx]);
        let acc_len = (report_pool.len() as u32) - acc_start;

        let eod_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw.eods[old_idx]);
        let eod_len = (report_pool.len() as u32) - eod_start;

        state_reports[new_idx] = StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        };
    }

    let trans_off = builder.push_slice(&flat_trans);
    let accels_off = builder.push_slice(&ordered_accels);
    let sr_off = builder.push_slice(&state_reports);
    let pool_off = builder.push_slice(&report_pool);

    builder.push_pod(&McClellanHeader {
        reset_reach,
        transitions: trans_off,
        accels: accels_off,
        state_reports: sr_off,
        report_pool: pool_off,
        classes: raw.classes,
        state_count: total as u16,
        anchored_start: old_to_new[raw.anchored_start],
        unanchored_start: unanch_new,
        max_normal_id: (accel_min_idx - 1) as u16,
        accel_min_id: accel_min_idx as u16,
        accept_min_id: accept_min_idx as u16,
        pad: [0; 8],
    })
}

pub fn exec_mcclellan<F>(
    slab: &AlignedSlab,
    hdr: &McClellanHeader,
    mut state_id: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    let trans = slab.get_slice(hdr.transitions).unwrap();
    let accels = slab.get_slice(hdr.accels).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();
    let shift = hdr.classes.stride_shift();
    let stride = hdr.classes.stride();
    assert!(trans.len() >= (hdr.state_count as usize) * stride);
    let cls_tbl = &hdr.classes.classes;
    let max_normal = hdr.max_normal_id;
    let accept_min = hdr.accept_min_id;
    let accel_min = hdr.accel_min_id;

    let mut pos = 0usize;
    let len = buf.len();

    while pos < len {
        if state_id == 0 {
            return (0, true);
        }

        if state_id <= max_normal {
            while pos + 4 <= len && state_id <= max_normal && state_id != 0 {
                unsafe {
                    let c0 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos) as usize) as usize;
                    state_id = *trans.get_unchecked(((state_id as usize) << shift) + c0);
                    if state_id > max_normal {
                        pos += 1;
                        break;
                    }
                    let c1 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 1) as usize) as usize;
                    state_id = *trans.get_unchecked(((state_id as usize) << shift) + c1);
                    if state_id > max_normal {
                        pos += 2;
                        break;
                    }
                    let c2 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 2) as usize) as usize;
                    state_id = *trans.get_unchecked(((state_id as usize) << shift) + c2);
                    if state_id > max_normal {
                        pos += 3;
                        break;
                    }
                    let c3 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 3) as usize) as usize;
                    state_id = *trans.get_unchecked(((state_id as usize) << shift) + c3);
                    pos += 4;
                }
            }
            if state_id > max_normal {
                if state_id >= accept_min {
                    let sr = sr_table[state_id as usize];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            return (state_id, false);
                        }
                    }
                }
                continue;
            }
            if pos < len && state_id != 0 {
                let c = hdr.classes.classify(buf[pos]);
                state_id = trans[((state_id as usize) << shift) + c];
                pos += 1;
                if state_id >= accept_min {
                    let sr = sr_table[state_id as usize];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            return (state_id, false);
                        }
                    }
                }
            }
            continue;
        }

        if state_id < accept_min {
            let accel_idx = (state_id - accel_min) as usize;
            pos = accels[accel_idx].accelerate(buf, pos, level);
            if pos >= len {
                break;
            }
        }

        let c = hdr.classes.classify(buf[pos]);
        state_id = trans[((state_id as usize) << shift) + c];
        pos += 1;
        if state_id >= accept_min {
            let sr = sr_table[state_id as usize];
            let start = sr.accept_start as usize;
            for &rep in &pool[start..start + sr.accept_len as usize] {
                if !on_report(rep, pos) {
                    return (state_id, false);
                }
            }
        }
    }

    if is_eod && state_id != 0 {
        let sr = sr_table[state_id as usize];
        if sr.eod_len > 0 {
            let start = sr.eod_start as usize;
            for &rep in &pool[start..start + sr.eod_len as usize] {
                if !on_report(rep, len) {
                    return (state_id, false);
                }
            }
        }
    }

    (state_id, true)
}
