use crate::common::{
    AlignedSlab, ByteClassMap, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel,
    SliceOffset,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::StateReportRange;
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LimExHeader {
    pub reset_reach: CharReach,
    pub classes: ByteClassMap,
    pub word_count: u32,
    pub state_count: u32,
    pub reach_masks: SliceOffset<u64>,
    pub shift1_mask: SliceOffset<u64>,
    pub shift2_mask: SliceOffset<u64>,
    pub exception_mask: SliceOffset<u64>,
    pub exc_rank_base: SliceOffset<u32>,
    pub exc_succ_masks: SliceOffset<u64>,
    pub init_anchored: SliceOffset<u64>,
    pub init_unanchored: SliceOffset<u64>,
    pub accept_mask: SliceOffset<u64>,
    pub eod_mask: SliceOffset<u64>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub unanchored_accel: Offset<AccelScheme>,
    pub pad: [u32; 4],
}

pub fn compile_limex(builder: &mut BytecodeBuilder, ng: &NgGraph) -> Offset<LimExHeader> {
    let state_count = ng.vertices.len() - NG_NUM_SPECIALS;
    let word_count = state_count.max(1).div_ceil(64);
    let reaches: Vec<CharReach> = ng
        .vertices
        .iter()
        .skip(NG_NUM_SPECIALS)
        .map(|v| v.reach)
        .collect();
    let classes = ByteClassMap::from_reaches(&reaches);
    let alpha = classes.alphabet_len();

    let mut rep_byte = vec![0u8; alpha];
    let mut seen = vec![false; alpha];
    for b in 0..=255u8 {
        let c = classes.classify(b);
        if !seen[c] {
            seen[c] = true;
            rep_byte[c] = b;
        }
    }

    let mut reach_masks = vec![0u64; alpha * word_count];
    for cls in 0..alpha {
        let b = rep_byte[cls];
        for s in 0..state_count {
            if ng.vertices[NG_NUM_SPECIALS + s].reach.contains(b) {
                reach_masks[cls * word_count + (s >> 6)] |= 1u64 << (s & 63);
            }
        }
    }

    let mut shift1_mask = vec![0u64; word_count];
    let mut shift2_mask = vec![0u64; word_count];
    let mut exception_mask = vec![0u64; word_count];
    let mut per_state_exc: Vec<Option<Vec<u64>>> = vec![None; state_count];
    let mut accept_mask = vec![0u64; word_count];
    let mut eod_mask = vec![0u64; word_count];
    let mut state_reports = Vec::with_capacity(state_count);
    let mut pool = Vec::new();

    for s in 0..state_count {
        let vert = &ng.vertices[NG_NUM_SPECIALS + s];
        let mut exc_row: Option<Vec<u64>> = None;
        for &dst in &vert.succs {
            if dst >= NG_NUM_SPECIALS {
                let d = dst - NG_NUM_SPECIALS;
                if d == s + 1 {
                    shift1_mask[s >> 6] |= 1u64 << (s & 63);
                } else if d == s + 2 {
                    shift2_mask[s >> 6] |= 1u64 << (s & 63);
                } else {
                    exception_mask[s >> 6] |= 1u64 << (s & 63);
                    let row = exc_row.get_or_insert_with(|| vec![0u64; word_count]);
                    row[d >> 6] |= 1u64 << (d & 63);
                }
            }
        }
        per_state_exc[s] = exc_row;

        if !vert.accept_reports.is_empty() {
            accept_mask[s >> 6] |= 1u64 << (s & 63);
        }
        if !vert.eod_reports.is_empty() {
            eod_mask[s >> 6] |= 1u64 << (s & 63);
        }
        let acc_start = pool.len() as u32;
        pool.extend_from_slice(&vert.accept_reports);
        let acc_len = (pool.len() as u32) - acc_start;

        let eod_start = pool.len() as u32;
        pool.extend_from_slice(&vert.eod_reports);
        let eod_len = (pool.len() as u32) - eod_start;

        state_reports.push(StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        });
    }

    let mut exc_rank_base = Vec::with_capacity(word_count);
    let mut running_rank = 0u32;
    for &ew in &exception_mask {
        exc_rank_base.push(running_rank);
        running_rank += ew.count_ones();
    }
    let mut exc_succ_masks = Vec::with_capacity((running_rank as usize) * word_count);
    for row in per_state_exc.into_iter().flatten() {
        exc_succ_masks.extend_from_slice(&row);
    }

    let mut init_unanchored = vec![0u64; word_count];
    let mut unanch_entry_reach = CharReach::empty();
    for &dst in &ng.vertices[NG_START_DS].succs {
        if dst >= NG_NUM_SPECIALS {
            let d = dst - NG_NUM_SPECIALS;
            init_unanchored[d >> 6] |= 1u64 << (d & 63);
            unanch_entry_reach |= ng.vertices[dst].reach;
        }
    }

    let mut init_anchored = init_unanchored.clone();
    for &dst in &ng.vertices[NG_START].succs {
        if dst >= NG_NUM_SPECIALS {
            let d = dst - NG_NUM_SPECIALS;
            init_anchored[d >> 6] |= 1u64 << (d & 63);
        }
    }

    let accel = if unanch_entry_reach.is_empty() {
        AccelScheme::none()
    } else {
        AccelScheme::from_exit_reach(&unanch_entry_reach)
    };
    let accel_off = builder.push_pod(&accel);

    let reach_off = builder.push_slice(&reach_masks);
    let s1_off = builder.push_slice(&shift1_mask);
    let s2_off = builder.push_slice(&shift2_mask);
    let em_off = builder.push_slice(&exception_mask);
    let erb_off = builder.push_slice(&exc_rank_base);
    let esucc_off = builder.push_slice(&exc_succ_masks);
    let anch_off = builder.push_slice(&init_anchored);
    let unanch_off = builder.push_slice(&init_unanchored);
    let acc_off = builder.push_slice(&accept_mask);
    let eod_off = builder.push_slice(&eod_mask);
    let sr_off = builder.push_slice(&state_reports);
    let pool_off = builder.push_slice(&pool);

    let mut any_state_reach = CharReach::empty();
    for r in &reaches {
        any_state_reach |= *r;
    }
    let reset_reach = if ng.vertices[NG_START_DS].succs.contains(&NG_START_DS) {
        !any_state_reach
    } else {
        CharReach::empty()
    };

    builder.push_pod(&LimExHeader {
        reset_reach,
        classes,
        word_count: word_count as u32,
        state_count: state_count as u32,
        reach_masks: reach_off,
        shift1_mask: s1_off,
        shift2_mask: s2_off,
        exception_mask: em_off,
        exc_rank_base: erb_off,
        exc_succ_masks: esucc_off,
        init_anchored: anch_off,
        init_unanchored: unanch_off,
        accept_mask: acc_off,
        eod_mask: eod_off,
        state_reports: sr_off,
        report_pool: pool_off,
        unanchored_accel: accel_off,
        pad: [0; 4],
    })
}

const LAZY_CACHE_MAX_STATES: usize = 1024;
const UNKNOWN_TRANS: u32 = u32::MAX;

#[derive(Clone, Default)]
pub struct LazyDfaCache {
    bound_key: (usize, u32),
    state_map: FxHashMap<(Vec<u64>, Vec<ReportId>, Vec<ReportId>), u32>,
    candidates_by_state: Vec<Vec<u64>>,
    accepts_by_state: Vec<Vec<ReportId>>,
    eods_by_state: Vec<Vec<ReportId>>,
    transitions: Vec<u32>,
    anchored_id: u32,
    unanchored_id: u32,
}

impl LazyDfaCache {
    fn ensure_bound(&mut self, slab: &AlignedSlab, hdr: &LimExHeader, engine_offset: u32) {
        let key = (slab.as_bytes().as_ptr() as usize, engine_offset);
        if self.bound_key == key && !self.candidates_by_state.is_empty() {
            return;
        }
        self.reset_with(slab, hdr, key);
    }

    fn reset_with(&mut self, slab: &AlignedSlab, hdr: &LimExHeader, key: (usize, u32)) {
        self.bound_key = key;
        self.state_map.clear();
        self.candidates_by_state.clear();
        self.accepts_by_state.clear();
        self.eods_by_state.clear();
        self.transitions.clear();

        let wc = hdr.word_count as usize;
        let stride = hdr.classes.stride();

        let dead = vec![0u64; wc];
        self.intern_state(dead, Vec::new(), Vec::new(), stride);

        let unanch = slab.get_slice(hdr.init_unanchored).unwrap().to_vec();
        self.unanchored_id = self.intern_state(unanch, Vec::new(), Vec::new(), stride);

        let anch = slab.get_slice(hdr.init_anchored).unwrap().to_vec();
        self.anchored_id = self.intern_state(anch, Vec::new(), Vec::new(), stride);
    }

    fn intern_state(
        &mut self,
        cands: Vec<u64>,
        accepts: Vec<ReportId>,
        eods: Vec<ReportId>,
        stride: usize,
    ) -> u32 {
        let lookup_key = (cands.clone(), accepts.clone(), eods.clone());
        if let Some(&id) = self.state_map.get(&lookup_key) {
            return id;
        }
        let idx = self.candidates_by_state.len();
        let pre_id = (idx * stride) as u32;
        self.state_map.insert(lookup_key, pre_id);
        self.candidates_by_state.push(cands);
        self.accepts_by_state.push(accepts);
        self.eods_by_state.push(eods);
        self.transitions
            .resize(self.candidates_by_state.len() * stride, UNKNOWN_TRANS);
        if idx == 0 {
            self.transitions[0..stride].fill(0);
        }
        pre_id
    }
}

pub fn exec_lazy_dfa_block<F>(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    engine_offset: u32,
    cache: &mut LazyDfaCache,
    buf: &[u8],
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    cache.ensure_bound(slab, hdr, engine_offset);
    let shift = hdr.classes.stride_shift();
    let stride = hdr.classes.stride();
    let wc = hdr.word_count as usize;
    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();
    let eod_mask = slab.get_slice(hdr.eod_mask).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();

    let mut cur_id = cache.anchored_id;
    let unanch_id = cache.unanchored_id;
    let mut pos = 0usize;
    let len = buf.len();
    let mut next_cands = vec![0u64; wc];
    let mut entered = vec![0u64; wc];

    while pos < len {
        if cur_id == 0 {
            return true;
        }
        if cur_id == unanch_id && accel.is_active() {
            pos = accel.accelerate(buf, pos, level);
            if pos >= len {
                break;
            }
        }

        let cls = hdr.classes.classify(buf[pos]);
        let mut next_id = cache.transitions[cur_id as usize + cls];
        if next_id == UNKNOWN_TRANS {
            if cache.candidates_by_state.len() >= LAZY_CACHE_MAX_STATES {
                let cur_idx = (cur_id >> shift) as usize;
                let mut cur_cands = cache.candidates_by_state[cur_idx].clone();
                let mut scratch_next = vec![0u64; wc];
                return exec_limex_from_offset(
                    slab,
                    hdr,
                    &mut cur_cands,
                    &mut scratch_next,
                    &mut entered,
                    buf,
                    pos,
                    true,
                    level,
                    on_report,
                );
            }
            let cur_idx = (cur_id >> shift) as usize;
            step_limex_words(
                slab,
                hdr,
                &cache.candidates_by_state[cur_idx],
                cls,
                &mut next_cands,
                &mut entered,
            );

            let mut acc_list = Vec::new();
            let mut eod_list = Vec::new();
            for w in 0..wc {
                let mut ab = entered[w] & acc_mask[w];
                while ab != 0 {
                    let bit = ab.trailing_zeros() as usize;
                    ab &= ab - 1;
                    let sr = sr_table[w * 64 + bit];
                    let st = sr.accept_start as usize;
                    acc_list.extend_from_slice(&pool[st..st + sr.accept_len as usize]);
                }
                let mut eb = entered[w] & eod_mask[w];
                while eb != 0 {
                    let bit = eb.trailing_zeros() as usize;
                    eb &= eb - 1;
                    let sr = sr_table[w * 64 + bit];
                    let st = sr.eod_start as usize;
                    eod_list.extend_from_slice(&pool[st..st + sr.eod_len as usize]);
                }
            }
            acc_list.sort_unstable();
            acc_list.dedup();
            eod_list.sort_unstable();
            eod_list.dedup();

            next_id = cache.intern_state(next_cands.clone(), acc_list, eod_list, stride);
            cache.transitions[cur_id as usize + cls] = next_id;
        }

        cur_id = next_id;
        pos += 1;
        let next_idx = (cur_id >> shift) as usize;
        for &rep in &cache.accepts_by_state[next_idx] {
            if !on_report(rep, pos) {
                return false;
            }
        }
    }

    let final_idx = (cur_id >> shift) as usize;
    for &rep in &cache.eods_by_state[final_idx] {
        if !on_report(rep, len) {
            return false;
        }
    }
    true
}

#[inline]
pub fn step_limex_words(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    active_candidates: &[u64],
    cls: usize,
    next_candidates: &mut [u64],
    matched_states: &mut [u64],
) -> bool {
    let wc = hdr.word_count as usize;
    let reach = slab.get_slice(hdr.reach_masks).unwrap();
    let shift1 = slab.get_slice(hdr.shift1_mask).unwrap();
    let shift2 = slab.get_slice(hdr.shift2_mask).unwrap();
    let exc_mask = slab.get_slice(hdr.exception_mask).unwrap();
    let exc_rank_base = slab.get_slice(hdr.exc_rank_base).unwrap();
    let exc_succs = slab.get_slice(hdr.exc_succ_masks).unwrap();
    let unanch = slab.get_slice(hdr.init_unanchored).unwrap();
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();
    let reach_row = &reach[cls * wc..(cls + 1) * wc];

    let mut carry1 = 0u64;
    let mut carry2 = 0u64;
    let mut any_accept = false;
    let mut has_exc = false;

    for w in 0..wc {
        let ent = active_candidates[w] & reach_row[w];
        matched_states[w] = ent;
        if (ent & acc_mask[w]) != 0 {
            any_accept = true;
        }
        let s1 = ent & shift1[w];
        let s2 = ent & shift2[w];
        next_candidates[w] = unanch[w] | (s1 << 1) | carry1 | (s2 << 2) | carry2;
        carry1 = s1 >> 63;
        carry2 = s2 >> 62;
        if (ent & exc_mask[w]) != 0 {
            has_exc = true;
        }
    }

    if has_exc {
        for w in 0..wc {
            let ew = exc_mask[w];
            let mut bits = matched_states[w] & ew;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let low_mask = (1u64 << bit) - 1;
                let rank = (exc_rank_base[w] + (ew & low_mask).count_ones()) as usize;
                let row = &exc_succs[rank * wc..(rank + 1) * wc];
                for nw in 0..wc {
                    next_candidates[nw] |= row[nw];
                }
            }
        }
    }
    any_accept
}

pub fn exec_limex<F>(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    state_candidates: &mut [u64],
    scratch_next: &mut [u64],
    scratch_entered: &mut [u64],
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    exec_limex_from_offset(
        slab,
        hdr,
        state_candidates,
        scratch_next,
        scratch_entered,
        buf,
        0,
        is_eod,
        level,
        on_report,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_limex_from_offset<F>(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    state_candidates: &mut [u64],
    scratch_next: &mut [u64],
    scratch_entered: &mut [u64],
    buf: &[u8],
    mut pos: usize,
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    let wc = hdr.word_count as usize;
    let reach = slab.get_slice(hdr.reach_masks).unwrap();
    let shift1 = slab.get_slice(hdr.shift1_mask).unwrap();
    let shift2 = slab.get_slice(hdr.shift2_mask).unwrap();
    let exc_mask = slab.get_slice(hdr.exception_mask).unwrap();
    let exc_rank_base = slab.get_slice(hdr.exc_rank_base).unwrap();
    let exc_succs = slab.get_slice(hdr.exc_succ_masks).unwrap();
    let unanch = slab.get_slice(hdr.init_unanchored).unwrap();
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();
    let eod_mask = slab.get_slice(hdr.eod_mask).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();
    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();
    let len = buf.len();

    if wc == 1 {
        let mut cand = state_candidates[0];
        let mut ent = scratch_entered[0];
        let u0 = unanch[0];
        let s1_0 = shift1[0];
        let s2_0 = shift2[0];
        let em0 = exc_mask[0];
        let am0 = acc_mask[0];
        while pos < len {
            if cand == 0 {
                state_candidates[0] = 0;
                scratch_entered[0] = ent;
                return true;
            }
            if accel.is_active() && cand == u0 {
                let jumped = accel.accelerate(buf, pos, level);
                if jumped > pos {
                    ent = 0;
                    pos = jumped;
                    if pos >= len {
                        break;
                    }
                }
            }
            let cls = hdr.classes.classify(buf[pos]);
            ent = cand & unsafe { *reach.get_unchecked(cls) };
            let mut nxt = u0 | ((ent & s1_0) << 1) | ((ent & s2_0) << 2);
            let mut exc_bits = ent & em0;
            while exc_bits != 0 {
                let bit = exc_bits.trailing_zeros();
                exc_bits &= exc_bits - 1;
                let rank = (em0 & ((1u64 << bit) - 1)).count_ones() as usize;
                nxt |= unsafe { *exc_succs.get_unchecked(rank) };
            }
            cand = nxt;
            pos += 1;
            let mut firing = ent & am0;
            while firing != 0 {
                let bit = firing.trailing_zeros() as usize;
                firing &= firing - 1;
                let sr = sr_table[bit];
                let start = sr.accept_start as usize;
                for &rep in &pool[start..start + sr.accept_len as usize] {
                    if !on_report(rep, pos) {
                        state_candidates[0] = cand;
                        scratch_entered[0] = ent;
                        return false;
                    }
                }
            }
        }
        state_candidates[0] = cand;
        scratch_entered[0] = ent;
        if is_eod {
            let mut eod_bits = ent & eod_mask[0];
            while eod_bits != 0 {
                let bit = eod_bits.trailing_zeros() as usize;
                eod_bits &= eod_bits - 1;
                let sr = sr_table[bit];
                let start = sr.eod_start as usize;
                for &rep in &pool[start..start + sr.eod_len as usize] {
                    if !on_report(rep, len) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    let _ = exc_rank_base;
    while pos < len {
        if state_candidates.iter().all(|&w| w == 0) {
            return true;
        }
        if accel.is_active() && state_candidates == unanch {
            let jumped = accel.accelerate(buf, pos, level);
            if jumped > pos {
                scratch_entered.fill(0);
                pos = jumped;
                if pos >= len {
                    break;
                }
            }
        }

        let cls = hdr.classes.classify(buf[pos]);
        let has_acc = step_limex_words(
            slab,
            hdr,
            state_candidates,
            cls,
            scratch_next,
            scratch_entered,
        );
        state_candidates.copy_from_slice(scratch_next);
        pos += 1;

        if has_acc {
            for w in 0..wc {
                let mut firing = scratch_entered[w] & acc_mask[w];
                while firing != 0 {
                    let bit = firing.trailing_zeros() as usize;
                    firing &= firing - 1;
                    let s = w * 64 + bit;
                    let sr = sr_table[s];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    if is_eod {
        for w in 0..wc {
            let mut eod_bits = scratch_entered[w] & eod_mask[w];
            while eod_bits != 0 {
                let bit = eod_bits.trailing_zeros() as usize;
                eod_bits &= eod_bits - 1;
                let s = w * 64 + bit;
                let sr = sr_table[s];
                let start = sr.eod_start as usize;
                for &rep in &pool[start..start + sr.eod_len as usize] {
                    if !on_report(rep, len) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

pub fn check_limex_accepts_at_end(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    window: &[u8],
    anchored_at_zero: bool,
    level: SimdLevel,
) -> bool {
    let wc = hdr.word_count as usize;
    let init = if anchored_at_zero {
        slab.get_slice(hdr.init_anchored).unwrap()
    } else {
        slab.get_slice(hdr.init_unanchored).unwrap()
    };
    let unanch = slab.get_slice(hdr.init_unanchored).unwrap();
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();
    let eod_mask = slab.get_slice(hdr.eod_mask).unwrap();
    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();

    if window.is_empty() {
        return false;
    }
    let len = window.len();
    if hdr.reset_reach.contains(window[len - 1]) {
        return false;
    }

    let mut pos = 0usize;
    let mut start_slice = init;
    if !hdr.reset_reach.is_empty() && len > 8 {
        let scan_back = (len - 1).min(4096);
        for idx in (len - 1 - scan_back..len - 1).rev() {
            if hdr.reset_reach.contains(window[idx]) {
                pos = idx + 1;
                start_slice = unanch;
                break;
            }
        }
    }

    let mut cands = smallvec::SmallVec::<[u64; 8]>::from_slice(start_slice);
    let mut next_cands = smallvec::SmallVec::<[u64; 8]>::from_elem(0, wc);
    let mut entered = smallvec::SmallVec::<[u64; 8]>::from_elem(0, wc);

    while pos < len {
        if cands.iter().all(|&w| w == 0) {
            return false;
        }
        if accel.is_active() && pos + 1 < len && cands.as_slice() == unanch {
            let jumped = accel.accelerate(&window[..len - 1], pos, level);
            if jumped > pos {
                entered.fill(0);
                pos = jumped;
            }
        }
        let cls = hdr.classes.classify(window[pos]);
        step_limex_words(slab, hdr, &cands, cls, &mut next_cands, &mut entered);
        cands.copy_from_slice(&next_cands);
        pos += 1;
    }

    for w in 0..wc {
        if (entered[w] & (acc_mask[w] | eod_mask[w])) != 0 {
            return true;
        }
    }
    false
}
