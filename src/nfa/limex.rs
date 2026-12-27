use crate::common::{
    AlignedSlab, ByteClassMap, BytecodeBuilder, CharReach, FlatLazyStateArena, FunnelTable, Offset,
    ReportId, SimdLevel, SliceOffset,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::StateReportRange;
use bytemuck::{Pod, Zeroable};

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
    let raw_wc = state_count.max(1).div_ceil(64);
    let word_count = match raw_wc {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        5..=8 => 8,
        _ => raw_wc,
    };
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

    builder.align_to(64);
    let reach_off = builder.push_slice(&reach_masks);
    builder.align_to(64);
    let s1_off = builder.push_slice(&shift1_mask);
    builder.align_to(64);
    let s2_off = builder.push_slice(&shift2_mask);
    builder.align_to(64);
    let em_off = builder.push_slice(&exception_mask);
    let erb_off = builder.push_slice(&exc_rank_base);
    builder.align_to(64);
    let esucc_off = builder.push_slice(&exc_succ_masks);
    builder.align_to(64);
    let anch_off = builder.push_slice(&init_anchored);
    builder.align_to(64);
    let unanch_off = builder.push_slice(&init_unanchored);
    builder.align_to(64);
    let acc_off = builder.push_slice(&accept_mask);
    builder.align_to(64);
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

const LAZY_CACHE_INIT_STATES: usize = 1024;
const LAZY_CACHE_MAX_STATES: usize = 16384;
const LAZY_OFFSET_MASK: u32 = 0x1FFF_FFFF;
const LAZY_ACCEPT_FLAG: u32 = 0x4000_0000;
const LAZY_SPECIAL_FLAG: u32 = 0x8000_0000;
const UNKNOWN_TRANS: u32 = u32::MAX;

#[derive(Clone, Default)]
pub struct LazyDfaCache {
    bound_key: (usize, u32),
    table: FunnelTable,
    arena: FlatLazyStateArena,
    tagged_by_state: Vec<u32>,
    transitions: Vec<u32>,
    anchored_id: u32,
    unanchored_id: u32,
    accel_active: bool,
}

impl LazyDfaCache {
    pub(crate) fn prewarm(&mut self, slab: &AlignedSlab, hdr: &LimExHeader, engine_offset: u32) {
        let accel = slab.get_pod(hdr.unanchored_accel).unwrap();
        self.ensure_bound(slab, hdr, engine_offset, accel.is_active());
    }

    fn ensure_bound(
        &mut self,
        slab: &AlignedSlab,
        hdr: &LimExHeader,
        engine_offset: u32,
        accel_active: bool,
    ) {
        let key = (slab.as_bytes().as_ptr() as usize, engine_offset);
        if self.bound_key == key && self.arena.state_count() > 0 {
            return;
        }
        self.reset_with(slab, hdr, key, accel_active);
    }

    fn reset_with(
        &mut self,
        slab: &AlignedSlab,
        hdr: &LimExHeader,
        key: (usize, u32),
        accel_active: bool,
    ) {
        let wc = hdr.word_count as usize;
        let stride = hdr.classes.stride();
        let init_cap = self.table.capacity().max(LAZY_CACHE_INIT_STATES);

        self.bound_key = key;
        self.accel_active = accel_active;
        self.table.reset(init_cap);
        self.arena.reset(wc, init_cap);
        self.tagged_by_state.clear();
        self.tagged_by_state.reserve(init_cap);
        self.transitions.clear();
        self.transitions.reserve(init_cap * stride);

        let zeros: smallvec::SmallVec<[u64; 16]> = smallvec::smallvec![0u64; wc];
        self.intern_state_slices(&zeros, &[], &[], &zeros, stride, true);

        let unanch = slab.get_slice(hdr.init_unanchored).unwrap();
        self.unanchored_id =
            self.intern_state_slices(unanch, &[], &[], &zeros, stride, accel_active);

        let anch = slab.get_slice(hdr.init_anchored).unwrap();
        let anch_special = anch.iter().all(|&w| w == 0);
        self.anchored_id = self.intern_state_slices(anch, &[], &[], &zeros, stride, anch_special);
    }

    #[cold]
    fn promote_table_to_max(&mut self, stride: usize) {
        let max_cap = LAZY_CACHE_MAX_STATES + 16;
        let mut bigger = FunnelTable::with_capacity(max_cap);
        let n = self.arena.state_count() as u32;
        for sid in 0..n {
            let h = FlatLazyStateArena::hash_tuple(
                self.arena.candidates(sid),
                self.arena.accepts(sid),
                self.arena.eod_entered(sid),
            );
            let _ = bigger.get_or_insert_with(h, |_| false, || sid);
        }
        self.table = bigger;
        self.tagged_by_state
            .reserve(max_cap.saturating_sub(self.tagged_by_state.len()));
        let want_trans = max_cap * stride;
        if self.transitions.capacity() < want_trans {
            self.transitions
                .reserve(want_trans - self.transitions.len());
        }
    }

    fn intern_state_slices(
        &mut self,
        cands: &[u64],
        accepts: &[ReportId],
        eods: &[ReportId],
        eod_entered: &[u64],
        stride: usize,
        force_special: bool,
    ) -> u32 {
        if self.arena.state_count() + 1 >= self.table.capacity()
            && self.table.capacity() <= LAZY_CACHE_INIT_STATES
        {
            self.promote_table_to_max(stride);
        }

        let hash = FlatLazyStateArena::hash_tuple(cands, accepts, eod_entered);
        let next_sid = self.arena.state_count() as u32;
        let arena_ref = &self.arena;

        let (state_id, inserted) = self
            .table
            .get_or_insert_with(
                hash,
                |sid| arena_ref.matches_tuple(sid, cands, accepts, eod_entered),
                || next_sid,
            )
            .expect("FunnelTable capacity >= LAZY_CACHE_MAX_STATES");

        if !inserted {
            return self.tagged_by_state[state_id as usize];
        }

        let pushed = self.arena.push_state(cands, accepts, eods, eod_entered);
        debug_assert_eq!(pushed, state_id);

        let idx = state_id as usize;
        let raw_off = (idx * stride) as u32;
        let has_acc = !accepts.is_empty();
        let is_dead = idx == 0 || cands.iter().all(|&w| w == 0);
        let mut tagged = if is_dead { 0u32 } else { raw_off };
        if has_acc {
            tagged |= LAZY_ACCEPT_FLAG | LAZY_SPECIAL_FLAG;
        } else if is_dead || force_special {
            tagged |= LAZY_SPECIAL_FLAG;
        }
        self.tagged_by_state.push(tagged);
        self.transitions.resize((idx + 1) * stride, UNKNOWN_TRANS);
        if idx == 0 {
            self.transitions[0..stride].fill(LAZY_SPECIAL_FLAG);
        }
        tagged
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
    exec_lazy_dfa_slice(
        slab,
        hdr,
        engine_offset,
        cache,
        buf,
        true,
        true,
        level,
        on_report,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exec_lazy_dfa_slice<F>(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    engine_offset: u32,
    cache: &mut LazyDfaCache,
    buf: &[u8],
    anchored_at_zero: bool,
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();
    let accel_active = accel.is_active();
    cache.ensure_bound(slab, hdr, engine_offset, accel_active);

    let shift = hdr.classes.stride_shift();
    let stride = hdr.classes.stride();
    let cls_tbl = &hdr.classes.classes;
    let wc = hdr.word_count as usize;
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();
    let eod_mask = slab.get_slice(hdr.eod_mask).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();

    let mut cur_id = if anchored_at_zero {
        cache.anchored_id
    } else {
        cache.unanchored_id
    };
    let mut unanch_id = cache.unanchored_id;
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let len = buf.len();
    let mut next_cands = smallvec::SmallVec::<[u64; 16]>::new();
    let mut entered = smallvec::SmallVec::<[u64; 16]>::new();
    let mut eod_ent = smallvec::SmallVec::<[u64; 16]>::new();
    let mut acc_list = smallvec::SmallVec::<[ReportId; 8]>::new();
    let mut eod_list = smallvec::SmallVec::<[ReportId; 8]>::new();

    while pos < len {
        // Fast 4-byte unrolled loop for normal (non-dead, non-accel, non-accept) transitions!
        if (cur_id as i32) >= 0 && pos + 4 <= len {
            let trans = cache.transitions.as_slice();
            while pos + 4 <= len && (cur_id as i32) >= 0 {
                unsafe {
                    let c0 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos) as usize) as usize;
                    let n0 = *trans.get_unchecked((cur_id as usize) + c0);
                    if (n0 as i32) < 0 {
                        break;
                    }
                    let c1 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 1) as usize) as usize;
                    let n1 = *trans.get_unchecked((n0 as usize) + c1);
                    if (n1 as i32) < 0 {
                        cur_id = n0;
                        pos += 1;
                        break;
                    }
                    let c2 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 2) as usize) as usize;
                    let n2 = *trans.get_unchecked((n1 as usize) + c2);
                    if (n2 as i32) < 0 {
                        cur_id = n1;
                        pos += 2;
                        break;
                    }
                    let c3 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 3) as usize) as usize;
                    let n3 = *trans.get_unchecked((n2 as usize) + c3);
                    if (n3 as i32) < 0 {
                        cur_id = n2;
                        pos += 3;
                        break;
                    }
                    cur_id = n3;
                    pos += 4;
                }
            }
            if pos >= len {
                break;
            }
        }

        let cur_off = cur_id & LAZY_OFFSET_MASK;
        if cur_off == 0 {
            return true;
        }
        if accel_active && cur_id == unanch_id && pos >= min_accel_offset && pos + 16 <= len {
            let new_pos = accel.accelerate(buf, pos, level);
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

        let cls = unsafe { *cls_tbl.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
        let mut next_id = unsafe { *cache.transitions.get_unchecked(cur_off as usize + cls) };
        if next_id == UNKNOWN_TRANS {
            if next_cands.len() < wc {
                next_cands.resize(wc, 0);
                entered.resize(wc, 0);
                eod_ent.resize(wc, 0);
            }
            let mut cur_idx = ((cur_off >> shift) as usize) as u32;
            if cache.arena.state_count() >= LAZY_CACHE_MAX_STATES {
                let mut saved_cands = smallvec::SmallVec::<[u64; 16]>::new();
                saved_cands.extend_from_slice(cache.arena.candidates(cur_idx));
                let zeros: smallvec::SmallVec<[u64; 16]> = smallvec::smallvec![0u64; wc];
                let key = cache.bound_key;
                cache.reset_with(slab, hdr, key, accel_active);
                unanch_id = cache.unanchored_id;
                cur_id = cache.intern_state_slices(&saved_cands, &[], &[], &zeros, stride, false);
                cur_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
            }
            step_limex_words(
                slab,
                hdr,
                cache.arena.candidates(cur_idx),
                cls,
                &mut next_cands,
                &mut entered,
            );

            acc_list.clear();
            eod_list.clear();
            for w in 0..wc {
                let mut ab = entered[w] & acc_mask[w];
                while ab != 0 {
                    let bit = ab.trailing_zeros() as usize;
                    ab &= ab - 1;
                    let sr = sr_table[w * 64 + bit];
                    let st = sr.accept_start as usize;
                    acc_list.extend_from_slice(&pool[st..st + sr.accept_len as usize]);
                }
                let eb_raw = entered[w] & eod_mask[w];
                eod_ent[w] = eb_raw;
                let mut eb = eb_raw;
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

            next_id = cache.intern_state_slices(
                &next_cands,
                &acc_list,
                &eod_list,
                &eod_ent,
                stride,
                false,
            );
            let write_off = (cur_id & LAZY_OFFSET_MASK) as usize;
            cache.transitions[write_off + cls] = next_id;
        }

        cur_id = next_id;
        pos += 1;
        if (cur_id & LAZY_ACCEPT_FLAG) != 0 {
            let next_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
            for &rep in cache.arena.accepts(next_idx) {
                if !on_report(rep, pos) {
                    return false;
                }
            }
        }
    }

    if is_eod {
        let final_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
        for &rep in cache.arena.eods(final_idx) {
            if !on_report(rep, len) {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn exec_lazy_dfa_stream<F>(
    slab: &AlignedSlab,
    hdr: &LimExHeader,
    engine_offset: u32,
    cache: &mut LazyDfaCache,
    state_candidates: &mut [u64],
    prev_entered: &mut [u64],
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
    let _ = (scratch_next, scratch_entered);
    let wc = hdr.word_count as usize;
    let eod_mask = slab.get_slice(hdr.eod_mask).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();

    if buf.is_empty() {
        if is_eod {
            for w in 0..wc {
                let mut eod_bits = prev_entered[w] & eod_mask[w];
                while eod_bits != 0 {
                    let bit = eod_bits.trailing_zeros() as usize;
                    eod_bits &= eod_bits - 1;
                    let sr = sr_table[w * 64 + bit];
                    let st = sr.eod_start as usize;
                    for &rep in &pool[st..st + sr.eod_len as usize] {
                        if !on_report(rep, 0) {
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    if state_candidates.iter().all(|&w| w == 0) {
        prev_entered.fill(0);
        return true;
    }

    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();
    let accel_active = accel.is_active();
    cache.ensure_bound(slab, hdr, engine_offset, accel_active);

    let shift = hdr.classes.stride_shift();
    let stride = hdr.classes.stride();
    let cls_tbl = &hdr.classes.classes;
    let unanch = slab.get_slice(hdr.init_unanchored).unwrap();
    let anch = slab.get_slice(hdr.init_anchored).unwrap();
    let acc_mask = slab.get_slice(hdr.accept_mask).unwrap();

    let mut cur_id = if state_candidates == unanch {
        cache.unanchored_id
    } else if state_candidates == anch {
        cache.anchored_id
    } else {
        if cache.arena.state_count() >= LAZY_CACHE_MAX_STATES {
            let key = cache.bound_key;
            cache.reset_with(slab, hdr, key, accel_active);
        }
        let zeros: smallvec::SmallVec<[u64; 16]> = smallvec::smallvec![0u64; wc];
        cache.intern_state_slices(state_candidates, &[], &[], &zeros, stride, false)
    };

    let mut unanch_id = cache.unanchored_id;
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let len = buf.len();
    let mut next_cands = smallvec::SmallVec::<[u64; 16]>::new();
    let mut entered = smallvec::SmallVec::<[u64; 16]>::new();
    let mut eod_ent = smallvec::SmallVec::<[u64; 16]>::new();
    let mut acc_list = smallvec::SmallVec::<[ReportId; 8]>::new();
    let mut eod_list = smallvec::SmallVec::<[ReportId; 8]>::new();

    while pos < len {
        if (cur_id as i32) >= 0 && pos + 4 <= len {
            let trans = cache.transitions.as_slice();
            while pos + 4 <= len && (cur_id as i32) >= 0 {
                unsafe {
                    let c0 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos) as usize) as usize;
                    let n0 = *trans.get_unchecked((cur_id as usize) + c0);
                    if (n0 as i32) < 0 {
                        break;
                    }
                    let c1 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 1) as usize) as usize;
                    let n1 = *trans.get_unchecked((n0 as usize) + c1);
                    if (n1 as i32) < 0 {
                        cur_id = n0;
                        pos += 1;
                        break;
                    }
                    let c2 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 2) as usize) as usize;
                    let n2 = *trans.get_unchecked((n1 as usize) + c2);
                    if (n2 as i32) < 0 {
                        cur_id = n1;
                        pos += 2;
                        break;
                    }
                    let c3 = *cls_tbl.get_unchecked(*buf.get_unchecked(pos + 3) as usize) as usize;
                    let n3 = *trans.get_unchecked((n2 as usize) + c3);
                    if (n3 as i32) < 0 {
                        cur_id = n2;
                        pos += 3;
                        break;
                    }
                    cur_id = n3;
                    pos += 4;
                }
            }
            if pos >= len {
                break;
            }
        }

        let cur_off = cur_id & LAZY_OFFSET_MASK;
        if cur_off == 0 {
            state_candidates.fill(0);
            prev_entered.fill(0);
            return true;
        }
        if accel_active && cur_id == unanch_id && pos >= min_accel_offset && pos + 16 <= len {
            let jumped = accel.accelerate(buf, pos, level);
            min_accel_offset = if jumped < pos + 4 {
                jumped + 32
            } else {
                jumped + 4
            };
            if jumped > pos {
                pos = jumped;
                if pos >= len {
                    state_candidates.copy_from_slice(unanch);
                    prev_entered.fill(0);
                    return true;
                }
            }
        }

        let cls = unsafe { *cls_tbl.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
        let mut next_id = unsafe { *cache.transitions.get_unchecked(cur_off as usize + cls) };
        if next_id == UNKNOWN_TRANS {
            if next_cands.len() < wc {
                next_cands.resize(wc, 0);
                entered.resize(wc, 0);
                eod_ent.resize(wc, 0);
            }
            let mut cur_idx = ((cur_off >> shift) as usize) as u32;
            if cache.arena.state_count() >= LAZY_CACHE_MAX_STATES {
                let mut saved_cands = smallvec::SmallVec::<[u64; 16]>::new();
                saved_cands.extend_from_slice(cache.arena.candidates(cur_idx));
                let zeros: smallvec::SmallVec<[u64; 16]> = smallvec::smallvec![0u64; wc];
                let key = cache.bound_key;
                cache.reset_with(slab, hdr, key, accel_active);
                unanch_id = cache.unanchored_id;
                cur_id = cache.intern_state_slices(&saved_cands, &[], &[], &zeros, stride, false);
                cur_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
            }
            step_limex_words(
                slab,
                hdr,
                cache.arena.candidates(cur_idx),
                cls,
                &mut next_cands,
                &mut entered,
            );

            acc_list.clear();
            eod_list.clear();
            for w in 0..wc {
                let mut ab = entered[w] & acc_mask[w];
                while ab != 0 {
                    let bit = ab.trailing_zeros() as usize;
                    ab &= ab - 1;
                    let sr = sr_table[w * 64 + bit];
                    let st = sr.accept_start as usize;
                    acc_list.extend_from_slice(&pool[st..st + sr.accept_len as usize]);
                }
                let eb_raw = entered[w] & eod_mask[w];
                eod_ent[w] = eb_raw;
                let mut eb = eb_raw;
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

            next_id = cache.intern_state_slices(
                &next_cands,
                &acc_list,
                &eod_list,
                &eod_ent,
                stride,
                false,
            );
            let write_off = (cur_id & LAZY_OFFSET_MASK) as usize;
            cache.transitions[write_off + cls] = next_id;
        }

        cur_id = next_id;
        pos += 1;
        if (cur_id & LAZY_ACCEPT_FLAG) != 0 {
            let next_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
            for &rep in cache.arena.accepts(next_idx) {
                if !on_report(rep, pos) {
                    state_candidates.copy_from_slice(cache.arena.candidates(next_idx));
                    prev_entered.copy_from_slice(cache.arena.eod_entered(next_idx));
                    return false;
                }
            }
        }
    }

    let final_idx = (cur_id & LAZY_OFFSET_MASK) >> shift;
    state_candidates.copy_from_slice(cache.arena.candidates(final_idx));
    prev_entered.copy_from_slice(cache.arena.eod_entered(final_idx));

    if is_eod {
        for &rep in cache.arena.eods(final_idx) {
            if !on_report(rep, len) {
                return false;
            }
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

    #[cfg(target_arch = "x86_64")]
    {
        if wc == 2 && level >= SimdLevel::Sse42 {
            return unsafe {
                exec_limex_128_sse42(
                    hdr,
                    reach,
                    shift1,
                    shift2,
                    exc_mask,
                    exc_rank_base,
                    exc_succs,
                    unanch,
                    acc_mask,
                    eod_mask,
                    sr_table,
                    pool,
                    accel,
                    state_candidates,
                    scratch_entered,
                    buf,
                    pos,
                    is_eod,
                    level,
                    on_report,
                )
            };
        }
        if wc == 4 && level >= SimdLevel::Avx2 {
            return unsafe {
                exec_limex_256_avx2(
                    hdr,
                    reach,
                    shift1,
                    shift2,
                    exc_mask,
                    exc_rank_base,
                    exc_succs,
                    unanch,
                    acc_mask,
                    eod_mask,
                    sr_table,
                    pool,
                    accel,
                    state_candidates,
                    scratch_entered,
                    buf,
                    pos,
                    is_eod,
                    level,
                    on_report,
                )
            };
        }
        if wc == 8 && level >= SimdLevel::Avx512Bw {
            return unsafe {
                exec_limex_512_avx512(
                    hdr,
                    reach,
                    shift1,
                    shift2,
                    exc_mask,
                    exc_rank_base,
                    exc_succs,
                    unanch,
                    acc_mask,
                    eod_mask,
                    sr_table,
                    pool,
                    accel,
                    state_candidates,
                    scratch_entered,
                    buf,
                    pos,
                    is_eod,
                    level,
                    on_report,
                )
            };
        }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_limex_128_sse42<F>(
    hdr: &LimExHeader,
    reach: &[u64],
    shift1: &[u64],
    shift2: &[u64],
    exc_mask: &[u64],
    exc_rank_base: &[u32],
    exc_succs: &[u64],
    unanch: &[u64],
    acc_mask: &[u64],
    eod_mask: &[u64],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    accel: &AccelScheme,
    state_candidates: &mut [u64],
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
    use core::arch::x86_64::*;

    let len = buf.len();
    let u_vec = unsafe { _mm_loadu_si128(unanch.as_ptr() as *const __m128i) };
    let s1_vec = unsafe { _mm_loadu_si128(shift1.as_ptr() as *const __m128i) };
    let s2_vec = unsafe { _mm_loadu_si128(shift2.as_ptr() as *const __m128i) };
    let em_vec = unsafe { _mm_loadu_si128(exc_mask.as_ptr() as *const __m128i) };
    let am_vec = unsafe { _mm_loadu_si128(acc_mask.as_ptr() as *const __m128i) };
    let ones = _mm_set1_epi8(-1);

    let mut cand = unsafe { _mm_loadu_si128(state_candidates.as_ptr() as *const __m128i) };
    let mut ent = unsafe { _mm_loadu_si128(scratch_entered.as_ptr() as *const __m128i) };
    let accel_active = accel.is_active();
    let reach_ptr = reach.as_ptr();
    let exc_succ_ptr = exc_succs.as_ptr();

    while pos < len {
        if _mm_testz_si128(cand, ones) != 0 {
            unsafe {
                _mm_storeu_si128(state_candidates.as_mut_ptr() as *mut __m128i, cand);
                _mm_storeu_si128(scratch_entered.as_mut_ptr() as *mut __m128i, ent);
            }
            return true;
        }
        if accel_active && _mm_testz_si128(_mm_xor_si128(cand, u_vec), ones) != 0 {
            let jumped = accel.accelerate(buf, pos, level);
            if jumped > pos {
                ent = _mm_setzero_si128();
                pos = jumped;
                if pos >= len {
                    break;
                }
            }
        }

        let cls = hdr.classes.classify(unsafe { *buf.get_unchecked(pos) });
        let r_vec = unsafe { _mm_loadu_si128(reach_ptr.add(cls * 2) as *const __m128i) };
        ent = _mm_and_si128(cand, r_vec);

        let m1 = _mm_and_si128(ent, s1_vec);
        let shl1 = _mm_or_si128(
            _mm_slli_epi64(m1, 1),
            _mm_srli_epi64(_mm_bslli_si128(m1, 8), 63),
        );
        let m2 = _mm_and_si128(ent, s2_vec);
        let shl2 = _mm_or_si128(
            _mm_slli_epi64(m2, 2),
            _mm_srli_epi64(_mm_bslli_si128(m2, 8), 62),
        );
        let mut nxt = _mm_or_si128(u_vec, _mm_or_si128(shl1, shl2));

        if _mm_testz_si128(ent, em_vec) == 0 {
            let mut ex_arr = [0u64; 2];
            unsafe {
                _mm_storeu_si128(
                    ex_arr.as_mut_ptr() as *mut __m128i,
                    _mm_and_si128(ent, em_vec),
                );
            }
            for w in 0..2usize {
                let mut bits = ex_arr[w];
                if bits != 0 {
                    let ew = exc_mask[w];
                    let base = exc_rank_base[w];
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        let rank = (base + (ew & ((1u64 << bit) - 1)).count_ones()) as usize;
                        let succ = unsafe {
                            _mm_loadu_si128(exc_succ_ptr.add(rank * 2) as *const __m128i)
                        };
                        nxt = _mm_or_si128(nxt, succ);
                    }
                }
            }
        }

        cand = nxt;
        pos += 1;

        if _mm_testz_si128(ent, am_vec) == 0 {
            let mut acc_arr = [0u64; 2];
            unsafe {
                _mm_storeu_si128(
                    acc_arr.as_mut_ptr() as *mut __m128i,
                    _mm_and_si128(ent, am_vec),
                );
            }
            for (w, &fword) in acc_arr.iter().enumerate() {
                let mut firing = fword;
                while firing != 0 {
                    let bit = firing.trailing_zeros() as usize;
                    firing &= firing - 1;
                    let sr = sr_table[w * 64 + bit];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            unsafe {
                                _mm_storeu_si128(
                                    state_candidates.as_mut_ptr() as *mut __m128i,
                                    cand,
                                );
                                _mm_storeu_si128(scratch_entered.as_mut_ptr() as *mut __m128i, ent);
                            }
                            return false;
                        }
                    }
                }
            }
        }
    }

    unsafe {
        _mm_storeu_si128(state_candidates.as_mut_ptr() as *mut __m128i, cand);
        _mm_storeu_si128(scratch_entered.as_mut_ptr() as *mut __m128i, ent);
    }
    if is_eod {
        for w in 0..2usize {
            let mut eod_bits = scratch_entered[w] & eod_mask[w];
            while eod_bits != 0 {
                let bit = eod_bits.trailing_zeros() as usize;
                eod_bits &= eod_bits - 1;
                let sr = sr_table[w * 64 + bit];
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_limex_256_avx2<F>(
    hdr: &LimExHeader,
    reach: &[u64],
    shift1: &[u64],
    shift2: &[u64],
    exc_mask: &[u64],
    exc_rank_base: &[u32],
    exc_succs: &[u64],
    unanch: &[u64],
    acc_mask: &[u64],
    eod_mask: &[u64],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    accel: &AccelScheme,
    state_candidates: &mut [u64],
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
    use core::arch::x86_64::*;

    let len = buf.len();
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi8(-1);
    let u_vec = unsafe { _mm256_loadu_si256(unanch.as_ptr() as *const __m256i) };
    let s1_vec = unsafe { _mm256_loadu_si256(shift1.as_ptr() as *const __m256i) };
    let s2_vec = unsafe { _mm256_loadu_si256(shift2.as_ptr() as *const __m256i) };
    let em_vec = unsafe { _mm256_loadu_si256(exc_mask.as_ptr() as *const __m256i) };
    let am_vec = unsafe { _mm256_loadu_si256(acc_mask.as_ptr() as *const __m256i) };

    let mut cand = unsafe { _mm256_loadu_si256(state_candidates.as_ptr() as *const __m256i) };
    let mut ent = unsafe { _mm256_loadu_si256(scratch_entered.as_ptr() as *const __m256i) };
    let accel_active = accel.is_active();
    let reach_ptr = reach.as_ptr();
    let exc_succ_ptr = exc_succs.as_ptr();

    while pos < len {
        if _mm256_testz_si256(cand, ones) != 0 {
            unsafe {
                _mm256_storeu_si256(state_candidates.as_mut_ptr() as *mut __m256i, cand);
                _mm256_storeu_si256(scratch_entered.as_mut_ptr() as *mut __m256i, ent);
            }
            return true;
        }
        if accel_active && _mm256_testz_si256(_mm256_xor_si256(cand, u_vec), ones) != 0 {
            let jumped = accel.accelerate(buf, pos, level);
            if jumped > pos {
                ent = zero;
                pos = jumped;
                if pos >= len {
                    break;
                }
            }
        }

        let cls = hdr.classes.classify(unsafe { *buf.get_unchecked(pos) });
        let r_vec = unsafe { _mm256_loadu_si256(reach_ptr.add(cls * 4) as *const __m256i) };
        ent = _mm256_and_si256(cand, r_vec);

        let m1 = _mm256_and_si256(ent, s1_vec);
        let prev1 = _mm256_blend_epi32(zero, _mm256_permute4x64_epi64(m1, 0x93), 0xFC);
        let shl1 = _mm256_or_si256(_mm256_slli_epi64(m1, 1), _mm256_srli_epi64(prev1, 63));

        let m2 = _mm256_and_si256(ent, s2_vec);
        let prev2 = _mm256_blend_epi32(zero, _mm256_permute4x64_epi64(m2, 0x93), 0xFC);
        let shl2 = _mm256_or_si256(_mm256_slli_epi64(m2, 2), _mm256_srli_epi64(prev2, 62));

        let mut nxt = _mm256_or_si256(u_vec, _mm256_or_si256(shl1, shl2));

        if _mm256_testz_si256(ent, em_vec) == 0 {
            let mut ex_arr = [0u64; 4];
            unsafe {
                _mm256_storeu_si256(
                    ex_arr.as_mut_ptr() as *mut __m256i,
                    _mm256_and_si256(ent, em_vec),
                );
            }
            for w in 0..4usize {
                let mut bits = ex_arr[w];
                if bits != 0 {
                    let ew = exc_mask[w];
                    let base = exc_rank_base[w];
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        let rank = (base + (ew & ((1u64 << bit) - 1)).count_ones()) as usize;
                        let succ = unsafe {
                            _mm256_loadu_si256(exc_succ_ptr.add(rank * 4) as *const __m256i)
                        };
                        nxt = _mm256_or_si256(nxt, succ);
                    }
                }
            }
        }

        cand = nxt;
        pos += 1;

        if _mm256_testz_si256(ent, am_vec) == 0 {
            let mut acc_arr = [0u64; 4];
            unsafe {
                _mm256_storeu_si256(
                    acc_arr.as_mut_ptr() as *mut __m256i,
                    _mm256_and_si256(ent, am_vec),
                );
            }
            for (w, &fword) in acc_arr.iter().enumerate() {
                let mut firing = fword;
                while firing != 0 {
                    let bit = firing.trailing_zeros() as usize;
                    firing &= firing - 1;
                    let sr = sr_table[w * 64 + bit];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            unsafe {
                                _mm256_storeu_si256(
                                    state_candidates.as_mut_ptr() as *mut __m256i,
                                    cand,
                                );
                                _mm256_storeu_si256(
                                    scratch_entered.as_mut_ptr() as *mut __m256i,
                                    ent,
                                );
                            }
                            return false;
                        }
                    }
                }
            }
        }
    }

    unsafe {
        _mm256_storeu_si256(state_candidates.as_mut_ptr() as *mut __m256i, cand);
        _mm256_storeu_si256(scratch_entered.as_mut_ptr() as *mut __m256i, ent);
    }
    if is_eod {
        for w in 0..4usize {
            let mut eod_bits = scratch_entered[w] & eod_mask[w];
            while eod_bits != 0 {
                let bit = eod_bits.trailing_zeros() as usize;
                eod_bits &= eod_bits - 1;
                let sr = sr_table[w * 64 + bit];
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_limex_512_avx512<F>(
    hdr: &LimExHeader,
    reach: &[u64],
    shift1: &[u64],
    shift2: &[u64],
    exc_mask: &[u64],
    exc_rank_base: &[u32],
    exc_succs: &[u64],
    unanch: &[u64],
    acc_mask: &[u64],
    eod_mask: &[u64],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    accel: &AccelScheme,
    state_candidates: &mut [u64],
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
    use core::arch::x86_64::*;

    let len = buf.len();
    let zero = _mm512_setzero_si512();
    let u_vec = unsafe { _mm512_loadu_si512(unanch.as_ptr() as *const __m512i) };
    let s1_vec = unsafe { _mm512_loadu_si512(shift1.as_ptr() as *const __m512i) };
    let s2_vec = unsafe { _mm512_loadu_si512(shift2.as_ptr() as *const __m512i) };
    let em_vec = unsafe { _mm512_loadu_si512(exc_mask.as_ptr() as *const __m512i) };
    let am_vec = unsafe { _mm512_loadu_si512(acc_mask.as_ptr() as *const __m512i) };

    let mut cand = unsafe { _mm512_loadu_si512(state_candidates.as_ptr() as *const __m512i) };
    let mut ent = unsafe { _mm512_loadu_si512(scratch_entered.as_ptr() as *const __m512i) };
    let accel_active = accel.is_active();
    let reach_ptr = reach.as_ptr();
    let exc_succ_ptr = exc_succs.as_ptr();

    while pos < len {
        if _mm512_test_epi64_mask(cand, cand) == 0 {
            unsafe {
                _mm512_storeu_si512(state_candidates.as_mut_ptr() as *mut __m512i, cand);
                _mm512_storeu_si512(scratch_entered.as_mut_ptr() as *mut __m512i, ent);
            }
            return true;
        }
        if accel_active && _mm512_cmpeq_epi64_mask(cand, u_vec) == 0xFF {
            let jumped = accel.accelerate(buf, pos, level);
            if jumped > pos {
                ent = zero;
                pos = jumped;
                if pos >= len {
                    break;
                }
            }
        }

        let cls = hdr.classes.classify(unsafe { *buf.get_unchecked(pos) });
        let r_vec = unsafe { _mm512_loadu_si512(reach_ptr.add(cls * 8) as *const __m512i) };
        ent = _mm512_and_si512(cand, r_vec);

        let m1 = _mm512_and_si512(ent, s1_vec);
        let prev1 = _mm512_alignr_epi64(m1, zero, 7);
        let shl1 = _mm512_or_si512(_mm512_slli_epi64(m1, 1), _mm512_srli_epi64(prev1, 63));

        let m2 = _mm512_and_si512(ent, s2_vec);
        let prev2 = _mm512_alignr_epi64(m2, zero, 7);
        let shl2 = _mm512_or_si512(_mm512_slli_epi64(m2, 2), _mm512_srli_epi64(prev2, 62));

        let mut nxt = _mm512_or_si512(u_vec, _mm512_or_si512(shl1, shl2));

        let mut exc_lanes = _mm512_test_epi64_mask(ent, em_vec);
        if exc_lanes != 0 {
            let mut ex_arr = [0u64; 8];
            unsafe {
                _mm512_storeu_si512(
                    ex_arr.as_mut_ptr() as *mut __m512i,
                    _mm512_and_si512(ent, em_vec),
                );
            }
            while exc_lanes != 0 {
                let w = exc_lanes.trailing_zeros() as usize;
                exc_lanes &= exc_lanes - 1;
                let mut bits = ex_arr[w];
                let ew = exc_mask[w];
                let base = exc_rank_base[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    let rank = (base + (ew & ((1u64 << bit) - 1)).count_ones()) as usize;
                    let succ =
                        unsafe { _mm512_loadu_si512(exc_succ_ptr.add(rank * 8) as *const __m512i) };
                    nxt = _mm512_or_si512(nxt, succ);
                }
            }
        }

        cand = nxt;
        pos += 1;

        let mut acc_lanes = _mm512_test_epi64_mask(ent, am_vec);
        if acc_lanes != 0 {
            let mut acc_arr = [0u64; 8];
            unsafe {
                _mm512_storeu_si512(
                    acc_arr.as_mut_ptr() as *mut __m512i,
                    _mm512_and_si512(ent, am_vec),
                );
            }
            while acc_lanes != 0 {
                let w = acc_lanes.trailing_zeros() as usize;
                acc_lanes &= acc_lanes - 1;
                let mut firing = acc_arr[w];
                while firing != 0 {
                    let bit = firing.trailing_zeros() as usize;
                    firing &= firing - 1;
                    let sr = sr_table[w * 64 + bit];
                    let start = sr.accept_start as usize;
                    for &rep in &pool[start..start + sr.accept_len as usize] {
                        if !on_report(rep, pos) {
                            unsafe {
                                _mm512_storeu_si512(
                                    state_candidates.as_mut_ptr() as *mut __m512i,
                                    cand,
                                );
                                _mm512_storeu_si512(
                                    scratch_entered.as_mut_ptr() as *mut __m512i,
                                    ent,
                                );
                            }
                            return false;
                        }
                    }
                }
            }
        }
    }

    unsafe {
        _mm512_storeu_si512(state_candidates.as_mut_ptr() as *mut __m512i, cand);
        _mm512_storeu_si512(scratch_entered.as_mut_ptr() as *mut __m512i, ent);
    }
    if is_eod {
        for w in 0..8usize {
            let mut eod_bits = scratch_entered[w] & eod_mask[w];
            while eod_bits != 0 {
                let bit = eod_bits.trailing_zeros() as usize;
                eod_bits &= eod_bits - 1;
                let sr = sr_table[w * 64 + bit];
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

#[cfg(test)]
mod tests {
    use crate::api::{Compiler, MatchEvent, ScanControl};
    use crate::common::{AutomatonBackend, Pattern, PatternFlags};

    #[test]
    fn lazy_dfa_funnel_arena_zero_reallocation_after_prewarm() {
        // An unanchored bounded-gap pattern exceeding McClellan state budget compiles to LimEx.
        let pats = [
            Pattern::regex(
                1,
                r"a.{20,25}b.{15,20}c",
                PatternFlags::SINGLEMATCH | PatternFlags::DOTALL,
            ),
            Pattern::regex(2, r"x[0-9a-f]{18,24}y", PatternFlags::DOTALL),
        ];
        let db = Compiler::new()
            .with_automaton_backend(AutomatonBackend::Legacy)
            .compile_block(&pats)
            .unwrap();
        let mut scratch = db.alloc_scratch();

        let trans_cap_before = scratch.lazy_dfa.transitions.capacity();
        let tagged_cap_before = scratch.lazy_dfa.tagged_by_state.capacity();
        let trans_ptr_before = scratch.lazy_dfa.transitions.as_ptr();
        assert!(trans_cap_before >= 1024);

        let payload = b"zzzzzza012345678901234567890b0123456789012345cxabcdef0123456789abcdefyzzz";
        let mut hits: Vec<MatchEvent> = Vec::new();
        db.scan(payload, &mut scratch, |ev| {
            hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
        assert_eq!(hits.len(), 2);

        // Zero heap reallocation during `scan()` after `alloc_scratch()` pre-warming!
        assert_eq!(scratch.lazy_dfa.transitions.capacity(), trans_cap_before);
        assert_eq!(
            scratch.lazy_dfa.tagged_by_state.capacity(),
            tagged_cap_before
        );
        assert_eq!(scratch.lazy_dfa.transitions.as_ptr(), trans_ptr_before);
    }
}
