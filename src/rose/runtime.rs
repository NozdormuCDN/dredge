use crate::api::ReportDeliverer;
use crate::common::{
    AlignedSlab, MmBitLayout, MmBitMut, MmBitView, PACKED_REPORT_EXTERNAL, PACKED_REPORT_SOM_LEFT,
    PackedReport, ReportId, SimdLevel,
};
use crate::lit::{collect_sep_hits, exec_hwlm, exec_hwlm_ex};
use crate::nfa::lbr::{LbrChainHeader, LbrGapState, pack_gap_state, unpack_gap_state};
use crate::nfa::limex::LazyDfaCache;
use crate::nfa::{
    AutomatonHeader, check_dfa_accepts_at_end, exec_automaton_cached, exec_automaton_slice_cached,
    init_automaton_state,
};
use crate::rose::{
    CombinationDef, ContiguousLookbehind, LogicalElem, PatternLogicalLink,
    ROLE_CONTIGUOUS_LOOKBEHIND, ROLE_LBR_STAGE, ROLE_LEFTFIX, ROLE_LOOKAROUND_REPORT,
    ROLE_SUFFIX_TRIGGER, RoseHeader, RoseRoleEntry, SuffixEntry, eval_logical_rpn,
};
use crate::som::{SomStateSlice, exec_som_automaton, init_som_state};
use smallvec::SmallVec;

#[derive(Clone)]
pub struct ActiveSuffix {
    pub suffix_idx: u32,
    pub state_len: u16,
    pub pending_zero_eod: bool,
    pub state_words: SmallVec<[u64; 4]>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RawChunkHit {
    pub effective_to: u64,
    pub raw_to: u64,
    pub seq: u32,
    pub rep_id: ReportId,
    pub known_from: Option<u64>,
}

pub fn init_rose_state(slab: &AlignedSlab, rose: &RoseHeader, state_buf: &mut [u8]) {
    init_rose_state_ex(slab, rose, state_buf, false);
}

pub(crate) fn init_rose_state_ex(
    slab: &AlignedSlab,
    rose: &RoseHeader,
    state_buf: &mut [u8],
    already_zeroed: bool,
) {
    let g_off = rose.groups_state_off as usize;
    state_buf[g_off..g_off + 8].copy_from_slice(&rose.initial_groups.to_le_bytes());

    let anch_autos = slab.get_slice(rose.anchored_autos).unwrap();
    if !anch_autos.is_empty() {
        let a_layout = MmBitLayout::new(anch_autos.len() as u32);
        let m_off = rose.anch_mmbit_off as usize;
        {
            let mut mm =
                MmBitMut::new(a_layout, &mut state_buf[m_off..m_off + a_layout.byte_len()]);
            if !already_zeroed {
                mm.clear_all();
            }
            for idx in 0..anch_autos.len() {
                mm.set(idx as u32);
            }
        }
        let mut cur_off = rose.anchored_state_off as usize;
        for ahdr in anch_autos {
            init_automaton_state(
                slab,
                ahdr,
                true,
                &mut state_buf[cur_off..cur_off + ahdr.state_bytes as usize],
            );
            cur_off = (cur_off + ahdr.state_bytes as usize).next_multiple_of(8);
        }
    }

    if !already_zeroed {
        let lbrs = slab.get_slice(rose.lbr_chains).unwrap();
        if !lbrs.is_empty() {
            let l_layout = MmBitLayout::new(lbrs.len() as u32);
            let m_off = rose.lbr_mmbit_off as usize;
            MmBitMut::new(l_layout, &mut state_buf[m_off..m_off + l_layout.byte_len()]).clear_all();
        }
    }

    let outfixes = slab.get_slice(rose.outfixes).unwrap();
    let mut cur_off = rose.outfix_state_off as usize;
    for out_hdr in outfixes {
        init_automaton_state(
            slab,
            out_hdr,
            true,
            &mut state_buf[cur_off..cur_off + out_hdr.state_bytes as usize],
        );
        cur_off = (cur_off + out_hdr.state_bytes as usize).next_multiple_of(8);
    }

    let som_engines = slab.get_slice(rose.som_engines).unwrap();
    let mut som_off = rose.som_state_off as usize;
    for shdr in som_engines {
        let sc = shdr.state_count as usize;
        let wc = shdr.word_count as usize;
        let total_u64 = sc + wc;
        let slice_u64: &mut [u64] =
            bytemuck::cast_slice_mut(&mut state_buf[som_off..som_off + total_u64 * 8]);
        let (cur_som, active_words) = slice_u64.split_at_mut(sc);
        let mut sslice = SomStateSlice {
            cur_som,
            active_words,
        };
        init_som_state(&mut sslice);
        som_off += (total_u64 * 8).next_multiple_of(8);
    }

    if !already_zeroed && rose.lkey_count > 0 {
        let l_layout = MmBitLayout::new(rose.lkey_count);
        let loff = rose.lvec_state_off as usize;
        MmBitMut::new(l_layout, &mut state_buf[loff..loff + l_layout.byte_len()]).clear_all();
    }
}

fn extract_leftfix_window_cross(
    history: &[u8],
    chunk: &[u8],
    base_offset: u64,
    anchor_start_abs: u64,
    desired_start: u64,
    out_buf: &mut [u8; 128],
) -> usize {
    let mut written = 0usize;
    if desired_start < base_offset {
        let hist_end = anchor_start_abs.min(base_offset);
        let back_start = (base_offset - desired_start) as usize;
        let back_end = (base_offset - hist_end) as usize;
        let h_slice = &history[history.len() - back_start..history.len() - back_end];
        out_buf[..h_slice.len()].copy_from_slice(h_slice);
        written += h_slice.len();
    }
    if anchor_start_abs > base_offset {
        let c_start = desired_start.saturating_sub(base_offset) as usize;
        let c_end = (anchor_start_abs - base_offset) as usize;
        let c_slice = &chunk[c_start..c_end];
        out_buf[written..written + c_slice.len()].copy_from_slice(c_slice);
        written += c_slice.len();
    }
    written
}

fn check_contiguous_lookbehind(
    clb: &ContiguousLookbehind,
    history: &[u8],
    chunk: &[u8],
    base_offset: u64,
    abs_to: u64,
    level: SimdLevel,
) -> bool {
    let needed = (clb.back_start as u64) + (clb.min_count as u64);
    if abs_to < needed {
        return false;
    }
    let win_end_abs = abs_to - (clb.back_start as u64);
    let win_start_abs = win_end_abs - (clb.min_count as u64);
    let earliest_avail = base_offset.saturating_sub(history.len() as u64);
    if win_start_abs < earliest_avail {
        return false;
    }
    if clb.has_all_reach != 0 {
        return true;
    }
    if win_start_abs < base_offset {
        let h_end_abs = win_end_abs.min(base_offset);
        let h_from = history.len() - ((base_offset - win_start_abs) as usize);
        let h_to = history.len() - ((base_offset - h_end_abs) as usize);
        if clb
            .inv_truffle
            .find(&history[h_from..h_to], level)
            .is_some()
        {
            return false;
        }
    }
    if win_end_abs > base_offset {
        let c_from = win_start_abs.saturating_sub(base_offset) as usize;
        let c_to = (win_end_abs - base_offset) as usize;
        if clb.inv_truffle.find(&chunk[c_from..c_to], level).is_some() {
            return false;
        }
    }
    true
}

#[inline(always)]
fn can_stop_single_rep(auto: &AutomatonHeader, reports: &[PackedReport]) -> bool {
    if auto.single_rep_plus1 == 0 {
        return false;
    }
    let rep = &reports[(auto.single_rep_plus1 - 1) as usize];
    (rep.flags & PACKED_REPORT_EXTERNAL) != 0
        && (rep.flags & PACKED_REPORT_SOM_LEFT) == 0
        && (rep.flags & crate::common::report::PACKED_REPORT_ENTROPY_BOUNDS) == 0
        && rep.ekey != u32::MAX
        && rep.min_offset == 0
        && rep.max_offset == u64::MAX
        && rep.min_length == 0
        && rep.offset_adjust == 0
}

#[inline(always)]
fn is_single_rep_exhausted(
    auto: &AutomatonHeader,
    reports: &[PackedReport],
    ekey_layout: MmBitLayout,
    exhausted_buf: &[u8],
) -> bool {
    if auto.single_rep_plus1 == 0 || ekey_layout.bit_count() == 0 {
        return false;
    }
    let rep = &reports[(auto.single_rep_plus1 - 1) as usize];
    rep.ekey != u32::MAX && MmBitView::new(ekey_layout, exhausted_buf).contains(rep.ekey)
}

#[allow(clippy::too_many_arguments)]
fn eval_block_suffix_once(
    slab: &AlignedSlab,
    reports: &[PackedReport],
    suf_entry: &SuffixEntry,
    lazy_cache: &mut LazyDfaCache,
    chunk: &[u8],
    start_local: usize,
    level: SimdLevel,
    out_hits: &mut SmallVec<[(ReportId, u64); 4]>,
) {
    let stop_first = can_stop_single_rep(&suf_entry.auto, reports);
    let init_acc = slab.get_slice(suf_entry.init_accept).unwrap();
    for &rep_id in init_acc {
        out_hits.push((rep_id, start_local as u64));
    }
    if start_local >= chunk.len() {
        let init_eod = slab.get_slice(suf_entry.init_eod).unwrap();
        for &rep_id in init_eod {
            out_hits.push((rep_id, start_local as u64));
        }
    }
    if stop_first
        && out_hits
            .iter()
            .any(|&(r, _)| r.0 + 1 == suf_entry.auto.single_rep_plus1)
    {
        return;
    }
    if suf_entry.has_auto != 0 {
        let (rem, rem_eod) = if start_local <= chunk.len() {
            let max_end = if suf_entry.max_span == u32::MAX {
                chunk.len()
            } else {
                start_local
                    .saturating_add(suf_entry.max_span as usize)
                    .min(chunk.len())
            };
            (&chunk[start_local..max_end], max_end == chunk.len())
        } else {
            (&[][..], true)
        };
        exec_automaton_slice_cached(
            slab,
            &suf_entry.auto,
            lazy_cache,
            rem,
            true,
            rem_eod,
            level,
            &mut |rep_id, rel_end| {
                out_hits.push((rep_id, (start_local + rel_end) as u64));
                !stop_first
            },
        );
    }
}

#[inline(always)]
fn try_spawn_suffix(
    suffixes: &[SuffixEntry],
    spawned_suffixes: &mut Vec<(usize, u32)>,
    chunk: &[u8],
    is_eod: bool,
    start_local: usize,
    suf_idx: u32,
) {
    let se = &suffixes[suf_idx as usize];
    if se.can_skip_first != 0 {
        if start_local < chunk.len() {
            if !se.start_reach.contains(chunk[start_local]) {
                return;
            }
        } else if is_eod {
            return;
        }
    }
    spawned_suffixes.push((start_local, suf_idx));
}

#[inline]
fn ensure_chain_slot(
    c_idx: usize,
    gap_count: usize,
    lbr_slot_map: &mut [u32],
    lbr_active_pool: &mut Vec<LbrGapState>,
    lbr_touched: &mut Vec<u32>,
) -> usize {
    let cur = lbr_slot_map[c_idx];
    if cur != u32::MAX {
        return cur as usize;
    }
    let slot_base = lbr_active_pool.len();
    lbr_slot_map[c_idx] = slot_base as u32;
    lbr_touched.push(c_idx as u32);
    lbr_active_pool.resize(slot_base + gap_count, LbrGapState::empty());
    slot_base
}

#[allow(clippy::too_many_arguments)]
fn handle_role_hit(
    slab: &AlignedSlab,
    reports: &[PackedReport],
    roles: &[RoseRoleEntry],
    contiguous_lbs: &[ContiguousLookbehind],
    suffixes: &[SuffixEntry],
    leftfixes: &[AutomatonHeader],
    lbrs: &[LbrChainHeader],
    lbr_mmbit_layout: MmBitLayout,
    state_buf: &mut [u8],
    suf_lazy_caches: &mut [LazyDfaCache],
    lbr_mm_off: usize,
    lbr_mm_end: usize,
    lbr_slot_map: &mut [u32],
    lbr_active_pool: &mut Vec<LbrGapState>,
    lbr_touched: &mut Vec<u32>,
    tail_overflow: &mut Vec<(u32, u64)>,
    spawned_suffixes: &mut Vec<(usize, u32)>,
    raw_hits: &mut Vec<RawChunkHit>,
    seq_counter: &mut u32,
    active_groups: &mut u64,
    history: &[u8],
    chunk: &[u8],
    base_offset: u64,
    is_eod: bool,
    rep_id: ReportId,
    end_pos: usize,
    match_len: usize,
    level: SimdLevel,
) {
    let rep = &reports[rep_id.0 as usize];
    let abs_to = base_offset + (end_pos as u64) + 1;
    if (rep.flags & PACKED_REPORT_EXTERNAL) != 0 {
        let adj = (abs_to as i64) + (rep.offset_adjust as i64);
        if adj >= 0 {
            let from = abs_to.saturating_sub(match_len as u64);
            raw_hits.push(RawChunkHit {
                effective_to: adj as u64,
                raw_to: abs_to,
                seq: *seq_counter,
                rep_id,
                known_from: Some(from),
            });
            *seq_counter += 1;
        }
        return;
    }

    let role = &roles[rep.role_id as usize];
    match role.kind {
        ROLE_LOOKAROUND_REPORT => {
            let checks = slab.get_slice(role.lookarounds).unwrap();
            let ok = checks.iter().all(|chk| {
                let rel_back = chk.back_offset as usize;
                if rel_back == 0 {
                    if end_pos + 1 < chunk.len() {
                        chk.reach.contains(chunk[end_pos + 1])
                    } else {
                        is_eod && chk.bos_ok != 0
                    }
                } else {
                    let back = match_len + rel_back - 1;
                    let avail = history.len() + end_pos;
                    if avail < back {
                        return chk.bos_ok != 0 && abs_to == back as u64;
                    }
                    let b = if end_pos >= back {
                        chunk[end_pos - back]
                    } else {
                        history[history.len() - (back - end_pos)]
                    };
                    chk.reach.contains(b)
                }
            });
            if ok {
                if role.aux_index != u32::MAX {
                    try_spawn_suffix(
                        suffixes,
                        spawned_suffixes,
                        chunk,
                        is_eod,
                        end_pos + 1,
                        role.aux_index,
                    );
                } else {
                    let ext = &reports[role.ext_report.0 as usize];
                    let adj = (abs_to as i64) + (ext.offset_adjust as i64);
                    if adj >= 0 {
                        raw_hits.push(RawChunkHit {
                            effective_to: adj as u64,
                            raw_to: abs_to,
                            seq: *seq_counter,
                            rep_id: role.ext_report,
                            known_from: None,
                        });
                        *seq_counter += 1;
                    }
                }
            }
        }
        ROLE_CONTIGUOUS_LOOKBEHIND => {
            let clb = &contiguous_lbs[role.target_index as usize];
            if check_contiguous_lookbehind(clb, history, chunk, base_offset, abs_to, level) {
                if role.aux_index != u32::MAX {
                    try_spawn_suffix(
                        suffixes,
                        spawned_suffixes,
                        chunk,
                        is_eod,
                        end_pos + 1,
                        role.aux_index,
                    );
                } else {
                    let ext = &reports[role.ext_report.0 as usize];
                    let adj = (abs_to as i64) + (ext.offset_adjust as i64);
                    if adj >= 0 {
                        raw_hits.push(RawChunkHit {
                            effective_to: adj as u64,
                            raw_to: abs_to,
                            seq: *seq_counter,
                            rep_id: role.ext_report,
                            known_from: None,
                        });
                        *seq_counter += 1;
                    }
                }
            }
        }
        ROLE_SUFFIX_TRIGGER => {
            try_spawn_suffix(
                suffixes,
                spawned_suffixes,
                chunk,
                is_eod,
                end_pos + 1,
                role.target_index,
            );
        }
        ROLE_LBR_STAGE => {
            let c_idx = role.target_index as usize;
            let s_idx = role.stage_or_win as usize;
            let was_active = MmBitView::new(lbr_mmbit_layout, &state_buf[lbr_mm_off..lbr_mm_end])
                .contains(c_idx as u32);
            if !was_active && s_idx > 0 {
                return;
            }
            let chain = &lbrs[c_idx];
            let c_gaps = slab.get_slice(chain.gaps).unwrap();
            if !was_active && !tail_overflow.is_empty() {
                tail_overflow.retain(|&(cid, _)| cid != c_idx as u32);
            }
            let slot_base = ensure_chain_slot(
                c_idx,
                c_gaps.len(),
                lbr_slot_map,
                lbr_active_pool,
                lbr_touched,
            );
            let chain_states = &mut lbr_active_pool[slot_base..slot_base + c_gaps.len()];
            let (fired, still_active) = chain.on_stage_hit(
                c_idx as u32,
                s_idx,
                c_gaps,
                chain_states,
                tail_overflow,
                history,
                chunk,
                base_offset,
                abs_to,
                match_len,
                level,
                &mut |tail_rep, fire_to| {
                    let ext = &reports[tail_rep.0 as usize];
                    let adj = (fire_to as i64) + (ext.offset_adjust as i64);
                    if adj >= 0 {
                        raw_hits.push(RawChunkHit {
                            effective_to: adj as u64,
                            raw_to: fire_to,
                            seq: *seq_counter,
                            rep_id: tail_rep,
                            known_from: None,
                        });
                        *seq_counter += 1;
                    }
                },
            );
            if still_active {
                *active_groups |= chain.downstream_groups;
                if !was_active {
                    MmBitMut::new(lbr_mmbit_layout, &mut state_buf[lbr_mm_off..lbr_mm_end])
                        .set(c_idx as u32);
                }
            } else if was_active {
                chain_states.fill(LbrGapState::empty());
                MmBitMut::new(lbr_mmbit_layout, &mut state_buf[lbr_mm_off..lbr_mm_end])
                    .unset(c_idx as u32);
                let mut recomputed = 1u64;
                let view = MmBitView::new(lbr_mmbit_layout, &state_buf[lbr_mm_off..lbr_mm_end]);
                for rem_cid in view.iter_ones() {
                    recomputed |= lbrs[rem_cid as usize].downstream_groups;
                }
                *active_groups = recomputed;
            }
            if fired {
                let ext = &reports[role.ext_report.0 as usize];
                let adj = (abs_to as i64) + (ext.offset_adjust as i64);
                if adj >= 0 {
                    raw_hits.push(RawChunkHit {
                        effective_to: adj as u64,
                        raw_to: abs_to,
                        seq: *seq_counter,
                        rep_id: role.ext_report,
                        known_from: None,
                    });
                    *seq_counter += 1;
                }
            }
        }
        ROLE_LEFTFIX => {
            let mut pre_suf_hits = SmallVec::<[(ReportId, u64); 4]>::new();
            let did_pre_suf =
                is_eod && base_offset == 0 && role.aux_index != u32::MAX && role.stage_or_win > 64;
            if did_pre_suf {
                let s_idx = role.aux_index as usize;
                eval_block_suffix_once(
                    slab,
                    reports,
                    &suffixes[s_idx],
                    &mut suf_lazy_caches[s_idx],
                    chunk,
                    end_pos + 1,
                    level,
                    &mut pre_suf_hits,
                );
                if pre_suf_hits.is_empty() {
                    return;
                }
            }

            let anchor_start_abs = abs_to.saturating_sub(match_len as u64);
            let earliest_avail = base_offset.saturating_sub(history.len() as u64);
            let lf_hdr = &leftfixes[role.target_index as usize];
            let lf_ok = if anchor_start_abs <= earliest_avail {
                check_dfa_accepts_at_end(slab, lf_hdr, &[], anchor_start_abs == 0, level)
            } else {
                let desired_start = if role.stage_or_win == u32::MAX {
                    earliest_avail
                } else {
                    anchor_start_abs
                        .saturating_sub(role.stage_or_win as u64)
                        .max(earliest_avail)
                };
                let anchored_zero = desired_start == 0;
                if desired_start >= base_offset {
                    let c_start = (desired_start - base_offset) as usize;
                    let c_end = (anchor_start_abs - base_offset) as usize;
                    check_dfa_accepts_at_end(
                        slab,
                        lf_hdr,
                        &chunk[c_start..c_end],
                        anchored_zero,
                        level,
                    )
                } else {
                    let mut win_buf = [0u8; 128];
                    let win_len = extract_leftfix_window_cross(
                        history,
                        chunk,
                        base_offset,
                        anchor_start_abs,
                        desired_start,
                        &mut win_buf,
                    );
                    check_dfa_accepts_at_end(
                        slab,
                        lf_hdr,
                        &win_buf[..win_len],
                        anchored_zero,
                        level,
                    )
                }
            };

            if lf_ok {
                if did_pre_suf {
                    for (s_rep, fire_to) in pre_suf_hits {
                        let ext = &reports[s_rep.0 as usize];
                        if (ext.flags & PACKED_REPORT_EXTERNAL) != 0 {
                            let adj = (fire_to as i64) + (ext.offset_adjust as i64);
                            if adj >= 0 {
                                raw_hits.push(RawChunkHit {
                                    effective_to: adj as u64,
                                    raw_to: fire_to,
                                    seq: *seq_counter,
                                    rep_id: s_rep,
                                    known_from: None,
                                });
                                *seq_counter += 1;
                            }
                        }
                    }
                } else if role.aux_index != u32::MAX {
                    try_spawn_suffix(
                        suffixes,
                        spawned_suffixes,
                        chunk,
                        is_eod,
                        end_pos + 1,
                        role.aux_index,
                    );
                } else {
                    let ext = &reports[role.ext_report.0 as usize];
                    let adj = (abs_to as i64) + (ext.offset_adjust as i64);
                    if adj >= 0 {
                        raw_hits.push(RawChunkHit {
                            effective_to: adj as u64,
                            raw_to: abs_to,
                            seq: *seq_counter,
                            rep_id: role.ext_report,
                            known_from: None,
                        });
                        *seq_counter += 1;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_rose_chunk<F>(
    slab: &AlignedSlab,
    rose: &RoseHeader,
    state_buf: &mut [u8],
    active_lbr_bytes: &mut Vec<u8>,
    active_suffixes: &mut Vec<ActiveSuffix>,
    tail_overflow: &mut Vec<(u32, u64)>,
    lbr_slot_map: &mut Vec<u32>,
    lbr_active_pool: &mut Vec<LbrGapState>,
    lbr_touched: &mut Vec<u32>,
    raw_hits: &mut Vec<RawChunkHit>,
    spawned_suffixes: &mut Vec<(usize, u32)>,
    rose_lazy_caches: &mut Vec<LazyDfaCache>,
    auto_scratch: &mut [u8],
    som_scratch: &mut [u64],
    history: &[u8],
    chunk: &[u8],
    base_offset: u64,
    is_eod: bool,
    horizon_max_dist: Option<u64>,
    level: SimdLevel,
    deliverer: &mut ReportDeliverer<'_, F>,
) -> bool
where
    F: FnMut(crate::api::MatchEvent) -> crate::api::ScanControl,
{
    let reports = deliverer.reports;
    let roles = if rose.roles.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.roles).unwrap()
    };
    let contiguous_lbs = if rose.contiguous_lookbehinds.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.contiguous_lookbehinds).unwrap()
    };
    let anch_runs = if rose.anchored_char_runs.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.anchored_char_runs).unwrap()
    };
    let anch_autos = if rose.anchored_autos.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.anchored_autos).unwrap()
    };
    let suffixes = if rose.suffixes.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.suffixes).unwrap()
    };
    let leftfixes = if rose.leftfixes.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.leftfixes).unwrap()
    };
    let lbrs = if rose.lbr_chains.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.lbr_chains).unwrap()
    };
    let outfixes = if rose.outfixes.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.outfixes).unwrap()
    };
    let som_engines = if rose.som_engines.is_empty() {
        &[][..]
    } else {
        slab.get_slice(rose.som_engines).unwrap()
    };

    let total_lazy_slots = outfixes.len() + suffixes.len() + anch_autos.len();
    if rose_lazy_caches.len() < total_lazy_slots {
        rose_lazy_caches.resize_with(total_lazy_slots, LazyDfaCache::default);
    }
    let (outfix_lazy_caches, rem_lazy_caches) =
        rose_lazy_caches[..total_lazy_slots].split_at_mut(outfixes.len());
    let (suffix_lazy_caches, anch_lazy_caches) = rem_lazy_caches.split_at_mut(suffixes.len());

    if lbr_slot_map.len() < lbrs.len() {
        lbr_slot_map.resize(lbrs.len(), u32::MAX);
    }
    lbr_active_pool.clear();
    lbr_touched.clear();

    raw_hits.clear();
    spawned_suffixes.clear();
    let mut seq_counter = 0u32;

    let push_ext_hit = |hits: &mut Vec<RawChunkHit>,
                        seq: &mut u32,
                        rep_id: ReportId,
                        raw_to: u64,
                        known_from: Option<u64>| {
        let rep = &reports[rep_id.0 as usize];
        if (rep.flags & PACKED_REPORT_EXTERNAL) == 0 {
            return;
        }
        let adj = (raw_to as i64) + (rep.offset_adjust as i64);
        if adj < 0 {
            return;
        }
        hits.push(RawChunkHit {
            effective_to: adj as u64,
            raw_to,
            seq: *seq,
            rep_id,
            known_from,
        });
        *seq += 1;
    };

    if !rose.sep.is_null() && !chunk.is_empty() {
        let sep_hdr = slab.get_pod(rose.sep).unwrap();
        let ex_opt = if deliverer.ekey_layout.bit_count() > 0 {
            Some((deliverer.ekey_layout, &*deliverer.exhausted_buf))
        } else {
            None
        };
        let mut sep_hits = SmallVec::<[(usize, ReportId); 16]>::new();
        collect_sep_hits(
            slab,
            sep_hdr,
            base_offset,
            chunk,
            ex_opt,
            level,
            &mut sep_hits,
        );
        for (rel_pos, rep_id) in sep_hits {
            let abs_to = base_offset + (rel_pos as u64) + 1;
            push_ext_hit(raw_hits, &mut seq_counter, rep_id, abs_to, Some(abs_to - 1));
        }
    }

    if !active_suffixes.is_empty() && (!chunk.is_empty() || is_eod) {
        let mut write = 0usize;
        for idx in 0..active_suffixes.len() {
            let mut act = std::mem::replace(
                &mut active_suffixes[idx],
                ActiveSuffix {
                    suffix_idx: 0,
                    state_len: 0,
                    pending_zero_eod: false,
                    state_words: SmallVec::new(),
                },
            );
            let suf_entry = &suffixes[act.suffix_idx as usize];
            if act.pending_zero_eod {
                if chunk.is_empty() && is_eod {
                    let init_eod_reps = slab.get_slice(suf_entry.init_eod).unwrap();
                    for &rep_id in init_eod_reps {
                        push_ext_hit(raw_hits, &mut seq_counter, rep_id, base_offset, None);
                    }
                    act.pending_zero_eod = false;
                } else if !chunk.is_empty() {
                    act.pending_zero_eod = false;
                }
            }
            let slen = act.state_len as usize;
            if suf_entry.has_auto != 0 && slen > 0 {
                let sbuf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut act.state_words)[..slen];
                exec_automaton_cached(
                    slab,
                    &suf_entry.auto,
                    &mut suffix_lazy_caches[act.suffix_idx as usize],
                    sbuf,
                    auto_scratch,
                    chunk,
                    is_eod,
                    level,
                    &mut |rep_id, local_end| {
                        push_ext_hit(
                            raw_hits,
                            &mut seq_counter,
                            rep_id,
                            base_offset + local_end as u64,
                            None,
                        );
                        true
                    },
                );
            }
            let dead = act.state_words.iter().all(|&w| w == 0);
            if (!dead || act.pending_zero_eod) && !is_eod {
                if let Some(prev) = active_suffixes[..write].iter_mut().find(|p| {
                    p.suffix_idx == act.suffix_idx
                        && p.state_len == act.state_len
                        && p.state_words == act.state_words
                }) {
                    prev.pending_zero_eod |= act.pending_zero_eod;
                } else {
                    active_suffixes[write] = act;
                    write += 1;
                }
            }
        }
        active_suffixes.truncate(write);
    }

    let g_off = rose.groups_state_off as usize;
    let mut active_groups = u64::from_le_bytes(state_buf[g_off..g_off + 8].try_into().unwrap());

    let lbr_mmbit_layout = MmBitLayout::new(lbrs.len() as u32);
    let lbr_mm_off = rose.lbr_mmbit_off as usize;
    let lbr_mm_end = lbr_mm_off + lbr_mmbit_layout.byte_len();

    if !lbrs.is_empty() && (!chunk.is_empty() || is_eod) && !active_lbr_bytes.is_empty() {
        let view = MmBitView::new(lbr_mmbit_layout, &state_buf[lbr_mm_off..lbr_mm_end]);
        let mut byte_cur = 0usize;
        for c_id in view.iter_ones() {
            let c_usize = c_id as usize;
            let chain = &lbrs[c_usize];
            let p_len = chain.packed_bytes as usize;
            let c_slice = &active_lbr_bytes[byte_cur..byte_cur + p_len];
            byte_cur += p_len;
            let c_gaps = slab.get_slice(chain.gaps).unwrap();
            let slot_base = lbr_active_pool.len();
            lbr_slot_map[c_usize] = slot_base as u32;
            lbr_touched.push(c_id);
            for gspec in c_gaps {
                lbr_active_pool.push(unpack_gap_state(gspec, c_slice, base_offset));
            }
        }
        debug_assert_eq!(byte_cur, active_lbr_bytes.len());
        active_lbr_bytes.clear();
    }

    if (!rose.anchored_hwlm.is_null() || !rose.floating_hwlm.is_null()) && !chunk.is_empty() {
        if !rose.anchored_hwlm.is_null() && base_offset < rose.max_anchored_lit_len as u64 {
            let ahwlm = slab.get_pod(rose.anchored_hwlm).unwrap();
            let rem_anch = (rose.max_anchored_lit_len as u64 - base_offset) as usize;
            let anch_chunk = &chunk[..rem_anch.min(chunk.len())];
            exec_hwlm(
                slab,
                ahwlm,
                history,
                anch_chunk,
                u64::MAX,
                level,
                &mut |rep_id, end_pos, match_len| {
                    let abs_to = base_offset + (end_pos as u64) + 1;
                    if abs_to == match_len as u64 {
                        handle_role_hit(
                            slab,
                            reports,
                            roles,
                            contiguous_lbs,
                            suffixes,
                            leftfixes,
                            lbrs,
                            lbr_mmbit_layout,
                            state_buf,
                            suffix_lazy_caches,
                            lbr_mm_off,
                            lbr_mm_end,
                            lbr_slot_map,
                            lbr_active_pool,
                            lbr_touched,
                            tail_overflow,
                            spawned_suffixes,
                            raw_hits,
                            &mut seq_counter,
                            &mut active_groups,
                            history,
                            chunk,
                            base_offset,
                            is_eod,
                            rep_id,
                            end_pos,
                            match_len,
                            level,
                        );
                    }
                    true
                },
            );
        }

        if !rose.floating_hwlm.is_null() {
            let hwlm = slab.get_pod(rose.floating_hwlm).unwrap();
            let ex_opt = if deliverer.ekey_layout.bit_count() > 0 {
                Some((deliverer.ekey_layout, &mut *deliverer.exhausted_buf))
            } else {
                None
            };
            exec_hwlm_ex(
                slab,
                hwlm,
                history,
                chunk,
                &mut active_groups,
                ex_opt,
                level,
                &mut |rep_id, end_pos, match_len, groups_ref, _ex_slice| {
                    handle_role_hit(
                        slab,
                        reports,
                        roles,
                        contiguous_lbs,
                        suffixes,
                        leftfixes,
                        lbrs,
                        lbr_mmbit_layout,
                        state_buf,
                        suffix_lazy_caches,
                        lbr_mm_off,
                        lbr_mm_end,
                        lbr_slot_map,
                        lbr_active_pool,
                        lbr_touched,
                        tail_overflow,
                        spawned_suffixes,
                        raw_hits,
                        &mut seq_counter,
                        groups_ref,
                        history,
                        chunk,
                        base_offset,
                        is_eod,
                        rep_id,
                        end_pos,
                        match_len,
                        level,
                    );
                    true
                },
            );
        }
    }

    let mut next_groups = rose.initial_groups;
    if !lbrs.is_empty() && (!chunk.is_empty() || is_eod) {
        active_lbr_bytes.clear();
        if !lbr_touched.is_empty() {
            if lbr_touched.len() > 1 {
                lbr_touched.sort_unstable();
            }
            let chunk_end_abs = base_offset + chunk.len() as u64;
            for &c_id in lbr_touched.iter() {
                let c_usize = c_id as usize;
                let slot_base = lbr_slot_map[c_usize] as usize;
                lbr_slot_map[c_usize] = u32::MAX;
                let chain = &lbrs[c_usize];
                if is_eod && chain.has_tail_gap == 0 {
                    continue;
                }
                let c_gaps = slab.get_slice(chain.gaps).unwrap();
                let chain_states = &mut lbr_active_pool[slot_base..slot_base + c_gaps.len()];
                let still_active = chain.advance_chunk_end(
                    c_id,
                    c_gaps,
                    chain_states,
                    tail_overflow,
                    history,
                    chunk,
                    base_offset,
                    chunk_end_abs,
                    is_eod,
                    level,
                    &mut |rep_id, fire_to| {
                        push_ext_hit(raw_hits, &mut seq_counter, rep_id, fire_to, None);
                    },
                );
                if still_active {
                    next_groups |= chain.downstream_groups;
                    if !is_eod {
                        let p_len = chain.packed_bytes as usize;
                        let dst_start = active_lbr_bytes.len();
                        active_lbr_bytes.resize(dst_start + p_len, 0);
                        let dst = &mut active_lbr_bytes[dst_start..dst_start + p_len];
                        for (g_i, gspec) in c_gaps.iter().enumerate() {
                            pack_gap_state(gspec, &chain_states[g_i], dst, chunk_end_abs);
                        }
                    }
                } else {
                    MmBitMut::new(lbr_mmbit_layout, &mut state_buf[lbr_mm_off..lbr_mm_end])
                        .unset(c_id);
                }
            }
            lbr_touched.clear();
            lbr_active_pool.clear();
        }
    } else if !lbrs.is_empty() {
        next_groups = active_groups;
        for &cid in lbr_touched.iter() {
            lbr_slot_map[cid as usize] = u32::MAX;
        }
        lbr_touched.clear();
        lbr_active_pool.clear();
    }

    if !is_eod {
        state_buf[g_off..g_off + 8].copy_from_slice(&next_groups.to_le_bytes());
    }

    if !spawned_suffixes.is_empty() {
        if spawned_suffixes.len() > 1 {
            spawned_suffixes.sort_unstable();
            spawned_suffixes.dedup();
        }
        for &(start_local, suf_idx) in spawned_suffixes.iter() {
            let suf_entry = &suffixes[suf_idx as usize];
            let start_abs = base_offset + (start_local as u64);
            let init_acc = slab.get_slice(suf_entry.init_accept).unwrap();
            for &rep_id in init_acc {
                push_ext_hit(raw_hits, &mut seq_counter, rep_id, start_abs, None);
            }
            let init_eod_reps = slab.get_slice(suf_entry.init_eod).unwrap();
            let mut pending_zero_eod = false;
            if start_local >= chunk.len() && !init_eod_reps.is_empty() {
                if is_eod {
                    for &rep_id in init_eod_reps {
                        push_ext_hit(raw_hits, &mut seq_counter, rep_id, start_abs, None);
                    }
                } else {
                    pending_zero_eod = true;
                }
            }
            if suf_entry.has_auto != 0
                && !is_single_rep_exhausted(
                    &suf_entry.auto,
                    reports,
                    deliverer.ekey_layout,
                    deliverer.exhausted_buf,
                )
            {
                let stop_first = can_stop_single_rep(&suf_entry.auto, reports);
                let (rem, rem_is_eod) = if start_local <= chunk.len() {
                    let max_end = if suf_entry.max_span == u32::MAX {
                        chunk.len()
                    } else {
                        start_local
                            .saturating_add(suf_entry.max_span as usize)
                            .min(chunk.len())
                    };
                    (
                        &chunk[start_local..max_end],
                        is_eod && max_end == chunk.len(),
                    )
                } else {
                    (&[][..], is_eod)
                };
                if is_eod
                    || (suf_entry.max_span != u32::MAX && rem.len() == suf_entry.max_span as usize)
                {
                    exec_automaton_slice_cached(
                        slab,
                        &suf_entry.auto,
                        &mut suffix_lazy_caches[suf_idx as usize],
                        rem,
                        true,
                        rem_is_eod,
                        level,
                        &mut |rep_id, rel_end| {
                            push_ext_hit(
                                raw_hits,
                                &mut seq_counter,
                                rep_id,
                                base_offset + (start_local + rel_end) as u64,
                                None,
                            );
                            !stop_first
                        },
                    );
                } else {
                    let slen = suf_entry.auto.state_bytes as usize;
                    let wlen = slen.div_ceil(8);
                    let mut swords = SmallVec::<[u64; 4]>::from_elem(0u64, wlen);
                    let mut stopped_early = false;
                    {
                        let sbuf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut swords)[..slen];
                        init_automaton_state(slab, &suf_entry.auto, true, sbuf);
                        exec_automaton_cached(
                            slab,
                            &suf_entry.auto,
                            &mut suffix_lazy_caches[suf_idx as usize],
                            sbuf,
                            auto_scratch,
                            rem,
                            false,
                            level,
                            &mut |rep_id, rel_end| {
                                push_ext_hit(
                                    raw_hits,
                                    &mut seq_counter,
                                    rep_id,
                                    base_offset + (start_local + rel_end) as u64,
                                    None,
                                );
                                if stop_first {
                                    stopped_early = true;
                                    false
                                } else {
                                    true
                                }
                            },
                        );
                    }
                    if stopped_early {
                        swords.fill(0);
                        pending_zero_eod = false;
                    }
                    let dead = swords.iter().all(|&w| w == 0);
                    if !dead || pending_zero_eod {
                        if let Some(prev) = active_suffixes.iter_mut().find(|p| {
                            p.suffix_idx == suf_idx
                                && p.state_len == slen as u16
                                && p.state_words == swords
                        }) {
                            prev.pending_zero_eod |= pending_zero_eod;
                        } else {
                            active_suffixes.push(ActiveSuffix {
                                suffix_idx: suf_idx,
                                state_len: slen as u16,
                                pending_zero_eod,
                                state_words: swords,
                            });
                        }
                    }
                }
            } else if pending_zero_eod && !is_eod {
                if let Some(prev) = active_suffixes
                    .iter_mut()
                    .find(|p| p.suffix_idx == suf_idx && p.state_len == 0)
                {
                    prev.pending_zero_eod = true;
                } else {
                    active_suffixes.push(ActiveSuffix {
                        suffix_idx: suf_idx,
                        state_len: 0,
                        pending_zero_eod: true,
                        state_words: SmallVec::new(),
                    });
                }
            }
        }
    }

    if !anch_runs.is_empty() && base_offset == 0 && !chunk.is_empty() {
        for run in anch_runs {
            let min_l = run.min_len as usize;
            if chunk.len() < min_l {
                continue;
            }
            let limit = chunk.len().min(run.max_len as usize);
            let valid_len = if run.has_all_reach != 0 {
                limit
            } else {
                run.inv_truffle
                    .find(&chunk[..limit], level)
                    .unwrap_or(limit)
            };
            for end_len in min_l..=valid_len {
                push_ext_hit(
                    raw_hits,
                    &mut seq_counter,
                    run.report_id,
                    end_len as u64,
                    Some(0),
                );
            }
        }
    }

    if !anch_autos.is_empty() {
        if base_offset == 0 && is_eod {
            for (a_idx, ahdr) in anch_autos.iter().enumerate() {
                if is_single_rep_exhausted(
                    ahdr,
                    reports,
                    deliverer.ekey_layout,
                    deliverer.exhausted_buf,
                ) {
                    continue;
                }
                let stop_first = can_stop_single_rep(ahdr, reports);
                exec_automaton_slice_cached(
                    slab,
                    ahdr,
                    &mut anch_lazy_caches[a_idx],
                    chunk,
                    true,
                    true,
                    level,
                    &mut |rep_id, local_end| {
                        push_ext_hit(
                            raw_hits,
                            &mut seq_counter,
                            rep_id,
                            local_end as u64,
                            Some(0),
                        );
                        !stop_first
                    },
                );
            }
        } else {
            let a_layout = MmBitLayout::new(anch_autos.len() as u32);
            let m_off = rose.anch_mmbit_off as usize;
            let m_end = m_off + a_layout.byte_len();
            let a_view = MmBitView::new(a_layout, &state_buf[m_off..m_end]);
            if a_view.any() {
                let active_anch: SmallVec<[u32; 16]> = a_view.iter_ones().collect();
                for a_idx in active_anch {
                    let mut cur_off = rose.anchored_state_off as usize;
                    for prev_hdr in anch_autos.iter().take(a_idx as usize) {
                        cur_off = (cur_off + prev_hdr.state_bytes as usize).next_multiple_of(8);
                    }
                    let ahdr = &anch_autos[a_idx as usize];
                    let slen = ahdr.state_bytes as usize;
                    let stop_first = can_stop_single_rep(ahdr, reports);
                    let mut stopped_early = false;
                    exec_automaton_cached(
                        slab,
                        ahdr,
                        &mut anch_lazy_caches[a_idx as usize],
                        &mut state_buf[cur_off..cur_off + slen],
                        auto_scratch,
                        chunk,
                        is_eod,
                        level,
                        &mut |rep_id, local_end| {
                            push_ext_hit(
                                raw_hits,
                                &mut seq_counter,
                                rep_id,
                                base_offset + local_end as u64,
                                Some(0),
                            );
                            if stop_first {
                                stopped_early = true;
                                false
                            } else {
                                true
                            }
                        },
                    );
                    if stopped_early {
                        state_buf[cur_off..cur_off + slen].fill(0);
                    }
                    if state_buf[cur_off..cur_off + slen].iter().all(|&b| b == 0) {
                        MmBitMut::new(a_layout, &mut state_buf[m_off..m_end]).unset(a_idx);
                    }
                }
            }
        }
    }

    let mut cur_out_off = rose.outfix_state_off as usize;
    for (out_idx, out_hdr) in outfixes.iter().enumerate() {
        let slen = out_hdr.state_bytes as usize;
        if is_single_rep_exhausted(
            out_hdr,
            reports,
            deliverer.ekey_layout,
            deliverer.exhausted_buf,
        ) {
            cur_out_off = (cur_out_off + slen).next_multiple_of(8);
            continue;
        }
        let stop_first = can_stop_single_rep(out_hdr, reports);
        if base_offset == 0 && is_eod {
            exec_automaton_slice_cached(
                slab,
                out_hdr,
                &mut outfix_lazy_caches[out_idx],
                chunk,
                true,
                true,
                level,
                &mut |rep_id, local_end| {
                    push_ext_hit(
                        raw_hits,
                        &mut seq_counter,
                        rep_id,
                        base_offset + local_end as u64,
                        None,
                    );
                    !stop_first
                },
            );
        } else {
            let sbuf = &mut state_buf[cur_out_off..cur_out_off + slen];
            if sbuf.iter().any(|&b| b != 0) || is_eod {
                let mut stopped_early = false;
                exec_automaton_cached(
                    slab,
                    out_hdr,
                    &mut outfix_lazy_caches[out_idx],
                    sbuf,
                    auto_scratch,
                    chunk,
                    is_eod,
                    level,
                    &mut |rep_id, local_end| {
                        push_ext_hit(
                            raw_hits,
                            &mut seq_counter,
                            rep_id,
                            base_offset + local_end as u64,
                            None,
                        );
                        if stop_first {
                            stopped_early = true;
                            false
                        } else {
                            true
                        }
                    },
                );
                if stopped_early {
                    sbuf.fill(0);
                }
            }
        }
        cur_out_off = (cur_out_off + slen).next_multiple_of(8);
    }

    let mut cur_som_off = rose.som_state_off as usize;
    for shdr in som_engines {
        let sc = shdr.state_count as usize;
        let wc = shdr.word_count as usize;
        let total_u64 = sc + wc;
        let slice_u64: &mut [u64] =
            bytemuck::cast_slice_mut(&mut state_buf[cur_som_off..cur_som_off + total_u64 * 8]);
        let (cur_som, active_words) = slice_u64.split_at_mut(sc);
        let mut sslice = SomStateSlice {
            cur_som,
            active_words,
        };
        let (next_som, next_words) = som_scratch[..total_u64].split_at_mut(sc);
        exec_som_automaton(
            slab,
            shdr,
            &mut sslice,
            next_som,
            next_words,
            chunk,
            base_offset,
            is_eod,
            horizon_max_dist,
            level,
            &mut |rep_id, som_from, abs_end| {
                push_ext_hit(raw_hits, &mut seq_counter, rep_id, abs_end, Some(som_from));
                true
            },
        );
        cur_som_off += (total_u64 * 8).next_multiple_of(8);
    }

    if raw_hits.is_empty() && (!is_eod || rose.vacuous_combs.is_empty()) {
        return true;
    }

    if raw_hits.len() > 1 {
        raw_hits.sort_by_key(|h| (h.effective_to, h.seq));
    }

    if rose.lkey_count == 0 && (!is_eod || rose.vacuous_combs.is_empty()) {
        for &hit in raw_hits.iter() {
            if !deliverer.deliver(hit.rep_id, hit.raw_to, hit.known_from) {
                return false;
            }
        }
        return true;
    }

    let lprog = slab.get_slice(rose.logical_prog).unwrap();
    let combs = slab.get_slice(rose.combinations).unwrap();
    let llinks = slab.get_slice(rose.logical_links).unwrap();
    let cpool = slab.get_slice(rose.comb_subscriber_pool).unwrap();
    let l_layout = MmBitLayout::new(rose.lkey_count);
    let lvec_off = rose.lvec_state_off as usize;
    let lvec_end = lvec_off + l_layout.byte_len();

    for &hit in raw_hits.iter() {
        let rep = &reports[hit.rep_id.0 as usize];
        if !deliver_with_logical(
            deliverer,
            hit.rep_id,
            hit.raw_to,
            hit.known_from,
            rep.pattern_id,
            rose.lkey_count,
            l_layout,
            &mut state_buf[lvec_off..lvec_end],
            llinks,
            cpool,
            combs,
            lprog,
        ) {
            return false;
        }
    }

    if is_eod {
        let vcombs = slab.get_slice(rose.vacuous_combs).unwrap();
        let eod_offset = base_offset + chunk.len() as u64;
        for &c_idx in vcombs {
            let cdef = &combs[c_idx as usize];
            let pslice =
                &lprog[cdef.prog_start as usize..(cdef.prog_start + cdef.prog_len) as usize];
            let matched = if rose.lkey_count > 0 {
                let lview = MmBitView::new(l_layout, &state_buf[lvec_off..lvec_end]);
                eval_logical_rpn(pslice, Some(&lview))
            } else {
                eval_logical_rpn(pslice, None)
            };
            if matched && !deliverer.deliver(cdef.report_id, eod_offset, Some(0)) {
                return false;
            }
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn deliver_with_logical<F>(
    deliverer: &mut ReportDeliverer<'_, F>,
    rep_id: ReportId,
    raw_to: u64,
    known_from: Option<u64>,
    pattern_id: u32,
    lkey_count: u32,
    l_layout: MmBitLayout,
    lvec_bytes: &mut [u8],
    llinks: &[PatternLogicalLink],
    cpool: &[u32],
    combs: &[CombinationDef],
    lprog: &[LogicalElem],
) -> bool
where
    F: FnMut(crate::api::MatchEvent) -> crate::api::ScanControl,
{
    let (cont, fired_to) = deliverer.deliver_status(rep_id, raw_to, known_from);
    if !cont {
        return false;
    }
    let Some(effective_to) = fired_to else {
        return true;
    };

    if lkey_count > 0
        && let Ok(link_idx) = llinks.binary_search_by_key(&pattern_id, |l| l.pattern_id)
    {
        let link = &llinks[link_idx];
        MmBitMut::new(l_layout, lvec_bytes).set(link.lkey);
        let st = link.comb_start as usize;
        for &c_idx in &cpool[st..st + link.comb_len as usize] {
            let cdef = &combs[c_idx as usize];
            let pslice =
                &lprog[cdef.prog_start as usize..(cdef.prog_start + cdef.prog_len) as usize];
            let matched = {
                let lview = MmBitView::new(l_layout, lvec_bytes);
                eval_logical_rpn(pslice, Some(&lview))
            };
            if matched {
                let c_pat_id = deliverer.reports[cdef.report_id.0 as usize].pattern_id;
                if !deliver_with_logical(
                    deliverer,
                    cdef.report_id,
                    effective_to,
                    Some(0),
                    c_pat_id,
                    lkey_count,
                    l_layout,
                    lvec_bytes,
                    llinks,
                    cpool,
                    combs,
                    lprog,
                ) {
                    return false;
                }
            }
        }
    }
    true
}
