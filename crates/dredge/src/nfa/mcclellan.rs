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
