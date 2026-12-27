use crate::common::{
    AlignedSlab, ByteClassMap, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel, SliceOffset,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::StateReportRange;
use bytemuck::{Pod, Zeroable};

pub const SOM_INACTIVE: u64 = u64::MAX;
pub const SOM_PAST_HORIZON: u64 = !0u64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SomAutomatonHeader {
    pub classes: ByteClassMap,
    pub state_count: u32,
    pub word_count: u32,
    pub reach_masks: SliceOffset<u64>,
    pub succ_ranges: SliceOffset<[u32; 2]>,
    pub succ_pool: SliceOffset<u32>,
    pub anchored_entries: SliceOffset<u32>,
    pub unanchored_entries: SliceOffset<u32>,
    pub som_reset_states: SliceOffset<u8>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub unanchored_accel: Offset<AccelScheme>,
    pub pad: u32,
}

pub fn compile_som_automaton(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    som_reset_flags: &[bool],
) -> Offset<SomAutomatonHeader> {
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

    let mut succ_ranges = Vec::with_capacity(state_count);
    let mut succ_pool = Vec::new();
    let mut state_reports = Vec::with_capacity(state_count);
    let mut report_pool = Vec::new();
    let mut som_resets = vec![0u8; state_count];

    for s in 0..state_count {
        let vert = &ng.vertices[NG_NUM_SPECIALS + s];
        let s_start = succ_pool.len() as u32;
        for &dst in &vert.succs {
            if dst >= NG_NUM_SPECIALS {
                succ_pool.push((dst - NG_NUM_SPECIALS) as u32);
            }
        }
        let s_len = (succ_pool.len() as u32) - s_start;
        succ_ranges.push([s_start, s_len]);

        if som_reset_flags
            .get(NG_NUM_SPECIALS + s)
            .copied()
            .unwrap_or(false)
        {
            som_resets[s] = 1;
        }

        let acc_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&vert.accept_reports);
        let acc_len = (report_pool.len() as u32) - acc_start;

        let eod_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&vert.eod_reports);
        let eod_len = (report_pool.len() as u32) - eod_start;

        state_reports.push(StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        });
    }

    let mut anchored_entries = Vec::new();
    for &dst in &ng.vertices[NG_START].succs {
        if dst >= NG_NUM_SPECIALS {
            anchored_entries.push((dst - NG_NUM_SPECIALS) as u32);
        }
    }

    let mut unanchored_entries = Vec::new();
    let mut unanch_reach = CharReach::empty();
    for &dst in &ng.vertices[NG_START_DS].succs {
        if dst >= NG_NUM_SPECIALS {
            unanchored_entries.push((dst - NG_NUM_SPECIALS) as u32);
            unanch_reach |= ng.vertices[dst].reach;
        }
    }

    let accel = if unanch_reach.is_empty() {
        AccelScheme::none()
    } else {
        AccelScheme::from_exit_reach(&unanch_reach)
    };
    let accel_off = builder.push_pod(&accel);

    let rm_off = builder.push_slice(&reach_masks);
    let sr_rng_off = builder.push_slice(&succ_ranges);
    let sp_off = builder.push_slice(&succ_pool);
    let ae_off = builder.push_slice(&anchored_entries);
    let ue_off = builder.push_slice(&unanchored_entries);
    let rst_off = builder.push_slice(&som_resets);
    let srep_off = builder.push_slice(&state_reports);
    let rpool_off = builder.push_slice(&report_pool);

    builder.push_pod(&SomAutomatonHeader {
        classes,
        state_count: state_count as u32,
        word_count: word_count as u32,
        reach_masks: rm_off,
        succ_ranges: sr_rng_off,
        succ_pool: sp_off,
        anchored_entries: ae_off,
        unanchored_entries: ue_off,
        som_reset_states: rst_off,
        state_reports: srep_off,
        report_pool: rpool_off,
        unanchored_accel: accel_off,
        pad: 0,
    })
}

pub struct SomStateSlice<'a> {
    pub cur_som: &'a mut [u64],
    pub active_words: &'a mut [u64],
}

pub fn init_som_state(state: &mut SomStateSlice<'_>) {
    state.cur_som.fill(SOM_INACTIVE);
    state.active_words.fill(0);
}

pub fn exec_som_automaton<F>(
    slab: &AlignedSlab,
    hdr: &SomAutomatonHeader,
    state: &mut SomStateSlice<'_>,
    next_som: &mut [u64],
    next_words: &mut [u64],
    buf: &[u8],
    base_offset: u64,
    is_eod: bool,
    horizon_max_dist: Option<u64>,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, u64, u64) -> bool,
{
    let sc = hdr.state_count as usize;
    let wc = hdr.word_count as usize;
    if sc == 0 {
        return true;
    }

    let reach_masks = slab.get_slice(hdr.reach_masks).unwrap();
    let succ_ranges = slab.get_slice(hdr.succ_ranges).unwrap();
    let succ_pool = slab.get_slice(hdr.succ_pool).unwrap();
    let anch_entries = slab.get_slice(hdr.anchored_entries).unwrap();
    let unanch_entries = slab.get_slice(hdr.unanchored_entries).unwrap();
    let som_resets = slab.get_slice(hdr.som_reset_states).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let rpool = slab.get_slice(hdr.report_pool).unwrap();
    let accel = slab.get_pod(hdr.unanchored_accel).unwrap();

    let mut pos = 0usize;
    let len = buf.len();

    while pos < len {
        let abs_byte_offset = base_offset + (pos as u64);
        let any_active = state.active_words[..wc].iter().any(|&w| w != 0);

        if !any_active && abs_byte_offset > 0 && accel.is_active() {
            pos = accel.accelerate(buf, pos, level);
            if pos >= len {
                break;
            }
        }

        let abs_byte_offset = base_offset + (pos as u64);
        let cls = hdr.classes.classify(buf[pos]);
        let cls_reach = &reach_masks[cls * wc..(cls + 1) * wc];

        next_som[..sc].fill(SOM_INACTIVE);
        next_words[..wc].fill(0);

        if abs_byte_offset == 0 {
            for &entry in anch_entries {
                let s = entry as usize;
                if (cls_reach[s >> 6] & (1u64 << (s & 63))) != 0 {
                    next_som[s] = 0;
                    next_words[s >> 6] |= 1u64 << (s & 63);
                }
            }
        }

        for &entry in unanch_entries {
            let s = entry as usize;
            if (cls_reach[s >> 6] & (1u64 << (s & 63))) != 0 && abs_byte_offset < next_som[s] {
                next_som[s] = abs_byte_offset;
                next_words[s >> 6] |= 1u64 << (s & 63);
            }
        }

        for w in 0..wc {
            let mut active = state.active_words[w];
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let u = w * 64 + bit;
                let prop_som = if som_resets[u] != 0 {
                    abs_byte_offset
                } else {
                    state.cur_som[u]
                };
                let [st, slen] = succ_ranges[u];
                for &dst in &succ_pool[st as usize..(st + slen) as usize] {
                    let v = dst as usize;
                    if (cls_reach[v >> 6] & (1u64 << (v & 63))) != 0 && prop_som < next_som[v] {
                        next_som[v] = prop_som;
                        next_words[v >> 6] |= 1u64 << (v & 63);
                    }
                }
            }
        }

        state.cur_som[..sc].copy_from_slice(&next_som[..sc]);
        state.active_words[..wc].copy_from_slice(&next_words[..wc]);
        pos += 1;
        let match_end = base_offset + (pos as u64);

        for w in 0..wc {
            let mut active = state.active_words[w];
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = w * 64 + bit;
                let sr = sr_table[s];
                if sr.accept_len > 0 {
                    let raw_from = state.cur_som[s];
                    let reported_from = if let Some(hmax) = horizon_max_dist
                        && match_end.saturating_sub(raw_from) > hmax
                    {
                        SOM_PAST_HORIZON
                    } else {
                        raw_from
                    };
                    let st = sr.accept_start as usize;
                    for &rep in &rpool[st..st + sr.accept_len as usize] {
                        if !on_report(rep, reported_from, match_end) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    if is_eod {
        let match_end = base_offset + (len as u64);
        for w in 0..wc {
            let mut active = state.active_words[w];
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = w * 64 + bit;
                let sr = sr_table[s];
                if sr.eod_len > 0 {
                    let raw_from = state.cur_som[s];
                    let reported_from = if let Some(hmax) = horizon_max_dist
                        && match_end.saturating_sub(raw_from) > hmax
                    {
                        SOM_PAST_HORIZON
                    } else {
                        raw_from
                    };
                    let st = sr.eod_start as usize;
                    for &rep in &rpool[st..st + sr.eod_len as usize] {
                        if !on_report(rep, reported_from, match_end) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    true
}
