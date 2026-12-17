pub mod accel;
pub mod csa;
pub mod hyperflex;
pub mod lbr;
pub mod limex;
pub mod mcclellan;
pub mod sheng;

use crate::common::{
    AlignedSlab, AutomatonBackend, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel,
};
use crate::compile::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph};
use crate::nfa::csa::{
    CsaHeader, check_csa_accepts_at_end, exec_csa, exec_csa_slice, has_beneficial_csa_chain,
    init_csa_state, try_compile_csa,
};
use crate::nfa::hyperflex::{
    HyperflexHeader, check_hyperflex_accepts_at_end, exec_hyperflex, try_compile_hyperflex_from_raw,
};
use crate::nfa::limex::{
    LazyDfaCache, LimExHeader, check_limex_accepts_at_end, compile_limex, exec_lazy_dfa_slice,
    exec_lazy_dfa_stream, exec_limex,
};
use crate::nfa::mcclellan::{
    McClellanHeader, compile_mcclellan_from_raw, determinize_ng, determinize_ng_minimized,
    exec_mcclellan,
};
use crate::nfa::sheng::{
    SHENG16_ACCEPT_FLAG, SHENG16_STATE_MASK, SHENG64_ACCEPT_FLAG, SHENG64_STATE_MASK,
    Sheng64Header, ShengHeader, compile_sheng_from_raw, compile_sheng64_from_raw, exec_sheng,
    exec_sheng64,
};
use bytemuck::{Pod, Zeroable};
use dredge_simd::vermicelli_find_byte;

pub const AUTO_SHENG: u8 = 1;
pub const AUTO_MCCLELLAN: u8 = 2;
pub const AUTO_LIMEX: u8 = 3;
pub const AUTO_SHENG64: u8 = 4;
pub const AUTO_HYPERFLEX: u8 = 5;
pub const AUTO_CSA: u8 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AutomatonHeader {
    pub kind: u8,
    pub has_req_byte: u8,
    pub req_byte: u8,
    pub req_caseless: u8,
    pub state_bytes: u32,
    pub scratch_bytes: u16,
    pub eod_tail_len: u16,
    pub engine_offset: u32,
    pub single_rep_plus1: u32,
}

pub(crate) fn find_single_report_plus1(ng: &NgGraph) -> u32 {
    let mut found: Option<ReportId> = None;
    for v in &ng.vertices {
        for &r in v.accept_reports.iter().chain(v.eod_reports.iter()) {
            match found {
                None => found = Some(r),
                Some(prev) if prev == r => {}
                Some(_) => return 0,
            }
        }
    }
    found.map_or(0, |r| r.0.saturating_add(1))
}

pub(crate) fn find_unanchored_eod_tail_len(ng: &NgGraph) -> u16 {
    if !ng.chains.is_empty()
        || !ng.vertices[NG_START].succs.is_empty()
        || !ng.vertices[NG_START].accept_reports.is_empty()
        || !ng.vertices[NG_START].eod_reports.is_empty()
        || !ng.vertices[NG_START_DS].accept_reports.is_empty()
        || !ng.vertices[NG_START_DS].eod_reports.is_empty()
        || !ng.vertices[NG_START_DS].succs.contains(&NG_START_DS)
        || ng.vertices[NG_START_DS].reach.count() != 256
    {
        return 0;
    }
    let n = ng.vertices.len();
    if n <= NG_NUM_SPECIALS || n > 1024 {
        return 0;
    }
    let mut any_eod = false;
    let mut indeg = vec![0u32; n];
    for (v, vert) in ng.vertices.iter().enumerate().skip(NG_NUM_SPECIALS) {
        if !vert.accept_reports.is_empty() {
            return 0;
        }
        if !vert.eod_reports.is_empty() {
            any_eod = true;
        }
        for &ui in &vert.succs {
            if ui >= NG_NUM_SPECIALS {
                if ui == v {
                    return 0;
                }
                indeg[ui] += 1;
            }
        }
    }
    if !any_eod {
        return 0;
    }
    let mut dist = vec![0u32; n];
    for &ui in &ng.vertices[NG_START_DS].succs {
        if ui >= NG_NUM_SPECIALS {
            dist[ui] = 1;
        }
    }
    let mut queue = Vec::with_capacity(n - NG_NUM_SPECIALS);
    for (v, &deg) in indeg.iter().enumerate().skip(NG_NUM_SPECIALS) {
        if deg == 0 {
            queue.push(v);
        }
    }
    let mut visited = 0usize;
    let mut max_d = 0u32;
    while let Some(v) = queue.pop() {
        visited += 1;
        let dv = dist[v];
        if dv > 0 && !ng.vertices[v].eod_reports.is_empty() {
            max_d = max_d.max(dv);
        }
        for &ui in &ng.vertices[v].succs {
            if ui >= NG_NUM_SPECIALS {
                if dv > 0 {
                    dist[ui] = dist[ui].max(dv + 1);
                }
                indeg[ui] -= 1;
                if indeg[ui] == 0 {
                    queue.push(ui);
                }
            }
        }
    }
    if visited != n - NG_NUM_SPECIALS || max_d == 0 || max_d > 4096 {
        return 0;
    }
    max_d as u16
}

pub(crate) fn find_eod_free_required_accept_byte(ng: &NgGraph) -> (u8, u8, u8) {
    if ng.matches_empty() {
        return (0, 0, 0);
    }
    let mut union_reach = CharReach::empty();
    let mut any = false;
    for v in ng.vertices.iter().skip(NG_NUM_SPECIALS) {
        if !v.eod_reports.is_empty() {
            return (0, 0, 0);
        }
        if !v.accept_reports.is_empty() {
            union_reach |= v.reach;
            any = true;
        }
    }
    if !any {
        return (0, 0, 0);
    }
    if union_reach.count() == 1 {
        (1, union_reach.first_byte().unwrap(), 0)
    } else if union_reach.is_caseless_pair() {
        (1, union_reach.first_byte().unwrap(), 1)
    } else {
        (0, 0, 0)
    }
}

pub fn compile_automaton(builder: &mut BytecodeBuilder, ng: &NgGraph) -> Offset<AutomatonHeader> {
    compile_automaton_inner(builder, ng, 2048, 16, false)
}

pub fn compile_automaton_with_limit(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    max_states: usize,
) -> Offset<AutomatonHeader> {
    compile_automaton_inner(builder, ng, max_states, 32, false)
}

pub fn compile_automaton_fast_scan(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    max_states: usize,
) -> Offset<AutomatonHeader> {
    compile_automaton_inner(builder, ng, max_states, 64, true)
}

pub fn compile_automaton_root(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
) -> Offset<AutomatonHeader> {
    compile_automaton_inner(builder, ng, 4096, 64, true)
}

pub(crate) fn compile_automaton_from_raw(
    builder: &mut BytecodeBuilder,
    raw: crate::nfa::mcclellan::RawDfa,
    allow_direct: bool,
    single_rep_plus1: u32,
) -> Offset<AutomatonHeader> {
    compile_automaton_from_raw_with_meta(
        builder,
        raw,
        allow_direct,
        0,
        0,
        0,
        0,
        single_rep_plus1,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_automaton_from_raw_with_meta(
    builder: &mut BytecodeBuilder,
    raw: crate::nfa::mcclellan::RawDfa,
    allow_direct: bool,
    has_req_byte: u8,
    req_byte: u8,
    req_caseless: u8,
    eod_tail_len: u16,
    single_rep_plus1: u32,
    already_minimized: bool,
) -> Offset<AutomatonHeader> {
    let min_raw = if already_minimized {
        raw
    } else {
        crate::nfa::mcclellan::minimize_raw_dfa(raw)
    };
    let auto_backend = builder.automaton_backend();
    if auto_backend != AutomatonBackend::Legacy {
        let force_hf = auto_backend == AutomatonBackend::Hyperflex;
        if let Some(off) = try_compile_hyperflex_from_raw(builder, &min_raw, allow_direct, force_hf)
        {
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_HYPERFLEX,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes: 2,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
    } else if min_raw.transitions.len() <= 16 {
        let off = compile_sheng_from_raw(builder, &min_raw);
        return builder.push_pod(&AutomatonHeader {
            kind: AUTO_SHENG,
            has_req_byte,
            req_byte,
            req_caseless,
            state_bytes: 1,
            scratch_bytes: 0,
            eod_tail_len,
            engine_offset: off.raw_offset(),
            single_rep_plus1,
        });
    } else if min_raw.transitions.len() <= 64
        && builder.platform().simd_level >= SimdLevel::Avx512Vbmi
    {
        let off = compile_sheng64_from_raw(builder, &min_raw);
        return builder.push_pod(&AutomatonHeader {
            kind: AUTO_SHENG64,
            has_req_byte,
            req_byte,
            req_caseless,
            state_bytes: 1,
            scratch_bytes: 0,
            eod_tail_len,
            engine_offset: off.raw_offset(),
            single_rep_plus1,
        });
    }
    let off = compile_mcclellan_from_raw(builder, &min_raw);
    builder.push_pod(&AutomatonHeader {
        kind: AUTO_MCCLELLAN,
        has_req_byte,
        req_byte,
        req_caseless,
        state_bytes: 2,
        scratch_bytes: 0,
        eod_tail_len,
        engine_offset: off.raw_offset(),
        single_rep_plus1,
    })
}

pub(crate) fn compile_non_dfa_outfix(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    det_limit: usize,
) -> Offset<AutomatonHeader> {
    let (has_req_byte, req_byte, req_caseless) = find_eod_free_required_accept_byte(ng);
    let eod_tail_len = find_unanchored_eod_tail_len(ng);
    let single_rep_plus1 = find_single_report_plus1(ng);
    if builder.automaton_backend() != AutomatonBackend::Legacy
        && let Some((off, state_bytes)) = try_compile_csa(builder, ng, det_limit, true)
    {
        return builder.push_pod(&AutomatonHeader {
            kind: AUTO_CSA,
            has_req_byte,
            req_byte,
            req_caseless,
            state_bytes,
            scratch_bytes: 0,
            eod_tail_len,
            engine_offset: off.raw_offset(),
            single_rep_plus1,
        });
    }
    let off = compile_limex(builder, ng);
    let hdr_wc = builder.read_pod(off).word_count;
    builder.push_pod(&AutomatonHeader {
        kind: AUTO_LIMEX,
        has_req_byte,
        req_byte,
        req_caseless,
        state_bytes: hdr_wc * 16,
        scratch_bytes: (hdr_wc * 24) as u16,
        eod_tail_len,
        engine_offset: off.raw_offset(),
        single_rep_plus1,
    })
}

fn compile_automaton_inner(
    builder: &mut BytecodeBuilder,
    ng: &NgGraph,
    max_states: usize,
    sheng64_limit: usize,
    allow_direct: bool,
) -> Offset<AutomatonHeader> {
    let (has_req_byte, req_byte, req_caseless) = find_eod_free_required_accept_byte(ng);
    let eod_tail_len = find_unanchored_eod_tail_len(ng);
    let single_rep_plus1 = find_single_report_plus1(ng);
    let auto_backend = builder.automaton_backend();

    if !ng.chains.is_empty()
        && let Some((off, state_bytes)) = try_compile_csa(builder, ng, 4096, allow_direct)
    {
        return builder.push_pod(&AutomatonHeader {
            kind: AUTO_CSA,
            has_req_byte,
            req_byte,
            req_caseless,
            state_bytes,
            scratch_bytes: 0,
            eod_tail_len,
            engine_offset: off.raw_offset(),
            single_rep_plus1,
        });
    }

    if auto_backend != AutomatonBackend::Legacy {
        let det_limit = if max_states < 64 {
            max_states
        } else {
            max_states.max(4096)
        };
        if det_limit >= 64
            && has_beneficial_csa_chain(ng)
            && determinize_ng_minimized(ng, 128).is_none()
            && let Some((off, state_bytes)) = try_compile_csa(builder, ng, det_limit, allow_direct)
        {
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_CSA,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
        if let Some(raw) = determinize_ng_minimized(ng, det_limit) {
            let force_hf = auto_backend == AutomatonBackend::Hyperflex;
            if let Some(off) = try_compile_hyperflex_from_raw(builder, &raw, allow_direct, force_hf)
            {
                return builder.push_pod(&AutomatonHeader {
                    kind: AUTO_HYPERFLEX,
                    has_req_byte,
                    req_byte,
                    req_caseless,
                    state_bytes: 2,
                    scratch_bytes: 0,
                    eod_tail_len,
                    engine_offset: off.raw_offset(),
                    single_rep_plus1,
                });
            }
            let off = compile_mcclellan_from_raw(builder, &raw);
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_MCCLELLAN,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes: 2,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
        if let Some((off, state_bytes)) = try_compile_csa(builder, ng, det_limit, allow_direct) {
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_CSA,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
    } else if let Some(raw) = determinize_ng(ng, max_states) {
        if raw.transitions.len() <= 16 {
            let off = compile_sheng_from_raw(builder, &raw);
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_SHENG,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes: 1,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
        if sheng64_limit > 16
            && raw.transitions.len() <= sheng64_limit
            && builder.platform().simd_level >= SimdLevel::Avx512Vbmi
        {
            let off = compile_sheng64_from_raw(builder, &raw);
            return builder.push_pod(&AutomatonHeader {
                kind: AUTO_SHENG64,
                has_req_byte,
                req_byte,
                req_caseless,
                state_bytes: 1,
                scratch_bytes: 0,
                eod_tail_len,
                engine_offset: off.raw_offset(),
                single_rep_plus1,
            });
        }
        let off = compile_mcclellan_from_raw(builder, &raw);
        return builder.push_pod(&AutomatonHeader {
            kind: AUTO_MCCLELLAN,
            has_req_byte,
            req_byte,
            req_caseless,
            state_bytes: 2,
            scratch_bytes: 0,
            eod_tail_len,
            engine_offset: off.raw_offset(),
            single_rep_plus1,
        });
    }

    let off = compile_limex(builder, ng);
    let hdr_wc = builder.read_pod(off).word_count;
    builder.push_pod(&AutomatonHeader {
        kind: AUTO_LIMEX,
        has_req_byte,
        req_byte,
        req_caseless,
        state_bytes: hdr_wc * 16,
        scratch_bytes: (hdr_wc * 24) as u16,
        eod_tail_len,
        engine_offset: off.raw_offset(),
        single_rep_plus1,
    })
}

pub fn exec_automaton_block<F>(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    lazy_cache: &mut LazyDfaCache,
    buf: &[u8],
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    exec_automaton_slice_cached(slab, auto, lazy_cache, buf, true, true, level, on_report)
}

#[allow(clippy::too_many_arguments)]
pub fn exec_automaton_slice_cached<F>(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    lazy_cache: &mut LazyDfaCache,
    buf: &[u8],
    anchored_at_zero: bool,
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    if is_eod
        && auto.has_req_byte != 0
        && vermicelli_find_byte(buf, auto.req_byte, auto.req_caseless != 0, level).is_none()
    {
        return true;
    }
    let mut base_skip = 0usize;
    let mut run_buf = buf;
    let mut start_anch = anchored_at_zero;
    if auto.eod_tail_len > 0 {
        let d = auto.eod_tail_len as usize;
        if !is_eod && buf.is_empty() {
            return true;
        }
        if buf.len() >= d {
            start_anch = false;
            base_skip = buf.len() - d;
            run_buf = &buf[base_skip..];
        }
    }
    let mut adj_report = |rep_id: ReportId, rel_end: usize| on_report(rep_id, base_skip + rel_end);
    match auto.kind {
        AUTO_SHENG => {
            let hdr = slab
                .get_pod(Offset::<ShengHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if start_anch {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            exec_sheng(slab, hdr, s, run_buf, is_eod, level, &mut adj_report).1
        }
        AUTO_SHENG64 => {
            let hdr = slab
                .get_pod(Offset::<Sheng64Header>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if start_anch {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            exec_sheng64(slab, hdr, s, run_buf, is_eod, level, &mut adj_report).1
        }
        AUTO_MCCLELLAN => {
            let hdr = slab
                .get_pod(Offset::<McClellanHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if start_anch {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            exec_mcclellan(slab, hdr, s, run_buf, is_eod, level, &mut adj_report).1
        }
        AUTO_HYPERFLEX => {
            let hdr = slab
                .get_pod(Offset::<HyperflexHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if start_anch {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            exec_hyperflex(slab, hdr, s, run_buf, is_eod, level, &mut adj_report).1
        }
        AUTO_CSA => {
            let hdr = slab
                .get_pod(Offset::<CsaHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_csa_slice(
                slab,
                hdr,
                start_anch,
                run_buf,
                is_eod,
                level,
                &mut adj_report,
            )
        }
        AUTO_LIMEX => {
            let hdr = slab
                .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_lazy_dfa_slice(
                slab,
                hdr,
                auto.engine_offset,
                lazy_cache,
                run_buf,
                start_anch,
                is_eod,
                level,
                &mut adj_report,
            )
        }
        _ => unreachable!(),
    }
}

pub fn init_automaton_state(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    anchored_at_zero: bool,
    state_buf: &mut [u8],
) {
    match auto.kind {
        AUTO_SHENG => {
            let hdr = slab
                .get_pod(Offset::<ShengHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            state_buf[0] = s;
        }
        AUTO_SHENG64 => {
            let hdr = slab
                .get_pod(Offset::<Sheng64Header>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            state_buf[0] = s;
        }
        AUTO_MCCLELLAN => {
            let hdr = slab
                .get_pod(Offset::<McClellanHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            state_buf[..2].copy_from_slice(&s.to_le_bytes());
        }
        AUTO_HYPERFLEX => {
            let hdr = slab
                .get_pod(Offset::<HyperflexHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            state_buf[..2].copy_from_slice(&s.to_le_bytes());
        }
        AUTO_CSA => {
            let hdr = slab
                .get_pod(Offset::<CsaHeader>::from_raw(auto.engine_offset))
                .unwrap();
            init_csa_state(hdr, anchored_at_zero, state_buf);
        }
        AUTO_LIMEX => {
            let hdr = slab
                .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let wc = hdr.word_count as usize;
            let init = if anchored_at_zero {
                slab.get_slice(hdr.init_anchored).unwrap()
            } else {
                slab.get_slice(hdr.init_unanchored).unwrap()
            };
            let cand_bytes = wc * 8;
            state_buf[..cand_bytes].copy_from_slice(bytemuck::cast_slice(init));
            state_buf[cand_bytes..cand_bytes * 2].fill(0);
        }
        _ => unreachable!(),
    }
}

pub fn exec_automaton<F>(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    state_buf: &mut [u8],
    scratch_buf: &mut [u8],
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    if is_eod
        && auto.has_req_byte != 0
        && vermicelli_find_byte(buf, auto.req_byte, auto.req_caseless != 0, level).is_none()
    {
        return true;
    }
    let mut base_skip = 0usize;
    let mut run_buf = buf;
    if auto.eod_tail_len > 0 {
        let d = auto.eod_tail_len as usize;
        if !is_eod && buf.is_empty() {
            return true;
        }
        if buf.len() >= d {
            init_automaton_state(slab, auto, false, state_buf);
            base_skip = buf.len() - d;
            run_buf = &buf[base_skip..];
        }
    }
    let mut adj_report = |rep_id: ReportId, rel_end: usize| on_report(rep_id, base_skip + rel_end);
    match auto.kind {
        AUTO_SHENG => {
            let hdr = slab
                .get_pod(Offset::<ShengHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let (next_s, ok) = exec_sheng(
                slab,
                hdr,
                state_buf[0],
                run_buf,
                is_eod,
                level,
                &mut adj_report,
            );
            state_buf[0] = next_s;
            ok
        }
        AUTO_SHENG64 => {
            let hdr = slab
                .get_pod(Offset::<Sheng64Header>::from_raw(auto.engine_offset))
                .unwrap();
            let (next_s, ok) = exec_sheng64(
                slab,
                hdr,
                state_buf[0],
                run_buf,
                is_eod,
                level,
                &mut adj_report,
            );
            state_buf[0] = next_s;
            ok
        }
        AUTO_MCCLELLAN => {
            let hdr = slab
                .get_pod(Offset::<McClellanHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let cur = u16::from_le_bytes(state_buf[..2].try_into().unwrap());
            let (next_s, ok) =
                exec_mcclellan(slab, hdr, cur, run_buf, is_eod, level, &mut adj_report);
            state_buf[..2].copy_from_slice(&next_s.to_le_bytes());
            ok
        }
        AUTO_HYPERFLEX => {
            let hdr = slab
                .get_pod(Offset::<HyperflexHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let cur = u16::from_le_bytes(state_buf[..2].try_into().unwrap());
            let (next_s, ok) =
                exec_hyperflex(slab, hdr, cur, run_buf, is_eod, level, &mut adj_report);
            state_buf[..2].copy_from_slice(&next_s.to_le_bytes());
            ok
        }
        AUTO_CSA => {
            let hdr = slab
                .get_pod(Offset::<CsaHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_csa(
                slab,
                hdr,
                state_buf,
                run_buf,
                is_eod,
                level,
                &mut adj_report,
            )
        }
        AUTO_LIMEX => {
            let hdr = slab
                .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let wc = hdr.word_count as usize;
            let cand_bytes = wc * 8;
            let (cand_slice, prev_entered_slice) =
                state_buf[..cand_bytes * 2].split_at_mut(cand_bytes);
            let candidates: &mut [u64] = bytemuck::cast_slice_mut(cand_slice);
            let prev_entered: &mut [u64] = bytemuck::cast_slice_mut(prev_entered_slice);
            let (next_bytes, entered_bytes) =
                scratch_buf[..cand_bytes * 2].split_at_mut(cand_bytes);
            let scratch_next: &mut [u64] = bytemuck::cast_slice_mut(next_bytes);
            let scratch_entered: &mut [u64] = bytemuck::cast_slice_mut(entered_bytes);
            scratch_entered.copy_from_slice(prev_entered);
            let ok = exec_limex(
                slab,
                hdr,
                candidates,
                scratch_next,
                scratch_entered,
                run_buf,
                is_eod,
                level,
                &mut adj_report,
            );
            prev_entered.copy_from_slice(scratch_entered);
            ok
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exec_automaton_cached<F>(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    lazy_cache: &mut LazyDfaCache,
    state_buf: &mut [u8],
    scratch_buf: &mut [u8],
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    if auto.kind != AUTO_LIMEX {
        return exec_automaton(
            slab,
            auto,
            state_buf,
            scratch_buf,
            buf,
            is_eod,
            level,
            on_report,
        );
    }
    if is_eod
        && auto.has_req_byte != 0
        && vermicelli_find_byte(buf, auto.req_byte, auto.req_caseless != 0, level).is_none()
    {
        return true;
    }
    let mut base_skip = 0usize;
    let mut run_buf = buf;
    if auto.eod_tail_len > 0 {
        let d = auto.eod_tail_len as usize;
        if !is_eod && buf.is_empty() {
            return true;
        }
        if buf.len() >= d {
            init_automaton_state(slab, auto, false, state_buf);
            base_skip = buf.len() - d;
            run_buf = &buf[base_skip..];
        }
    }
    let mut adj_report = |rep_id: ReportId, rel_end: usize| on_report(rep_id, base_skip + rel_end);
    let hdr = slab
        .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
        .unwrap();
    let wc = hdr.word_count as usize;
    let cand_bytes = wc * 8;
    let (cand_slice, prev_entered_slice) = state_buf[..cand_bytes * 2].split_at_mut(cand_bytes);
    let candidates: &mut [u64] = bytemuck::cast_slice_mut(cand_slice);
    let prev_entered: &mut [u64] = bytemuck::cast_slice_mut(prev_entered_slice);
    let (next_bytes, entered_bytes) = scratch_buf[..cand_bytes * 2].split_at_mut(cand_bytes);
    let scratch_next: &mut [u64] = bytemuck::cast_slice_mut(next_bytes);
    let scratch_entered: &mut [u64] = bytemuck::cast_slice_mut(entered_bytes);
    exec_lazy_dfa_stream(
        slab,
        hdr,
        auto.engine_offset,
        lazy_cache,
        candidates,
        prev_entered,
        scratch_next,
        scratch_entered,
        run_buf,
        is_eod,
        level,
        &mut adj_report,
    )
}

#[inline]
pub fn exec_automaton_eod_stateless<F>(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    scratch_buf: &mut [u8],
    buf: &[u8],
    level: SimdLevel,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    if auto.has_req_byte != 0
        && vermicelli_find_byte(buf, auto.req_byte, auto.req_caseless != 0, level).is_none()
    {
        return true;
    }
    match auto.kind {
        AUTO_SHENG => {
            let hdr = slab
                .get_pod(Offset::<ShengHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_sheng(slab, hdr, hdr.anchored_start, buf, true, level, on_report).1
        }
        AUTO_SHENG64 => {
            let hdr = slab
                .get_pod(Offset::<Sheng64Header>::from_raw(auto.engine_offset))
                .unwrap();
            exec_sheng64(slab, hdr, hdr.anchored_start, buf, true, level, on_report).1
        }
        AUTO_MCCLELLAN => {
            let hdr = slab
                .get_pod(Offset::<McClellanHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_mcclellan(slab, hdr, hdr.anchored_start, buf, true, level, on_report).1
        }
        AUTO_HYPERFLEX => {
            let hdr = slab
                .get_pod(Offset::<HyperflexHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_hyperflex(slab, hdr, hdr.anchored_start, buf, true, level, on_report).1
        }
        AUTO_CSA => {
            let hdr = slab
                .get_pod(Offset::<CsaHeader>::from_raw(auto.engine_offset))
                .unwrap();
            exec_csa_slice(slab, hdr, true, buf, true, level, on_report)
        }
        AUTO_LIMEX => {
            let hdr = slab
                .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let wc = hdr.word_count as usize;
            let init = slab.get_slice(hdr.init_anchored).unwrap();
            let mut cands = smallvec::SmallVec::<[u64; 8]>::from_slice(init);
            let cand_bytes = wc * 8;
            let (next_bytes, entered_bytes) =
                scratch_buf[..cand_bytes * 2].split_at_mut(cand_bytes);
            let scratch_next: &mut [u64] = bytemuck::cast_slice_mut(next_bytes);
            let scratch_entered: &mut [u64] = bytemuck::cast_slice_mut(entered_bytes);
            scratch_entered.fill(0);
            exec_limex(
                slab,
                hdr,
                &mut cands,
                scratch_next,
                scratch_entered,
                buf,
                true,
                level,
                on_report,
            )
        }
        _ => unreachable!(),
    }
}

#[inline]
pub fn check_dfa_accepts_at_end(
    slab: &AlignedSlab,
    auto: &AutomatonHeader,
    window: &[u8],
    anchored_at_zero: bool,
    level: SimdLevel,
) -> bool {
    match auto.kind {
        AUTO_SHENG => {
            let hdr = slab
                .get_pod(Offset::<ShengHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let mut start_pos = 0usize;
            let mut s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            if !hdr.reset_reach.is_empty() && window.len() > 8 {
                let scan_back = window.len().min(4096);
                for idx in (window.len() - scan_back..window.len()).rev() {
                    if hdr.reset_reach.contains(window[idx]) {
                        start_pos = idx + 1;
                        s = hdr.unanchored_start;
                        break;
                    }
                }
            }
            if window.len().saturating_sub(start_pos) >= 16 {
                let (end_s, _) = exec_sheng(
                    slab,
                    hdr,
                    s,
                    &window[start_pos..],
                    false,
                    level,
                    &mut |_r, _p| true,
                );
                return (end_s & SHENG16_ACCEPT_FLAG) != 0;
            }
            let accels = slab.get_slice(hdr.accels).unwrap();
            let mut pos = start_pos;
            while pos < window.len() {
                let raw_s = (s & SHENG16_STATE_MASK) as usize;
                if raw_s == 0 {
                    return false;
                }
                if ((1u16 << raw_s) & hdr.accel_mask) != 0 && pos + 8 < window.len() {
                    pos = accels[raw_s].accelerate(window, pos, level);
                    if pos >= window.len() {
                        return false;
                    }
                }
                s = hdr.shuffles[window[pos] as usize][raw_s];
                pos += 1;
            }
            (s & SHENG16_ACCEPT_FLAG) != 0
        }
        AUTO_SHENG64 => {
            let hdr = slab
                .get_pod(Offset::<Sheng64Header>::from_raw(auto.engine_offset))
                .unwrap();
            let mut start_pos = 0usize;
            let mut s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            if !hdr.reset_reach.is_empty() && window.len() > 8 {
                let scan_back = window.len().min(4096);
                for idx in (window.len() - scan_back..window.len()).rev() {
                    if hdr.reset_reach.contains(window[idx]) {
                        start_pos = idx + 1;
                        s = hdr.unanchored_start;
                        break;
                    }
                }
            }
            if window.len().saturating_sub(start_pos) >= 16 {
                let (end_s, _) = exec_sheng64(
                    slab,
                    hdr,
                    s,
                    &window[start_pos..],
                    false,
                    level,
                    &mut |_r, _p| true,
                );
                return (end_s & SHENG64_ACCEPT_FLAG) != 0;
            }
            let accels = slab.get_slice(hdr.accels).unwrap();
            let mut pos = start_pos;
            while pos < window.len() {
                let raw_s = (s & SHENG64_STATE_MASK) as usize;
                if raw_s == 0 {
                    return false;
                }
                if ((1u64 << raw_s) & hdr.accel_mask) != 0 && pos + 8 < window.len() {
                    pos = accels[raw_s].accelerate(window, pos, level);
                    if pos >= window.len() {
                        return false;
                    }
                }
                s = hdr.shuffles[window[pos] as usize][raw_s];
                pos += 1;
            }
            (s & SHENG64_ACCEPT_FLAG) != 0
        }
        AUTO_MCCLELLAN => {
            let hdr = slab
                .get_pod(Offset::<McClellanHeader>::from_raw(auto.engine_offset))
                .unwrap();
            let mut start_pos = 0usize;
            let mut s = if anchored_at_zero {
                hdr.anchored_start
            } else {
                hdr.unanchored_start
            };
            if !hdr.reset_reach.is_empty() && window.len() > 8 {
                let scan_back = window.len().min(4096);
                for idx in (window.len() - scan_back..window.len()).rev() {
                    if hdr.reset_reach.contains(window[idx]) {
                        start_pos = idx + 1;
                        s = hdr.unanchored_start;
                        break;
                    }
                }
            }
            let trans = slab.get_slice(hdr.transitions).unwrap();
            let accels = slab.get_slice(hdr.accels).unwrap();
            let shift = hdr.classes.stride_shift();
            let accel_min = hdr.accel_min_id;
            let accept_min = hdr.accept_min_id;
            let mut pos = start_pos;
            while pos < window.len() {
                if s == 0 {
                    return false;
                }
                if s >= accel_min && s < accept_min && pos + 8 < window.len() {
                    let accel_idx = (s - accel_min) as usize;
                    pos = accels[accel_idx].accelerate(window, pos, level);
                    if pos >= window.len() {
                        return false;
                    }
                }
                let c = hdr.classes.classify(window[pos]);
                s = trans[((s as usize) << shift) + c];
                pos += 1;
            }
            s >= accept_min
        }
        AUTO_HYPERFLEX => {
            let hdr = slab
                .get_pod(Offset::<HyperflexHeader>::from_raw(auto.engine_offset))
                .unwrap();
            check_hyperflex_accepts_at_end(slab, hdr, window, anchored_at_zero, level)
        }
        AUTO_CSA => {
            let hdr = slab
                .get_pod(Offset::<CsaHeader>::from_raw(auto.engine_offset))
                .unwrap();
            check_csa_accepts_at_end(slab, hdr, window, anchored_at_zero, level)
        }
        AUTO_LIMEX => {
            let hdr = slab
                .get_pod(Offset::<LimExHeader>::from_raw(auto.engine_offset))
                .unwrap();
            check_limex_accepts_at_end(slab, hdr, window, anchored_at_zero, level)
        }
        _ => false,
    }
}
