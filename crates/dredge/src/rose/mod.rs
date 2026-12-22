pub mod decompose;
pub mod runtime;

use crate::common::{
    BytecodeBuilder, CharReach, CompileError, MmBitLayout, MmBitView, ModeTag, Offset, Platform,
    ReportId, ReportKind, ReportManager, SliceOffset,
};
use crate::compile::eba::{
    self, EbaError, LookKind, RegArena, RegId, compile_eba_raw_dfa_with_reports, extract_lnf,
    is_end_offset_subsumed, is_unanchored_subsumed, lower_block_boolean_lookaround, lower_hir,
    parse_extended_regex, parse_pcre_lookaround_regex,
};
use crate::compile::{
    NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph, apply_fuzzy_graph, build_pattern_graph,
    merge_graphs,
};
use crate::lit::confirm::fold_ascii_upper;
use crate::lit::{HwlmTable, LiteralDef, SepEntry, SepHeader, compile_hwlm, compile_sep};
use crate::nfa::lbr::{
    LbrChainHeader, LbrGapSpec, extract_single_byte_reach, make_gap_spec_packed,
    try_extract_lbr_chain,
};
use crate::nfa::mcclellan::determinize_ng;
use crate::nfa::{AutomatonHeader, compile_automaton, compile_automaton_with_limit};
use crate::som::{SomAutomatonHeader, compile_som_automaton};
use bytemuck::{Pod, Zeroable};
pub(crate) use decompose::is_pure_unanchored_exact_literals;
use decompose::{
    SuffixExtracted, expand_small_hir_alternations, flatten_top_alternation,
    normalize_hir_for_rose, pack_anchored_dfas, pack_outfix_dfas, score_lit_set,
    try_extract_anchored_char_run, try_extract_leftfix_trigger, try_extract_leftfix_trigger_ex,
    try_extract_lit_suffix, try_extract_lookaround_lit, try_extract_lookaround_lit_ex,
};
use dredge_simd::TruffleMask;
use dredge_syntax::{
    ExprExt, Expression, LogicalOp, ParsedRegex, Pattern, PatternFlags, PatternId, SomMode,
    parse_logical_combination, parse_regex_pattern,
};
use indexmap::IndexMap;
use regex_syntax::hir::{Hir, HirKind};
pub use runtime::{ActiveSuffix, init_rose_state};
pub(crate) use runtime::{RawChunkHit, exec_rose_chunk};
use rustc_hash::FxHashMap;

pub const ROLE_LOOKAROUND_REPORT: u8 = 1;
pub const ROLE_SUFFIX_TRIGGER: u8 = 2;
pub const ROLE_LBR_STAGE: u8 = 3;
pub const ROLE_LEFTFIX: u8 = 4;
pub const ROLE_CONTIGUOUS_LOOKBEHIND: u8 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LookaroundCheck {
    pub reach: CharReach,
    pub back_offset: u32,
    pub bos_ok: u8,
    pub pad0: [u8; 3],
    pub pad: [u32; 6],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ContiguousLookbehind {
    pub inv_truffle: TruffleMask,
    pub min_count: u32,
    pub back_start: u32,
    pub has_all_reach: u8,
    pub pad: [u8; 23],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AnchoredCharRun {
    pub inv_truffle: TruffleMask,
    pub min_len: u32,
    pub max_len: u32,
    pub report_id: ReportId,
    pub has_all_reach: u8,
    pub pad: [u8; 19],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SuffixEntry {
    pub start_reach: CharReach,
    pub auto: AutomatonHeader,
    pub init_accept: SliceOffset<ReportId>,
    pub init_eod: SliceOffset<ReportId>,
    pub max_span: u32,
    pub has_auto: u8,
    pub can_skip_first: u8,
    pub pad: [u8; 22],
}

fn compute_anchored_dag_max_span(sg: &NgGraph) -> u32 {
    if !sg.chains.is_empty() {
        return u32::MAX;
    }
    let n = sg.vertices.len();
    if n <= NG_NUM_SPECIALS || n > 2048 {
        return u32::MAX;
    }
    if sg.vertices[NG_START_DS]
        .succs
        .iter()
        .any(|&v| v != NG_START_DS)
    {
        return u32::MAX;
    }
    // BFS reachability from NG_START over `v >= NG_NUM_SPECIALS`.
    let mut reachable = vec![false; n];
    let mut stack = Vec::new();
    for &u in &sg.vertices[NG_START].succs {
        if u >= NG_NUM_SPECIALS && !reachable[u] {
            reachable[u] = true;
            stack.push(u);
        }
    }
    while let Some(v) = stack.pop() {
        for &u in &sg.vertices[v].succs {
            if u >= NG_NUM_SPECIALS {
                if u == v {
                    return u32::MAX;
                }
                if !reachable[u] {
                    reachable[u] = true;
                    stack.push(u);
                }
            }
        }
    }

    let mut indeg = vec![0u32; n];
    let mut reach_cnt = 0usize;
    for v in NG_NUM_SPECIALS..n {
        if !reachable[v] {
            continue;
        }
        reach_cnt += 1;
        for &u in &sg.vertices[v].succs {
            if u >= NG_NUM_SPECIALS && reachable[u] {
                indeg[u] += 1;
            }
        }
    }
    if reach_cnt == 0 {
        return 1;
    }

    let mut dist = vec![0u32; n];
    for &u in &sg.vertices[NG_START].succs {
        if u >= NG_NUM_SPECIALS && reachable[u] {
            dist[u] = 1;
        }
    }
    let mut q = Vec::with_capacity(reach_cnt);
    for v in NG_NUM_SPECIALS..n {
        if reachable[v] && indeg[v] == 0 {
            q.push(v);
        }
    }
    let mut visited = 0usize;
    let mut max_d = 1u32;
    while let Some(v) = q.pop() {
        visited += 1;
        let dv = dist[v];
        max_d = max_d.max(dv);
        for &u in &sg.vertices[v].succs {
            if u >= NG_NUM_SPECIALS && reachable[u] {
                dist[u] = dist[u].max(dv.saturating_add(1));
                indeg[u] -= 1;
                if indeg[u] == 0 {
                    q.push(u);
                }
            }
        }
    }
    if visited != reach_cnt || max_d >= u32::MAX - 2 {
        return u32::MAX;
    }
    // `max_d + 1` guarantees any DAG path dies to state 0 before `max_span` ends!
    max_d + 1
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RoseRoleEntry {
    pub lookarounds: SliceOffset<LookaroundCheck>,
    pub target_index: u32,
    pub aux_index: u32,
    pub ext_report: ReportId,
    pub stage_or_win: u32,
    pub kind: u8,
    pub pad: [u8; 3],
}

pub const LOGICAL_OP_TERM: u8 = 1;
pub const LOGICAL_OP_NOT: u8 = 2;
pub const LOGICAL_OP_AND: u8 = 3;
pub const LOGICAL_OP_OR: u8 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LogicalElem {
    pub op: u8,
    pub pad: [u8; 3],
    pub operand: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CombinationDef {
    pub prog_start: u32,
    pub prog_len: u32,
    pub report_id: ReportId,
    pub eval_on_empty: u8,
    pub pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PatternLogicalLink {
    pub pattern_id: u32,
    pub lkey: u32,
    pub comb_start: u32,
    pub comb_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RoseHeader {
    pub initial_groups: u64,
    pub floating_hwlm: Offset<HwlmTable>,
    pub anchored_hwlm: Offset<HwlmTable>,
    pub sep: Offset<SepHeader>,
    pub roles: SliceOffset<RoseRoleEntry>,
    pub contiguous_lookbehinds: SliceOffset<ContiguousLookbehind>,
    pub anchored_char_runs: SliceOffset<AnchoredCharRun>,
    pub anchored_autos: SliceOffset<AutomatonHeader>,
    pub suffixes: SliceOffset<SuffixEntry>,
    pub leftfixes: SliceOffset<AutomatonHeader>,
    pub lbr_chains: SliceOffset<LbrChainHeader>,
    pub lbr_gap_pool: SliceOffset<LbrGapSpec>,
    pub outfixes: SliceOffset<AutomatonHeader>,
    pub som_engines: SliceOffset<SomAutomatonHeader>,
    pub logical_prog: SliceOffset<LogicalElem>,
    pub combinations: SliceOffset<CombinationDef>,
    pub logical_links: SliceOffset<PatternLogicalLink>,
    pub comb_subscriber_pool: SliceOffset<u32>,
    pub vacuous_combs: SliceOffset<u32>,
    pub max_anchored_lit_len: u32,
    pub lkey_count: u32,
    pub history_required: u32,
    pub groups_state_off: u32,
    pub anch_mmbit_off: u32,
    pub anchored_state_off: u32,
    pub lbr_mmbit_off: u32,
    pub lbr_state_off: u32,
    pub outfix_state_off: u32,
    pub som_state_off: u32,
    pub lvec_state_off: u32,
    pub total_stream_bytes: u32,
    pub max_auto_scratch: u32,
    pub max_som_states: u32,
    pub pad: u32,
}

fn hir_max_byte_len(hir: &Hir) -> Option<usize> {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => Some(0),
        HirKind::Literal(lit) => Some(lit.0.len()),
        HirKind::Class(cls) => match cls {
            regex_syntax::hir::Class::Bytes(_) => Some(1),
            regex_syntax::hir::Class::Unicode(uc) => {
                let max_cp = uc.iter().map(|r| r.end()).max().unwrap_or('\0');
                Some(max_cp.len_utf8())
            }
        },
        HirKind::Repetition(rep) => {
            let max_r = rep.max? as usize;
            let inner = hir_max_byte_len(&rep.sub)?;
            inner.checked_mul(max_r)
        }
        HirKind::Capture(cap) => hir_max_byte_len(&cap.sub),
        HirKind::Concat(items) => {
            let mut sum = 0usize;
            for item in items {
                sum = sum.checked_add(hir_max_byte_len(item)?)?;
            }
            Some(sum)
        }
        HirKind::Alternation(items) => {
            let mut best = 0usize;
            for item in items {
                best = best.max(hir_max_byte_len(item)?);
            }
            Some(best)
        }
    }
}

fn is_strictly_start_anchored(ng: &NgGraph) -> bool {
    ng.vertices[NG_START_DS]
        .succs
        .iter()
        .all(|&v| v == NG_START_DS)
        && !ng.vertices[NG_START].succs.is_empty()
}

fn can_decompose_single(parsed: &ParsedRegex, ext: Option<ExprExt>, mode: ModeTag) -> bool {
    if is_pure_unanchored_exact_literals(parsed).is_some() {
        return true;
    }
    if mode == ModeTag::Block
        && !parsed.effective_flags.contains(PatternFlags::UCP)
        && try_extract_anchored_char_run(&parsed.hir).is_some()
    {
        return true;
    }
    let is_ci = parsed.extracted.literals_caseless;
    if !parsed.effective_flags.contains(PatternFlags::UCP)
        && try_extract_lbr_chain(&parsed.hir, is_ci).is_some()
    {
        return true;
    }
    let mut trial_rm = ReportManager::new();
    if try_extract_lookaround_lit(parsed, ext, mode, &mut trial_rm).is_some() {
        return true;
    }
    if try_extract_lit_suffix(parsed, ext, mode, &mut trial_rm).is_some() {
        return true;
    }
    try_extract_leftfix_trigger(parsed, ext, mode, &mut trial_rm).is_some()
}

fn collect_logical_refs(op: &LogicalOp, out: &mut rustc_hash::FxHashSet<PatternId>) {
    match op {
        LogicalOp::Term(pid) => {
            out.insert(*pid);
        }
        LogicalOp::Not(inner) => collect_logical_refs(inner, out),
        LogicalOp::And(items) | LogicalOp::Or(items) => {
            for item in items {
                collect_logical_refs(item, out);
            }
        }
    }
}

fn simplify_logical_ast(
    op: LogicalOp,
    arena: &mut RegArena,
    reg_map: &FxHashMap<PatternId, RegId>,
) -> LogicalOp {
    match op {
        LogicalOp::Term(pid) => LogicalOp::Term(pid),
        LogicalOp::Not(inner) => {
            LogicalOp::Not(Box::new(simplify_logical_ast(*inner, arena, reg_map)))
        }
        LogicalOp::Or(items) => {
            let mut simplified: Vec<LogicalOp> = items
                .into_iter()
                .map(|x| simplify_logical_ast(x, arena, reg_map))
                .collect();
            if simplified.len() <= 16 {
                let mut drop_flags = vec![false; simplified.len()];
                for i in 0..simplified.len() {
                    if drop_flags[i] {
                        continue;
                    }
                    let LogicalOp::Term(pid_i) = simplified[i] else {
                        continue;
                    };
                    let Some(&reg_i) = reg_map.get(&pid_i) else {
                        continue;
                    };
                    for j in 0..simplified.len() {
                        if i == j || drop_flags[j] {
                            continue;
                        }
                        let LogicalOp::Term(pid_j) = simplified[j] else {
                            continue;
                        };
                        let Some(&reg_j) = reg_map.get(&pid_j) else {
                            continue;
                        };
                        if is_unanchored_subsumed(arena, reg_i, reg_j, 256) == Some(true) {
                            drop_flags[i] = true;
                            break;
                        }
                    }
                }
                let mut kept = Vec::with_capacity(simplified.len());
                for (item, drop_me) in simplified.drain(..).zip(drop_flags) {
                    if !drop_me {
                        kept.push(item);
                    }
                }
                simplified = kept;
            }
            if simplified.len() == 1 {
                simplified.pop().unwrap()
            } else {
                LogicalOp::Or(simplified)
            }
        }
        LogicalOp::And(items) => {
            let mut simplified: Vec<LogicalOp> = items
                .into_iter()
                .map(|x| simplify_logical_ast(x, arena, reg_map))
                .collect();
            if simplified.len() <= 16 {
                let mut drop_flags = vec![false; simplified.len()];
                for j in 0..simplified.len() {
                    if drop_flags[j] {
                        continue;
                    }
                    let LogicalOp::Term(pid_j) = simplified[j] else {
                        continue;
                    };
                    let Some(&reg_j) = reg_map.get(&pid_j) else {
                        continue;
                    };
                    for i in 0..simplified.len() {
                        if i == j || drop_flags[i] {
                            continue;
                        }
                        let LogicalOp::Term(pid_i) = simplified[i] else {
                            continue;
                        };
                        let Some(&reg_i) = reg_map.get(&pid_i) else {
                            continue;
                        };
                        // If `pid_i => pid_j`, then `pid_i & pid_j == pid_i`, so `pid_j` is redundant!
                        if is_unanchored_subsumed(arena, reg_i, reg_j, 256) == Some(true) {
                            drop_flags[j] = true;
                            break;
                        }
                    }
                }
                let mut kept = Vec::with_capacity(simplified.len());
                for (item, drop_me) in simplified.drain(..).zip(drop_flags) {
                    if !drop_me {
                        kept.push(item);
                    }
                }
                simplified = kept;
            }
            if simplified.len() == 1 {
                simplified.pop().unwrap()
            } else {
                LogicalOp::And(simplified)
            }
        }
    }
}

fn map_eba_error(id: PatternId, err: EbaError) -> CompileError {
    match err {
        EbaError::Syntax(message) => CompileError::Syntax { id, message },
        EbaError::ArenaBudgetExceeded { .. } | EbaError::StateLimitExceeded { .. } => {
            CompileError::ResourceLimit {
                id,
                reason: "extended boolean / lookaround DFA exceeded state budget",
            }
        }
        EbaError::UnsupportedLookaround(reason) => CompileError::Unsupported { id, reason },
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_eba_pattern_to_raws(
    pat: &Pattern<'_>,
    expr_str: &str,
    enable_bool_ops: bool,
    mode: ModeTag,
    needs_som_tracking: bool,
    has_fuzzy: bool,
    rm: &mut ReportManager,
    bos_reports: &mut Vec<ReportId>,
    empty_eod_reports: &mut Vec<ReportId>,
    eba_anchored_raws: &mut Vec<(crate::nfa::mcclellan::RawDfa, u32)>,
    eba_outfix_raws: &mut Vec<(crate::nfa::mcclellan::RawDfa, u32)>,
) -> Result<(), CompileError> {
    if needs_som_tracking || has_fuzzy {
        return Err(CompileError::Unsupported {
            id: pat.id,
            reason: "SOM_LEFTMOST, min_length, or approximate matching is not supported with extended boolean / lookaround patterns",
        });
    }
    let mut arena = RegArena::new();
    let root_reg = if enable_bool_ops {
        parse_extended_regex(&mut arena, expr_str, pat.flags)
    } else {
        parse_pcre_lookaround_regex(&mut arena, expr_str, pat.flags)
    }
    .map_err(|e| map_eba_error(pat.id, e))?;

    let base_rep = rm.register_external(pat.id, pat.flags, pat.ext, SomMode::None);
    let minus_one_rep = rm.register_adjusted(base_rep, -1);
    let single_match = pat.flags.contains(PatternFlags::SINGLEMATCH);
    let no_ext = pat.ext.is_none_or(|e| e.is_empty());
    let is_boolean_block = mode == ModeTag::Block
        && (single_match || pat.flags.contains(PatternFlags::QUIET))
        && no_ext;

    let mut compiled_dfas: Vec<(crate::nfa::mcclellan::RawDfa, bool)> = Vec::new();

    if is_boolean_block {
        let target_reg = lower_block_boolean_lookaround(&mut arena, root_reg).unwrap_or(root_reg);
        let raw = compile_eba_raw_dfa_with_reports(
            &mut arena,
            target_reg,
            base_rep,
            minus_one_rep,
            single_match,
            4096,
        )
        .map_err(|e| map_eba_error(pat.id, e))?;
        let pure_base = raw
            .accepts
            .iter()
            .chain(raw.eods.iter())
            .flatten()
            .all(|&r| r == base_rep);
        compiled_dfas.push((raw, pure_base));
    } else {
        match compile_eba_raw_dfa_with_reports(
            &mut arena,
            root_reg,
            base_rep,
            minus_one_rep,
            single_match && no_ext,
            4096,
        ) {
            Ok(raw) => {
                let pure_base = raw
                    .accepts
                    .iter()
                    .chain(raw.eods.iter())
                    .flatten()
                    .all(|&r| r == base_rep);
                compiled_dfas.push((raw, pure_base));
            }
            Err(EbaError::UnsupportedLookaround(_)) => {
                let Some(lnf) = extract_lnf(&mut arena, root_reg) else {
                    return Err(CompileError::Unsupported {
                        id: pat.id,
                        reason: "variable-length lookaround requires Block mode with SINGLEMATCH or QUIET",
                    });
                };
                let Some(la) = lnf.suffix_lookahead else {
                    return Err(CompileError::Unsupported {
                        id: pat.id,
                        reason: "unsupported lookaround in streaming/multi-match mode",
                    });
                };
                let k = la.reaches.len();
                let mut prefix_seq: smallvec::SmallVec<[RegId; 4]> = smallvec::SmallVec::new();
                if let Some(lb) = lnf.prefix_lookbehind {
                    let mut lb_preds: smallvec::SmallVec<[RegId; 8]> = smallvec::SmallVec::new();
                    for &r in &lb.reaches {
                        lb_preds.push(arena.mk_pred_reach(r));
                    }
                    let lb_body = arena.mk_concat(&lb_preds);
                    let lb_kind = if lb.negated {
                        LookKind::BehindNeg
                    } else {
                        LookKind::BehindPos
                    };
                    prefix_seq.push(arena.mk_look(lb_kind, lb_body));
                }
                prefix_seq.push(lnf.core);
                let pref_core = arena.mk_concat(&prefix_seq);

                if !la.negated {
                    let mut seq: smallvec::SmallVec<[RegId; 18]> = smallvec::SmallVec::new();
                    seq.push(pref_core);
                    for &r in &la.reaches {
                        seq.push(arena.mk_pred_reach(r));
                    }
                    let full_reg = arena.mk_concat(&seq);
                    let adj_rep = rm.register_adjusted(base_rep, -(k as i32));
                    let adj_m1 = rm.register_adjusted(base_rep, -(k as i32) - 1);
                    let raw = compile_eba_raw_dfa_with_reports(
                        &mut arena, full_reg, adj_rep, adj_m1, false, 4096,
                    )
                    .map_err(|e| map_eba_error(pat.id, e))?;
                    compiled_dfas.push((raw, false));
                } else {
                    let end_anch = arena.mk_anchor(eba::AnchorKind::End);
                    for d in 0..=k {
                        let branch_reg = if d == 0 {
                            arena.mk_concat2(pref_core, end_anch)
                        } else if d < k {
                            let any_d = arena.mk_loop(RegId::TOP, d as u32, Some(d as u32));
                            let eod_arm = arena.mk_concat(&[pref_core, any_d, end_anch]);
                            let mut mis_seq: smallvec::SmallVec<[RegId; 18]> =
                                smallvec::SmallVec::new();
                            mis_seq.push(pref_core);
                            for &r in &la.reaches[..d - 1] {
                                mis_seq.push(arena.mk_pred_reach(r));
                            }
                            mis_seq.push(arena.mk_pred_reach(!la.reaches[d - 1]));
                            let mis_arm = arena.mk_concat(&mis_seq);
                            arena.mk_union2(eod_arm, mis_arm)
                        } else {
                            let mut mis_seq: smallvec::SmallVec<[RegId; 18]> =
                                smallvec::SmallVec::new();
                            mis_seq.push(pref_core);
                            for &r in &la.reaches[..k - 1] {
                                mis_seq.push(arena.mk_pred_reach(r));
                            }
                            mis_seq.push(arena.mk_pred_reach(!la.reaches[k - 1]));
                            arena.mk_concat(&mis_seq)
                        };
                        if branch_reg == RegId::BOT {
                            continue;
                        }
                        let adj_rep = rm.register_adjusted(base_rep, -(d as i32));
                        let adj_m1 = rm.register_adjusted(base_rep, -(d as i32) - 1);
                        let raw = compile_eba_raw_dfa_with_reports(
                            &mut arena, branch_reg, adj_rep, adj_m1, false, 4096,
                        )
                        .map_err(|e| map_eba_error(pat.id, e))?;
                        compiled_dfas.push((raw, d == 0));
                    }
                }
            }
            Err(e) => return Err(map_eba_error(pat.id, e)),
        }
    }

    for (raw, pure_base) in compiled_dfas {
        let matches_bos = !raw.accepts[raw.anchored_start].is_empty();
        let matches_empty_eod = !raw.eods[raw.anchored_start].is_empty();
        if (matches_bos || matches_empty_eod) && !pat.flags.contains(PatternFlags::ALLOWEMPTY) {
            return Err(CompileError::MatchesEmpty { id: pat.id });
        }
        bos_reports.extend_from_slice(&raw.accepts[raw.anchored_start]);
        empty_eod_reports.extend_from_slice(&raw.eods[raw.anchored_start]);
        if raw.anchored_start == 0 && raw.unanchored_start == 0 {
            continue;
        }
        let single_rep_plus1 = if pure_base && single_match && no_ext {
            base_rep.0 + 1
        } else {
            0
        };
        if raw.unanchored_start == 0 {
            eba_anchored_raws.push((raw, single_rep_plus1));
        } else {
            eba_outfix_raws.push((raw, single_rep_plus1));
        }
    }

    Ok(())
}

fn flatten_logical_rpn(
    op: &LogicalOp,
    pat_to_lkey: &mut FxHashMap<PatternId, u32>,
    referenced_pats: &mut Vec<PatternId>,
    out: &mut Vec<LogicalElem>,
) {
    match op {
        LogicalOp::Term(pid) => {
            let next_key = pat_to_lkey.len() as u32;
            let lkey = *pat_to_lkey.entry(*pid).or_insert(next_key);
            if !referenced_pats.contains(pid) {
                referenced_pats.push(*pid);
            }
            out.push(LogicalElem {
                op: LOGICAL_OP_TERM,
                pad: [0; 3],
                operand: lkey,
            });
        }
        LogicalOp::Not(inner) => {
            flatten_logical_rpn(inner, pat_to_lkey, referenced_pats, out);
            out.push(LogicalElem {
                op: LOGICAL_OP_NOT,
                pad: [0; 3],
                operand: 0,
            });
        }
        LogicalOp::And(items) => {
            flatten_logical_rpn(&items[0], pat_to_lkey, referenced_pats, out);
            for item in &items[1..] {
                flatten_logical_rpn(item, pat_to_lkey, referenced_pats, out);
                out.push(LogicalElem {
                    op: LOGICAL_OP_AND,
                    pad: [0; 3],
                    operand: 0,
                });
            }
        }
        LogicalOp::Or(items) => {
            flatten_logical_rpn(&items[0], pat_to_lkey, referenced_pats, out);
            for item in &items[1..] {
                flatten_logical_rpn(item, pat_to_lkey, referenced_pats, out);
                out.push(LogicalElem {
                    op: LOGICAL_OP_OR,
                    pad: [0; 3],
                    operand: 0,
                });
            }
        }
    }
}

pub fn eval_logical_rpn(prog: &[LogicalElem], lvec: Option<&MmBitView<'_>>) -> bool {
    let mut stack = [false; 64];
    let mut sp = 0usize;
    for elem in prog {
        match elem.op {
            LOGICAL_OP_TERM => {
                let val = lvec.is_some_and(|v| v.contains(elem.operand));
                stack[sp] = val;
                sp += 1;
            }
            LOGICAL_OP_NOT => {
                stack[sp - 1] = !stack[sp - 1];
            }
            LOGICAL_OP_AND => {
                let b = stack[sp - 1];
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] && b;
            }
            LOGICAL_OP_OR => {
                let b = stack[sp - 1];
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] || b;
            }
            _ => unreachable!(),
        }
    }
    stack[0]
}

pub struct CompiledRoseArtifacts {
    pub rose_offset: Offset<RoseHeader>,
    pub bos_reports: Vec<ReportId>,
    pub empty_eod_reports: Vec<ReportId>,
    pub history_len: u32,
    pub stream_state_bytes: u32,
    pub scratch_state_bytes: u32,
}

fn report_ekey(rm: &ReportManager, rep: ReportId) -> u32 {
    match rm.get(rep).kind {
        ReportKind::External { ekey, .. } => ekey.0,
        ReportKind::InternalRole { .. } => u32::MAX,
    }
}

struct PendingSuffix {
    init_accept: Vec<ReportId>,
    init_eod: Vec<ReportId>,
    ng: Option<NgGraph>,
}

fn canonicalize_lits(lits: &[Vec<u8>], caseless: bool) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = lits
        .iter()
        .map(|lit| {
            if caseless {
                lit.iter().map(|&b| fold_ascii_upper(b)).collect()
            } else {
                lit.clone()
            }
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn batch_merge_suffixes(
    suf_group: Vec<SuffixExtracted>,
    pending_suffixes: &mut Vec<PendingSuffix>,
) -> Vec<u32> {
    let mut out_indices = Vec::new();
    let mut cur_acc: Vec<ReportId> = Vec::new();
    let mut cur_eod: Vec<ReportId> = Vec::new();
    let mut cur_ngs: Vec<NgGraph> = Vec::new();

    let flush = |acc: &mut Vec<ReportId>,
                 eod: &mut Vec<ReportId>,
                 ngs: &mut Vec<NgGraph>,
                 pending: &mut Vec<PendingSuffix>,
                 indices: &mut Vec<u32>| {
        if acc.is_empty() && eod.is_empty() && ngs.is_empty() {
            return;
        }
        acc.sort_unstable();
        acc.dedup();
        eod.sort_unstable();
        eod.dedup();
        let merged_ng = if ngs.is_empty() {
            None
        } else if ngs.len() == 1 {
            Some(ngs.pop().unwrap())
        } else {
            let mut m = merge_graphs(ngs);
            m.vertices[NG_START_DS].succs.retain(|&v| v == NG_START_DS);
            ngs.clear();
            Some(m)
        };
        let suf_idx = pending.len() as u32;
        pending.push(PendingSuffix {
            init_accept: core::mem::take(acc),
            init_eod: core::mem::take(eod),
            ng: merged_ng,
        });
        indices.push(suf_idx);
    };

    for suf_item in suf_group {
        let Some(sg) = suf_item.suffix_ng else {
            cur_acc.extend_from_slice(&suf_item.init_accept);
            cur_eod.extend_from_slice(&suf_item.init_eod);
            continue;
        };
        if cur_ngs.is_empty() {
            cur_acc.extend_from_slice(&suf_item.init_accept);
            cur_eod.extend_from_slice(&suf_item.init_eod);
            cur_ngs.push(sg);
            continue;
        }
        if cur_ngs.len() < 16 {
            let mut trial = cur_ngs.clone();
            trial.push(sg.clone());
            let mut m = merge_graphs(&trial);
            m.vertices[NG_START_DS].succs.retain(|&v| v == NG_START_DS);
            if determinize_ng(&m, 1024).is_some() {
                cur_acc.extend_from_slice(&suf_item.init_accept);
                cur_eod.extend_from_slice(&suf_item.init_eod);
                cur_ngs = trial;
                continue;
            }
        }
        flush(
            &mut cur_acc,
            &mut cur_eod,
            &mut cur_ngs,
            pending_suffixes,
            &mut out_indices,
        );
        cur_acc.extend_from_slice(&suf_item.init_accept);
        cur_eod.extend_from_slice(&suf_item.init_eod);
        cur_ngs.push(sg);
    }
    flush(
        &mut cur_acc,
        &mut cur_eod,
        &mut cur_ngs,
        pending_suffixes,
        &mut out_indices,
    );
    out_indices
}

pub fn compile_rose(
    builder: &mut BytecodeBuilder,
    patterns: &[Pattern<'_>],
    rm: &mut ReportManager,
    platform: Platform,
) -> Result<CompiledRoseArtifacts, CompileError> {
    let mode = builder.mode();
    let mut floating_lits: Vec<LiteralDef> = Vec::new();
    let mut anchored_lits: Vec<LiteralDef> = Vec::new();
    let mut sep_entries: Vec<SepEntry> = Vec::new();
    let mut max_anchored_lit_len = 0u32;
    let mut roles: Vec<RoseRoleEntry> = Vec::new();
    let mut contiguous_lbs: Vec<ContiguousLookbehind> = Vec::new();
    let mut anchored_runs: Vec<AnchoredCharRun> = Vec::new();
    let mut pending_suffixes: Vec<PendingSuffix> = Vec::new();
    let mut grouped_suffix_triggers: IndexMap<(bool, bool, Vec<Vec<u8>>), Vec<SuffixExtracted>> =
        IndexMap::new();
    let mut grouped_lookarounds: IndexMap<
        (Vec<([u64; 4], u32, u8)>, bool, Vec<Vec<u8>>),
        (
            Vec<LookaroundCheck>,
            Vec<(Option<SuffixExtracted>, ReportId)>,
        ),
    > = IndexMap::new();
    let mut grouped_leftfixes: IndexMap<
        (u32, u32, bool, Vec<Vec<u8>>),
        Vec<(Option<SuffixExtracted>, ReportId)>,
    > = IndexMap::new();
    let mut leftfix_key_map: IndexMap<String, u32> = IndexMap::new();
    let mut leftfix_graphs: Vec<NgGraph> = Vec::new();
    let mut pending_lbr_specs: Vec<(ReportId, bool, u64, crate::nfa::lbr::ExtractedLbrSpec)> =
        Vec::new();
    let mut hot_lbr_counter = 0usize;
    let mut cold_lbr_counter = 0usize;
    let mut anchored_graphs: Vec<NgGraph> = Vec::new();
    let mut outfix_graphs: Vec<NgGraph> = Vec::new();
    let mut eba_anchored_raws: Vec<(crate::nfa::mcclellan::RawDfa, u32)> = Vec::new();
    let mut eba_outfix_raws: Vec<(crate::nfa::mcclellan::RawDfa, u32)> = Vec::new();
    let mut som_graphs: Vec<NgGraph> = Vec::new();
    let mut logical_specs: Vec<(Pattern<'_>, LogicalOp)> = Vec::new();

    let mut bos_reports: Vec<ReportId> = Vec::new();
    let mut empty_eod_reports: Vec<ReportId> = Vec::new();
    let mut history_required = 0u32;
    let mut defined_pattern_ids: FxHashMap<PatternId, bool> = FxHashMap::default();

    let has_any_logical = patterns.iter().any(|p| {
        p.flags.contains(PatternFlags::COMBINATION)
            || matches!(p.expression, Expression::Logical(_))
    });
    let mut live_logical_refs: rustc_hash::FxHashSet<PatternId> = rustc_hash::FxHashSet::default();
    if has_any_logical {
        let mut pre_arena = RegArena::new();
        let mut pre_regs: FxHashMap<PatternId, RegId> = FxHashMap::default();
        if patterns.len() <= 64 {
            for p in patterns {
                if p.flags.contains(PatternFlags::COMBINATION)
                    || matches!(p.expression, Expression::Logical(_))
                {
                    continue;
                }
                let reg_opt = match p.expression {
                    Expression::Regex(s) if p.flags.contains(PatternFlags::EXTENDED_BOOL) => {
                        parse_extended_regex(&mut pre_arena, s, p.flags).ok()
                    }
                    Expression::Regex(s) => parse_regex_pattern(p.id, s, p.flags)
                        .ok()
                        .and_then(|pr| lower_hir(&mut pre_arena, &pr.hir).ok())
                        .or_else(|| parse_pcre_lookaround_regex(&mut pre_arena, s, p.flags).ok()),
                    Expression::Literal(b) => {
                        let esc = crate::api::escape_bytes_to_regex(b);
                        parse_pcre_lookaround_regex(&mut pre_arena, &esc, p.flags).ok()
                    }
                    Expression::Logical(_) => None,
                };
                if let Some(r) = reg_opt {
                    pre_regs.insert(p.id, r);
                }
            }
        }
        for p in patterns {
            let l_str = if p.flags.contains(PatternFlags::COMBINATION) {
                match p.expression {
                    Expression::Logical(s) | Expression::Regex(s) => Some(s),
                    Expression::Literal(_) => {
                        return Err(CompileError::Unsupported {
                            id: p.id,
                            reason: "COMBINATION flag requires logical expression string",
                        });
                    }
                }
            } else if let Expression::Logical(s) = p.expression {
                Some(s)
            } else {
                None
            };
            if let Some(expr_str) = l_str {
                if p.ext.is_some_and(|e| e.has_entropy_bounds()) {
                    return Err(CompileError::Unsupported {
                        id: p.id,
                        reason: "entropy bounds are not supported directly on logical combination rules; attach them to sub-patterns",
                    });
                }
                let raw_ast =
                    parse_logical_combination(expr_str).map_err(|e| CompileError::Syntax {
                        id: p.id,
                        message: e.to_string(),
                    })?;
                let ast = if pre_regs.is_empty() {
                    raw_ast
                } else {
                    simplify_logical_ast(raw_ast, &mut pre_arena, &pre_regs)
                };
                collect_logical_refs(&ast, &mut live_logical_refs);
                logical_specs.push((*p, ast));
            }
        }
    }

    for pat in patterns {
        defined_pattern_ids.insert(pat.id, true);
        if pat.flags.contains(PatternFlags::COMBINATION)
            || matches!(pat.expression, Expression::Logical(_))
        {
            continue;
        }

        let som = if pat.flags.contains(PatternFlags::SOM_LEFTMOST) {
            SomMode::Leftmost
        } else {
            SomMode::None
        };
        let needs_som_tracking = som == SomMode::Leftmost
            || pat
                .ext
                .is_some_and(|e| e.min_length.unwrap_or(0) > 0 || e.has_entropy_bounds());
        let fuzzy_dist = pat.ext.and_then(|e| {
            e.hamming_distance
                .map(|d| (d, true))
                .or_else(|| e.edit_distance.map(|d| (d, false)))
        });

        if let Expression::Literal(raw_lit) = pat.expression
            && fuzzy_dist.is_none()
        {
            if raw_lit.is_empty() {
                if !pat.flags.contains(PatternFlags::ALLOWEMPTY) {
                    return Err(CompileError::MatchesEmpty { id: pat.id });
                }
                let rep = rm.register_external(pat.id, pat.flags, pat.ext, som);
                bos_reports.push(rep);
                continue;
            }
            let rep = rm.register_external(pat.id, pat.flags, pat.ext, som);
            let ekey = report_ekey(rm, rep);
            let is_ci = pat.flags.contains(PatternFlags::CASELESS);
            if raw_lit.len() == 1
                && ekey != u32::MAX
                && pat
                    .ext
                    .is_none_or(|e| e.min_length.unwrap_or(0) <= 1 && !e.has_entropy_bounds())
            {
                let ext_v = pat.ext.unwrap_or_default();
                sep_entries.push(SepEntry::from_single_byte(
                    raw_lit[0],
                    is_ci,
                    ext_v.min_offset.unwrap_or(0),
                    ext_v.max_offset.unwrap_or(u64::MAX),
                    rep,
                    ekey,
                ));
            } else {
                history_required = history_required.max(raw_lit.len().saturating_sub(1) as u32);
                floating_lits.push(LiteralDef {
                    bytes: raw_lit.to_vec(),
                    caseless: is_ci,
                    groups: 1,
                    report_id: rep,
                    ekey,
                    bucket: 0,
                });
            }
            continue;
        }

        let owned_escaped;
        let expr_str = match pat.expression {
            Expression::Regex(s) => s,
            Expression::Literal(b) => {
                owned_escaped = crate::api::escape_bytes_to_regex(b);
                &owned_escaped
            }
            Expression::Logical(_) => unreachable!("handled in logical pre-pass"),
        };

        if pat.flags.contains(PatternFlags::EXTENDED_BOOL) {
            if pat.flags.contains(PatternFlags::QUIET) && !live_logical_refs.contains(&pat.id) {
                let mut check_arena = RegArena::new();
                parse_extended_regex(&mut check_arena, expr_str, pat.flags)
                    .map_err(|e| map_eba_error(pat.id, e))?;
                continue;
            }
            compile_eba_pattern_to_raws(
                pat,
                expr_str,
                true,
                mode,
                needs_som_tracking,
                fuzzy_dist.is_some(),
                rm,
                &mut bos_reports,
                &mut empty_eod_reports,
                &mut eba_anchored_raws,
                &mut eba_outfix_raws,
            )?;
            continue;
        }

        let parsed = match parse_regex_pattern(pat.id, expr_str, pat.flags) {
            Ok(p) => p,
            Err(e) => {
                if !pat.flags.contains(PatternFlags::PREFILTER)
                    && (expr_str.contains("(?=")
                        || expr_str.contains("(?!")
                        || expr_str.contains("(?<=")
                        || expr_str.contains("(?<!"))
                {
                    if pat.flags.contains(PatternFlags::QUIET)
                        && !live_logical_refs.contains(&pat.id)
                    {
                        let mut check_arena = RegArena::new();
                        parse_pcre_lookaround_regex(&mut check_arena, expr_str, pat.flags)
                            .map_err(|er| map_eba_error(pat.id, er))?;
                        continue;
                    }
                    compile_eba_pattern_to_raws(
                        pat,
                        expr_str,
                        false,
                        mode,
                        needs_som_tracking,
                        fuzzy_dist.is_some(),
                        rm,
                        &mut bos_reports,
                        &mut empty_eod_reports,
                        &mut eba_anchored_raws,
                        &mut eba_outfix_raws,
                    )?;
                    continue;
                }
                return Err(CompileError::Syntax {
                    id: pat.id,
                    message: e.to_string(),
                });
            }
        };

        if pat.flags.contains(PatternFlags::QUIET) && !live_logical_refs.contains(&pat.id) {
            let mut check_rm = ReportManager::new();
            let _ = build_pattern_graph(&parsed, pat.ext, &mut check_rm)?;
            continue;
        }

        if mode != ModeTag::Block && pat.ext.is_some_and(|e| e.has_entropy_bounds()) {
            let req = match hir_max_byte_len(&parsed.hir) {
                Some(max_l) if max_l <= 4096 => max_l.saturating_sub(1),
                _ => 1024,
            };
            history_required = history_required.max(req.min(16384) as u32);
        }

        let mut residual_parsed_opt: Option<ParsedRegex> = None;

        if fuzzy_dist.is_none() && !needs_som_tracking {
            let norm_parsed = if !parsed.effective_flags.contains(PatternFlags::UCP) {
                let mut np = ParsedRegex {
                    id: parsed.id,
                    hir: normalize_hir_for_rose(&parsed.hir),
                    effective_flags: parsed.effective_flags,
                    extracted: Default::default(),
                };
                np.extracted.literals_caseless = parsed.extracted.literals_caseless;
                np
            } else {
                parsed.clone()
            };

            let mut try_emit_one = |sub_parsed: &ParsedRegex, rm_ref: &mut ReportManager| -> bool {
                if !sub_parsed.effective_flags.contains(PatternFlags::UCP)
                    && sub_parsed
                        .effective_flags
                        .contains(PatternFlags::SINGLEMATCH)
                    && !sub_parsed.effective_flags.contains(PatternFlags::QUIET)
                    && pat
                        .ext
                        .is_none_or(|e| e.min_length.unwrap_or(0) <= 1 && !e.has_entropy_bounds())
                    && let Some(reach) = extract_single_byte_reach(&sub_parsed.hir)
                    && !reach.is_empty()
                {
                    let rep =
                        rm_ref.register_external(pat.id, sub_parsed.effective_flags, pat.ext, som);
                    let ekey = report_ekey(rm_ref, rep);
                    if ekey != u32::MAX {
                        let ext_v = pat.ext.unwrap_or_default();
                        sep_entries.push(SepEntry::from_reach(
                            reach,
                            ext_v.min_offset.unwrap_or(0),
                            ext_v.max_offset.unwrap_or(u64::MAX),
                            rep,
                            ekey,
                        ));
                        return true;
                    }
                }

                if let Some(exact_lits) = is_pure_unanchored_exact_literals(sub_parsed) {
                    let is_ci = sub_parsed.extracted.literals_caseless;
                    let rep =
                        rm_ref.register_external(pat.id, sub_parsed.effective_flags, pat.ext, som);
                    let ekey = report_ekey(rm_ref, rep);
                    if ekey != u32::MAX
                        && pat.ext.is_none_or(|e| {
                            e.min_length.unwrap_or(0) <= 1 && !e.has_entropy_bounds()
                        })
                        && exact_lits.iter().any(|b| b.len() == 1)
                    {
                        let ext_v = pat.ext.unwrap_or_default();
                        let mut sep_reach = CharReach::empty();
                        for lit_bytes in exact_lits {
                            if lit_bytes.len() == 1 {
                                if is_ci {
                                    sep_reach |= CharReach::from_byte_caseless(lit_bytes[0]);
                                } else {
                                    sep_reach.set(lit_bytes[0]);
                                }
                            } else {
                                history_required =
                                    history_required.max(lit_bytes.len().saturating_sub(1) as u32);
                                floating_lits.push(LiteralDef {
                                    bytes: lit_bytes,
                                    caseless: is_ci,
                                    groups: 1,
                                    report_id: rep,
                                    ekey: u32::MAX,
                                    bucket: 0,
                                });
                            }
                        }
                        if !sep_reach.is_empty() {
                            sep_entries.push(SepEntry::from_reach(
                                sep_reach,
                                ext_v.min_offset.unwrap_or(0),
                                ext_v.max_offset.unwrap_or(u64::MAX),
                                rep,
                                ekey,
                            ));
                        }
                    } else {
                        let lit_ekey = if exact_lits.len() == 1 {
                            ekey
                        } else {
                            u32::MAX
                        };
                        for lit_bytes in exact_lits {
                            history_required =
                                history_required.max(lit_bytes.len().saturating_sub(1) as u32);
                            floating_lits.push(LiteralDef {
                                bytes: lit_bytes,
                                caseless: is_ci,
                                groups: 1,
                                report_id: rep,
                                ekey: lit_ekey,
                                bucket: 0,
                            });
                        }
                    }
                    return true;
                }

                if mode == ModeTag::Block
                    && !sub_parsed.effective_flags.contains(PatternFlags::UCP)
                    && let Some((reach, min_l, max_l)) =
                        try_extract_anchored_char_run(&sub_parsed.hir)
                {
                    let ext_rep =
                        rm_ref.register_external(pat.id, sub_parsed.effective_flags, pat.ext, som);
                    let inv = !reach;
                    let has_all_reach = u8::from(inv.is_empty());
                    let inv_truffle = TruffleMask::from_bits(&inv.0);
                    anchored_runs.push(AnchoredCharRun {
                        inv_truffle,
                        min_len: min_l,
                        max_len: max_l,
                        report_id: ext_rep,
                        has_all_reach,
                        pad: [0; 19],
                    });
                    return true;
                }

                let is_ci = sub_parsed.extracted.literals_caseless;
                if !sub_parsed.effective_flags.contains(PatternFlags::UCP)
                    && let Some(lbr_spec) = try_extract_lbr_chain(&sub_parsed.hir, is_ci)
                {
                    let prefer_leftfix = if !lbr_spec.start_anchored && lbr_spec.stages.len() >= 2 {
                        let s0 = score_lit_set(&lbr_spec.stages[0], is_ci);
                        let s_min = lbr_spec.stages[1..]
                            .iter()
                            .map(|st| score_lit_set(st, is_ci))
                            .min()
                            .unwrap_or(s0);
                        s0 > 2_000_000
                            && s0 > s_min.saturating_mul(6)
                            && try_extract_leftfix_trigger(
                                sub_parsed,
                                pat.ext,
                                mode,
                                &mut ReportManager::new(),
                            )
                            .is_some()
                    } else {
                        false
                    };
                    if !prefer_leftfix {
                        let ext_rep = rm_ref.register_external(
                            pat.id,
                            sub_parsed.effective_flags,
                            pat.ext,
                            som,
                        );
                        let ekey = report_ekey(rm_ref, ext_rep);
                        if lbr_spec.gaps.is_empty() && lbr_spec.start_anchored {
                            let lit_ekey = if lbr_spec.stages[0].len() == 1 {
                                ekey
                            } else {
                                u32::MAX
                            };
                            for lit_bytes in &lbr_spec.stages[0] {
                                max_anchored_lit_len =
                                    max_anchored_lit_len.max(lit_bytes.len() as u32);
                                history_required =
                                    history_required.max(lit_bytes.len().saturating_sub(1) as u32);
                                anchored_lits.push(LiteralDef {
                                    bytes: lit_bytes.clone(),
                                    caseless: is_ci,
                                    groups: 1,
                                    report_id: ext_rep,
                                    ekey: lit_ekey,
                                    bucket: 0,
                                });
                            }
                            return true;
                        }

                        let lbr_idx = pending_lbr_specs.len() as u32;
                        let s0 = score_lit_set(&lbr_spec.stages[0], is_ci);
                        let downstream_group = if s0 >= 120_000 {
                            let slot = hot_lbr_counter % 16;
                            hot_lbr_counter += 1;
                            1u64 << (48 + slot)
                        } else {
                            let slot = cold_lbr_counter % 47;
                            cold_lbr_counter += 1;
                            1u64 << (1 + slot)
                        };
                        for (s_i, stage_lits) in lbr_spec.stages.iter().enumerate() {
                            let role_idx = roles.len() as u32;
                            roles.push(RoseRoleEntry {
                                lookarounds: SliceOffset::empty(),
                                target_index: lbr_idx,
                                aux_index: u32::MAX,
                                ext_report: ext_rep,
                                stage_or_win: s_i as u32,
                                kind: ROLE_LBR_STAGE,
                                pad: [0; 3],
                            });
                            let internal_rep = rm_ref.register_internal_role(role_idx, 0);
                            let lit_group = if s_i == 0 { 1u64 } else { downstream_group };
                            for lit_bytes in stage_lits {
                                history_required = history_required.max(lit_bytes.len() as u32);
                                if s_i == 0 && lbr_spec.start_anchored {
                                    max_anchored_lit_len =
                                        max_anchored_lit_len.max(lit_bytes.len() as u32);
                                    anchored_lits.push(LiteralDef {
                                        bytes: lit_bytes.clone(),
                                        caseless: is_ci,
                                        groups: 1,
                                        report_id: internal_rep,
                                        ekey: u32::MAX,
                                        bucket: 0,
                                    });
                                } else {
                                    floating_lits.push(LiteralDef {
                                        bytes: lit_bytes.clone(),
                                        caseless: is_ci,
                                        groups: lit_group,
                                        report_id: internal_rep,
                                        ekey: u32::MAX,
                                        bucket: 0,
                                    });
                                }
                            }
                        }
                        pending_lbr_specs.push((ext_rep, is_ci, downstream_group, lbr_spec));
                        return true;
                    }
                }

                let allow_short_anchor = mode == ModeTag::Block && patterns.len() <= 4;
                if let Some(la) = try_extract_lookaround_lit_ex(
                    sub_parsed,
                    pat.ext,
                    mode,
                    allow_short_anchor,
                    rm_ref,
                ) {
                    let canon_lits = canonicalize_lits(&la.trigger_lits, la.caseless);
                    if let Some(contig) = la.contiguous {
                        let (aux_suf, ext_rep) = if let Some(suf) = la.suffix {
                            let idx = pending_suffixes.len() as u32;
                            pending_suffixes.push(PendingSuffix {
                                init_accept: suf.init_accept,
                                init_eod: suf.init_eod,
                                ng: suf.suffix_ng,
                            });
                            (idx, ReportId(0))
                        } else {
                            (
                                u32::MAX,
                                rm_ref.register_external(
                                    pat.id,
                                    sub_parsed.effective_flags,
                                    pat.ext,
                                    som,
                                ),
                            )
                        };
                        if mode != ModeTag::Block {
                            history_required =
                                history_required.max(contig.back_start + contig.min_count);
                        }
                        let c_idx = contiguous_lbs.len() as u32;
                        contiguous_lbs.push(contig);
                        let role_idx = roles.len() as u32;
                        roles.push(RoseRoleEntry {
                            lookarounds: SliceOffset::empty(),
                            target_index: c_idx,
                            aux_index: aux_suf,
                            ext_report: ext_rep,
                            stage_or_win: 0,
                            kind: ROLE_CONTIGUOUS_LOOKBEHIND,
                            pad: [0; 3],
                        });
                        let internal_rep = rm_ref.register_internal_role(role_idx, 0);
                        for lit_bytes in canon_lits {
                            if mode != ModeTag::Block {
                                history_required =
                                    history_required.max(lit_bytes.len().saturating_sub(1) as u32);
                            }
                            floating_lits.push(LiteralDef {
                                bytes: lit_bytes,
                                caseless: la.caseless,
                                groups: 1,
                                report_id: internal_rep,
                                ekey: u32::MAX,
                                bucket: 0,
                            });
                        }
                    } else {
                        let max_rel_back =
                            la.checks.iter().map(|c| c.back_offset).max().unwrap_or(0);
                        if mode != ModeTag::Block {
                            let max_lit_l =
                                canon_lits.iter().map(|b| b.len() as u32).max().unwrap_or(0);
                            if max_rel_back > 0 {
                                history_required =
                                    history_required.max(max_lit_l + max_rel_back - 1);
                            } else {
                                history_required =
                                    history_required.max(max_lit_l.saturating_sub(1));
                            }
                        }
                        let ext_rep = if la.suffix.is_none() {
                            rm_ref.register_external(
                                pat.id,
                                sub_parsed.effective_flags,
                                pat.ext,
                                som,
                            )
                        } else {
                            ReportId(0)
                        };
                        let chk_key: Vec<([u64; 4], u32, u8)> = la
                            .checks
                            .iter()
                            .map(|c| (c.reach.0, c.back_offset, c.bos_ok))
                            .collect();
                        let entry = grouped_lookarounds
                            .entry((chk_key, la.caseless, canon_lits))
                            .or_insert_with(|| (la.checks, Vec::new()));
                        entry.1.push((la.suffix, ext_rep));
                    }
                    return true;
                }

                if let Some(mut suf_ext) = try_extract_lit_suffix(sub_parsed, pat.ext, mode, rm_ref)
                {
                    let start_anch = suf_ext.start_anchored;
                    let s_ci = suf_ext.caseless;
                    let canon_lits = canonicalize_lits(&suf_ext.trigger_lits, s_ci);
                    suf_ext.trigger_lits = canon_lits.clone();
                    grouped_suffix_triggers
                        .entry((start_anch, s_ci, canon_lits))
                        .or_default()
                        .push(suf_ext);
                    return true;
                }

                if let Some(lf_ext) = try_extract_leftfix_trigger_ex(
                    sub_parsed,
                    pat.ext,
                    mode,
                    allow_short_anchor,
                    rm_ref,
                ) {
                    let lf_idx = if let Some(&existing) = leftfix_key_map.get(&lf_ext.leftfix_key) {
                        existing
                    } else {
                        let idx = leftfix_graphs.len() as u32;
                        leftfix_key_map.insert(lf_ext.leftfix_key, idx);
                        leftfix_graphs.push(lf_ext.leftfix_ng);
                        idx
                    };
                    let canon_lits = canonicalize_lits(&lf_ext.trigger_lits, lf_ext.caseless);
                    if mode != ModeTag::Block && lf_ext.max_window != u32::MAX {
                        for lit_bytes in &canon_lits {
                            history_required =
                                history_required.max(lf_ext.max_window + (lit_bytes.len() as u32));
                        }
                    }
                    let ext_rep = if lf_ext.suffix.is_none() {
                        rm_ref.register_external(pat.id, sub_parsed.effective_flags, pat.ext, som)
                    } else {
                        ReportId(0)
                    };
                    grouped_leftfixes
                        .entry((lf_idx, lf_ext.max_window, lf_ext.caseless, canon_lits))
                        .or_default()
                        .push((lf_ext.suffix, ext_rep));
                    return true;
                }

                false
            };

            if try_emit_one(&norm_parsed, rm) {
                continue;
            }

            if !norm_parsed.effective_flags.contains(PatternFlags::UCP) {
                if let Some(expanded) = expand_small_hir_alternations(
                    &norm_parsed.hir,
                    norm_parsed.extracted.literals_caseless,
                    128,
                )
                .filter(|v| v.len() > 1)
                {
                    let can_all = expanded.iter().all(|br_hir| {
                        let mut br_parsed = ParsedRegex {
                            id: norm_parsed.id,
                            hir: br_hir.clone(),
                            effective_flags: norm_parsed.effective_flags,
                            extracted: Default::default(),
                        };
                        br_parsed.extracted.literals_caseless =
                            norm_parsed.extracted.literals_caseless;
                        can_decompose_single(&br_parsed, pat.ext, mode)
                    });
                    if can_all {
                        for br_hir in expanded {
                            let mut br_parsed = ParsedRegex {
                                id: norm_parsed.id,
                                hir: br_hir,
                                effective_flags: norm_parsed.effective_flags,
                                extracted: Default::default(),
                            };
                            br_parsed.extracted.literals_caseless =
                                norm_parsed.extracted.literals_caseless;
                            let ok = try_emit_one(&br_parsed, rm);
                            debug_assert!(ok);
                        }
                        continue;
                    }
                }

                if builder.automaton_backend() != crate::common::AutomatonBackend::Legacy
                    && let Some(top_branches) = flatten_top_alternation(&norm_parsed.hir, 1024)
                {
                    let mut any_emitted = false;
                    let mut residual = Vec::new();
                    for br_hir in top_branches {
                        let mut br_parsed = ParsedRegex {
                            id: norm_parsed.id,
                            hir: br_hir.clone(),
                            effective_flags: norm_parsed.effective_flags,
                            extracted: Default::default(),
                        };
                        br_parsed.extracted.literals_caseless =
                            norm_parsed.extracted.literals_caseless;
                        if try_emit_one(&br_parsed, rm) {
                            any_emitted = true;
                        } else {
                            residual.push(br_hir);
                        }
                    }
                    if residual.len() >= 2 && residual.len() <= 16 {
                        let mut sub_arena = RegArena::new();
                        let lowered: Vec<Option<RegId>> = residual
                            .iter()
                            .map(|h| lower_hir(&mut sub_arena, h).ok())
                            .collect();
                        let mut drop_res = vec![false; residual.len()];
                        for i in 0..residual.len() {
                            if drop_res[i] {
                                continue;
                            }
                            let Some(ri) = lowered[i] else {
                                continue;
                            };
                            for j in 0..residual.len() {
                                if i == j || drop_res[j] {
                                    continue;
                                }
                                let Some(rj) = lowered[j] else {
                                    continue;
                                };
                                if is_end_offset_subsumed(&mut sub_arena, ri, rj, 256) == Some(true)
                                {
                                    drop_res[i] = true;
                                    any_emitted = true;
                                    break;
                                }
                            }
                        }
                        if drop_res.iter().any(|&d| d) {
                            let mut kept = Vec::with_capacity(residual.len());
                            for (h, d) in residual.into_iter().zip(drop_res) {
                                if !d {
                                    kept.push(h);
                                }
                            }
                            residual = kept;
                        }
                    }
                    if any_emitted {
                        if residual.is_empty() {
                            continue;
                        }
                        let rem_hir = if residual.len() == 1 {
                            residual.pop().unwrap()
                        } else {
                            regex_syntax::hir::Hir::alternation(residual)
                        };
                        let mut rem_parsed = ParsedRegex {
                            id: parsed.id,
                            hir: rem_hir,
                            effective_flags: parsed.effective_flags,
                            extracted: Default::default(),
                        };
                        rem_parsed.extracted.literals_caseless = parsed.extracted.literals_caseless;
                        residual_parsed_opt = Some(rem_parsed);
                    }
                } else if let Some(top_branches) = flatten_top_alternation(&norm_parsed.hir, 128) {
                    let can_all = top_branches.iter().all(|br_hir| {
                        let mut br_parsed = ParsedRegex {
                            id: norm_parsed.id,
                            hir: br_hir.clone(),
                            effective_flags: norm_parsed.effective_flags,
                            extracted: Default::default(),
                        };
                        br_parsed.extracted.literals_caseless =
                            norm_parsed.extracted.literals_caseless;
                        can_decompose_single(&br_parsed, pat.ext, mode)
                    });
                    if can_all {
                        for br_hir in top_branches {
                            let mut br_parsed = ParsedRegex {
                                id: norm_parsed.id,
                                hir: br_hir,
                                effective_flags: norm_parsed.effective_flags,
                                extracted: Default::default(),
                            };
                            br_parsed.extracted.literals_caseless =
                                norm_parsed.extracted.literals_caseless;
                            let ok = try_emit_one(&br_parsed, rm);
                            debug_assert!(ok);
                        }
                        continue;
                    }
                }
            }
        }

        let graph_parsed = residual_parsed_opt.as_ref().unwrap_or(&parsed);
        let mut g = build_pattern_graph(graph_parsed, pat.ext, rm)?;
        if let Some((dist, is_hamming)) = fuzzy_dist {
            g = apply_fuzzy_graph(
                &g,
                dist,
                is_hamming,
                parsed.effective_flags.contains(PatternFlags::ALLOWEMPTY),
                pat.id,
            )?;
        }

        bos_reports.extend_from_slice(&g.vertices[NG_START].accept_reports);
        bos_reports.extend_from_slice(&g.vertices[NG_START_DS].accept_reports);
        empty_eod_reports.extend_from_slice(&g.vertices[NG_START].eod_reports);
        empty_eod_reports.extend_from_slice(&g.vertices[NG_START_DS].eod_reports);

        if g.vertices.len() <= NG_NUM_SPECIALS {
            continue;
        }

        if needs_som_tracking {
            som_graphs.push(g);
        } else if is_strictly_start_anchored(&g) {
            anchored_graphs.push(g);
        } else {
            outfix_graphs.push(g);
        }
    }

    for ((_, la_ci, trigger_lits), (checks, mut items)) in grouped_lookarounds {
        let la_off = builder.push_slice(&checks);
        if items.len() == 1 && items[0].0.is_none() {
            let ext_rep = items[0].1;
            let role_idx = roles.len() as u32;
            roles.push(RoseRoleEntry {
                lookarounds: la_off,
                target_index: 0,
                aux_index: u32::MAX,
                ext_report: ext_rep,
                stage_or_win: 0,
                kind: ROLE_LOOKAROUND_REPORT,
                pad: [0; 3],
            });
            let internal_rep = rm.register_internal_role(role_idx, 0);
            for lit_bytes in &trigger_lits {
                floating_lits.push(LiteralDef {
                    bytes: lit_bytes.clone(),
                    caseless: la_ci,
                    groups: 1,
                    report_id: internal_rep,
                    ekey: u32::MAX,
                    bucket: 0,
                });
            }
        } else {
            let suf_group: Vec<SuffixExtracted> = items
                .drain(..)
                .map(|(opt_suf, ext_rep)| {
                    opt_suf.unwrap_or_else(|| SuffixExtracted {
                        start_anchored: false,
                        trigger_lits: Vec::new(),
                        caseless: la_ci,
                        init_accept: vec![ext_rep],
                        init_eod: Vec::new(),
                        suffix_ng: None,
                    })
                })
                .collect();
            for suf_idx in batch_merge_suffixes(suf_group, &mut pending_suffixes) {
                let role_idx = roles.len() as u32;
                roles.push(RoseRoleEntry {
                    lookarounds: la_off,
                    target_index: 0,
                    aux_index: suf_idx,
                    ext_report: ReportId(0),
                    stage_or_win: 0,
                    kind: ROLE_LOOKAROUND_REPORT,
                    pad: [0; 3],
                });
                let internal_rep = rm.register_internal_role(role_idx, 0);
                for lit_bytes in &trigger_lits {
                    floating_lits.push(LiteralDef {
                        bytes: lit_bytes.clone(),
                        caseless: la_ci,
                        groups: 1,
                        report_id: internal_rep,
                        ekey: u32::MAX,
                        bucket: 0,
                    });
                }
            }
        }
    }

    for ((lf_idx, max_win, lf_ci, trigger_lits), mut items) in grouped_leftfixes {
        if items.len() == 1 && items[0].0.is_none() {
            let ext_rep = items[0].1;
            let role_idx = roles.len() as u32;
            roles.push(RoseRoleEntry {
                lookarounds: SliceOffset::empty(),
                target_index: lf_idx,
                aux_index: u32::MAX,
                ext_report: ext_rep,
                stage_or_win: max_win,
                kind: ROLE_LEFTFIX,
                pad: [0; 3],
            });
            let internal_rep = rm.register_internal_role(role_idx, 0);
            for lit_bytes in &trigger_lits {
                floating_lits.push(LiteralDef {
                    bytes: lit_bytes.clone(),
                    caseless: lf_ci,
                    groups: 1,
                    report_id: internal_rep,
                    ekey: u32::MAX,
                    bucket: 0,
                });
            }
        } else {
            let suf_group: Vec<SuffixExtracted> = items
                .drain(..)
                .map(|(opt_suf, ext_rep)| {
                    opt_suf.unwrap_or_else(|| SuffixExtracted {
                        start_anchored: false,
                        trigger_lits: Vec::new(),
                        caseless: lf_ci,
                        init_accept: vec![ext_rep],
                        init_eod: Vec::new(),
                        suffix_ng: None,
                    })
                })
                .collect();
            for suf_idx in batch_merge_suffixes(suf_group, &mut pending_suffixes) {
                let role_idx = roles.len() as u32;
                roles.push(RoseRoleEntry {
                    lookarounds: SliceOffset::empty(),
                    target_index: lf_idx,
                    aux_index: suf_idx,
                    ext_report: ReportId(0),
                    stage_or_win: max_win,
                    kind: ROLE_LEFTFIX,
                    pad: [0; 3],
                });
                let internal_rep = rm.register_internal_role(role_idx, 0);
                for lit_bytes in &trigger_lits {
                    floating_lits.push(LiteralDef {
                        bytes: lit_bytes.clone(),
                        caseless: lf_ci,
                        groups: 1,
                        report_id: internal_rep,
                        ekey: u32::MAX,
                        bucket: 0,
                    });
                }
            }
        }
    }

    for ((start_anch, s_ci, trigger_lits), suf_group) in grouped_suffix_triggers {
        for suf_idx in batch_merge_suffixes(suf_group, &mut pending_suffixes) {
            let role_idx = roles.len() as u32;
            roles.push(RoseRoleEntry {
                lookarounds: SliceOffset::empty(),
                target_index: suf_idx,
                aux_index: u32::MAX,
                ext_report: ReportId(0),
                stage_or_win: 0,
                kind: ROLE_SUFFIX_TRIGGER,
                pad: [0; 3],
            });
            let internal_rep = rm.register_internal_role(role_idx, 0);
            for lit_bytes in &trigger_lits {
                history_required = history_required.max(lit_bytes.len().saturating_sub(1) as u32);
                if start_anch {
                    max_anchored_lit_len = max_anchored_lit_len.max(lit_bytes.len() as u32);
                    anchored_lits.push(LiteralDef {
                        bytes: lit_bytes.clone(),
                        caseless: s_ci,
                        groups: 1,
                        report_id: internal_rep,
                        ekey: u32::MAX,
                        bucket: 0,
                    });
                } else {
                    floating_lits.push(LiteralDef {
                        bytes: lit_bytes.clone(),
                        caseless: s_ci,
                        groups: 1,
                        report_id: internal_rep,
                        ekey: u32::MAX,
                        bucket: 0,
                    });
                }
            }
        }
    }

    bos_reports.sort_unstable();
    bos_reports.dedup();
    empty_eod_reports.sort_unstable();
    empty_eod_reports.dedup();

    let mut pat_to_lkey: FxHashMap<PatternId, u32> = FxHashMap::default();
    let mut logical_prog: Vec<LogicalElem> = Vec::new();
    let mut combinations: Vec<CombinationDef> = Vec::new();
    let mut pat_subscribers: FxHashMap<PatternId, Vec<u32>> = FxHashMap::default();
    let mut vacuous_combs: Vec<u32> = Vec::new();

    for (cpat, ast) in &logical_specs {
        let comb_idx = combinations.len() as u32;
        let prog_start = logical_prog.len() as u32;
        let mut refs = Vec::new();
        flatten_logical_rpn(ast, &mut pat_to_lkey, &mut refs, &mut logical_prog);
        for &rpid in &refs {
            if !defined_pattern_ids.contains_key(&rpid) {
                return Err(CompileError::Syntax {
                    id: cpat.id,
                    message: format!("unknown sub-pattern id {} in logical combination", rpid.0),
                });
            }
            pat_subscribers.entry(rpid).or_default().push(comb_idx);
        }
        let prog_len = (logical_prog.len() as u32) - prog_start;
        let slice = &logical_prog[prog_start as usize..(prog_start + prog_len) as usize];
        let eval_empty = eval_logical_rpn(slice, None);
        if eval_empty {
            vacuous_combs.push(comb_idx);
        }
        let rep = rm.register_external(cpat.id, cpat.flags, cpat.ext, SomMode::None);
        combinations.push(CombinationDef {
            prog_start,
            prog_len,
            report_id: rep,
            eval_on_empty: u8::from(eval_empty),
            pad: [0; 3],
        });
    }

    let mut logical_links: Vec<PatternLogicalLink> = Vec::new();
    let mut comb_subscriber_pool: Vec<u32> = Vec::new();
    let mut sorted_lkeys: Vec<(PatternId, u32)> = pat_to_lkey.into_iter().collect();
    sorted_lkeys.sort_by_key(|(pid, _)| pid.0);
    for (pid, lkey) in sorted_lkeys {
        let subs = pat_subscribers.get(&pid).cloned().unwrap_or_default();
        let c_start = comb_subscriber_pool.len() as u32;
        comb_subscriber_pool.extend_from_slice(&subs);
        logical_links.push(PatternLogicalLink {
            pattern_id: pid.0,
            lkey,
            comb_start: c_start,
            comb_len: subs.len() as u32,
        });
    }
    let lkey_count = logical_links.len() as u32;

    let initial_groups = 1u64;
    let floating_hwlm = if floating_lits.is_empty() {
        Offset::null()
    } else {
        compile_hwlm(builder, floating_lits, platform)
    };

    let anchored_hwlm = if anchored_lits.is_empty() {
        Offset::null()
    } else {
        compile_hwlm(builder, anchored_lits, platform)
    };

    let sep_off = if sep_entries.is_empty() {
        Offset::null()
    } else {
        compile_sep(builder, &sep_entries)
    };

    let mut max_auto_scratch = 0u32;
    let groups_state_off = 0u32;
    let mut stream_cursor = 8u32;

    let (mut anchored_headers, anch_scratch) = pack_anchored_dfas(builder, &anchored_graphs);
    max_auto_scratch = max_auto_scratch.max(anch_scratch);
    for (raw, single_rep_plus1) in eba_anchored_raws {
        let off = crate::nfa::compile_automaton_from_raw(builder, raw, false, single_rep_plus1);
        anchored_headers.push(*builder.peek_pod(off));
    }

    let anch_mmbit_off = stream_cursor;
    let anch_mmbit_bytes = MmBitLayout::new(anchored_headers.len() as u32).byte_len() as u32;
    stream_cursor = (stream_cursor + anch_mmbit_bytes).next_multiple_of(8);

    let anchored_state_off = stream_cursor;
    for ah in &anchored_headers {
        stream_cursor = (stream_cursor + ah.state_bytes).next_multiple_of(8);
    }

    let mut suffix_entries = Vec::with_capacity(pending_suffixes.len());
    for ps in pending_suffixes {
        let init_accept = if ps.init_accept.is_empty() {
            SliceOffset::empty()
        } else {
            builder.push_slice(&ps.init_accept)
        };
        let init_eod = if ps.init_eod.is_empty() {
            SliceOffset::empty()
        } else {
            builder.push_slice(&ps.init_eod)
        };
        let can_skip = ps.init_accept.is_empty() && ps.init_eod.is_empty();
        let (has_auto, can_skip_first, start_reach, auto, max_span) = if let Some(ref sg) = ps.ng {
            let mut sr = CharReach::empty();
            if can_skip {
                for &vi in &sg.vertices[NG_START].succs {
                    if vi >= NG_NUM_SPECIALS {
                        sr |= sg.vertices[vi].reach;
                    }
                }
            }
            let span = if builder.automaton_backend() == crate::common::AutomatonBackend::Legacy {
                u32::MAX
            } else {
                compute_anchored_dag_max_span(sg)
            };
            let off = compile_automaton(builder, sg);
            let hdr = *builder.peek_pod(off);
            max_auto_scratch = max_auto_scratch.max(hdr.scratch_bytes as u32);
            (1u8, u8::from(can_skip), sr, hdr, span)
        } else {
            (
                0u8,
                0u8,
                CharReach::empty(),
                AutomatonHeader::zeroed(),
                u32::MAX,
            )
        };
        suffix_entries.push(SuffixEntry {
            start_reach,
            auto,
            init_accept,
            init_eod,
            max_span,
            has_auto,
            can_skip_first,
            pad: [0; 22],
        });
    }

    let lf_dfa_limit = if mode == ModeTag::Block { 1024 } else { 512 };
    let mut leftfix_headers = Vec::with_capacity(leftfix_graphs.len());
    for lg in &leftfix_graphs {
        let off = compile_automaton_with_limit(builder, lg, lf_dfa_limit);
        let hdr = *builder.peek_pod(off);
        max_auto_scratch = max_auto_scratch.max(hdr.scratch_bytes as u32);
        leftfix_headers.push(hdr);
    }

    let lbr_mmbit_off = stream_cursor;
    let lbr_mmbit_bytes = MmBitLayout::new(pending_lbr_specs.len() as u32).byte_len() as u32;
    stream_cursor = (stream_cursor + lbr_mmbit_bytes).next_multiple_of(8);

    let lbr_state_off = stream_cursor;
    let mut lbr_headers: Vec<LbrChainHeader> = Vec::with_capacity(pending_lbr_specs.len());
    let mut lbr_gap_pool: Vec<LbrGapSpec> = Vec::new();
    for (ext_rep, is_ci, downstream_groups, lbr_spec) in pending_lbr_specs {
        let gap_start = lbr_gap_pool.len() as u32;
        let num_gaps = lbr_spec.gaps.len() as u32;
        let mut chain_cursor = 0u32;
        for (g_i, raw_g) in lbr_spec.gaps.iter().enumerate() {
            let next_lits = if raw_g.is_tail {
                None
            } else {
                Some(lbr_spec.stages[g_i + 1].as_slice())
            };
            let (gspec, hist_req) =
                make_gap_spec_packed(raw_g, next_lits, is_ci, &mut chain_cursor);
            history_required = history_required.max(hist_req);
            lbr_gap_pool.push(gspec);
        }
        lbr_headers.push(LbrChainHeader {
            downstream_groups,
            gaps: SliceOffset::new(gap_start, num_gaps),
            report_id: ext_rep,
            packed_bytes: u16::try_from(chain_cursor).expect("chain packed state exceeds u16"),
            lit_stage_count: lbr_spec.stages.len() as u8,
            has_tail_gap: u8::from(lbr_spec.has_tail_gap),
        });
    }

    let (mut outfix_headers, out_scratch) = pack_outfix_dfas(builder, &outfix_graphs);
    max_auto_scratch = max_auto_scratch.max(out_scratch);
    for (raw, single_rep_plus1) in eba_outfix_raws {
        let off = crate::nfa::compile_automaton_from_raw(builder, raw, true, single_rep_plus1);
        outfix_headers.push(*builder.peek_pod(off));
    }

    let outfix_state_off = stream_cursor;
    for oh in &outfix_headers {
        stream_cursor = (stream_cursor + oh.state_bytes).next_multiple_of(8);
    }

    let som_state_off = stream_cursor;
    let mut som_headers = Vec::new();
    let mut max_som_states = 0u32;
    if !som_graphs.is_empty() {
        for chunk in som_graphs.chunks(8) {
            let merged_som = merge_graphs(chunk);
            let resets: Vec<bool> = merged_som.vertices.iter().map(|v| v.som_reset).collect();
            let off = compile_som_automaton(builder, &merged_som, &resets);
            let hdr = *builder.peek_pod(off);
            let per_som_bytes = ((hdr.state_count + hdr.word_count) * 8).next_multiple_of(8);
            stream_cursor += per_som_bytes;
            max_som_states = max_som_states.max(hdr.state_count);
            som_headers.push(hdr);
        }
    }

    let lvec_state_off = stream_cursor;
    let lvec_bytes = MmBitLayout::new(lkey_count).byte_len() as u32;
    stream_cursor = (stream_cursor + lvec_bytes).next_multiple_of(8);

    let gap_pool_off = builder.push_slice(&lbr_gap_pool);
    for lhdr in &mut lbr_headers {
        let rel_start = lhdr.gaps.raw_offset();
        let g_len = lhdr.gaps.len() as u32;
        let abs_byte_off =
            gap_pool_off.raw_offset() + rel_start * (core::mem::size_of::<LbrGapSpec>() as u32);
        lhdr.gaps = SliceOffset::new(abs_byte_off, g_len);
    }

    let roles_off = builder.push_slice(&roles);
    let clbs_off = builder.push_slice(&contiguous_lbs);
    let anch_runs_off = builder.push_slice(&anchored_runs);
    let anch_autos_off = builder.push_slice(&anchored_headers);
    let suffixes_off = builder.push_slice(&suffix_entries);
    let leftfixes_off = builder.push_slice(&leftfix_headers);
    let lbr_off = builder.push_slice(&lbr_headers);
    let outfixes_off = builder.push_slice(&outfix_headers);
    let som_off = builder.push_slice(&som_headers);
    let lprog_off = builder.push_slice(&logical_prog);
    let combs_off = builder.push_slice(&combinations);
    let llinks_off = builder.push_slice(&logical_links);
    let cpool_off = builder.push_slice(&comb_subscriber_pool);
    let vcombs_off = builder.push_slice(&vacuous_combs);

    let rose_offset = builder.push_pod(&RoseHeader {
        initial_groups,
        floating_hwlm,
        anchored_hwlm,
        sep: sep_off,
        roles: roles_off,
        contiguous_lookbehinds: clbs_off,
        anchored_char_runs: anch_runs_off,
        anchored_autos: anch_autos_off,
        suffixes: suffixes_off,
        leftfixes: leftfixes_off,
        lbr_chains: lbr_off,
        lbr_gap_pool: gap_pool_off,
        outfixes: outfixes_off,
        som_engines: som_off,
        logical_prog: lprog_off,
        combinations: combs_off,
        logical_links: llinks_off,
        comb_subscriber_pool: cpool_off,
        vacuous_combs: vcombs_off,
        max_anchored_lit_len,
        lkey_count,
        history_required: if mode == ModeTag::Block {
            0
        } else {
            history_required
        },
        groups_state_off,
        anch_mmbit_off,
        anchored_state_off,
        lbr_mmbit_off,
        lbr_state_off,
        outfix_state_off,
        som_state_off,
        lvec_state_off,
        total_stream_bytes: stream_cursor,
        max_auto_scratch,
        max_som_states,
        pad: 0,
    });

    let scratch_state_bytes =
        stream_cursor + max_auto_scratch.max(64) + (max_som_states.max(1) * 16) + 256;

    Ok(CompiledRoseArtifacts {
        rose_offset,
        bos_reports,
        empty_eod_reports,
        history_len: if mode == ModeTag::Block {
            0
        } else {
            history_required
        },
        stream_state_bytes: stream_cursor,
        scratch_state_bytes,
    })
}
