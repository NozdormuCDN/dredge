use crate::common::{BytecodeBuilder, CharReach, ModeTag, Offset, ReportId, ReportManager};
use crate::compile::{
    NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph, build_pattern_graph, merge_graphs,
    reduce_graph,
};
use crate::lit::confirm::fold_ascii_upper;
use crate::nfa::lbr::{
    coalesce_lit_prefix_with_limit, extract_const_lit_set_with_limit, extract_single_byte_reach,
};
use crate::nfa::mcclellan::determinize_ng;
use crate::nfa::{AutomatonHeader, compile_automaton_fast_scan};
use crate::rose::{ContiguousLookbehind, LookaroundCheck};
use dredge_simd::TruffleMask;
use dredge_syntax::{ExprExt, ParsedRegex, PatternFlags};
use regex_syntax::hir::{Class, Hir, HirKind, Look, Repetition};

pub struct LookaroundLitExtracted {
    pub trigger_lits: Vec<Vec<u8>>,
    pub caseless: bool,
    pub checks: Vec<LookaroundCheck>,
    pub contiguous: Option<ContiguousLookbehind>,
    pub suffix: Option<SuffixExtracted>,
}

pub struct SuffixExtracted {
    pub start_anchored: bool,
    pub trigger_lits: Vec<Vec<u8>>,
    pub caseless: bool,
    pub init_accept: Vec<ReportId>,
    pub init_eod: Vec<ReportId>,
    pub suffix_ng: Option<NgGraph>,
}

pub struct LeftfixExtracted {
    pub trigger_lits: Vec<Vec<u8>>,
    pub caseless: bool,
    pub max_window: u32,
    pub leftfix_key: String,
    pub leftfix_ng: NgGraph,
    pub suffix: Option<SuffixExtracted>,
}

pub fn has_any_look(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Look(_) => true,
        HirKind::Capture(c) => has_any_look(&c.sub),
        HirKind::Repetition(r) => has_any_look(&r.sub),
        HirKind::Concat(subs) | HirKind::Alternation(subs) => subs.iter().any(has_any_look),
        _ => false,
    }
}

pub fn hir_can_match_empty(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => true,
        HirKind::Literal(lit) => lit.0.is_empty(),
        HirKind::Class(_) => false,
        HirKind::Capture(c) => hir_can_match_empty(&c.sub),
        HirKind::Repetition(r) => r.min == 0 || hir_can_match_empty(&r.sub),
        HirKind::Concat(subs) => subs.iter().all(hir_can_match_empty),
        HirKind::Alternation(subs) => subs.iter().any(hir_can_match_empty),
    }
}

fn flatten_top_concat(hir: &Hir, out: &mut Vec<Hir>) {
    match hir.kind() {
        HirKind::Capture(c) => flatten_top_concat(&c.sub, out),
        HirKind::Concat(subs) => {
            for s in subs {
                flatten_top_concat(s, out);
            }
        }
        HirKind::Empty => {}
        _ => out.push(hir.clone()),
    }
}

pub fn normalize_hir_for_rose(hir: &Hir) -> Hir {
    if let HirKind::Alternation(branches) = hir.kind() {
        let mapped: Vec<Hir> = branches.iter().map(normalize_hir_for_rose).collect();
        return Hir::alternation(mapped);
    }
    if let HirKind::Capture(c) = hir.kind() {
        return normalize_hir_for_rose(&c.sub);
    }
    let mut subs = Vec::new();
    flatten_top_concat(hir, &mut subs);
    if subs.is_empty() {
        return hir.clone();
    }

    while subs.len() >= 2 {
        let strip = if !has_any_look(&subs[0])
            && let HirKind::Repetition(rep) = subs[0].kind()
            && rep.min == 0
        {
            !hir_can_match_empty(&Hir::concat(subs[1..].to_vec()))
        } else {
            false
        };
        if strip {
            subs.remove(0);
        } else {
            break;
        }
    }

    if subs.len() >= 2
        && matches!(
            subs[0].kind(),
            HirKind::Look(Look::StartLF | Look::StartCRLF)
        )
    {
        let rest_vec = subs[1..].to_vec();
        let rest_hir = Hir::concat(rest_vec.clone());
        if !hir_can_match_empty(&rest_hir) {
            let mut anch_arm = Vec::with_capacity(rest_vec.len() + 1);
            anch_arm.push(Hir::look(Look::Start));
            anch_arm.extend(rest_vec.clone());

            let mut nl_arm = Vec::with_capacity(rest_vec.len() + 1);
            nl_arm.push(Hir::literal(b"\n".as_slice()));
            nl_arm.extend(rest_vec);

            return Hir::alternation(vec![Hir::concat(anch_arm), Hir::concat(nl_arm)]);
        }
    }

    if subs.len() == 1 {
        subs.pop().unwrap()
    } else {
        Hir::concat(subs)
    }
}

fn expand_small_hir_inner(hir: &Hir, caseless_mode: bool, max_branches: usize) -> Option<Vec<Hir>> {
    if extract_const_lit_set_with_limit(hir, caseless_mode, 1024).is_some() {
        return Some(vec![hir.clone()]);
    }
    match hir.kind() {
        HirKind::Capture(c) => expand_small_hir_inner(&c.sub, caseless_mode, max_branches),
        HirKind::Alternation(branches) => {
            let mut out = Vec::new();
            for br in branches {
                let sub = expand_small_hir_inner(br, caseless_mode, max_branches)?;
                if out.len() + sub.len() > max_branches {
                    return None;
                }
                out.extend(sub);
            }
            Some(out)
        }
        HirKind::Concat(subs) => {
            let mut acc: Vec<Vec<Hir>> = vec![Vec::new()];
            for s in subs {
                let parts = expand_small_hir_inner(s, caseless_mode, max_branches)?;
                if parts.len() == 1 {
                    for seq in &mut acc {
                        seq.push(parts[0].clone());
                    }
                    continue;
                }
                if acc.len().saturating_mul(parts.len()) > max_branches {
                    return None;
                }
                let mut next = Vec::with_capacity(acc.len() * parts.len());
                for seq in &acc {
                    for p in &parts {
                        let mut combined = Vec::with_capacity(seq.len() + 1);
                        combined.extend_from_slice(seq);
                        combined.push(p.clone());
                        next.push(combined);
                    }
                }
                acc = next;
            }
            Some(acc.into_iter().map(Hir::concat).collect())
        }
        _ => Some(vec![hir.clone()]),
    }
}

pub fn expand_small_hir_alternations(
    hir: &Hir,
    caseless_mode: bool,
    max_branches: usize,
) -> Option<Vec<Hir>> {
    let raw = expand_small_hir_inner(hir, caseless_mode, max_branches)?;
    let mut out = Vec::with_capacity(raw.len());
    for br in raw {
        let norm = normalize_hir_for_rose(&br);
        if let HirKind::Alternation(sub_brs) = norm.kind() {
            if out.len() + sub_brs.len() > max_branches {
                return None;
            }
            out.extend(sub_brs.iter().cloned());
        } else {
            if out.len() + 1 > max_branches {
                return None;
            }
            out.push(norm);
        }
    }
    Some(out)
}

pub fn flatten_top_alternation(hir: &Hir, max_branches: usize) -> Option<Vec<Hir>> {
    fn unwrap_captures(mut h: &Hir) -> &Hir {
        while let HirKind::Capture(c) = h.kind() {
            h = &c.sub;
        }
        h
    }

    fn collect(h: &Hir, lead_look: Option<Look>, out: &mut Vec<Hir>, limit: usize) -> bool {
        let u = unwrap_captures(h);
        match u.kind() {
            HirKind::Alternation(subs) => {
                for s in subs {
                    if !collect(s, lead_look, out, limit) {
                        return false;
                    }
                }
                true
            }
            HirKind::Concat(subs) if lead_look.is_none() && subs.len() == 2 => {
                if let HirKind::Look(lk) = unwrap_captures(&subs[0]).kind()
                    && matches!(unwrap_captures(&subs[1]).kind(), HirKind::Alternation(_))
                {
                    return collect(&subs[1], Some(*lk), out, limit);
                }
                if out.len() >= limit {
                    return false;
                }
                let norm = normalize_hir_for_rose(u);
                out.push(norm);
                true
            }
            _ => {
                if out.len() >= limit {
                    return false;
                }
                let target = if let Some(lk) = lead_look {
                    Hir::concat(vec![Hir::look(lk), u.clone()])
                } else {
                    u.clone()
                };
                let norm = normalize_hir_for_rose(&target);
                if matches!(norm.kind(), HirKind::Alternation(_)) {
                    collect(&norm, None, out, limit)
                } else {
                    out.push(norm);
                    true
                }
            }
        }
    }
    let mut out = Vec::new();
    if collect(hir, None, &mut out, max_branches) && out.len() > 1 {
        Some(out)
    } else {
        None
    }
}

pub(crate) fn is_pure_unanchored_exact_literals(parsed: &ParsedRegex) -> Option<Vec<Vec<u8>>> {
    if has_any_look(&parsed.hir) {
        return None;
    }
    let caseless_mode = parsed.extracted.literals_caseless;
    if !parsed.effective_flags.contains(PatternFlags::UCP)
        && let Some(lits) = extract_const_lit_set_with_limit(&parsed.hir, caseless_mode, 1024)
        && !lits.is_empty()
        && lits.iter().all(|l| !l.is_empty())
    {
        return Some(lits);
    }
    let exact = parsed.extracted.exact_literals.as_ref()?;
    if exact.is_empty() || exact.len() > 1024 || exact.iter().any(|l| l.is_empty()) {
        return None;
    }
    Some(exact.clone())
}

pub(crate) fn score_lit_set(lits: &[Vec<u8>], caseless: bool) -> u64 {
    let mut total = 0u64;
    for lit in lits {
        let mut bit_len = 0u64;
        let mut seen = [false; 256];
        let mut uniq = 0u64;
        for &b in lit {
            bit_len += if matches!(b, 0x00 | 0xFF | b' ' | b'\t' | b'\r' | b'\n') {
                2
            } else if caseless && b.is_ascii_alphabetic() {
                7
            } else {
                8
            };
            let f = fold_ascii_upper(b) as usize;
            if !seen[f] {
                seen[f] = true;
                uniq += 1;
            }
        }
        let weighted = (3 * bit_len + 8 * uniq).max(1);
        let denom = weighted.saturating_mul(weighted).saturating_mul(weighted);
        let mut one = (1_000_000_000_000u64 / denom).max(1);
        if uniq <= 1 && lit.len() >= 2 {
            one = one.saturating_mul(4);
        }
        total = total.saturating_add(one);
    }
    if lits.len() > 8 {
        total = total.saturating_mul(lits.len() as u64);
    }
    total
}

pub fn try_extract_anchored_char_run(hir: &Hir) -> Option<(CharReach, u32, u32)> {
    let mut subs = Vec::new();
    flatten_top_concat(hir, &mut subs);
    if subs.len() != 2 || !matches!(subs[0].kind(), HirKind::Look(Look::Start)) {
        return None;
    }
    let HirKind::Repetition(rep) = subs[1].kind() else {
        return None;
    };
    if rep.min == 0 {
        return None;
    }
    let reach = extract_single_byte_reach(&rep.sub)?;
    let max_v = rep.max.unwrap_or(u32::MAX);
    if max_v < rep.min {
        return None;
    }
    Some((reach, rep.min, max_v))
}

fn starts_with_boundary_look(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Empty => false,
        HirKind::Look(
            Look::WordAscii
            | Look::WordAsciiNegate
            | Look::WordUnicode
            | Look::WordUnicodeNegate
            | Look::WordStartAscii
            | Look::WordEndAscii
            | Look::WordStartHalfAscii
            | Look::WordEndHalfAscii
            | Look::WordStartUnicode
            | Look::WordEndUnicode
            | Look::WordStartHalfUnicode
            | Look::WordEndHalfUnicode
            | Look::Start
            | Look::StartLF
            | Look::StartCRLF,
        ) => true,
        HirKind::Look(_) => false,
        HirKind::Capture(c) => starts_with_boundary_look(&c.sub),
        HirKind::Repetition(r) => starts_with_boundary_look(&r.sub),
        HirKind::Concat(subs) => {
            for s in subs {
                if starts_with_boundary_look(s) {
                    return true;
                }
                if s.properties().minimum_len().unwrap_or(0) > 0 {
                    return false;
                }
            }
            false
        }
        HirKind::Alternation(subs) => subs.iter().any(starts_with_boundary_look),
        _ => false,
    }
}

fn ends_with_boundary_look(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Empty => false,
        HirKind::Look(
            Look::WordAscii
            | Look::WordAsciiNegate
            | Look::WordUnicode
            | Look::WordUnicodeNegate
            | Look::WordStartAscii
            | Look::WordEndAscii
            | Look::WordStartHalfAscii
            | Look::WordEndHalfAscii
            | Look::WordStartUnicode
            | Look::WordEndUnicode
            | Look::WordStartHalfUnicode
            | Look::WordEndHalfUnicode
            | Look::End
            | Look::EndLF
            | Look::EndCRLF,
        ) => true,
        HirKind::Look(_) => false,
        HirKind::Capture(c) => ends_with_boundary_look(&c.sub),
        HirKind::Repetition(r) => ends_with_boundary_look(&r.sub),
        HirKind::Concat(subs) => {
            for s in subs.iter().rev() {
                if ends_with_boundary_look(s) {
                    return true;
                }
                if s.properties().minimum_len().unwrap_or(0) > 0 {
                    return false;
                }
            }
            false
        }
        HirKind::Alternation(subs) => subs.iter().any(ends_with_boundary_look),
        _ => false,
    }
}

fn build_anchored_suffix(
    id: dredge_syntax::PatternId,
    flags: PatternFlags,
    rem_hir: Hir,
    ext: Option<ExprExt>,
    rm: &mut ReportManager,
) -> Option<(Vec<ReportId>, Vec<ReportId>, Option<NgGraph>)> {
    if starts_with_boundary_look(&rem_hir) {
        return None;
    }
    let anchored_hir = Hir::concat(vec![Hir::look(Look::Start), rem_hir]);
    let sub_parsed = ParsedRegex {
        id,
        hir: anchored_hir,
        effective_flags: flags | PatternFlags::ALLOWEMPTY,
        extracted: Default::default(),
    };
    let mut trial_rm = rm.clone();
    let mut suffix_ng = build_pattern_graph(&sub_parsed, ext, &mut trial_rm).ok()?;
    if !suffix_ng.has_reachable_accept() {
        return None;
    }
    *rm = trial_rm;
    suffix_ng.vertices[NG_START_DS]
        .succs
        .retain(|&v| v == NG_START_DS);
    suffix_ng.vertices[NG_START_DS].accept_reports.clear();
    suffix_ng.vertices[NG_START_DS].eod_reports.clear();

    let init_accept = suffix_ng.vertices[NG_START].accept_reports.to_vec();
    let init_eod = suffix_ng.vertices[NG_START].eod_reports.to_vec();
    suffix_ng.vertices[NG_START].accept_reports.clear();
    suffix_ng.vertices[NG_START].eod_reports.clear();

    reduce_graph(&mut suffix_ng);
    let has_transitions = suffix_ng.vertices.len() > NG_NUM_SPECIALS
        && !suffix_ng.vertices[NG_START].succs.is_empty();
    let opt_ng = if has_transitions {
        Some(suffix_ng)
    } else {
        None
    };
    if init_accept.is_empty() && init_eod.is_empty() && opt_ng.is_none() {
        return None;
    }
    Some((init_accept, init_eod, opt_ng))
}

fn ascii_word_reach() -> CharReach {
    let mut r = CharReach::empty();
    for b in b'0'..=b'9' {
        r.set(b);
    }
    for b in b'A'..=b'Z' {
        r.set(b);
    }
    for b in b'a'..=b'z' {
        r.set(b);
    }
    r.set(b'_');
    r
}

fn extract_alt_start_or_byte(hir: &Hir) -> Option<(CharReach, u8, bool)> {
    match hir.kind() {
        HirKind::Capture(c) => extract_alt_start_or_byte(&c.sub),
        HirKind::Look(Look::Start) => Some((CharReach::empty(), 1, true)),
        HirKind::Look(Look::StartLF) => Some((CharReach::from_byte(b'\n'), 1, true)),
        HirKind::Alternation(branches) if !branches.is_empty() => {
            let mut reach = CharReach::empty();
            let mut bos_ok = 0u8;
            let mut any_look = false;
            for br in branches {
                if let Some(r) = extract_single_byte_reach(br) {
                    reach |= r;
                } else {
                    let (r, b, lk) = extract_alt_start_or_byte(br)?;
                    reach |= r;
                    bos_ok |= b;
                    any_look |= lk;
                }
            }
            if reach.is_empty() && bos_ok == 0 {
                None
            } else {
                Some((reach, bos_ok, any_look))
            }
        }
        _ => {
            let r = extract_single_byte_reach(hir)?;
            Some((r, 0, false))
        }
    }
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub fn try_extract_lookaround_lit(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    mode: ModeTag,
    rm: &mut ReportManager,
) -> Option<LookaroundLitExtracted> {
    try_extract_lookaround_lit_ex(parsed, ext, mode, false, rm)
}

pub fn try_extract_lookaround_lit_ex(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    mode: ModeTag,
    allow_short_anchor: bool,
    rm: &mut ReportManager,
) -> Option<LookaroundLitExtracted> {
    let flags = parsed.effective_flags;
    if flags.contains(PatternFlags::UTF8) || flags.contains(PatternFlags::UCP) {
        return None;
    }
    let mut subs = Vec::new();
    flatten_top_concat(&parsed.hir, &mut subs);
    if subs.len() >= 3
        && matches!(subs[0].kind(), HirKind::Look(Look::WordAscii))
        && !flags.contains(PatternFlags::SOM_LEFTMOST)
        && ext.is_none_or(|e| e.min_length.unwrap_or(0) == 0 && !e.has_entropy_bounds())
        && let HirKind::Repetition(rep) = subs[1].kind()
        && rep.min >= 1
        && rep.max.is_none()
        && !has_any_look(&rep.sub)
        && extract_single_byte_reach(&rep.sub) == Some(ascii_word_reach())
    {
        // `\b\w+...` is end-offset equivalent to `\w+...` because the maximal
        // preceding `\w` run always starts at BOS or after a non-`\w` byte.
        subs.remove(0);
    }
    if subs.len() < 2 {
        return None;
    }
    let caseless_mode = parsed.extracted.literals_caseless;
    let (lits, mut end_idx) = coalesce_lit_prefix_with_limit(&subs, 1, caseless_mode, 1024)?;
    let min_l = lits.iter().map(|b| b.len()).min().unwrap_or(0);
    let max_l = lits.iter().map(|b| b.len()).max().unwrap_or(0);
    if min_l < 3 && !(allow_short_anchor && lits.len() == 1 && min_l == 2) {
        return None;
    }

    enum LeadSpec {
        ByteRun(CharReach, u32),
        SingleCheck(CharReach, u8),
    }

    let lead = match subs[0].kind() {
        HirKind::Look(Look::StartLF) => LeadSpec::SingleCheck(CharReach::from_byte(b'\n'), 1),
        HirKind::Look(Look::StartCRLF) if lits.iter().all(|b| b[0] != b'\n') => {
            let mut r = CharReach::from_byte(b'\n');
            r.set(b'\r');
            LeadSpec::SingleCheck(r, 1)
        }
        HirKind::Look(Look::WordAscii) => {
            let all_word = lits.iter().all(|b| is_ascii_word_byte(b[0]));
            let all_non = lits.iter().all(|b| !is_ascii_word_byte(b[0]));
            if all_word {
                LeadSpec::SingleCheck(!ascii_word_reach(), 1)
            } else if all_non {
                LeadSpec::SingleCheck(ascii_word_reach(), 0)
            } else {
                return None;
            }
        }
        HirKind::Look(Look::WordAsciiNegate) => {
            let all_word = lits.iter().all(|b| is_ascii_word_byte(b[0]));
            let all_non = lits.iter().all(|b| !is_ascii_word_byte(b[0]));
            if all_word {
                LeadSpec::SingleCheck(ascii_word_reach(), 0)
            } else if all_non {
                LeadSpec::SingleCheck(!ascii_word_reach(), 1)
            } else {
                return None;
            }
        }
        HirKind::Repetition(rep) if !has_any_look(&subs[0]) => {
            if rep.min == 0 {
                return None;
            }
            LeadSpec::ByteRun(extract_single_byte_reach(&rep.sub)?, rep.min)
        }
        _ if !has_any_look(&subs[0]) => {
            LeadSpec::ByteRun(extract_single_byte_reach(&subs[0])?, 1u32)
        }
        _ => {
            let (reach, bos_ok, any_look) = extract_alt_start_or_byte(&subs[0])?;
            if !any_look || reach.is_empty() {
                return None;
            }
            LeadSpec::SingleCheck(reach, bos_ok)
        }
    };

    let mut trail_check: Option<LookaroundCheck> = None;
    if mode == ModeTag::Block && end_idx < subs.len() {
        match subs[end_idx].kind() {
            HirKind::Look(Look::WordAscii) => {
                let all_word = lits.iter().all(|b| is_ascii_word_byte(*b.last().unwrap()));
                let all_non = lits.iter().all(|b| !is_ascii_word_byte(*b.last().unwrap()));
                if all_word {
                    trail_check = Some(LookaroundCheck {
                        reach: !ascii_word_reach(),
                        back_offset: 0,
                        bos_ok: 1,
                        pad0: [0; 3],
                        pad: [0; 6],
                    });
                    end_idx += 1;
                } else if all_non {
                    trail_check = Some(LookaroundCheck {
                        reach: ascii_word_reach(),
                        back_offset: 0,
                        bos_ok: 0,
                        pad0: [0; 3],
                        pad: [0; 6],
                    });
                    end_idx += 1;
                }
            }
            HirKind::Look(Look::WordAsciiNegate) => {
                let all_word = lits.iter().all(|b| is_ascii_word_byte(*b.last().unwrap()));
                let all_non = lits.iter().all(|b| !is_ascii_word_byte(*b.last().unwrap()));
                if all_word {
                    trail_check = Some(LookaroundCheck {
                        reach: ascii_word_reach(),
                        back_offset: 0,
                        bos_ok: 0,
                        pad0: [0; 3],
                        pad: [0; 6],
                    });
                    end_idx += 1;
                } else if all_non {
                    trail_check = Some(LookaroundCheck {
                        reach: !ascii_word_reach(),
                        back_offset: 0,
                        bos_ok: 1,
                        pad0: [0; 3],
                        pad: [0; 6],
                    });
                    end_idx += 1;
                }
            }
            _ => {}
        }
    }

    match lead {
        LeadSpec::SingleCheck(reach, bos_ok) => {
            let suffix = if end_idx == subs.len() {
                None
            } else {
                let rem_hir = Hir::concat(subs[end_idx..].to_vec());
                let (init_accept, init_eod, suffix_ng) =
                    build_anchored_suffix(parsed.id, flags, rem_hir, ext, rm)?;
                Some(SuffixExtracted {
                    start_anchored: false,
                    trigger_lits: Vec::new(),
                    caseless: caseless_mode,
                    init_accept,
                    init_eod,
                    suffix_ng,
                })
            };
            let mut checks = vec![LookaroundCheck {
                reach,
                back_offset: 1,
                bos_ok,
                pad0: [0; 3],
                pad: [0; 6],
            }];
            if let Some(tc) = trail_check {
                checks.push(tc);
            }
            Some(LookaroundLitExtracted {
                trigger_lits: lits,
                caseless: caseless_mode,
                checks,
                contiguous: None,
                suffix,
            })
        }
        LeadSpec::ByteRun(reach, min_count) => {
            let max_allowed = if mode == ModeTag::Block {
                4096u32
            } else {
                96u32
            };
            if min_count > max_allowed {
                return None;
            }
            if min_count > 8 && min_l != max_l {
                return None;
            }
            if min_count > 8 && trail_check.is_some() {
                end_idx -= 1;
                trail_check = None;
            }
            let suffix = if end_idx == subs.len() {
                None
            } else {
                let rem_hir = Hir::concat(subs[end_idx..].to_vec());
                let (init_accept, init_eod, suffix_ng) =
                    build_anchored_suffix(parsed.id, flags, rem_hir, ext, rm)?;
                Some(SuffixExtracted {
                    start_anchored: false,
                    trigger_lits: Vec::new(),
                    caseless: caseless_mode,
                    init_accept,
                    init_eod,
                    suffix_ng,
                })
            };
            if min_count <= 8 {
                let mut checks = Vec::with_capacity((min_count as usize) + 1);
                for k in 1..=min_count {
                    checks.push(LookaroundCheck {
                        reach,
                        back_offset: k,
                        bos_ok: 0,
                        pad0: [0; 3],
                        pad: [0; 6],
                    });
                }
                if let Some(tc) = trail_check {
                    checks.push(tc);
                }
                Some(LookaroundLitExtracted {
                    trigger_lits: lits,
                    caseless: caseless_mode,
                    checks,
                    contiguous: None,
                    suffix,
                })
            } else {
                let inv = !reach;
                let has_all_reach = u8::from(inv.is_empty());
                let inv_truffle = TruffleMask::from_bits(&inv.0);
                Some(LookaroundLitExtracted {
                    trigger_lits: lits,
                    caseless: caseless_mode,
                    checks: Vec::new(),
                    contiguous: Some(ContiguousLookbehind {
                        inv_truffle,
                        min_count,
                        back_start: min_l as u32,
                        has_all_reach,
                        pad: [0; 23],
                    }),
                    suffix,
                })
            }
        }
    }
}

fn starts_with_wide_unbounded_rep(hir: &Hir) -> bool {
    let first = match hir.kind() {
        HirKind::Concat(subs) if !subs.is_empty() => &subs[0],
        _ => hir,
    };
    if let HirKind::Repetition(rep) = first.kind()
        && rep.max.is_none()
        && let Some(r) = extract_single_byte_reach(&rep.sub)
    {
        return r.count() >= 180;
    }
    false
}

pub fn try_extract_lit_suffix(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    mode: ModeTag,
    rm: &mut ReportManager,
) -> Option<SuffixExtracted> {
    let flags = parsed.effective_flags;
    if flags.contains(PatternFlags::UCP) {
        return None;
    }
    let mut subs = Vec::new();
    flatten_top_concat(&parsed.hir, &mut subs);
    if subs.len() < 2 {
        return None;
    }

    let mut idx = 0usize;
    let start_anchored = if matches!(subs[0].kind(), HirKind::Look(Look::Start)) {
        idx += 1;
        true
    } else {
        false
    };
    if idx >= subs.len() {
        return None;
    }

    let caseless_mode = parsed.extracted.literals_caseless;
    let (lits, split_idx) = coalesce_lit_prefix_with_limit(&subs, idx, caseless_mode, 1024)?;
    if split_idx >= subs.len() {
        return None;
    }
    let allow_rare_pair = !caseless_mode
        && lits.len() <= 2
        && lits.iter().all(|b| {
            b.len() >= 2 && b[0] != b[1] && b.iter().all(|&c| !c.is_ascii_alphabetic() && c != b' ')
        });
    let min_req = if start_anchored || allow_rare_pair {
        2usize
    } else {
        3usize
    };
    if lits.iter().any(|b| b.len() < min_req) {
        return None;
    }

    let rem_hir = Hir::concat(subs[split_idx..].to_vec());
    if !start_anchored {
        let prefix_score = score_lit_set(&lits, caseless_mode);
        let wide_rem = starts_with_wide_unbounded_rep(&rem_hir);
        if wide_rem || prefix_score > 1500 {
            let mut probe_rm = ReportManager::new();
            if let Some(lf) = try_extract_leftfix_trigger(parsed, ext, mode, &mut probe_rm) {
                let lf_score = score_lit_set(&lf.trigger_lits, lf.caseless);
                if lf_score.saturating_mul(2) < prefix_score {
                    return None;
                }
            }
        }
    }

    if !start_anchored && score_lit_set(&lits, caseless_mode) > 4_000_000 {
        let mut probe_rm = ReportManager::new();
        let (_, _, probe_sg) =
            build_anchored_suffix(parsed.id, flags, rem_hir.clone(), ext, &mut probe_rm)?;
        if probe_sg
            .as_ref()
            .is_some_and(|sg| crate::nfa::mcclellan::determinize_ng_minimized(sg, 4096).is_none())
        {
            return None;
        }
    }

    let (init_accept, init_eod, suffix_ng) =
        build_anchored_suffix(parsed.id, flags, rem_hir, ext, rm)?;

    Some(SuffixExtracted {
        start_anchored,
        trigger_lits: lits,
        caseless: caseless_mode,
        init_accept,
        init_eod,
        suffix_ng,
    })
}

fn hir_bounded_max_bytes(hir: &Hir) -> Option<(usize, usize)> {
    match hir.kind() {
        HirKind::Empty => Some((0, 0)),
        HirKind::Literal(lit) => Some((lit.0.len(), 0)),
        HirKind::Class(Class::Bytes(_)) => Some((1, 0)),
        HirKind::Class(Class::Unicode(_)) => None,
        HirKind::Look(look) => match look {
            Look::Start => Some((0, 0)),
            Look::StartLF | Look::StartCRLF | Look::WordAscii | Look::WordAsciiNegate => {
                Some((0, 1))
            }
            _ => None,
        },
        HirKind::Capture(c) => hir_bounded_max_bytes(&c.sub),
        HirKind::Concat(subs) => {
            let mut total = 0usize;
            let mut margin = 0usize;
            for (i, s) in subs.iter().enumerate() {
                let (b, m) = hir_bounded_max_bytes(s)?;
                if i == 0 || total == 0 {
                    margin = margin.max(m);
                } else {
                    total = total.checked_add(m)?;
                }
                total = total.checked_add(b)?;
            }
            Some((total, margin))
        }
        HirKind::Alternation(subs) => {
            let mut max_b = 0usize;
            let mut max_m = 0usize;
            for s in subs {
                let (b, m) = hir_bounded_max_bytes(s)?;
                max_b = max_b.max(b);
                max_m = max_m.max(m);
            }
            Some((max_b, max_m))
        }
        HirKind::Repetition(rep) => {
            let max_v = rep.max? as usize;
            let (sub_b, sub_m) = hir_bounded_max_bytes(&rep.sub)?;
            if sub_m > 0 && max_v > 1 {
                return None;
            }
            Some((sub_b.checked_mul(max_v)?, sub_m))
        }
    }
}

fn relax_leading_unanchored_rep(subs: &[Hir]) -> Vec<Hir> {
    let mut out = subs.to_vec();
    if !out.is_empty()
        && !has_any_look(&out[0])
        && let HirKind::Repetition(rep) = out[0].kind()
        && extract_single_byte_reach(&rep.sub).is_some()
    {
        if rep.min == 0 {
            out[0] = Hir::empty();
        } else {
            out[0] = Hir::repetition(Repetition {
                min: rep.min,
                max: Some(rep.min),
                greedy: true,
                sub: rep.sub.clone(),
            });
        }
    }
    out
}

pub fn try_extract_leftfix_trigger(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    mode: ModeTag,
    rm: &mut ReportManager,
) -> Option<LeftfixExtracted> {
    try_extract_leftfix_trigger_ex(parsed, ext, mode, false, rm)
}

pub fn try_extract_leftfix_trigger_ex(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    mode: ModeTag,
    allow_short_rare_anchor: bool,
    rm: &mut ReportManager,
) -> Option<LeftfixExtracted> {
    let flags = parsed.effective_flags;
    if flags.contains(PatternFlags::UTF8) || flags.contains(PatternFlags::UCP) {
        return None;
    }
    let mut subs = Vec::new();
    flatten_top_concat(&parsed.hir, &mut subs);
    if subs.len() < 2 {
        return None;
    }
    let caseless_mode = parsed.extracted.literals_caseless;

    struct Cand {
        a_end: usize,
        wide_tail: bool,
        is_dfa: bool,
        score: u64,
        lits: Vec<Vec<u8>>,
        max_win: u32,
        lf_key: String,
        lf_ng: NgGraph,
    }

    let mut best: Option<Cand> = None;

    for a_start in 1..subs.len() {
        let Some((lits, a_end)) =
            coalesce_lit_prefix_with_limit(&subs, a_start, caseless_mode, 1024)
        else {
            continue;
        };
        let min_l = lits.iter().map(|b| b.len()).min().unwrap_or(0);
        let is_short_rare = allow_short_rare_anchor
            && mode == ModeTag::Block
            && lits.len() == 1
            && (min_l == 2
                || (min_l == 1
                    && !caseless_mode
                    && a_end == subs.len()
                    && dredge_simd::byte_rank(lits[0][0], false) <= 155));
        if min_l < 3 && !is_short_rare {
            continue;
        }
        let wide_tail = a_end < subs.len()
            && starts_with_wide_unbounded_rep(&Hir::concat(subs[a_end..].to_vec()));

        let relaxed = relax_leading_unanchored_rep(&subs[..a_start]);
        let prefix_hir = Hir::concat(relaxed);
        if ends_with_boundary_look(&prefix_hir) {
            continue;
        }
        let bounded = hir_bounded_max_bytes(&prefix_hir);
        if is_short_rare && bounded.is_none() {
            continue;
        }

        let max_win: u32 = match (mode, bounded) {
            (_, Some((b, m))) if b + m == 0 => continue,
            (ModeTag::Block, Some((b, m))) if b + m <= 2048 => (b + m) as u32,
            (ModeTag::Block, None) => u32::MAX,
            (_, Some((b, m))) if b + m <= 96 => (b + m) as u32,
            _ => continue,
        };

        let lf_key = format!("{prefix_hir:?}:{}", flags.bits());
        let lf_parsed = ParsedRegex {
            id: parsed.id,
            hir: prefix_hir,
            effective_flags: flags | PatternFlags::ALLOWEMPTY,
            extracted: Default::default(),
        };
        let mut lf_rm = ReportManager::new();
        let Ok(lf_ng) = build_pattern_graph(&lf_parsed, None, &mut lf_rm) else {
            continue;
        };
        let dfa_limit = if mode == ModeTag::Block { 1024 } else { 512 };
        let is_dfa = determinize_ng(&lf_ng, dfa_limit).is_some()
            || (!lf_ng.chains.is_empty() && lf_ng.vertices.len() <= 512);
        if !is_dfa {
            if !lf_ng.chains.is_empty() || mode != ModeTag::Block {
                continue;
            }
            if max_win == u32::MAX && min_l < 5 {
                continue;
            }
            if lf_ng.vertices.len() > 1200 {
                continue;
            }
        }

        let score = score_lit_set(&lits, caseless_mode);
        let is_better = match &best {
            None => true,
            Some(prev) => {
                if wide_tail != prev.wide_tail {
                    !wide_tail
                } else if is_dfa != prev.is_dfa {
                    if is_dfa {
                        prev.score.saturating_mul(3) >= score
                    } else {
                        score.saturating_mul(3) < prev.score
                    }
                } else if score != prev.score {
                    score < prev.score
                } else {
                    a_end > prev.a_end
                }
            }
        };
        if is_better {
            best = Some(Cand {
                a_end,
                wide_tail,
                is_dfa,
                score,
                lits,
                max_win,
                lf_key,
                lf_ng,
            });
        }
    }

    let chosen = best?;
    let suffix = if chosen.a_end == subs.len() {
        None
    } else {
        let rem_hir = Hir::concat(subs[chosen.a_end..].to_vec());
        let (init_accept, init_eod, suffix_ng) =
            build_anchored_suffix(parsed.id, flags, rem_hir, ext, rm)?;
        Some(SuffixExtracted {
            start_anchored: false,
            trigger_lits: Vec::new(),
            caseless: caseless_mode,
            init_accept,
            init_eod,
            suffix_ng,
        })
    };

    Some(LeftfixExtracted {
        trigger_lits: chosen.lits,
        caseless: caseless_mode,
        max_window: chosen.max_win,
        leftfix_key: chosen.lf_key,
        leftfix_ng: chosen.lf_ng,
        suffix,
    })
}

fn start_ds_exit_reach(ng: &NgGraph) -> CharReach {
    let mut r = CharReach::empty();
    for &v in &ng.vertices[NG_START_DS].succs {
        if v >= NG_NUM_SPECIALS {
            r |= ng.vertices[v].reach;
        }
    }
    r
}

pub fn pack_anchored_dfas(
    builder: &mut BytecodeBuilder,
    graphs: &[NgGraph],
) -> (Vec<AutomatonHeader>, u32) {
    let mut headers = Vec::new();
    let mut max_scratch = 0u32;
    let mut cur_batch: Vec<NgGraph> = Vec::new();

    let is_legacy = builder.automaton_backend() == crate::common::AutomatonBackend::Legacy;
    let det_cap = if is_legacy { 2048 } else { 4096 };

    let flush_batch = |b: &mut BytecodeBuilder,
                       batch: &[NgGraph],
                       hdrs: &mut Vec<AutomatonHeader>,
                       max_sc: &mut u32| {
        if batch.is_empty() {
            return;
        }
        let mut merged = merge_graphs(batch);
        merged.vertices[NG_START_DS]
            .succs
            .retain(|&v| v == NG_START_DS);
        let off = compile_automaton_fast_scan(b, &merged, det_cap);
        let h = *b.peek_pod(off);
        *max_sc = (*max_sc).max(h.scratch_bytes as u32);
        hdrs.push(h);
    };

    for g in graphs {
        if cur_batch.is_empty() {
            cur_batch.push(g.clone());
            continue;
        }
        if cur_batch.len() >= 16 {
            flush_batch(builder, &cur_batch, &mut headers, &mut max_scratch);
            cur_batch.clear();
            cur_batch.push(g.clone());
            continue;
        }
        let mut trial = cur_batch.clone();
        trial.push(g.clone());
        let mut merged = merge_graphs(&trial);
        merged.vertices[NG_START_DS]
            .succs
            .retain(|&v| v == NG_START_DS);
        let fits = if is_legacy {
            determinize_ng(&merged, 2048).is_some()
        } else {
            crate::nfa::mcclellan::determinize_ng_minimized(&merged, det_cap).is_some()
        };
        if fits {
            cur_batch = trial;
        } else {
            flush_batch(builder, &cur_batch, &mut headers, &mut max_scratch);
            cur_batch.clear();
            cur_batch.push(g.clone());
        }
    }
    flush_batch(builder, &cur_batch, &mut headers, &mut max_scratch);
    (headers, max_scratch)
}

pub fn pack_outfix_dfas(
    builder: &mut BytecodeBuilder,
    graphs: &[NgGraph],
) -> (Vec<AutomatonHeader>, u32) {
    let mut headers = Vec::new();
    let mut max_scratch = 0u32;

    let http_probs = crate::nfa::hyperflex::http_byte_probs();
    let is_legacy = builder.automaton_backend() == crate::common::AutomatonBackend::Legacy;

    let mut indexed: Vec<(usize, bool, bool, bool, (u8, u8, u8), CharReach)> = graphs
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let has_anch = !g.vertices[NG_START].succs.is_empty();
            let eod_tail = crate::nfa::find_unanchored_eod_tail_len(g) > 0;
            let raw_req = crate::nfa::find_eod_free_required_accept_byte(g);
            let req_rare_enough = if is_legacy {
                (raw_req.1 <= 0x1F && !matches!(raw_req.1, b'\t' | b'\n' | b'\r'))
                    || raw_req.1 >= 0x7F
            } else {
                let p = if raw_req.2 != 0 && raw_req.1.is_ascii_alphabetic() {
                    http_probs[raw_req.1.to_ascii_lowercase() as usize]
                        + http_probs[raw_req.1.to_ascii_uppercase() as usize]
                } else {
                    http_probs[raw_req.1 as usize]
                };
                p <= 0.006
            };
            let rare_req = if raw_req.0 != 0 && req_rare_enough {
                raw_req
            } else {
                (0, 0, 0)
            };
            // Detect single-report DFAs whose accepting states continue matching on subsequent bytes:
            // keeping them unmerged allows `can_stop_single_rep` to terminate immediately on first hit!
            let sticky_single_accept = !is_legacy
                && crate::nfa::find_single_report_plus1(g) != 0
                && g.vertices.iter().skip(NG_NUM_SPECIALS).any(|v| {
                    !v.accept_reports.is_empty()
                        && v.succs.iter().any(|&u| u >= NG_NUM_SPECIALS)
                        && v.reach.count() >= 64
                });
            (
                i,
                has_anch,
                eod_tail,
                sticky_single_accept,
                rare_req,
                start_ds_exit_reach(g),
            )
        })
        .collect();
    indexed.sort_by_key(|(_, has_anch, eod_tail, sticky_acc, req, r)| {
        (
            *sticky_acc,
            !*eod_tail,
            *has_anch,
            req.0 == 0,
            req.1,
            r.count(),
            r.first_byte().unwrap_or(255),
        )
    });

    let mut cur_batch: Vec<NgGraph> = Vec::new();
    let mut cur_raw: Option<crate::nfa::mcclellan::RawDfa> = None;
    let mut cur_cpb = 8.0f64;
    let mut cur_reach = CharReach::empty();
    let mut cur_eod_tail = false;
    let mut cur_sticky_acc = false;
    let mut cur_req = (0u8, 0u8, 0u8);

    let simd_level = builder.platform().simd_level;
    let det_cap = if is_legacy { 2048 } else { 4096 };
    let sheng_cap = if simd_level >= crate::common::SimdLevel::Avx512Vbmi {
        64usize
    } else {
        16usize
    };

    let reach_exit_prob = |r: &CharReach| -> f64 { r.iter().map(|b| http_probs[b as usize]).sum() };

    let effective_dfa_cpb = |raw: &crate::nfa::mcclellan::RawDfa, exit_reach: &CharReach| -> f64 {
        let base = crate::nfa::hyperflex::estimate_hyperflex_cpb(raw, simd_level).unwrap_or(5.0);
        if raw.unanchored_start > 0 && raw.accels[raw.unanchored_start].is_active() {
            let p_exit = reach_exit_prob(exit_reach).clamp(0.0, 1.0);
            let p_cruise = (1.0 - p_exit).powi(24);
            p_cruise * 0.04 + (1.0 - p_cruise) * base
        } else {
            base
        }
    };

    let flush_batch = |b: &mut BytecodeBuilder,
                       batch: &[NgGraph],
                       cached_raw: Option<crate::nfa::mcclellan::RawDfa>,
                       hdrs: &mut Vec<AutomatonHeader>,
                       max_sc: &mut u32| {
        if batch.is_empty() {
            return;
        }
        let merged = if batch.len() == 1 {
            batch[0].clone()
        } else {
            merge_graphs(batch)
        };
        let off: Offset<AutomatonHeader> = if let Some(raw) = cached_raw
            && !is_legacy
            && merged.chains.is_empty()
            && (raw.transitions.len() <= 128 || !crate::nfa::csa::has_beneficial_csa_chain(&merged))
        {
            let (has_req_byte, req_byte, req_caseless) =
                crate::nfa::find_eod_free_required_accept_byte(&merged);
            let eod_tail_len = crate::nfa::find_unanchored_eod_tail_len(&merged);
            let single_rep_plus1 = crate::nfa::find_single_report_plus1(&merged);
            crate::nfa::compile_automaton_from_raw_with_meta(
                b,
                raw,
                true,
                has_req_byte,
                req_byte,
                req_caseless,
                eod_tail_len,
                single_rep_plus1,
                true,
            )
        } else {
            compile_automaton_fast_scan(b, &merged, det_cap)
        };
        let h = *b.peek_pod(off);
        *max_sc = (*max_sc).max(h.scratch_bytes as u32);
        hdrs.push(h);
    };

    for (idx, _has_anch, eod_tail, sticky_acc, req, g_reach) in indexed {
        let g = &graphs[idx];
        if !is_legacy {
            let solo_raw = if g.chains.is_empty() {
                crate::nfa::mcclellan::determinize_ng_minimized(g, det_cap)
            } else {
                None
            };
            let Some(g_raw) = solo_raw else {
                let off = crate::nfa::compile_non_dfa_outfix(builder, g, det_cap);
                let h = *builder.peek_pod(off);
                max_scratch = max_scratch.max(h.scratch_bytes as u32);
                headers.push(h);
                continue;
            };
            let g_cpb = effective_dfa_cpb(&g_raw, &g_reach);
            if cur_batch.is_empty() {
                cur_batch.push(g.clone());
                cur_raw = Some(g_raw);
                cur_cpb = g_cpb;
                cur_reach = g_reach;
                cur_eod_tail = eod_tail;
                cur_sticky_acc = sticky_acc;
                cur_req = req;
                continue;
            }
            let combined_reach = cur_reach | g_reach;
            let req_compatible = if cur_sticky_acc || sticky_acc || cur_eod_tail != eod_tail {
                false
            } else if cur_req.0 != 0 || req.0 != 0 {
                cur_req == req
            } else {
                true
            };
            let reach_ok = if !req_compatible {
                false
            } else if cur_eod_tail && eod_tail {
                true
            } else if cur_reach.count() <= 28 && g_reach.count() <= 28 {
                combined_reach.count() <= 28
            } else {
                cur_reach.count() > 28 && g_reach.count() > 28 && cur_batch.len() < 8
            };
            if reach_ok && cur_batch.len() < 16 {
                let mut trial = cur_batch.clone();
                trial.push(g.clone());
                let merged = merge_graphs(&trial);
                let eod_ok = !cur_eod_tail || crate::nfa::find_unanchored_eod_tail_len(&merged) > 0;
                if eod_ok
                    && let Some(trial_raw) =
                        crate::nfa::mcclellan::determinize_ng_minimized(&merged, det_cap)
                {
                    let trial_cpb = effective_dfa_cpb(&trial_raw, &combined_reach);
                    if cur_eod_tail || trial_cpb + 0.04 < cur_cpb + g_cpb {
                        cur_batch = trial;
                        cur_raw = Some(trial_raw);
                        cur_cpb = trial_cpb;
                        cur_reach = combined_reach;
                        continue;
                    }
                }
            }
            flush_batch(
                builder,
                &cur_batch,
                cur_raw.take(),
                &mut headers,
                &mut max_scratch,
            );
            cur_batch.clear();
            cur_batch.push(g.clone());
            cur_raw = Some(g_raw);
            cur_cpb = g_cpb;
            cur_reach = g_reach;
            cur_eod_tail = eod_tail;
            cur_sticky_acc = sticky_acc;
            cur_req = req;
            continue;
        }

        if cur_batch.is_empty() {
            cur_batch.push(g.clone());
            cur_reach = g_reach;
            cur_eod_tail = eod_tail;
            cur_sticky_acc = sticky_acc;
            cur_req = req;
            continue;
        }
        let combined_reach = cur_reach | g_reach;
        let req_compatible = if cur_sticky_acc || sticky_acc || cur_eod_tail != eod_tail {
            false
        } else if cur_req.0 != 0 || req.0 != 0 {
            cur_req == req
        } else {
            true
        };
        let reach_ok = if !req_compatible {
            false
        } else if cur_eod_tail && eod_tail {
            true
        } else if cur_reach.count() <= 28 && g_reach.count() <= 28 {
            combined_reach.count() <= 28
        } else {
            cur_reach.count() > 28 && g_reach.count() > 28 && cur_batch.len() < 8
        };
        if reach_ok && cur_batch.len() < 16 {
            let cur_merged = merge_graphs(&cur_batch);
            let cur_in_sheng = determinize_ng(&cur_merged, sheng_cap + 1)
                .is_some_and(|r| r.transitions.len() <= sheng_cap);
            let mut trial = cur_batch.clone();
            trial.push(g.clone());
            let merged = merge_graphs(&trial);
            let eod_ok = !cur_eod_tail || crate::nfa::find_unanchored_eod_tail_len(&merged) > 0;
            if eod_ok && let Some(raw) = determinize_ng(&merged, 2048) {
                let sheng_ok = !cur_in_sheng || raw.transitions.len() <= sheng_cap;
                let accel_preserved = cur_eod_tail
                    || raw.transitions.len() <= sheng_cap
                    || combined_reach.count() > 28
                    || raw.accels[raw.unanchored_start].is_active();
                if sheng_ok && accel_preserved {
                    cur_batch = trial;
                    cur_reach = combined_reach;
                    continue;
                }
            }
        }
        flush_batch(builder, &cur_batch, None, &mut headers, &mut max_scratch);
        cur_batch.clear();
        cur_batch.push(g.clone());
        cur_reach = g_reach;
        cur_eod_tail = eod_tail;
        cur_sticky_acc = sticky_acc;
        cur_req = req;
    }
    flush_batch(
        builder,
        &cur_batch,
        cur_raw.take(),
        &mut headers,
        &mut max_scratch,
    );
    (headers, max_scratch)
}
