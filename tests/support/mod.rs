#![allow(dead_code)]

use dredge::{
    Expression, MatchEvent, Pattern, PatternFlags, PatternId, SOM_PAST_HORIZON, SomHorizon,
};
use dredge::syntax::{LogicalOp, parse_logical_combination};
use regex_automata::Input;
use regex_automata::nfa::thompson::NFA;
use regex_automata::nfa::thompson::pikevm::PikeVM;
use regex_automata::util::syntax::Config as SyntaxConfig;
use rustc_hash::FxHashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn hex_encode(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return "-".to_string();
    }
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn find_vs_oracle() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DREDGE_VS_ORACLE") {
        if p == "PURE_RUST" {
            return None;
        }
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors() {
        let candidate = anc.join(".tmp/vectorscan-oracle/vs_oracle");
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

pub fn oracle_matches_chunks(
    mode: &str,
    horizon: SomHorizon,
    patterns: &[Pattern<'_>],
    chunks: &[&[u8]],
) -> Vec<MatchEvent> {
    if let Some(oracle_bin) = find_vs_oracle() {
        return invoke_vs_binary(&oracle_bin, mode, horizon, patterns, chunks);
    }
    pure_rust_reference(patterns, chunks, mode, horizon)
}

pub fn oracle_matches_block(patterns: &[Pattern<'_>], payload: &[u8]) -> Vec<MatchEvent> {
    oracle_matches_chunks("block", SomHorizon::Large, patterns, &[payload])
}

pub fn oracle_matches_lit_block(patterns: &[Pattern<'_>], payload: &[u8]) -> Vec<MatchEvent> {
    oracle_matches_chunks("lit_block", SomHorizon::Large, patterns, &[payload])
}

fn invoke_vs_binary(
    oracle_path: &Path,
    mode: &str,
    horizon: SomHorizon,
    patterns: &[Pattern<'_>],
    chunks: &[&[u8]],
) -> Vec<MatchEvent> {
    let horizon_str = match horizon {
        SomHorizon::Large => "large",
        SomHorizon::Medium => "medium",
        SomHorizon::Small => "small",
    };
    let is_lit_mode = mode.starts_with("lit_");

    let mut child = Command::new(oracle_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{mode} {horizon_str} {} {}",
            patterns.len(),
            chunks.len()
        )
        .unwrap();
        for pat in patterns {
            let mut vs_flags = 0u32;
            let f = pat.flags;
            if f.contains(PatternFlags::CASELESS) {
                vs_flags |= 1;
            }
            if f.contains(PatternFlags::DOTALL) {
                vs_flags |= 2;
            }
            if f.contains(PatternFlags::MULTILINE) {
                vs_flags |= 4;
            }
            if f.contains(PatternFlags::SINGLEMATCH) {
                vs_flags |= 8;
            }
            if f.contains(PatternFlags::ALLOWEMPTY) {
                vs_flags |= 16;
            }
            if f.contains(PatternFlags::UTF8) {
                vs_flags |= 32;
            }
            if f.contains(PatternFlags::UCP) {
                vs_flags |= 64;
            }
            if f.contains(PatternFlags::PREFILTER) {
                vs_flags |= 128;
            }
            if f.contains(PatternFlags::SOM_LEFTMOST) {
                vs_flags |= 256;
            }
            if f.contains(PatternFlags::COMBINATION) {
                vs_flags |= 512;
            }
            if f.contains(PatternFlags::QUIET) {
                vs_flags |= 1024;
            }

            let mut ext_flags = 0u64;
            let mut min_off = 0u64;
            let mut max_off = 0u64;
            let mut min_len = 0u64;
            let mut edit_d = 0u32;
            let mut hamm_d = 0u32;
            if let Some(ext) = pat.ext {
                if let Some(v) = ext.min_offset {
                    ext_flags |= 1;
                    min_off = v;
                }
                if let Some(v) = ext.max_offset {
                    ext_flags |= 2;
                    max_off = v;
                }
                if let Some(v) = ext.min_length {
                    ext_flags |= 4;
                    min_len = v;
                }
                if let Some(v) = ext.edit_distance {
                    ext_flags |= 8;
                    edit_d = v;
                }
                if let Some(v) = ext.hamming_distance {
                    ext_flags |= 16;
                    hamm_d = v;
                }
            }

            let expr_bytes: Vec<u8> = match pat.expression {
                Expression::Regex(s) | Expression::Logical(s) => s.as_bytes().to_vec(),
                Expression::Literal(b) => {
                    if is_lit_mode {
                        b.to_vec()
                    } else {
                        let mut esc = String::new();
                        for &byte in b {
                            use std::fmt::Write as _;
                            let _ = write!(&mut esc, "\\x{byte:02x}");
                        }
                        esc.into_bytes()
                    }
                }
            };
            writeln!(
                stdin,
                "{} {vs_flags} {ext_flags} {min_off} {max_off} {min_len} {edit_d} {hamm_d} {}",
                pat.id.0,
                hex_encode(&expr_bytes)
            )
            .unwrap();
        }
        for c in chunks {
            writeln!(stdin, "{}", hex_encode(c)).unwrap();
        }
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let header = lines.next().unwrap();
    assert!(header.starts_with("OK "), "oracle failed: {header}");

    lines
        .map(|l| {
            let mut p = l.split_whitespace();
            MatchEvent {
                id: PatternId(p.next().unwrap().parse().unwrap()),
                from: p.next().unwrap().parse().unwrap(),
                to: p.next().unwrap().parse().unwrap(),
            }
        })
        .collect()
}

fn eval_logical_ast(op: &LogicalOp, active: &FxHashSet<PatternId>) -> bool {
    match op {
        LogicalOp::Term(id) => active.contains(id),
        LogicalOp::Not(inner) => !eval_logical_ast(inner, active),
        LogicalOp::And(items) => items.iter().all(|x| eval_logical_ast(x, active)),
        LogicalOp::Or(items) => items.iter().any(|x| eval_logical_ast(x, active)),
    }
}

fn collect_ast_refs(op: &LogicalOp, out: &mut FxHashSet<PatternId>) {
    match op {
        LogicalOp::Term(id) => {
            out.insert(*id);
        }
        LogicalOp::Not(inner) => collect_ast_refs(inner, out),
        LogicalOp::And(items) | LogicalOp::Or(items) => {
            for x in items {
                collect_ast_refs(x, out);
            }
        }
    }
}

pub fn pure_rust_reference(
    patterns: &[Pattern<'_>],
    chunks: &[&[u8]],
    mode: &str,
    horizon: SomHorizon,
) -> Vec<MatchEvent> {
    let mut full = Vec::new();
    for c in chunks {
        full.extend_from_slice(c);
    }
    let horizon_max = if mode.contains("stream") {
        match horizon {
            SomHorizon::Large => None,
            SomHorizon::Medium => Some(u32::MAX as u64),
            SomHorizon::Small => Some(u16::MAX as u64),
        }
    } else {
        None
    };

    let mut raw_hits: Vec<(u64, usize, PatternId, u64)> = Vec::new();
    let mut logical_defs: Vec<(usize, Pattern<'_>, LogicalOp, FxHashSet<PatternId>)> = Vec::new();

    for (idx, pat) in patterns.iter().enumerate() {
        if pat.flags.contains(PatternFlags::COMBINATION)
            || matches!(pat.expression, Expression::Logical(_))
        {
            let s = match pat.expression {
                Expression::Logical(s) | Expression::Regex(s) => s,
                Expression::Literal(_) => unreachable!(),
            };
            let ast = parse_logical_combination(s).unwrap();
            let mut refs = FxHashSet::default();
            collect_ast_refs(&ast, &mut refs);
            logical_defs.push((idx, *pat, ast, refs));
            continue;
        }

        let hits = eval_single_pattern_pure(pat, &full);
        for (start, end) in hits {
            let to = end as u64;
            if let Some(ext) = pat.ext {
                if let Some(min_o) = ext.min_offset
                    && to < min_o
                {
                    continue;
                }
                if let Some(max_o) = ext.max_offset
                    && to > max_o
                {
                    continue;
                }
                if let Some(min_l) = ext.min_length
                    && ((end - start) as u64) < min_l
                {
                    continue;
                }
                if ext.has_entropy_bounds() {
                    let h = dredge::simd::entropy::shannon_entropy(&full[start..end]);
                    let h_q8 = dredge::simd::entropy::clamp_entropy_to_q8(h);
                    if let Some(min_e) = ext.min_entropy_q8
                        && h_q8 < min_e
                    {
                        continue;
                    }
                    if let Some(max_e) = ext.max_entropy_q8
                        && h_q8 > max_e
                    {
                        continue;
                    }
                }
            }
            let from = if pat.flags.contains(PatternFlags::SOM_LEFTMOST) {
                let s64 = start as u64;
                if let Some(hmax) = horizon_max
                    && to.saturating_sub(s64) > hmax
                {
                    SOM_PAST_HORIZON
                } else {
                    s64
                }
            } else {
                0
            };
            raw_hits.push((to, idx, pat.id, from));
        }
    }

    raw_hits.sort_by_key(|&(to, idx, _, from)| (to, idx, from));

    let mut exhausted: FxHashSet<PatternId> = FxHashSet::default();
    let mut active_lvec: FxHashSet<PatternId> = FxHashSet::default();
    let mut delivered_at_offset: FxHashSet<(u64, PatternId, u64)> = FxHashSet::default();
    let mut out_events: Vec<MatchEvent> = Vec::new();

    for (to, idx, pid, from) in raw_hits {
        let pat = &patterns[idx];
        if pat.flags.contains(PatternFlags::SINGLEMATCH) && exhausted.contains(&pid) {
            continue;
        }
        if !delivered_at_offset.insert((to, pid, from)) {
            continue;
        }
        if pat.flags.contains(PatternFlags::SINGLEMATCH) {
            exhausted.insert(pid);
        }
        if !pat.flags.contains(PatternFlags::QUIET) {
            out_events.push(MatchEvent { id: pid, from, to });
        }

        active_lvec.insert(pid);
        for (_, cpat, ast, refs) in &logical_defs {
            if !refs.contains(&pid) {
                continue;
            }
            if eval_logical_ast(ast, &active_lvec) {
                if cpat.flags.contains(PatternFlags::SINGLEMATCH) && exhausted.contains(&cpat.id) {
                    continue;
                }
                if !delivered_at_offset.insert((to, cpat.id, 0)) {
                    continue;
                }
                if cpat.flags.contains(PatternFlags::SINGLEMATCH) {
                    exhausted.insert(cpat.id);
                }
                if !cpat.flags.contains(PatternFlags::QUIET) {
                    out_events.push(MatchEvent {
                        id: cpat.id,
                        from: 0,
                        to,
                    });
                }
            }
        }
    }

    let eod_to = full.len() as u64;
    let empty_set = FxHashSet::default();
    for (_, cpat, ast, _) in &logical_defs {
        if eval_logical_ast(ast, &empty_set) && eval_logical_ast(ast, &active_lvec) {
            if cpat.flags.contains(PatternFlags::SINGLEMATCH) && exhausted.contains(&cpat.id) {
                continue;
            }
            if delivered_at_offset.insert((eod_to, cpat.id, 0))
                && !cpat.flags.contains(PatternFlags::QUIET)
            {
                out_events.push(MatchEvent {
                    id: cpat.id,
                    from: 0,
                    to: eod_to,
                });
            }
        }
    }

    out_events
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn eval_single_pattern_pure(pat: &Pattern<'_>, data: &[u8]) -> Vec<(usize, usize)> {
    let flags = pat.flags;
    let ci = flags.contains(PatternFlags::CASELESS);

    if let Expression::Literal(lit) = pat.expression
        && pat
            .ext
            .is_none_or(|e| e.edit_distance.is_none() && e.hamming_distance.is_none())
    {
        let mut res = Vec::new();
        let n = lit.len();
        if n == 0 || data.len() < n {
            return res;
        }
        for end in n..=data.len() {
            let slice = &data[end - n..end];
            if if ci {
                slice.eq_ignore_ascii_case(lit)
            } else {
                slice == lit
            } {
                res.push((end - n, end));
            }
        }
        return res;
    }

    if let Some(ext) = pat.ext {
        if let Some(hd) = ext.hamming_distance {
            let Expression::Regex(s) = pat.expression else {
                unreachable!()
            };
            return eval_hamming_regex(s, hd as usize, ci, data);
        }
        if let Some(ed) = ext.edit_distance {
            let Expression::Regex(s) = pat.expression else {
                unreachable!()
            };
            return eval_levenshtein_regex(s, ed as usize, ci, data);
        }
    }

    let owned_esc;
    let raw_expr = match pat.expression {
        Expression::Regex(s) => s,
        Expression::Literal(b) => {
            owned_esc = b.iter().map(|x| format!("\\x{x:02x}")).collect::<String>();
            &owned_esc
        }
        Expression::Logical(_) => unreachable!(),
    };

    let mut expr = raw_expr;
    let mut eff = flags;
    loop {
        if let Some(r) = expr.strip_prefix("(*UTF8)") {
            eff |= PatternFlags::UTF8;
            expr = r;
        } else if let Some(r) = expr.strip_prefix("(*UTF)") {
            eff |= PatternFlags::UTF8;
            expr = r;
        } else if let Some(r) = expr.strip_prefix("(*UCP)") {
            eff |= PatternFlags::UTF8 | PatternFlags::UCP;
            expr = r;
        } else {
            break;
        }
    }

    let multiline = eff.contains(PatternFlags::MULTILINE);
    let mut need_start_bos = false;
    let mut need_start_line = false;
    let mut need_start_wb = false;
    let mut need_start_nwb = false;
    let mut need_end_eos = false;
    let mut need_end_z = false;
    let mut need_end_line = false;
    let mut need_end_wb = false;
    let mut need_end_nwb = false;

    if let Some(r) = expr.strip_prefix("\\A") {
        need_start_bos = true;
        expr = r;
    } else if let Some(r) = expr.strip_prefix('^') {
        if multiline {
            need_start_line = true;
        } else {
            need_start_bos = true;
        }
        expr = r;
    } else if let Some(r) = expr.strip_prefix("\\b") {
        need_start_wb = true;
        expr = r;
    } else if let Some(r) = expr.strip_prefix("\\B") {
        need_start_nwb = true;
        expr = r;
    }

    if let Some(r) = expr.strip_suffix("\\z") {
        need_end_eos = true;
        expr = r;
    } else if let Some(r) = expr.strip_suffix("\\Z") {
        need_end_z = true;
        expr = r;
    } else if let Some(r) = expr.strip_suffix('$') {
        if multiline {
            need_end_line = true;
        } else {
            need_end_z = true;
        }
        expr = r;
    } else if let Some(r) = expr.strip_suffix("\\b") {
        need_end_wb = true;
        expr = r;
    } else if let Some(r) = expr.strip_suffix("\\B") {
        need_end_nwb = true;
        expr = r;
    }

    let norm_expr = dredge::syntax::normalize_pcre_escapes(expr, multiline);
    let full_anchored = format!("\\A(?:{norm_expr})\\z");
    let syn = SyntaxConfig::new()
        .utf8(false)
        .unicode(eff.contains(PatternFlags::UCP) || eff.contains(PatternFlags::UTF8))
        .case_insensitive(eff.contains(PatternFlags::CASELESS))
        .dot_matches_new_line(eff.contains(PatternFlags::DOTALL))
        .multi_line(multiline);
    let mut builder = PikeVM::builder();
    builder.syntax(syn).thompson(NFA::config().utf8(false));
    let vm = builder.build(&full_anchored).unwrap();
    let mut cache = vm.create_cache();
    let mut caps = vm.create_captures();

    let mut out = Vec::new();
    for end in 0..=data.len() {
        if need_end_eos && end != data.len() {
            continue;
        }
        if need_end_z && !(end == data.len() || (end + 1 == data.len() && data[end] == b'\n')) {
            continue;
        }
        if need_end_line && !(end == data.len() || data[end] == b'\n') {
            continue;
        }
        if (need_end_wb || need_end_nwb) && end > 0 {
            let prev_w = is_word_byte(data[end - 1]);
            let next_w = end < data.len() && is_word_byte(data[end]);
            if need_end_wb && (prev_w == next_w) {
                continue;
            }
            if need_end_nwb && (prev_w != next_w) {
                continue;
            }
        }

        let start_range: Box<dyn Iterator<Item = usize>> = if need_start_bos {
            Box::new(0..=0usize)
        } else {
            Box::new(0..=end)
        };

        for start in start_range {
            if start > end {
                continue;
            }
            if start == end && !eff.contains(PatternFlags::ALLOWEMPTY) {
                continue;
            }
            if need_start_line && !(start == 0 || data[start - 1] == b'\n') {
                continue;
            }
            if (need_start_wb || need_start_nwb) && start < end {
                let prev_w = start > 0 && is_word_byte(data[start - 1]);
                let cur_w = is_word_byte(data[start]);
                if need_start_wb && (prev_w == cur_w) {
                    continue;
                }
                if need_start_nwb && (prev_w != cur_w) {
                    continue;
                }
            }
            let sub = &data[start..end];
            vm.search(&mut cache, &Input::new(sub), &mut caps);
            if caps.is_match() {
                out.push((start, end));
                break;
            }
        }
    }
    out
}

fn expand_simple_pattern_classes(expr: &str, caseless: bool) -> Vec<Vec<u8>> {
    let bytes = expr.as_bytes();
    let mut seq: Vec<Vec<u8>> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let close = bytes[i..].iter().position(|&c| c == b']').unwrap() + i;
            let mut set = Vec::new();
            let inner = &bytes[i + 1..close];
            let mut j = 0usize;
            while j < inner.len() {
                if j + 2 < inner.len() && inner[j + 1] == b'-' {
                    for c in inner[j]..=inner[j + 2] {
                        set.push(c);
                    }
                    j += 3;
                } else {
                    set.push(inner[j]);
                    j += 1;
                }
            }
            i = close + 1;
            let mut count = 1usize;
            if i < bytes.len() && bytes[i] == b'{' {
                let end_b = bytes[i..].iter().position(|&c| c == b'}').unwrap() + i;
                count = std::str::from_utf8(&bytes[i + 1..end_b])
                    .unwrap()
                    .parse()
                    .unwrap();
                i = end_b + 1;
            }
            for _ in 0..count {
                seq.push(set.clone());
            }
        } else {
            let b = bytes[i];
            let mut set = vec![b];
            if caseless && b.is_ascii_alphabetic() {
                set.push(b ^ 0x20);
            }
            seq.push(set);
            i += 1;
        }
    }
    seq
}

fn eval_hamming_regex(
    expr: &str,
    max_dist: usize,
    caseless: bool,
    data: &[u8],
) -> Vec<(usize, usize)> {
    let pat = expand_simple_pattern_classes(expr, caseless);
    let plen = pat.len();
    let mut out = Vec::new();
    if data.len() < plen {
        return out;
    }
    for end in plen..=data.len() {
        let start = end - plen;
        let mismatches = (0..plen)
            .filter(|&k| !pat[k].contains(&data[start + k]))
            .count();
        if mismatches <= max_dist {
            out.push((start, end));
        }
    }
    out
}

fn eval_levenshtein_regex(
    expr: &str,
    max_dist: usize,
    caseless: bool,
    data: &[u8],
) -> Vec<(usize, usize)> {
    let pat = expand_simple_pattern_classes(expr, caseless);
    let m = pat.len();
    let n = data.len();
    let mut dp = vec![0usize; m + 1];
    for (j, slot) in dp.iter_mut().enumerate() {
        *slot = j;
    }
    let mut out = Vec::new();
    for i in 1..=n {
        let mut next = vec![0usize; m + 1];
        next[0] = 0;
        for j in 1..=m {
            let sub_cost = usize::from(!pat[j - 1].contains(&data[i - 1]));
            next[j] = (dp[j] + 1).min(next[j - 1] + 1).min(dp[j - 1] + sub_cost);
        }
        dp = next;
        if dp[m] <= max_dist {
            out.push((0, i));
        }
    }
    out
}
