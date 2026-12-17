#![forbid(unsafe_code)]

use dredge::{
    Block, Compiler, Database, Pattern, PatternFlags, PatternId, ScanControl, ScanStatus, Scratch,
};
use dredge_syntax::normalize_pcre_escapes;
use fancy_regex::{Regex as FancyRegex, RegexBuilder as FancyRegexBuilder};
use regex_automata::Input;
use regex_automata::nfa::thompson::NFA;
use regex_automata::nfa::thompson::pikevm::{Cache as PikeCache, PikeVM};
use regex_automata::util::captures::Captures as PikeCaptures;
use regex_automata::util::syntax::Config as SyntaxConfig;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    NoGroups,
    Groups,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CaptureSpan {
    pub start: u64,
    pub end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureEvent<'a> {
    pub id: PatternId,
    pub from: u64,
    pub to: u64,
    pub captures: &'a [Option<CaptureSpan>],
}

#[derive(Clone, Copy, Debug)]
pub struct ChimeraPattern<'a> {
    pub id: PatternId,
    pub expression: &'a str,
    pub flags: PatternFlags,
}

impl<'a> ChimeraPattern<'a> {
    pub const fn new(id: u32, expression: &'a str, flags: PatternFlags) -> Self {
        Self {
            id: PatternId(id),
            expression,
            flags,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum ChimeraError {
    #[error("pattern set cannot be empty")]
    EmptyPatternSet,
    #[error("pattern {id:?} compile error: {message}")]
    Compile { id: PatternId, message: String },
    #[error("backtrack limit exceeded while scanning pattern {id:?}")]
    MatchLimitExceeded { id: PatternId },
}

enum VerifyEngine {
    Pike { vm: PikeVM, group_len: usize },
    Fancy { re: FancyRegex, group_len: usize },
}

struct CompiledChimeraRule {
    id: PatternId,
    singlematch: bool,
    engine: VerifyEngine,
}

pub struct ChimeraCompiler {
    mode: CaptureMode,
    backtrack_limit: usize,
}

impl ChimeraCompiler {
    pub const fn new(mode: CaptureMode) -> Self {
        Self {
            mode,
            backtrack_limit: 1_000_000,
        }
    }

    pub const fn with_backtrack_limit(mut self, limit: usize) -> Self {
        self.backtrack_limit = limit;
        self
    }

    pub fn compile(
        &self,
        patterns: &[ChimeraPattern<'_>],
    ) -> Result<ChimeraDatabase, ChimeraError> {
        if patterns.is_empty() {
            return Err(ChimeraError::EmptyPatternSet);
        }

        let mut rules = Vec::with_capacity(patterns.len());
        let mut prefilter_specs: Vec<(u32, String, PatternFlags)> = Vec::new();
        let mut always_candidates: Vec<usize> = Vec::new();

        for (rule_idx, pat) in patterns.iter().enumerate() {
            let needs_fancy = requires_fancy_engine(pat.expression);
            let engine = if !needs_fancy {
                let norm = normalize_pcre_escapes(
                    pat.expression,
                    pat.flags.contains(PatternFlags::MULTILINE),
                );
                let syn_cfg = SyntaxConfig::new()
                    .utf8(false)
                    .unicode(
                        pat.flags.contains(PatternFlags::UCP)
                            || pat.flags.contains(PatternFlags::UTF8),
                    )
                    .case_insensitive(pat.flags.contains(PatternFlags::CASELESS))
                    .dot_matches_new_line(pat.flags.contains(PatternFlags::DOTALL))
                    .multi_line(pat.flags.contains(PatternFlags::MULTILINE));

                let mut builder = PikeVM::builder();
                builder.syntax(syn_cfg).thompson(NFA::config().utf8(false));
                match builder.build(&norm) {
                    Ok(vm) => {
                        let group_len = vm.get_nfa().group_info().all_group_len();
                        VerifyEngine::Pike { vm, group_len }
                    }
                    Err(_) => build_fancy(pat, self.backtrack_limit)?,
                }
            } else {
                build_fancy(pat, self.backtrack_limit)?
            };

            if let Some(pref_str) = synthesize_prefilter_regex(pat.expression) {
                let pf_flags = (pat.flags
                    & (PatternFlags::CASELESS
                        | PatternFlags::DOTALL
                        | PatternFlags::MULTILINE
                        | PatternFlags::UTF8
                        | PatternFlags::UCP))
                    | PatternFlags::PREFILTER;
                let probe = [Pattern::regex(rule_idx as u32, &pref_str, pf_flags)];
                if Compiler::new().compile_block(&probe).is_ok() {
                    prefilter_specs.push((rule_idx as u32, pref_str, pf_flags));
                } else {
                    always_candidates.push(rule_idx);
                }
            } else {
                always_candidates.push(rule_idx);
            }

            rules.push(CompiledChimeraRule {
                id: pat.id,
                singlematch: pat.flags.contains(PatternFlags::SINGLEMATCH),
                engine,
            });
        }

        let prefilter_db = if prefilter_specs.is_empty() {
            None
        } else {
            let pats: Vec<Pattern<'_>> = prefilter_specs
                .iter()
                .map(|(idx, s, f)| Pattern::regex(*idx, s.as_str(), *f))
                .collect();
            Some(
                Compiler::new()
                    .compile_block(&pats)
                    .map_err(|e| ChimeraError::Compile {
                        id: patterns[0].id,
                        message: e.to_string(),
                    })?,
            )
        };

        Ok(ChimeraDatabase {
            mode: self.mode,
            prefilter_db,
            always_candidates,
            rules,
        })
    }
}

fn build_fancy(
    pat: &ChimeraPattern<'_>,
    backtrack_limit: usize,
) -> Result<VerifyEngine, ChimeraError> {
    let mut inline_flags = String::new();
    if pat.flags.contains(PatternFlags::CASELESS) {
        inline_flags.push('i');
    }
    if pat.flags.contains(PatternFlags::MULTILINE) {
        inline_flags.push('m');
    }
    if pat.flags.contains(PatternFlags::DOTALL) {
        inline_flags.push('s');
    }
    let full_expr = if inline_flags.is_empty() {
        pat.expression.to_string()
    } else {
        format!("(?{inline_flags}){}", pat.expression)
    };
    let re = FancyRegexBuilder::new(&full_expr)
        .backtrack_limit(backtrack_limit)
        .build()
        .map_err(|e| ChimeraError::Compile {
            id: pat.id,
            message: e.to_string(),
        })?;
    let group_len = re.captures_len();
    Ok(VerifyEngine::Fancy { re, group_len })
}

fn requires_fancy_engine(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let n = bytes[i + 1];
            if n.is_ascii_digit() && n != b'0' {
                return true;
            }
            if n == b'k' {
                return true;
            }
            i += 2;
            continue;
        }
        if bytes[i] == b'(' && i + 2 < bytes.len() && bytes[i + 1] == b'?' {
            let c = bytes[i + 2];
            if c == b'=' || c == b'!' || c == b'<' || c == b'>' || c == b'(' {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn synthesize_prefilter_regex(expr: &str) -> Option<String> {
    if !requires_fancy_engine(expr) {
        return Some(expr.to_string());
    }
    let bytes = expr.as_bytes();
    let mut paren_depth = 0i32;
    let mut in_class = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if b == b'[' && !in_class {
            in_class = true;
        } else if b == b']' && in_class {
            in_class = false;
        } else if !in_class && b == b'(' {
            paren_depth += 1;
        } else if !in_class && b == b')' {
            paren_depth = (paren_depth - 1).max(0);
        } else if !in_class && paren_depth == 0 && b == b'|' {
            return None;
        }
        i += 1;
    }

    let mut best_lit = String::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut positive_look_depth1 = false;
    in_class = false;
    i = 0;

    let flush_cur = |cur: &mut String, best: &mut String| {
        if cur.len() > best.len() {
            *best = cur.clone();
        }
        cur.clear();
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            let n = bytes[i + 1];
            if !in_class
                && (depth == 0 || (depth == 1 && positive_look_depth1))
                && matches!(n, b'.' | b'-' | b'/' | b':' | b';' | b'=' | b'@' | b'_')
            {
                let optional_next =
                    i + 2 < bytes.len() && matches!(bytes[i + 2], b'?' | b'*' | b'{');
                if !optional_next {
                    cur.push('\\');
                    cur.push(n as char);
                } else {
                    flush_cur(&mut cur, &mut best_lit);
                }
            } else if !in_class {
                flush_cur(&mut cur, &mut best_lit);
            }
            i += 2;
            continue;
        }
        if b == b'[' && !in_class {
            flush_cur(&mut cur, &mut best_lit);
            in_class = true;
            i += 1;
            continue;
        }
        if b == b']' && in_class {
            in_class = false;
            i += 1;
            continue;
        }
        if in_class {
            i += 1;
            continue;
        }
        if b == b'(' {
            flush_cur(&mut cur, &mut best_lit);
            depth += 1;
            if depth == 1 {
                if bytes[i..].starts_with(b"(?=") {
                    positive_look_depth1 = true;
                    i += 3;
                    continue;
                } else if bytes[i..].starts_with(b"(?<=") {
                    positive_look_depth1 = true;
                    i += 4;
                    continue;
                } else {
                    positive_look_depth1 = false;
                }
            }
            i += 1;
            continue;
        }
        if b == b')' {
            flush_cur(&mut cur, &mut best_lit);
            if depth == 1 {
                positive_look_depth1 = false;
            }
            depth = (depth - 1).max(0);
            i += 1;
            continue;
        }
        if b == b'|' && depth == 1 && positive_look_depth1 {
            cur.clear();
            positive_look_depth1 = false;
            i += 1;
            continue;
        }

        let active_ctx = depth == 0 || (depth == 1 && positive_look_depth1);
        let is_plain = b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'_' | b'=' | b':' | b';' | b'@' | b'<' | b'>' | b'/' | b' '
            );
        let optional_next = i + 1 < bytes.len() && matches!(bytes[i + 1], b'?' | b'*' | b'{');
        if active_ctx && is_plain && !optional_next {
            cur.push(b as char);
        } else {
            flush_cur(&mut cur, &mut best_lit);
        }
        i += 1;
    }
    flush_cur(&mut cur, &mut best_lit);
    (best_lit.len() >= 2).then_some(best_lit)
}

pub struct ChimeraDatabase {
    mode: CaptureMode,
    prefilter_db: Option<Database<Block>>,
    always_candidates: Vec<usize>,
    rules: Vec<CompiledChimeraRule>,
}

pub struct ChimeraScratch {
    pf_scratch: Scratch,
    pike_caches: Vec<Option<PikeCache>>,
    pike_caps: Vec<Option<PikeCaptures>>,
    candidate_flags: Vec<bool>,
    span_buf: Vec<Option<CaptureSpan>>,
}

impl ChimeraDatabase {
    pub fn alloc_scratch(&self) -> ChimeraScratch {
        let pf_scratch = self
            .prefilter_db
            .as_ref()
            .map_or_else(Scratch::new, Database::alloc_scratch);
        let mut pike_caches = Vec::with_capacity(self.rules.len());
        let mut pike_caps = Vec::with_capacity(self.rules.len());
        let mut max_groups = 1usize;

        for r in &self.rules {
            match &r.engine {
                VerifyEngine::Pike { vm, group_len } => {
                    pike_caches.push(Some(vm.create_cache()));
                    pike_caps.push(Some(vm.create_captures()));
                    max_groups = max_groups.max(*group_len);
                }
                VerifyEngine::Fancy { group_len, .. } => {
                    pike_caches.push(None);
                    pike_caps.push(None);
                    max_groups = max_groups.max(*group_len);
                }
            }
        }

        ChimeraScratch {
            pf_scratch,
            pike_caches,
            pike_caps,
            candidate_flags: vec![false; self.rules.len()],
            span_buf: vec![None; max_groups],
        }
    }

    pub fn scan<F>(
        &self,
        data: &[u8],
        scratch: &mut ChimeraScratch,
        mut on_match: F,
    ) -> Result<ScanStatus, ChimeraError>
    where
        F: FnMut(CaptureEvent<'_>) -> ScanControl,
    {
        scratch.candidate_flags.fill(false);
        for &idx in &self.always_candidates {
            scratch.candidate_flags[idx] = true;
        }

        if let Some(pf_db) = &self.prefilter_db {
            let flags_ref = &mut scratch.candidate_flags;
            let _ = pf_db.scan(data, &mut scratch.pf_scratch, |ev| {
                flags_ref[ev.id.0 as usize] = true;
                ScanControl::Continue
            });
        }

        #[derive(Clone)]
        struct PendingCapture {
            id: PatternId,
            from: u64,
            to: u64,
            rule_order: usize,
            spans: Vec<Option<CaptureSpan>>,
        }

        let mut collected: Vec<PendingCapture> = Vec::new();

        for (r_idx, rule) in self.rules.iter().enumerate() {
            if !scratch.candidate_flags[r_idx] {
                continue;
            }
            match &rule.engine {
                VerifyEngine::Pike { vm, group_len } => {
                    let cache = scratch.pike_caches[r_idx].as_mut().unwrap();
                    let caps = scratch.pike_caps[r_idx].as_mut().unwrap();
                    let mut search_pos = 0usize;
                    while search_pos <= data.len() {
                        let input = Input::new(data).span(search_pos..data.len());
                        vm.search(cache, &input, caps);
                        let Some(m) = caps.get_match() else {
                            break;
                        };
                        let start = m.start();
                        let end = m.end();
                        let spans = if self.mode == CaptureMode::Groups {
                            let mut v = Vec::with_capacity(*group_len);
                            for g in 0..*group_len {
                                v.push(caps.get_group(g).map(|sp| CaptureSpan {
                                    start: sp.start as u64,
                                    end: sp.end as u64,
                                }));
                            }
                            v
                        } else {
                            Vec::new()
                        };
                        collected.push(PendingCapture {
                            id: rule.id,
                            from: start as u64,
                            to: end as u64,
                            rule_order: r_idx,
                            spans,
                        });
                        if rule.singlematch {
                            break;
                        }
                        search_pos = if end > start { end } else { end + 1 };
                    }
                }
                VerifyEngine::Fancy { re, group_len } => {
                    let Ok(text) = std::str::from_utf8(data) else {
                        continue;
                    };
                    let mut search_pos = 0usize;
                    while search_pos <= text.len() {
                        let res = re
                            .captures_from_pos(text, search_pos)
                            .map_err(|_| ChimeraError::MatchLimitExceeded { id: rule.id })?;
                        let Some(caps) = res else {
                            break;
                        };
                        let m0 = caps.get(0).unwrap();
                        let start = m0.start();
                        let end = m0.end();
                        let spans = if self.mode == CaptureMode::Groups {
                            let mut v = Vec::with_capacity(*group_len);
                            for g in 0..*group_len {
                                v.push(caps.get(g).map(|sp| CaptureSpan {
                                    start: sp.start() as u64,
                                    end: sp.end() as u64,
                                }));
                            }
                            v
                        } else {
                            Vec::new()
                        };
                        collected.push(PendingCapture {
                            id: rule.id,
                            from: start as u64,
                            to: end as u64,
                            rule_order: r_idx,
                            spans,
                        });
                        if rule.singlematch {
                            break;
                        }
                        if end > start {
                            search_pos = end;
                        } else if end < text.len() {
                            let step = text[end..].chars().next().map_or(1, char::len_utf8);
                            search_pos = end + step;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        collected.sort_by_key(|c| (c.to, c.from, c.rule_order));

        for item in &collected {
            scratch.span_buf.clear();
            scratch.span_buf.extend_from_slice(&item.spans);
            let ctrl = on_match(CaptureEvent {
                id: item.id,
                from: item.from,
                to: item.to,
                captures: &scratch.span_buf,
            });
            if ctrl == ScanControl::Terminate {
                return Ok(ScanStatus::Terminated);
            }
        }

        Ok(ScanStatus::Completed)
    }
}
