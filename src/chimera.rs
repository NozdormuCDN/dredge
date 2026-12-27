use crate::syntax::hir::Source;
use crate::{
    Block, Captures, CompileError, Compiler, Database, Dialect, Pattern, PatternFlags, PatternId,
    Regex, RegexBuilder, ScanControl, ScanError, ScanStatus, Scratch,
};
use fancy_regex::{
    BytesMode, Regex as FancyRegex, RegexBuilder as FancyRegexBuilder, RuntimeError,
};
use fixedbitset::FixedBitSet;
use regex_automata::{meta, util::iter::Searcher};
use regex_syntax::{ParserBuilder, ast::ErrorKind, hir::literal::Extractor};
use smallvec::SmallVec;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::error::Error;
use std::sync::{Arc, Weak};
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
    #[error("pattern {id:?} search error: {message}")]
    Search { id: PatternId, message: String },
    #[error("prefilter compilation failed: {0}")]
    Prefilter(#[from] CompileError),
    #[error(transparent)]
    Scan(#[from] ScanError),
}

enum Engine {
    Regular(Regex),
    Fancy(FancyRegex),
}

struct Rule {
    id: PatternId,
    singlematch: bool,
    engine: Engine,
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
        let mut prefixes = Vec::new();
        let mut unconditional = FixedBitSet::with_capacity(patterns.len());
        unconditional.insert_range(..);
        let builder = RegexBuilder::new();
        let mut parser = ParserBuilder::new();
        parser.utf8(false);
        for (index, pattern) in patterns.iter().enumerate() {
            let id = pattern.id;
            let source = Source::new(pattern.expression, Dialect::Pcre, pattern.flags);
            let engine = match source.parse(&parser) {
                Ok(hir) => {
                    let mut seq = Extractor::new().extract(&hir);
                    let re =
                        builder
                            .compile_hir(&hir, &seq)
                            .map_err(|error| ChimeraError::Compile {
                                id,
                                message: error.source().unwrap_or(&error).to_string(),
                            })?;
                    if patterns.len() > 1 {
                        seq.optimize_for_prefix_by_preference();
                        if let Some(lits) = seq.literals()
                            && !lits.is_empty()
                            && lits.iter().all(|lit| !lit.is_empty())
                        {
                            unconditional.set(index, false);
                            prefixes.push((index as u32, seq));
                        }
                    }
                    Engine::Regular(re)
                }
                Err(err) => {
                    let extension = match err.as_ref() {
                        regex_syntax::Error::Parse(error) => matches!(
                            error.kind(),
                            ErrorKind::UnsupportedBackreference
                                | ErrorKind::UnsupportedLookAround
                                | ErrorKind::FlagUnrecognized
                                | ErrorKind::EscapeUnrecognized
                        ),
                        _ => false,
                    };
                    if !extension {
                        return Err(ChimeraError::Compile {
                            id,
                            message: err.to_string(),
                        });
                    }
                    let flags = source.flags;
                    let mode = if flags.contains(PatternFlags::UCP) {
                        BytesMode::UnicodeBytes
                    } else {
                        BytesMode::Ascii
                    };
                    let re = FancyRegexBuilder::new(&source.expression)
                        .bytes_mode(mode)
                        .case_insensitive(flags.contains(PatternFlags::CASELESS))
                        .multi_line(flags.contains(PatternFlags::MULTILINE))
                        .dot_matches_new_line(flags.contains(PatternFlags::DOTALL))
                        .backtrack_limit(self.backtrack_limit)
                        .build()
                        .map_err(|error| ChimeraError::Compile {
                            id,
                            message: error.to_string(),
                        })?;
                    Engine::Fancy(re)
                }
            };
            rules.push(Rule {
                id,
                singlematch: pattern.flags.contains(PatternFlags::SINGLEMATCH),
                engine,
            });
        }

        let prefilter = if prefixes.is_empty() {
            None
        } else {
            let mut literals = Vec::new();
            for (index, seq) in &prefixes {
                for lit in seq.literals().unwrap() {
                    literals.push(Pattern::literal(
                        *index,
                        lit.as_bytes(),
                        PatternFlags::SINGLEMATCH,
                    ));
                }
            }
            Some(Compiler::new().compile_block(&literals)?)
        };
        Ok(ChimeraDatabase {
            mode: self.mode,
            prefilter,
            unconditional,
            rules: rules.into(),
        })
    }
}

pub struct ChimeraDatabase {
    mode: CaptureMode,
    prefilter: Option<Database<Block>>,
    unconditional: FixedBitSet,
    rules: Arc<[Rule]>,
}

type Pending = BinaryHeap<Reverse<(u64, u64, usize)>>;

pub struct ChimeraScratch {
    owner: Weak<[Rule]>,
    prefilter: Scratch,
    candidates: FixedBitSet,
    states: Vec<RuleScratch>,
    pending: Pending,
}

#[derive(Default)]
struct RuleScratch {
    regular: Option<Box<(meta::Cache, Option<Captures>)>>,
    spans: Vec<Option<CaptureSpan>>,
}

enum Matches<'r, 'h> {
    Regular {
        re: &'r meta::Regex,
        searcher: Searcher<'h>,
        cache: &'r mut meta::Cache,
        caps: Option<&'r mut Captures>,
    },
    Fancy(fancy_regex::Matches<'r, 'h, [u8]>),
    FancyGroups(fancy_regex::CaptureMatches<'r, 'h, [u8]>),
}

struct Cursor<'r, 'h> {
    rule: &'r Rule,
    matches: Matches<'r, 'h>,
    spans: &'r mut Vec<Option<CaptureSpan>>,
}

impl Cursor<'_, '_> {
    fn event(&self, from: u64, to: u64) -> CaptureEvent<'_> {
        CaptureEvent {
            id: self.rule.id,
            from,
            to,
            captures: self.spans,
        }
    }

    fn enqueue(&mut self, index: usize, pending: &mut Pending) -> Result<(), ChimeraError> {
        if let Some(event) = self.advance()? {
            pending.push(Reverse((event.to, event.from, index)));
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<Option<CaptureEvent<'_>>, ChimeraError> {
        let id = self.rule.id;
        let search_error = |error| match error {
            fancy_regex::Error::RuntimeError(RuntimeError::BacktrackLimitExceeded) => {
                ChimeraError::MatchLimitExceeded { id }
            }
            _ => ChimeraError::Search {
                id,
                message: error.to_string(),
            },
        };
        let (start, end) = match &mut self.matches {
            Matches::Regular {
                re,
                searcher,
                cache,
                caps,
            } => {
                let Some(m) = searcher.advance(|input| {
                    if let Some(caps) = caps {
                        re.search_captures_with(cache, input, caps);
                        Ok(caps.get_match())
                    } else {
                        Ok(re.search_with(cache, input))
                    }
                }) else {
                    return Ok(None);
                };
                if let Some(caps) = caps {
                    self.spans.clear();
                    let (pairs, _) = caps.slots().as_chunks::<2>();
                    self.spans.extend(pairs.iter().map(|&[start, end]| {
                        Some(CaptureSpan {
                            start: start?.get() as u64,
                            end: end?.get() as u64,
                        })
                    }));
                }
                (m.start(), m.end())
            }
            Matches::Fancy(iter) => {
                let Some(m) = iter.next().transpose().map_err(search_error)? else {
                    return Ok(None);
                };
                (m.start(), m.end())
            }
            Matches::FancyGroups(iter) => {
                let Some(caps) = iter.next().transpose().map_err(search_error)? else {
                    return Ok(None);
                };
                let m = caps.get(0).unwrap();
                self.spans.clear();
                self.spans.extend(caps.iter().map(|group| {
                    group.map(|span| CaptureSpan {
                        start: span.start() as u64,
                        end: span.end() as u64,
                    })
                }));
                (m.start(), m.end())
            }
        };
        Ok(Some(self.event(start as u64, end as u64)))
    }
}

impl ChimeraDatabase {
    pub fn alloc_scratch(&self) -> ChimeraScratch {
        ChimeraScratch {
            owner: Arc::downgrade(&self.rules),
            candidates: self.unconditional.clone(),
            prefilter: self
                .prefilter
                .as_ref()
                .map_or_else(Scratch::new, Database::alloc_scratch),
            states: self.rules.iter().map(|_| RuleScratch::default()).collect(),
            pending: BinaryHeap::new(),
        }
    }

    fn select_candidates(
        &self,
        data: &[u8],
        scratch: &mut ChimeraScratch,
    ) -> Result<usize, ScanError> {
        if !std::ptr::eq(scratch.owner.as_ptr(), Arc::as_ptr(&self.rules)) {
            return Err(ScanError::IncompatibleScratch);
        }
        if let Some(db) = &self.prefilter {
            scratch.candidates.clone_from(&self.unconditional);
            db.scan(data, &mut scratch.prefilter, |ev| {
                scratch.candidates.insert(ev.id.0 as usize);
                ScanControl::Continue
            })?;
            return Ok(scratch.candidates.count_ones(..));
        }
        Ok(self.rules.len())
    }

    #[inline]
    fn cursor<'r, 'h>(
        &self,
        rule: &'r Rule,
        state: &'r mut RuleScratch,
        data: &'h [u8],
    ) -> Option<Cursor<'r, 'h>> {
        let matches = match &rule.engine {
            Engine::Regular(re) => {
                let input = re.input(data);
                if input.is_done() {
                    return None;
                }
                let (cache, caps) = state
                    .regular
                    .get_or_insert_with(|| {
                        Box::new((
                            re.inner.create_cache(),
                            (self.mode == CaptureMode::Groups).then(|| re.create_captures()),
                        ))
                    })
                    .as_mut();
                Matches::Regular {
                    re: &re.inner,
                    searcher: Searcher::new(input),
                    cache,
                    caps: caps.as_mut(),
                }
            }
            Engine::Fancy(re) => match self.mode {
                CaptureMode::Groups => Matches::FancyGroups(re.captures_iter(data)),
                CaptureMode::NoGroups => Matches::Fancy(re.find_iter(data)),
            },
        };
        Some(Cursor {
            rule,
            matches,
            spans: &mut state.spans,
        })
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
        let count = self.select_candidates(data, scratch)?;
        let pending = &mut scratch.pending;
        pending.clear();
        if count == 1 {
            let index = if self.rules.len() == 1 {
                0
            } else {
                scratch.candidates.minimum().unwrap()
            };
            let rule = &self.rules[index];
            if let Some(mut cursor) = self.cursor(rule, &mut scratch.states[index], data) {
                while let Some(event) = cursor.advance()? {
                    if on_match(event) == ScanControl::Terminate {
                        return Ok(ScanStatus::Terminated);
                    }
                    if rule.singlematch {
                        break;
                    }
                }
            }
            return Ok(ScanStatus::Completed);
        }
        let mut cursors = SmallVec::<[Cursor; 4]>::with_capacity(count);
        let mut states = scratch.states.iter_mut();
        let mut next = 0;
        for index in scratch.candidates.ones() {
            let rule = &self.rules[index];
            let state = states.nth(index - next).unwrap();
            next = index + 1;
            let Some(mut cursor) = self.cursor(rule, state, data) else {
                continue;
            };
            cursor.enqueue(cursors.len(), pending)?;
            cursors.push(cursor);
        }
        while let Some(Reverse((end, start, index))) = pending.pop() {
            let cursor = &mut cursors[index];
            if on_match(cursor.event(start, end)) == ScanControl::Terminate {
                return Ok(ScanStatus::Terminated);
            }
            if !cursor.rule.singlematch {
                cursor.enqueue(index, pending)?;
            }
        }
        Ok(ScanStatus::Completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_required_prefix_skips_the_single_rule_verifier() {
        let rule = ChimeraPattern::new(
            9,
            r"\bitem=([a-zA-Z]+);qty=([0-9]{2});",
            PatternFlags::empty(),
        );
        let db = ChimeraCompiler::new(CaptureMode::Groups)
            .compile(&[rule])
            .unwrap();
        let mut scratch = db.alloc_scratch();
        let mut data = vec![b'x'; 65536];
        db.scan(&data, &mut scratch, |_| panic!("unexpected match"))
            .unwrap();
        assert!(scratch.states[0].regular.is_none());
        data.extend_from_slice(b"item=Pear;qty=07; item=Fig;qty=42;");
        let mut hits = Vec::new();
        db.scan(&data, &mut scratch, |ev| {
            hits.push((ev.from, ev.to, ev.captures[1]));
            ScanControl::Continue
        })
        .unwrap();
        assert_eq!(scratch.pending.capacity(), 0);
        assert_eq!(
            hits,
            [(
                65554,
                65570,
                Some(CaptureSpan {
                    start: 65559,
                    end: 65562
                })
            )]
        );
    }
}
