use crate::simd::byte_rank;
use crate::syntax::hir::Source;
use crate::{CompileError, Dialect, PatternFlags, PatternId};
use indexmap::IndexSet;
use regex_automata::{MatchKind, PatternID, PatternSet, meta, nfa::thompson::WhichCaptures};
use regex_syntax::{
    ParserBuilder,
    hir::{
        Hir, Look,
        literal::{Extractor, Seq},
    },
};
use std::error::Error;

pub use regex_automata::{Anchored, Input, Match, Span, util::captures::Captures};

#[derive(Clone, Copy, Debug)]
enum SearchStart {
    Direct,
    RequiredByte { offset: usize, byte: u8 },
}

impl SearchStart {
    fn new(hir: &Hir, prefixes: &Seq) -> Self {
        if hir.properties().look_set_prefix().contains(Look::Start) {
            return Self::Direct;
        }
        let Some(prefix) = prefixes.longest_common_prefix() else {
            return Self::Direct;
        };
        match prefix
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|&(_, byte)| byte_rank(byte, false))
        {
            Some((offset, byte)) => Self::RequiredByte { offset, byte },
            None => Self::Direct,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RegexBuilder {
    dialect: Dialect,
    flags: PatternFlags,
    parser: ParserBuilder,
    config: meta::Config,
}

impl Default for RegexBuilder {
    fn default() -> Self {
        let mut parser = ParserBuilder::new();
        parser.utf8(false);
        Self {
            dialect: Dialect::Rust,
            flags: PatternFlags::UCP,
            parser,
            config: meta::Regex::config().utf8_empty(false),
        }
    }
}

impl RegexBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn dialect(&mut self, dialect: Dialect) -> &mut Self {
        self.dialect = dialect;
        self
    }

    pub fn case_insensitive(&mut self, enabled: bool) -> &mut Self {
        self.flags.set(PatternFlags::CASELESS, enabled);
        self
    }

    pub fn unicode(&mut self, enabled: bool) -> &mut Self {
        self.flags.set(PatternFlags::UCP, enabled);
        self
    }

    pub fn utf8(&mut self, enabled: bool) -> &mut Self {
        self.parser.utf8(enabled);
        self.config = self.config.clone().utf8_empty(enabled);
        self
    }

    pub fn multi_line(&mut self, enabled: bool) -> &mut Self {
        self.flags.set(PatternFlags::MULTILINE, enabled);
        self
    }

    pub fn dot_matches_new_line(&mut self, enabled: bool) -> &mut Self {
        self.flags.set(PatternFlags::DOTALL, enabled);
        self
    }

    pub fn crlf(&mut self, enabled: bool) -> &mut Self {
        self.parser.crlf(enabled);
        self
    }

    pub fn line_terminator(&mut self, byte: u8) -> &mut Self {
        self.parser.line_terminator(byte);
        self.config = self.config.clone().line_terminator(byte);
        self
    }

    pub fn size_limit(&mut self, bytes: usize) -> &mut Self {
        self.config = self.config.clone().nfa_size_limit(Some(bytes));
        self
    }

    fn parse_with_id(&self, id: PatternId, pattern: &str) -> Result<Hir, CompileError> {
        Source::new(pattern, self.dialect, self.flags)
            .parse(&self.parser)
            .map_err(|error| CompileError::Syntax {
                id,
                message: error.to_string(),
            })
    }

    pub fn parse(&self, pattern: &str) -> Result<Hir, CompileError> {
        self.parse_with_id(PatternId(0), pattern)
    }

    pub fn build(&self, pattern: &str) -> Result<Regex, CompileError> {
        self.build_from_hir(&self.parse(pattern)?)
    }

    pub fn build_from_hir(&self, hir: &Hir) -> Result<Regex, CompileError> {
        if self.config.get_utf8_empty() && !hir.properties().is_utf8() {
            return Err(CompileError::Unsupported {
                id: PatternId(0),
                reason: "HIR may match invalid UTF-8",
            });
        }
        self.compile_hir(hir, &Extractor::new().extract(hir))
            .map_err(|error| match error.size_limit() {
                Some(_) => CompileError::ResourceLimit {
                    id: PatternId(0),
                    reason: "compiled regex exceeds the NFA size limit",
                },
                None => CompileError::Syntax {
                    id: PatternId(0),
                    message: error.source().unwrap_or(&error).to_string(),
                },
            })
    }

    pub(crate) fn compile_hir(
        &self,
        hir: &Hir,
        prefixes: &Seq,
    ) -> Result<Regex, Box<meta::BuildError>> {
        meta::Regex::builder()
            .configure(self.config.clone())
            .build_from_hir(hir)
            .map(|inner| Regex {
                inner,
                start: SearchStart::new(hir, prefixes),
            })
            .map_err(Box::new)
    }

    pub fn build_set<S: AsRef<str>>(
        &self,
        patterns: impl IntoIterator<Item = S>,
    ) -> Result<RegexSet, CompileError> {
        self.build_set_with_ids(
            patterns
                .into_iter()
                .enumerate()
                .map(|(index, pattern)| (PatternId(index as u32), pattern)),
        )
    }

    pub fn build_set_with_ids<S: AsRef<str>>(
        &self,
        patterns: impl IntoIterator<Item = (PatternId, S)>,
    ) -> Result<RegexSet, CompileError> {
        let mut ids = IndexSet::new();
        let mut hirs = Vec::new();
        for (id, pattern) in patterns {
            if !ids.insert(id) {
                return Err(CompileError::Unsupported {
                    id,
                    reason: "duplicate pattern ID in regex set",
                });
            }
            hirs.push(self.parse_with_id(id, pattern.as_ref())?);
        }
        let config = self
            .config
            .clone()
            .match_kind(MatchKind::All)
            .which_captures(WhichCaptures::Implicit);
        let inner = meta::Regex::builder()
            .configure(config)
            .build_many_from_hir(&hirs)
            .map_err(|error| CompileError::SetBuild {
                message: error.source().unwrap_or(&error).to_string(),
            })?;
        let mut start = SearchStart::Direct;
        let extractor = Extractor::new();
        if let Some((first, rest)) = hirs.split_first() {
            let prefixes = extractor.extract(first);
            if let SearchStart::RequiredByte { offset, byte } = SearchStart::new(first, &prefixes)
                && rest.iter().all(|hir| {
                    extractor
                        .extract(hir)
                        .longest_common_prefix()
                        .and_then(|p| p.get(offset))
                        == Some(&byte)
                })
            {
                start = SearchStart::RequiredByte { offset, byte };
            }
        }
        Ok(RegexSet {
            regex: Regex { inner, start },
            ids: ids.into_iter().collect(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Regex {
    pub(crate) inner: meta::Regex,
    start: SearchStart,
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Self, CompileError> {
        RegexBuilder::new().build(pattern)
    }

    #[inline]
    pub(crate) fn input<'h>(&self, input: impl Into<Input<'h>>) -> Input<'h> {
        let mut input = input.into();
        if let SearchStart::RequiredByte { offset, byte } = self.start
            && input.get_anchored() == Anchored::No
            && !input.is_done()
        {
            let span = input.get_span();
            let suffix = input.haystack()[span.range()]
                .get(offset..)
                .unwrap_or_default();
            let start = memchr::memchr(byte, suffix).map_or(span.end + 1, |pos| span.start + pos);
            input.set_start(start);
        }
        input
    }

    pub fn is_match<'h>(&self, input: impl Into<Input<'h>>) -> bool {
        self.inner.is_match(self.input(input))
    }

    pub fn find<'h>(&self, input: impl Into<Input<'h>>) -> Option<Match> {
        self.inner.find(self.input(input))
    }

    pub fn find_at(&self, data: &[u8], at: usize) -> Option<Match> {
        if at > data.len() {
            return None;
        }
        self.find(Input::new(data).range(at..))
    }

    pub fn find_iter<'h>(&self, input: impl Into<Input<'h>>) -> meta::FindMatches<'_, 'h> {
        self.inner.find_iter(self.input(input))
    }

    pub fn captures<'h>(&self, input: impl Into<Input<'h>>) -> Option<Captures> {
        let mut caps = self.create_captures();
        self.captures_read(&mut caps, input).then_some(caps)
    }

    pub fn captures_at(&self, data: &[u8], at: usize) -> Option<Captures> {
        if at > data.len() {
            return None;
        }
        self.captures(Input::new(data).range(at..))
    }

    pub fn create_captures(&self) -> Captures {
        self.inner.create_captures()
    }

    pub fn captures_read<'h>(&self, caps: &mut Captures, input: impl Into<Input<'h>>) -> bool {
        self.inner.captures(self.input(input), caps);
        caps.is_match()
    }

    pub fn captures_iter<'h>(&self, input: impl Into<Input<'h>>) -> meta::CapturesMatches<'_, 'h> {
        self.inner.captures_iter(self.input(input))
    }

    pub fn capture_names(&self) -> impl Iterator<Item = Option<&str>> {
        self.inner.group_info().pattern_names(PatternID::ZERO)
    }
}

#[derive(Clone, Debug)]
pub struct RegexSet {
    regex: Regex,
    ids: Box<[PatternId]>,
}

#[derive(Debug)]
pub struct SetMatches {
    membership: PatternSet,
    ids: Vec<PatternId>,
}

impl RegexSet {
    pub fn new<S: AsRef<str>>(patterns: impl IntoIterator<Item = S>) -> Result<Self, CompileError> {
        RegexBuilder::new().build_set(patterns)
    }

    pub fn is_match<'h>(&self, input: impl Into<Input<'h>>) -> bool {
        self.regex.is_match(input)
    }

    pub fn matches<'h>(&self, input: impl Into<Input<'h>>) -> Vec<PatternId> {
        let mut matches = self.create_matches();
        self.matches_read(&mut matches, input);
        matches.ids
    }

    pub fn create_matches(&self) -> SetMatches {
        SetMatches {
            membership: PatternSet::new(self.ids.len()),
            ids: Vec::new(),
        }
    }

    pub fn matches_read<'s, 'h>(
        &self,
        matches: &'s mut SetMatches,
        input: impl Into<Input<'h>>,
    ) -> &'s [PatternId] {
        if matches.membership.capacity() < self.ids.len() {
            matches.membership = PatternSet::new(self.ids.len());
        } else {
            matches.membership.clear();
        }
        matches.ids.clear();
        self.regex
            .inner
            .which_overlapping_matches(&self.regex.input(input), &mut matches.membership);
        matches
            .ids
            .extend(matches.membership.iter().map(|id| self.ids[id.as_usize()]));
        &matches.ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_plans_preserve_ranges_and_explicit_anchoring() {
        let re = Regex::new(r"\bitem=(?<value>\w+)").unwrap();
        let haystack = b"item=one xitem=wrong item=right";
        let input = Input::new(haystack).range(5..);
        assert_eq!(re.input(input.clone()).start(), 10);
        assert!(re.input(Input::new(haystack).range(5..14)).is_done());
        let anchored = input.clone().anchored(Anchored::Yes);
        assert_eq!(re.input(anchored.clone()).start(), 5);
        assert!(!re.is_match(anchored));
        let mut slots = re.create_captures();
        assert!(re.captures_read(&mut slots, input));
        assert_eq!(slots.get_group_by_name("value").unwrap().range(), 26..31);
        assert!(!re.captures_read(&mut slots, b"zzz"));
        assert!(slots.get_match().is_none());
        let set = RegexSet::new(["item=one", "item=two"]).unwrap();
        assert!(set.regex.input(b"miss").is_done());
        assert_eq!(set.matches(b"item=two"), [PatternId(1)]);
    }

    #[test]
    fn planned_and_direct_search_agree_at_every_offset() {
        let data = b"xitem=a item=abc\nfoo\xfffoo item=zz";
        for pattern in [
            r"\bitem=(\w+)",
            r"\Aitem=a",
            r"item=|foo",
            r"(?:foo)?item=",
            r"(?i)FoO",
            r"item=|",
            r"(?-u:\xfffoo)",
            r"(?m)^foo",
            r"item=([a-z]+?)",
        ] {
            let re = Regex::new(pattern).unwrap();
            for start in 0..=data.len() {
                for end in start..=data.len() {
                    let input = Input::new(data).span(start..end);
                    assert_eq!(re.is_match(input.clone()), re.inner.is_match(input.clone()));
                    assert_eq!(re.find(input.clone()), re.inner.find(input.clone()));
                    assert!(
                        re.find_iter(input.clone())
                            .eq(re.inner.find_iter(input.clone()))
                    );
                    let spans = |caps: Captures| caps.iter().collect::<Vec<_>>();
                    assert!(
                        re.captures_iter(input.clone())
                            .map(spans)
                            .eq(re.inner.captures_iter(input).map(spans))
                    );
                }
            }
        }
    }
}
