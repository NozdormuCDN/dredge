use dredge::{Regex, RegexBuilder};
use grep_matcher::{LineTerminator, Match, Matcher, NoCaptures, NoError};
use regex_syntax::hir::{Class, HirKind};
use std::io;

pub struct LineMatcher {
    regex: Regex,
    terminator: Option<LineTerminator>,
}

impl LineMatcher {
    pub fn new(pattern: &str, insensitive: bool) -> io::Result<Self> {
        let mut builder = RegexBuilder::new();
        builder.case_insensitive(insensitive).multi_line(true);
        let hir = builder.parse(pattern).map_err(io::Error::other)?;
        let mut line_safe = !hir.properties().look_set().contains_anchor_haystack();
        let mut pending = vec![&hir];
        while let Some(node) = pending.pop() {
            match node.kind() {
                HirKind::Literal(literal) if literal.0.contains(&b'\n') => {
                    return Err(io::Error::other("literal line terminator in regex"));
                }
                HirKind::Literal(literal) if literal.0.contains(&0) => {
                    return Err(io::Error::other("pattern contains a literal NUL byte"));
                }
                HirKind::Class(Class::Unicode(class)) => {
                    line_safe &= !class.iter().any(|r| (r.start()..=r.end()).contains(&'\n'));
                }
                HirKind::Class(Class::Bytes(class)) => {
                    line_safe &= !class.iter().any(|r| (r.start()..=r.end()).contains(&b'\n'));
                }
                _ => pending.extend(node.kind().subs()),
            }
        }
        Ok(Self {
            regex: builder.build_from_hir(&hir).map_err(io::Error::other)?,
            terminator: line_safe.then(|| LineTerminator::byte(b'\n')),
        })
    }
}

impl Matcher for LineMatcher {
    type Captures = NoCaptures;
    type Error = NoError;

    fn find_at(&self, haystack: &[u8], at: usize) -> Result<Option<Match>, NoError> {
        Ok(self
            .regex
            .find_at(haystack, at)
            .map(|m| Match::new(m.start(), m.end())))
    }

    fn is_match(&self, haystack: &[u8]) -> Result<bool, NoError> {
        Ok(self.regex.is_match(haystack))
    }

    fn new_captures(&self) -> Result<NoCaptures, NoError> {
        Ok(NoCaptures::new())
    }

    fn line_terminator(&self) -> Option<LineTerminator> {
        self.terminator
    }
}
