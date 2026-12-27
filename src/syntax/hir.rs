use super::PatternFlags;
use super::parser::{Anchors, normalize_pcre, strip_control_verbs};
use regex_syntax::{ParserBuilder, hir::Hir};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    #[default]
    Rust,
    Pcre,
}

pub(crate) struct Source<'a> {
    pub expression: Cow<'a, str>,
    pub flags: PatternFlags,
}

impl<'a> Source<'a> {
    #[cfg(any(feature = "search", test))]
    pub fn new(expression: &'a str, dialect: Dialect, flags: PatternFlags) -> Self {
        match dialect {
            Dialect::Rust => Self {
                expression: Cow::Borrowed(expression),
                flags,
            },
            Dialect::Pcre => {
                let mut source = Self::pcre(expression, flags, Anchors::Search);
                if source.flags.contains(PatternFlags::UTF8) {
                    source.flags.insert(PatternFlags::UCP);
                }
                source
            }
        }
    }

    pub(super) fn pcre(expression: &'a str, flags: PatternFlags, anchors: Anchors) -> Self {
        let (pattern, flags) = strip_control_verbs(expression, flags);
        let utf8 = flags.intersects(PatternFlags::UTF8 | PatternFlags::UCP);
        Self {
            expression: Cow::Owned(normalize_pcre(pattern, anchors, utf8)),
            flags,
        }
    }

    pub fn parse(&self, parser: &ParserBuilder) -> Result<Hir, Box<regex_syntax::Error>> {
        parser
            .clone()
            .unicode(self.flags.contains(PatternFlags::UCP))
            .case_insensitive(self.flags.contains(PatternFlags::CASELESS))
            .dot_matches_new_line(self.flags.contains(PatternFlags::DOTALL))
            .multi_line(self.flags.contains(PatternFlags::MULTILINE))
            .build()
            .parse(&self.expression)
            .map_err(Box::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex_syntax::hir::HirKind;

    #[test]
    fn canonical_hir_keeps_lazy_quantifiers_and_named_groups() {
        for dialect in [Dialect::Rust, Dialect::Pcre] {
            let source = Source::new(r"(?P<name>a+?)", dialect, PatternFlags::UCP);
            let hir = source.parse(&ParserBuilder::new()).unwrap();
            let HirKind::Capture(group) = hir.kind() else {
                panic!("missing capture")
            };
            assert_eq!(group.name.as_deref(), Some("name"));
            let HirKind::Repetition(repeat) = group.sub.kind() else {
                panic!("missing repeat")
            };
            assert!(!repeat.greedy);
        }
    }

    #[test]
    fn only_pcre_sources_are_normalized() {
        let parser = ParserBuilder::new();
        let rust = Source::new(r"[a-z&&b-d]", Dialect::Rust, PatternFlags::UCP);
        assert_eq!(
            rust.parse(&parser).unwrap(),
            regex_syntax::parse("[b-d]").unwrap()
        );
        let pcre = Source::new(r"(*UTF8)(*UCP)\Q+?\E", Dialect::Pcre, PatternFlags::empty());
        assert!(pcre.flags.contains(PatternFlags::UTF8 | PatternFlags::UCP));
        assert_eq!(pcre.parse(&parser).unwrap(), Hir::literal(b"+?".as_slice()));
    }
}
