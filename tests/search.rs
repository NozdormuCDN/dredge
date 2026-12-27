use dredge::{CompileError, Dialect, PatternId, Regex, RegexBuilder, RegexSet};
use regex_automata::{meta, util::syntax::Config};

#[test]
fn byte_search_matches_meta_including_empty_and_overlapping_choices() {
    for (pattern, haystack) in [
        (r"a+", b"aaa".as_slice()),
        (r"a+?", b"aaa"),
        (r"a|ab", b"aba"),
        (r"ab|a", b"ab"),
        (r"abc|b", b"abc"),
        (r"aba", b"ababa"),
        (r"\b中文\b", "中文".as_bytes()),
        (r"\bfoo\b", "中foo文".as_bytes()),
        (r"\b{start-half}foo\b{end-half}", b" foo!"),
        (r"[a-z&&b-d]", b"abde"),
        (r"(?<x>a*)(b)?", b"baa"),
        (r"(?-u:\xff+)", b"a\xff\xff"),
        (r"(?:)", "文".as_bytes()),
        (r"(?m)^$", b"\nx\n"),
        (r"(?<x>foo)", b"\xfffoo"),
        (r"(?s:.)", b""),
    ] {
        let reference = meta::Regex::builder()
            .syntax(Config::new().utf8(false))
            .configure(meta::Regex::config().utf8_empty(false))
            .build(pattern)
            .unwrap();
        let re = Regex::new(pattern).unwrap();
        assert_eq!(re.is_match(haystack), reference.is_match(haystack));
        assert_eq!(re.find(haystack), reference.find(haystack));
        assert!(
            re.find_iter(haystack).eq(reference.find_iter(haystack)),
            "{pattern}"
        );
        let groups = |caps: dredge::Captures| caps.iter().collect::<Vec<_>>();
        assert!(
            re.captures_iter(haystack)
                .map(groups)
                .eq(reference.captures_iter(haystack).map(groups)),
            "{pattern}"
        );
    }
}

#[test]
fn offsets_keep_context_and_named_groups() {
    let re = Regex::new(r"\Afoo|\b(?<name>foo)(?P<optional>!)?").unwrap();
    let text = b"xfoo foo foo!";
    assert_eq!(
        re.capture_names().collect::<Vec<_>>(),
        [None, Some("name"), Some("optional")]
    );
    assert_eq!(re.find_at(text, 1).unwrap().range(), 5..8);
    let caps = re.captures(text).unwrap();
    assert_eq!(caps.get_group_by_name("name").unwrap().range(), 5..8);
    assert!(caps.get_group(2).is_none());
    assert_eq!(
        re.captures_at(text, 8)
            .unwrap()
            .get_group(2)
            .unwrap()
            .range(),
        12..13
    );
    assert!(re.find_at(text, usize::MAX).is_none());
    assert!(re.captures_at(text, usize::MAX).is_none());
    assert_eq!(
        Regex::new("$")
            .unwrap()
            .find_at(text, text.len())
            .unwrap()
            .start(),
        text.len()
    );
}

#[test]
fn dialects_options_and_preparsed_hir() {
    assert!(Regex::new(r"\Q.x\E").is_err());
    let mut builder = RegexBuilder::new();
    let re = builder
        .dialect(Dialect::Pcre)
        .case_insensitive(true)
        .build(r"\Q.x\E")
        .unwrap();
    assert!(re.is_match(b".X"));
    assert!(!re.is_match(b"aX"));
    let hir = regex_syntax::parse("(a+?)").unwrap();
    assert_eq!(
        builder
            .build_from_hir(&hir)
            .unwrap()
            .find_iter(b"aaa")
            .count(),
        3
    );
    assert!(
        RegexBuilder::new()
            .unicode(false)
            .dot_matches_new_line(true)
            .build("..")
            .unwrap()
            .is_match(b"\xff\n")
    );
    assert!(
        RegexBuilder::new()
            .multi_line(true)
            .crlf(true)
            .build("^a$")
            .unwrap()
            .is_match(b"x\r\na\r\n")
    );
    let nul = RegexBuilder::new()
        .multi_line(true)
        .line_terminator(0)
        .build("^a.$")
        .unwrap();
    assert!(nul.is_match(b"foo\0ab\0bar"));
    assert!(!nul.is_match(b"foo\0a\0\0bar"));
    assert!(matches!(Regex::new("("), Err(CompileError::Syntax { .. })));
    assert!(matches!(
        RegexBuilder::new().size_limit(64).build(r"\w{100}"),
        Err(CompileError::ResourceLimit { .. })
    ));
}

#[test]
fn pcre_normalization_obeys_search_anchors_and_preserves_escape_boundaries() {
    let mut builder = RegexBuilder::new();
    builder.dialect(Dialect::Pcre);
    let re = builder.build(r"foo$").unwrap();
    assert!(re.is_match(b"foo"));
    assert!(!re.is_match(b"foo\nbar"));
    assert!(builder.build(r"(?m:foo$)").unwrap().is_match(b"foo\nbar"));
    assert!(builder.build(r"\p{Greek}+").unwrap().is_match("αβ"));
    assert!(builder.build(r"\cA").unwrap().is_match(b"\x01"));
    let utf8 = builder.unicode(false).build(r"(*UTF8)(.)").unwrap();
    assert_eq!(utf8.find("文").unwrap().range(), 0..3);
    for pattern in [r"\c文", r"[\c文]", r"\K", r"\R", r"\Z"] {
        assert!(builder.build(pattern).is_err(), "{pattern}");
    }
}

#[test]
fn reusable_slots_clear_on_miss_and_utf8_boundaries_are_explicit() {
    let re = RegexBuilder::new()
        .utf8(true)
        .build(r"(?P<word>\w+)")
        .unwrap();
    let mut slots = re.create_captures();
    assert!(re.captures_read(&mut slots, "中文"));
    assert_eq!(slots.get_group_by_name("word").unwrap().range(), 0..6);
    assert!(!re.captures_read(&mut slots, b"!"));
    assert!(slots.get_match().is_none());
    assert_eq!(
        RegexBuilder::new()
            .utf8(true)
            .build("")
            .unwrap()
            .find_iter("文")
            .count(),
        2
    );
    assert_eq!(Regex::new("").unwrap().find_iter("文").count(), 4);
    assert!(RegexBuilder::new().utf8(true).build(r"(?-u:\xff)").is_err());
}

#[test]
fn set_storage_reuses_slots_across_misses_and_different_rule_counts() {
    let small = RegexSet::new(["x"]).unwrap();
    let large = RegexBuilder::new()
        .build_set_with_ids([
            (PatternId(31), "abc"),
            (PatternId(10), "abcd"),
            (PatternId(14), "bc"),
        ])
        .unwrap();
    let mut slots = small.create_matches();
    assert_eq!(small.matches_read(&mut slots, b"x"), [PatternId(0)]);
    let expected = large.matches(b"abcd");
    let ptr = large.matches_read(&mut slots, b"abcd").as_ptr();
    assert!(large.matches_read(&mut slots, b"miss").is_empty());
    assert_eq!(small.matches_read(&mut slots, b"x"), [PatternId(0)]);
    let hits = large.matches_read(&mut slots, b"abcd");
    assert_eq!(hits, expected);
    assert_eq!(hits.as_ptr(), ptr);
}

#[test]
fn all_matching_patterns_preserve_external_ids_and_order() {
    let empty = RegexSet::new([] as [&str; 0]).unwrap();
    assert!(!empty.is_match(b""));
    assert!(empty.matches(b"foo").is_empty());
    let set = RegexSet::new(["foo", "foobar", "bar", "foo", "qux"]).unwrap();
    assert_eq!(
        set.matches(b"foobar foo"),
        [PatternId(0), PatternId(1), PatternId(2), PatternId(3)]
    );
    assert!(!set.is_match(b"quux"));
    assert!(matches!(
        RegexBuilder::new()
            .size_limit(64)
            .build_set_with_ids([(PatternId(91), "x"), (PatternId(17), r"\w{100}")]),
        Err(CompileError::SetBuild { .. })
    ));
    let set = RegexBuilder::new()
        .case_insensitive(true)
        .build_set_with_ids([
            (PatternId(99), "a"),
            (PatternId(7), "ab"),
            (PatternId(42), "$"),
        ])
        .unwrap();
    assert_eq!(
        set.matches(b"AB"),
        [PatternId(99), PatternId(7), PatternId(42)]
    );
    assert_eq!(set.matches(b""), [PatternId(42)]);
    assert!(matches!(
        RegexBuilder::new().build_set_with_ids([(PatternId(77), "[")]),
        Err(CompileError::Syntax {
            id: PatternId(77),
            ..
        })
    ));
    assert!(
        RegexBuilder::new()
            .build_set_with_ids([(PatternId(1), "a"), (PatternId(1), "b")])
            .is_err()
    );
}
