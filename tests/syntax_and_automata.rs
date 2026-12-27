mod support;

use dredge::{Block, Compiler, Database, Pattern, PatternFlags, PatternId, ScanControl};
use dredge::syntax::{LogicalOp, parse_logical_combination, parse_regex_pattern};

#[test]
fn logical_parser_and_control_verbs() {
    let ast = parse_logical_combination("101 & (102 | !103)").unwrap();
    assert!(matches!(ast, LogicalOp::And(_)));

    let parsed = parse_regex_pattern(
        PatternId(1),
        "(*UTF8)(*UCP)\\w+dredge",
        PatternFlags::empty(),
    )
    .unwrap();
    assert!(parsed.effective_flags.contains(PatternFlags::UTF8));
    assert!(parsed.effective_flags.contains(PatternFlags::UCP));
    assert!(!parsed.extracted.best_literals.is_empty());
}

#[test]
fn core_automata_anchors_boundaries_and_utf8() {
    let patterns = [
        Pattern::regex(1, "^start_[0-9]+", PatternFlags::MULTILINE),
        Pattern::regex(2, "end_token$", PatternFlags::MULTILINE),
        Pattern::regex(3, "\\bword_[a-f0-9]{4}\\b", PatternFlags::CASELESS),
        Pattern::regex(4, "你好[0-9]{2}", PatternFlags::UTF8),
        Pattern::regex(5, "a.{6,12}z", PatternFlags::DOTALL),
    ];
    let db = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db.alloc_scratch();
    let input =
        "first end_token\nstart_42 middle WORD_BEEF_no word_cafe! 你好88 a1234567z end_token";
    let mut actual = Vec::new();
    db.scan(input.as_bytes(), &mut scratch, |ev| {
        actual.push(ev);
        ScanControl::Continue
    })
    .unwrap();

    let mut expected = support::oracle_matches_block(&patterns, input.as_bytes());
    actual.sort_by_key(|e| (e.to, e.id.0, e.from));
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(actual, expected);
}

#[test]
fn differential_multi_regex_suite_against_oracle() {
    let pats = [
        Pattern::regex(
            1,
            "GET /(?:api|v1|admin)/[a-z0-9_/-]+",
            PatternFlags::CASELESS,
        ),
        Pattern::regex(2, "Host:\\s+[a-z0-9.-]+\\.internal", PatternFlags::CASELESS),
        Pattern::regex(
            3,
            "\\b[0-9]{1,3}(?:\\.[0-9]{1,3}){3}\\b",
            PatternFlags::empty(),
        ),
        Pattern::regex(4, "^POST /login", PatternFlags::MULTILINE),
        Pattern::regex(5, "HTTP/1\\.[01]$", PatternFlags::MULTILINE),
        Pattern::regex(
            6,
            "session=[a-f0-9]{8,16}",
            PatternFlags::CASELESS | PatternFlags::SINGLEMATCH,
        ),
        Pattern::regex(
            7,
            "select\\s+.{1,20}from\\s+users",
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ),
        Pattern::regex(8, "\\B_[a-z]{3}_\\B", PatternFlags::empty()),
        Pattern::regex(9, "\\AHEADER_[A-Z]+", PatternFlags::empty()),
        Pattern::regex(10, "TRAILER_OK\\z", PatternFlags::empty()),
        Pattern::regex(11, "(?:foo|bar|baz){2,4}_[0-9]{2}", PatternFlags::empty()),
        Pattern::regex(12, "[x-z]{3}[0-9]{2,5}[A-C]{2}", PatternFlags::empty()),
    ];

    let payload = b"HEADER_INIT 10.20.30.40 mid_abc_mid\n\
POST /login HTTP/1.1\n\
Host: gateway.dredge.internal\n\
Cookie: session=deadbeef1234; session=cafebabe9999\n\
GET /api/v2/items_list HTTP/1.0\n\
query=SELECT id, name\nFROM users WHERE tag=foobarbaz_77 and xyz1234AB TRAILER_OK";

    let db = Compiler::new().compile_block(&pats).unwrap();
    let bytes = db.to_bytes().to_vec();
    let restored = Database::<Block>::from_bytes(&bytes).unwrap();
    let mut scratch = restored.alloc_scratch();

    let mut actual = Vec::new();
    restored
        .scan(payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();

    let mut expected = support::oracle_matches_block(&pats, payload);
    actual.sort_by_key(|e| (e.to, e.id.0, e.from));
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(actual, expected);
}

#[test]
fn pcre_dialect_escapes_quantifiers_and_caseless_binary_literals() {
    let parsed_bin = parse_regex_pattern(
        PatternId(99),
        "0&\\xB2u\\x8Ef\\xCF",
        PatternFlags::CASELESS | PatternFlags::SINGLEMATCH,
    )
    .unwrap();
    assert_eq!(
        parsed_bin.extracted.exact_literals,
        Some(vec![b"0&\xB2u\x8Ef\xCF".to_vec()])
    );

    let pats = [
        Pattern::regex(
            1,
            "HostList=([^\\r\\n\\x3B]{,4}\\x3B)*[^\\r\\n\\x3B]{5}",
            PatternFlags::CASELESS,
        ),
        Pattern::regex(
            2,
            "\\<a\\s+[^\\>]*href\\s*=\\s*[^\\>]+\\>",
            PatternFlags::CASELESS,
        ),
        Pattern::regex(
            3,
            "^[a-zA-Z]+\\s+/setup/\\index\\.jsp",
            PatternFlags::empty(),
        ),
        Pattern::regex(
            4,
            "^/OvCgi/[^\\x2E]*?\\.exe[^\\h]{4}",
            PatternFlags::empty(),
        ),
        Pattern::regex(
            5,
            "\\Q+*?{,5}\\E\\h+\\H\\v[\\Q-^]\\E]",
            PatternFlags::empty(),
        ),
        Pattern::regex(
            6,
            "0&\\xB2U\\x8EF\\xCF",
            PatternFlags::CASELESS | PatternFlags::SINGLEMATCH,
        ),
    ];

    let db = Compiler::new().compile_block(&pats).unwrap();
    let mut scratch = db.alloc_scratch();

    let mut hits1 = Vec::new();
    db.scan(
        b"GET /setup/index.jsp HostList=X{,4};abcde <a href=foo>",
        &mut scratch,
        |ev| {
            hits1.push(ev.id.0);
            ScanControl::Continue
        },
    )
    .unwrap();
    assert!(hits1.contains(&1));
    assert!(hits1.contains(&2));
    assert!(hits1.contains(&3));

    let mut hits2 = Vec::new();
    db.scan(
        b"/OvCgi/run.exeABCD +*?{,5}\t\xA0X\x85- xx0&\xB2u\x8Ef\xCFyy",
        &mut scratch,
        |ev| {
            hits2.push(ev.id.0);
            ScanControl::Continue
        },
    )
    .unwrap();
    assert!(hits2.contains(&4));
    assert!(hits2.contains(&5));
    assert!(hits2.contains(&6));
}
