use dredge::chimera::{CaptureMode, CaptureSpan, ChimeraCompiler, ChimeraPattern};
use dredge::{PatternFlags, PatternId, ScanControl, ScanStatus};

const CORPUS: &[u8] = include_bytes!("fixtures/mode_parity.txt");

#[test]
fn per_rule_leftmost_matches_merge_in_event_order() {
    let patterns = [
        ChimeraPattern::new(81, r"(ab|a)", PatternFlags::empty()),
        ChimeraPattern::new(14, r"(b+?)", PatternFlags::empty()),
        ChimeraPattern::new(32, r"(a)(b)?", PatternFlags::empty()),
        ChimeraPattern::new(91, r"(a|ab)", PatternFlags::SINGLEMATCH),
    ];
    let input = b"abbb aba";
    let mut expected = Vec::new();
    for (order, rule) in patterns.iter().enumerate() {
        let regex = regex_automata::meta::Regex::new(rule.expression).unwrap();
        for caps in regex.captures_iter(input) {
            let m = caps.get_match().unwrap();
            let spans = caps
                .iter()
                .map(|group| {
                    group.map(|s| CaptureSpan {
                        start: s.start as u64,
                        end: s.end as u64,
                    })
                })
                .collect::<Vec<_>>();
            expected.push((m.end() as u64, m.start() as u64, order, rule.id, spans));
            if rule.flags.contains(PatternFlags::SINGLEMATCH) {
                break;
            }
        }
    }
    expected.sort_by_key(|&(end, start, order, ..)| (end, start, order));
    for mode in [CaptureMode::Groups, CaptureMode::NoGroups] {
        let db = ChimeraCompiler::new(mode).compile(&patterns).unwrap();
        let mut scratch = db.alloc_scratch();
        for stop in 0..=expected.len() {
            let mut seen = 0;
            let status = db
                .scan(input, &mut scratch, |ev| {
                    let (end, start, _, id, spans) = &expected[seen];
                    assert_eq!((ev.id, ev.from, ev.to), (*id, *start, *end));
                    let want = if mode == CaptureMode::Groups {
                        spans.as_slice()
                    } else {
                        &[]
                    };
                    assert_eq!(ev.captures, want);
                    seen += 1;
                    if seen == stop {
                        ScanControl::Terminate
                    } else {
                        ScanControl::Continue
                    }
                })
                .unwrap();
            if stop == 0 {
                assert_eq!((seen, status), (expected.len(), ScanStatus::Completed));
            } else {
                assert_eq!((seen, status), (stop, ScanStatus::Terminated));
            }
        }
    }
}

#[test]
fn repeated_fields_empty_and_absent_groups_and_termination() {
    let pattern = ChimeraPattern::new(
        71,
        r"item=([a-zA-Z]+);qty=([0-9]{2});note=([a-z]*);tag=([a-z]+)?;",
        PatternFlags::empty(),
    );
    // Group zero, fruit, quantity, note (possibly empty), tag (possibly absent).
    let span = |start, end| Some(CaptureSpan { start, end });
    let expected = [
        [
            span(0, 36),
            span(5, 9),
            span(14, 16),
            span(22, 26),
            span(31, 35),
        ],
        [
            span(37, 69),
            span(42, 46),
            span(51, 53),
            span(59, 59),
            span(64, 68),
        ],
        [span(70, 98), span(75, 79), span(84, 86), span(92, 92), None],
        [
            span(99, 135),
            span(104, 108),
            span(113, 115),
            span(121, 125),
            span(130, 134),
        ],
    ];
    for mode in [CaptureMode::Groups, CaptureMode::NoGroups] {
        let db = ChimeraCompiler::new(mode).compile(&[pattern]).unwrap();
        let mut scratch = db.alloc_scratch();
        for stop in 0..=expected.len() {
            let mut seen = 0;
            let status = db
                .scan(CORPUS, &mut scratch, |ev| {
                    let groups = &expected[seen];
                    assert_eq!(ev.id, PatternId(71));
                    assert_eq!(span(ev.from, ev.to), groups[0]);
                    match mode {
                        CaptureMode::Groups => assert_eq!(ev.captures, groups),
                        CaptureMode::NoGroups => assert!(ev.captures.is_empty()),
                    }
                    seen += 1;
                    if seen == stop {
                        ScanControl::Terminate
                    } else {
                        ScanControl::Continue
                    }
                })
                .unwrap();
            if stop == 0 {
                assert_eq!((status, seen), (ScanStatus::Completed, expected.len()));
            } else {
                assert_eq!((status, seen), (ScanStatus::Terminated, stop));
            }
        }
    }
}
