use dredge::chimera::{CaptureMode, CaptureSpan, ChimeraCompiler, ChimeraError, ChimeraPattern};
use dredge::{PatternFlags, PatternId, ScanControl, ScanStatus};

#[test]
fn chimera_captures_backreferences_and_lookarounds() {
    let patterns = [
        ChimeraPattern::new(
            1,
            "([a-z0-9._+-]+)@([a-z0-9.-]+\\.[a-z]{2,6})",
            PatternFlags::CASELESS,
        ),
        ChimeraPattern::new(2, "<([a-zA-Z0-9_]+)>([^<]*)</\\1>", PatternFlags::empty()),
        ChimeraPattern::new(3, "(?<=token=)[a-f0-9]{8}(?=;)", PatternFlags::CASELESS),
        ChimeraPattern::new(4, "once_[0-9]+", PatternFlags::SINGLEMATCH),
    ];

    let db = ChimeraCompiler::new(CaptureMode::Groups)
        .compile(&patterns)
        .unwrap();
    let mut scratch = db.alloc_scratch();

    let payload = b"mail Ops@Dredge.io; <div1>hello</div2> <tag9>inner_val</tag9> token=DEADBEEF; once_1 once_2";
    let mut records: Vec<(PatternId, u64, u64, Vec<Option<CaptureSpan>>)> = Vec::new();

    let status = db
        .scan(payload, &mut scratch, |ev| {
            records.push((ev.id, ev.from, ev.to, ev.captures.to_vec()));
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(status, ScanStatus::Completed);

    let email_hit = records
        .iter()
        .find(|r| r.0 == PatternId(1))
        .expect("email match");
    assert_eq!(
        &payload[email_hit.1 as usize..email_hit.2 as usize],
        b"Ops@Dredge.io"
    );
    let cap1 = email_hit.3[1].unwrap();
    let cap2 = email_hit.3[2].unwrap();
    assert_eq!(&payload[cap1.start as usize..cap1.end as usize], b"Ops");
    assert_eq!(
        &payload[cap2.start as usize..cap2.end as usize],
        b"Dredge.io"
    );

    let xml_hit = records
        .iter()
        .find(|r| r.0 == PatternId(2))
        .expect("backref tag match");
    assert_eq!(
        &payload[xml_hit.1 as usize..xml_hit.2 as usize],
        b"<tag9>inner_val</tag9>"
    );
    let tag_cap = xml_hit.3[1].unwrap();
    let val_cap = xml_hit.3[2].unwrap();
    assert_eq!(
        &payload[tag_cap.start as usize..tag_cap.end as usize],
        b"tag9"
    );
    assert_eq!(
        &payload[val_cap.start as usize..val_cap.end as usize],
        b"inner_val"
    );

    let tok_hit = records
        .iter()
        .find(|r| r.0 == PatternId(3))
        .expect("lookaround token match");
    assert_eq!(
        &payload[tok_hit.1 as usize..tok_hit.2 as usize],
        b"DEADBEEF"
    );

    let once_count = records.iter().filter(|r| r.0 == PatternId(4)).count();
    assert_eq!(once_count, 1);
}

#[test]
fn mixed_engines_report_byte_offsets_across_invalid_utf8() {
    let patterns = [
        ChimeraPattern::new(18, r"(?<word>foo)", PatternFlags::empty()),
        ChimeraPattern::new(6, r"(.)\1", PatternFlags::SINGLEMATCH),
        ChimeraPattern::new(42, r"(?<=\xff)(foo)", PatternFlags::empty()),
        ChimeraPattern::new(9, r"(文)\1", PatternFlags::UTF8),
        ChimeraPattern::new(2, r"(*UCP)\b(文+)\b", PatternFlags::empty()),
    ];
    let input = [b"\xff\xfffoo ".as_slice(), "文文".as_bytes(), b"\xfe"].concat();
    let expected = [
        (6, 0, 2, 1),
        (18, 2, 5, 5),
        (42, 2, 5, 5),
        (9, 6, 12, 9),
        (2, 6, 12, 12),
    ];
    for mode in [CaptureMode::Groups, CaptureMode::NoGroups] {
        let db = ChimeraCompiler::new(mode).compile(&patterns).unwrap();
        let mut scratch = db.alloc_scratch();
        for stop in 1..=expected.len() + 1 {
            let mut seen = 0;
            let status = db
                .scan(&input, &mut scratch, |ev| {
                    let (id, start, end, group_end) = expected[seen];
                    assert_eq!((ev.id.0, ev.from, ev.to), (id, start, end));
                    if mode == CaptureMode::Groups {
                        assert_eq!(
                            ev.captures,
                            [
                                Some(CaptureSpan { start, end }),
                                Some(CaptureSpan {
                                    start,
                                    end: group_end
                                })
                            ]
                        );
                    } else {
                        assert!(ev.captures.is_empty());
                    }
                    seen += 1;
                    if seen == stop {
                        ScanControl::Terminate
                    } else {
                        ScanControl::Continue
                    }
                })
                .unwrap();
            assert_eq!(status == ScanStatus::Terminated, stop <= expected.len());
            assert_eq!(seen, stop.min(expected.len()));
            db.scan(b"", &mut scratch, |_| panic!("stale match"))
                .unwrap();
        }
    }
}

#[test]
fn alternations_and_optional_prefixes_keep_every_candidate() {
    let patterns = [
        ChimeraPattern::new(17, r"(?=longword(x)|bar)bar", PatternFlags::empty()),
        ChimeraPattern::new(31, r"(?:longword)?bar", PatternFlags::empty()),
        ChimeraPattern::new(90, r"foo|BAR", PatternFlags::CASELESS),
        ChimeraPattern::new(5, r"foo|", PatternFlags::empty()),
    ];
    let db = ChimeraCompiler::new(CaptureMode::NoGroups)
        .compile(&patterns)
        .unwrap();
    let mut hits = Vec::new();
    db.scan(b"bar", &mut db.alloc_scratch(), |ev| {
        hits.push((ev.id.0, ev.from, ev.to));
        ScanControl::Continue
    })
    .unwrap();
    assert_eq!(
        hits,
        [
            (5, 0, 0),
            (5, 1, 1),
            (5, 2, 2),
            (17, 0, 3),
            (31, 0, 3),
            (90, 0, 3),
            (5, 3, 3)
        ]
    );
}

#[test]
fn empty_matches_after_nonempty_matches_are_suppressed() {
    for expr in [r"a*", r"(?=a|b|$)a*"] {
        let db = ChimeraCompiler::new(CaptureMode::Groups)
            .compile(&[ChimeraPattern::new(5, expr, PatternFlags::empty())])
            .unwrap();
        let mut hits = Vec::new();
        db.scan(b"baa", &mut db.alloc_scratch(), |ev| {
            hits.push((ev.from, ev.to));
            ScanControl::Continue
        })
        .unwrap();
        assert_eq!(hits, [(0, 0), (1, 3)], "{expr}");
    }
}

#[test]
fn termination_skips_later_backtracking_and_scratch_recovers_from_errors() {
    for mode in [CaptureMode::Groups, CaptureMode::NoGroups] {
        let db = ChimeraCompiler::new(mode)
            .with_backtrack_limit(1)
            .compile(&[ChimeraPattern::new(
                8,
                r"ok|(x+x+)+(?>y)",
                PatternFlags::empty(),
            )])
            .unwrap();
        let mut scratch = db.alloc_scratch();
        let data = b"okxxxxxxxxxxy";
        assert_eq!(
            db.scan(data, &mut scratch, |_| ScanControl::Terminate)
                .unwrap(),
            ScanStatus::Terminated
        );
        assert!(matches!(
            db.scan(data, &mut scratch, |_| ScanControl::Continue),
            Err(ChimeraError::MatchLimitExceeded { id: PatternId(8) })
        ));
        assert_eq!(
            db.scan(b"ok", &mut scratch, |_| ScanControl::Terminate)
                .unwrap(),
            ScanStatus::Terminated
        );
    }
}

#[test]
fn extension_escapes_and_unicode_properties_survive_normalization() {
    let db = ChimeraCompiler::new(CaptureMode::Groups)
        .compile(&[
            ChimeraPattern::new(1, r"key=\K(\w+)(?=;)", PatternFlags::empty()),
            ChimeraPattern::new(2, r"\p{Greek}+", PatternFlags::UCP),
        ])
        .unwrap();
    let mut hits = Vec::new();
    db.scan("key=abc;αβ".as_bytes(), &mut db.alloc_scratch(), |ev| {
        hits.push((ev.id.0, ev.from, ev.to));
        ScanControl::Continue
    })
    .unwrap();
    assert_eq!(hits, [(1, 4, 7), (2, 8, 12)]);
}

#[test]
fn end_before_final_newline_is_distinct_from_multiline() {
    let db = ChimeraCompiler::new(CaptureMode::NoGroups)
        .compile(&[
            ChimeraPattern::new(4, r"foo\Z", PatternFlags::empty()),
            ChimeraPattern::new(8, r"foo$", PatternFlags::MULTILINE),
        ])
        .unwrap();
    let mut hits = Vec::new();
    db.scan(b"foo\nfoo\n", &mut db.alloc_scratch(), |ev| {
        hits.push((ev.id.0, ev.to));
        ScanControl::Continue
    })
    .unwrap();
    assert_eq!(hits, [(8, 3), (4, 7), (8, 7)]);
}

#[test]
fn sparse_candidates_keep_declaration_order_and_reset_after_termination() {
    let expressions: Vec<_> = (0..260).map(|i| format!("field{i:03}=(foo)")).collect();
    let mut patterns: Vec<_> = expressions
        .iter()
        .enumerate()
        .map(|(i, expr)| ChimeraPattern::new(i as u32, expr, PatternFlags::empty()))
        .collect();
    patterns[63] = ChimeraPattern::new(490, "(field259=foo|field123=foo)", PatternFlags::empty());
    patterns[128] = ChimeraPattern::new(320, "(?=field259)field259=foo", PatternFlags::empty());
    let db = ChimeraCompiler::new(CaptureMode::Groups)
        .compile(&patterns)
        .unwrap();
    let mut scratch = db.alloc_scratch();
    let status = db
        .scan(b"field259=foo", &mut scratch, |event| {
            assert_eq!(event.id, PatternId(490));
            ScanControl::Terminate
        })
        .unwrap();
    assert_eq!(status, ScanStatus::Terminated);
    db.scan(b"miss", &mut scratch, |_| panic!("stale event"))
        .unwrap();
    let mut hits = Vec::new();
    db.scan(
        b"field259=foo field123=foo field259=foo",
        &mut scratch,
        |event| {
            hits.push(event.id.0);
            ScanControl::Continue
        },
    )
    .unwrap();
    assert_eq!(hits, [490, 320, 259, 490, 123, 490, 320, 259]);
}

#[test]
fn scratch_belongs_to_its_database() {
    let compiler = ChimeraCompiler::new(CaptureMode::Groups);
    let pattern = ChimeraPattern::new(19, r"(ok)", PatternFlags::empty());
    let db = compiler.compile(&[pattern]).unwrap();
    let mut scratch = compiler.compile(&[pattern]).unwrap().alloc_scratch();
    assert!(
        db.scan(b"ok", &mut scratch, |_| ScanControl::Continue)
            .is_err()
    );
}
