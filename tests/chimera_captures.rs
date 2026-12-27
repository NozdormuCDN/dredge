use dredge::{PatternFlags, PatternId, ScanControl, ScanStatus};
use dredge::chimera::{CaptureMode, CaptureSpan, ChimeraCompiler, ChimeraPattern};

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
