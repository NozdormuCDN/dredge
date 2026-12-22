mod support;

use dredge::{
    Arch, Block, Compiler, Database, ExprExt, MatchEvent, Pattern, PatternFlags, PatternId,
    Platform, ScanControl, ScanStatus, Scratch, SimdLevel, host_platform,
};

#[test]
fn single_and_short_literals_with_serialization_and_terminate() {
    let patterns = [
        Pattern::literal(1, b"dredge", PatternFlags::CASELESS),
        Pattern::literal(2, b"rust", PatternFlags::SINGLEMATCH),
    ];
    let db = Compiler::new().compile_block(&patterns).unwrap();
    let raw_bytes = db.to_bytes().to_vec();
    let restored = Database::<Block>::from_bytes(&raw_bytes).unwrap();
    let mut scratch = restored.alloc_scratch();

    let payload = b"Hello DREDGE in rust, again rust and Dredge!";
    let mut events = Vec::new();
    let status = restored
        .scan(payload, &mut scratch, |ev| {
            events.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(status, ScanStatus::Completed);
    assert_eq!(
        events,
        vec![
            MatchEvent {
                id: PatternId(1),
                from: 0,
                to: 12
            },
            MatchEvent {
                id: PatternId(2),
                from: 0,
                to: 20
            },
            MatchEvent {
                id: PatternId(1),
                from: 0,
                to: 43
            },
        ]
    );

    let mut first_only = Vec::new();
    let term_status = restored
        .scan(payload, &mut scratch, |ev| {
            first_only.push(ev);
            ScanControl::Terminate
        })
        .unwrap();
    assert_eq!(term_status, ScanStatus::Terminated);
    assert_eq!(first_only.len(), 1);
}

#[test]
fn literal_som_and_offset_constraints() {
    let patterns = [
        Pattern::literal(10, b"alpha", PatternFlags::SOM_LEFTMOST),
        Pattern::literal(20, b"beta", PatternFlags::empty()).with_ext(ExprExt {
            min_offset: Some(12),
            max_offset: Some(25),
            min_length: None,
            edit_distance: None,
            hamming_distance: None,
            min_entropy_q8: None,
            max_entropy_q8: None,
        }),
    ];
    let db = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db.alloc_scratch();
    let payload = b"beta..alpha..beta........beta";
    let mut hits = Vec::new();
    db.scan(payload, &mut scratch, |ev| {
        hits.push(ev);
        ScanControl::Continue
    })
    .unwrap();

    assert_eq!(
        hits,
        vec![
            MatchEvent {
                id: PatternId(10),
                from: 6,
                to: 11
            },
            MatchEvent {
                id: PatternId(20),
                from: 0,
                to: 17
            },
        ]
    );
}

#[test]
fn differential_literal_scales_against_oracle() {
    let mut payload = Vec::with_capacity(8192);
    for i in 0..400u32 {
        payload.extend_from_slice(
            format!("pkt-{i:04}-User-Agent: Mozilla/5.0 X-Token-{}-END ", i % 37).as_bytes(),
        );
    }
    payload.extend_from_slice(&vec![b'A'; 512]);
    payload.extend_from_slice(b"tail-sentinel-999");

    for count in [1usize, 14, 52, 160, 600, 3200] {
        let mut owned_lits: Vec<(u32, Vec<u8>, PatternFlags)> = Vec::with_capacity(count);
        for i in 0..count {
            let id = (i as u32) + 1;
            let lit = match i % 6 {
                0 => format!("X-Token-{}", i % 37).into_bytes(),
                1 => format!("pkt-{:04}", (i * 7) % 400).into_bytes(),
                2 => b"user-agent".to_vec(),
                3 => b"tail-sentinel-999".to_vec(),
                4 => vec![b'0', 0x83u8.wrapping_add((i % 17) as u8)],
                _ => format!("nonmatch-pattern-{i:05}-long-payload").into_bytes(),
            };
            let flags = match i % 4 {
                0 => PatternFlags::CASELESS,
                1 => PatternFlags::SINGLEMATCH,
                2 => PatternFlags::SOM_LEFTMOST | PatternFlags::CASELESS,
                _ => PatternFlags::empty(),
            };
            owned_lits.push((id, lit, flags));
        }

        let dredge_pats: Vec<Pattern<'_>> = owned_lits
            .iter()
            .map(|(id, lit, f)| Pattern::literal(*id, lit.as_slice(), *f))
            .collect();

        let mut expected = support::oracle_matches_lit_block(&dredge_pats, &payload);
        expected.sort_by_key(|e| (e.to, e.id.0, e.from));

        let host = host_platform();
        let levels: &[SimdLevel] = if host.arch == Arch::X86_64 {
            &[
                SimdLevel::Scalar,
                SimdLevel::Sse42,
                SimdLevel::Avx2,
                SimdLevel::Avx512Bw,
                SimdLevel::Avx512Vbmi,
            ]
        } else {
            &[SimdLevel::Scalar, host.simd_level]
        };

        for &lvl in levels {
            if lvl > host.simd_level {
                continue;
            }
            let db = Compiler::new()
                .with_platform(Platform {
                    arch: host.arch,
                    simd_level: lvl,
                })
                .compile_block(&dredge_pats)
                .unwrap();
            let mut scratch = Scratch::new();
            scratch.grow_for(&db);
            let mut actual = Vec::new();
            db.scan(&payload, &mut scratch, |ev| {
                actual.push(ev);
                ScanControl::Continue
            })
            .unwrap();
            actual.sort_by_key(|e| (e.to, e.id.0, e.from));
            assert_eq!(
                actual, expected,
                "mismatch at literal scale count={count} level={lvl:?}"
            );
        }
    }
}

#[test]
fn fdr_stride_2_and_stride_4_and_teddy_fat512_engine_selection() {
    use dredge::common::{BytecodeBuilder, ModeTag, ReportId};
    use dredge::lit::{HwlmEngineKind, LiteralDef, compile_hwlm};

    if host_platform().simd_level >= SimdLevel::Avx512Bw {
        let mut builder = BytecodeBuilder::new(ModeTag::Block, host_platform());
        let lits: Vec<LiteralDef> = (0..160u32)
            .map(|i| LiteralDef {
                bytes: format!("hdr_tok_{i:04}").into_bytes(),
                caseless: true,
                groups: 1,
                report_id: ReportId(i),
                ekey: u32::MAX,
                bucket: 0,
            })
            .collect();
        let off = compile_hwlm(&mut builder, lits, host_platform());
        let hdr = builder.peek_pod(off);
        assert_eq!(hdr.kind, HwlmEngineKind::TeddyFat512 as u8);
    }

    for min_len_prefix in ["ab_", "abcdef_"] {
        let owned: Vec<String> = (0..400u32)
            .map(|i| format!("{min_len_prefix}{i:03}"))
            .collect();
        let pats: Vec<Pattern<'_>> = owned
            .iter()
            .enumerate()
            .map(|(i, s)| Pattern::literal((i as u32) + 1, s.as_bytes(), PatternFlags::CASELESS))
            .collect();
        let payload = b"noise AB_007 middle ABCDEF_399 tail ab_123 end ABCDEF_000!";
        let mut expected = support::oracle_matches_lit_block(&pats, payload);
        expected.sort_by_key(|e| (e.to, e.id.0, e.from));

        let db = Compiler::new().compile_block(&pats).unwrap();
        let mut scratch = db.alloc_scratch();
        let mut actual = Vec::new();
        db.scan(payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();
        actual.sort_by_key(|e| (e.to, e.id.0, e.from));
        assert_eq!(actual, expected);
    }
}

#[test]
fn sep_single_byte_singlematch_and_13bit_fdr_table_budget() {
    use dredge::api::{PureLiteralHeader, ROOT_KIND_PURE_LITERAL};
    use dredge::common::Offset;
    use dredge::lit::fdr::FdrHeader;

    let mut owned: Vec<(u32, String, PatternFlags)> = Vec::with_capacity(3116);
    owned.push((1, "j".to_string(), PatternFlags::SINGLEMATCH));
    owned.push((2, "&".to_string(), PatternFlags::SINGLEMATCH));
    owned.push((
        3,
        "q".to_string(),
        PatternFlags::SINGLEMATCH | PatternFlags::CASELESS,
    ));
    owned.push((4, "MZ".to_string(), PatternFlags::SINGLEMATCH));
    owned.push((5, "2=".to_string(), PatternFlags::SINGLEMATCH));
    for i in 6..=3116u32 {
        let s = if i % 25 == 0 {
            "shared_duplicate_trigger_literal".to_string()
        } else if i % 7 == 0 {
            format!("long_http_header_signature_{i:04}_end")
        } else {
            format!("sig_{i:04}")
        };
        let flags = if i % 3 == 0 {
            PatternFlags::SINGLEMATCH | PatternFlags::CASELESS
        } else {
            PatternFlags::SINGLEMATCH
        };
        owned.push((i, s, flags));
    }

    let pats: Vec<Pattern<'_>> = owned
        .iter()
        .map(|(id, s, f)| Pattern::regex(*id, s.as_str(), *f))
        .collect();

    let db = Compiler::new().compile_block(&pats).unwrap();
    let raw_db = db.to_bytes();
    let slab = dredge::common::AlignedSlab::from_serialized(
        raw_db,
        dredge::common::ModeTag::Block,
        host_platform(),
    )
    .unwrap();
    let root = slab
        .get_pod(Offset::<dredge::api::EngineRootHeader>::from_raw(
            slab.header().unwrap().root_offset,
        ))
        .unwrap();
    assert_eq!(root.engine_kind, ROOT_KIND_PURE_LITERAL);
    let pure_hdr = slab
        .get_pod(Offset::<PureLiteralHeader>::from_raw(root.engine_offset))
        .unwrap();
    assert!(!pure_hdr.sep.is_null());
    let hwlm = slab.get_pod(pure_hdr.hwlm).unwrap();
    let fdr = slab
        .get_pod(Offset::<FdrHeader>::from_raw(hwlm.engine_offset))
        .unwrap();
    let table_slice = slab.get_slice(fdr.table).unwrap();
    assert!(table_slice.len() == 4096 || table_slice.len() == 8192);

    let mut payload =
        b"xxMZ..&..j..Q..shared_duplicate_trigger_literal..long_http_header_signature_0007_end.."
            .to_vec();
    payload.extend(std::iter::repeat_n(b'j', 4096));
    payload.extend(std::iter::repeat_n(b'&', 4096));
    payload.extend_from_slice(b"sig_3116");

    let lit_oracle_pats: Vec<Pattern<'_>> = owned
        .iter()
        .map(|(id, s, f)| Pattern::literal(*id, s.as_bytes(), *f))
        .collect();
    let mut expected = support::oracle_matches_lit_block(&lit_oracle_pats, &payload);
    expected.sort_by_key(|e| (e.to, e.id.0));

    let mut scratch = db.alloc_scratch();
    let mut actual = Vec::new();
    let status = db
        .scan(&payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(status, ScanStatus::Completed);
    actual.sort_by_key(|e| (e.to, e.id.0));
    assert_eq!(actual, expected);

    let mut first_two = Vec::new();
    let term_status = db
        .scan(&payload, &mut scratch, |ev| {
            first_two.push(ev);
            if first_two.len() == 2 {
                ScanControl::Terminate
            } else {
                ScanControl::Continue
            }
        })
        .unwrap();
    assert_eq!(term_status, ScanStatus::Terminated);
    assert_eq!(first_two.len(), 2);
    assert!(first_two[0].to <= first_two[1].to);
    assert!(first_two[1].to <= 10);
}

#[test]
fn fdr_zones_boundaries_history_and_dynamic_groups() {
    use dredge::common::{BytecodeBuilder, ModeTag, ReportId};
    use dredge::lit::{LiteralDef, compile_hwlm, exec_hwlm_ex};

    let mut builder = BytecodeBuilder::new(ModeTag::Streaming, host_platform());
    let mut lits = Vec::new();
    lits.push(LiteralDef {
        bytes: b"ab".to_vec(),
        caseless: false,
        groups: 1,
        report_id: ReportId(0),
        ekey: u32::MAX,
        bucket: 0,
    });
    lits.push(LiteralDef {
        bytes: b"stage_two_secret_token".to_vec(),
        caseless: true,
        groups: 1 << 3,
        report_id: ReportId(1),
        ekey: u32::MAX,
        bucket: 0,
    });
    for i in 2..300u32 {
        lits.push(LiteralDef {
            bytes: format!("filler_pat_{i:04}").into_bytes(),
            caseless: false,
            groups: 1,
            report_id: ReportId(i),
            ekey: u32::MAX,
            bucket: 0,
        });
    }
    let hwlm_off = compile_hwlm(&mut builder, lits, host_platform());
    let slab = builder.finish(hwlm_off.raw_offset());
    let table = slab.get_pod(hwlm_off).unwrap();

    for pad_len in 0..=40usize {
        let mut buf = vec![b'.'; pad_len];
        buf.extend_from_slice(b"STAGE_TWO_SECRET_TOKEN..ab..STAGE_TWO_SECRET_TOKEN");
        for tail_pad in 0..=21usize {
            let mut test_buf = buf.clone();
            test_buf.extend(std::iter::repeat_n(b'x', tail_pad));
            let mut groups = 1u64;
            let mut hits = Vec::new();
            exec_hwlm_ex(
                &slab,
                table,
                &[],
                &test_buf,
                &mut groups,
                None,
                host_platform().simd_level,
                &mut |rep_id, end_pos, _len, g, _ex| {
                    hits.push((rep_id.0, end_pos));
                    if rep_id.0 == 0 {
                        *g |= 1 << 3;
                    }
                    true
                },
            );
            assert_eq!(
                hits,
                vec![(0, pad_len + 25), (1, pad_len + 49)],
                "failed dynamic groups / zone boundary for pad_len={pad_len} tail_pad={tail_pad}"
            );
        }
    }

    let full = b"prefix_STAGE_TWO_SECRET_TOKEN_suffix";
    for split in 1..full.len() {
        let hist_start = split.saturating_sub(24);
        let history = &full[hist_start..split];
        let chunk = &full[split..];
        let mut groups = 1u64 << 3;
        let mut hits = Vec::new();
        exec_hwlm_ex(
            &slab,
            table,
            history,
            chunk,
            &mut groups,
            None,
            host_platform().simd_level,
            &mut |rep_id, end_pos, _len, _g, _ex| {
                if split + end_pos + 1 == 29 && rep_id.0 == 1 {
                    hits.push(rep_id.0);
                }
                true
            },
        );
        if split <= 28 {
            assert_eq!(hits, vec![1], "missed cross-history match at split={split}");
        }
    }
}
