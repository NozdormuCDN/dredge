mod support;

use dredge::{
    Compiler, Database, MatchEvent, Pattern, PatternFlags, SOM_PAST_HORIZON, ScanControl,
    SomHorizon, Streaming, Vectored,
};
use proptest::prelude::*;

#[test]
fn streaming_and_vectored_som_differential_with_compression() {
    let patterns = [
        Pattern::regex(
            1,
            "alpha_[0-9]{2,5}_omega",
            PatternFlags::SOM_LEFTMOST | PatternFlags::CASELESS,
        ),
        Pattern::regex(
            2,
            "^line_[a-z]+",
            PatternFlags::MULTILINE | PatternFlags::SOM_LEFTMOST,
        ),
        Pattern::regex(3, "\\btok_[0-9]{3}\\b", PatternFlags::SOM_LEFTMOST),
        Pattern::regex(4, "END_MARK$", PatternFlags::empty()),
        Pattern::regex(5, "sub_a", PatternFlags::QUIET),
        Pattern::regex(6, "sub_b", PatternFlags::QUIET),
        Pattern::logical(50, "5 & 6", PatternFlags::COMBINATION),
        Pattern::regex(7, "BLOB_[x-z]{100,150}_DONE", PatternFlags::empty()),
    ];

    let mut full = Vec::new();
    full.extend_from_slice(b"intro ALPHA_1234_OMEGA mid\nline_hello world tok_777! sub_a ");
    full.extend_from_slice(b"BLOB_");
    full.extend_from_slice(&[b'y'; 120]);
    full.extend_from_slice(b"_DONE and sub_b trailing END_MARK\n");

    let splits = [
        0usize,
        7,
        15,
        29,
        36,
        52,
        61,
        130,
        195,
        full.len() - 4,
        full.len(),
    ];
    let mut chunks: Vec<&[u8]> = Vec::new();
    for w in splits.windows(2) {
        chunks.push(&full[w[0]..w[1]]);
    }

    let db_stream: Database<Streaming> = Compiler::new()
        .compile_streaming(&patterns, SomHorizon::Large)
        .unwrap();
    let db_vec: Database<Vectored> = Compiler::new().compile_vectored(&patterns).unwrap();

    let mut scratch = db_stream.alloc_scratch();
    scratch.grow_for(&db_vec);

    let mut stream = db_stream.open_stream();
    let mut stream_hits = Vec::new();
    for (idx, &chunk) in chunks.iter().enumerate() {
        db_stream
            .scan_stream(&mut stream, chunk, &mut scratch, |ev| {
                stream_hits.push(ev);
                ScanControl::Continue
            })
            .unwrap();
        if idx == 4 {
            let compressed = stream.compress();
            stream = db_stream.expand_stream(&compressed).unwrap();
        }
    }
    db_stream
        .close_stream(&mut stream, &mut scratch, |ev| {
            stream_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();

    let mut vec_hits = Vec::new();
    db_vec
        .scan_vectored(&chunks, &mut scratch, |ev| {
            vec_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();

    let mut expected_stream =
        support::oracle_matches_chunks("stream", SomHorizon::Large, &patterns, &chunks);
    let mut expected_vec =
        support::oracle_matches_chunks("vectored", SomHorizon::Large, &patterns[3..], &chunks);

    stream_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
    expected_stream.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(stream_hits, expected_stream);

    vec_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(vec_hits, stream_hits);

    let vec_non_som: Vec<MatchEvent> = vec_hits.iter().copied().filter(|e| e.id.0 >= 4).collect();
    expected_vec.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(vec_non_som, expected_vec);
}

#[test]
fn som_small_horizon_clamps_past_horizon() {
    let patterns = [Pattern::regex(
        1,
        "START_[a-z]+_FINISH",
        PatternFlags::SOM_LEFTMOST,
    )];
    let db = Compiler::new()
        .compile_streaming(&patterns, SomHorizon::Small)
        .unwrap();
    let mut scratch = db.alloc_scratch();
    let mut stream = db.open_stream();

    let mut hits = Vec::new();
    db.scan_stream(&mut stream, b"START_", &mut scratch, |ev| {
        hits.push(ev);
        ScanControl::Continue
    })
    .unwrap();
    let body = vec![b'a'; 70_000];
    db.scan_stream(&mut stream, &body, &mut scratch, |ev| {
        hits.push(ev);
        ScanControl::Continue
    })
    .unwrap();
    db.scan_stream(&mut stream, b"_FINISH", &mut scratch, |ev| {
        hits.push(ev);
        ScanControl::Continue
    })
    .unwrap();
    db.close_stream(&mut stream, &mut scratch, |ev| {
        hits.push(ev);
        ScanControl::Continue
    })
    .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].from, SOM_PAST_HORIZON);
    assert_eq!(hits[0].to, 6 + 70_000 + 7);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn prop_block_stream_vectored_chunk_invariance(
        split_steps in proptest::collection::vec(1usize..25, 1..40)
    ) {
        let patterns = [
            Pattern::literal(1, b"dredge_lit", PatternFlags::CASELESS),
            Pattern::regex(2, "[a-z]+@domain\\.io", PatternFlags::CASELESS),
            Pattern::regex(3, "HDR:\\s+[0-9]{3,6}", PatternFlags::empty()),
            Pattern::regex(4, "^LINE_[0-9]+$", PatternFlags::MULTILINE),
            Pattern::regex(5, "som_[a-z0-9]{2,8}_end", PatternFlags::SOM_LEFTMOST),
        ];

        let payload = b"xx DREDGE_LIT yy user@DOMAIN.IO\nLINE_123\nHDR:   98765 and som_ab12_end zz".as_slice();

        let db_block = Compiler::new().compile_block(&patterns).unwrap();
        let db_stream = Compiler::new().compile_streaming(&patterns, SomHorizon::Large).unwrap();
        let db_vec = Compiler::new().compile_vectored(&patterns).unwrap();

        let mut scratch = db_block.alloc_scratch();
        scratch.grow_for(&db_stream);
        scratch.grow_for(&db_vec);

        let mut block_hits = Vec::new();
        db_block.scan(payload, &mut scratch, |ev| {
            block_hits.push(ev);
            ScanControl::Continue
        }).unwrap();

        let mut chunks: Vec<&[u8]> = Vec::new();
        let mut cursor = 0usize;
        for step in split_steps {
            if cursor >= payload.len() {
                break;
            }
            let end = (cursor + step).min(payload.len());
            chunks.push(&payload[cursor..end]);
            cursor = end;
        }
        if cursor < payload.len() {
            chunks.push(&payload[cursor..]);
        }

        let mut stream = db_stream.open_stream();
        let mut stream_hits = Vec::new();
        for c in &chunks {
            db_stream.scan_stream(&mut stream, c, &mut scratch, |ev| {
                stream_hits.push(ev);
                ScanControl::Continue
            }).unwrap();
        }
        db_stream.close_stream(&mut stream, &mut scratch, |ev| {
            stream_hits.push(ev);
            ScanControl::Continue
        }).unwrap();

        let mut vec_hits = Vec::new();
        db_vec.scan_vectored(&chunks, &mut scratch, |ev| {
            vec_hits.push(ev);
            ScanControl::Continue
        }).unwrap();

        block_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
        stream_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
        vec_hits.sort_by_key(|e| (e.to, e.id.0, e.from));

        prop_assert_eq!(&stream_hits, &block_hits);
        prop_assert_eq!(&vec_hits, &block_hits);
    }
}

#[test]
fn compact_stream_state_nested_alternations_and_long_chains() {
    use dredge::common::{AlignedSlab, ModeTag, Offset};
    use dredge::rose::RoseHeader;

    let mut owned = vec![
        (
            1u32,
            "((pitching.*sheeters)|(canzona)|(fizzier))demote".to_string(),
            PatternFlags::DOTALL,
        ),
        (
            2u32,
            "^((showrooms)|(initializes))[^\\r\\n]+vaticinates[^\\r\\n]+beefed".to_string(),
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ),
        (
            3u32,
            "w00.*w01[^\\n]*w02.+w03[^\\r\\n]{3,12}w04.*w05.+w06[^\\n]*w07.*w08.+w09.*w10"
                .to_string(),
            PatternFlags::DOTALL,
        ),
        (4u32, "bar.*foobar".to_string(), PatternFlags::DOTALL),
        (
            5u32,
            "loofas.+stuffer[^\\n]*interparty[^\\n]*godwit".to_string(),
            PatternFlags::DOTALL,
        ),
    ];
    for i in 6..=200u32 {
        owned.push((
            i,
            format!("tokA{i:03}.*tokB{i:03}[^\\n]*tokC{i:03}[^\\r\\n]{{4,11}}tokD{i:03}"),
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ));
    }

    let pats: Vec<Pattern<'_>> = owned
        .iter()
        .map(|(id, s, f)| Pattern::regex(*id, s.as_str(), *f))
        .collect();

    let db_stream = Compiler::new()
        .compile_streaming(&pats, SomHorizon::Large)
        .unwrap();
    let db_block = Compiler::new().compile_block(&pats).unwrap();

    let slab = AlignedSlab::from_serialized(
        db_stream.to_bytes(),
        ModeTag::Streaming,
        dredge::host_platform(),
    )
    .unwrap();
    let root = slab
        .get_pod(Offset::<dredge::api::EngineRootHeader>::from_raw(
            slab.header().unwrap().root_offset,
        ))
        .unwrap();
    let rose = slab
        .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
        .unwrap();
    assert_eq!(rose.outfixes.len(), 0);
    assert!(
        root.stream_state_bytes < 2048,
        "expected compact stream state < 2048B, got {}B",
        root.stream_state_bytes
    );

    let payload = b"SHOWROOMS xx vaticinates yy BEEFED\npitching zzz sheetersdemote and canzonademote\nfoobar then bar_foobar\nloofas!stuffer_killed\ninterparty_godwit\nloofas!stuffer_ok_interparty_ok_godwit\nw00_w01_w02_X_w03_12345_w04_w05_Y_w06_w07_w08_Z_w09_w10\ntokA150..tokB150__tokC150_abcd_tokD150";

    let mut scratch = db_stream.alloc_scratch();
    scratch.grow_for(&db_block);

    let mut block_hits = Vec::new();
    db_block
        .scan(payload, &mut scratch, |ev| {
            block_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    block_hits.sort_by_key(|e| (e.to, e.id.0));

    for step in [1usize, 5, 13, 37] {
        let mut stream = db_stream.open_stream();
        db_stream.reset_stream(&mut stream);
        let mut stream_hits = Vec::new();
        let mut pos = 0usize;
        let mut chunk_idx = 0usize;
        while pos < payload.len() {
            let end = (pos + step).min(payload.len());
            db_stream
                .scan_stream(&mut stream, &payload[pos..end], &mut scratch, |ev| {
                    stream_hits.push(ev);
                    ScanControl::Continue
                })
                .unwrap();
            if chunk_idx == 3 {
                let comp = stream.compress();
                stream = db_stream.expand_stream(&comp).unwrap();
            }
            pos = end;
            chunk_idx += 1;
        }
        db_stream
            .close_stream(&mut stream, &mut scratch, |ev| {
                stream_hits.push(ev);
                ScanControl::Continue
            })
            .unwrap();
        stream_hits.sort_by_key(|e| (e.to, e.id.0));
        assert_eq!(stream_hits, block_hits, "mismatch for chunk step={step}");
    }
}
