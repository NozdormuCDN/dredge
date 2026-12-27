mod support;

use dredge::{
    Compiler, Database, ExprExt, Pattern, PatternFlags, ScanControl, SomHorizon, Streaming,
    Vectored,
};

#[test]
fn fuzzy_edit_and_hamming_distance_differential() {
    let patterns = [
        Pattern::regex(1, "dredge_engine", PatternFlags::empty()).with_ext(ExprExt {
            edit_distance: Some(1),
            ..ExprExt::default()
        }),
        Pattern::regex(2, "vectorscan", PatternFlags::CASELESS).with_ext(ExprExt {
            hamming_distance: Some(2),
            ..ExprExt::default()
        }),
        Pattern::regex(3, "packet_[0-9]{2}", PatternFlags::empty()).with_ext(ExprExt {
            edit_distance: Some(1),
            ..ExprExt::default()
        }),
    ];

    let payload = b"xx dredgeXengine yy dredg_engine zz VEKTORXCAN ww packet99 end";
    let db = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db.alloc_scratch();
    let mut actual = Vec::new();
    db.scan(payload, &mut scratch, |ev| {
        actual.push(ev);
        ScanControl::Continue
    })
    .unwrap();

    let mut expected = support::oracle_matches_block(&patterns, payload);
    actual.sort_by_key(|e| (e.to, e.id.0, e.from));
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(actual, expected);
}

#[test]
fn logical_combinations_and_quiet_subpatterns_differential() {
    let patterns = [
        Pattern::regex(
            1,
            "user=admin",
            PatternFlags::QUIET | PatternFlags::CASELESS,
        ),
        Pattern::regex(2, "action=delete", PatternFlags::QUIET),
        Pattern::regex(3, "role=auditor", PatternFlags::QUIET),
        Pattern::regex(4, "token=[a-f0-9]{6}", PatternFlags::empty()),
        Pattern::logical(100, "1 & 2 & !3", PatternFlags::COMBINATION),
        Pattern::logical(
            101,
            "(1 | 3) & 4",
            PatternFlags::COMBINATION | PatternFlags::SINGLEMATCH,
        ),
        Pattern::logical(102, "!3", PatternFlags::COMBINATION),
    ];

    for payload in [
        b"req: USER=ADMIN&token=abcdef&action=delete&done=1".as_slice(),
        b"req: role=auditor&token=123456&action=delete".as_slice(),
    ] {
        let db = Compiler::new().compile_block(&patterns).unwrap();
        let mut scratch = db.alloc_scratch();
        let mut actual = Vec::new();
        db.scan(payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();

        let mut expected = support::oracle_matches_block(&patterns, payload);
        actual.sort_by_key(|e| (e.to, e.id.0, e.from));
        expected.sort_by_key(|e| (e.to, e.id.0, e.from));
        assert_eq!(actual, expected);
    }
}

#[test]
fn rose_hybrid_decomposition_lbr_and_ext_constraints_differential() {
    let mut patterns = vec![
        Pattern::regex(1, "[a-z0-9._+-]+@dredge\\.internal", PatternFlags::CASELESS),
        Pattern::regex(
            2,
            "Authorization:\\s+Bearer\\s+[A-Za-z0-9._-]{12,40}",
            PatternFlags::empty(),
        ),
        Pattern::regex(3, "\\AMAGIC_HDR_[0-9]{4}", PatternFlags::empty()),
        Pattern::regex(
            4,
            "START_BLOB_[a-z]{180,320}_END_BLOB",
            PatternFlags::empty(),
        ),
        Pattern::regex(5, "constrained_[0-9]+", PatternFlags::empty()).with_ext(ExprExt {
            min_offset: Some(30),
            max_offset: Some(120),
            min_length: Some(15),
            ..ExprExt::default()
        }),
    ];
    for i in 0..45u32 {
        let expr = Box::leak(format!("sig_rule_{i:02}_payload").into_boxed_str());
        patterns.push(Pattern::regex(100 + i, expr, PatternFlags::CASELESS));
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(b"MAGIC_HDR_2026 constrained_12 ");
    payload.extend_from_slice(b"contact dev.ops@DREDGE.INTERNAL and constrained_987654 ");
    payload.extend_from_slice(b"Authorization: Bearer abcDEF_0123456789_xyz ");
    payload.extend_from_slice(b"SIG_RULE_07_PAYLOAD sig_rule_41_payload ");
    payload.extend_from_slice(b"START_BLOB_");
    payload.extend_from_slice(&vec![b'm'; 215]);
    payload.extend_from_slice(b"_END_BLOB trailing constrained_999999");

    let db = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db.alloc_scratch();
    let mut actual = Vec::new();
    db.scan(&payload, &mut scratch, |ev| {
        actual.push(ev);
        ScanControl::Continue
    })
    .unwrap();

    let mut expected = support::oracle_matches_block(&patterns, &payload);
    actual.sort_by_key(|e| (e.to, e.id.0, e.from));
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(actual, expected);
}

#[test]
fn rose_chains_tail_castle_leftfix_and_anchored_zero_outfixes() {
    use dredge::common::{BytecodeBuilder, ModeTag, ReportManager, host_platform};
    use dredge::rose::compile_rose;

    let mut patterns = vec![
        Pattern::regex(
            1,
            "loofas.+stuffer[^\\n]*interparty[^\\n]*godwit",
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ),
        Pattern::regex(
            2,
            "((regrowing)|(mudslinger)).{4,9}frequents.{1,6}polygonies",
            PatternFlags::DOTALL,
        ),
        Pattern::regex(
            3,
            "^((showrooms)|(initializes))[^\\r\\n]+vaticinates[^\\r\\n]+beefed",
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ),
        Pattern::regex(4, "ba[^b]*bar", PatternFlags::empty()),
        Pattern::regex(
            5,
            "(Context|Action)\\x3D[^\\x26\\x3b]{128}",
            PatternFlags::CASELESS,
        ),
        Pattern::regex(
            6,
            "^\\x2FOvCgi\\x2F[^\\x2E]*?\\x2Eexe[^\\h]{64}",
            PatternFlags::empty(),
        ),
        Pattern::regex(
            7,
            "(?P<obj>[A-Z\\d_]+)\\.DataURL\\s*=\\s*\"[^\"]{12}\"",
            PatternFlags::CASELESS | PatternFlags::DOTALL | PatternFlags::MULTILINE,
        ),
        Pattern::regex(
            8,
            "(^|&)SelectedID=[^&]+?;",
            PatternFlags::CASELESS | PatternFlags::MULTILINE,
        ),
        Pattern::regex(
            9,
            "(sIda/sId|urua/uru)[abcd]\\.classPK",
            PatternFlags::CASELESS | PatternFlags::MULTILINE | PatternFlags::DOTALL,
        ),
    ];
    for i in 0..180u32 {
        let expr = Box::leak(format!("^anc_prefix_{i:03}[^\\r\\n]+tail_{i:03}").into_boxed_str());
        patterns.push(Pattern::regex(100 + i, expr, PatternFlags::CASELESS));
    }

    let mut rm = ReportManager::new();
    let mut builder = BytecodeBuilder::new(ModeTag::Streaming, host_platform());
    let art = compile_rose(&mut builder, &patterns, &mut rm, host_platform()).unwrap();
    let rose_hdr = *builder.peek_pod(art.rose_offset);
    assert!(
        rose_hdr.outfixes.is_empty(),
        "expected zero outfixes, got {}",
        rose_hdr.outfixes.len()
    );

    let mut payload = Vec::new();
    payload.extend_from_slice(b"/OvCgi/tool.exe");
    payload.extend_from_slice(&[b'Z'; 66]);
    payload.extend_from_slice(b" LOOFASxxSTUFFERyyINTERPARTYzzGODWIT ");
    payload.extend_from_slice(b"mudslinger12345frequents99polygonies ");
    payload.extend_from_slice(b"ba1234bababar ");
    payload.extend_from_slice(b"action=");
    payload.extend_from_slice(&[b'Q'; 130]);
    payload.extend_from_slice(b";&SelectedID=tok77; myObj_1.DataURL = \"0123456789ab\" ");
    payload.extend_from_slice(b"URUA/URUc.classPK end");

    let mut expected = support::oracle_matches_block(&patterns, &payload);
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));

    let db_block = Compiler::new().compile_block(&patterns).unwrap();
    let db_stream: Database<Streaming> = Compiler::new()
        .compile_streaming(&patterns, SomHorizon::Large)
        .unwrap();
    let db_vec: Database<Vectored> = Compiler::new().compile_vectored(&patterns).unwrap();

    let mut scratch = db_block.alloc_scratch();
    scratch.grow_for(&db_stream);
    scratch.grow_for(&db_vec);

    let mut block_hits = Vec::new();
    db_block
        .scan(&payload, &mut scratch, |ev| {
            block_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    block_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(block_hits, expected);

    let chunks: Vec<&[u8]> = payload.chunks(13).collect();
    let mut stream = db_stream.open_stream();
    let mut stream_hits = Vec::new();
    for (idx, c) in chunks.iter().enumerate() {
        db_stream
            .scan_stream(&mut stream, c, &mut scratch, |ev| {
                stream_hits.push(ev);
                ScanControl::Continue
            })
            .unwrap();
        if idx == 5 {
            let comp = stream.compress();
            stream = db_stream.expand_stream(&comp).unwrap();
        }
    }
    db_stream
        .close_stream(&mut stream, &mut scratch, |ev| {
            stream_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    stream_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(stream_hits, expected);

    let mut vec_hits = Vec::new();
    db_vec
        .scan_vectored(&chunks, &mut scratch, |ev| {
            vec_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    vec_hits.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(vec_hits, expected);
}

#[test]
fn tail_castle_dense_overlapping_prefixes_and_top_level_alt() {
    let mut patterns = vec![
        Pattern::regex(1, "https?://[^\\n\\r]{120}", PatternFlags::CASELESS),
        Pattern::regex(
            2,
            "(((DestFile|encryptPass)=[^&]{20})|((BaseDN|SearchFilter)=[^&]{30}))",
            PatternFlags::CASELESS,
        ),
    ];
    for i in 0..8u32 {
        let s = Box::leak(format!("never_seen_sentinel_{i:02}").into_boxed_str());
        patterns.push(Pattern::regex(50 + i, s, PatternFlags::empty()));
    }

    let mut payload = Vec::new();
    for _ in 0..20 {
        payload.extend_from_slice(b"http://a ");
    }
    payload.extend_from_slice(&[b'x'; 150]);
    payload.extend_from_slice(b"\nBaseDN=");
    payload.extend_from_slice(&[b'B'; 32]);

    let mut expected = support::oracle_matches_block(&patterns, &payload);
    expected.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(expected.iter().filter(|e| e.id.0 == 1).count(), 20);

    let db_block = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db_block.alloc_scratch();
    let mut actual = Vec::new();
    db_block
        .scan(&payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    actual.sort_by_key(|e| (e.to, e.id.0, e.from));
    assert_eq!(actual, expected);
}

#[test]
fn snort_pcre_archetypes_zero_outfixes_and_shift_limex() {
    use dredge::common::{BytecodeBuilder, ModeTag, ReportManager, host_platform};
    use dredge::nfa::limex::LazyDfaCache;
    use dredge::nfa::{AUTO_LIMEX, compile_automaton_with_limit, exec_automaton_block};
    use dredge::rose::compile_rose;

    let patterns = [
        Pattern::regex(
            1,
            "^Host:\\s*[^\\r\\n]{4,40}",
            PatternFlags::MULTILINE | PatternFlags::CASELESS,
        ),
        Pattern::regex(2, "\\.php\\?j=1&k=[0-9](i=[0-9])?$", PatternFlags::empty()),
        Pattern::regex(
            3,
            "wp-content/uploads/fgallery/.+\\.php(\\?|$)",
            PatternFlags::CASELESS,
        ),
        Pattern::regex(4, "[^\\x3e]{0,300}/URI \\(data", PatternFlags::empty()),
        Pattern::regex(5, "[^\\x3a\\s]{20}\\sPRIVMSG", PatternFlags::empty()),
        Pattern::regex(
            6,
            "<[^>]*?style\\s*[>=].{1,80}margin\\s*:\\s*-[0-9]{4}",
            PatternFlags::CASELESS | PatternFlags::DOTALL | PatternFlags::MULTILINE,
        ),
        Pattern::regex(
            7,
            "<\\?(php)?.{1,80}define\\s*\\(\\s*str_repeat",
            PatternFlags::CASELESS | PatternFlags::DOTALL | PatternFlags::MULTILINE,
        ),
        Pattern::regex(
            8,
            "<\\s*object[^>]*?data\\s*:[^,>]*?base64",
            PatternFlags::CASELESS | PatternFlags::DOTALL | PatternFlags::MULTILINE,
        ),
        Pattern::regex(
            9,
            "<script[^>]*?language=vbs",
            PatternFlags::CASELESS | PatternFlags::DOTALL,
        ),
        Pattern::regex(10, "http://[^\\r\\n]{8,14}", PatternFlags::CASELESS),
        Pattern::regex(
            11,
            "\\s*\\x28(\\x27[^\\x27]{64}|\\x27[^\\x27]*\\x27\\s*,\\s*\\x27[^\\x27]{64})",
            PatternFlags::empty(),
        ),
    ];

    let mut rm = ReportManager::new();
    let mut builder = BytecodeBuilder::new(ModeTag::Block, host_platform());
    let art = compile_rose(&mut builder, &patterns, &mut rm, host_platform()).unwrap();
    let rose_hdr = *builder.peek_pod(art.rose_offset);
    assert_eq!(
        rose_hdr.outfixes.len(),
        0,
        "expected 0 outfixes on Snort PCRE archetypes, got {}",
        rose_hdr.outfixes.len()
    );

    let payloads: &[&[u8]] = &[
        b"GET /index.html HTTP/1.1\r\nHost: example.dredge.io\r\n\r\n/URI (data here",
        b"prefix abcdefghijklmnopqrst PRIVMSG <div style=\"color:red; margin: -1234\"> <object type=x data:text/plain;base64",
        b"<?php $x = 1; define( str_repeat('a', 10)); <script defer language=vbs> http://abcdefghij\r\n",
        b"https://site/wp-content/uploads/fgallery/shell.php",
        b"GET /test.php?j=1&k=7\n",
        b"s\" in xhr)) return; xhr.withCredentials = true;\n            xhr.open('GET', 'https://pubs2-asia.creativecdn.com/bidder/pubs/tagging?type=json&group=' + group);\n",
    ];

    let db = Compiler::new().compile_block(&patterns).unwrap();
    let mut scratch = db.alloc_scratch();

    for (p_idx, &payload) in payloads.iter().enumerate() {
        let mut actual = Vec::new();
        db.scan(payload, &mut scratch, |ev| {
            actual.push(ev);
            ScanControl::Continue
        })
        .unwrap();
        let mut expected = support::oracle_matches_block(&patterns, payload);
        actual.sort_by_key(|e| (e.to, e.id.0, e.from));
        expected.sort_by_key(|e| (e.to, e.id.0, e.from));
        assert_eq!(actual, expected, "mismatch on payload index {p_idx}");
    }

    let limex_parsed = dredge::syntax::parse_regex_pattern(
        dredge::PatternId(99),
        "a[a-z0-9]{1,90}b",
        PatternFlags::empty(),
    )
    .unwrap();
    let mut lrm = ReportManager::new();
    let lng = dredge::compile::build_pattern_graph(&limex_parsed, None, &mut lrm).unwrap();
    let mut lb = BytecodeBuilder::new(ModeTag::Block, host_platform());
    let auto_off = compile_automaton_with_limit(&mut lb, &lng, 2);
    let slab = lb.finish(auto_off.raw_offset());
    let auto = slab.get_pod(auto_off).unwrap();
    assert_eq!(auto.kind, AUTO_LIMEX);
    let mut cache = LazyDfaCache::default();
    let test_in = b"zz a0123456789abcdefb and a9b end";
    let mut limex_ends = Vec::new();
    exec_automaton_block(
        &slab,
        auto,
        &mut cache,
        test_in,
        host_platform().simd_level,
        &mut |_r, end| {
            limex_ends.push(end);
            true
        },
    );
    assert_eq!(limex_ends, vec![16, 21, 29]);
}

#[test]
fn phase4_ere_boolean_lookarounds_subsumption_and_morphis_compact_mphf() {
    use dredge::{Block, Database, PatternId, SomHorizon, fuse_chain_ere};

    // 1. Extended Boolean (`&`, `~`, `fuse_chain_ere`) + PCRE lookarounds without `PREFILTER`.
    let chain_expr = fuse_chain_ere(&["select\\s+.+\\s+from"], &["information_schema"]);
    let pats = [
        Pattern::ere(
            1,
            &chain_expr,
            PatternFlags::CASELESS | PatternFlags::SINGLEMATCH,
        ),
        Pattern::ere(2, "[a-z]{4}&~test", PatternFlags::empty()),
        Pattern::regex(3, "(?<=id=)foo(?=bar)", PatternFlags::empty()),
        Pattern::regex(4, "(?<!_)token(?!_dev)", PatternFlags::empty()),
        Pattern::regex(5, "login(?!_staging_[0-9]+)", PatternFlags::SINGLEMATCH),
        // Standard PCRE without `EXTENDED_BOOL` still treats `&` and `~` as literals even with lookarounds:
        Pattern::regex(6, "a=1&~user(?=/)", PatternFlags::empty()),
    ];

    let db_block = Compiler::new().compile_block(&pats).unwrap();
    let mut scratch = db_block.alloc_scratch();

    let scan_ids_and_tos = |payload: &[u8], sc: &mut dredge::Scratch| -> Vec<(u32, u64)> {
        let mut out = Vec::new();
        db_block
            .scan(payload, sc, |ev| {
                out.push((ev.id.0, ev.to));
                ScanControl::Continue
            })
            .unwrap();
        out.sort_unstable();
        out
    };

    // SQLi chain hits when `SELECT ... FROM users` has no `information_schema`, suppressed when excluded:
    let h_sqli_hit = scan_ids_and_tos(b"SELECT name FROM users", &mut scratch);
    assert!(h_sqli_hit.iter().any(|&(id, _)| id == 1));
    let h_sqli_excl = scan_ids_and_tos(b"SELECT name FROM INFORMATION_SCHEMA.tables", &mut scratch);
    assert!(!h_sqli_excl.iter().any(|&(id, _)| id == 1));

    // `[a-z]{4}&~test` skips "test" at end=5, matches "code" at end=10:
    let h_ere = scan_ids_and_tos(b"1test2code3", &mut scratch);
    assert!(h_ere.contains(&(2, 10)));
    assert!(!h_ere.contains(&(2, 5)));

    // Fixed lookbehind + lookahead `(?<=id=)foo(?=bar)` reports exact match end of `foo` (to = 6)!
    let h_lnf = scan_ids_and_tos(b"id=foobar!", &mut scratch);
    assert!(h_lnf.contains(&(3, 6)));
    assert!(
        !scan_ids_and_tos(b"xx=foobar!", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 3)
    );
    assert!(
        !scan_ids_and_tos(b"id=foobaz!", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 3)
    );

    // Negative lookbehind + negative lookahead `(?<!_)token(?!_dev)`:
    assert!(
        scan_ids_and_tos(b"my-token_prod", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 4)
    );
    assert!(
        !scan_ids_and_tos(b"my_token_prod", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 4)
    );
    assert!(scan_ids_and_tos(b"!token_prod", &mut scratch).contains(&(4, 6)));
    assert!(
        !scan_ids_and_tos(b"!token_dev", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 4)
    );

    // Variable-length negative lookahead in Block `SINGLEMATCH`:
    assert!(
        scan_ids_and_tos(b"auth: login_prod_42", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 5)
    );
    assert!(
        !scan_ids_and_tos(b"auth: login_staging_42", &mut scratch)
            .iter()
            .any(|&(id, _)| id == 5)
    );

    // Literal `&` and `~` in non-`EXTENDED_BOOL` PCRE lookaround pattern:
    assert!(scan_ids_and_tos(b"x?a=1&~user/home", &mut scratch).contains(&(6, 11)));

    // Verify Streaming mode (including 3-byte chunk splits + `Stream::compress/expand`) on EBA + LNF patterns!
    let stream_pats = &pats[..4];
    let db_stream = Compiler::new()
        .compile_streaming(stream_pats, SomHorizon::Large)
        .unwrap();
    let mut s_scratch = db_stream.alloc_scratch();
    let mut stream = db_stream.open_stream();
    let stream_payload = b"id=foobar! and !token_ok and SELECT x FROM acct";
    let mut stream_hits = Vec::new();
    for chunk in stream_payload.chunks(3) {
        db_stream
            .scan_stream(&mut stream, chunk, &mut s_scratch, |ev| {
                stream_hits.push((ev.id.0, ev.to));
                ScanControl::Continue
            })
            .unwrap();
        let compressed = stream.compress();
        stream = db_stream.expand_stream(&compressed).unwrap();
    }
    db_stream
        .close_stream(&mut stream, &mut s_scratch, |ev| {
            stream_hits.push((ev.id.0, ev.to));
            ScanControl::Continue
        })
        .unwrap();
    assert!(stream_hits.contains(&(3, 6)));
    assert!(stream_hits.contains(&(4, 21)));
    assert!(stream_hits.iter().any(|&(id, _)| id == 1));

    // 2. Logical combination subsumption pruning (`admin_panel` => `admin_[a-z]+`):
    let sub_pats = [
        Pattern::regex(101, "admin_panel", PatternFlags::QUIET),
        Pattern::regex(102, "admin_[a-z]+", PatternFlags::QUIET),
        Pattern::logical(200, "101 | 102", PatternFlags::SINGLEMATCH),
        Pattern::logical(201, "101 & 102", PatternFlags::SINGLEMATCH),
    ];
    let db_sub = Compiler::new().compile_block(&sub_pats).unwrap();
    let mut sub_sc = db_sub.alloc_scratch();
    let mut hits_a = Vec::new();
    db_sub
        .scan(b"goto /admin_users", &mut sub_sc, |ev| {
            hits_a.push(ev.id.0);
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(hits_a, vec![200]);

    let mut hits_b = Vec::new();
    db_sub
        .scan(b"goto /admin_panel", &mut sub_sc, |ev| {
            hits_b.push(ev.id.0);
            ScanControl::Continue
        })
        .unwrap();
    hits_b.sort_unstable();
    assert_eq!(hits_b, vec![200, 201]);

    // 3. `Compiler::with_compact_mphf(true)` (`MorphisHash-Flat`) round-trip & match parity:
    let owned_lits: Vec<(u32, String)> = (1..=300u32)
        .map(|i| (i, format!("morphis_compact_signature_{i:04}_payload")))
        .collect();
    let lit_pats: Vec<Pattern<'_>> = owned_lits
        .iter()
        .map(|(id, s)| Pattern::literal(*id, s.as_bytes(), PatternFlags::SINGLEMATCH))
        .collect();
    let db_ptr = Compiler::new().compile_block(&lit_pats).unwrap();
    let db_morph = Compiler::new()
        .with_compact_mphf(true)
        .compile_block(&lit_pats)
        .unwrap();
    assert!(db_morph.to_bytes().len() <= db_ptr.to_bytes().len() + 256);

    let db_morph_rt = Database::<Block>::from_bytes(db_morph.to_bytes()).unwrap();
    let mut sc_ptr = db_ptr.alloc_scratch();
    let mut sc_morph = db_morph_rt.alloc_scratch();
    let test_buf =
        b"header morphis_compact_signature_0007_payload middle morphis_compact_signature_0299_payload tail";
    let mut out_ptr = Vec::new();
    let mut out_morph = Vec::new();
    db_ptr
        .scan(test_buf, &mut sc_ptr, |ev| {
            out_ptr.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    db_morph_rt
        .scan(test_buf, &mut sc_morph, |ev| {
            out_morph.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(out_morph, out_ptr);
    assert_eq!(out_morph.len(), 2);
    assert_eq!(out_morph[0].id, PatternId(7));
    assert_eq!(out_morph[1].id, PatternId(299));
}
