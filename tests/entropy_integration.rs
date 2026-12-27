use dredge::entropy::{
    EntropyAccumulator, shannon_entropy, sync_structural_complexity,
    sync_structural_complexity_with_level,
};
use dredge::{
    Arch, Block, Compiler, Database, ExprExt, MatchEvent, Pattern, PatternFlags, PatternId,
    Platform, ScanControl, SimdLevel, SomHorizon, Streaming, Vectored, host_platform,
};
use dredge::syntax::ValidationError;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn make_random(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        out.extend_from_slice(&xorshift64(&mut seed).to_le_bytes());
    }
    out.truncate(len);
    out
}

#[test]
fn sync_structural_complexity_defeats_spoofed_entropy() {
    let rand_16k = make_random(16 * 1024, 0xA1B2_C3D4_E5F6_0718);
    let perm_repeat: Vec<u8> = (0..=255u8).cycle().take(16 * 1024).collect();
    let json_repeat = br#"{"id":1024,"action":"query","status":"ok"},"#.repeat(400);

    let r_rand = sync_structural_complexity(&rand_16k, false);
    assert!(shannon_entropy(&rand_16k) > 7.9);
    assert!(
        r_rand.uniqueness_ratio > 0.90,
        "random uniqueness={}",
        r_rand.uniqueness_ratio
    );
    assert!(r_rand.first_anchor_hash.is_some());

    let r_perm = sync_structural_complexity(&perm_repeat, false);
    assert!((shannon_entropy(&perm_repeat) - 8.0).abs() < 1e-4);
    assert!(
        r_perm.uniqueness_ratio < 0.05,
        "perm repeat uniqueness={}",
        r_perm.uniqueness_ratio
    );

    let r_json = sync_structural_complexity(&json_repeat, false);
    assert!(shannon_entropy(&json_repeat) > 4.0);
    assert!(
        r_json.uniqueness_ratio < 0.05,
        "json repeat uniqueness={}",
        r_json.uniqueness_ratio
    );
}

#[test]
fn expr_ext_entropy_validation_and_rejection() {
    assert_eq!(
        ExprExt::default().with_min_entropy(-0.5).validate(),
        Err(ValidationError::EntropyOutOfRange)
    );
    assert_eq!(
        ExprExt::default().with_max_entropy(8.5).validate(),
        Err(ValidationError::EntropyOutOfRange)
    );
    assert_eq!(
        ExprExt::default().with_entropy_range(5.0, 3.0).validate(),
        Err(ValidationError::MinEntropyExceedsMaxEntropy)
    );
    assert_eq!(
        ExprExt::default().with_entropy_range(3.0, 5.0).validate(),
        Ok(())
    );

    // Logical combinations must reject direct entropy bounds cleanly.
    let pats = [
        Pattern::literal(1, b"abc", PatternFlags::QUIET),
        Pattern::logical(2, "1", PatternFlags::COMBINATION)
            .with_ext(ExprExt::default().with_min_entropy(1.0)),
    ];
    assert!(Compiler::new().compile_block(&pats).is_err());
}

#[test]
fn entropy_bounds_parity_block_stream_vectored_and_serde() {
    // Pattern 1: regex token requiring high entropy (>= 3.5 bits/byte).
    // Pattern 2: literal with SINGLEMATCH and min entropy >= 2.0 (low-entropy copy must NOT exhaust).
    // Pattern 3 & 4: logical combination referencing entropy-gated QUIET sub-pattern.
    let patterns = [
        Pattern::regex(1, r"tok=[A-Za-z0-9]{16}", PatternFlags::empty())
            .with_ext(ExprExt::default().with_min_entropy(3.5)),
        Pattern::regex(2, r"k=[a-z0-9]{8}", PatternFlags::SINGLEMATCH)
            .with_ext(ExprExt::default().with_min_entropy(2.8)),
        Pattern::regex(3, r"seg=[A-Za-z0-9]{12}", PatternFlags::QUIET)
            .with_ext(ExprExt::default().with_min_entropy(3.4)),
        Pattern::logical(4, "3", PatternFlags::COMBINATION),
        Pattern::literal(5, b"aaaaaaaa", PatternFlags::empty())
            .with_ext(ExprExt::default().with_max_entropy(0.5)),
    ];

    let payload = b"tok=aaaaaaaaaaaaaaaa tok=aB3dE9fG2hJ7kM4n k=aaaaaaaa k=x9p2m7q4 seg=111111111111 seg=q7W2eR9tY4uI aaaaaaaa";

    // Block scan + serialization round-trip.
    let db_block = Compiler::new().compile_block(&patterns).unwrap();
    let bytes = db_block.to_bytes().to_vec();
    let db_block_rt = Database::<Block>::from_bytes(&bytes).unwrap();
    let mut scratch = db_block_rt.alloc_scratch();
    let mut block_hits = Vec::new();
    let mut acc_block = EntropyAccumulator::new();
    db_block_rt
        .scan_with_entropy(payload, &mut scratch, &mut acc_block, false, |ev| {
            block_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();

    // Check expected matches:
    // - id 1 must match ONLY `tok=aB3dE9fG2hJ7kM4n` (not `tok=aaaaaaaaaaaaaaaa`)
    let id1_hits: Vec<&MatchEvent> = block_hits.iter().filter(|e| e.id == PatternId(1)).collect();
    assert_eq!(id1_hits.len(), 1, "block_hits={block_hits:?}");
    // - id 2 must match `k=x9p2m7q4` (not exhausted by `k=aaaaaaaa`!)
    let id2_hits: Vec<&MatchEvent> = block_hits.iter().filter(|e| e.id == PatternId(2)).collect();
    assert_eq!(id2_hits.len(), 1, "block_hits={block_hits:?}");
    // - id 4 (logical on entropy-gated quiet id 3) must match once at `seg=q7W2eR9tY4uI`
    let id4_hits: Vec<&MatchEvent> = block_hits.iter().filter(|e| e.id == PatternId(4)).collect();
    assert_eq!(id4_hits.len(), 1, "block_hits={block_hits:?}");
    // - id 5 (literal with max_entropy <= 0.5) must match `aaaaaaaa` occurrences
    assert!(block_hits.iter().any(|e| e.id == PatternId(5)));

    let mut acc_ref = EntropyAccumulator::new();
    acc_ref.update(payload, false);
    assert_eq!(acc_block.counts(), acc_ref.counts());
    assert_eq!(acc_block.total_len(), acc_ref.total_len());

    // Streaming scan with 1B, 7B, and 64B chunk splits + DST2 compress/expand round-trip.
    let db_stream = Compiler::new()
        .compile_streaming(&patterns, SomHorizon::Large)
        .unwrap();
    let stream_bytes = db_stream.to_bytes().to_vec();
    let db_stream_rt = Database::<Streaming>::from_bytes(&stream_bytes).unwrap();
    for chunk_sz in [1usize, 7, 64] {
        let mut s_scratch = db_stream_rt.alloc_scratch();
        let mut stream = db_stream_rt.open_stream();
        let mut stream_hits = Vec::new();
        let mut acc_stream = EntropyAccumulator::new();
        for (i, chunk) in payload.chunks(chunk_sz).enumerate() {
            db_stream_rt
                .scan_stream_with_entropy(
                    &mut stream,
                    chunk,
                    &mut s_scratch,
                    &mut acc_stream,
                    false,
                    |ev| {
                        stream_hits.push(ev);
                        ScanControl::Continue
                    },
                )
                .unwrap();
            if i == 3 {
                let comp = stream.compress();
                stream = db_stream_rt.expand_stream(&comp).unwrap();
            }
        }
        db_stream_rt
            .close_stream(&mut stream, &mut s_scratch, |ev| {
                stream_hits.push(ev);
                ScanControl::Continue
            })
            .unwrap();
        assert_eq!(stream_hits, block_hits, "chunk_sz={chunk_sz} mismatch");
        assert_eq!(acc_stream.counts(), acc_ref.counts());
    }

    // Vectored scan parity.
    let db_vec: Database<Vectored> = Compiler::new().compile_vectored(&patterns).unwrap();
    let mut v_scratch = db_vec.alloc_scratch();
    let parts: Vec<&[u8]> = payload.chunks(13).collect();
    let mut vec_hits = Vec::new();
    db_vec
        .scan_vectored(&parts, &mut v_scratch, |ev| {
            vec_hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
    assert_eq!(vec_hits, block_hits);
}

#[test]
fn sync_complexity_caseless_swar_boundaries_and_isa_parity() {
    let host = host_platform();
    let mut levels = vec![SimdLevel::Scalar];
    if host.arch == Arch::X86_64 {
        for lvl in [
            SimdLevel::Sse42,
            SimdLevel::Avx2,
            SimdLevel::Avx512Bw,
            SimdLevel::Avx512Vbmi,
        ] {
            if lvl <= host.simd_level {
                levels.push(lvl);
            }
        }
    }

    // Exercise exact SWAR case-fold boundary bytes: '@'(0x40), 'A'(0x41), 'Z'(0x5A), '['(0x5B), 0xC1.
    let upper: Vec<u8> = b"@AZ[\\_\xC1HELLO_WORLD_TOKEN_1234567890_@AZ[\xC1!"
        .iter()
        .copied()
        .cycle()
        .take(4096)
        .collect();
    let lower: Vec<u8> = upper
        .iter()
        .map(|&b| if b.is_ascii_uppercase() { b + 32 } else { b })
        .collect();
    // Flip non-folding boundary bytes: '@' -> '`', '[' -> '{', 0xC1 -> 0xE1 must stay distinct!
    let mut flipped = lower.clone();
    for b in &mut flipped {
        if *b == b'@' {
            *b = b'`';
        } else if *b == b'[' {
            *b = b'{';
        } else if *b == 0xC1 {
            *b = 0xE1;
        }
    }

    let r_upper_ci = sync_structural_complexity_with_level(&upper, true, SimdLevel::Scalar);
    let r_lower_ci = sync_structural_complexity_with_level(&lower, true, SimdLevel::Scalar);
    assert_eq!(r_upper_ci.first_anchor_hash, r_lower_ci.first_anchor_hash);
    assert_eq!(
        r_upper_ci.distinct_sync_anchors,
        r_lower_ci.distinct_sync_anchors
    );
    assert_eq!(r_upper_ci.total_sync_anchors, r_lower_ci.total_sync_anchors);

    let r_flipped_ci = sync_structural_complexity_with_level(&flipped, true, SimdLevel::Scalar);
    assert_ne!(
        r_upper_ci.first_anchor_hash, r_flipped_ci.first_anchor_hash,
        "non-letter boundary bytes must NOT fold under caseless SWAR"
    );

    // Cross-ISA parity across random payload (triggers both exact <= 64 and HLL > 64 paths).
    let rand_64k = make_random(65536, 0x0F1E_2D3C_4B5A_6978);
    let base_rand = sync_structural_complexity_with_level(&rand_64k, false, SimdLevel::Scalar);
    for &lvl in &levels {
        assert_eq!(
            sync_structural_complexity_with_level(&upper, true, lvl),
            r_upper_ci,
            "caseless parity lvl={lvl:?}"
        );
        assert_eq!(
            sync_structural_complexity_with_level(&rand_64k, false, lvl),
            base_rand,
            "random 64K parity lvl={lvl:?}"
        );
    }
}

#[test]
fn q8_boundary_8271b_skewed_histogram_report_deliverer_parity() {
    let host = host_platform();
    let mut levels = vec![SimdLevel::Scalar];
    if host.arch == Arch::X86_64 {
        for lvl in [
            SimdLevel::Sse42,
            SimdLevel::Avx2,
            SimdLevel::Avx512Bw,
            SimdLevel::Avx512Vbmi,
        ] {
            if lvl <= host.simd_level {
                levels.push(lvl);
            }
        }
    }

    // Codex counterexample: 8,271B skewed payload (0x00 x 5211, 0x01..=0xFF x 12).
    // At min_q8 = 1001, Scalar rounds to 1000 (reject) while raw SIMD rounds to 1001 (accept).
    let mut payload = vec![0u8; 5211];
    for b in 1u8..=255 {
        payload.extend(std::iter::repeat_n(b, 12));
    }
    assert_eq!(payload.len(), 8271);

    let pats = [Pattern::literal(1, &[0xFF; 12], PatternFlags::empty())
        .with_ext(ExprExt::default().with_min_entropy(1001.0 / 256.0))];

    let run = |lvl: SimdLevel| -> Vec<MatchEvent> {
        let db = Compiler::new()
            .with_platform(Platform {
                arch: host.arch,
                simd_level: lvl,
            })
            .compile_block(&pats)
            .unwrap();
        let mut scratch = db.alloc_scratch();
        let mut hits = Vec::new();
        db.scan(&payload, &mut scratch, |ev| {
            hits.push(ev);
            ScanControl::Continue
        })
        .unwrap();
        hits
    };

    let base = run(SimdLevel::Scalar);
    for &lvl in &levels {
        assert_eq!(
            run(lvl),
            base,
            "Q8.8 8271B ReportDeliverer parity lvl={lvl:?}"
        );
    }
}
