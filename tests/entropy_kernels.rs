use dredge::simd::entropy::{
    ASCII_CLASS_DIGIT, ASCII_CLASS_LOWER, ASCII_CLASS_UPPER, CrossFlowReplayDetector,
    CvmDistinctSketch, EntropyAccumulator, PacketProbeClass, ReplayVerdict, clamp_entropy_to_q8,
    encode_packet_feature_symbol, entropy_exceeds_threshold_with_level, entropy_f32_to_q8,
    entropy_profile_sampled_with_level, entropy_profile_with_level, entropy_q8_to_f32,
    expected_uniform_entropy, fast_log2_f32, find_window_entropy_above_with_level,
    find_window_entropy_below_with_level, probe_packet_entropy_with_level, shannon_entropy_slices,
    shannon_entropy_with_level, sliding_entropy_extrema_with_level,
};
use dredge::simd::{Arch, SimdLevel, host_platform};

fn available_levels() -> Vec<SimdLevel> {
    let host = host_platform();
    let mut out = vec![SimdLevel::Scalar];
    if host.arch == Arch::X86_64 {
        for lvl in [
            SimdLevel::Sse42,
            SimdLevel::Avx2,
            SimdLevel::Avx512Bw,
            SimdLevel::Avx512Vbmi,
        ] {
            if lvl <= host.simd_level {
                out.push(lvl);
            }
        }
    } else if host.arch == Arch::Aarch64 && host.simd_level >= SimdLevel::Neon {
        out.push(SimdLevel::Neon);
    }
    out
}

fn ref_shannon_f64(data: &[u8], caseless: bool) -> f64 {
    if data.len() <= 1 {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        let idx = if caseless && b.is_ascii_uppercase() {
            b + 32
        } else {
            b
        };
        counts[idx as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h.clamp(0.0, 8.0)
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn make_pseudo_random(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let v = xorshift64(&mut seed);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.truncate(len);
    out
}

#[test]
fn q8_rounding_and_fast_log2_accuracy() {
    assert_eq!(entropy_f32_to_q8(0.0), Some(0));
    assert_eq!(entropy_f32_to_q8(4.0), Some(1024));
    assert_eq!(entropy_f32_to_q8(8.0), Some(2048));
    assert_eq!(entropy_f32_to_q8(-0.1), None);
    assert_eq!(entropy_f32_to_q8(8.1), None);
    assert_eq!(entropy_f32_to_q8(f32::NAN), None);
    assert_eq!(entropy_q8_to_f32(1024), 4.0);
    assert_eq!(clamp_entropy_to_q8(3.999_999_5), 1024);
    assert_eq!(clamp_entropy_to_q8(8.5), 2048);
    assert_eq!(clamp_entropy_to_q8(-1.0), 0);

    for k in 0..=20 {
        let x = (1u64 << k) as f32;
        assert_eq!(fast_log2_f32(x), k as f32, "exact power of two 2^{k}");
    }
    for n in 1..=50_000usize {
        if n <= 1024 || n % 97 == 0 {
            let x = n as f32;
            let got = fast_log2_f32(x);
            let exp = x.log2();
            assert!((got - exp).abs() < 2e-6, "log2({n}): got {got}, exp {exp}");
        }
    }
}

#[test]
fn shannon_and_profile_exact_identities_and_isa_parity() {
    let levels = available_levels();
    #[cfg(target_arch = "x86_64")]
    assert!(levels.len() >= 2);

    // Special exact values.
    let empty: &[u8] = &[];
    let single = b"X";
    let homo = vec![b'A'; 4096];
    let perm: Vec<u8> = (0..=255u8).collect();
    let unique16 = b"0123456789abcdef";

    for &lvl in &levels {
        assert_eq!(shannon_entropy_with_level(empty, false, lvl), 0.0);
        assert_eq!(shannon_entropy_with_level(single, false, lvl), 0.0);
        assert_eq!(shannon_entropy_with_level(&homo, false, lvl), 0.0);

        let hp = entropy_profile_with_level(&homo, false, lvl);
        assert_eq!(hp.shannon_h0, 0.0);
        assert_eq!(hp.finite_sample_h0, 0.0);
        assert_eq!(hp.unique_bytes, 1);

        let pp = entropy_profile_with_level(&perm, false, lvl);
        assert!((pp.shannon_h0 - 8.0).abs() < 1e-5);
        assert!(pp.chi_square.abs() < 1e-3);
        assert_eq!(pp.unique_bytes, 256);
        assert!((pp.collision_h2 - 8.0).abs() < 1e-5);
        assert!((pp.min_entropy_hinf - 8.0).abs() < 1e-5);

        let u16p = entropy_profile_with_level(unique16, false, lvl);
        assert!((u16p.shannon_h0 - 4.0).abs() < 1e-5);
        assert_eq!(clamp_entropy_to_q8(u16p.shannon_h0), 1024);
    }

    // Multi-length & unaligned slices parity across all ISA levels vs f64 reference.
    let master = make_pseudo_random(8220, 0x1234_5678_9ABC_DEF0);
    let lengths = [
        0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 257, 1024, 8192,
    ];
    for align in 0..16 {
        for &len in &lengths {
            let slice = &master[align..align + len];
            let exp_cs = ref_shannon_f64(slice, false) as f32;
            let exp_ci = ref_shannon_f64(slice, true) as f32;
            let base_prof = entropy_profile_with_level(slice, false, SimdLevel::Scalar);

            for &lvl in &levels {
                let got_cs = shannon_entropy_with_level(slice, false, lvl);
                let got_ci = shannon_entropy_with_level(slice, true, lvl);
                assert!(
                    (got_cs - exp_cs).abs() < 1e-5,
                    "len={len} align={align} lvl={lvl:?}: cs {got_cs} vs {exp_cs}"
                );
                assert!(
                    (got_ci - exp_ci).abs() < 1e-5,
                    "len={len} align={align} lvl={lvl:?}: ci {got_ci} vs {exp_ci}"
                );
                let prof = entropy_profile_with_level(slice, false, lvl);
                assert!((prof.shannon_h0 - base_prof.shannon_h0).abs() < 1e-5);
                assert!((prof.finite_sample_h0 - base_prof.finite_sample_h0).abs() < 1e-5);
                assert!((prof.collision_h2 - base_prof.collision_h2).abs() < 1e-5);
                assert!((prof.min_entropy_hinf - base_prof.min_entropy_hinf).abs() < 1e-5);
                assert!((prof.chi_square - base_prof.chi_square).abs() < 1e-2);
                assert_eq!(prof.unique_bytes, base_prof.unique_bytes);
                assert_eq!(prof.ascii_class_mask, base_prof.ascii_class_mask);
            }

            // Cross-slice split equivalence.
            if len >= 2 {
                let mid = len / 3;
                let h_split = shannon_entropy_slices(
                    &slice[..mid],
                    &slice[mid..],
                    false,
                    host_platform().simd_level,
                );
                assert!((h_split - exp_cs).abs() < 1e-5);
            }
        }
    }

    // Short random base62 token should have high uniformity score despite small raw H_0.
    let token = b"x9K2mP7qL4wZ";
    let tok_prof = entropy_profile_with_level(token, false, host_platform().simd_level);
    assert!(tok_prof.shannon_h0 < 4.0);
    assert!(tok_prof.uniformity_score > 0.90);
    assert_eq!(
        tok_prof.ascii_class_mask & (ASCII_CLASS_LOWER | ASCII_CLASS_UPPER | ASCII_CLASS_DIGIT),
        ASCII_CLASS_LOWER | ASCII_CLASS_UPPER | ASCII_CLASS_DIGIT
    );
    assert!(expected_uniform_entropy(62, 12) > 3.0);

    // Long natural-language URL path has lower depth-1 transition entropy than a true random Base62 token.
    let url = b"/products/electronics/computers/laptops/gaming/series/model/details";
    const BASE62: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let rand_tok: Vec<u8> = (0..64)
        .map(|_| BASE62[(xorshift64(&mut seed) as usize) % BASE62.len()])
        .collect();
    let url_prof = entropy_profile_with_level(url, false, host_platform().simd_level);
    let rand_prof = entropy_profile_with_level(&rand_tok, false, host_platform().simd_level);
    assert!(
        rand_prof.class_cond_h1 > url_prof.class_cond_h1 + 0.5,
        "rand class_cond_h1={} vs url {}",
        rand_prof.class_cond_h1,
        url_prof.class_cond_h1
    );
}

#[test]
fn nibble_bound_sandwich_and_threshold_pruning() {
    let levels = available_levels();
    let samples: Vec<Vec<u8>> = vec![
        vec![b'A'; 512],
        b"GET /api/v1/items?page=2&sort=asc HTTP/1.1\r\nHost: example.com\r\n\r\n"
            .repeat(8)
            .to_vec(),
        make_pseudo_random(1024, 0xCAFE_BABE_1234_5678),
        (0..=255u8).cycle().take(1024).collect(),
    ];

    for data in &samples {
        for caseless in [false, true] {
            let exact = ref_shannon_f64(data, caseless) as f32;
            for &lvl in &levels {
                if !caseless {
                    let probe = probe_packet_entropy_with_level(data, 0, data.len(), lvl);
                    assert!(
                        probe.h0_lower_bound - 1e-4 <= exact
                            && exact <= probe.h0_upper_bound + 1e-4,
                        "bound violation: lb={} exact={} ub={}",
                        probe.h0_lower_bound,
                        exact,
                        probe.h0_upper_bound
                    );
                }
                for th in [0.5f32, 2.5, 4.0, 5.5, 6.8, 7.5, 7.95] {
                    if (exact - th).abs() < 1e-4 {
                        continue;
                    }
                    let got = entropy_exceeds_threshold_with_level(data, th, caseless, lvl);
                    assert_eq!(
                        got,
                        exact > th,
                        "threshold mismatch th={th} exact={exact} caseless={caseless} lvl={lvl:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn packet_probe_distinguishes_tls_midstream_ramp_xor_and_fake_tls() {
    let levels = available_levels();
    let true_random = make_pseudo_random(1460, 0xDEAD_BEEF_F00D_CAFE);

    // 1. Linear ramp 0x00..=0xFF: raw H_0 = 8.0, but Lag-1 XOR collapses to near 0!
    let ramp: Vec<u8> = (0..=255u8).cycle().take(1024).collect();

    // 2. 8-byte XOR-masked English text.
    let english = b"GET /index.html HTTP/1.1\r\nHost: www.example.com\r\nUser-Agent: Mozilla/5.0\r\nAccept: text/html\r\n\r\n".repeat(12);
    let key8 = [0x93u8, 0xE7, 0xC1, 0x5B, 0xA8, 0x3D, 0xF2, 0x84];
    let xor_masked: Vec<u8> = english
        .iter()
        .enumerate()
        .map(|(i, &b)| b ^ key8[i & 7])
        .collect();

    // 3. Valid TLS 1.2 AppData header (5B) + 8B explicit nonce + random ciphertext.
    let mut valid_tls_app = vec![0x17, 0x03, 0x03, 0x05, 0x00];
    valid_tls_app.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]);
    valid_tls_app.extend_from_slice(&true_random[..1280]);

    // 4. Fake TLS AppData header + linear ramp garbage.
    let mut fake_tls_app = vec![0x17, 0x03, 0x03, 0x02, 0x00];
    fake_tls_app.extend_from_slice(&[0x00; 8]);
    fake_tls_app.extend_from_slice(&ramp[..512]);

    // 5. Plaintext HTTP & TLS ClientHello-like header with ASCII SNI.
    let http_req =
        b"POST /api/login HTTP/1.1\r\nHost: auth.example.com\r\nContent-Length: 42\r\n\r\n";
    let mut tls_hs = vec![0x16, 0x03, 0x01, 0x01, 0x00];
    tls_hs.extend_from_slice(&[0x01, 0x00, 0x00, 0xFC, 0x03, 0x03]);
    tls_hs.extend_from_slice(b"example.internal.service.local");

    for &lvl in &levels {
        let p_rand = probe_packet_entropy_with_level(&true_random, 0, 256, lvl);
        assert_eq!(
            p_rand.probe_class,
            PacketProbeClass::MidStreamUniformCiphertext
        );

        let p_ramp = probe_packet_entropy_with_level(&ramp, 0, 256, lvl);
        assert!(
            p_ramp.min_xor_lag_h_upper < 0.05,
            "ramp min_xor_lag_h_upper={}",
            p_ramp.min_xor_lag_h_upper
        );
        assert_eq!(
            p_ramp.probe_class,
            PacketProbeClass::PseudoEncryptedRampOrXor
        );

        let p_xor = probe_packet_entropy_with_level(&xor_masked, 0, 256, lvl);
        assert_eq!(
            p_xor.probe_class,
            PacketProbeClass::PseudoEncryptedRampOrXor,
            "xor probe: {p_xor:?}"
        );

        let p_tls = probe_packet_entropy_with_level(&valid_tls_app, 13, 256, lvl);
        assert_eq!(p_tls.probe_class, PacketProbeClass::FramedTlsAppDataUniform);

        let p_fake = probe_packet_entropy_with_level(&fake_tls_app, 13, 256, lvl);
        assert_eq!(p_fake.probe_class, PacketProbeClass::FramedEncryptedSuspect);

        let p_http = probe_packet_entropy_with_level(http_req, 0, 256, lvl);
        assert_eq!(p_http.probe_class, PacketProbeClass::AsciiTextOrCommand);
        assert!(p_http.ascii_prefix_len >= 6);

        let p_hs = probe_packet_entropy_with_level(&tls_hs, 0, 256, lvl);
        assert_eq!(p_hs.probe_class, PacketProbeClass::FramedTlsHandshakeHeader);

        // Verify sampled head+tail profile catches high-entropy tail after benign prefix.
        let mut mixed = vec![b'A'; 1024];
        mixed.extend_from_slice(&true_random[..256]);
        let sampled = entropy_profile_sampled_with_level(&mixed, 0, 128, 128, false, lvl);
        assert!(sampled.shannon_h0 > 3.5);
    }
}

#[test]
fn sliding_window_extrema_and_early_stop() {
    let levels = available_levels();
    let mut payload = vec![b'A'; 65536];
    let rand_block = make_pseudo_random(128, 0x9988_7766_5544_3322);
    let inject_at = 65536;
    payload.extend_from_slice(&rand_block);
    payload.extend_from_slice(&vec![b'A'; 2048]);

    // Find exact brute-force maximum entropy window around injection site (swapping one duplicate byte
    // for the missing fill byte `'A'` at inject_at - 1 or inject_at + 1 can slightly beat inject_at!).
    let mut expected_max = 0.0f32;
    let mut expected_max_off = 0usize;
    let search_lo = inject_at - 128;
    let search_hi = inject_at + 128;
    for off in search_lo..=search_hi {
        let h = ref_shannon_f64(&payload[off..off + 128], false) as f32;
        if h > expected_max {
            expected_max = h;
            expected_max_off = off;
        }
    }

    for &lvl in &levels {
        let rep = sliding_entropy_extrema_with_level(&payload, 128, false, lvl).unwrap();
        assert_eq!(rep.min_h0, 0.0);
        assert!(
            (rep.max_h0 - expected_max).abs() < 1e-4,
            "max_h0={} expected={} at off={} vs {}",
            rep.max_h0,
            expected_max,
            rep.max_offset,
            expected_max_off
        );
        assert_eq!(rep.max_offset, expected_max_off);

        let above = find_window_entropy_above_with_level(&payload, 128, 5.5, false, lvl).unwrap();
        assert!(above.0 <= inject_at && above.0 + 128 > inject_at);
        assert!(above.1 > 5.5);

        let below = find_window_entropy_below_with_level(&payload, 128, 1.0, false, lvl).unwrap();
        assert_eq!(below.0, 0);
        assert_eq!(below.1, 0.0);
    }
}

#[test]
fn accumulator_jsd_cvm_and_replay_detector() {
    let lvl = host_platform().simd_level;

    // 1. JSD on unbalanced baseline (100k) vs same-distribution window (1k).
    let mut baseline = EntropyAccumulator::new();
    let mut current = EntropyAccumulator::new();
    let sym_http = encode_packet_feature_symbol(180, PacketProbeClass::AsciiTextOrCommand);
    let sym_tls_hdr = encode_packet_feature_symbol(1460, PacketProbeClass::FramedTlsAppDataUniform);
    let sym_tls_mid =
        encode_packet_feature_symbol(1460, PacketProbeClass::MidStreamUniformCiphertext);

    baseline.record_symbol_n(sym_http, 30_000);
    baseline.record_symbol_n(sym_tls_hdr, 20_000);
    baseline.record_symbol_n(sym_tls_mid, 50_000);

    current.record_symbol_n(sym_http, 300);
    current.record_symbol_n(sym_tls_hdr, 200);
    current.record_symbol_n(sym_tls_mid, 500);

    let same = current.js_divergence_with_level(&baseline, lvl);
    assert!(same.jsd < 0.01, "expected near-zero JSD, got {:?}", same);

    // Inject flood into MidStreamUniformCiphertext bucket.
    let mut flood = EntropyAccumulator::new();
    flood.record_symbol_n(sym_tls_mid, 9_500);
    flood.record_symbol_n(sym_http, 300);
    flood.record_symbol_n(sym_tls_hdr, 200);
    let shifted = flood.js_divergence_with_level(&baseline, lvl);
    assert!(shifted.jsd > 0.15, "expected high JSD, got {:?}", shifted);
    assert_eq!(shifted.top_surge_symbol, sym_tls_mid);
    assert!(shifted.top_surge_prob_delta > 0.40);

    // Scale decay preserves approximate distribution while halving counts.
    let mut decayed = baseline;
    decayed.scale_decay_with_level(1, lvl);
    assert_eq!(decayed.total_len(), 50_000);

    // 2. CVM distinct sketch.
    let mut cvm = CvmDistinctSketch::new(0x1234_5678);
    for i in 0..2000u64 {
        cvm.observe_u64(i);
        cvm.observe_u64(i); // duplicate must be idempotent
    }
    let est = cvm.estimate_distinct();
    assert!(
        (600.0..=5000.0).contains(&est),
        "CVM estimate out of band: {est}"
    );

    // 3. Cross-flow AEAD replay detector.
    let mut det = CrossFlowReplayDetector::new();
    assert_eq!(det.observe_anchor(0xABCD, 1001), ReplayVerdict::Fresh);
    assert_eq!(
        det.observe_anchor(0xABCD, 1001),
        ReplayVerdict::SameFlowRetransmit
    );
    assert_eq!(
        det.observe_anchor(0xABCD, 2002),
        ReplayVerdict::CrossFlowCollision { hit_count: 1 }
    );
    assert_eq!(
        det.observe_anchor(0xABCD, 3003),
        ReplayVerdict::CrossFlowCollision { hit_count: 2 }
    );
}

#[test]
fn vector_phase2_cross_isa_parity_and_boundaries() {
    let levels = available_levels();
    let master = make_pseudo_random(65536 + 16, 0x2468_ACE0_1357_9BDF);

    // Exhaustive 1..=64 plus 72, 128, 511, 512, 513, 4096, 65536.
    let mut lengths: Vec<usize> = (1..=64).collect();
    lengths.extend_from_slice(&[72, 128, 511, 512, 513, 4096, 65536]);

    for &len in &lengths {
        let slice = &master[..len];
        for caseless in [false, true] {
            let exp_h0 = ref_shannon_f64(slice, caseless) as f32;
            let base_prof = entropy_profile_with_level(slice, caseless, SimdLevel::Scalar);
            for &lvl in &levels {
                let got_h0 = shannon_entropy_with_level(slice, caseless, lvl);
                assert!(
                    (got_h0 - exp_h0).abs() < 1e-5,
                    "shannon len={len} caseless={caseless} lvl={lvl:?}: {got_h0} vs {exp_h0}"
                );
                let prof = entropy_profile_with_level(slice, caseless, lvl);
                assert!(
                    (prof.shannon_h0 - base_prof.shannon_h0).abs() < 1e-5,
                    "prof.shannon_h0 len={len} caseless={caseless} lvl={lvl:?}"
                );
                assert!(
                    (prof.class_cond_h1 - base_prof.class_cond_h1).abs() < 1e-5,
                    "class_cond_h1 len={len} caseless={caseless} lvl={lvl:?}: {} vs {}",
                    prof.class_cond_h1,
                    base_prof.class_cond_h1
                );
                assert!(
                    (prof.collision_h2 - base_prof.collision_h2).abs() < 1e-5,
                    "collision_h2 len={len} caseless={caseless} lvl={lvl:?}"
                );
                assert!(
                    (prof.min_entropy_hinf - base_prof.min_entropy_hinf).abs() < 1e-5,
                    "min_entropy_hinf len={len} caseless={caseless} lvl={lvl:?}"
                );
                assert_eq!(prof.unique_bytes, base_prof.unique_bytes);
                assert_eq!(prof.ascii_class_mask, base_prof.ascii_class_mask);
            }
        }

        // Exact packet probe parity across ISA levels (including lag diagnostics & ASCII class mask).
        let base_probe = probe_packet_entropy_with_level(slice, 0, len, SimdLevel::Scalar);
        for &lvl in &levels {
            let p = probe_packet_entropy_with_level(slice, 0, len, lvl);
            assert_eq!(
                p.probe_class, base_probe.probe_class,
                "len={len} lvl={lvl:?}"
            );
            assert_eq!(
                p.ascii_class_mask, base_probe.ascii_class_mask,
                "ascii_class_mask len={len} lvl={lvl:?}"
            );
            assert_eq!(p.ascii_prefix_len, base_probe.ascii_prefix_len);
            assert_eq!(p.max_ascii_run, base_probe.max_ascii_run);
            assert!((p.bits_per_byte - base_probe.bits_per_byte).abs() < 1e-5);
            assert!((p.nibble_h_hi - base_probe.nibble_h_hi).abs() < 1e-5);
            assert!((p.nibble_h_lo - base_probe.nibble_h_lo).abs() < 1e-5);
            assert!(
                (p.min_xor_lag_h_upper - base_probe.min_xor_lag_h_upper).abs() < 1e-5,
                "min_xor_lag len={len} lvl={lvl:?}: {} vs {}",
                p.min_xor_lag_h_upper,
                base_probe.min_xor_lag_h_upper
            );
        }
    }

    // Exhaustive single-byte ASCII class mask verification for all 256 byte values.
    for b in 0..=255u8 {
        let buf = [b; 128];
        let base_p = probe_packet_entropy_with_level(&buf, 0, 128, SimdLevel::Scalar);
        for &lvl in &levels {
            let p = probe_packet_entropy_with_level(&buf, 0, 128, lvl);
            assert_eq!(
                p.ascii_class_mask, base_p.ascii_class_mask,
                "byte 0x{b:02X} lvl={lvl:?}"
            );
            assert!((p.bits_per_byte - base_p.bits_per_byte).abs() < 1e-5);
        }
    }

    // Period-W sliding windows (`out_b == in_b` everywhere -> exercises SIMD sparse skip!).
    let unit: Vec<u8> = b"AbCdEf0123456789!@#$%^&*()_+-={}[]|:;<>,.?/~`\\\"".to_vec();
    let periodic: Vec<u8> = unit.iter().copied().cycle().take(4096).collect();
    for caseless in [false, true] {
        let w = unit.len();
        let base_rep =
            sliding_entropy_extrema_with_level(&periodic, w, caseless, SimdLevel::Scalar).unwrap();
        for &lvl in &levels {
            let rep = sliding_entropy_extrema_with_level(&periodic, w, caseless, lvl).unwrap();
            assert!((rep.min_h0 - base_rep.min_h0).abs() < 1e-5);
            assert!((rep.max_h0 - base_rep.max_h0).abs() < 1e-5);
            assert_eq!(rep.min_offset, base_rep.min_offset);
            assert_eq!(rep.max_offset, base_rep.max_offset);
            assert_eq!(
                find_window_entropy_above_with_level(&periodic, w, 7.5, caseless, lvl),
                find_window_entropy_above_with_level(
                    &periodic,
                    w,
                    7.5,
                    caseless,
                    SimdLevel::Scalar
                )
            );
            assert_eq!(
                find_window_entropy_below_with_level(&periodic, w, 1.0, caseless, lvl),
                find_window_entropy_below_with_level(
                    &periodic,
                    w,
                    1.0,
                    caseless,
                    SimdLevel::Scalar
                )
            );
        }
    }

    // Mixed sliding-window parity (both `<= 256` stack path and `> 256` heap path).
    let mixed = &master[..2048];
    for w in [32usize, 128, 256, 300] {
        for caseless in [false, true] {
            let base_rep =
                sliding_entropy_extrema_with_level(mixed, w, caseless, SimdLevel::Scalar).unwrap();
            let base_ab =
                find_window_entropy_above_with_level(mixed, w, 6.0, caseless, SimdLevel::Scalar);
            let base_bl =
                find_window_entropy_below_with_level(mixed, w, 7.8, caseless, SimdLevel::Scalar);
            for &lvl in &levels {
                let rep = sliding_entropy_extrema_with_level(mixed, w, caseless, lvl).unwrap();
                assert!((rep.min_h0 - base_rep.min_h0).abs() < 1e-5);
                assert!((rep.max_h0 - base_rep.max_h0).abs() < 1e-5);
                assert_eq!(rep.min_offset, base_rep.min_offset);
                assert_eq!(rep.max_offset, base_rep.max_offset);

                let ab = find_window_entropy_above_with_level(mixed, w, 6.0, caseless, lvl);
                assert_eq!(ab.map(|x| x.0), base_ab.map(|x| x.0));
                let bl = find_window_entropy_below_with_level(mixed, w, 7.8, caseless, lvl);
                assert_eq!(bl.map(|x| x.0), base_bl.map(|x| x.0));
            }
        }
    }

    // JSD cross-ISA parity and smallest-index tie-break verification.
    let mut acc_a = EntropyAccumulator::new();
    let mut acc_b = EntropyAccumulator::new();
    acc_a.update(&master[..4096], false);
    acc_b.update(&master[4096..8192], false);
    let base_jsd = acc_a.js_divergence_with_level(&acc_b, SimdLevel::Scalar);
    for &lvl in &levels {
        let got = acc_a.js_divergence_with_level(&acc_b, lvl);
        assert!(
            (got.jsd - base_jsd.jsd).abs() < 1e-5,
            "jsd lvl={lvl:?}: {} vs {}",
            got.jsd,
            base_jsd.jsd
        );
        assert!((got.current_h0 - base_jsd.current_h0).abs() < 1e-5);
        assert!((got.baseline_h0 - base_jsd.baseline_h0).abs() < 1e-5);
        assert_eq!(got.top_surge_symbol, base_jsd.top_surge_symbol);
        assert!((got.top_surge_prob_delta - base_jsd.top_surge_prob_delta).abs() < 1e-5);
    }

    let mut tie_p = EntropyAccumulator::new();
    let mut tie_q = EntropyAccumulator::new();
    tie_p.record_symbol_n(10, 50);
    tie_p.record_symbol_n(20, 50);
    tie_q.record_symbol_n(30, 100);
    for &lvl in &levels {
        let r = tie_p.js_divergence_with_level(&tie_q, lvl);
        assert_eq!(
            r.top_surge_symbol, 10,
            "tie-break must choose smallest index"
        );
    }
}

#[test]
fn phase3_parity_regressions_sliding_jsd_short_and_charset() {
    let levels = available_levels();

    // 1. Sliding homogeneous skip off-by-one regressions (`aaab` and `aaa` + 31 `'b'`).
    let mut case2 = vec![b'a', b'a', b'a'];
    case2.extend_from_slice(&[b'b'; 31]);
    for buf in [&b"aaab"[..], &case2[..]] {
        let base_ext =
            sliding_entropy_extrema_with_level(buf, 2, false, SimdLevel::Scalar).unwrap();
        let base_ab = find_window_entropy_above_with_level(buf, 2, 0.5, false, SimdLevel::Scalar);
        let base_bl = find_window_entropy_below_with_level(buf, 2, 0.5, false, SimdLevel::Scalar);
        assert_eq!(base_ext.max_h0, 1.0);
        assert_eq!(base_ext.max_offset, 2);
        assert_eq!(base_ab.map(|x| x.0), Some(2));
        for &lvl in &levels {
            let ext = sliding_entropy_extrema_with_level(buf, 2, false, lvl).unwrap();
            assert_eq!(ext.max_offset, base_ext.max_offset, "lvl={lvl:?}");
            assert_eq!(ext.min_offset, base_ext.min_offset, "lvl={lvl:?}");
            assert!((ext.max_h0 - base_ext.max_h0).abs() < 1e-5);
            assert_eq!(
                find_window_entropy_above_with_level(buf, 2, 0.5, false, lvl).map(|x| x.0),
                base_ab.map(|x| x.0)
            );
            assert_eq!(
                find_window_entropy_below_with_level(buf, 2, 0.5, false, lvl).map(|x| x.0),
                base_bl.map(|x| x.0)
            );
        }
    }

    // 2. Multi-stream sliding extrema parity on 8 KiB random + tie-breaking.
    let rand_8k = make_pseudo_random(8192, 0xCAFE_1234_5678_90AB);
    for w in [64usize, 128, 256, 300] {
        for caseless in [false, true] {
            let base = sliding_entropy_extrema_with_level(&rand_8k, w, caseless, SimdLevel::Scalar)
                .unwrap();
            for &lvl in &levels {
                let got = sliding_entropy_extrema_with_level(&rand_8k, w, caseless, lvl).unwrap();
                assert_eq!(
                    got.min_offset, base.min_offset,
                    "w={w} ci={caseless} lvl={lvl:?}"
                );
                assert_eq!(
                    got.max_offset, base.max_offset,
                    "w={w} ci={caseless} lvl={lvl:?}"
                );
                assert!((got.min_h0 - base.min_h0).abs() < 1e-5);
                assert!((got.max_h0 - base.max_h0).abs() < 1e-5);
            }
        }
    }

    // 3. Codex JSD `top_surge_symbol` counterexamples (small N=7 & large N>2^24).
    let mut p7 = EntropyAccumulator::new();
    let mut q7 = EntropyAccumulator::new();
    p7.record_symbol_n(0, 1);
    p7.record_symbol_n(1, 3);
    p7.record_symbol_n(2, 3);
    q7.record_symbol_n(1, 2);
    q7.record_symbol_n(2, 5);
    let base7 = p7.js_divergence_with_level(&q7, SimdLevel::Scalar);
    for &lvl in &levels {
        let got = p7.js_divergence_with_level(&q7, lvl);
        assert_eq!(
            got.top_surge_symbol, base7.top_surge_symbol,
            "N=7 lvl={lvl:?}"
        );
        assert!((got.jsd - base7.jsd).abs() < 1e-5);
    }

    let mut pbig = EntropyAccumulator::new();
    let mut qbig = EntropyAccumulator::new();
    pbig.record_symbol_n(0, 16_777_216);
    pbig.record_symbol_n(1, 16_777_217);
    qbig.record_symbol_n(0, 1);
    qbig.record_symbol_n(1, 1);
    let base_big = pbig.js_divergence_with_level(&qbig, SimdLevel::Scalar);
    for &lvl in &levels {
        let got = pbig.js_divergence_with_level(&qbig, lvl);
        assert_eq!(
            got.top_surge_symbol, base_big.top_surge_symbol,
            "N>2^24 lvl={lvl:?}"
        );
        assert!((got.jsd - base_big.jsd).abs() < 1e-5);
    }

    // 4. Short Shannon (`2..=32B`) with embedded 0x00, homogeneous exact 0.0, duplicates, unique.
    for len in 2..=32usize {
        let homo = vec![b'Z'; len];
        let mut with_zero = vec![0u8; len];
        with_zero[0] = b'A';
        if len >= 3 {
            with_zero[len - 1] = b'B';
        }
        let mut dup = vec![b'x'; len];
        for (i, b) in dup.iter_mut().enumerate() {
            *b = match i % 5 {
                0 => 0,
                1 => b'A',
                2 => b'a',
                3 => b'9',
                _ => 0xFF,
            };
        }
        for buf in [&homo[..], &with_zero[..], &dup[..]] {
            for caseless in [false, true] {
                let exp = ref_shannon_f64(buf, caseless) as f32;
                for &lvl in &levels {
                    let got = shannon_entropy_with_level(buf, caseless, lvl);
                    if buf == homo.as_slice() {
                        assert_eq!(got.to_bits(), 0, "homo len={len} lvl={lvl:?} got={got}");
                    } else {
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "short len={len} ci={caseless} lvl={lvl:?}: {got} vs {exp}"
                        );
                    }
                }
            }
        }
    }

    // 5. Charset fast upper bound boundary tests (`98` printable ASCII + `\t\n\r`).
    let mut text = b"GET /items?a=1&b=2\tHTTP/1.1\r\nHost: example.com\r\n\r\n".repeat(4);
    for th in [6.15f32, 6.18, 6.60, 6.62, 6.80] {
        for caseless in [false, true] {
            let exp = ref_shannon_f64(&text, caseless) as f32 > th;
            for &lvl in &levels {
                assert_eq!(
                    entropy_exceeds_threshold_with_level(&text, th, caseless, lvl),
                    exp,
                    "text th={th} ci={caseless} lvl={lvl:?}"
                );
            }
        }
    }
    // Non-text byte at start, middle, and end must immediately disable text fast-path.
    for pos in [0usize, text.len() / 2, text.len() - 1] {
        let orig = text[pos];
        text[pos] = 0xFF;
        for &lvl in &levels {
            let exp = ref_shannon_f64(&text, false) as f32 > 6.62;
            assert_eq!(
                entropy_exceeds_threshold_with_level(&text, 6.62, false, lvl),
                exp
            );
        }
        text[pos] = orig;
    }

    // 6. Probe fused GFNI path parity across lengths 16..=260 including 64, 128, 192, 256.
    let probe_master = make_pseudo_random(300, 0x3141_5926_5358_9793);
    for len in [
        16usize, 31, 32, 48, 63, 64, 65, 96, 127, 128, 129, 191, 192, 255, 256, 260,
    ] {
        let s = &probe_master[..len];
        let base_p = probe_packet_entropy_with_level(s, 0, len, SimdLevel::Scalar);
        for &lvl in &levels {
            let p = probe_packet_entropy_with_level(s, 0, len, lvl);
            assert_eq!(
                p.probe_class, base_p.probe_class,
                "probe len={len} lvl={lvl:?}"
            );
            assert_eq!(p.ascii_class_mask, base_p.ascii_class_mask);
            assert_eq!(p.ascii_prefix_len, base_p.ascii_prefix_len);
            assert_eq!(p.max_ascii_run, base_p.max_ascii_run);
            assert!((p.bits_per_byte - base_p.bits_per_byte).abs() < 1e-5);
            assert!((p.nibble_h_hi - base_p.nibble_h_hi).abs() < 1e-5);
            assert!((p.nibble_h_lo - base_p.nibble_h_lo).abs() < 1e-5);
            assert!((p.min_xor_lag_h_upper - base_p.min_xor_lag_h_upper).abs() < 1e-5);
        }
    }

    // 7. Exact 0.0 on homogeneous inputs across medium/long lengths and all levels,
    // plus explicit Avx512Vbmi clamping safety check on non-AVX512 hosts.
    let mut homo_check_lens: Vec<usize> = (33..=65).collect();
    homo_check_lens.extend_from_slice(&[128, 511, 512, 513, 1024]);
    for len in homo_check_lens {
        let homo = vec![b'Q'; len];
        for caseless in [false, true] {
            for &lvl in &levels {
                let h = shannon_entropy_with_level(&homo, caseless, lvl);
                assert_eq!(
                    h.to_bits(),
                    0,
                    "homo shannon len={len} ci={caseless} lvl={lvl:?} got={h}"
                );
                let prof = entropy_profile_with_level(&homo, caseless, lvl);
                assert_eq!(
                    prof.shannon_h0.to_bits(),
                    0,
                    "homo profile h0 len={len} ci={caseless} lvl={lvl:?} got={}",
                    prof.shannon_h0
                );
                assert_eq!(
                    prof.finite_sample_h0.to_bits(),
                    0,
                    "homo profile h_psi len={len} ci={caseless} lvl={lvl:?} got={}",
                    prof.finite_sample_h0
                );
            }
            // Explicit Avx512Vbmi call verifies effective_simd_level clamping prevents SIGILL.
            assert_eq!(
                shannon_entropy_with_level(&homo, caseless, SimdLevel::Avx512Vbmi).to_bits(),
                0
            );
            let prof_max = entropy_profile_with_level(&homo, caseless, SimdLevel::Avx512Vbmi);
            assert_eq!(prof_max.shannon_h0.to_bits(), 0);
            assert_eq!(prof_max.finite_sample_h0.to_bits(), 0);
        }
    }
    let _ = shannon_entropy_slices(
        &probe_master[..128],
        &probe_master[128..256],
        false,
        SimdLevel::Avx512Vbmi,
    );
    let _ = entropy_profile_sampled_with_level(
        &probe_master,
        0,
        128,
        128,
        false,
        SimdLevel::Avx512Vbmi,
    );
    let _ =
        find_window_entropy_above_with_level(&probe_master, 32, 6.0, false, SimdLevel::Avx512Vbmi);
    let _ =
        find_window_entropy_below_with_level(&probe_master, 32, 2.0, false, SimdLevel::Avx512Vbmi);

    // 8. Codex audit counterexamples:
    // (a) 8,271B skewed histogram (0x00 x 5211, 0x01..=0xFF x 12): Q8.8 + threshold parity.
    let mut skewed = vec![0u8; 5211];
    for b in 1u8..=255 {
        skewed.extend(std::iter::repeat_n(b, 12));
    }
    assert_eq!(skewed.len(), 8271);
    let scalar_skew_exceeds =
        entropy_exceeds_threshold_with_level(&skewed, 3.90824, false, SimdLevel::Scalar);
    for &lvl in &levels {
        assert_eq!(
            entropy_exceeds_threshold_with_level(&skewed, 3.90824, false, lvl),
            scalar_skew_exceeds,
            "skewed 8271B threshold parity lvl={lvl:?}"
        );
    }

    // (b) 40B 8-symbol sample: GFNI probe class must match Scalar bit-for-bit.
    let forty = [0u8, 1, 2, 3, 4, 5, 6, 7].repeat(5);
    let base_40 = probe_packet_entropy_with_level(&forty, 0, forty.len(), SimdLevel::Scalar);
    for &lvl in &levels {
        let p40 = probe_packet_entropy_with_level(&forty, 0, forty.len(), lvl);
        assert_eq!(
            p40.probe_class, base_40.probe_class,
            "40B probe class lvl={lvl:?}"
        );
        assert_eq!(
            p40.h0_upper_bound.to_bits(),
            base_40.h0_upper_bound.to_bits(),
            "40B h0_upper_bound bits lvl={lvl:?}"
        );
    }

    // (c) 8B single-window threshold parity ("aaaaaaab", W=8, th=0.54356444).
    let single_w = b"aaaaaaab";
    let base_ab =
        find_window_entropy_above_with_level(single_w, 8, 0.54356444, false, SimdLevel::Scalar);
    let base_bl =
        find_window_entropy_below_with_level(single_w, 8, 0.54356444, false, SimdLevel::Scalar);
    for &lvl in &levels {
        assert_eq!(
            find_window_entropy_above_with_level(single_w, 8, 0.54356444, false, lvl).is_some(),
            base_ab.is_some(),
            "8B above lvl={lvl:?}"
        );
        assert_eq!(
            find_window_entropy_below_with_level(single_w, 8, 0.54356444, false, lvl).is_some(),
            base_bl.is_some(),
            "8B below lvl={lvl:?}"
        );
    }

    // (d) Homogeneous sliding window (W=6 on 7B "aaaaaaa") must yield exact 0.0 and never > 0.0.
    let homo7 = b"aaaaaaa";
    for &lvl in &levels {
        let rep = sliding_entropy_extrema_with_level(homo7, 6, false, lvl).unwrap();
        assert_eq!(rep.min_h0.to_bits(), 0, "homo7 min_h0 lvl={lvl:?}");
        assert_eq!(rep.max_h0.to_bits(), 0, "homo7 max_h0 lvl={lvl:?}");
        assert_eq!(
            find_window_entropy_above_with_level(homo7, 6, 0.0, false, lvl),
            None,
            "homo7 above 0.0 lvl={lvl:?}"
        );
        let prof = entropy_profile_with_level(homo7, false, lvl);
        assert_eq!(
            prof.class_cond_h1.to_bits(),
            0,
            "homo7 class_cond_h1 lvl={lvl:?}"
        );
    }
}
