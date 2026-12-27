use dredge::simd::{
    Arch, PackedPairMask, Platform, ShuftiMask, SimdLevel, TruffleMask, detect_flood_end,
    host_platform, select_rare_pair, vermicelli_find_byte, vermicelli_find_double,
    vermicelli_rfind_byte,
};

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

fn bitset_from_bytes(bytes: &[u8]) -> [u64; 4] {
    let mut bits = [0u64; 4];
    for &b in bytes {
        bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    bits
}

#[test]
fn rarity_selects_rare_bytes_over_common_ascii() {
    let (p1, p2) = select_rare_pair(b"the quick dredge", false);
    let chosen = [b"the quick dredge"[p1], b"the quick dredge"[p2]];
    assert!(chosen.contains(&b'q') || chosen.contains(&b'z'));
    assert!(p1 < p2);
}

#[test]
fn vermicelli_single_and_double_across_all_isa_levels() {
    let levels = available_levels();
    #[cfg(target_arch = "x86_64")]
    assert!(levels.len() >= 2);

    for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 195] {
        let mut buf = vec![b'.'; len];
        if len >= 3 {
            buf[len / 2] = b'K';
            if len / 2 + 1 < len {
                buf[len / 2 + 1] = b'v';
            }
        }
        for &lvl in &levels {
            let expected_1 = buf.iter().position(|&b| b.eq_ignore_ascii_case(&b'k'));
            let expected_r1 = buf.iter().rposition(|&b| b.eq_ignore_ascii_case(&b'k'));
            let expected_2 = buf
                .windows(2)
                .position(|w| w[0].eq_ignore_ascii_case(&b'k') && w[1].eq_ignore_ascii_case(&b'V'));

            assert_eq!(vermicelli_find_byte(&buf, b'k', true, lvl), expected_1);
            assert_eq!(vermicelli_rfind_byte(&buf, b'k', true, lvl), expected_r1);
            assert_eq!(
                vermicelli_find_double(&buf, b'k', b'V', true, lvl),
                expected_2
            );

            let expected_exact = buf.iter().position(|&b| b == b'K');
            assert_eq!(vermicelli_find_byte(&buf, b'K', false, lvl), expected_exact);
            assert_eq!(vermicelli_find_byte(&buf, b'k', false, lvl), None);
        }
    }
}

#[test]
fn packed_pair_matches_scalar_reference_across_alignments() {
    let levels = available_levels();
    let needle = b"http://dredge.internal/api";
    let mask_cs = PackedPairMask::new(needle, false);
    let mask_ci = PackedPairMask::new(needle, true);

    let mut arena = vec![b'a'; 420];
    let hit_pos = 137;
    arena[hit_pos..hit_pos + needle.len()].copy_from_slice(b"HTTP://DREDGE.INTERNAL/API");

    for start_align in 0..35 {
        let hay = &arena[start_align..];
        let rel_expected = hit_pos - start_align;
        for &lvl in &levels {
            assert_eq!(mask_cs.find_candidate(hay, lvl), None);
            let mut pos = 0usize;
            let mut found = false;
            while let Some(cand) = mask_ci.find_candidate(&hay[pos..], lvl) {
                let abs = pos + cand;
                if abs == rel_expected {
                    found = true;
                    break;
                }
                pos = abs + 1;
            }
            assert!(
                found,
                "missing CI candidate at level {lvl:?}, align {start_align}"
            );
        }
    }
}

#[test]
fn shufti_and_truffle_equivalence_across_all_isa_levels() {
    let levels = available_levels();
    let small_class = bitset_from_bytes(b"0123456789ABCDEFabcdef");
    let shufti = ShuftiMask::try_from_bits(&small_class).expect("hex class fits in shufti");
    let truffle_hex = TruffleMask::from_bits(&small_class);

    let mut dense_arbitrary = [0u64; 4];
    for b in (0..=255u8).step_by(9) {
        dense_arbitrary[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    let truffle_arb = TruffleMask::from_bits(&dense_arbitrary);

    for len in [1usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 140, 260] {
        for hit in [0, len / 3, len / 2, len - 1] {
            let mut buf = vec![b'_'; len];
            buf[hit] = b'f';
            for &lvl in &levels {
                assert_eq!(shufti.find(&buf, lvl), Some(hit));
                assert_eq!(shufti.rfind(&buf, lvl), Some(hit));
                assert_eq!(truffle_hex.find(&buf, lvl), Some(hit));
                assert_eq!(truffle_hex.rfind(&buf, lvl), Some(hit));
            }

            let mut high_buf = vec![1u8; len];
            high_buf[hit] = 189;
            for &lvl in &levels {
                assert_eq!(truffle_arb.find(&high_buf, lvl), Some(hit));
                assert_eq!(truffle_arb.rfind(&high_buf, lvl), Some(hit));
            }
        }
    }
}

#[test]
fn flood_detector_tracks_run_boundaries() {
    let levels = available_levels();
    let mut data = vec![b'x'; 220];
    data[0..5].copy_from_slice(b"hello");
    data[90] = b'X';
    data[185] = b'!';

    for &lvl in &levels {
        let end_cs = detect_flood_end(&data, 5, false, lvl);
        assert_eq!(end_cs, 90);
        let end_ci = detect_flood_end(&data, 5, true, lvl);
        assert_eq!(end_ci, 185);
    }

    // Long aligned flood test (> 256B exercises 4× ZMM aligned loop in flood_avx512).
    for start in 0..70usize {
        let mut long = vec![b'q'; 700];
        long[610] = b'Q';
        long[690] = b'!';
        for &lvl in &levels {
            assert_eq!(detect_flood_end(&long, start, false, lvl), 610);
            assert_eq!(detect_flood_end(&long, start, true, lvl), 690);
        }
    }

    let Platform { simd_level, .. } = host_platform();
    assert!(levels.contains(&simd_level));
}
