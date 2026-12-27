use bytemuck::{Pod, Zeroable};
use dredge::common::{
    AlignedSlab, ByteClassMap, BytecodeBuilder, CharReach, DatabaseError, DatabaseHeader,
    MmBitLayout, MmBitMut, MmBitView, ModeTag, Offset, ReportKind, ReportManager, SimdLevel,
    SliceOffset, SomMode, host_platform,
};
use dredge::syntax::{ExprExt, PatternFlags, PatternId, ValidationError};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct SampleNode {
    state_count: u32,
    table: SliceOffset<u16>,
}

#[test]
fn char_reach_algebra_and_byte_classes() {
    let mut digits = CharReach::from_range(b'0', b'9');
    assert_eq!(digits.count(), 10);
    assert!(digits.contains(b'5'));
    assert!(!digits.contains(b'a'));

    let letter_a = CharReach::from_byte_caseless(b'a');
    assert_eq!(letter_a.count(), 2);
    assert!(letter_a.contains(b'a'));
    assert!(letter_a.contains(b'A'));
    assert!(letter_a.is_caseless_pair());

    digits.merge(&letter_a);
    assert_eq!(digits.count(), 12);
    let collected: Vec<u8> = digits.iter().collect();
    assert_eq!(
        collected,
        vec![
            b'0', b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9', b'A', b'a'
        ]
    );

    let dot = CharReach::dot(false);
    assert_eq!(dot.count(), 255);
    assert!(!dot.contains(b'\n'));
    assert_eq!(CharReach::dot(true).count(), 256);

    let classes = ByteClassMap::from_reaches(&[
        CharReach::from_range(b'0', b'9'),
        CharReach::from_byte_caseless(b'a'),
        CharReach::from_byte(b'5'),
    ]);
    assert!(classes.alphabet_len() <= 6);
    assert!(classes.stride().is_power_of_two());
    assert_eq!(classes.classify(b'a'), classes.classify(b'A'));
    assert_eq!(classes.classify(b'0'), classes.classify(b'9'));
    assert_ne!(classes.classify(b'5'), classes.classify(b'0'));
    assert_ne!(classes.classify(b'z'), classes.classify(b'a'));
}

#[test]
fn mmbit_hierarchical_operations_across_scales() {
    for &bit_count in &[0u32, 1, 63, 64, 65, 4096, 4097, 70_000, 300_000] {
        let layout = MmBitLayout::new(bit_count);
        let mut backing = vec![0xFFu8; layout.byte_len()];
        {
            let mut mm = MmBitMut::new(layout, &mut backing);
            mm.clear_all();
            assert!(!mm.any());
            if bit_count > 0 {
                let probes: Vec<u32> = [
                    0,
                    bit_count / 3,
                    bit_count / 2,
                    bit_count.saturating_sub(2),
                    bit_count - 1,
                ]
                .into_iter()
                .filter(|&b| b < bit_count)
                .collect();

                for &p in &probes {
                    mm.set(p);
                    assert!(mm.contains(p));
                }
                assert!(mm.any());

                let mut expected = probes.clone();
                expected.sort_unstable();
                expected.dedup();
                let actual: Vec<u32> = mm.as_view().iter_ones().collect();
                assert_eq!(actual, expected);

                for &p in &expected {
                    assert!(mm.unset(p));
                    assert!(!mm.contains(p));
                    assert!(!mm.unset(p));
                }
                assert!(!mm.any());
            }
        }
        let view = MmBitView::new(layout, &backing);
        assert_eq!(view.iter_ones().count(), 0);
    }
}

#[test]
fn aligned_slab_zero_copy_and_crc_verification() {
    let platform = host_platform();
    let mut builder = BytecodeBuilder::new(ModeTag::Block, platform);
    let table_offset: SliceOffset<u16> = builder.push_slice(&[10u16, 20, 30, 40]);
    let root_offset: Offset<SampleNode> = builder.push_pod(&SampleNode {
        state_count: 4,
        table: table_offset,
    });
    let slab: AlignedSlab = builder.finish(root_offset.raw_offset());

    assert_eq!(slab.as_bytes().as_ptr() as usize % 64, 0);

    let serialized = slab.as_bytes().to_vec();
    let restored = AlignedSlab::from_serialized(&serialized, ModeTag::Block, platform).unwrap();
    assert_eq!(restored.as_bytes().as_ptr() as usize % 64, 0);

    let header: &DatabaseHeader = restored.header().unwrap();
    let node_off = Offset::<SampleNode>::from_raw(header.root_offset);
    let node = restored.get_pod(node_off).unwrap();
    assert_eq!(node.state_count, 4);
    let slice = restored.get_slice(node.table).unwrap();
    assert_eq!(slice, &[10u16, 20, 30, 40]);

    assert!(matches!(
        AlignedSlab::from_serialized(&serialized, ModeTag::Streaming, platform),
        Err(DatabaseError::ModeMismatch { .. })
    ));

    let mut corrupted = serialized.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0x55;
    assert!(matches!(
        AlignedSlab::from_serialized(&corrupted, ModeTag::Block, platform),
        Err(DatabaseError::ChecksumMismatch)
    ));
}

#[test]
fn expr_ext_and_report_manager_invariants() {
    let invalid_range = ExprExt {
        min_offset: Some(20),
        max_offset: Some(10),
        ..ExprExt::default()
    };
    assert_eq!(
        invalid_range.validate(),
        Err(ValidationError::MinOffsetExceedsMaxOffset)
    );

    let invalid_distance = ExprExt {
        edit_distance: Some(1),
        hamming_distance: Some(1),
        ..ExprExt::default()
    };
    assert_eq!(
        invalid_distance.validate(),
        Err(ValidationError::ConflictingApproximateModes)
    );

    let valid_ext = ExprExt {
        min_offset: Some(4),
        max_offset: Some(64),
        min_length: Some(8),
        edit_distance: Some(1),
        hamming_distance: None,
        min_entropy_q8: None,
        max_entropy_q8: None,
    };
    assert_eq!(valid_ext.validate(), Ok(()));

    let mut rm = ReportManager::new();
    let r1 = rm.register_external(
        PatternId(100),
        PatternFlags::SINGLEMATCH,
        Some(valid_ext),
        SomMode::None,
    );
    let r1_dup = rm.register_external(
        PatternId(100),
        PatternFlags::SINGLEMATCH,
        Some(valid_ext),
        SomMode::None,
    );
    assert_eq!(r1, r1_dup);
    assert_eq!(rm.exhaustion_key_count(), 1);

    let r2 = rm.register_external(PatternId(200), PatternFlags::QUIET, None, SomMode::Leftmost);
    assert_ne!(r1, r2);
    assert!(matches!(
        rm.get(r2).kind,
        ReportKind::External { quiet: true, .. }
    ));
    assert_eq!(rm.exhaustion_key_count(), 1);
}

#[test]
fn platform_detects_host_capabilities() {
    let p = host_platform();
    #[cfg(target_arch = "x86_64")]
    assert!(p.simd_level >= SimdLevel::Sse42 || p.simd_level == SimdLevel::Scalar);
}
