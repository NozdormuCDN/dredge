use crate::common::{
    AlignedSlab, BytecodeBuilder, MmBitLayout, MmBitView, Offset, ReportId, SimdLevel, SliceOffset,
};
use crate::lit::confirm::{LiteralDef, matches_cross_boundary};
use bytemuck::{Pod, Zeroable};
use dredge_simd::{PackedPairMask, vermicelli_find_byte};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct NoodleHeader {
    pub groups: u64,
    pub bytes: SliceOffset<u8>,
    pub report_id: ReportId,
    pub ekey: u32,
    pub caseless: u8,
    pub is_pair: u8,
    pub pad: [u8; 6],
    pub pair_mask: PackedPairMask,
}

pub fn compile_noodle(builder: &mut BytecodeBuilder, lit: &LiteralDef) -> Offset<NoodleHeader> {
    let bytes = builder.push_slice(&lit.bytes);
    let (is_pair, pair_mask) = if lit.bytes.len() >= 2 {
        (1u8, PackedPairMask::new(&lit.bytes, lit.caseless))
    } else {
        (0u8, PackedPairMask::zeroed())
    };
    builder.push_pod(&NoodleHeader {
        groups: lit.groups,
        bytes,
        report_id: lit.report_id,
        ekey: lit.ekey,
        caseless: u8::from(lit.caseless),
        is_pair,
        pad: [0; 6],
        pair_mask,
    })
}

pub fn exec_noodle<F>(
    slab: &AlignedSlab,
    header: &NoodleHeader,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    if (header.groups & *groups) == 0 || buf.is_empty() {
        return true;
    }
    if header.ekey != u32::MAX
        && let Some((layout, ref ex_bytes)) = *exhausted
        && MmBitView::new(layout, ex_bytes).contains(header.ekey)
    {
        return true;
    }

    let needle = slab.get_slice(header.bytes).unwrap();
    let nlen = needle.len();
    let caseless = header.caseless != 0;

    let mut fire = |end_pos: usize| -> (bool, bool) {
        if (header.groups & *groups) == 0 {
            return (true, true);
        }
        if header.ekey != u32::MAX
            && let Some((layout, ref ex_bytes)) = *exhausted
            && MmBitView::new(layout, ex_bytes).contains(header.ekey)
        {
            return (true, true);
        }
        let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
        let cont = on_hit(header.report_id, end_pos, nlen, groups, ex_slice);
        if !cont {
            return (false, true);
        }
        let stop_self = header.ekey != u32::MAX
            && exhausted
                .as_ref()
                .is_some_and(|(l, b)| MmBitView::new(*l, b).contains(header.ekey));
        (true, stop_self)
    };

    if nlen == 1 {
        let target = needle[0];
        let mut pos = 0usize;
        while pos < buf.len() {
            let Some(rel) = vermicelli_find_byte(&buf[pos..], target, caseless, level) else {
                break;
            };
            let hit_end = pos + rel;
            let (cont, stop_self) = fire(hit_end);
            if !cont {
                return false;
            }
            if stop_self {
                return true;
            }
            pos = hit_end + 1;
        }
        return true;
    }

    if !history.is_empty() {
        let cross_limit = (nlen - 1).min(buf.len());
        for end_pos in 0..cross_limit {
            if matches_cross_boundary(history, buf, end_pos, needle, caseless) {
                let (cont, stop_self) = fire(end_pos);
                if !cont {
                    return false;
                }
                if stop_self {
                    return true;
                }
            }
        }
    }

    if buf.len() < nlen {
        return true;
    }

    let mut start_pos = 0usize;
    while start_pos + nlen <= buf.len() {
        let Some(rel) = header.pair_mask.find_candidate(&buf[start_pos..], level) else {
            break;
        };
        let cand_start = start_pos + rel;
        let cand_end = cand_start + nlen - 1;
        let slice = &buf[cand_start..=cand_end];
        let matched = if caseless {
            slice.eq_ignore_ascii_case(needle)
        } else {
            slice == needle
        };
        if matched {
            let (cont, stop_self) = fire(cand_end);
            if !cont {
                return false;
            }
            if stop_self {
                return true;
            }
        }
        start_pos = cand_start + 1;
    }
    true
}
