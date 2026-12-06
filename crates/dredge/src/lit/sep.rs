use crate::common::{
    AlignedSlab, BytecodeBuilder, CharReach, MmBitLayout, MmBitView, Offset, ReportId, SimdLevel,
    SliceOffset,
};
use bytemuck::{Pod, Zeroable};
use dredge_simd::TruffleMask;
use smallvec::SmallVec;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SepEntry {
    pub truffle: TruffleMask,
    pub min_offset: u64,
    pub max_offset: u64,
    pub report_id: ReportId,
    pub ekey: u32,
    pub b0: u8,
    pub b1: u8,
    pub b2: u8,
    pub byte_count: u8,
    pub pad: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<SepEntry>() == 96);

impl SepEntry {
    pub fn from_single_byte(
        byte: u8,
        caseless: bool,
        min_offset: u64,
        max_offset: u64,
        report_id: ReportId,
        ekey: u32,
    ) -> Self {
        let reach = if caseless {
            CharReach::from_byte_caseless(byte)
        } else {
            CharReach::from_byte(byte)
        };
        Self::from_reach(reach, min_offset, max_offset, report_id, ekey)
    }

    pub fn from_reach(
        reach: CharReach,
        min_offset: u64,
        max_offset: u64,
        report_id: ReportId,
        ekey: u32,
    ) -> Self {
        let cnt = reach.count().min(255) as u8;
        let mut iter = reach.iter();
        let b0 = iter.next().unwrap_or(0);
        let b1 = iter.next().unwrap_or(0);
        let b2 = iter.next().unwrap_or(0);
        let truffle = if cnt >= 4 {
            TruffleMask::from_bits(&reach.0)
        } else {
            TruffleMask::zeroed()
        };
        Self {
            truffle,
            min_offset,
            max_offset,
            report_id,
            ekey,
            b0,
            b1,
            b2,
            byte_count: cnt,
            pad: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SepHeader {
    pub entries: SliceOffset<SepEntry>,
}

pub fn compile_sep(builder: &mut BytecodeBuilder, entries: &[SepEntry]) -> Offset<SepHeader> {
    let entries_off = builder.push_slice(entries);
    builder.push_pod(&SepHeader {
        entries: entries_off,
    })
}

#[inline]
pub fn collect_sep_hits(
    slab: &AlignedSlab,
    header: &SepHeader,
    base_offset: u64,
    buf: &[u8],
    exhausted: Option<(MmBitLayout, &[u8])>,
    level: SimdLevel,
    out: &mut SmallVec<[(usize, ReportId); 16]>,
) {
    out.clear();
    if buf.is_empty() {
        return;
    }
    let entries = slab.get_slice(header.entries).unwrap();
    let ex_view = exhausted.map(|(l, b)| MmBitView::new(l, b));
    let chunk_end_abs = base_offset + (buf.len() as u64);

    for entry in entries {
        if entry.byte_count == 0 {
            continue;
        }
        if entry.ekey != u32::MAX
            && let Some(ev) = ex_view
            && ev.contains(entry.ekey)
        {
            continue;
        }
        if entry.min_offset > chunk_end_abs || entry.max_offset <= base_offset {
            continue;
        }
        let start_rel = entry
            .min_offset
            .saturating_sub(1)
            .saturating_sub(base_offset) as usize;
        let end_rel = (entry.max_offset.saturating_sub(base_offset) as usize).min(buf.len());
        if start_rel >= end_rel {
            continue;
        }
        let search_slice = &buf[start_rel..end_rel];
        let found = match entry.byte_count {
            1 => memchr::memchr(entry.b0, search_slice),
            2 => memchr::memchr2(entry.b0, entry.b1, search_slice),
            3 => memchr::memchr3(entry.b0, entry.b1, entry.b2, search_slice),
            _ => entry.truffle.find(search_slice, level),
        };
        if let Some(rel) = found {
            out.push((start_rel + rel, entry.report_id));
        }
    }
    if out.len() > 1 {
        out.sort_unstable_by_key(|&(pos, rep)| (pos, rep.0));
    }
}
