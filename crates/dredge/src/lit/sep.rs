use crate::common::{AlignedSlab, BytecodeBuilder, MmBitLayout, MmBitView, Offset, ReportId, SliceOffset};
use bytemuck::{Pod, Zeroable};
use smallvec::SmallVec;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SepEntry {
    pub min_offset: u64,
    pub max_offset: u64,
    pub report_id: ReportId,
    pub ekey: u32,
    pub byte: u8,
    pub caseless: u8,
    pub pad: [u8; 6],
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
        let found = if entry.caseless != 0 && entry.byte.is_ascii_alphabetic() {
            memchr::memchr2(
                entry.byte.to_ascii_lowercase(),
                entry.byte.to_ascii_uppercase(),
                search_slice,
            )
        } else {
            memchr::memchr(entry.byte, search_slice)
        };
        if let Some(rel) = found {
            out.push((start_rel + rel, entry.report_id));
        }
    }
    if out.len() > 1 {
        out.sort_unstable_by_key(|&(pos, rep)| (pos, rep.0));
    }
}
