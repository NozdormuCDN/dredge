use crate::common::{
    AlignedSlab, BytecodeBuilder, MmBitLayout, MmBitView, Offset, ReportId, SliceOffset,
};
use bytemuck::{Pod, Zeroable};
use indexmap::IndexMap;

const HASH_PRIME: u64 = 0x0B4E_0EF3_7BC3_2127;

#[derive(Clone, Debug)]
pub struct LiteralDef {
    pub bytes: Vec<u8>,
    pub caseless: bool,
    pub groups: u64,
    pub report_id: ReportId,
    pub ekey: u32,
    pub bucket: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ConfirmHeader {
    pub hash_key_mask: u64,
    pub buckets: SliceOffset<ConfirmBucket>,
    pub entries: SliceOffset<ConfirmEntry>,
    pub targets: SliceOffset<ConfirmTarget>,
    pub hash_shift: u8,
    pub hash_width: u8,
    pub pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ConfirmBucket {
    pub start: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ConfirmTarget {
    pub groups: u64,
    pub report_id: ReportId,
    pub ekey: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ConfirmEntry {
    pub groups: u64,
    pub bucket_bit: u64,
    pub and_msk: u64,
    pub expected_val: u64,
    pub prefix: SliceOffset<u8>,
    pub full_len: u32,
    pub report_id: ReportId,
    pub ekey: u32,
    pub target_start: u32,
    pub target_count: u16,
    pub caseless: u8,
    pub pad: [u8; 5],
}

#[derive(Clone, Copy)]
pub struct ConfirmView<'a> {
    pub raw_slab: &'a [u8],
    pub hash_key_mask: u64,
    pub hash_shift: u32,
    pub hash_width: usize,
    pub buckets: &'a [ConfirmBucket],
    pub entries: &'a [ConfirmEntry],
    pub targets: &'a [ConfirmTarget],
}

impl<'a> ConfirmView<'a> {
    #[inline]
    pub fn new(slab: &'a AlignedSlab, hdr: &ConfirmHeader) -> Self {
        Self {
            raw_slab: slab.as_bytes(),
            hash_key_mask: hdr.hash_key_mask,
            hash_shift: hdr.hash_shift as u32,
            hash_width: hdr.hash_width as usize,
            buckets: slab.get_slice(hdr.buckets).unwrap(),
            entries: slab.get_slice(hdr.entries).unwrap(),
            targets: slab.get_slice(hdr.targets).unwrap(),
        }
    }

    #[inline(always)]
    pub fn verify_raw_u64<F>(
        &self,
        raw_u64: u64,
        total_avail: usize,
        history: &[u8],
        buf: &[u8],
        end_pos: usize,
        active_buckets: u64,
        active_groups: &mut u64,
        exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
        last_ekey: &mut u32,
        on_hit: &mut F,
    ) -> bool
    where
        F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
    {
        let idx = ((raw_u64 & self.hash_key_mask).wrapping_mul(HASH_PRIME) >> self.hash_shift)
            as usize;
        let bucket = unsafe { *self.buckets.get_unchecked(idx) };
        if bucket.count == 0 {
            return true;
        }

        let start = bucket.start as usize;
        let end = start + (bucket.count as usize);
        for entry in &self.entries[start..end] {
            if (entry.bucket_bit & active_buckets) == 0 || (entry.groups & *active_groups) == 0 {
                continue;
            }
            if (raw_u64 & entry.and_msk) != entry.expected_val {
                continue;
            }
            let n_len = entry.full_len as usize;
            if total_avail < n_len {
                continue;
            }
            if n_len > 8 {
                let p_off = entry.prefix.raw_offset() as usize;
                let p_len = entry.prefix.len();
                let needle_prefix = &self.raw_slab[p_off..p_off + p_len];
                if end_pos >= 8 {
                    if !matches_cross_boundary(
                        history,
                        buf,
                        end_pos - 8,
                        needle_prefix,
                        entry.caseless != 0,
                    ) {
                        continue;
                    }
                } else {
                    if !matches_prefix_in_history(
                        history,
                        buf,
                        end_pos,
                        needle_prefix,
                        entry.caseless != 0,
                    ) {
                        continue;
                    }
                }
            }

            if entry.target_count <= 1 {
                let ekey = entry.ekey;
                if ekey != u32::MAX {
                    if *last_ekey == ekey {
                        continue;
                    }
                    if let Some((layout, ref ex_bytes)) = *exhausted
                        && MmBitView::new(layout, ex_bytes).contains(ekey)
                    {
                        *last_ekey = ekey;
                        continue;
                    }
                }
                let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
                if !on_hit(entry.report_id, end_pos, n_len, active_groups, ex_slice) {
                    return false;
                }
                if ekey != u32::MAX
                    && let Some((layout, ref ex_bytes)) = *exhausted
                    && MmBitView::new(layout, ex_bytes).contains(ekey)
                {
                    *last_ekey = ekey;
                }
            } else {
                let t_start = entry.target_start as usize;
                let t_end = t_start + (entry.target_count as usize);
                for tgt in &self.targets[t_start..t_end] {
                    if (tgt.groups & *active_groups) == 0 {
                        continue;
                    }
                    let ekey = tgt.ekey;
                    if ekey != u32::MAX {
                        if *last_ekey == ekey {
                            continue;
                        }
                        if let Some((layout, ref ex_bytes)) = *exhausted
                            && MmBitView::new(layout, ex_bytes).contains(ekey)
                        {
                            *last_ekey = ekey;
                            continue;
                        }
                    }
                    let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
                    if !on_hit(tgt.report_id, end_pos, n_len, active_groups, ex_slice) {
                        return false;
                    }
                    if ekey != u32::MAX
                        && let Some((layout, ref ex_bytes)) = *exhausted
                        && MmBitView::new(layout, ex_bytes).contains(ekey)
                    {
                        *last_ekey = ekey;
                    }
                }
            }
        }
        true
    }

    #[inline(always)]
    pub fn verify_at_end<F>(
        &self,
        history: &[u8],
        buf: &[u8],
        end_pos: usize,
        active_buckets: u64,
        active_groups: &mut u64,
        exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
        last_ekey: &mut u32,
        on_hit: &mut F,
    ) -> bool
    where
        F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
    {
        let (raw_u64, total_avail) = if end_pos >= 7 {
            let v = unsafe {
                (buf.as_ptr().add(end_pos - 7) as *const u64)
                    .read_unaligned()
                    .to_le()
            };
            (v, history.len() + end_pos + 1)
        } else {
            let avail = history.len() + end_pos + 1;
            if avail < self.hash_width {
                return true;
            }
            let take = avail.min(8);
            let mut v = 0u64;
            for k in 0..take {
                let b = byte_at_end_back(history, buf, end_pos, k);
                v |= (b as u64) << ((7 - k) * 8);
            }
            (v, avail)
        };

        self.verify_raw_u64(
            raw_u64,
            total_avail,
            history,
            buf,
            end_pos,
            active_buckets,
            active_groups,
            exhausted,
            last_ekey,
            on_hit,
        )
    }
}

#[inline(always)]
pub const fn fold_ascii_upper(b: u8) -> u8 {
    if b >= b'a' && b <= b'z' { b - 32 } else { b }
}

pub fn canonical_lit_key(bytes: &[u8], caseless: bool) -> (Vec<u8>, bool) {
    let has_alpha = bytes.iter().any(|b| b.is_ascii_alphabetic());
    let eff_ci = caseless && has_alpha;
    let norm = if eff_ci {
        bytes.iter().map(|&b| fold_ascii_upper(b)).collect()
    } else {
        bytes.to_vec()
    };
    (norm, eff_ci)
}

#[inline(always)]
pub fn byte_at_end_back(history: &[u8], buf: &[u8], end_pos: usize, back: usize) -> u8 {
    if end_pos >= back {
        buf[end_pos - back]
    } else {
        let hist_back = back - end_pos;
        history[history.len() - hist_back]
    }
}

fn compute_u64_tail_mask_val(bytes: &[u8], caseless: bool) -> (u64, u64) {
    let take = bytes.len().min(8);
    let mut and_msk = 0u64;
    let mut expected_val = 0u64;
    for k in 0..take {
        let b = bytes[bytes.len() - 1 - k];
        let (m, v) = if caseless && b.is_ascii_alphabetic() {
            (0xDFu64, (b & 0xDF) as u64)
        } else {
            (0xFFu64, b as u64)
        };
        let shift = (7 - k) * 8;
        and_msk |= m << shift;
        expected_val |= v << shift;
    }
    (and_msk, expected_val)
}

fn matches_prefix_in_history(
    history: &[u8],
    buf: &[u8],
    end_pos: usize,
    prefix: &[u8],
    caseless: bool,
) -> bool {
    let prefix_len = prefix.len();
    for (idx, &pb) in prefix.iter().enumerate() {
        let back = 8 + prefix_len - 1 - idx;
        let actual = byte_at_end_back(history, buf, end_pos, back);
        let ok = if caseless {
            fold_ascii_upper(actual) == fold_ascii_upper(pb)
        } else {
            actual == pb
        };
        if !ok {
            return false;
        }
    }
    true
}

pub fn compile_confirm(
    builder: &mut BytecodeBuilder,
    literals: &[LiteralDef],
) -> Offset<ConfirmHeader> {
    if literals.is_empty() {
        return builder.push_pod(&ConfirmHeader {
            hash_key_mask: 0,
            buckets: SliceOffset::empty(),
            entries: SliceOffset::empty(),
            targets: SliceOffset::empty(),
            hash_shift: 63,
            hash_width: 1,
            pad: [0; 6],
        });
    }

    let mut dedup_map: IndexMap<(Vec<u8>, bool, u8), Vec<&LiteralDef>> =
        IndexMap::with_capacity(literals.len());
    for lit in literals {
        let (norm, eff_ci) = canonical_lit_key(&lit.bytes, lit.caseless);
        dedup_map
            .entry((norm, eff_ci, lit.bucket))
            .or_default()
            .push(lit);
    }

    let min_len = literals.iter().map(|l| l.bytes.len()).min().unwrap_or(1);
    let hash_width = min_len.min(8);

    let mut hash_key_mask = !0u64;
    let mut prepared = Vec::with_capacity(dedup_map.len());
    for ((_, eff_ci, _), group) in dedup_map {
        let first = group[0];
        let (and_msk, expected_val) = compute_u64_tail_mask_val(&first.bytes, eff_ci);
        hash_key_mask &= and_msk;
        prepared.push((group, eff_ci, and_msk, expected_val));
    }

    let bucket_count = (prepared.len() * 4).max(32).next_power_of_two();
    let hash_shift = (64 - bucket_count.trailing_zeros()) as u8;

    let mut grouped: Vec<Vec<(Vec<&LiteralDef>, bool, u64, u64)>> =
        vec![Vec::new(); bucket_count];
    for (group, eff_ci, and_msk, expected_val) in prepared {
        let idx = ((expected_val & hash_key_mask).wrapping_mul(HASH_PRIME) >> (hash_shift as u32))
            as usize;
        grouped[idx].push((group, eff_ci, and_msk, expected_val));
    }

    let mut buckets = Vec::with_capacity(bucket_count);
    let mut entries = Vec::new();
    let mut targets = Vec::new();

    for slot in grouped {
        let start = entries.len() as u32;
        for (group, eff_ci, and_msk, expected_val) in slot {
            let first = group[0];
            let full_len = first.bytes.len();
            let prefix = if full_len > 8 {
                builder.push_slice(&first.bytes[..full_len - 8])
            } else {
                SliceOffset::empty()
            };
            let mut union_groups = 0u64;
            for item in &group {
                union_groups |= item.groups;
            }
            let (target_start, target_count, rep_id, ekey) = if group.len() == 1 {
                (0u32, 1u16, first.report_id, first.ekey)
            } else {
                let ts = targets.len() as u32;
                for item in &group {
                    targets.push(ConfirmTarget {
                        groups: item.groups,
                        report_id: item.report_id,
                        ekey: item.ekey,
                    });
                }
                (ts, group.len() as u16, first.report_id, u32::MAX)
            };
            entries.push(ConfirmEntry {
                groups: union_groups,
                bucket_bit: 1u64 << first.bucket,
                and_msk,
                expected_val,
                prefix,
                full_len: full_len as u32,
                report_id: rep_id,
                ekey,
                target_start,
                target_count,
                caseless: u8::from(eff_ci),
                pad: [0; 5],
            });
        }
        let count = (entries.len() as u32) - start;
        buckets.push(ConfirmBucket { start, count });
    }

    let buckets_off = builder.push_slice(&buckets);
    let entries_off = builder.push_slice(&entries);
    let targets_off = builder.push_slice(&targets);
    builder.push_pod(&ConfirmHeader {
        hash_key_mask,
        buckets: buckets_off,
        entries: entries_off,
        targets: targets_off,
        hash_shift,
        hash_width: hash_width as u8,
        pad: [0; 6],
    })
}

#[inline]
pub fn matches_cross_boundary(
    history: &[u8],
    buf: &[u8],
    end_pos: usize,
    needle: &[u8],
    caseless: bool,
) -> bool {
    let nlen = needle.len();
    if end_pos + 1 >= nlen {
        let cand = &buf[end_pos + 1 - nlen..=end_pos];
        return if caseless {
            cand.eq_ignore_ascii_case(needle)
        } else {
            cand == needle
        };
    }
    let avail = history.len() + end_pos + 1;
    if avail < nlen {
        return false;
    }
    let buf_part_len = end_pos + 1;
    let hist_part_len = nlen - buf_part_len;
    let hist_slice = &history[history.len() - hist_part_len..];
    let buf_slice = &buf[..buf_part_len];
    if caseless {
        hist_slice.eq_ignore_ascii_case(&needle[..hist_part_len])
            && buf_slice.eq_ignore_ascii_case(&needle[hist_part_len..])
    } else {
        hist_slice == &needle[..hist_part_len] && buf_slice == &needle[hist_part_len..]
    }
}
