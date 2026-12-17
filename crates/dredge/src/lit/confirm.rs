use crate::common::{
    AlignedSlab, BytecodeBuilder, MmBitLayout, MmBitView, Offset, ReportId, SliceOffset,
};
use crate::lit::morphis::{MorphisMeta, MorphisView, build_morphis_u64, write_morphis_meta};
use crate::lit::ptrhash::{
    BUCKET_FN_LINEAR, PtrHashMeta, PtrHashView, build_ptrhash_u64, ptr_hash_u64, ptr_tag_u8,
    write_ptrhash_meta,
};
use bytemuck::{Pod, Zeroable};
use indexmap::IndexMap;

const CONFIRM_MODE_EMPTY: u8 = 0;
const CONFIRM_MODE_SMALL: u8 = 1;
const CONFIRM_MODE_PTRHASH_LINEAR: u8 = 2;
const CONFIRM_MODE_MORPHIS: u8 = 3;
const CONFIRM_MODE_PTRHASH_CUBIC: u8 = 4;
const CONFIRM_MODE_DIRECT_U16: u8 = 5;

const DIRECT_HASH_PRIME: u64 = 0x0B4E_0EF3_7BC3_2127;

#[inline(always)]
fn confirm_bloom_pair(hx: u64, word_mask: usize) -> (usize, u64) {
    let w_idx = ((hx >> 32) as usize) & word_mask;
    let b0 = (hx as u32) & 63;
    let b1 = ((hx >> 16) as u32) & 63;
    (w_idx, (1u64 << b0) | (1u64 << b1))
}

const ENTRY_CASELESS_BIT: u32 = 1u32 << 31;
const ENTRY_MULTI_TARGET_BIT: u32 = 1u32 << 30;
const ENTRY_LEN_MASK: u32 = 0x3FFF_FFFF;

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
    pub ptr_meta: PtrHashMeta,
    pub hash_key_mask: u64,
    pub bloom: SliceOffset<u64>,
    pub slot_tags: SliceOffset<u8>,
    pub slots: SliceOffset<ConfirmEntry>,
    pub overflow: SliceOffset<ConfirmEntry>,
    pub targets: SliceOffset<ConfirmTarget>,
    pub morphis_meta: Offset<MorphisMeta>,
    pub bloom_mask: u32,
    pub hash_width: u8,
    pub bucket_fn_kind: u8,
    pub mode: u8,
    pub pad: [u8; 5],
}

const _: () = assert!(core::mem::size_of::<ConfirmHeader>() == 96);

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
    pub and_msk: u64,
    pub expected_val: u64,
    pub bucket_bit: u32,
    pub prefix_off: u32,
    pub len_and_flags: u32,
    pub report_or_target: u32,
    pub ekey_or_tcount: u32,
    pub chain_start: u16,
    pub chain_len: u16,
}

const _: () = assert!(core::mem::size_of::<ConfirmEntry>() == 48);

#[inline(always)]
unsafe fn slice_from_slab<T: Pod>(raw_slab: &[u8], off: SliceOffset<T>) -> &[T] {
    let byte_off = off.raw_offset() as usize;
    let len = off.len();
    if len == 0 {
        return &[];
    }
    unsafe { core::slice::from_raw_parts(raw_slab.as_ptr().add(byte_off).cast::<T>(), len) }
}

#[derive(Clone, Copy)]
pub struct ConfirmView<'a> {
    pub slab: &'a AlignedSlab,
    pub raw_slab: &'a [u8],
    pub ptr_view: PtrHashView<'a>,
    pub hash_key_mask: u64,
    pub bloom_mask: usize,
    pub hash_width: usize,
    pub morphis_meta: Offset<MorphisMeta>,
    pub mode: u8,
    pub bloom: &'a [u64],
    pub slot_tags: &'a [u8],
    pub slots: &'a [ConfirmEntry],
    pub overflow: &'a [ConfirmEntry],
    pub targets: &'a [ConfirmTarget],
}

impl<'a> ConfirmView<'a> {
    #[inline(always)]
    pub fn new(slab: &'a AlignedSlab, hdr: &ConfirmHeader) -> Self {
        let raw_slab = slab.as_bytes();
        // SAFETY: `hdr` lives inside CRC-verified 64B-aligned `AlignedSlab` and all slice offsets
        // were emitted with proper `align_of::<T>()` by `BytecodeBuilder`.
        unsafe {
            Self {
                slab,
                raw_slab,
                ptr_view: PtrHashView::new_unchecked(raw_slab, &hdr.ptr_meta, hdr.bucket_fn_kind),
                hash_key_mask: hdr.hash_key_mask,
                bloom_mask: hdr.bloom_mask as usize,
                hash_width: hdr.hash_width as usize,
                morphis_meta: hdr.morphis_meta,
                mode: hdr.mode,
                bloom: slice_from_slab(raw_slab, hdr.bloom),
                slot_tags: slice_from_slab(raw_slab, hdr.slot_tags),
                slots: slice_from_slab(raw_slab, hdr.slots),
                overflow: slice_from_slab(raw_slab, hdr.overflow),
                targets: slice_from_slab(raw_slab, hdr.targets),
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn check_one_entry<F>(
        &self,
        entry: &ConfirmEntry,
        raw_u64: u64,
        total_avail: usize,
        history: &[u8],
        buf: &[u8],
        end_pos: usize,
        active_buckets_u32: u32,
        active_groups: &mut u64,
        exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
        last_ekey: &mut u32,
        on_hit: &mut F,
    ) -> bool
    where
        F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
    {
        if (entry.bucket_bit & active_buckets_u32) == 0 || (entry.groups & *active_groups) == 0 {
            return true;
        }
        if (raw_u64 & entry.and_msk) != entry.expected_val {
            return true;
        }
        let lf = entry.len_and_flags;
        let n_len = (lf & ENTRY_LEN_MASK) as usize;
        if total_avail < n_len {
            return true;
        }
        if n_len > 8 {
            let is_ci = (lf & ENTRY_CASELESS_BIT) != 0;
            let p_off = entry.prefix_off as usize;
            let p_len = n_len - 8;
            let needle_prefix = &self.raw_slab[p_off..p_off + p_len];
            let prefix_ok = if end_pos >= 8 {
                matches_cross_boundary(history, buf, end_pos - 8, needle_prefix, is_ci)
            } else {
                matches_prefix_in_history(history, buf, end_pos, needle_prefix, is_ci)
            };
            if !prefix_ok {
                return true;
            }
        }

        if (lf & ENTRY_MULTI_TARGET_BIT) == 0 {
            let ekey = entry.ekey_or_tcount;
            if ekey != u32::MAX {
                if *last_ekey == ekey {
                    return true;
                }
                if let Some((layout, ref ex_bytes)) = *exhausted
                    && MmBitView::new(layout, ex_bytes).contains(ekey)
                {
                    *last_ekey = ekey;
                    return true;
                }
            }
            let ex_slice = exhausted.as_mut().map(|(_, b)| &mut **b);
            if !on_hit(
                ReportId(entry.report_or_target),
                end_pos,
                n_len,
                active_groups,
                ex_slice,
            ) {
                return false;
            }
            if ekey != u32::MAX
                && let Some((layout, ref ex_bytes)) = *exhausted
                && MmBitView::new(layout, ex_bytes).contains(ekey)
            {
                *last_ekey = ekey;
            }
        } else {
            let t_start = entry.report_or_target as usize;
            let t_end = t_start + (entry.ekey_or_tcount as usize);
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
        true
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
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
        let active_b32 = active_buckets as u32;
        match self.mode {
            CONFIRM_MODE_DIRECT_U16 => {
                let h = ((raw_u64 & self.hash_key_mask).wrapping_mul(self.ptr_view.seed)
                    >> self.bloom_mask) as usize;
                let start_p1 = unsafe { *self.slot_tags.as_ptr().cast::<u16>().add(h) } as usize;
                if start_p1 == 0 {
                    return true;
                }
                let start = start_p1 - 1;
                let first = unsafe { &*self.slots.as_ptr().add(start) };
                if !self.check_one_entry(
                    first,
                    raw_u64,
                    total_avail,
                    history,
                    buf,
                    end_pos,
                    active_b32,
                    active_groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                let extra_cnt = first.chain_len as usize;
                if extra_cnt > 0 {
                    for i in 1..=extra_cnt {
                        let extra = unsafe { &*self.slots.as_ptr().add(start + i) };
                        if !self.check_one_entry(
                            extra,
                            raw_u64,
                            total_avail,
                            history,
                            buf,
                            end_pos,
                            active_b32,
                            active_groups,
                            exhausted,
                            last_ekey,
                            on_hit,
                        ) {
                            return false;
                        }
                    }
                }
                true
            }
            CONFIRM_MODE_PTRHASH_LINEAR | CONFIRM_MODE_PTRHASH_CUBIC => {
                let canon_key = raw_u64 & self.hash_key_mask;
                let hx = ptr_hash_u64(canon_key, self.ptr_view.seed);
                if self.bloom_mask != 0 {
                    let (w_idx, bmask) = confirm_bloom_pair(hx, self.bloom_mask);
                    if (unsafe { *self.bloom.get_unchecked(w_idx) } & bmask) != bmask {
                        return true;
                    }
                }
                let slot_idx = if self.mode == CONFIRM_MODE_PTRHASH_LINEAR {
                    self.ptr_view.index_with_hx_linear(hx)
                } else {
                    self.ptr_view.index_with_hx_cubic(hx)
                };
                debug_assert!(slot_idx < self.slot_tags.len());
                let tag = unsafe { *self.slot_tags.get_unchecked(slot_idx) };
                if tag != ptr_tag_u8(hx) {
                    return true;
                }
                let primary = unsafe { &*self.slots.as_ptr().add(slot_idx) };
                if !self.check_one_entry(
                    primary,
                    raw_u64,
                    total_avail,
                    history,
                    buf,
                    end_pos,
                    active_b32,
                    active_groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
                if primary.chain_len > 0 {
                    let c_start = primary.chain_start as usize;
                    let c_end = c_start + (primary.chain_len as usize);
                    for extra in &self.overflow[c_start..c_end] {
                        if !self.check_one_entry(
                            extra,
                            raw_u64,
                            total_avail,
                            history,
                            buf,
                            end_pos,
                            active_b32,
                            active_groups,
                            exhausted,
                            last_ekey,
                            on_hit,
                        ) {
                            return false;
                        }
                    }
                }
                true
            }
            CONFIRM_MODE_MORPHIS => self.verify_morphis(
                raw_u64,
                total_avail,
                history,
                buf,
                end_pos,
                active_b32,
                active_groups,
                exhausted,
                last_ekey,
                on_hit,
            ),
            CONFIRM_MODE_SMALL => {
                for entry in self.slots {
                    if !self.check_one_entry(
                        entry,
                        raw_u64,
                        total_avail,
                        history,
                        buf,
                        end_pos,
                        active_b32,
                        active_groups,
                        exhausted,
                        last_ekey,
                        on_hit,
                    ) {
                        return false;
                    }
                }
                true
            }
            _ => true,
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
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

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn verify_morphis<F>(
        &self,
        raw_u64: u64,
        total_avail: usize,
        history: &[u8],
        buf: &[u8],
        end_pos: usize,
        active_b32: u32,
        active_groups: &mut u64,
        exhausted: &mut Option<(MmBitLayout, &mut [u8])>,
        last_ekey: &mut u32,
        on_hit: &mut F,
    ) -> bool
    where
        F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
    {
        let canon_key = raw_u64 & self.hash_key_mask;
        let hx = ptr_hash_u64(canon_key, self.ptr_view.seed);
        if self.bloom_mask != 0 {
            let (w_idx, bmask) = confirm_bloom_pair(hx, self.bloom_mask);
            if (unsafe { *self.bloom.get_unchecked(w_idx) } & bmask) != bmask {
                return true;
            }
        }
        let mmeta = self.slab.get_pod(self.morphis_meta).unwrap();
        let mview = MorphisView::new(self.slab, mmeta);
        let slot_idx = mview.index_u64(canon_key);
        debug_assert!(slot_idx < self.slot_tags.len());
        let tag = unsafe { *self.slot_tags.get_unchecked(slot_idx) };
        if tag != ptr_tag_u8(hx) {
            return true;
        }
        let primary = unsafe { &*self.slots.as_ptr().add(slot_idx) };
        if !self.check_one_entry(
            primary,
            raw_u64,
            total_avail,
            history,
            buf,
            end_pos,
            active_b32,
            active_groups,
            exhausted,
            last_ekey,
            on_hit,
        ) {
            return false;
        }
        if primary.chain_len > 0 {
            let c_start = primary.chain_start as usize;
            let c_end = c_start + (primary.chain_len as usize);
            for extra in &self.overflow[c_start..c_end] {
                if !self.check_one_entry(
                    extra,
                    raw_u64,
                    total_avail,
                    history,
                    buf,
                    end_pos,
                    active_b32,
                    active_groups,
                    exhausted,
                    last_ekey,
                    on_hit,
                ) {
                    return false;
                }
            }
        }
        true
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

#[inline]
fn canonical_fold_mask(hash_width: usize) -> u64 {
    let mut mask = 0u64;
    for k in 0..hash_width.min(8) {
        mask |= 0xDFu64 << ((7 - k) * 8);
    }
    mask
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
            ptr_meta: PtrHashMeta::zeroed(),
            hash_key_mask: 0,
            bloom: SliceOffset::empty(),
            slot_tags: SliceOffset::empty(),
            slots: SliceOffset::empty(),
            overflow: SliceOffset::empty(),
            targets: SliceOffset::empty(),
            morphis_meta: Offset::null(),
            bloom_mask: 0,
            hash_width: 1,
            bucket_fn_kind: BUCKET_FN_LINEAR,
            mode: CONFIRM_MODE_EMPTY,
            pad: [0; 5],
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
    let hash_key_mask = canonical_fold_mask(hash_width);

    let mut targets = Vec::new();
    let mut all_entries = Vec::with_capacity(dedup_map.len());
    for ((_, eff_ci, _), group) in dedup_map {
        let first = group[0];
        let (and_msk, expected_val) = compute_u64_tail_mask_val(&first.bytes, eff_ci);
        let full_len = first.bytes.len();
        assert!(full_len <= ENTRY_LEN_MASK as usize);
        let prefix_off = if full_len > 8 {
            builder
                .push_slice(&first.bytes[..full_len - 8])
                .raw_offset()
        } else {
            0u32
        };
        let mut union_groups = 0u64;
        for item in &group {
            union_groups |= item.groups;
        }
        let mut len_and_flags = (full_len as u32) | if eff_ci { ENTRY_CASELESS_BIT } else { 0 };
        let (report_or_target, ekey_or_tcount) = if group.len() == 1 {
            (first.report_id.0, first.ekey)
        } else {
            len_and_flags |= ENTRY_MULTI_TARGET_BIT;
            let ts = targets.len() as u32;
            for item in &group {
                targets.push(ConfirmTarget {
                    groups: item.groups,
                    report_id: item.report_id,
                    ekey: item.ekey,
                });
            }
            (ts, group.len() as u32)
        };
        all_entries.push(ConfirmEntry {
            groups: union_groups,
            and_msk,
            expected_val,
            bucket_bit: 1u32 << first.bucket,
            prefix_off,
            len_and_flags,
            report_or_target,
            ekey_or_tcount,
            chain_start: 0,
            chain_len: 0,
        });
    }

    if all_entries.len() <= 4 {
        let slots_off = builder.push_slice(&all_entries);
        let targets_off = builder.push_slice(&targets);
        return builder.push_pod(&ConfirmHeader {
            ptr_meta: PtrHashMeta::zeroed(),
            hash_key_mask,
            bloom: SliceOffset::empty(),
            slot_tags: SliceOffset::empty(),
            slots: slots_off,
            overflow: SliceOffset::empty(),
            targets: targets_off,
            morphis_meta: Offset::null(),
            bloom_mask: 0,
            hash_width: hash_width as u8,
            bucket_fn_kind: BUCKET_FN_LINEAR,
            mode: CONFIRM_MODE_SMALL,
            pad: [0; 5],
        });
    }

    let mut key_groups: IndexMap<u64, Vec<ConfirmEntry>> =
        IndexMap::with_capacity(all_entries.len());
    for entry in all_entries {
        let canon_key = entry.expected_val & hash_key_mask;
        key_groups.entry(canon_key).or_default().push(entry);
    }

    if key_groups.len() <= 4 {
        let mut flat = Vec::new();
        for (_, grp) in key_groups {
            flat.extend(grp);
        }
        let slots_off = builder.push_slice(&flat);
        let targets_off = builder.push_slice(&targets);
        return builder.push_pod(&ConfirmHeader {
            ptr_meta: PtrHashMeta::zeroed(),
            hash_key_mask,
            bloom: SliceOffset::empty(),
            slot_tags: SliceOffset::empty(),
            slots: slots_off,
            overflow: SliceOffset::empty(),
            targets: targets_off,
            morphis_meta: Offset::null(),
            bloom_mask: 0,
            hash_width: hash_width as u8,
            bucket_fn_kind: BUCKET_FN_LINEAR,
            mode: CONFIRM_MODE_SMALL,
            pad: [0; 5],
        });
    }

    let unique_keys: Vec<u64> = key_groups.keys().copied().collect();
    if (builder.compact_mphf() || unique_keys.len() >= 100_000)
        && let Some(built) = build_morphis_u64(&unique_keys)
    {
        let num_slots = built.len();
        let use_bloom = unique_keys.len() >= 128;
        let (bloom_mask, mut bloom_words) = if use_bloom {
            let len = unique_keys
                .len()
                .saturating_mul(16)
                .div_ceil(64)
                .next_power_of_two()
                .max(2);
            (len - 1, vec![0u64; len])
        } else {
            (0usize, Vec::new())
        };
        let mut slot_tags = vec![0u8; num_slots];
        let mut slots = vec![
            ConfirmEntry {
                expected_val: u64::MAX,
                ..ConfirmEntry::zeroed()
            };
            num_slots
        ];
        let mut overflow = Vec::new();
        for ((canon_key, mut grp), &slot_u32) in key_groups.into_iter().zip(&built.key_slots) {
            let slot_i = slot_u32 as usize;
            let mut primary = grp.remove(0);
            if !grp.is_empty() {
                primary.chain_start =
                    u16::try_from(overflow.len()).expect("confirm overflow start exceeds u16");
                primary.chain_len = u16::try_from(grp.len()).expect("confirm chain exceeds u16");
                overflow.extend(grp);
            }
            let hx = ptr_hash_u64(canon_key, built.seed);
            if bloom_mask != 0 {
                let (bw_idx, bmask) = confirm_bloom_pair(hx, bloom_mask);
                bloom_words[bw_idx] |= bmask;
            }
            slot_tags[slot_i] = ptr_tag_u8(hx);
            slots[slot_i] = primary;
        }
        let mmeta = write_morphis_meta(builder, &built);
        let mmeta_off = builder.push_pod(&mmeta);
        let bloom_off = if bloom_words.is_empty() {
            SliceOffset::empty()
        } else {
            builder.push_slice(&bloom_words)
        };
        let tags_off = builder.push_aligned_bytes(8, &slot_tags);
        let slots_off = builder.push_slice(&slots);
        let overflow_off = builder.push_slice(&overflow);
        let targets_off = builder.push_slice(&targets);
        let mut dummy_ptr = PtrHashMeta::zeroed();
        dummy_ptr.seed = built.seed;
        return builder.push_pod(&ConfirmHeader {
            ptr_meta: dummy_ptr,
            hash_key_mask,
            bloom: bloom_off,
            slot_tags: tags_off,
            slots: slots_off,
            overflow: overflow_off,
            targets: targets_off,
            morphis_meta: mmeta_off,
            bloom_mask: bloom_mask as u32,
            hash_width: hash_width as u8,
            bucket_fn_kind: BUCKET_FN_LINEAR,
            mode: CONFIRM_MODE_MORPHIS,
            pad: [0; 5],
        });
    }

    let total_entries: usize = key_groups.values().map(Vec::len).sum();
    if !builder.compact_mphf()
        && unique_keys.len() <= 2048
        && total_entries > 0
        && total_entries < u16::MAX as usize
    {
        let mult = if unique_keys.len() <= 256 { 4 } else { 2 };
        let num_buckets = (unique_keys.len() * mult)
            .next_power_of_two()
            .clamp(16, 4096);
        let n_bits = num_buckets.trailing_zeros();
        let shift = 64 - n_bits;

        let mut bucket_lists: Vec<Vec<ConfirmEntry>> = vec![Vec::new(); num_buckets];
        for (canon_key, grp) in key_groups {
            let h = (canon_key.wrapping_mul(DIRECT_HASH_PRIME) >> shift) as usize;
            bucket_lists[h].extend(grp);
        }

        let mut direct_idx = vec![0u16; num_buckets];
        let mut flat_slots = Vec::with_capacity(total_entries);
        for (b, mut list) in bucket_lists.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let start = flat_slots.len();
            direct_idx[b] = (start + 1) as u16;
            let chain_len =
                u16::try_from(list.len() - 1).expect("direct confirm chain exceeds u16");
            list[0].chain_len = chain_len;
            flat_slots.extend(list);
        }

        let idx_off = builder.push_aligned_bytes(2, bytemuck::cast_slice(&direct_idx));
        let slots_off = builder.push_slice(&flat_slots);
        let targets_off = builder.push_slice(&targets);
        let mut direct_meta = PtrHashMeta::zeroed();
        direct_meta.seed = DIRECT_HASH_PRIME;
        return builder.push_pod(&ConfirmHeader {
            ptr_meta: direct_meta,
            hash_key_mask,
            bloom: SliceOffset::empty(),
            slot_tags: idx_off,
            slots: slots_off,
            overflow: SliceOffset::empty(),
            targets: targets_off,
            morphis_meta: Offset::null(),
            bloom_mask: shift,
            hash_width: hash_width as u8,
            bucket_fn_kind: BUCKET_FN_LINEAR,
            mode: CONFIRM_MODE_DIRECT_U16,
            pad: [0; 5],
        });
    }

    if let Some(built) = build_ptrhash_u64(&unique_keys) {
        let num_slots = built.num_slots as usize;
        let use_bloom = unique_keys.len() >= 128;
        let (bloom_mask, mut bloom_words) = if use_bloom {
            let len = unique_keys
                .len()
                .saturating_mul(16)
                .div_ceil(64)
                .next_power_of_two()
                .max(2);
            (len - 1, vec![0u64; len])
        } else {
            (0usize, Vec::new())
        };
        let mut slot_tags = vec![0u8; num_slots];
        let mut slots = vec![
            ConfirmEntry {
                expected_val: u64::MAX,
                ..ConfirmEntry::zeroed()
            };
            num_slots
        ];
        let mut overflow = Vec::new();
        for ((canon_key, mut grp), &slot_u32) in key_groups.into_iter().zip(&built.key_slots) {
            let slot_i = slot_u32 as usize;
            let mut primary = grp.remove(0);
            if !grp.is_empty() {
                primary.chain_start =
                    u16::try_from(overflow.len()).expect("confirm overflow start exceeds u16");
                primary.chain_len = u16::try_from(grp.len()).expect("confirm chain exceeds u16");
                overflow.extend(grp);
            }
            let hx = ptr_hash_u64(canon_key, built.seed);
            if bloom_mask != 0 {
                let (bw_idx, bmask) = confirm_bloom_pair(hx, bloom_mask);
                bloom_words[bw_idx] |= bmask;
            }
            slot_tags[slot_i] = ptr_tag_u8(hx);
            slots[slot_i] = primary;
        }
        let ptr_meta = write_ptrhash_meta(builder, &built);
        let bloom_off = if bloom_words.is_empty() {
            SliceOffset::empty()
        } else {
            builder.push_slice(&bloom_words)
        };
        let tags_off = builder.push_aligned_bytes(8, &slot_tags);
        let slots_off = builder.push_slice(&slots);
        let overflow_off = builder.push_slice(&overflow);
        let targets_off = builder.push_slice(&targets);
        let mode = if built.bucket_fn_kind == BUCKET_FN_LINEAR {
            CONFIRM_MODE_PTRHASH_LINEAR
        } else {
            CONFIRM_MODE_PTRHASH_CUBIC
        };
        return builder.push_pod(&ConfirmHeader {
            ptr_meta,
            hash_key_mask,
            bloom: bloom_off,
            slot_tags: tags_off,
            slots: slots_off,
            overflow: overflow_off,
            targets: targets_off,
            morphis_meta: Offset::null(),
            bloom_mask: bloom_mask as u32,
            hash_width: hash_width as u8,
            bucket_fn_kind: built.bucket_fn_kind,
            mode,
            pad: [0; 5],
        });
    }

    let mut flat = Vec::new();
    for (_, grp) in key_groups {
        flat.extend(grp);
    }
    let slots_off = builder.push_slice(&flat);
    let targets_off = builder.push_slice(&targets);
    builder.push_pod(&ConfirmHeader {
        ptr_meta: PtrHashMeta::zeroed(),
        hash_key_mask,
        bloom: SliceOffset::empty(),
        slot_tags: SliceOffset::empty(),
        slots: slots_off,
        overflow: SliceOffset::empty(),
        targets: targets_off,
        morphis_meta: Offset::null(),
        bloom_mask: 0,
        hash_width: hash_width as u8,
        bucket_fn_kind: BUCKET_FN_LINEAR,
        mode: CONFIRM_MODE_SMALL,
        pad: [0; 5],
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
