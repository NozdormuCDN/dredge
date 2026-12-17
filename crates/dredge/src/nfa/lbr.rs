use crate::common::{CharReach, ReportId, SimdLevel, SliceOffset};
use bytemuck::{Pod, Zeroable};
use dredge_simd::TruffleMask;
use regex_syntax::hir::{Class, Hir, HirKind, Look};

pub const MAX_CHAIN_STAGES: usize = 32;
pub const MAX_LIT_SET_BRANCHES: usize = 32;

pub const PACK_OLDEST_1B: u8 = 1;
pub const PACK_BITMAP_3B: u8 = 2;
pub const PACK_BITMAP_5B: u8 = 3;
pub const PACK_BITMAP_9B: u8 = 4;
pub const PACK_FULL: u8 = 5;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LbrGapSpec {
    pub inv_truffle: TruffleMask,
    pub reach: CharReach,
    pub min_rep: u32,
    pub max_rep: u32,
    pub holdback: u32,
    pub state_byte_off: u32,
    pub has_all_reach: u8,
    pub is_tail: u8,
    pub pack_kind: u8,
    pub pad: [u8; 13],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LbrChainHeader {
    pub downstream_groups: u64,
    pub gaps: SliceOffset<LbrGapSpec>,
    pub report_id: ReportId,
    pub packed_bytes: u16,
    pub lit_stage_count: u8,
    pub has_tail_gap: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LbrGapState {
    pub scanned_up_to: u64,
    pub starts: [u64; 32],
    pub len: u32,
    pub pad: u32,
}

impl LbrGapState {
    pub const fn empty() -> Self {
        Self {
            scanned_up_to: 0,
            starts: [0; 32],
            len: 0,
            pad: 0,
        }
    }
}

pub struct RawGapSpec {
    pub reach: CharReach,
    pub min_rep: u32,
    pub max_rep: u32,
    pub is_tail: bool,
}

pub struct ExtractedLbrSpec {
    pub start_anchored: bool,
    pub stages: Vec<Vec<Vec<u8>>>,
    pub gaps: Vec<RawGapSpec>,
    pub has_tail_gap: bool,
}

pub fn extract_const_lit_set(hir: &Hir, caseless_mode: bool) -> Option<Vec<Vec<u8>>> {
    extract_const_lit_set_with_limit(hir, caseless_mode, MAX_LIT_SET_BRANCHES)
}

pub fn extract_const_lit_set_with_limit(
    hir: &Hir,
    caseless_mode: bool,
    max_branches: usize,
) -> Option<Vec<Vec<u8>>> {
    let list = extract_const_lit_set_inner(hir, caseless_mode, max_branches)?;
    if list.is_empty() || list.iter().any(Vec::is_empty) {
        return None;
    }
    Some(list)
}

fn extract_const_lit_set_inner(
    hir: &Hir,
    caseless_mode: bool,
    max_branches: usize,
) -> Option<Vec<Vec<u8>>> {
    const MAX_TOTAL_LIT_BYTES: usize = 32_768;
    match hir.kind() {
        HirKind::Empty => Some(vec![Vec::new()]),
        HirKind::Literal(lit) => Some(vec![lit.0.to_vec()]),
        HirKind::Class(Class::Bytes(cls)) => {
            let mut choices: Vec<u8> = Vec::new();
            for rng in cls.ranges() {
                for b in rng.start()..=rng.end() {
                    let norm = if caseless_mode && b.is_ascii_uppercase() {
                        b + 32
                    } else {
                        b
                    };
                    if !choices.contains(&norm) {
                        choices.push(norm);
                        if choices.len() > max_branches {
                            return None;
                        }
                    }
                }
            }
            if choices.is_empty() {
                return None;
            }
            if caseless_mode {
                for &c in &choices {
                    if c.is_ascii_alphabetic() {
                        let lo = c.to_ascii_lowercase();
                        let hi = c.to_ascii_uppercase();
                        let has_lo = cls
                            .ranges()
                            .iter()
                            .any(|r| r.start() <= lo && lo <= r.end());
                        let has_hi = cls
                            .ranges()
                            .iter()
                            .any(|r| r.start() <= hi && hi <= r.end());
                        if !(has_lo && has_hi) {
                            return None;
                        }
                    }
                }
            }
            Some(choices.into_iter().map(|b| vec![b]).collect())
        }
        HirKind::Alternation(branches) => {
            let mut out = Vec::new();
            let mut total_bytes = 0usize;
            for br in branches {
                let sub = extract_const_lit_set_inner(br, caseless_mode, max_branches)?;
                if out.len() + sub.len() > max_branches {
                    return None;
                }
                for item in sub {
                    if !out.contains(&item) {
                        total_bytes += item.len();
                        if total_bytes > MAX_TOTAL_LIT_BYTES {
                            return None;
                        }
                        out.push(item);
                    }
                }
            }
            (!out.is_empty()).then_some(out)
        }
        HirKind::Concat(subs) => {
            let mut acc: Vec<Vec<u8>> = vec![Vec::new()];
            for s in subs {
                let part = extract_const_lit_set_inner(s, caseless_mode, max_branches)?;
                if acc.len().saturating_mul(part.len()) > max_branches {
                    return None;
                }
                let mut next = Vec::with_capacity(acc.len() * part.len());
                let mut total_bytes = 0usize;
                for prefix in &acc {
                    for suffix in &part {
                        let mut combined = Vec::with_capacity(prefix.len() + suffix.len());
                        combined.extend_from_slice(prefix);
                        combined.extend_from_slice(suffix);
                        if !next.contains(&combined) {
                            total_bytes += combined.len();
                            if total_bytes > MAX_TOTAL_LIT_BYTES {
                                return None;
                            }
                            next.push(combined);
                        }
                    }
                }
                acc = next;
            }
            (!acc.is_empty()).then_some(acc)
        }
        HirKind::Capture(cap) => extract_const_lit_set_inner(&cap.sub, caseless_mode, max_branches),
        HirKind::Repetition(rep) if rep.min >= 1 && rep.max == Some(rep.min) && rep.min <= 64 => {
            let sub = extract_const_lit_set_inner(&rep.sub, caseless_mode, max_branches)?;
            if sub.len() == 1 {
                let mut out = Vec::with_capacity(sub[0].len() * (rep.min as usize));
                for _ in 0..rep.min {
                    out.extend_from_slice(&sub[0]);
                }
                if out.len() > MAX_TOTAL_LIT_BYTES {
                    return None;
                }
                Some(vec![out])
            } else {
                let mut acc: Vec<Vec<u8>> = vec![Vec::new()];
                for _ in 0..rep.min {
                    if acc.len().saturating_mul(sub.len()) > max_branches {
                        return None;
                    }
                    let mut next = Vec::with_capacity(acc.len() * sub.len());
                    let mut total_bytes = 0usize;
                    for p in &acc {
                        for s in &sub {
                            let mut c = Vec::with_capacity(p.len() + s.len());
                            c.extend_from_slice(p);
                            c.extend_from_slice(s);
                            if !next.contains(&c) {
                                total_bytes += c.len();
                                if total_bytes > MAX_TOTAL_LIT_BYTES {
                                    return None;
                                }
                                next.push(c);
                            }
                        }
                    }
                    acc = next;
                }
                Some(acc)
            }
        }
        HirKind::Repetition(rep) if rep.max.is_some_and(|mx| mx >= rep.min && mx <= 8) => {
            let mx = rep.max.unwrap();
            let sub = extract_const_lit_set_inner(&rep.sub, caseless_mode, max_branches)?;
            let mut out: Vec<Vec<u8>> = Vec::new();
            let mut total_bytes = 0usize;
            let mut cur: Vec<Vec<u8>> = vec![Vec::new()];
            for k in 0..=mx {
                if k > 0 {
                    if cur.len().saturating_mul(sub.len()) > max_branches {
                        return None;
                    }
                    let mut next = Vec::with_capacity(cur.len() * sub.len());
                    for p in &cur {
                        for s in &sub {
                            let mut c = Vec::with_capacity(p.len() + s.len());
                            c.extend_from_slice(p);
                            c.extend_from_slice(s);
                            if !next.contains(&c) {
                                next.push(c);
                            }
                        }
                    }
                    cur = next;
                }
                if k >= rep.min {
                    if out.len() + cur.len() > max_branches {
                        return None;
                    }
                    for item in &cur {
                        if !out.contains(item) {
                            total_bytes += item.len();
                            if total_bytes > MAX_TOTAL_LIT_BYTES {
                                return None;
                            }
                            out.push(item.clone());
                        }
                    }
                }
            }
            (!out.is_empty()).then_some(out)
        }
        _ => None,
    }
}

pub fn extract_single_byte_reach(hir: &Hir) -> Option<CharReach> {
    match hir.kind() {
        HirKind::Literal(lit) if lit.0.len() == 1 => Some(CharReach::from_byte(lit.0[0])),
        HirKind::Class(Class::Bytes(cls)) => {
            let mut r = CharReach::empty();
            for rng in cls.ranges() {
                r |= CharReach::from_range(rng.start(), rng.end());
            }
            (!r.is_empty()).then_some(r)
        }
        HirKind::Capture(cap) => extract_single_byte_reach(&cap.sub),
        HirKind::Alternation(branches) if !branches.is_empty() => {
            let mut r = CharReach::empty();
            for br in branches {
                r |= extract_single_byte_reach(br)?;
            }
            (!r.is_empty()).then_some(r)
        }
        _ => None,
    }
}

fn extract_gap_elem(hir: &Hir) -> Option<(CharReach, u32, u32)> {
    match hir.kind() {
        HirKind::Capture(c) => extract_gap_elem(&c.sub),
        HirKind::Repetition(rep) => {
            let reach = extract_single_byte_reach(&rep.sub)?;
            let max_v = rep.max.unwrap_or(u32::MAX);
            if max_v == 0 {
                return None;
            }
            Some((reach, rep.min, max_v))
        }
        _ => None,
    }
}

pub fn coalesce_lit_prefix(
    subs: &[Hir],
    start: usize,
    caseless_mode: bool,
) -> Option<(Vec<Vec<u8>>, usize)> {
    coalesce_lit_prefix_with_limit(subs, start, caseless_mode, MAX_LIT_SET_BRANCHES)
}

pub fn coalesce_lit_prefix_with_limit(
    subs: &[Hir],
    start: usize,
    caseless_mode: bool,
    max_branches: usize,
) -> Option<(Vec<Vec<u8>>, usize)> {
    let mut acc: Vec<Vec<u8>> = vec![Vec::new()];
    let mut cursor = start;
    while cursor < subs.len() {
        let Some(part) =
            extract_const_lit_set_with_limit(&subs[cursor], caseless_mode, max_branches)
        else {
            break;
        };
        if acc.len().saturating_mul(part.len()) > max_branches {
            break;
        }
        let mut next = Vec::with_capacity(acc.len() * part.len());
        for p in &acc {
            for s in &part {
                let mut c = Vec::with_capacity(p.len() + s.len());
                c.extend_from_slice(p);
                c.extend_from_slice(s);
                if !next.contains(&c) {
                    next.push(c);
                }
            }
        }
        acc = next;
        cursor += 1;
    }
    if cursor == start {
        return None;
    }
    acc.retain(|v| !v.is_empty());
    if acc.is_empty() {
        return None;
    }
    Some((acc, cursor))
}

fn flatten_concat_captures(hir: &Hir, out: &mut Vec<Hir>) {
    match hir.kind() {
        HirKind::Capture(c) => flatten_concat_captures(&c.sub, out),
        HirKind::Concat(subs) => {
            for s in subs {
                flatten_concat_captures(s, out);
            }
        }
        HirKind::Empty => {}
        _ => out.push(hir.clone()),
    }
}

pub fn try_extract_lbr_chain(hir: &Hir, caseless_mode: bool) -> Option<ExtractedLbrSpec> {
    let mut flat = Vec::new();
    flatten_concat_captures(hir, &mut flat);
    if flat.is_empty() {
        return None;
    }
    let subs = flat.as_slice();

    let mut idx = 0usize;
    let start_anchored = if matches!(subs[0].kind(), HirKind::Look(Look::Start)) {
        idx += 1;
        true
    } else {
        false
    };
    if idx >= subs.len() {
        return None;
    }
    if subs[idx..].iter().any(has_any_look_inner) {
        return None;
    }

    let (first_stage, next_idx) = coalesce_lit_prefix(subs, idx, caseless_mode)?;
    idx = next_idx;

    let mut stages = vec![first_stage];
    let mut gaps: Vec<RawGapSpec> = Vec::new();
    let mut has_tail_gap = false;

    while idx < subs.len() {
        let (reach, mut min_rep, mut max_rep) = extract_gap_elem(&subs[idx])?;
        idx += 1;
        while idx < subs.len() {
            if let Some((r2, mn2, mx2)) = extract_gap_elem(&subs[idx])
                && r2 == reach
            {
                min_rep = min_rep.saturating_add(mn2);
                max_rep = if max_rep == u32::MAX || mx2 == u32::MAX {
                    u32::MAX
                } else {
                    max_rep.saturating_add(mx2)
                };
                idx += 1;
            } else {
                break;
            }
        }

        if idx == subs.len() {
            if min_rep == 0 || max_rep > min_rep.saturating_add(1024) {
                return None;
            }
            gaps.push(RawGapSpec {
                reach,
                min_rep,
                max_rep,
                is_tail: true,
            });
            has_tail_gap = true;
            break;
        }

        if stages.len() >= MAX_CHAIN_STAGES {
            return None;
        }
        let (next_stage, after_lit) = coalesce_lit_prefix(subs, idx, caseless_mode)?;
        gaps.push(RawGapSpec {
            reach,
            min_rep,
            max_rep,
            is_tail: false,
        });
        stages.push(next_stage);
        idx = after_lit;
    }

    if gaps.is_empty() && !start_anchored {
        return None;
    }

    let min_allowed_floating = if stages.len() <= 2 { 2usize } else { 3usize };
    for (s_idx, st) in stages.iter().enumerate() {
        let min_l = st.iter().map(|b| b.len()).min().unwrap_or(0);
        if s_idx == 0 && start_anchored {
            if min_l < 1 {
                return None;
            }
        } else {
            if min_l < min_allowed_floating {
                return None;
            }
            if s_idx > 0
                && min_l == 2
                && st.iter().any(|lit| {
                    lit.len() == 2
                        && lit
                            .iter()
                            .any(|&c| matches!(c, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0xFF))
                })
            {
                return None;
            }
        }
    }

    Some(ExtractedLbrSpec {
        start_anchored,
        stages,
        gaps,
        has_tail_gap,
    })
}

fn has_any_look_inner(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Look(_) => true,
        HirKind::Capture(c) => has_any_look_inner(&c.sub),
        HirKind::Repetition(r) => has_any_look_inner(&r.sub),
        HirKind::Concat(subs) | HirKind::Alternation(subs) => subs.iter().any(has_any_look_inner),
        _ => false,
    }
}

pub fn make_gap_spec_packed(
    raw: &RawGapSpec,
    next_stage_lits: Option<&[Vec<u8>]>,
    caseless: bool,
    stream_cursor: &mut u32,
) -> (LbrGapSpec, u32) {
    let inv = !raw.reach;
    let has_all_reach = u8::from(inv.is_empty());
    let inv_truffle = TruffleMask::from_bits(&inv.0);

    if raw.is_tail {
        let state_byte_off = *stream_cursor;
        *stream_cursor += core::mem::size_of::<LbrGapState>() as u32;
        return (
            LbrGapSpec {
                inv_truffle,
                reach: raw.reach,
                min_rep: raw.min_rep,
                max_rep: raw.max_rep,
                holdback: 0,
                state_byte_off,
                has_all_reach,
                is_tail: 1,
                pack_kind: PACK_FULL,
                pad: [0; 13],
            },
            0,
        );
    }

    let next_lits = next_stage_lits.unwrap_or(&[]);
    let max_next_len = next_lits.iter().map(|b| b.len() as u32).max().unwrap_or(0);
    let all_next_in_reach = has_all_reach != 0
        || next_lits.iter().all(|lit| {
            lit.iter().all(|&b| {
                raw.reach.contains(b)
                    && (!caseless || !b.is_ascii_alphabetic() || raw.reach.contains(b ^ 0x20))
            })
        });

    if raw.max_rep == u32::MAX
        && all_next_in_reach
        && (raw.min_rep as u64) + (max_next_len as u64) <= 250
    {
        let state_byte_off = *stream_cursor;
        *stream_cursor += 1;
        return (
            LbrGapSpec {
                inv_truffle,
                reach: raw.reach,
                min_rep: raw.min_rep,
                max_rep: raw.max_rep,
                holdback: 0,
                state_byte_off,
                has_all_reach,
                is_tail: 0,
                pack_kind: PACK_OLDEST_1B,
                pad: [0; 13],
            },
            max_next_len,
        );
    }

    let holdback = max_next_len;
    let span = (raw.max_rep as u64).saturating_add(holdback as u64);
    if raw.max_rep < u32::MAX && span <= 63 {
        let (pack_kind, bytes) = if span <= 15 {
            (PACK_BITMAP_3B, 3u32)
        } else if span <= 31 {
            (PACK_BITMAP_5B, 5u32)
        } else {
            (PACK_BITMAP_9B, 9u32)
        };
        let state_byte_off = *stream_cursor;
        *stream_cursor += bytes;
        return (
            LbrGapSpec {
                inv_truffle,
                reach: raw.reach,
                min_rep: raw.min_rep,
                max_rep: raw.max_rep,
                holdback,
                state_byte_off,
                has_all_reach,
                is_tail: 0,
                pack_kind,
                pad: [0; 13],
            },
            holdback + 2,
        );
    }

    let state_byte_off = *stream_cursor;
    *stream_cursor += core::mem::size_of::<LbrGapState>() as u32;
    (
        LbrGapSpec {
            inv_truffle,
            reach: raw.reach,
            min_rep: raw.min_rep,
            max_rep: raw.max_rep,
            holdback,
            state_byte_off,
            has_all_reach,
            is_tail: 0,
            pack_kind: PACK_FULL,
            pad: [0; 13],
        },
        holdback + 2,
    )
}

#[inline]
pub fn unpack_gap_state(spec: &LbrGapSpec, state_buf: &[u8], base_offset: u64) -> LbrGapState {
    let off = spec.state_byte_off as usize;
    match spec.pack_kind {
        PACK_OLDEST_1B => {
            let v = state_buf[off];
            let mut st = LbrGapState::empty();
            st.scanned_up_to = base_offset;
            if v != 0 {
                st.starts[0] = base_offset.saturating_sub((v - 1) as u64);
                st.len = 1;
            }
            st
        }
        PACK_BITMAP_3B | PACK_BITMAP_5B | PACK_BITMAP_9B => {
            let (bmap, unscanned) = match spec.pack_kind {
                PACK_BITMAP_3B => (
                    u16::from_le_bytes(state_buf[off..off + 2].try_into().unwrap()) as u64,
                    state_buf[off + 2] as u64,
                ),
                PACK_BITMAP_5B => (
                    u32::from_le_bytes(state_buf[off..off + 4].try_into().unwrap()) as u64,
                    state_buf[off + 4] as u64,
                ),
                _ => (
                    u64::from_le_bytes(state_buf[off..off + 8].try_into().unwrap()),
                    state_buf[off + 8] as u64,
                ),
            };
            let mut st = LbrGapState::empty();
            st.scanned_up_to = base_offset.saturating_sub(unscanned);
            let mut rem = bmap;
            while rem != 0 && (st.len as usize) < 32 {
                let d = 63 - (rem.leading_zeros() as u64);
                rem &= !(1u64 << d);
                st.starts[st.len as usize] = base_offset.saturating_sub(d);
                st.len += 1;
            }
            st
        }
        _ => {
            bytemuck::pod_read_unaligned(&state_buf[off..off + core::mem::size_of::<LbrGapState>()])
        }
    }
}

#[inline]
pub fn pack_gap_state(
    spec: &LbrGapSpec,
    gstate: &LbrGapState,
    state_buf: &mut [u8],
    chunk_end_abs: u64,
) {
    let off = spec.state_byte_off as usize;
    match spec.pack_kind {
        PACK_OLDEST_1B => {
            state_buf[off] = if gstate.len == 0 {
                0
            } else {
                (chunk_end_abs.saturating_sub(gstate.starts[0]).min(254) as u8) + 1
            };
        }
        PACK_BITMAP_3B | PACK_BITMAP_5B | PACK_BITMAP_9B => {
            let width = match spec.pack_kind {
                PACK_BITMAP_3B => 3usize,
                PACK_BITMAP_5B => 5usize,
                _ => 9usize,
            };
            if gstate.len == 0 {
                state_buf[off..off + width].fill(0);
            } else {
                let mut bmap = 0u64;
                for &st_pos in &gstate.starts[..gstate.len as usize] {
                    let d = chunk_end_abs.saturating_sub(st_pos);
                    if d < 64 {
                        bmap |= 1u64 << d;
                    }
                }
                let unscanned = chunk_end_abs.saturating_sub(gstate.scanned_up_to).min(255) as u8;
                match spec.pack_kind {
                    PACK_BITMAP_3B => {
                        state_buf[off..off + 2].copy_from_slice(&(bmap as u16).to_le_bytes());
                        state_buf[off + 2] = unscanned;
                    }
                    PACK_BITMAP_5B => {
                        state_buf[off..off + 4].copy_from_slice(&(bmap as u32).to_le_bytes());
                        state_buf[off + 4] = unscanned;
                    }
                    _ => {
                        state_buf[off..off + 8].copy_from_slice(&bmap.to_le_bytes());
                        state_buf[off + 8] = unscanned;
                    }
                }
            }
        }
        _ => {
            let raw = bytemuck::bytes_of(gstate);
            state_buf[off..off + raw.len()].copy_from_slice(raw);
        }
    }
}

fn rfind_bad_in_slice(
    reach: &CharReach,
    inv_truffle: &TruffleMask,
    slice: &[u8],
    level: SimdLevel,
) -> Option<usize> {
    let len = slice.len();
    if len == 0 {
        return None;
    }
    let tail_chk = len.min(16);
    for i in (len - tail_chk..len).rev() {
        if !reach.contains(slice[i]) {
            return Some(i);
        }
    }
    let mut blk_end = len - tail_chk;
    while blk_end > 0 {
        let blk_start = blk_end.saturating_sub(64);
        if inv_truffle
            .find(&slice[blk_start..blk_end], level)
            .is_some()
        {
            for i in (blk_start..blk_end).rev() {
                if !reach.contains(slice[i]) {
                    return Some(i);
                }
            }
        }
        blk_end = blk_start;
    }
    None
}

fn last_bad_in_window(
    reach: &CharReach,
    inv_truffle: &TruffleMask,
    history: &[u8],
    chunk: &[u8],
    chunk_base_offset: u64,
    start_abs: u64,
    end_abs: u64,
    level: SimdLevel,
) -> Option<u64> {
    if start_abs >= end_abs {
        return None;
    }

    if end_abs > chunk_base_offset {
        let local_start = start_abs.saturating_sub(chunk_base_offset) as usize;
        let local_end = (end_abs - chunk_base_offset) as usize;
        if local_start < local_end
            && local_end <= chunk.len()
            && let Some(rel) =
                rfind_bad_in_slice(reach, inv_truffle, &chunk[local_start..local_end], level)
        {
            return Some(chunk_base_offset + ((local_start + rel) as u64));
        }
    }

    if start_abs < chunk_base_offset {
        let hist_end_abs = end_abs.min(chunk_base_offset);
        let hist_start_back = (chunk_base_offset - start_abs) as usize;
        let hist_end_back = (chunk_base_offset - hist_end_abs) as usize;
        if hist_start_back <= history.len() && hist_start_back > hist_end_back {
            let h_start = history.len() - hist_start_back;
            let h_end = history.len() - hist_end_back;
            if let Some(rel) =
                rfind_bad_in_slice(reach, inv_truffle, &history[h_start..h_end], level)
            {
                return Some(start_abs + (rel as u64));
            }
        }
    }

    None
}

fn first_bad_in_window(
    inv_truffle: &TruffleMask,
    history: &[u8],
    chunk: &[u8],
    chunk_base_offset: u64,
    start_abs: u64,
    end_abs: u64,
    level: SimdLevel,
) -> Option<u64> {
    if start_abs >= end_abs {
        return None;
    }
    if start_abs < chunk_base_offset {
        let hist_end_abs = end_abs.min(chunk_base_offset);
        let hist_start_back = (chunk_base_offset - start_abs) as usize;
        let hist_end_back = (chunk_base_offset - hist_end_abs) as usize;
        if hist_start_back <= history.len() && hist_start_back > hist_end_back {
            let h_start = history.len() - hist_start_back;
            let h_end = history.len() - hist_end_back;
            if let Some(rel) = inv_truffle.find(&history[h_start..h_end], level) {
                return Some(start_abs + (rel as u64));
            }
        }
    }
    if end_abs > chunk_base_offset {
        let local_start = start_abs.saturating_sub(chunk_base_offset) as usize;
        let local_end = (end_abs - chunk_base_offset) as usize;
        if local_start < local_end
            && local_end <= chunk.len()
            && let Some(rel) = inv_truffle.find(&chunk[local_start..local_end], level)
        {
            return Some(chunk_base_offset + ((local_start + rel) as u64));
        }
    }
    None
}

fn has_any_bad_in_window(
    inv_truffle: &TruffleMask,
    history: &[u8],
    chunk: &[u8],
    chunk_base_offset: u64,
    start_abs: u64,
    end_abs: u64,
    level: SimdLevel,
) -> bool {
    if start_abs >= end_abs {
        return false;
    }
    if start_abs < chunk_base_offset {
        let hist_end_abs = end_abs.min(chunk_base_offset);
        let hist_start_back = (chunk_base_offset - start_abs) as usize;
        let hist_end_back = (chunk_base_offset - hist_end_abs) as usize;
        if hist_start_back <= history.len() && hist_start_back > hist_end_back {
            let h_start = history.len() - hist_start_back;
            let h_end = history.len() - hist_end_back;
            if inv_truffle.find(&history[h_start..h_end], level).is_some() {
                return true;
            }
        }
    }
    if end_abs > chunk_base_offset {
        let local_start = start_abs.saturating_sub(chunk_base_offset) as usize;
        let local_end = (end_abs - chunk_base_offset) as usize;
        if local_start < local_end
            && local_end <= chunk.len()
            && inv_truffle
                .find(&chunk[local_start..local_end], level)
                .is_some()
        {
            return true;
        }
    }
    false
}

fn prune_starts_before(state: &mut LbrGapState, min_valid: u64) {
    let mut write = 0usize;
    for i in 0..state.len as usize {
        if state.starts[i] >= min_valid {
            state.starts[write] = state.starts[i];
            write += 1;
        }
    }
    state.len = write as u32;
}

fn compact_unbounded(state: &mut LbrGapState) {
    let n = state.len as usize;
    if n <= 1 {
        return;
    }
    let mut first_above = n;
    for i in 0..n {
        if state.starts[i] > state.scanned_up_to {
            first_above = i;
            break;
        }
    }
    if first_above > 1 {
        let mut write = 1usize;
        for i in first_above..n {
            state.starts[write] = state.starts[i];
            write += 1;
        }
        state.len = write as u32;
    }
}

pub fn advance_inter_gap(
    spec: &LbrGapSpec,
    state: &mut LbrGapState,
    history: &[u8],
    chunk: &[u8],
    chunk_base_offset: u64,
    target_abs: u64,
    level: SimdLevel,
) {
    if state.len == 0 {
        state.scanned_up_to = target_abs;
        return;
    }
    if target_abs <= state.scanned_up_to {
        return;
    }
    if spec.max_rep < u32::MAX {
        let oldest = target_abs.saturating_sub(spec.max_rep as u64);
        prune_starts_before(state, oldest);
        if state.len == 0 {
            state.scanned_up_to = target_abs;
            return;
        }
    }
    let scan_from = state.scanned_up_to.max(state.starts[0]);
    if spec.has_all_reach == 0
        && scan_from < target_abs
        && let Some(bad) = last_bad_in_window(
            &spec.reach,
            &spec.inv_truffle,
            history,
            chunk,
            chunk_base_offset,
            scan_from,
            target_abs,
            level,
        )
    {
        prune_starts_before(state, bad + 1);
    }
    state.scanned_up_to = target_abs;
    if spec.max_rep == u32::MAX {
        compact_unbounded(state);
    }
}

fn push_gap_start(
    chain_id: u32,
    spec: &LbrGapSpec,
    state: &mut LbrGapState,
    tail_overflow: &mut Vec<(u32, u64)>,
    pos_abs: u64,
) {
    let len = state.len as usize;
    if len == 0 {
        state.scanned_up_to = pos_abs;
        state.starts[0] = pos_abs;
        state.len = 1;
        return;
    }
    if state.starts[len - 1] == pos_abs {
        return;
    }
    if spec.is_tail != 0
        && tail_overflow
            .iter()
            .rev()
            .find(|&&(cid, _)| cid == chain_id)
            .is_some_and(|&(_, last_p)| last_p == pos_abs)
    {
        return;
    }
    if spec.max_rep == u32::MAX && spec.is_tail == 0 {
        compact_unbounded(state);
    }
    let cur_len = state.len as usize;
    if cur_len < 32 {
        state.starts[cur_len] = pos_abs;
        state.len += 1;
    } else if spec.is_tail != 0 {
        tail_overflow.push((chain_id, pos_abs));
    } else if spec.max_rep < u32::MAX {
        state.starts.copy_within(1..32, 0);
        state.starts[31] = pos_abs;
    } else {
        state.starts.copy_within(2..32, 1);
        state.starts[31] = pos_abs;
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_tail_gap<F>(
    chain_id: u32,
    report_id: ReportId,
    gspec: &LbrGapSpec,
    gstate: &mut LbrGapState,
    tail_overflow: &mut Vec<(u32, u64)>,
    history: &[u8],
    chunk: &[u8],
    chunk_base_offset: u64,
    up_to_abs: u64,
    level: SimdLevel,
    on_tail_fire: &mut F,
) where
    F: FnMut(ReportId, u64),
{
    if gstate.len == 0 {
        gstate.scanned_up_to = up_to_abs;
        return;
    }
    let min_len = gspec.min_rep as u64;
    let max_len = gspec.max_rep as u64;
    let prev_scanned = gstate.scanned_up_to;

    let check_one = |p_end: u64, fire: &mut F| -> Option<u64> {
        let max_end = p_end.saturating_add(max_len);
        let check_end = max_end.min(up_to_abs);
        let check_start = p_end.max(prev_scanned);
        let first_bad = if gspec.has_all_reach == 0 && check_start < check_end {
            first_bad_in_window(
                &gspec.inv_truffle,
                history,
                chunk,
                chunk_base_offset,
                check_start,
                check_end,
                level,
            )
        } else {
            None
        };
        let valid_end = match first_bad {
            Some(bad) => bad,
            None => check_end,
        };
        let fire_start = (p_end + min_len).max(prev_scanned + 1);
        for t in fire_start..=valid_end {
            fire(report_id, t);
        }
        if first_bad.is_none() && up_to_abs < max_end {
            Some(p_end)
        } else {
            None
        }
    };

    let mut write = 0usize;
    for idx in 0..gstate.len as usize {
        if let Some(kept) = check_one(gstate.starts[idx], on_tail_fire) {
            gstate.starts[write] = kept;
            write += 1;
        }
    }

    if !tail_overflow.is_empty() {
        let mut ov_write = 0usize;
        for ov_idx in 0..tail_overflow.len() {
            let (cid, p_end) = tail_overflow[ov_idx];
            if cid != chain_id {
                tail_overflow[ov_write] = (cid, p_end);
                ov_write += 1;
                continue;
            }
            if let Some(kept) = check_one(p_end, on_tail_fire) {
                if write < 32 {
                    gstate.starts[write] = kept;
                    write += 1;
                } else {
                    tail_overflow[ov_write] = (cid, kept);
                    ov_write += 1;
                }
            }
        }
        tail_overflow.truncate(ov_write);
    }

    gstate.len = write as u32;
    gstate.scanned_up_to = up_to_abs;
}

impl LbrChainHeader {
    #[allow(clippy::too_many_arguments)]
    pub fn on_stage_hit<F>(
        &self,
        chain_id: u32,
        stage_idx: usize,
        gaps: &[LbrGapSpec],
        chain_states: &mut [LbrGapState],
        tail_overflow: &mut Vec<(u32, u64)>,
        history: &[u8],
        chunk: &[u8],
        chunk_base_offset: u64,
        abs_to: u64,
        match_len: usize,
        level: SimdLevel,
        on_tail_fire: &mut F,
    ) -> (bool, bool)
    where
        F: FnMut(ReportId, u64),
    {
        let lit_start = abs_to.saturating_sub(match_len as u64);

        if stage_idx > 0 {
            let in_g = stage_idx - 1;
            let gspec = &gaps[in_g];
            let gstate = &mut chain_states[in_g];
            if gstate.len == 0 {
                return (false, Self::any_active_slice(chain_states));
            }
            let safe_adv = lit_start.min(abs_to.saturating_sub(gspec.holdback as u64));
            advance_inter_gap(
                gspec,
                gstate,
                history,
                chunk,
                chunk_base_offset,
                safe_adv,
                level,
            );
            let mut matched_prev = false;
            for idx in 0..gstate.len as usize {
                let p_end = gstate.starts[idx];
                if lit_start < p_end {
                    continue;
                }
                let dist = lit_start - p_end;
                if dist < gspec.min_rep as u64 || dist > gspec.max_rep as u64 {
                    continue;
                }
                if gspec.has_all_reach == 0 {
                    let check_from = p_end.max(gstate.scanned_up_to);
                    if check_from < lit_start
                        && has_any_bad_in_window(
                            &gspec.inv_truffle,
                            history,
                            chunk,
                            chunk_base_offset,
                            check_from,
                            lit_start,
                            level,
                        )
                    {
                        continue;
                    }
                }
                matched_prev = true;
                break;
            }
            if !matched_prev {
                return (false, Self::any_active_slice(chain_states));
            }
        }

        let m_stages = self.lit_stage_count as usize;
        if stage_idx + 1 == m_stages && self.has_tail_gap == 0 {
            return (true, Self::any_active_slice(chain_states));
        }

        let out_g = stage_idx;
        let out_spec = &gaps[out_g];
        let out_state = &mut chain_states[out_g];
        if out_spec.is_tail == 0 {
            let safe_adv = abs_to.saturating_sub(out_spec.holdback as u64);
            advance_inter_gap(
                out_spec,
                out_state,
                history,
                chunk,
                chunk_base_offset,
                safe_adv,
                level,
            );
        } else {
            advance_tail_gap(
                chain_id,
                self.report_id,
                out_spec,
                out_state,
                tail_overflow,
                history,
                chunk,
                chunk_base_offset,
                abs_to,
                level,
                on_tail_fire,
            );
        }
        push_gap_start(chain_id, out_spec, out_state, tail_overflow, abs_to);
        (false, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance_chunk_end<F>(
        &self,
        chain_id: u32,
        gaps: &[LbrGapSpec],
        chain_states: &mut [LbrGapState],
        tail_overflow: &mut Vec<(u32, u64)>,
        history: &[u8],
        chunk: &[u8],
        chunk_base_offset: u64,
        chunk_end_abs: u64,
        is_eod: bool,
        level: SimdLevel,
        on_tail_fire: &mut F,
    ) -> bool
    where
        F: FnMut(ReportId, u64),
    {
        for (g_idx, gspec) in gaps.iter().enumerate() {
            let gstate = &mut chain_states[g_idx];
            if gstate.len == 0 {
                gstate.scanned_up_to = chunk_end_abs;
                continue;
            }
            if gspec.is_tail == 0 {
                let safe_target = if is_eod {
                    chunk_end_abs
                } else {
                    chunk_end_abs.saturating_sub(gspec.holdback as u64)
                };
                advance_inter_gap(
                    gspec,
                    gstate,
                    history,
                    chunk,
                    chunk_base_offset,
                    safe_target,
                    level,
                );
            } else {
                advance_tail_gap(
                    chain_id,
                    self.report_id,
                    gspec,
                    gstate,
                    tail_overflow,
                    history,
                    chunk,
                    chunk_base_offset,
                    chunk_end_abs,
                    level,
                    on_tail_fire,
                );
            }
        }
        Self::any_active_slice(chain_states)
    }

    #[inline]
    pub fn any_active_slice(chain_states: &[LbrGapState]) -> bool {
        chain_states.iter().any(|gs| gs.len > 0)
    }
}
