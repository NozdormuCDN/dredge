use crate::common::{
    AlignedSlab, BytecodeBuilder, CharReach, LiteralBackend, MmBitLayout, Offset, Platform,
    ReportId, SimdLevel,
};
use crate::lit::confirm::{LiteralDef, canonical_lit_key};
use crate::lit::fdr::{FdrHeader, compile_fdr, exec_fdr};
use crate::lit::harry::{HarryHeader, compile_harry, exec_harry};
use crate::lit::noodle::{NoodleHeader, compile_noodle, exec_noodle};
use crate::lit::teddy::{
    TeddyFat512Header, TeddyFatHeader, TeddySlimHeader, compile_teddy_fat, compile_teddy_fat512,
    compile_teddy_slim, exec_teddy_fat, exec_teddy_fat512, exec_teddy_slim,
};
use crate::nfa::accel::AccelScheme;
use bytemuck::{Pod, Zeroable};
use indexmap::IndexSet;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwlmEngineKind {
    Noodle = 1,
    TeddySlim = 2,
    TeddyFat = 3,
    Fdr = 4,
    TeddyFat512 = 5,
    Harry = 6,
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HwlmTable {
    pub accel1: AccelScheme,
    pub accel0: AccelScheme,
    pub accel1_groups: u64,
    pub max_lit_len: u32,
    pub engine_offset: u32,
    pub kind: u8,
    pub accel1_offset: u8,
    pub accel0_offset: u8,
    pub pad0: [u8; 13],
}

fn build_lit_accel(literals: &[LiteralDef], group_filter: u64) -> (AccelScheme, u8) {
    let mut best_off = 0usize;
    let mut best_reach = CharReach::all();
    let mut best_cnt = 257u32;
    let mut has_any = false;

    for off in 0..16usize {
        let mut reach = CharReach::empty();
        let mut any = false;
        for lit in literals {
            if (lit.groups & group_filter) == 0 || lit.bytes.is_empty() {
                continue;
            }
            any = true;
            let idx = off.min(lit.bytes.len() - 1);
            let b = lit.bytes[idx];
            reach.set(b);
            if lit.caseless && b.is_ascii_alphabetic() {
                reach.set(b ^ 0x20);
            }
        }
        if !any {
            return (AccelScheme::none(), 0);
        }
        has_any = true;
        let cnt = reach.count();
        if cnt < best_cnt {
            best_cnt = cnt;
            best_off = off;
            best_reach = reach;
        }
    }

    if !has_any || best_cnt > 112 {
        return (AccelScheme::none(), 0);
    }
    let scheme = AccelScheme::from_reach_with_limit(&best_reach, 112);
    if !scheme.is_active() {
        return (AccelScheme::none(), 0);
    }
    (scheme, best_off as u8)
}

pub fn compile_hwlm(
    builder: &mut BytecodeBuilder,
    literals: Vec<LiteralDef>,
    platform: Platform,
) -> Offset<HwlmTable> {
    assert!(!literals.is_empty());
    let max_lit_len = literals
        .iter()
        .map(|l| l.bytes.len() as u32)
        .max()
        .unwrap_or(0);
    let min_lit_len = literals.iter().map(|l| l.bytes.len()).min().unwrap_or(1);

    let mut unique_keys = IndexSet::with_capacity(literals.len());
    for lit in &literals {
        unique_keys.insert(canonical_lit_key(&lit.bytes, lit.caseless));
    }
    let unique_cnt = unique_keys.len();

    let accel1_groups = 1u64;
    let (accel1, accel1_offset) = build_lit_accel(&literals, accel1_groups);
    let (accel0, accel0_offset) = build_lit_accel(&literals, u64::MAX);

    let backend = builder.literal_backend();
    let (kind, engine_offset) = if literals.len() == 1 {
        let off = compile_noodle(builder, &literals[0]);
        (HwlmEngineKind::Noodle, off.raw_offset())
    } else if backend == LiteralBackend::Fdr {
        let off = compile_fdr(builder, literals);
        (HwlmEngineKind::Fdr, off.raw_offset())
    } else if backend == LiteralBackend::Harry {
        let off = compile_harry(builder, literals);
        (HwlmEngineKind::Harry, off.raw_offset())
    } else if unique_cnt <= 32 && min_lit_len >= 2 {
        let off = compile_teddy_slim(builder, literals);
        (HwlmEngineKind::TeddySlim, off.raw_offset())
    } else if unique_cnt <= 96 && min_lit_len >= 2 && platform.simd_level >= SimdLevel::Avx2 {
        let off = compile_teddy_fat(builder, literals);
        (HwlmEngineKind::TeddyFat, off.raw_offset())
    } else if backend == LiteralBackend::Legacy {
        if unique_cnt <= 256 && min_lit_len >= 2 && platform.simd_level >= SimdLevel::Avx512Bw {
            let off = compile_teddy_fat512(builder, literals);
            (HwlmEngineKind::TeddyFat512, off.raw_offset())
        } else {
            let off = compile_fdr(builder, literals);
            (HwlmEngineKind::Fdr, off.raw_offset())
        }
    } else if platform.simd_level >= SimdLevel::Avx512Vbmi && unique_cnt <= 1_400 {
        let off = compile_harry(builder, literals);
        (HwlmEngineKind::Harry, off.raw_offset())
    } else if unique_cnt <= 256 && min_lit_len >= 2 && platform.simd_level >= SimdLevel::Avx512Bw {
        let off = compile_teddy_fat512(builder, literals);
        (HwlmEngineKind::TeddyFat512, off.raw_offset())
    } else if platform.simd_level >= SimdLevel::Avx2 && unique_cnt <= 220 {
        let off = compile_harry(builder, literals);
        (HwlmEngineKind::Harry, off.raw_offset())
    } else {
        let off = compile_fdr(builder, literals);
        (HwlmEngineKind::Fdr, off.raw_offset())
    };

    builder.push_pod(&HwlmTable {
        accel1,
        accel0,
        accel1_groups,
        max_lit_len,
        engine_offset,
        kind: kind as u8,
        accel1_offset,
        accel0_offset,
        pad0: [0; 13],
    })
}

pub fn exec_hwlm_ex<F>(
    slab: &AlignedSlab,
    table: &HwlmTable,
    history: &[u8],
    buf: &[u8],
    groups: &mut u64,
    mut exhausted: Option<(MmBitLayout, &mut [u8])>,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize, &mut u64, Option<&mut [u8]>) -> bool,
{
    if buf.is_empty() || *groups == 0 {
        return true;
    }

    let mut start_offset = 0usize;
    if history.is_empty() && buf.len() >= 64 && table.kind != (HwlmEngineKind::Noodle as u8) {
        let (acc, acc_off) = if (*groups & !table.accel1_groups) == 0 {
            (&table.accel1, table.accel1_offset as usize)
        } else {
            (&table.accel0, table.accel0_offset as usize)
        };
        if acc.is_active() {
            let found = acc.accelerate(buf, 0, level);
            if found >= buf.len() {
                return true;
            }
            start_offset = found.saturating_sub(acc_off);
        }
    }

    match table.kind {
        1 => {
            let hdr = slab
                .get_pod(Offset::<NoodleHeader>::from_raw(table.engine_offset))
                .unwrap();
            exec_noodle(slab, hdr, history, buf, groups, &mut exhausted, level, on_hit)
        }
        2 => {
            let hdr = slab
                .get_pod(Offset::<TeddySlimHeader>::from_raw(table.engine_offset))
                .unwrap();
            if start_offset > 0 {
                let mut adj = |rep: ReportId, rel_end: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                    on_hit(rep, start_offset + rel_end, mlen, g, ex)
                };
                exec_teddy_slim(
                    slab,
                    hdr,
                    &[],
                    &buf[start_offset..],
                    groups,
                    &mut exhausted,
                    level,
                    &mut adj,
                )
            } else {
                exec_teddy_slim(slab, hdr, history, buf, groups, &mut exhausted, level, on_hit)
            }
        }
        3 => {
            let hdr = slab
                .get_pod(Offset::<TeddyFatHeader>::from_raw(table.engine_offset))
                .unwrap();
            if start_offset > 0 {
                let mut adj = |rep: ReportId, rel_end: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                    on_hit(rep, start_offset + rel_end, mlen, g, ex)
                };
                exec_teddy_fat(
                    slab,
                    hdr,
                    &[],
                    &buf[start_offset..],
                    groups,
                    &mut exhausted,
                    level,
                    &mut adj,
                )
            } else {
                exec_teddy_fat(slab, hdr, history, buf, groups, &mut exhausted, level, on_hit)
            }
        }
        4 => {
            let hdr = slab
                .get_pod(Offset::<FdrHeader>::from_raw(table.engine_offset))
                .unwrap();
            exec_fdr(
                slab,
                hdr,
                history,
                buf,
                start_offset,
                groups,
                &mut exhausted,
                level,
                on_hit,
            )
        }
        5 => {
            let hdr = slab
                .get_pod(Offset::<TeddyFat512Header>::from_raw(table.engine_offset))
                .unwrap();
            if start_offset > 0 {
                let mut adj = |rep: ReportId, rel_end: usize, mlen: usize, g: &mut u64, ex: Option<&mut [u8]>| {
                    on_hit(rep, start_offset + rel_end, mlen, g, ex)
                };
                exec_teddy_fat512(
                    slab,
                    hdr,
                    &[],
                    &buf[start_offset..],
                    groups,
                    &mut exhausted,
                    level,
                    &mut adj,
                )
            } else {
                exec_teddy_fat512(slab, hdr, history, buf, groups, &mut exhausted, level, on_hit)
            }
        }
        6 => {
            let hdr = slab
                .get_pod(Offset::<HarryHeader>::from_raw(table.engine_offset))
                .unwrap();
            exec_harry(
                slab,
                hdr,
                history,
                buf,
                start_offset,
                groups,
                &mut exhausted,
                level,
                on_hit,
            )
        }
        _ => unreachable!(),
    }
}

pub fn exec_hwlm<F>(
    slab: &AlignedSlab,
    table: &HwlmTable,
    history: &[u8],
    buf: &[u8],
    mut groups: u64,
    level: SimdLevel,
    on_hit: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize, usize) -> bool,
{
    exec_hwlm_ex(
        slab,
        table,
        history,
        buf,
        &mut groups,
        None,
        level,
        &mut |rep, end_pos, mlen, _g, _ex| on_hit(rep, end_pos, mlen),
    )
}
