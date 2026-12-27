use crate::common::{
    AlignedSlab, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel, SliceOffset,
};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::{RawDfa, StateReportRange};
use bytemuck::{Pod, Zeroable};

pub const SHENG16_STATE_MASK: u8 = 0x0F;
pub const SHENG16_DEAD_FLAG: u8 = 0x10;
pub const SHENG16_ACCEL_FLAG: u8 = 0x20;
pub const SHENG16_ACCEPT_FLAG: u8 = 0x40;

pub const SHENG64_STATE_MASK: u8 = 0x3F;
pub const SHENG64_SPECIAL_FLAG: u8 = 0x40;
pub const SHENG64_ACCEPT_FLAG: u8 = 0x80;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShengHeader {
    pub shuffles: [[u8; 16]; 256],
    pub reset_reach: CharReach,
    pub accels: SliceOffset<AccelScheme>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub accept_mask: u16,
    pub accel_mask: u16,
    pub anchored_start: u8,
    pub unanchored_start: u8,
    pub state_count: u8,
    pub pad: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Sheng64Header {
    pub shuffles: [[u8; 64]; 256],
    pub reset_reach: CharReach,
    pub accels: SliceOffset<AccelScheme>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub accept_mask: u64,
    pub accel_mask: u64,
    pub anchored_start: u8,
    pub unanchored_start: u8,
    pub state_count: u8,
    pub pad0: [u8; 21],
    pub pad1: [u8; 32],
}

pub(crate) fn compile_sheng_from_raw(
    builder: &mut BytecodeBuilder,
    raw: &RawDfa,
) -> Offset<ShengHeader> {
    assert!(raw.transitions.len() <= 16);
    let total = raw.transitions.len();

    let encode16 = |s: usize| -> u8 {
        if s == 0 {
            SHENG16_DEAD_FLAG
        } else {
            let mut v = s as u8;
            if !raw.accepts[s].is_empty() {
                v |= SHENG16_ACCEPT_FLAG;
            }
            if raw.accels[s].is_active() && raw.accepts[s].is_empty() {
                v |= SHENG16_ACCEL_FLAG;
            }
            v
        }
    };

    let mut shuffles = [[SHENG16_DEAD_FLAG; 16]; 256];
    for b in 0..=255u8 {
        let cls = raw.classes.classify(b);
        for s in 0..total {
            shuffles[b as usize][s] = encode16(raw.transitions[s][cls]);
        }
    }

    let mut accept_mask = 0u16;
    let mut accel_mask = 0u16;
    let mut accels = Vec::with_capacity(total);
    let mut state_reports = Vec::with_capacity(total);
    let mut pool = Vec::new();

    for s in 0..total {
        if !raw.accepts[s].is_empty() {
            accept_mask |= 1u16 << s;
        }
        if raw.accels[s].is_active() && raw.accepts[s].is_empty() {
            accel_mask |= 1u16 << s;
        }
        accels.push(raw.accels[s]);

        let acc_start = pool.len() as u32;
        pool.extend_from_slice(&raw.accepts[s]);
        let acc_len = (pool.len() as u32) - acc_start;

        let eod_start = pool.len() as u32;
        pool.extend_from_slice(&raw.eods[s]);
        let eod_len = (pool.len() as u32) - eod_start;

        state_reports.push(StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        });
    }

    let unanch_raw = raw.unanchored_start as u8;
    let mut reset_reach = CharReach::empty();
    if unanch_raw != 0 && (accept_mask & (1u16 << unanch_raw)) == 0 {
        for b in 0..=255u8 {
            let resets_all = (1..total).all(|s| {
                let dst = shuffles[b as usize][s] & SHENG16_STATE_MASK;
                dst == unanch_raw || dst == 0
            });
            if resets_all {
                reset_reach.set(b);
            }
        }
    }

    let anchored_start = if raw.anchored_start == 0 {
        0
    } else {
        encode16(raw.anchored_start)
    };
    let unanchored_start = if raw.unanchored_start == 0 {
        0
    } else {
        encode16(raw.unanchored_start)
    };

    let accels_off = builder.push_slice(&accels);
    let sr_off = builder.push_slice(&state_reports);
    let pool_off = builder.push_slice(&pool);

    builder.push_pod(&ShengHeader {
        shuffles,
        reset_reach,
        accels: accels_off,
        state_reports: sr_off,
        report_pool: pool_off,
        accept_mask,
        accel_mask,
        anchored_start,
        unanchored_start,
        state_count: total as u8,
        pad: 0,
    })
}

pub(crate) fn compile_sheng64_from_raw(
    builder: &mut BytecodeBuilder,
    raw: &RawDfa,
) -> Offset<Sheng64Header> {
    assert!(raw.transitions.len() <= 64);
    let total = raw.transitions.len();

    let encode64 = |s: usize| -> u8 {
        if s == 0 {
            SHENG64_SPECIAL_FLAG
        } else {
            let mut v = s as u8;
            if !raw.accepts[s].is_empty() {
                v |= SHENG64_ACCEPT_FLAG;
            } else if raw.accels[s].is_active() {
                v |= SHENG64_SPECIAL_FLAG;
            }
            v
        }
    };

    let mut shuffles = [[SHENG64_SPECIAL_FLAG; 64]; 256];
    for b in 0..=255u8 {
        let cls = raw.classes.classify(b);
        for s in 0..total {
            shuffles[b as usize][s] = encode64(raw.transitions[s][cls]);
        }
    }

    let mut accept_mask = 0u64;
    let mut accel_mask = 0u64;
    let mut accels = Vec::with_capacity(total);
    let mut state_reports = Vec::with_capacity(total);
    let mut pool = Vec::new();

    for s in 0..total {
        if !raw.accepts[s].is_empty() {
            accept_mask |= 1u64 << s;
        }
        if raw.accels[s].is_active() && raw.accepts[s].is_empty() {
            accel_mask |= 1u64 << s;
        }
        accels.push(raw.accels[s]);

        let acc_start = pool.len() as u32;
        pool.extend_from_slice(&raw.accepts[s]);
        let acc_len = (pool.len() as u32) - acc_start;

        let eod_start = pool.len() as u32;
        pool.extend_from_slice(&raw.eods[s]);
        let eod_len = (pool.len() as u32) - eod_start;

        state_reports.push(StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        });
    }

    let unanch_raw = raw.unanchored_start as u8;
    let mut reset_reach = CharReach::empty();
    if unanch_raw != 0 && (accept_mask & (1u64 << unanch_raw)) == 0 {
        for b in 0..=255u8 {
            let resets_all = (1..total).all(|s| {
                let dst = shuffles[b as usize][s] & SHENG64_STATE_MASK;
                dst == unanch_raw || dst == 0
            });
            if resets_all {
                reset_reach.set(b);
            }
        }
    }

    let anchored_start = if raw.anchored_start == 0 {
        0
    } else {
        encode64(raw.anchored_start)
    };
    let unanchored_start = if raw.unanchored_start == 0 {
        0
    } else {
        encode64(raw.unanchored_start)
    };

    let accels_off = builder.push_slice(&accels);
    let sr_off = builder.push_slice(&state_reports);
    let pool_off = builder.push_slice(&pool);

    builder.push_pod(&Sheng64Header {
        shuffles,
        reset_reach,
        accels: accels_off,
        state_reports: sr_off,
        report_pool: pool_off,
        accept_mask,
        accel_mask,
        anchored_start,
        unanchored_start,
        state_count: total as u8,
        pad0: [0; 21],
        pad1: [0; 32],
    })
}

#[inline]
fn fire_accept_list<F>(
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    raw_state: usize,
    pos: usize,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    let sr = sr_table[raw_state];
    let start = sr.accept_start as usize;
    for &rep in &pool[start..start + sr.accept_len as usize] {
        if !on_report(rep, pos) {
            return false;
        }
    }
    true
}

#[inline]
fn fire_eod_list<F>(
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    raw_state: usize,
    len: usize,
    on_report: &mut F,
) -> bool
where
    F: FnMut(ReportId, usize) -> bool,
{
    if raw_state != 0 {
        let sr = sr_table[raw_state];
        if sr.eod_len > 0 {
            let start = sr.eod_start as usize;
            for &rep in &pool[start..start + sr.eod_len as usize] {
                if !on_report(rep, len) {
                    return false;
                }
            }
        }
    }
    true
}

macro_rules! impl_exec_sheng16_x86 {
    ($fn_name:ident, $feat:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $fn_name<F>(
            hdr: &ShengHeader,
            accels: &[AccelScheme],
            sr_table: &[StateReportRange],
            pool: &[ReportId],
            mut state: u8,
            buf: &[u8],
            is_eod: bool,
            level: SimdLevel,
            on_report: &mut F,
        ) -> (u8, bool)
        where
            F: FnMut(ReportId, usize) -> bool,
        {
            use core::arch::x86_64::*;

            if (state & SHENG16_STATE_MASK) == 0 {
                return (0, true);
            }

            let len = buf.len();
            let mut pos = 0usize;
            let mut min_accel_offset = 0usize;
            let masks_ptr = hdr.shuffles.as_ptr() as *const __m128i;

            if (state & SHENG16_ACCEL_FLAG) != 0 && len >= 16 {
                let raw_s = (state & SHENG16_STATE_MASK) as usize;
                let new_pos = accels[raw_s].accelerate(buf, 0, level);
                min_accel_offset = if new_pos < 4 {
                    new_pos + 32
                } else {
                    new_pos + 4
                };
                pos = new_pos;
                if pos >= len {
                    let ok = !is_eod || fire_eod_list(sr_table, pool, raw_s, len, on_report);
                    return (state, ok);
                }
            }

            let mut cur_v = _mm_set1_epi8(state as i8);

            while pos + 4 <= len {
                let (s1, s2, s3, s4, any_flags, last_b) = unsafe {
                    let b0 = *buf.get_unchecked(pos) as usize;
                    let b1 = *buf.get_unchecked(pos + 1) as usize;
                    let b2 = *buf.get_unchecked(pos + 2) as usize;
                    let b3 = *buf.get_unchecked(pos + 3) as usize;
                    let m0 = _mm_loadu_si128(masks_ptr.add(b0));
                    let m1 = _mm_loadu_si128(masks_ptr.add(b1));
                    let m2 = _mm_loadu_si128(masks_ptr.add(b2));
                    let m3 = _mm_loadu_si128(masks_ptr.add(b3));
                    let v1 = _mm_shuffle_epi8(m0, cur_v);
                    let v2 = _mm_shuffle_epi8(m1, v1);
                    let v3 = _mm_shuffle_epi8(m2, v2);
                    let v4 = _mm_shuffle_epi8(m3, v3);
                    let or_all = _mm_or_si128(_mm_or_si128(v1, v2), _mm_or_si128(v3, v4));
                    (
                        v1,
                        v2,
                        v3,
                        v4,
                        _mm_cvtsi128_si32(or_all) as u8,
                        _mm_cvtsi128_si32(v4) as u8,
                    )
                };
                cur_v = s4;

                if (any_flags & SHENG16_ACCEPT_FLAG) != 0 {
                    let a1 = _mm_cvtsi128_si32(s1) as u8;
                    let a2 = _mm_cvtsi128_si32(s2) as u8;
                    let a3 = _mm_cvtsi128_si32(s3) as u8;
                    if (a1 & SHENG16_ACCEPT_FLAG) != 0
                        && !fire_accept_list(
                            sr_table,
                            pool,
                            (a1 & SHENG16_STATE_MASK) as usize,
                            pos + 1,
                            on_report,
                        )
                    {
                        return (a1, false);
                    }
                    if (a2 & SHENG16_ACCEPT_FLAG) != 0
                        && !fire_accept_list(
                            sr_table,
                            pool,
                            (a2 & SHENG16_STATE_MASK) as usize,
                            pos + 2,
                            on_report,
                        )
                    {
                        return (a2, false);
                    }
                    if (a3 & SHENG16_ACCEPT_FLAG) != 0
                        && !fire_accept_list(
                            sr_table,
                            pool,
                            (a3 & SHENG16_STATE_MASK) as usize,
                            pos + 3,
                            on_report,
                        )
                    {
                        return (a3, false);
                    }
                    if (last_b & SHENG16_ACCEPT_FLAG) != 0
                        && !fire_accept_list(
                            sr_table,
                            pool,
                            (last_b & SHENG16_STATE_MASK) as usize,
                            pos + 4,
                            on_report,
                        )
                    {
                        return (last_b, false);
                    }
                }

                pos += 4;
                state = last_b;
                if (last_b & SHENG16_DEAD_FLAG) != 0 {
                    return (0, true);
                }
                if (last_b & SHENG16_ACCEL_FLAG) != 0 && pos >= min_accel_offset && pos + 16 <= len
                {
                    let raw_s = (last_b & SHENG16_STATE_MASK) as usize;
                    let new_pos = accels[raw_s].accelerate(buf, pos, level);
                    min_accel_offset = if new_pos < pos + 4 {
                        new_pos + 32
                    } else {
                        new_pos + 4
                    };
                    pos = new_pos;
                    if pos >= len {
                        break;
                    }
                }
            }

            while pos < len {
                let raw_s = (state & SHENG16_STATE_MASK) as usize;
                if raw_s == 0 {
                    return (0, true);
                }
                state = hdr.shuffles[buf[pos] as usize][raw_s];
                pos += 1;
                if (state & SHENG16_ACCEPT_FLAG) != 0
                    && !fire_accept_list(
                        sr_table,
                        pool,
                        (state & SHENG16_STATE_MASK) as usize,
                        pos,
                        on_report,
                    )
                {
                    return (state, false);
                }
            }

            let final_raw = (state & SHENG16_STATE_MASK) as usize;
            if is_eod && !fire_eod_list(sr_table, pool, final_raw, len, on_report) {
                return (if final_raw == 0 { 0 } else { state }, false);
            }
            (if final_raw == 0 { 0 } else { state }, true)
        }
    };
}

impl_exec_sheng16_x86!(exec_sheng16_sse42, "sse4.2");
impl_exec_sheng16_x86!(exec_sheng16_avx2, "avx2");

pub fn exec_sheng<F>(
    slab: &AlignedSlab,
    hdr: &ShengHeader,
    mut state: u8,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u8, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    if (state & SHENG16_STATE_MASK) == 0 {
        return (0, true);
    }
    let accels = slab.get_slice(hdr.accels).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx2 {
            return unsafe {
                exec_sheng16_avx2(
                    hdr, accels, sr_table, pool, state, buf, is_eod, level, on_report,
                )
            };
        }
        if level >= SimdLevel::Sse42 {
            return unsafe {
                exec_sheng16_sse42(
                    hdr, accels, sr_table, pool, state, buf, is_eod, level, on_report,
                )
            };
        }
    }

    let len = buf.len();
    let mut pos = 0usize;
    while pos < len {
        let raw_s = (state & SHENG16_STATE_MASK) as usize;
        if raw_s == 0 {
            return (0, true);
        }
        if (state & SHENG16_ACCEL_FLAG) != 0 && pos + 16 <= len {
            pos = accels[raw_s].accelerate(buf, pos, level);
            if pos >= len {
                break;
            }
        }
        state = hdr.shuffles[buf[pos] as usize][raw_s];
        pos += 1;
        if (state & SHENG16_ACCEPT_FLAG) != 0
            && !fire_accept_list(
                sr_table,
                pool,
                (state & SHENG16_STATE_MASK) as usize,
                pos,
                on_report,
            )
        {
            return (state, false);
        }
    }

    let final_raw = (state & SHENG16_STATE_MASK) as usize;
    if is_eod && !fire_eod_list(sr_table, pool, final_raw, len, on_report) {
        return (if final_raw == 0 { 0 } else { state }, false);
    }
    (if final_raw == 0 { 0 } else { state }, true)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn exec_sheng64_vbmi<F>(
    hdr: &Sheng64Header,
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut state: u8,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u8, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    use core::arch::x86_64::*;

    if (state & SHENG64_STATE_MASK) == 0 {
        return (0, true);
    }

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let masks_ptr = hdr.shuffles.as_ptr() as *const __m512i;

    if (state & SHENG64_SPECIAL_FLAG) != 0 && len >= 16 {
        let raw_s = (state & SHENG64_STATE_MASK) as usize;
        let new_pos = accels[raw_s].accelerate(buf, 0, level);
        min_accel_offset = if new_pos < 4 {
            new_pos + 32
        } else {
            new_pos + 4
        };
        pos = new_pos;
        if pos >= len {
            let ok = !is_eod || fire_eod_list(sr_table, pool, raw_s, len, on_report);
            return (state, ok);
        }
    }

    let mut cur_v = _mm512_set1_epi8(state as i8);

    while pos + 4 <= len {
        let (s1, s2, s3, s4, any_flags, last_b) = unsafe {
            let b0 = *buf.get_unchecked(pos) as usize;
            let b1 = *buf.get_unchecked(pos + 1) as usize;
            let b2 = *buf.get_unchecked(pos + 2) as usize;
            let b3 = *buf.get_unchecked(pos + 3) as usize;
            let m0 = _mm512_loadu_si512(masks_ptr.add(b0) as *const _);
            let m1 = _mm512_loadu_si512(masks_ptr.add(b1) as *const _);
            let m2 = _mm512_loadu_si512(masks_ptr.add(b2) as *const _);
            let m3 = _mm512_loadu_si512(masks_ptr.add(b3) as *const _);
            let v1 = _mm512_permutexvar_epi8(cur_v, m0);
            let v2 = _mm512_permutexvar_epi8(v1, m1);
            let v3 = _mm512_permutexvar_epi8(v2, m2);
            let v4 = _mm512_permutexvar_epi8(v3, m3);
            let or_all = _mm512_or_si512(_mm512_or_si512(v1, v2), _mm512_or_si512(v3, v4));
            (
                v1,
                v2,
                v3,
                v4,
                _mm_cvtsi128_si32(_mm512_castsi512_si128(or_all)) as u8,
                _mm_cvtsi128_si32(_mm512_castsi512_si128(v4)) as u8,
            )
        };
        cur_v = s4;

        if (any_flags & SHENG64_ACCEPT_FLAG) != 0 {
            let a1 = _mm_cvtsi128_si32(_mm512_castsi512_si128(s1)) as u8;
            let a2 = _mm_cvtsi128_si32(_mm512_castsi512_si128(s2)) as u8;
            let a3 = _mm_cvtsi128_si32(_mm512_castsi512_si128(s3)) as u8;
            if (a1 & SHENG64_ACCEPT_FLAG) != 0
                && !fire_accept_list(
                    sr_table,
                    pool,
                    (a1 & SHENG64_STATE_MASK) as usize,
                    pos + 1,
                    on_report,
                )
            {
                return (a1, false);
            }
            if (a2 & SHENG64_ACCEPT_FLAG) != 0
                && !fire_accept_list(
                    sr_table,
                    pool,
                    (a2 & SHENG64_STATE_MASK) as usize,
                    pos + 2,
                    on_report,
                )
            {
                return (a2, false);
            }
            if (a3 & SHENG64_ACCEPT_FLAG) != 0
                && !fire_accept_list(
                    sr_table,
                    pool,
                    (a3 & SHENG64_STATE_MASK) as usize,
                    pos + 3,
                    on_report,
                )
            {
                return (a3, false);
            }
            if (last_b & SHENG64_ACCEPT_FLAG) != 0
                && !fire_accept_list(
                    sr_table,
                    pool,
                    (last_b & SHENG64_STATE_MASK) as usize,
                    pos + 4,
                    on_report,
                )
            {
                return (last_b, false);
            }
        }

        pos += 4;
        state = last_b;
        if (last_b & SHENG64_SPECIAL_FLAG) != 0 {
            let raw_s = (last_b & SHENG64_STATE_MASK) as usize;
            if raw_s == 0 {
                return (0, true);
            }
            if pos >= min_accel_offset && pos + 16 <= len {
                let new_pos = accels[raw_s].accelerate(buf, pos, level);
                min_accel_offset = if new_pos < pos + 4 {
                    new_pos + 32
                } else {
                    new_pos + 4
                };
                pos = new_pos;
                if pos >= len {
                    break;
                }
            }
        }
    }

    while pos < len {
        let raw_s = (state & SHENG64_STATE_MASK) as usize;
        if raw_s == 0 {
            return (0, true);
        }
        state = hdr.shuffles[buf[pos] as usize][raw_s];
        pos += 1;
        if (state & SHENG64_ACCEPT_FLAG) != 0
            && !fire_accept_list(
                sr_table,
                pool,
                (state & SHENG64_STATE_MASK) as usize,
                pos,
                on_report,
            )
        {
            return (state, false);
        }
    }

    let final_raw = (state & SHENG64_STATE_MASK) as usize;
    if is_eod && !fire_eod_list(sr_table, pool, final_raw, len, on_report) {
        return (if final_raw == 0 { 0 } else { state }, false);
    }
    (if final_raw == 0 { 0 } else { state }, true)
}

pub fn exec_sheng64<F>(
    slab: &AlignedSlab,
    hdr: &Sheng64Header,
    mut state: u8,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u8, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    if (state & SHENG64_STATE_MASK) == 0 {
        return (0, true);
    }
    let accels = slab.get_slice(hdr.accels).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();

    #[cfg(target_arch = "x86_64")]
    {
        if level >= SimdLevel::Avx512Vbmi {
            return unsafe {
                exec_sheng64_vbmi(
                    hdr, accels, sr_table, pool, state, buf, is_eod, level, on_report,
                )
            };
        }
    }

    let len = buf.len();
    let mut pos = 0usize;
    while pos < len {
        let raw_s = (state & SHENG64_STATE_MASK) as usize;
        if raw_s == 0 {
            return (0, true);
        }
        if (state & SHENG64_SPECIAL_FLAG) != 0 && pos + 16 <= len {
            pos = accels[raw_s].accelerate(buf, pos, level);
            if pos >= len {
                break;
            }
        }
        state = hdr.shuffles[buf[pos] as usize][raw_s];
        pos += 1;
        if (state & SHENG64_ACCEPT_FLAG) != 0
            && !fire_accept_list(
                sr_table,
                pool,
                (state & SHENG64_STATE_MASK) as usize,
                pos,
                on_report,
            )
        {
            return (state, false);
        }
    }

    let final_raw = (state & SHENG64_STATE_MASK) as usize;
    if is_eod && !fire_eod_list(sr_table, pool, final_raw, len, on_report) {
        return (if final_raw == 0 { 0 } else { state }, false);
    }
    (if final_raw == 0 { 0 } else { state }, true)
}
