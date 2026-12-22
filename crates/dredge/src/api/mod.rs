mod stream;
use stream::STREAM_INLINE_LBR_CAP;
pub use stream::Stream;

use crate::common::{
    AlignedSlab, AutomatonBackend, BytecodeBuilder, CompileError, DatabaseError, LiteralBackend,
    MmBitLayout, MmBitMut, ModeTag, Offset, PACKED_REPORT_ENTROPY_BOUNDS, PACKED_REPORT_EXTERNAL,
    PACKED_REPORT_QUIET, PACKED_REPORT_SOM_LEFT, PackedReport, Platform, ReportId, ReportKind,
    ReportManager, ScanError, SimdLevel, SliceOffset, host_platform,
};
use crate::compile::{NG_START, NG_START_DS, build_pattern_graph, merge_graphs};
use crate::lit::{
    HwlmTable, LiteralDef, SepEntry, SepHeader, collect_sep_hits, compile_hwlm, compile_sep,
    exec_hwlm_ex,
};
use crate::nfa::lbr::LbrGapState;
use crate::nfa::limex::LazyDfaCache;
use crate::nfa::{AutomatonHeader, exec_automaton_block};
use crate::rose::{
    ActiveSuffix, RawChunkHit, RoseHeader, compile_rose, exec_rose_chunk,
    is_pure_unanchored_exact_literals, runtime::init_rose_state_ex,
};
use bytemuck::{Pod, Zeroable};
use dredge_syntax::{
    Expression, Pattern, PatternFlags, PatternId, SomHorizon, SomMode, parse_regex_pattern,
    validate_flags,
};
use std::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
}

pub trait ScanMode: sealed::Sealed {
    const TAG: ModeTag;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block;
impl sealed::Sealed for Block {}
impl ScanMode for Block {
    const TAG: ModeTag = ModeTag::Block;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Streaming;
impl sealed::Sealed for Streaming {}
impl ScanMode for Streaming {
    const TAG: ModeTag = ModeTag::Streaming;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vectored;
impl sealed::Sealed for Vectored {}
impl ScanMode for Vectored {
    const TAG: ModeTag = ModeTag::Vectored;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanControl {
    Continue,
    Terminate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanStatus {
    Completed,
    Terminated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatchEvent {
    pub id: PatternId,
    pub from: u64,
    pub to: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct EngineRootHeader {
    pub reports: SliceOffset<PackedReport>,
    pub bos_reports: SliceOffset<ReportId>,
    pub empty_eod_reports: SliceOffset<ReportId>,
    pub ekey_count: u32,
    pub dedup_key_count: u32,
    pub som_slot_count: u32,
    pub history_len: u32,
    pub stream_state_bytes: u32,
    pub scratch_state_bytes: u32,
    pub engine_offset: u32,
    pub engine_kind: u8,
    pub som_horizon_bytes: u8,
    pub pad: [u8; 2],
}

pub const ROOT_KIND_PURE_LITERAL: u8 = 1;
pub const ROOT_KIND_AUTOMATON: u8 = 2;
pub const ROOT_KIND_ROSE: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PureLiteralHeader {
    pub hwlm: Offset<HwlmTable>,
    pub sep: Offset<SepHeader>,
    pub all_singlematch: u8,
    pub pad: [u8; 7],
}

#[derive(Clone, Default)]
pub struct Scratch {
    pub(crate) ekey_cap: u32,
    pub(crate) dedup_cap: u32,
    pub(crate) exhausted_buf: Vec<u8>,
    pub(crate) exhausted_dirty: bool,
    pub(crate) dedup_bufs: [Vec<u8>; 2],
    pub(crate) som_slots: Vec<u64>,
    pub(crate) work_buf: Vec<u64>,
    pub(crate) auto_scratch: Vec<u64>,
    pub(crate) active_lbr_bytes: Vec<u8>,
    pub(crate) active_suffixes: Vec<ActiveSuffix>,
    pub(crate) tail_overflow: Vec<(u32, u64)>,
    pub(crate) lbr_slot_map: Vec<u32>,
    pub(crate) lbr_active_pool: Vec<LbrGapState>,
    pub(crate) lbr_touched: Vec<u32>,
    pub(crate) raw_hits: Vec<RawChunkHit>,
    pub(crate) spawned_suffixes: Vec<(usize, u32)>,
    pub(crate) vectored_history: Vec<u8>,
    pub(crate) lazy_dfa: LazyDfaCache,
    pub(crate) rose_lazy_caches: Vec<LazyDfaCache>,
    pub(crate) bound: bool,
}

impl Scratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn grow_for<M: ScanMode>(&mut self, db: &Database<M>) {
        let root = db.root_header();
        if root.ekey_count > self.ekey_cap {
            self.ekey_cap = root.ekey_count;
            let bytes = MmBitLayout::new(self.ekey_cap).byte_len();
            if self.exhausted_buf.len() < bytes {
                if self.exhausted_dirty {
                    MmBitMut::new(MmBitLayout::new(self.ekey_cap), &mut self.exhausted_buf)
                        .clear_all();
                    self.exhausted_dirty = false;
                }
                self.exhausted_buf.resize(bytes, 0);
            }
        }
        if root.dedup_key_count > self.dedup_cap {
            self.dedup_cap = root.dedup_key_count;
            let bytes = MmBitLayout::new(self.dedup_cap).byte_len();
            for b in &mut self.dedup_bufs {
                if b.len() < bytes {
                    b.resize(bytes, 0);
                }
            }
        }
        if self.som_slots.len() < root.som_slot_count as usize {
            self.som_slots.resize(root.som_slot_count as usize, 0);
        }
        let req_words = (root.scratch_state_bytes as usize).div_ceil(8);
        if self.work_buf.len() < req_words {
            self.work_buf.resize(req_words, 0);
        }
        if self.auto_scratch.len() < req_words {
            self.auto_scratch.resize(req_words, 0);
        }
        match root.engine_kind {
            ROOT_KIND_AUTOMATON => {
                let auto = db
                    .slab
                    .get_pod(Offset::<AutomatonHeader>::from_raw(root.engine_offset))
                    .unwrap();
                if auto.kind == crate::nfa::AUTO_LIMEX {
                    let lhdr = db
                        .slab
                        .get_pod(Offset::<crate::nfa::limex::LimExHeader>::from_raw(
                            auto.engine_offset,
                        ))
                        .unwrap();
                    self.lazy_dfa.prewarm(&db.slab, lhdr, auto.engine_offset);
                }
            }
            ROOT_KIND_ROSE => {
                let rose = db
                    .slab
                    .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
                    .unwrap();
                let outfixes = if rose.outfixes.is_empty() {
                    &[][..]
                } else {
                    db.slab.get_slice(rose.outfixes).unwrap()
                };
                let suffixes = if rose.suffixes.is_empty() {
                    &[][..]
                } else {
                    db.slab.get_slice(rose.suffixes).unwrap()
                };
                let anch_autos = if rose.anchored_autos.is_empty() {
                    &[][..]
                } else {
                    db.slab.get_slice(rose.anchored_autos).unwrap()
                };
                let lbrs = if rose.lbr_chains.is_empty() {
                    &[][..]
                } else {
                    db.slab.get_slice(rose.lbr_chains).unwrap()
                };

                let total_lazy_slots = outfixes.len() + suffixes.len() + anch_autos.len();
                if self.rose_lazy_caches.len() < total_lazy_slots {
                    self.rose_lazy_caches
                        .resize_with(total_lazy_slots, LazyDfaCache::default);
                }
                for (i, hdr) in outfixes.iter().enumerate() {
                    if hdr.kind == crate::nfa::AUTO_LIMEX {
                        let lhdr = db
                            .slab
                            .get_pod(Offset::<crate::nfa::limex::LimExHeader>::from_raw(
                                hdr.engine_offset,
                            ))
                            .unwrap();
                        self.rose_lazy_caches[i].prewarm(&db.slab, lhdr, hdr.engine_offset);
                    }
                }
                let suf_base = outfixes.len();
                for (i, se) in suffixes.iter().enumerate() {
                    if se.has_auto != 0 && se.auto.kind == crate::nfa::AUTO_LIMEX {
                        let lhdr = db
                            .slab
                            .get_pod(Offset::<crate::nfa::limex::LimExHeader>::from_raw(
                                se.auto.engine_offset,
                            ))
                            .unwrap();
                        self.rose_lazy_caches[suf_base + i].prewarm(
                            &db.slab,
                            lhdr,
                            se.auto.engine_offset,
                        );
                    }
                }
                let anch_base = suf_base + suffixes.len();
                for (i, hdr) in anch_autos.iter().enumerate() {
                    if hdr.kind == crate::nfa::AUTO_LIMEX {
                        let lhdr = db
                            .slab
                            .get_pod(Offset::<crate::nfa::limex::LimExHeader>::from_raw(
                                hdr.engine_offset,
                            ))
                            .unwrap();
                        self.rose_lazy_caches[anch_base + i].prewarm(
                            &db.slab,
                            lhdr,
                            hdr.engine_offset,
                        );
                    }
                }

                if self.lbr_slot_map.len() < lbrs.len() {
                    self.lbr_slot_map.resize(lbrs.len(), u32::MAX);
                }
                if self.lbr_active_pool.capacity() < lbrs.len() * 2 {
                    self.lbr_active_pool
                        .reserve(lbrs.len() * 2 - self.lbr_active_pool.len());
                }
                if self.lbr_touched.capacity() < lbrs.len() {
                    self.lbr_touched
                        .reserve(lbrs.len() - self.lbr_touched.len());
                }
                if self.raw_hits.capacity() < 64 {
                    self.raw_hits.reserve(64 - self.raw_hits.len());
                }
                if self.spawned_suffixes.capacity() < 32 {
                    self.spawned_suffixes
                        .reserve(32 - self.spawned_suffixes.len());
                }
                if self.active_suffixes.capacity() < 16 {
                    self.active_suffixes
                        .reserve(16 - self.active_suffixes.len());
                }
            }
            _ => {}
        }
        self.bound = true;
    }
}

pub(crate) struct ReportDeliverer<'a, F> {
    pub reports: &'a [PackedReport],
    pub ekey_layout: MmBitLayout,
    pub dedup_layout: MmBitLayout,
    pub exhausted_buf: &'a mut [u8],
    pub exhausted_dirty: &'a mut bool,
    pub dedup_bufs: &'a mut [Vec<u8>; 2],
    pub dedup_offsets: [u64; 2],
    pub window_history: &'a [u8],
    pub window_chunk: &'a [u8],
    pub window_base_offset: u64,
    pub simd_level: SimdLevel,
    pub callback: F,
}

impl<'a, F> ReportDeliverer<'a, F>
where
    F: FnMut(MatchEvent) -> ScanControl,
{
    pub fn new(
        reports: &'a [PackedReport],
        ekey_count: u32,
        dedup_count: u32,
        exhausted_buf: &'a mut [u8],
        exhausted_dirty: &'a mut bool,
        dedup_bufs: &'a mut [Vec<u8>; 2],
        clear_exhausted: bool,
        callback: F,
    ) -> Self {
        let ekey_layout = MmBitLayout::new(ekey_count);
        let dedup_layout = MmBitLayout::new(dedup_count);
        if clear_exhausted && *exhausted_dirty {
            MmBitMut::new(ekey_layout, exhausted_buf).clear_all();
            *exhausted_dirty = false;
        }
        Self {
            reports,
            ekey_layout,
            dedup_layout,
            exhausted_buf,
            exhausted_dirty,
            dedup_bufs,
            dedup_offsets: [u64::MAX, u64::MAX],
            window_history: &[],
            window_chunk: &[],
            window_base_offset: 0,
            simd_level: SimdLevel::Scalar,
            callback,
        }
    }

    #[inline]
    pub fn with_window(
        mut self,
        history: &'a [u8],
        chunk: &'a [u8],
        base_offset: u64,
        simd_level: SimdLevel,
    ) -> Self {
        self.window_history = history;
        self.window_chunk = chunk;
        self.window_base_offset = base_offset;
        self.simd_level = simd_level;
        self
    }

    #[inline]
    fn slice_span(&self, start: u64, to: u64) -> (&[u8], &[u8]) {
        if start >= to {
            return (&[], &[]);
        }
        let base = self.window_base_offset;
        let hist_len = self.window_history.len() as u64;
        let hist_origin = base.saturating_sub(hist_len);
        let chunk_end = base.saturating_add(self.window_chunk.len() as u64);

        let clamped_start = start.max(hist_origin).min(chunk_end);
        let clamped_end = to.max(hist_origin).min(chunk_end);
        if clamped_start >= clamped_end {
            return (&[], &[]);
        }

        let hist_part = if clamped_start < base && hist_len > 0 {
            let h_from = (clamped_start - hist_origin) as usize;
            let h_to = (clamped_end.min(base) - hist_origin) as usize;
            &self.window_history[h_from..h_to]
        } else {
            &[]
        };

        let chunk_part = if clamped_end > base && !self.window_chunk.is_empty() {
            let c_from = (clamped_start.max(base) - base) as usize;
            let c_to = (clamped_end - base) as usize;
            &self.window_chunk[c_from..c_to]
        } else {
            &[]
        };

        (hist_part, chunk_part)
    }

    #[inline]
    pub fn deliver(&mut self, rep_id: ReportId, raw_to: u64, known_from: Option<u64>) -> bool {
        self.deliver_status(rep_id, raw_to, known_from).0
    }

    #[inline]
    pub fn deliver_status(
        &mut self,
        rep_id: ReportId,
        raw_to: u64,
        known_from: Option<u64>,
    ) -> (bool, Option<u64>) {
        let rep = &self.reports[rep_id.0 as usize];
        if (rep.flags & PACKED_REPORT_EXTERNAL) == 0 {
            return (true, None);
        }
        let adjusted = (raw_to as i64) + (rep.offset_adjust as i64);
        if adjusted < 0 {
            return (true, None);
        }
        let to = adjusted as u64;
        if to < rep.min_offset || to > rep.max_offset {
            return (true, None);
        }
        let from = if (rep.flags & PACKED_REPORT_SOM_LEFT) != 0 {
            known_from.unwrap_or(0)
        } else {
            0
        };
        if rep.min_length > 0 {
            let start = known_from.unwrap_or(0);
            if to.saturating_sub(start) < rep.min_length {
                return (true, None);
            }
        }
        if (rep.flags & PACKED_REPORT_ENTROPY_BOUNDS) != 0 {
            let raw_start = match known_from {
                Some(s) if s != crate::som::SOM_PAST_HORIZON => s,
                _ => 0,
            };
            let start = raw_start.min(to);
            let (s1, s2) = self.slice_span(start, to);
            let mut h =
                dredge_simd::entropy::shannon_entropy_slices(s1, s2, false, self.simd_level);
            let mut h_q8 = dredge_simd::entropy::clamp_entropy_to_q8(h);
            let min_q8 = (rep.role_id & 0xFFFF) as u16;
            let max_q8 = (rep.role_id >> 16) as u16;
            // Re-verify with Scalar reference whenever the quantized Q8.8 value sits within
            // ±1 of either rule bound, guaranteeing exact cross-ISA match decisions even on
            // maximally skewed 256-bin histograms.
            if self.simd_level != SimdLevel::Scalar
                && (h_q8.abs_diff(min_q8) <= 1 || h_q8.abs_diff(max_q8) <= 1)
            {
                h = dredge_simd::entropy::shannon_entropy_slices(s1, s2, false, SimdLevel::Scalar);
                h_q8 = dredge_simd::entropy::clamp_entropy_to_q8(h);
            }
            if h_q8 < min_q8 || h_q8 > max_q8 {
                return (true, None);
            }
        }
        if rep.ekey != u32::MAX
            && MmBitMut::new(self.ekey_layout, self.exhausted_buf).contains(rep.ekey)
        {
            return (true, None);
        }
        let parity = (to & 1) as usize;
        if self.dedup_offsets[parity] != to {
            MmBitMut::new(self.dedup_layout, &mut self.dedup_bufs[parity]).clear_all();
            self.dedup_offsets[parity] = to;
        }
        {
            let mut dmut = MmBitMut::new(self.dedup_layout, &mut self.dedup_bufs[parity]);
            if dmut.contains(rep.dedup_key) {
                return (true, None);
            }
            dmut.set(rep.dedup_key);
        }
        if rep.ekey != u32::MAX {
            MmBitMut::new(self.ekey_layout, self.exhausted_buf).set(rep.ekey);
            *self.exhausted_dirty = true;
        }
        if (rep.flags & PACKED_REPORT_QUIET) != 0 {
            return (true, Some(to));
        }
        let cont = (self.callback)(MatchEvent {
            id: PatternId(rep.pattern_id),
            from,
            to,
        }) == ScanControl::Continue;
        (cont, Some(to))
    }
}

pub struct Database<M: ScanMode> {
    pub(crate) slab: AlignedSlab,
    pub(crate) simd_level: SimdLevel,
    root_offset: u32,
    rose_init_state: Box<[u8]>,
    stream_template: Box<[u64]>,
    stream_state_len: u32,
    stream_ekey_len: u32,
    stream_hist_cap: u16,
    marker: PhantomData<fn() -> M>,
}

impl<M: ScanMode> Clone for Database<M> {
    fn clone(&self) -> Self {
        Self {
            slab: self.slab.clone(),
            simd_level: self.simd_level,
            root_offset: self.root_offset,
            rose_init_state: self.rose_init_state.clone(),
            stream_template: self.stream_template.clone(),
            stream_state_len: self.stream_state_len,
            stream_ekey_len: self.stream_ekey_len,
            stream_hist_cap: self.stream_hist_cap,
            marker: PhantomData,
        }
    }
}

impl<M: ScanMode> Database<M> {
    pub(crate) fn from_slab(slab: AlignedSlab, simd_level: SimdLevel) -> Self {
        let hdr = slab.header().unwrap();
        let root_offset = hdr.root_offset;
        let root = slab
            .get_pod(Offset::<EngineRootHeader>::from_raw(root_offset))
            .unwrap();
        let mut rose_init_state = Box::<[u8]>::default();
        let mut stream_template = Box::<[u64]>::default();
        let mut stream_state_len = 0u32;
        let mut stream_ekey_len = 0u32;
        let mut stream_hist_cap = 0u16;

        if root.engine_kind == ROOT_KIND_ROSE {
            let rose = slab
                .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
                .unwrap();
            let state_len = rose.total_stream_bytes as usize;
            let mut init_vec = vec![0u8; state_len];
            init_rose_state_ex(&slab, rose, &mut init_vec, true);

            if M::TAG == ModeTag::Streaming {
                let ekey_len = MmBitLayout::new(root.ekey_count).byte_len();
                let hist_cap = root.history_len as usize;
                let total_words = (state_len + ekey_len + hist_cap + STREAM_INLINE_LBR_CAP)
                    .max(8)
                    .div_ceil(8);
                let mut words = vec![0u64; total_words];
                bytemuck::cast_slice_mut(&mut words)[..state_len].copy_from_slice(&init_vec);
                stream_template = words.into_boxed_slice();
                stream_state_len = state_len as u32;
                stream_ekey_len = ekey_len as u32;
                stream_hist_cap = hist_cap as u16;
            }
            rose_init_state = init_vec.into_boxed_slice();
        }

        Self {
            slab,
            simd_level,
            root_offset,
            rose_init_state,
            stream_template,
            stream_state_len,
            stream_ekey_len,
            stream_hist_cap,
            marker: PhantomData,
        }
    }

    pub fn to_bytes(&self) -> &[u8] {
        self.slab.as_bytes()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DatabaseError> {
        let runtime = host_platform();
        let slab = AlignedSlab::from_serialized(bytes, M::TAG, runtime)?;
        let header = slab.header()?;
        let db_plat =
            Platform::decode(header.platform_raw).ok_or(DatabaseError::UnsupportedPlatform)?;
        let level = if db_plat.simd_level == SimdLevel::Scalar {
            runtime.simd_level
        } else {
            runtime.simd_level.min(db_plat.simd_level)
        };
        Ok(Self::from_slab(slab, level))
    }

    pub fn alloc_scratch(&self) -> Scratch {
        let mut scratch = Scratch::new();
        scratch.grow_for(self);
        scratch
    }

    #[inline]
    pub(crate) fn root_header(&self) -> &EngineRootHeader {
        self.slab
            .get_pod(Offset::<EngineRootHeader>::from_raw(self.root_offset))
            .unwrap()
    }
}

impl Database<Block> {
    pub fn scan<F>(
        &self,
        data: &[u8],
        scratch: &mut Scratch,
        on_match: F,
    ) -> Result<ScanStatus, ScanError>
    where
        F: FnMut(MatchEvent) -> ScanControl,
    {
        let root = self.root_header();
        if !scratch.bound
            || scratch.ekey_cap < root.ekey_count
            || scratch.dedup_cap < root.dedup_key_count
            || scratch.work_buf.len() * 8 < root.scratch_state_bytes as usize
        {
            return Err(ScanError::IncompatibleScratch);
        }

        let reports = self.slab.get_slice(root.reports).unwrap();
        let bos_reps = self.slab.get_slice(root.bos_reports).unwrap();
        let empty_eod_reps = self.slab.get_slice(root.empty_eod_reports).unwrap();

        let Scratch {
            exhausted_buf,
            exhausted_dirty,
            dedup_bufs,
            som_slots,
            work_buf,
            auto_scratch,
            active_lbr_bytes,
            active_suffixes,
            tail_overflow,
            lbr_slot_map,
            lbr_active_pool,
            lbr_touched,
            raw_hits,
            spawned_suffixes,
            lazy_dfa,
            rose_lazy_caches,
            ..
        } = scratch;

        let mut deliverer = ReportDeliverer::new(
            reports,
            root.ekey_count,
            root.dedup_key_count,
            exhausted_buf,
            exhausted_dirty,
            dedup_bufs,
            true,
            on_match,
        )
        .with_window(&[], data, 0, self.simd_level);

        for &rep_id in bos_reps {
            if !deliverer.deliver(rep_id, 0, Some(0)) {
                return Ok(ScanStatus::Terminated);
            }
        }
        if data.is_empty() && root.engine_kind != ROOT_KIND_ROSE {
            for &rep_id in empty_eod_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    return Ok(ScanStatus::Terminated);
                }
            }
            return Ok(ScanStatus::Completed);
        }

        if root.engine_kind == ROOT_KIND_PURE_LITERAL {
            let ReportDeliverer {
                exhausted_buf: ex_buf,
                exhausted_dirty: ex_dirty,
                dedup_bufs: d_bufs,
                mut dedup_offsets,
                mut callback,
                ekey_layout,
                dedup_layout,
                ..
            } = deliverer;
            let pure_hdr = self
                .slab
                .get_pod(Offset::<PureLiteralHeader>::from_raw(root.engine_offset))
                .unwrap();
            let mut sep_hits = smallvec::SmallVec::<[(usize, ReportId); 16]>::new();
            if !pure_hdr.sep.is_null() {
                let sep_hdr = self.slab.get_pod(pure_hdr.sep).unwrap();
                collect_sep_hits(
                    &self.slab,
                    sep_hdr,
                    0,
                    data,
                    None,
                    self.simd_level,
                    &mut sep_hits,
                );
            }
            let mut sep_cursor = 0usize;
            let mut exhausted_set_count = 0u32;
            let mut user_terminated = false;

            let mut fire_one = |rep_id: ReportId,
                                to: u64,
                                from: u64,
                                ex_slice: &mut [u8],
                                ex_set_cnt: &mut u32,
                                terminated: &mut bool|
             -> bool {
                let rep = &reports[rep_id.0 as usize];
                if to < rep.min_offset || to > rep.max_offset {
                    return true;
                }
                if rep.min_length > 0 && to.saturating_sub(from) < rep.min_length {
                    return true;
                }
                if rep.ekey != u32::MAX && MmBitMut::new(ekey_layout, ex_slice).contains(rep.ekey) {
                    return true;
                }
                let parity = (to & 1) as usize;
                if dedup_offsets[parity] != to {
                    MmBitMut::new(dedup_layout, &mut d_bufs[parity]).clear_all();
                    dedup_offsets[parity] = to;
                }
                {
                    let mut dmut = MmBitMut::new(dedup_layout, &mut d_bufs[parity]);
                    if dmut.contains(rep.dedup_key) {
                        return true;
                    }
                    dmut.set(rep.dedup_key);
                }
                if rep.ekey != u32::MAX {
                    MmBitMut::new(ekey_layout, ex_slice).set(rep.ekey);
                    *ex_set_cnt += 1;
                }
                if (rep.flags & PACKED_REPORT_QUIET) != 0 {
                    return true;
                }
                let ev_from = if (rep.flags & PACKED_REPORT_SOM_LEFT) != 0 {
                    from
                } else {
                    0
                };
                if callback(MatchEvent {
                    id: PatternId(rep.pattern_id),
                    from: ev_from,
                    to,
                }) == ScanControl::Terminate
                {
                    *terminated = true;
                    return false;
                }
                true
            };

            if !pure_hdr.hwlm.is_null() {
                let table = self.slab.get_pod(pure_hdr.hwlm).unwrap();
                let mut groups = u64::MAX;
                let ex_opt = if root.ekey_count > 0 {
                    Some((ekey_layout, &mut ex_buf[..]))
                } else {
                    None
                };
                exec_hwlm_ex(
                    &self.slab,
                    table,
                    &[],
                    data,
                    &mut groups,
                    ex_opt,
                    self.simd_level,
                    &mut |rep_id, end_pos, match_len, _g, ex_slice_opt| {
                        let empty_ex: &mut [u8] = &mut [];
                        let ex_s = ex_slice_opt.unwrap_or(empty_ex);
                        while sep_cursor < sep_hits.len() && sep_hits[sep_cursor].0 <= end_pos {
                            let (sp, srep) = sep_hits[sep_cursor];
                            sep_cursor += 1;
                            let sto = (sp as u64) + 1;
                            if !fire_one(
                                srep,
                                sto,
                                sto - 1,
                                ex_s,
                                &mut exhausted_set_count,
                                &mut user_terminated,
                            ) {
                                return false;
                            }
                        }
                        let to = (end_pos as u64) + 1;
                        let from = to.saturating_sub(match_len as u64);
                        if !fire_one(
                            rep_id,
                            to,
                            from,
                            ex_s,
                            &mut exhausted_set_count,
                            &mut user_terminated,
                        ) {
                            return false;
                        }
                        if pure_hdr.all_singlematch != 0
                            && root.ekey_count > 0
                            && exhausted_set_count >= root.ekey_count
                            && sep_cursor >= sep_hits.len()
                        {
                            return false;
                        }
                        true
                    },
                );
            }

            if !user_terminated {
                while sep_cursor < sep_hits.len() {
                    let (sp, srep) = sep_hits[sep_cursor];
                    sep_cursor += 1;
                    let sto = (sp as u64) + 1;
                    if !fire_one(
                        srep,
                        sto,
                        sto - 1,
                        ex_buf,
                        &mut exhausted_set_count,
                        &mut user_terminated,
                    ) {
                        break;
                    }
                }
            }
            if exhausted_set_count > 0 {
                *ex_dirty = true;
            }

            return if user_terminated {
                Ok(ScanStatus::Terminated)
            } else {
                Ok(ScanStatus::Completed)
            };
        }

        let completed = match root.engine_kind {
            ROOT_KIND_PURE_LITERAL => unreachable!(),
            ROOT_KIND_AUTOMATON => {
                let auto = self
                    .slab
                    .get_pod(Offset::<AutomatonHeader>::from_raw(root.engine_offset))
                    .unwrap();
                exec_automaton_block(
                    &self.slab,
                    auto,
                    lazy_dfa,
                    data,
                    self.simd_level,
                    &mut |rep_id: ReportId, end_offset: usize| {
                        deliverer.deliver(rep_id, end_offset as u64, None)
                    },
                )
            }
            ROOT_KIND_ROSE => {
                if data.is_empty() {
                    for &rep_id in empty_eod_reps {
                        if !deliverer.deliver(rep_id, 0, Some(0)) {
                            return Ok(ScanStatus::Terminated);
                        }
                    }
                }
                let rose = self
                    .slab
                    .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
                    .unwrap();
                active_lbr_bytes.clear();
                active_suffixes.clear();
                tail_overflow.clear();
                let work_bytes: &mut [u8] = bytemuck::cast_slice_mut(work_buf);
                let auto_bytes: &mut [u8] = bytemuck::cast_slice_mut(auto_scratch);
                work_bytes[..self.rose_init_state.len()].copy_from_slice(&self.rose_init_state);
                exec_rose_chunk(
                    &self.slab,
                    rose,
                    work_bytes,
                    active_lbr_bytes,
                    active_suffixes,
                    tail_overflow,
                    lbr_slot_map,
                    lbr_active_pool,
                    lbr_touched,
                    raw_hits,
                    spawned_suffixes,
                    rose_lazy_caches,
                    auto_bytes,
                    som_slots,
                    &[],
                    data,
                    0,
                    true,
                    None,
                    self.simd_level,
                    &mut deliverer,
                )
            }
            _ => unreachable!(),
        };

        if completed {
            Ok(ScanStatus::Completed)
        } else {
            Ok(ScanStatus::Terminated)
        }
    }

    /// Scans `data` while updating `acc` with its byte frequency histogram using the
    /// database's active SIMD level.
    pub fn scan_with_entropy<F>(
        &self,
        data: &[u8],
        scratch: &mut Scratch,
        acc: &mut dredge_simd::entropy::EntropyAccumulator,
        caseless_entropy: bool,
        on_match: F,
    ) -> Result<ScanStatus, ScanError>
    where
        F: FnMut(MatchEvent) -> ScanControl,
    {
        acc.update_with_level(data, caseless_entropy, self.simd_level);
        self.scan(data, scratch, on_match)
    }
}

#[derive(Clone, Debug)]
pub struct Compiler {
    platform: Platform,
    literal_backend: LiteralBackend,
    automaton_backend: AutomatonBackend,
    compact_mphf: bool,
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Compiler {
    pub fn new() -> Self {
        Self {
            platform: host_platform(),
            literal_backend: LiteralBackend::Auto,
            automaton_backend: AutomatonBackend::Auto,
            compact_mphf: false,
        }
    }

    pub fn with_platform(mut self, platform: Platform) -> Self {
        self.platform = platform;
        self
    }

    pub fn with_literal_backend(mut self, backend: LiteralBackend) -> Self {
        self.literal_backend = backend;
        self
    }

    pub fn with_automaton_backend(mut self, backend: AutomatonBackend) -> Self {
        self.automaton_backend = backend;
        self
    }

    pub fn with_compact_mphf(mut self, enable: bool) -> Self {
        self.compact_mphf = enable;
        self
    }

    pub fn compile_block(&self, patterns: &[Pattern<'_>]) -> Result<Database<Block>, CompileError> {
        let slab = self.compile_mode(patterns, ModeTag::Block, SomHorizon::Large)?;
        Ok(Database::from_slab(slab, self.platform.simd_level))
    }

    pub fn compile_streaming(
        &self,
        patterns: &[Pattern<'_>],
        horizon: SomHorizon,
    ) -> Result<Database<Streaming>, CompileError> {
        let slab = self.compile_mode(patterns, ModeTag::Streaming, horizon)?;
        Ok(Database::from_slab(slab, self.platform.simd_level))
    }

    pub fn compile_vectored(
        &self,
        patterns: &[Pattern<'_>],
    ) -> Result<Database<Vectored>, CompileError> {
        let slab = self.compile_mode(patterns, ModeTag::Vectored, SomHorizon::Large)?;
        Ok(Database::from_slab(slab, self.platform.simd_level))
    }

    fn compile_mode(
        &self,
        patterns: &[Pattern<'_>],
        mode: ModeTag,
        horizon: SomHorizon,
    ) -> Result<AlignedSlab, CompileError> {
        if patterns.is_empty() {
            return Err(CompileError::EmptyPatternSet);
        }

        for pat in patterns {
            validate_flags(pat.flags)
                .map_err(|source| CompileError::InvalidPattern { id: pat.id, source })?;
            if let Some(ext) = pat.ext {
                ext.validate()
                    .map_err(|source| CompileError::InvalidPattern { id: pat.id, source })?;
            }
        }

        if mode == ModeTag::Block
            && let Some(slab) = self.try_compile_pure_literals(patterns, mode, horizon)?
        {
            return Ok(slab);
        }

        let needs_rose = mode != ModeTag::Block
            || patterns.len() > 8
            || patterns.iter().any(|p| {
                matches!(p.expression, Expression::Logical(_))
                    || p.flags.intersects(
                        PatternFlags::COMBINATION
                            | PatternFlags::SOM_LEFTMOST
                            | PatternFlags::QUIET
                            | PatternFlags::EXTENDED_BOOL,
                    )
                    || p.ext.is_some_and(|e| {
                        e.edit_distance.is_some()
                            || e.hamming_distance.is_some()
                            || e.min_length.unwrap_or(0) > 0
                            || e.has_entropy_bounds()
                    })
            });

        if needs_rose {
            return self.compile_rose_pipeline(patterns, mode, horizon);
        }

        if mode == ModeTag::Block
            && let Ok(rose_slab) = self.compile_rose_pipeline(patterns, mode, horizon)
        {
            let hdr = rose_slab.header().unwrap();
            let root = rose_slab
                .get_pod(Offset::<EngineRootHeader>::from_raw(hdr.root_offset))
                .unwrap();
            if root.engine_kind == ROOT_KIND_ROSE {
                let rose = rose_slab
                    .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
                    .unwrap();
                if !rose.floating_hwlm.is_null() && rose.outfixes.is_empty() {
                    return Ok(rose_slab);
                }
            }
        }

        match self.compile_automata_pipeline(patterns, mode, horizon) {
            Ok(slab) => Ok(slab),
            Err(
                CompileError::ResourceLimit { .. }
                | CompileError::Unsupported { .. }
                | CompileError::Syntax { .. },
            ) => self.compile_rose_pipeline(patterns, mode, horizon),
            Err(e) => Err(e),
        }
    }

    fn compile_rose_pipeline(
        &self,
        patterns: &[Pattern<'_>],
        mode: ModeTag,
        horizon: SomHorizon,
    ) -> Result<AlignedSlab, CompileError> {
        let mut rm = ReportManager::new();
        let mut builder = BytecodeBuilder::new_with_backends(
            mode,
            self.platform,
            self.literal_backend,
            self.automaton_backend,
        )
        .with_compact_mphf(self.compact_mphf);
        let artifacts = compile_rose(&mut builder, patterns, &mut rm, self.platform)?;
        let rose_hdr = *builder.peek_pod(artifacts.rose_offset);
        let packed_reports = rm.to_packed_vec();
        let reports_off = builder.push_slice(&packed_reports);
        let bos_off = builder.push_slice(&artifacts.bos_reports);
        let eeod_off = builder.push_slice(&artifacts.empty_eod_reports);

        let som_slot_count = (rose_hdr.max_som_states * 2).max(16);
        let ekey_bytes = MmBitLayout::new(rm.exhaustion_key_count()).byte_len() as u32;
        let full_stream_bytes = if mode == ModeTag::Block {
            0
        } else {
            (artifacts.stream_state_bytes
                + ekey_bytes
                + artifacts.history_len
                + (STREAM_INLINE_LBR_CAP as u32))
                .max(8)
                .next_multiple_of(8)
                + (core::mem::size_of::<Stream>() as u32)
        };

        let root_off = builder.push_pod(&EngineRootHeader {
            reports: reports_off,
            bos_reports: bos_off,
            empty_eod_reports: eeod_off,
            ekey_count: rm.exhaustion_key_count(),
            dedup_key_count: rm.dedup_key_count(),
            som_slot_count,
            history_len: artifacts.history_len,
            stream_state_bytes: full_stream_bytes,
            scratch_state_bytes: artifacts.scratch_state_bytes,
            engine_offset: artifacts.rose_offset.raw_offset(),
            engine_kind: ROOT_KIND_ROSE,
            som_horizon_bytes: horizon.slot_bytes() as u8,
            pad: [0; 2],
        });

        Ok(builder.finish(root_off.raw_offset()))
    }

    fn try_compile_pure_literals(
        &self,
        patterns: &[Pattern<'_>],
        mode: ModeTag,
        horizon: SomHorizon,
    ) -> Result<Option<AlignedSlab>, CompileError> {
        if patterns.iter().any(|p| {
            matches!(p.expression, Expression::Logical(_))
                || p.flags.intersects(
                    PatternFlags::COMBINATION | PatternFlags::QUIET | PatternFlags::EXTENDED_BOOL,
                )
                || p.ext.is_some_and(|e| {
                    e.edit_distance.is_some()
                        || e.hamming_distance.is_some()
                        || e.has_entropy_bounds()
                })
        }) {
            return Ok(None);
        }

        let mut rm = ReportManager::new();
        let mut lits = Vec::with_capacity(patterns.len());
        let mut sep_entries = Vec::new();
        let mut max_hist = 0u32;
        let all_singlematch = !patterns.is_empty()
            && patterns
                .iter()
                .all(|p| p.flags.contains(PatternFlags::SINGLEMATCH));

        for pat in patterns {
            match pat.expression {
                Expression::Literal(raw_bytes) => {
                    if raw_bytes.is_empty() {
                        return Err(CompileError::MatchesEmpty { id: pat.id });
                    }
                    if let Some(ext) = pat.ext {
                        if let Some(max_o) = ext.max_offset
                            && (raw_bytes.len() as u64) > max_o
                        {
                            return Err(CompileError::VacuousImpossible { id: pat.id });
                        }
                        if let Some(min_l) = ext.min_length
                            && (raw_bytes.len() as u64) < min_l
                        {
                            return Err(CompileError::VacuousImpossible { id: pat.id });
                        }
                    }
                    let som = if pat.flags.contains(PatternFlags::SOM_LEFTMOST) {
                        SomMode::Leftmost
                    } else {
                        SomMode::None
                    };
                    let report_id = rm.register_external(pat.id, pat.flags, pat.ext, som);
                    let ekey = match rm.get(report_id).kind {
                        ReportKind::External { ekey, .. } => ekey.0,
                        ReportKind::InternalRole { .. } => u32::MAX,
                    };
                    let is_ci = pat.flags.contains(PatternFlags::CASELESS);
                    if raw_bytes.len() == 1
                        && ekey != u32::MAX
                        && pat.ext.is_none_or(|e| e.min_length.unwrap_or(0) <= 1)
                    {
                        let ext_v = pat.ext.unwrap_or_default();
                        sep_entries.push(SepEntry::from_single_byte(
                            raw_bytes[0],
                            is_ci,
                            ext_v.min_offset.unwrap_or(0),
                            ext_v.max_offset.unwrap_or(u64::MAX),
                            report_id,
                            ekey,
                        ));
                    } else {
                        max_hist = max_hist.max(raw_bytes.len().saturating_sub(1) as u32);
                        lits.push(LiteralDef {
                            bytes: raw_bytes.to_vec(),
                            caseless: is_ci,
                            groups: 1,
                            report_id,
                            ekey,
                            bucket: 0,
                        });
                    }
                }
                Expression::Regex(expr_str) => {
                    let Ok(parsed) = parse_regex_pattern(pat.id, expr_str, pat.flags) else {
                        return Ok(None);
                    };
                    let Some(exact_lits) = is_pure_unanchored_exact_literals(&parsed) else {
                        return Ok(None);
                    };
                    if let Some(ext) = pat.ext {
                        let min_lit = exact_lits.iter().map(|b| b.len() as u64).min().unwrap_or(1);
                        let max_lit = exact_lits.iter().map(|b| b.len() as u64).max().unwrap_or(1);
                        if let Some(max_o) = ext.max_offset
                            && min_lit > max_o
                        {
                            return Err(CompileError::VacuousImpossible { id: pat.id });
                        }
                        if let Some(min_l) = ext.min_length
                            && max_lit < min_l
                        {
                            return Err(CompileError::VacuousImpossible { id: pat.id });
                        }
                    }
                    let som = if parsed.effective_flags.contains(PatternFlags::SOM_LEFTMOST) {
                        SomMode::Leftmost
                    } else {
                        SomMode::None
                    };
                    let report_id =
                        rm.register_external(pat.id, parsed.effective_flags, pat.ext, som);
                    let ekey = match rm.get(report_id).kind {
                        ReportKind::External { ekey, .. } => ekey.0,
                        ReportKind::InternalRole { .. } => u32::MAX,
                    };
                    let is_ci = parsed.extracted.literals_caseless;
                    if ekey != u32::MAX
                        && pat.ext.is_none_or(|e| e.min_length.unwrap_or(0) <= 1)
                        && exact_lits.iter().any(|b| b.len() == 1)
                    {
                        let ext_v = pat.ext.unwrap_or_default();
                        let mut sep_reach = crate::common::CharReach::empty();
                        for bytes in exact_lits {
                            if bytes.len() == 1 {
                                if is_ci {
                                    sep_reach |=
                                        crate::common::CharReach::from_byte_caseless(bytes[0]);
                                } else {
                                    sep_reach.set(bytes[0]);
                                }
                            } else {
                                max_hist = max_hist.max(bytes.len().saturating_sub(1) as u32);
                                lits.push(LiteralDef {
                                    bytes,
                                    caseless: is_ci,
                                    groups: 1,
                                    report_id,
                                    ekey: u32::MAX,
                                    bucket: 0,
                                });
                            }
                        }
                        if !sep_reach.is_empty() {
                            sep_entries.push(SepEntry::from_reach(
                                sep_reach,
                                ext_v.min_offset.unwrap_or(0),
                                ext_v.max_offset.unwrap_or(u64::MAX),
                                report_id,
                                ekey,
                            ));
                        }
                    } else {
                        for bytes in exact_lits {
                            max_hist = max_hist.max(bytes.len().saturating_sub(1) as u32);
                            lits.push(LiteralDef {
                                bytes,
                                caseless: is_ci,
                                groups: 1,
                                report_id,
                                ekey,
                                bucket: 0,
                            });
                        }
                    }
                }
                Expression::Logical(_) => return Ok(None),
            }
        }

        let mut builder = BytecodeBuilder::new_with_backends(
            mode,
            self.platform,
            self.literal_backend,
            self.automaton_backend,
        )
        .with_compact_mphf(self.compact_mphf);
        let hwlm_off = if lits.is_empty() {
            Offset::null()
        } else {
            compile_hwlm(&mut builder, lits, self.platform)
        };
        let sep_off = if sep_entries.is_empty() {
            Offset::null()
        } else {
            compile_sep(&mut builder, &sep_entries)
        };
        let pure_off = builder.push_pod(&PureLiteralHeader {
            hwlm: hwlm_off,
            sep: sep_off,
            all_singlematch: u8::from(all_singlematch),
            pad: [0; 7],
        });
        let packed_reports = rm.to_packed_vec();
        let reports_off = builder.push_slice(&packed_reports);

        let ekey_bytes = MmBitLayout::new(rm.exhaustion_key_count()).byte_len() as u32;
        let stream_state_bytes = if mode == ModeTag::Block {
            0
        } else {
            16 + max_hist + ekey_bytes
        };

        let root_off = builder.push_pod(&EngineRootHeader {
            reports: reports_off,
            bos_reports: SliceOffset::empty(),
            empty_eod_reports: SliceOffset::empty(),
            ekey_count: rm.exhaustion_key_count(),
            dedup_key_count: rm.dedup_key_count(),
            som_slot_count: 0,
            history_len: max_hist,
            stream_state_bytes,
            scratch_state_bytes: 0,
            engine_offset: pure_off.raw_offset(),
            engine_kind: ROOT_KIND_PURE_LITERAL,
            som_horizon_bytes: horizon.slot_bytes() as u8,
            pad: [0; 2],
        });

        Ok(Some(builder.finish(root_off.raw_offset())))
    }

    fn compile_automata_pipeline(
        &self,
        patterns: &[Pattern<'_>],
        mode: ModeTag,
        horizon: SomHorizon,
    ) -> Result<AlignedSlab, CompileError> {
        let mut rm = ReportManager::new();
        let mut graphs = Vec::with_capacity(patterns.len());

        for pat in patterns {
            match pat.expression {
                Expression::Regex(expr_str) => {
                    let parsed = parse_regex_pattern(pat.id, expr_str, pat.flags).map_err(|e| {
                        CompileError::Syntax {
                            id: pat.id,
                            message: e.to_string(),
                        }
                    })?;
                    let g = build_pattern_graph(&parsed, pat.ext, &mut rm)?;
                    graphs.push(g);
                }
                Expression::Literal(bytes) => {
                    let escaped = escape_bytes_to_regex(bytes);
                    let parsed = parse_regex_pattern(pat.id, &escaped, pat.flags).map_err(|e| {
                        CompileError::Syntax {
                            id: pat.id,
                            message: e.to_string(),
                        }
                    })?;
                    let g = build_pattern_graph(&parsed, pat.ext, &mut rm)?;
                    graphs.push(g);
                }
                Expression::Logical(_) => {
                    return Err(CompileError::Unsupported {
                        id: pat.id,
                        reason: "logical combination requires Rose pipeline",
                    });
                }
            }
        }

        let merged = merge_graphs(&graphs);
        let mut bos_reps: Vec<ReportId> = Vec::new();
        bos_reps.extend_from_slice(&merged.vertices[NG_START].accept_reports);
        bos_reps.extend_from_slice(&merged.vertices[NG_START_DS].accept_reports);
        bos_reps.sort_unstable();
        bos_reps.dedup();

        let mut empty_eod_reps: Vec<ReportId> = Vec::new();
        empty_eod_reps.extend_from_slice(&merged.vertices[NG_START].eod_reports);
        empty_eod_reps.extend_from_slice(&merged.vertices[NG_START_DS].eod_reports);
        empty_eod_reps.sort_unstable();
        empty_eod_reps.dedup();

        let mut builder = BytecodeBuilder::new_with_backends(
            mode,
            self.platform,
            self.literal_backend,
            self.automaton_backend,
        )
        .with_compact_mphf(self.compact_mphf);
        let auto_off = crate::nfa::compile_automaton_root(&mut builder, &merged);
        let packed_reports = rm.to_packed_vec();
        let reports_off = builder.push_slice(&packed_reports);
        let bos_off = builder.push_slice(&bos_reps);
        let eeod_off = builder.push_slice(&empty_eod_reps);

        let root_off = builder.push_pod(&EngineRootHeader {
            reports: reports_off,
            bos_reports: bos_off,
            empty_eod_reports: eeod_off,
            ekey_count: rm.exhaustion_key_count(),
            dedup_key_count: rm.dedup_key_count(),
            som_slot_count: 0,
            history_len: 0,
            stream_state_bytes: 64,
            scratch_state_bytes: 256,
            engine_offset: auto_off.raw_offset(),
            engine_kind: ROOT_KIND_AUTOMATON,
            som_horizon_bytes: horizon.slot_bytes() as u8,
            pad: [0; 2],
        });

        Ok(builder.finish(root_off.raw_offset()))
    }
}

pub(crate) fn escape_bytes_to_regex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 4);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "\\x{b:02x}");
    }
    s
}
