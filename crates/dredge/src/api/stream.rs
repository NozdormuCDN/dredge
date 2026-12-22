use crate::api::{
    Database, MatchEvent, ReportDeliverer, ScanControl, ScanStatus, Scratch, Streaming, Vectored,
};
use crate::common::{MmBitLayout, MmBitMut, Offset, ScanError};
use crate::rose::{ActiveSuffix, RoseHeader, exec_rose_chunk};
use crate::som::SOM_PAST_HORIZON;

pub(crate) const STREAM_INLINE_LBR_CAP: usize = 32;
const STREAM_FLAG_BOS_DELIVERED: u8 = 1 << 0;
const STREAM_FLAG_TERMINATED: u8 = 1 << 1;

fn horizon_limit_from_bytes(slot_bytes: u8) -> Option<u64> {
    match slot_bytes {
        2 => Some(u16::MAX as u64),
        4 => Some(u32::MAX as u64),
        _ => None,
    }
}

fn rle_compress(src: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    let mut i = 0usize;
    while i < src.len() {
        let b = src[i];
        if b == 0 || b == 0xFF {
            let mut run = 1usize;
            while i + run < src.len() && src[i + run] == b && run < u16::MAX as usize {
                run += 1;
            }
            out.push(b);
            out.extend_from_slice(&(run as u16).to_le_bytes());
            i += run;
        } else {
            out.push(b);
            i += 1;
        }
    }
}

fn rle_decompress(input: &[u8], cursor: &mut usize) -> Result<Vec<u8>, ScanError> {
    if *cursor + 4 > input.len() {
        return Err(ScanError::CorruptedCompressedStream);
    }
    let expected_len = u32::from_le_bytes(input[*cursor..*cursor + 4].try_into().unwrap()) as usize;
    *cursor += 4;
    let mut out = Vec::with_capacity(expected_len);
    while out.len() < expected_len {
        if *cursor >= input.len() {
            return Err(ScanError::CorruptedCompressedStream);
        }
        let b = input[*cursor];
        *cursor += 1;
        if b == 0 || b == 0xFF {
            if *cursor + 2 > input.len() {
                return Err(ScanError::CorruptedCompressedStream);
            }
            let run = u16::from_le_bytes(input[*cursor..*cursor + 2].try_into().unwrap()) as usize;
            *cursor += 2;
            if run == 0 || out.len() + run > expected_len {
                return Err(ScanError::CorruptedCompressedStream);
            }
            out.resize(out.len() + run, b);
        } else {
            out.push(b);
        }
    }
    Ok(out)
}

#[derive(Clone, Default)]
struct StreamOverflow {
    active_lbr_bytes: Vec<u8>,
    active_suffixes: Vec<ActiveSuffix>,
    tail_overflow: Vec<(u32, u64)>,
}

#[derive(Clone)]
pub struct Stream {
    offset: u64,
    slab_words: Box<[u64]>,
    state_len: u32,
    ekey_len: u32,
    history_cap: u16,
    history_len: u16,
    flags: u8,
    inline_lbr_len: u8,
    extra: Option<Box<StreamOverflow>>,
}

impl Stream {
    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn compress(&self) -> Vec<u8> {
        let raw_bytes: &[u8] = bytemuck::cast_slice(&self.slab_words);
        let st_end = self.state_len as usize;
        let ek_end = st_end + (self.ekey_len as usize);
        let hist_end = ek_end + (self.history_len as usize);
        let inline_off = ek_end + (self.history_cap as usize);
        let mut out = Vec::new();
        out.extend_from_slice(b"DST2");
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&(self.history_cap as u32).to_le_bytes());
        out.push(self.flags);
        rle_compress(&raw_bytes[ek_end..hist_end], &mut out);
        rle_compress(&raw_bytes[st_end..ek_end], &mut out);
        rle_compress(&raw_bytes[..st_end], &mut out);
        if let Some(ref ex) = self.extra {
            rle_compress(&ex.active_lbr_bytes, &mut out);
            out.extend_from_slice(&(ex.active_suffixes.len() as u32).to_le_bytes());
            for suf in &ex.active_suffixes {
                out.extend_from_slice(&suf.suffix_idx.to_le_bytes());
                out.push(u8::from(suf.pending_zero_eod));
                let sb: &[u8] = &bytemuck::cast_slice(&suf.state_words)[..suf.state_len as usize];
                rle_compress(sb, &mut out);
            }
            out.extend_from_slice(&(ex.tail_overflow.len() as u32).to_le_bytes());
            for &(cid, p_end) in &ex.tail_overflow {
                out.extend_from_slice(&cid.to_le_bytes());
                out.extend_from_slice(&p_end.to_le_bytes());
            }
        } else {
            let ilen = self.inline_lbr_len as usize;
            rle_compress(&raw_bytes[inline_off..inline_off + ilen], &mut out);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out
    }
}

fn push_history_inline(hist_buf: &mut [u8], hist_len: &mut u16, cap: usize, chunk: &[u8]) {
    if cap == 0 || chunk.is_empty() {
        return;
    }
    let cur = *hist_len as usize;
    if chunk.len() >= cap {
        hist_buf[..cap].copy_from_slice(&chunk[chunk.len() - cap..]);
        *hist_len = cap as u16;
    } else {
        let total = cur + chunk.len();
        if total > cap {
            let drop_n = total - cap;
            let kept = cur - drop_n;
            hist_buf.copy_within(drop_n..cur, 0);
            hist_buf[kept..kept + chunk.len()].copy_from_slice(chunk);
            *hist_len = cap as u16;
        } else {
            hist_buf[cur..total].copy_from_slice(chunk);
            *hist_len = total as u16;
        }
    }
}

fn push_history(history: &mut Vec<u8>, cap: usize, chunk: &[u8]) {
    if cap == 0 || chunk.is_empty() {
        return;
    }
    if chunk.len() >= cap {
        history.clear();
        history.extend_from_slice(&chunk[chunk.len() - cap..]);
    } else {
        let total = history.len() + chunk.len();
        if total > cap {
            let drop_n = total - cap;
            history.drain(0..drop_n);
        }
        history.extend_from_slice(chunk);
    }
}

impl Database<Streaming> {
    #[inline]
    pub fn open_stream(&self) -> Stream {
        Stream {
            offset: 0,
            slab_words: self.stream_template.clone(),
            state_len: self.stream_state_len,
            ekey_len: self.stream_ekey_len,
            history_cap: self.stream_hist_cap,
            history_len: 0,
            flags: 0,
            inline_lbr_len: 0,
            extra: None,
        }
    }

    pub fn reset_stream(&self, stream: &mut Stream) {
        if stream.slab_words.len() != self.stream_template.len() {
            *stream = self.open_stream();
            return;
        }
        let state_len = self.stream_state_len as usize;
        let ekey_len = self.stream_ekey_len as usize;
        {
            let raw_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut stream.slab_words);
            raw_bytes[..state_len].copy_from_slice(&self.rose_init_state);
            if ekey_len > 0 {
                raw_bytes[state_len..state_len + ekey_len].fill(0);
            }
        }
        stream.offset = 0;
        stream.state_len = self.stream_state_len;
        stream.ekey_len = self.stream_ekey_len;
        stream.history_cap = self.stream_hist_cap;
        stream.history_len = 0;
        stream.flags = 0;
        stream.inline_lbr_len = 0;
        if let Some(ref mut ex) = stream.extra {
            ex.active_lbr_bytes.clear();
            ex.active_suffixes.clear();
            ex.tail_overflow.clear();
        }
    }

    pub fn expand_stream(&self, compressed: &[u8]) -> Result<Stream, ScanError> {
        if compressed.len() < 17 || &compressed[0..4] != b"DST2" {
            return Err(ScanError::CorruptedCompressedStream);
        }
        let root = self.root_header();
        let rose = self
            .slab
            .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
            .unwrap();
        let offset = u64::from_le_bytes(compressed[4..12].try_into().unwrap());
        let history_cap = u32::from_le_bytes(compressed[12..16].try_into().unwrap()) as usize;
        if history_cap != root.history_len as usize {
            return Err(ScanError::IncompatibleStream);
        }
        let flags = compressed[16];
        let mut cursor = 17usize;
        let history = rle_decompress(compressed, &mut cursor)?;
        let exhausted_buf = rle_decompress(compressed, &mut cursor)?;
        let state_buf = rle_decompress(compressed, &mut cursor)?;
        let state_len = rose.total_stream_bytes as usize;
        let ekey_len = MmBitLayout::new(root.ekey_count).byte_len();
        if state_buf.len() != state_len
            || exhausted_buf.len() != ekey_len
            || history.len() > history_cap
        {
            return Err(ScanError::IncompatibleStream);
        }
        let active_lbr_bytes = rle_decompress(compressed, &mut cursor)?;
        if cursor + 4 > compressed.len() {
            return Err(ScanError::CorruptedCompressedStream);
        }
        let suf_count =
            u32::from_le_bytes(compressed[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        let mut active_suffixes = Vec::with_capacity(suf_count);
        for _ in 0..suf_count {
            if cursor + 5 > compressed.len() {
                return Err(ScanError::CorruptedCompressedStream);
            }
            let suffix_idx = u32::from_le_bytes(compressed[cursor..cursor + 4].try_into().unwrap());
            let pending_zero_eod = compressed[cursor + 4] != 0;
            cursor += 5;
            let state_bytes = rle_decompress(compressed, &mut cursor)?;
            let wlen = state_bytes.len().div_ceil(8);
            let mut state_words = smallvec::SmallVec::<[u64; 4]>::from_elem(0u64, wlen);
            bytemuck::cast_slice_mut(&mut state_words)[..state_bytes.len()]
                .copy_from_slice(&state_bytes);
            active_suffixes.push(ActiveSuffix {
                suffix_idx,
                state_len: state_bytes.len() as u16,
                pending_zero_eod,
                state_words,
            });
        }
        if cursor + 4 > compressed.len() {
            return Err(ScanError::CorruptedCompressedStream);
        }
        let ov_count =
            u32::from_le_bytes(compressed[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + ov_count * 12 > compressed.len() {
            return Err(ScanError::CorruptedCompressedStream);
        }
        let mut tail_overflow = Vec::with_capacity(ov_count);
        for _ in 0..ov_count {
            let cid = u32::from_le_bytes(compressed[cursor..cursor + 4].try_into().unwrap());
            let p_end = u64::from_le_bytes(compressed[cursor + 4..cursor + 12].try_into().unwrap());
            cursor += 12;
            tail_overflow.push((cid, p_end));
        }

        let total_words = (state_len + ekey_len + history_cap + STREAM_INLINE_LBR_CAP)
            .max(8)
            .div_ceil(8);
        let mut slab_words = vec![0u64; total_words].into_boxed_slice();
        let mut inline_lbr_len = 0u8;
        let use_inline = active_lbr_bytes.len() <= STREAM_INLINE_LBR_CAP
            && active_suffixes.is_empty()
            && tail_overflow.is_empty();
        {
            let raw_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut slab_words);
            raw_bytes[..state_len].copy_from_slice(&state_buf);
            raw_bytes[state_len..state_len + ekey_len].copy_from_slice(&exhausted_buf);
            raw_bytes[state_len + ekey_len..state_len + ekey_len + history.len()]
                .copy_from_slice(&history);
            if use_inline && !active_lbr_bytes.is_empty() {
                let ioff = state_len + ekey_len + history_cap;
                raw_bytes[ioff..ioff + active_lbr_bytes.len()].copy_from_slice(&active_lbr_bytes);
                inline_lbr_len = active_lbr_bytes.len() as u8;
            }
        }
        let extra = if use_inline {
            None
        } else {
            Some(Box::new(StreamOverflow {
                active_lbr_bytes,
                active_suffixes,
                tail_overflow,
            }))
        };

        Ok(Stream {
            offset,
            slab_words,
            state_len: state_len as u32,
            ekey_len: ekey_len as u32,
            history_cap: history_cap as u16,
            history_len: history.len() as u16,
            flags,
            inline_lbr_len,
            extra,
        })
    }

    pub fn scan_stream<F>(
        &self,
        stream: &mut Stream,
        chunk: &[u8],
        scratch: &mut Scratch,
        on_match: F,
    ) -> Result<ScanStatus, ScanError>
    where
        F: FnMut(MatchEvent) -> ScanControl,
    {
        if (stream.flags & STREAM_FLAG_TERMINATED) != 0 {
            return Ok(ScanStatus::Terminated);
        }
        let root = self.root_header();
        let rose = self
            .slab
            .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
            .unwrap();
        if stream.state_len != rose.total_stream_bytes {
            return Err(ScanError::IncompatibleStream);
        }
        if !scratch.bound
            || scratch.dedup_cap < root.dedup_key_count
            || scratch.auto_scratch.len() * 8 < root.scratch_state_bytes as usize
        {
            return Err(ScanError::IncompatibleScratch);
        }

        let reports = self.slab.get_slice(root.reports).unwrap();
        let bos_reps = self.slab.get_slice(root.bos_reports).unwrap();
        let horizon_limit = horizon_limit_from_bytes(root.som_horizon_bytes);

        let Scratch {
            dedup_bufs,
            som_slots,
            auto_scratch,
            active_lbr_bytes: scratch_lbr_bytes,
            active_suffixes: scratch_suf,
            tail_overflow: scratch_ov,
            lbr_slot_map,
            lbr_active_pool,
            lbr_touched,
            raw_hits,
            spawned_suffixes,
            rose_lazy_caches,
            ..
        } = scratch;

        let st_len = stream.state_len as usize;
        let ek_len = stream.ekey_len as usize;
        let h_cap = stream.history_cap as usize;
        let raw_slab: &mut [u8] = bytemuck::cast_slice_mut(&mut stream.slab_words);
        let (state_buf, after_st) = raw_slab.split_at_mut(st_len);
        let (exhausted_buf, after_ek) = after_st.split_at_mut(ek_len);
        let (hist_region, inline_lbr_region) = after_ek.split_at_mut(h_cap);

        let mut stream_ek_dirty = false;
        let mut deliverer = ReportDeliverer::new(
            reports,
            root.ekey_count,
            root.dedup_key_count,
            exhausted_buf,
            &mut stream_ek_dirty,
            dedup_bufs,
            false,
            on_match,
        )
        .with_window(
            &hist_region[..stream.history_len as usize],
            chunk,
            stream.offset,
            self.simd_level,
        );

        if (stream.flags & STREAM_FLAG_BOS_DELIVERED) == 0 {
            stream.flags |= STREAM_FLAG_BOS_DELIVERED;
            for &rep_id in bos_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    stream.flags |= STREAM_FLAG_TERMINATED;
                    return Ok(ScanStatus::Terminated);
                }
            }
        }

        if chunk.is_empty() {
            return Ok(ScanStatus::Completed);
        }

        let auto_bytes: &mut [u8] = bytemuck::cast_slice_mut(auto_scratch);
        let ok = if let Some(ref mut ex) = stream.extra {
            exec_rose_chunk(
                &self.slab,
                rose,
                state_buf,
                &mut ex.active_lbr_bytes,
                &mut ex.active_suffixes,
                &mut ex.tail_overflow,
                lbr_slot_map,
                lbr_active_pool,
                lbr_touched,
                raw_hits,
                spawned_suffixes,
                rose_lazy_caches,
                auto_bytes,
                som_slots,
                &hist_region[..stream.history_len as usize],
                chunk,
                stream.offset,
                false,
                horizon_limit,
                self.simd_level,
                &mut deliverer,
            )
        } else {
            scratch_lbr_bytes.clear();
            let prev_ilen = stream.inline_lbr_len as usize;
            if prev_ilen > 0 {
                scratch_lbr_bytes.extend_from_slice(&inline_lbr_region[..prev_ilen]);
            }
            scratch_suf.clear();
            scratch_ov.clear();
            let res = exec_rose_chunk(
                &self.slab,
                rose,
                state_buf,
                scratch_lbr_bytes,
                scratch_suf,
                scratch_ov,
                lbr_slot_map,
                lbr_active_pool,
                lbr_touched,
                raw_hits,
                spawned_suffixes,
                rose_lazy_caches,
                auto_bytes,
                som_slots,
                &hist_region[..stream.history_len as usize],
                chunk,
                stream.offset,
                false,
                horizon_limit,
                self.simd_level,
                &mut deliverer,
            );
            if scratch_suf.is_empty()
                && scratch_ov.is_empty()
                && scratch_lbr_bytes.len() <= STREAM_INLINE_LBR_CAP
            {
                let new_ilen = scratch_lbr_bytes.len();
                if new_ilen > 0 {
                    inline_lbr_region[..new_ilen].copy_from_slice(scratch_lbr_bytes);
                }
                stream.inline_lbr_len = new_ilen as u8;
            } else {
                stream.inline_lbr_len = 0;
                stream.extra = Some(Box::new(StreamOverflow {
                    active_lbr_bytes: scratch_lbr_bytes.clone(),
                    active_suffixes: scratch_suf.clone(),
                    tail_overflow: scratch_ov.clone(),
                }));
            }
            res
        };
        push_history_inline(hist_region, &mut stream.history_len, h_cap, chunk);
        stream.offset += chunk.len() as u64;

        if ok {
            Ok(ScanStatus::Completed)
        } else {
            stream.flags |= STREAM_FLAG_TERMINATED;
            Ok(ScanStatus::Terminated)
        }
    }

    pub fn close_stream<F>(
        &self,
        stream: &mut Stream,
        scratch: &mut Scratch,
        on_match: F,
    ) -> Result<ScanStatus, ScanError>
    where
        F: FnMut(MatchEvent) -> ScanControl,
    {
        if (stream.flags & STREAM_FLAG_TERMINATED) != 0 {
            return Ok(ScanStatus::Terminated);
        }
        let root = self.root_header();
        let rose = self
            .slab
            .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
            .unwrap();
        let has_extra_work = if let Some(ref ex) = stream.extra {
            !ex.active_lbr_bytes.is_empty() || !ex.active_suffixes.is_empty()
        } else {
            stream.inline_lbr_len > 0
        };
        if (stream.flags & STREAM_FLAG_BOS_DELIVERED) != 0
            && stream.offset > 0
            && !has_extra_work
            && rose.anchored_autos.is_empty()
            && rose.outfixes.is_empty()
            && rose.som_engines.is_empty()
            && rose.vacuous_combs.is_empty()
        {
            stream.flags |= STREAM_FLAG_TERMINATED;
            return Ok(ScanStatus::Completed);
        }

        let reports = self.slab.get_slice(root.reports).unwrap();
        let bos_reps = self.slab.get_slice(root.bos_reports).unwrap();
        let empty_eod_reps = self.slab.get_slice(root.empty_eod_reports).unwrap();
        let horizon_limit = horizon_limit_from_bytes(root.som_horizon_bytes);

        let Scratch {
            dedup_bufs,
            som_slots,
            auto_scratch,
            active_lbr_bytes: scratch_lbr_bytes,
            active_suffixes: scratch_suf,
            tail_overflow: scratch_ov,
            lbr_slot_map,
            lbr_active_pool,
            lbr_touched,
            raw_hits,
            spawned_suffixes,
            rose_lazy_caches,
            ..
        } = scratch;

        let st_len = stream.state_len as usize;
        let ek_len = stream.ekey_len as usize;
        let h_cap = stream.history_cap as usize;
        let raw_slab: &mut [u8] = bytemuck::cast_slice_mut(&mut stream.slab_words);
        let (state_buf, after_st) = raw_slab.split_at_mut(st_len);
        let (exhausted_buf, after_ek) = after_st.split_at_mut(ek_len);
        let (hist_region, inline_lbr_region) = after_ek.split_at_mut(h_cap);

        let mut stream_ek_dirty = false;
        let mut deliverer = ReportDeliverer::new(
            reports,
            root.ekey_count,
            root.dedup_key_count,
            exhausted_buf,
            &mut stream_ek_dirty,
            dedup_bufs,
            false,
            on_match,
        )
        .with_window(
            &hist_region[..stream.history_len as usize],
            &[],
            stream.offset,
            self.simd_level,
        );

        if (stream.flags & STREAM_FLAG_BOS_DELIVERED) == 0 {
            stream.flags |= STREAM_FLAG_BOS_DELIVERED;
            for &rep_id in bos_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    stream.flags |= STREAM_FLAG_TERMINATED;
                    return Ok(ScanStatus::Terminated);
                }
            }
        }
        if stream.offset == 0 {
            for &rep_id in empty_eod_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    stream.flags |= STREAM_FLAG_TERMINATED;
                    return Ok(ScanStatus::Terminated);
                }
            }
        }

        scratch_lbr_bytes.clear();
        scratch_suf.clear();
        scratch_ov.clear();
        let (lbr_b_ref, suf_ref, ov_ref) = if let Some(ref mut ex) = stream.extra {
            (
                &mut ex.active_lbr_bytes,
                &mut ex.active_suffixes,
                &mut ex.tail_overflow,
            )
        } else {
            let prev_ilen = stream.inline_lbr_len as usize;
            if prev_ilen > 0 {
                scratch_lbr_bytes.extend_from_slice(&inline_lbr_region[..prev_ilen]);
                stream.inline_lbr_len = 0;
            }
            (scratch_lbr_bytes, scratch_suf, scratch_ov)
        };
        let auto_bytes: &mut [u8] = bytemuck::cast_slice_mut(auto_scratch);

        let ok = exec_rose_chunk(
            &self.slab,
            rose,
            state_buf,
            lbr_b_ref,
            suf_ref,
            ov_ref,
            lbr_slot_map,
            lbr_active_pool,
            lbr_touched,
            raw_hits,
            spawned_suffixes,
            rose_lazy_caches,
            auto_bytes,
            som_slots,
            &hist_region[..stream.history_len as usize],
            &[],
            stream.offset,
            true,
            horizon_limit,
            self.simd_level,
            &mut deliverer,
        );
        stream.flags |= STREAM_FLAG_TERMINATED;
        if ok {
            Ok(ScanStatus::Completed)
        } else {
            Ok(ScanStatus::Terminated)
        }
    }

    /// Scans `chunk` into `stream` while updating `acc` with `chunk`'s byte frequency histogram
    /// (skipped if the stream is already terminated).
    pub fn scan_stream_with_entropy<F>(
        &self,
        stream: &mut Stream,
        chunk: &[u8],
        scratch: &mut Scratch,
        acc: &mut dredge_simd::entropy::EntropyAccumulator,
        caseless_entropy: bool,
        on_match: F,
    ) -> Result<ScanStatus, ScanError>
    where
        F: FnMut(MatchEvent) -> ScanControl,
    {
        if (stream.flags & STREAM_FLAG_TERMINATED) != 0 {
            return Ok(ScanStatus::Terminated);
        }
        acc.update_with_level(chunk, caseless_entropy, self.simd_level);
        self.scan_stream(stream, chunk, scratch, on_match)
    }
}

impl Database<Vectored> {
    pub fn scan_vectored<F>(
        &self,
        buffers: &[&[u8]],
        scratch: &mut Scratch,
        mut on_match: F,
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

        let rose = self
            .slab
            .get_pod(Offset::<RoseHeader>::from_raw(root.engine_offset))
            .unwrap();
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
            vectored_history,
            rose_lazy_caches,
            ..
        } = scratch;

        if *exhausted_dirty {
            MmBitMut::new(MmBitLayout::new(root.ekey_count), exhausted_buf).clear_all();
            *exhausted_dirty = false;
        }
        active_lbr_bytes.clear();
        active_suffixes.clear();
        tail_overflow.clear();
        let work_bytes: &mut [u8] = bytemuck::cast_slice_mut(work_buf);
        let auto_bytes: &mut [u8] = bytemuck::cast_slice_mut(auto_scratch);
        work_bytes[..self.rose_init_state.len()].copy_from_slice(&self.rose_init_state);

        vectored_history.clear();
        if vectored_history.capacity() < root.history_len as usize {
            vectored_history.reserve((root.history_len as usize) - vectored_history.capacity());
        }
        let mut offset = 0u64;

        {
            let mut deliverer = ReportDeliverer::new(
                reports,
                root.ekey_count,
                root.dedup_key_count,
                exhausted_buf,
                exhausted_dirty,
                dedup_bufs,
                false,
                &mut on_match,
            );
            for &rep_id in bos_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    return Ok(ScanStatus::Terminated);
                }
            }
        }

        let non_empty_total: usize = buffers.iter().map(|b| b.len()).sum();
        if non_empty_total == 0 {
            let mut deliverer = ReportDeliverer::new(
                reports,
                root.ekey_count,
                root.dedup_key_count,
                exhausted_buf,
                exhausted_dirty,
                dedup_bufs,
                false,
                &mut on_match,
            );
            for &rep_id in empty_eod_reps {
                if !deliverer.deliver(rep_id, 0, Some(0)) {
                    return Ok(ScanStatus::Terminated);
                }
            }
        }

        for (idx, &slice) in buffers.iter().enumerate() {
            let is_last = idx + 1 == buffers.len();
            let mut deliverer = ReportDeliverer::new(
                reports,
                root.ekey_count,
                root.dedup_key_count,
                exhausted_buf,
                exhausted_dirty,
                dedup_bufs,
                false,
                &mut on_match,
            )
            .with_window(vectored_history, slice, offset, self.simd_level);
            let ok = exec_rose_chunk(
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
                vectored_history,
                slice,
                offset,
                is_last,
                None,
                self.simd_level,
                &mut deliverer,
            );
            if !ok {
                return Ok(ScanStatus::Terminated);
            }
            push_history(vectored_history, root.history_len as usize, slice);
            offset += slice.len() as u64;
        }

        if buffers.is_empty() {
            let mut deliverer = ReportDeliverer::new(
                reports,
                root.ekey_count,
                root.dedup_key_count,
                exhausted_buf,
                exhausted_dirty,
                dedup_bufs,
                false,
                &mut on_match,
            )
            .with_window(vectored_history, &[], 0, self.simd_level);
            let ok = exec_rose_chunk(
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
                vectored_history,
                &[],
                0,
                true,
                None,
                self.simd_level,
                &mut deliverer,
            );
            if !ok {
                return Ok(ScanStatus::Terminated);
            }
        }

        let _ = SOM_PAST_HORIZON;
        Ok(ScanStatus::Completed)
    }
}
