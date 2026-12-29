//! Generic, policy-free multi-pattern ignition, inline context gating, and CSR
//! shared-entry progression automaton compiled onto a single [`Database<Block>`].

use rustc_hash::FxHashMap;

use crate::api::{Block, Compiler, Database, MatchEvent, ScanControl, Scratch};
use crate::common::{CharReach, CompileError};
use crate::syntax::{Pattern, PatternFlags, PatternId};

pub const MAX_CATEGORIES: usize = 16;
pub const MAX_LAMPS: usize = 64;
pub const MAX_CHAIN_HITS: usize = 4096;

/// Inline context bitmask toggled by [`GateOp`] rules during ordered match replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ContextFlags(pub u16);

impl ContextFlags {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    #[must_use]
    pub const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_any_set(self) -> bool {
        self.0 != 0
    }
}

/// Gate action executed when an operator match occurs in byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateOp {
    None,
    Toggle(u16),
    Enter(u16),
    Exit(u16),
}

/// Interned operator handle returned by [`ChainBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum OpKey {
    Lit { bytes: Vec<u8>, caseless: bool },
    Regex { expr: String, flags: u32 },
}

#[derive(Clone, Debug)]
struct OpDef {
    key: OpKey,
    category: u8,
    lamps: u64,
    gate_op: GateOp,
}

#[derive(Clone, Debug)]
pub struct ChainStep {
    pub ops: Vec<OpId>,
    pub max_gap: u32,
}

#[derive(Clone, Debug)]
struct ChainDef {
    steps: Vec<ChainStep>,
}

/// Flat CSR metadata per interned pattern ID.
#[derive(Clone, Copy, Debug)]
struct PatternMeta {
    category: u8,
    lamps: u64,
    gate_op: GateOp,
    entry_start: u32,
    entry_len: u16,
    advance_start: u32,
    advance_len: u16,
}

#[derive(Clone, Copy, Debug)]
struct EntryEdge {
    chain_id: u16,
    first_step_gap: u32,
}

#[derive(Clone, Copy, Debug)]
struct AdvanceEdge {
    chain_id: u16,
    expected_step: u8,
    max_gap: u32,
}

/// Builder compiling interned operators, 64-bit ignition lamps, context gates, and
/// multi-step gap-bounded progression chains into one immutable [`ChainProgram`].
#[derive(Default)]
pub struct ChainBuilder {
    ops: Vec<OpDef>,
    intern: FxHashMap<OpKey, OpId>,
    chains: Vec<ChainDef>,
    max_hits: usize,
}

impl ChainBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            intern: FxHashMap::default(),
            chains: Vec::new(),
            max_hits: MAX_CHAIN_HITS,
        }
    }

    #[must_use]
    pub fn with_max_hits(mut self, max_hits: usize) -> Self {
        self.max_hits = max_hits.max(64);
        self
    }

    fn intern_key(&mut self, key: OpKey) -> OpId {
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = OpId(self.ops.len() as u32);
        self.ops.push(OpDef {
            key: key.clone(),
            category: 0,
            lamps: 0,
            gate_op: GateOp::None,
        });
        self.intern.insert(key, id);
        id
    }

    /// Interns a case-sensitive literal operator.
    pub fn lit(&mut self, bytes: &[u8]) -> OpId {
        self.intern_key(OpKey::Lit {
            bytes: bytes.to_vec(),
            caseless: false,
        })
    }

    /// Interns an ASCII case-insensitive literal operator.
    pub fn lit_caseless(&mut self, bytes: &[u8]) -> OpId {
        self.intern_key(OpKey::Lit {
            bytes: bytes.to_ascii_lowercase(),
            caseless: true,
        })
    }

    /// Interns a regex operator (do not include `SINGLEMATCH`; chain replay needs repeated hits).
    pub fn regex(&mut self, expr: &str, flags: PatternFlags) -> OpId {
        let cleaned = flags.difference(PatternFlags::SINGLEMATCH | PatternFlags::QUIET);
        self.intern_key(OpKey::Regex {
            expr: expr.to_owned(),
            flags: cleaned.bits(),
        })
    }

    /// Associates a category index (`0..MAX_CATEGORIES`) for bigram transition counting.
    pub fn set_category(&mut self, op: OpId, category: u8) -> OpId {
        if let Some(def) = self.ops.get_mut(op.0 as usize) {
            def.category = category.min((MAX_CATEGORIES - 1) as u8);
        }
        op
    }

    /// OR-attaches one or more lamp bits (`0..64`) onto an operator.
    pub fn add_lamps(&mut self, op: OpId, lamps: u64) -> OpId {
        if let Some(def) = self.ops.get_mut(op.0 as usize) {
            def.lamps |= lamps;
        }
        op
    }

    /// Convenience helper registering a caseless literal with category and lamp mask.
    pub fn lamp_lit_ci(&mut self, bytes: &[u8], category: u8, lamps: u64) -> OpId {
        let op = self.lit_caseless(bytes);
        self.set_category(op, category);
        self.add_lamps(op, lamps)
    }

    /// Convenience helper registering a case-sensitive literal with category and lamp mask.
    pub fn lamp_lit(&mut self, bytes: &[u8], category: u8, lamps: u64) -> OpId {
        let op = self.lit(bytes);
        self.set_category(op, category);
        self.add_lamps(op, lamps)
    }

    /// Convenience helper registering a regex with category and lamp mask.
    pub fn lamp_regex(&mut self, expr: &str, flags: PatternFlags, category: u8, lamps: u64) -> OpId {
        let op = self.regex(expr, flags);
        self.set_category(op, category);
        self.add_lamps(op, lamps)
    }

    /// Attaches an inline context gate action to an operator.
    pub fn set_gate(&mut self, op: OpId, gate_op: GateOp) -> OpId {
        if let Some(def) = self.ops.get_mut(op.0 as usize) {
            def.gate_op = gate_op;
        }
        op
    }

    /// Registers a multi-step ordered progression chain over interned operators.
    /// Returns the chain ordinal (`0..num_chains`).
    pub fn add_chain(&mut self, steps: Vec<ChainStep>) -> u16 {
        let id = self.chains.len() as u16;
        self.chains.push(ChainDef { steps });
        id
    }

    /// Compiles all interned operators and CSR progression tables into one [`ChainProgram`].
    pub fn compile(self) -> Result<ChainProgram, CompileError> {
        let mut patterns = Vec::with_capacity(self.ops.len());
        let mut metas = Vec::with_capacity(self.ops.len());

        for (idx, op) in self.ops.iter().enumerate() {
            let pid = PatternId(idx as u32);
            let pat = match &op.key {
                OpKey::Lit { bytes, caseless } => {
                    let mut flags = PatternFlags::SOM_LEFTMOST;
                    if *caseless {
                        flags |= PatternFlags::CASELESS;
                    }
                    Pattern {
                        id: pid,
                        expression: crate::syntax::Expression::Literal(bytes.as_slice()),
                        flags,
                        ext: None,
                    }
                }
                OpKey::Regex { expr, flags } => {
                    let f = PatternFlags::from_bits_truncate(*flags) | PatternFlags::SOM_LEFTMOST;
                    Pattern {
                        id: pid,
                        expression: crate::syntax::Expression::Regex(expr.as_str()),
                        flags: f,
                        ext: None,
                    }
                }
            };
            patterns.push(pat);
            metas.push(PatternMeta {
                category: op.category,
                lamps: op.lamps,
                gate_op: op.gate_op,
                entry_start: 0,
                entry_len: 0,
                advance_start: 0,
                advance_len: 0,
            });
        }

        let db = Compiler::new().compile_block(&patterns)?;

        // Build dedicated fast lamp-only prefilter: 1-byte literals fold directly into
        // `byte_lamps[256]` (zero engine calls via `CharReach`), and len>=2 / regex patterns
        // run in a `SINGLEMATCH` database with zero `SOM_LEFTMOST` sorting overhead.
        let mut byte_lamps = Box::new([0u64; 256]);
        let mut lamp_patterns: Vec<Pattern<'_>> = Vec::new();
        let mut lamp_db_masks: Vec<u64> = Vec::new();
        for op in &self.ops {
            if op.lamps == 0 {
                continue;
            }
            match &op.key {
                OpKey::Lit { bytes, caseless } if bytes.len() == 1 => {
                    let b = bytes[0];
                    byte_lamps[usize::from(b)] |= op.lamps;
                    if *caseless && b.is_ascii_alphabetic() {
                        byte_lamps[usize::from(b.to_ascii_lowercase())] |= op.lamps;
                        byte_lamps[usize::from(b.to_ascii_uppercase())] |= op.lamps;
                    }
                }
                OpKey::Lit { bytes, caseless } => {
                    let mut flags = PatternFlags::SINGLEMATCH;
                    if *caseless {
                        flags |= PatternFlags::CASELESS;
                    }
                    let pid = PatternId(lamp_patterns.len() as u32);
                    lamp_patterns.push(Pattern {
                        id: pid,
                        expression: crate::syntax::Expression::Literal(bytes.as_slice()),
                        flags,
                        ext: None,
                    });
                    lamp_db_masks.push(op.lamps);
                }
                OpKey::Regex { expr, flags } => {
                    let f = (PatternFlags::from_bits_truncate(*flags)
                        & !PatternFlags::SOM_LEFTMOST)
                        | PatternFlags::SINGLEMATCH;
                    let pid = PatternId(lamp_patterns.len() as u32);
                    lamp_patterns.push(Pattern {
                        id: pid,
                        expression: crate::syntax::Expression::Regex(expr.as_str()),
                        flags: f,
                        ext: None,
                    });
                    lamp_db_masks.push(op.lamps);
                }
            }
        }
        let lamp_db = if lamp_patterns.is_empty() {
            None
        } else {
            Some(Compiler::new().compile_block(&lamp_patterns)?)
        };

        let num_chains = self.chains.len();
        let mut total_steps = Vec::with_capacity(num_chains);
        let mut entry_lists: Vec<Vec<EntryEdge>> = vec![Vec::new(); self.ops.len()];
        let mut advance_lists: Vec<Vec<AdvanceEdge>> = vec![Vec::new(); self.ops.len()];

        for (cid, ch) in self.chains.iter().enumerate() {
            let len = ch.steps.len().min(u8::MAX as usize) as u8;
            total_steps.push(len);
            if ch.steps.is_empty() {
                continue;
            }
            let first = &ch.steps[0];
            for &op in &first.ops {
                if let Some(list) = entry_lists.get_mut(op.0 as usize) {
                    list.push(EntryEdge {
                        chain_id: cid as u16,
                        first_step_gap: first.max_gap,
                    });
                }
            }
            for (sidx, step) in ch.steps.iter().enumerate().skip(1) {
                let Ok(step_u8) = u8::try_from(sidx) else {
                    break;
                };
                for &op in &step.ops {
                    if let Some(list) = advance_lists.get_mut(op.0 as usize) {
                        list.push(AdvanceEdge {
                            chain_id: cid as u16,
                            expected_step: step_u8,
                            max_gap: step.max_gap,
                        });
                    }
                }
            }
        }

        let mut entry_table = Vec::new();
        let mut advance_table = Vec::new();
        for (i, meta) in metas.iter_mut().enumerate() {
            meta.entry_start = entry_table.len() as u32;
            meta.entry_len = entry_lists[i].len().min(u16::MAX as usize) as u16;
            entry_table.extend_from_slice(&entry_lists[i][..meta.entry_len as usize]);

            meta.advance_start = advance_table.len() as u32;
            meta.advance_len = advance_lists[i].len().min(u16::MAX as usize) as u16;
            advance_table.extend_from_slice(&advance_lists[i][..meta.advance_len as usize]);
        }

        Ok(ChainProgram {
            db,
            byte_lamps,
            lamp_db,
            lamp_db_masks,
            metas,
            entry_table,
            advance_table,
            total_steps,
            max_hits: self.max_hits,
        })
    }
}

/// Immutable, thread-safe compiled multi-operator ignition and progression automaton.
pub struct ChainProgram {
    db: Database<Block>,
    byte_lamps: Box<[u64; 256]>,
    lamp_db: Option<Database<Block>>,
    lamp_db_masks: Vec<u64>,
    metas: Vec<PatternMeta>,
    entry_table: Vec<EntryEdge>,
    advance_table: Vec<AdvanceEdge>,
    total_steps: Vec<u8>,
    max_hits: usize,
}

impl ChainProgram {
    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.total_steps.len()
    }

    #[inline]
    #[must_use]
    pub fn num_ops(&self) -> usize {
        self.metas.len()
    }

    /// Allocates a reusable per-worker [`ChainScratch`] bound to this program.
    #[must_use]
    pub fn alloc_scratch(&self) -> ChainScratch {
        let nc = self.total_steps.len();
        let lamp_db_scratch = self
            .lamp_db
            .as_ref()
            .map_or_else(Scratch::new, Database::alloc_scratch);
        ChainScratch {
            db_scratch: self.db.alloc_scratch(),
            lamp_db_scratch,
            hits: Vec::with_capacity(64),
            chain_step: vec![0; nc],
            chain_prev_to: vec![0; nc],
            chain_max_step: vec![0; nc],
            chain_full_hits: vec![0; nc],
            chain_unfenced_hits: vec![0; nc],
            chain_fenced_hits: vec![0; nc],
            cat_hits: [0; MAX_CATEGORIES],
            bigram: [[0; MAX_CATEGORIES]; MAX_CATEGORIES],
            lamps: 0,
            unfenced_lamps: 0,
            fenced_lamps: 0,
            gate_toggles: 0,
            overflowed: false,
            end_ctx: ContextFlags::empty(),
        }
    }

    /// Fast lamp-only ignition scan using precomputed `CharReach` for 1-byte literals
    /// and a `SINGLEMATCH` database without `SOM_LEFTMOST`, match sorting, or chain stepping.
    #[inline]
    pub fn scan_lamps_only(
        &self,
        data: &[u8],
        reach: CharReach,
        scratch: &mut ChainScratch,
    ) -> u64 {
        if data.is_empty() {
            scratch.lamps = 0;
            return 0;
        }
        let mut lamps = 0u64;
        for (wi, &word) in reach.0.iter().enumerate() {
            let mut w = word;
            let base = wi * 64;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                lamps |= self.byte_lamps[base + bit];
                w &= w - 1;
            }
        }
        if let Some(db) = &self.lamp_db {
            let masks = &self.lamp_db_masks;
            let _ = db.scan(data, &mut scratch.lamp_db_scratch, |ev| {
                if let Some(&m) = masks.get(ev.id.0 as usize) {
                    lamps |= m;
                }
                ScanControl::Continue
            });
        }
        scratch.lamps = lamps;
        lamps
    }

    /// Scans `data` once using the underlying Dredge SIMD database, sorts matches in-place
    /// only when out of order, toggles inline context gates, updates 64-bit lamp masks and
    /// category bigram transitions, and advances active progression chains.
    pub fn scan_with_context(
        &self,
        data: &[u8],
        init_ctx: ContextFlags,
        scratch: &mut ChainScratch,
    ) -> ContextFlags {
        scratch.reset_for_scan(init_ctx);
        if data.is_empty() {
            return init_ctx;
        }

        let max_hits = self.max_hits;
        let mut prev_from = 0u64;
        let mut prev_to = 0u64;
        let mut prev_id = 0u32;
        let mut unsorted = false;
        let mut overflowed = false;

        let hits = &mut scratch.hits;
        let _ = self.db.scan(data, &mut scratch.db_scratch, |ev: MatchEvent| {
            if hits.len() >= max_hits {
                overflowed = true;
                return ScanControl::Terminate;
            }
            if !hits.is_empty()
                && (ev.from < prev_from
                    || (ev.from == prev_from && (ev.to < prev_to || (ev.to == prev_to && ev.id.0 < prev_id))))
            {
                unsorted = true;
            }
            prev_from = ev.from;
            prev_to = ev.to;
            prev_id = ev.id.0;
            hits.push(ev);
            ScanControl::Continue
        });
        scratch.overflowed = overflowed;

        if unsorted {
            scratch
                .hits
                .sort_unstable_by_key(|a| (a.from, a.to, a.id.0));
        }

        let mut ctx = init_ctx;
        let mut prev_cat: Option<usize> = None;

        for &ev in &scratch.hits {
            let Some(meta) = self.metas.get(ev.id.0 as usize) else {
                continue;
            };
            let fenced = ctx.is_any_set();
            if meta.lamps != 0 {
                scratch.lamps |= meta.lamps;
                if fenced {
                    scratch.fenced_lamps |= meta.lamps;
                } else {
                    scratch.unfenced_lamps |= meta.lamps;
                }
            }

            let cat = usize::from(meta.category);
            if cat < MAX_CATEGORIES {
                scratch.cat_hits[cat] = scratch.cat_hits[cat].saturating_add(1);
                if let Some(pc) = prev_cat {
                    scratch.bigram[pc][cat] = scratch.bigram[pc][cat].saturating_add(1);
                }
                prev_cat = Some(cat);
            }

            match meta.gate_op {
                GateOp::None => {}
                GateOp::Toggle(flag) => {
                    ctx.0 ^= flag;
                    scratch.gate_toggles = scratch.gate_toggles.saturating_add(1);
                }
                GateOp::Enter(flag) => {
                    if !ctx.has(flag) {
                        scratch.gate_toggles = scratch.gate_toggles.saturating_add(1);
                    }
                    ctx.0 |= flag;
                }
                GateOp::Exit(flag) => {
                    if ctx.has(flag) {
                        scratch.gate_toggles = scratch.gate_toggles.saturating_add(1);
                    }
                    ctx.0 &= !flag;
                }
            }

            // Advance active progression chains before re-entering so overlapping steps work cleanly.
            let adv_start = meta.advance_start as usize;
            let adv_end = adv_start + usize::from(meta.advance_len);
            for edge in &self.advance_table[adv_start..adv_end] {
                let cid = usize::from(edge.chain_id);
                if scratch.chain_step[cid] == edge.expected_step {
                    let prev_end = scratch.chain_prev_to[cid];
                    // Allow up to 2 bytes overlap across adjacent operator tokens.
                    let gap = ev.from as i64 - prev_end as i64;
                    if gap >= -2 && gap <= i64::from(edge.max_gap) {
                        let next_step = edge.expected_step.saturating_add(1);
                        scratch.chain_prev_to[cid] = ev.to;
                        if next_step > scratch.chain_max_step[cid] {
                            scratch.chain_max_step[cid] = next_step;
                        }
                        if next_step >= self.total_steps[cid] {
                            scratch.chain_full_hits[cid] =
                                scratch.chain_full_hits[cid].saturating_add(1);
                            if fenced {
                                scratch.chain_fenced_hits[cid] =
                                    scratch.chain_fenced_hits[cid].saturating_add(1);
                            } else {
                                scratch.chain_unfenced_hits[cid] =
                                    scratch.chain_unfenced_hits[cid].saturating_add(1);
                            }
                            scratch.chain_step[cid] = 0;
                        } else {
                            scratch.chain_step[cid] = next_step;
                        }
                    }
                }
            }

            let ent_start = meta.entry_start as usize;
            let ent_end = ent_start + usize::from(meta.entry_len);
            for edge in &self.entry_table[ent_start..ent_end] {
                let cid = usize::from(edge.chain_id);
                let total = self.total_steps[cid];
                if total == 0 {
                    continue;
                }
                if total == 1 {
                    scratch.chain_max_step[cid] = 1;
                    scratch.chain_full_hits[cid] = scratch.chain_full_hits[cid].saturating_add(1);
                    if fenced {
                        scratch.chain_fenced_hits[cid] =
                            scratch.chain_fenced_hits[cid].saturating_add(1);
                    } else {
                        scratch.chain_unfenced_hits[cid] =
                            scratch.chain_unfenced_hits[cid].saturating_add(1);
                    }
                } else {
                    let _ = edge.first_step_gap;
                    scratch.chain_step[cid] = 1;
                    scratch.chain_prev_to[cid] = ev.to;
                    if scratch.chain_max_step[cid] < 1 {
                        scratch.chain_max_step[cid] = 1;
                    }
                }
            }
        }

        scratch.end_ctx = ctx;
        ctx
    }

    /// Returns normalized progression depth (`0.0..=1.0`) achieved by `chain_id`.
    #[inline]
    #[must_use]
    pub fn chain_depth(&self, scratch: &ChainScratch, chain_id: u16) -> f32 {
        let cid = usize::from(chain_id);
        let total = self.total_steps.get(cid).copied().unwrap_or(0);
        if total == 0 {
            return 0.0;
        }
        (f32::from(scratch.chain_max_step[cid]) / f32::from(total)).clamp(0.0, 1.0)
    }
}

/// Reusable per-worker scratch workspace for [`ChainProgram`].
pub struct ChainScratch {
    db_scratch: Scratch,
    lamp_db_scratch: Scratch,
    hits: Vec<MatchEvent>,
    chain_step: Vec<u8>,
    chain_prev_to: Vec<u64>,
    pub chain_max_step: Vec<u8>,
    pub chain_full_hits: Vec<u16>,
    pub chain_unfenced_hits: Vec<u16>,
    pub chain_fenced_hits: Vec<u16>,
    pub cat_hits: [u16; MAX_CATEGORIES],
    pub bigram: [[u16; MAX_CATEGORIES]; MAX_CATEGORIES],
    pub lamps: u64,
    pub unfenced_lamps: u64,
    pub fenced_lamps: u64,
    pub gate_toggles: u16,
    pub overflowed: bool,
    pub end_ctx: ContextFlags,
}

impl ChainScratch {
    #[inline]
    fn reset_for_scan(&mut self, init_ctx: ContextFlags) {
        self.hits.clear();
        self.chain_step.fill(0);
        self.chain_prev_to.fill(0);
        self.chain_max_step.fill(0);
        self.chain_full_hits.fill(0);
        self.chain_unfenced_hits.fill(0);
        self.chain_fenced_hits.fill(0);
        self.cat_hits = [0; MAX_CATEGORIES];
        self.bigram = [[0; MAX_CATEGORIES]; MAX_CATEGORIES];
        self.lamps = 0;
        self.unfenced_lamps = 0;
        self.fenced_lamps = 0;
        self.gate_toggles = 0;
        self.overflowed = false;
        self.end_ctx = init_ctx;
    }

    /// Shrinks internal hit buffer if a previous burst grew it beyond `max_hits_cap`.
    #[inline]
    pub fn shrink_to_cap(&mut self, max_hits_cap: usize) {
        self.hits.clear();
        if self.hits.capacity() > max_hits_cap {
            self.hits.shrink_to(max_hits_cap);
        }
    }

    #[inline]
    #[must_use]
    pub fn hit_count(&self) -> usize {
        self.hits.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_intern_and_respect_context_gates() {
        const LAMP_A: u64 = 1 << 0;
        const LAMP_B: u64 = 1 << 1;
        const CTX_FENCE: u16 = 1 << 0;

        let mut b = ChainBuilder::new();
        let fence = b.lit(b"```");
        b.set_gate(fence, GateOp::Toggle(CTX_FENCE));
        let u = b.lamp_lit_ci(b"union", 1, LAMP_A);
        let s = b.lamp_lit_ci(b"select", 2, LAMP_B);
        let u2 = b.lit_caseless(b"UNION");
        assert_eq!(u, u2); // hash-consed dedup

        let cid = b.add_chain(vec![
            ChainStep {
                ops: vec![u],
                max_gap: 0,
            },
            ChainStep {
                ops: vec![s],
                max_gap: 24,
            },
        ]);

        let prog = b.compile().unwrap();
        let mut sc = prog.alloc_scratch();

        // Unfenced hit
        let end = prog.scan_with_context(b"1 UNION /* x */ SELECT 1", ContextFlags::empty(), &mut sc);
        assert!(!end.is_any_set());
        assert_eq!(sc.lamps, LAMP_A | LAMP_B);
        assert_eq!(sc.unfenced_lamps, LAMP_A | LAMP_B);
        assert_eq!(sc.chain_unfenced_hits[cid as usize], 1);
        assert_eq!(sc.chain_fenced_hits[cid as usize], 0);
        assert_eq!(prog.chain_depth(&sc, cid), 1.0);
        assert!(sc.bigram[1][2] >= 1);

        // Fenced hit (cross-segment fence toggle propagates!)
        let end1 = prog.scan_with_context(b"```sql\n", ContextFlags::empty(), &mut sc);
        assert!(end1.has(CTX_FENCE));
        let end2 = prog.scan_with_context(b"UNION SELECT 1\n", end1, &mut sc);
        assert!(end2.has(CTX_FENCE));
        assert_eq!(sc.chain_fenced_hits[cid as usize], 1);
        assert_eq!(sc.chain_unfenced_hits[cid as usize], 0);
        let end3 = prog.scan_with_context(b"```\n", end2, &mut sc);
        assert!(!end3.has(CTX_FENCE));

        // Gap exceeded should stay partial (depth = 0.5)
        let pad = format!("UNION {} SELECT", "x".repeat(48));
        prog.scan_with_context(pad.as_bytes(), ContextFlags::empty(), &mut sc);
        assert_eq!(sc.chain_full_hits[cid as usize], 0);
        assert!((prog.chain_depth(&sc, cid) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn scan_lamps_only_matches_full_scan_lamps() {
        const L1: u64 = 1 << 0;
        const L2: u64 = 1 << 1;
        const L3: u64 = 1 << 2;
        const L4: u64 = 1 << 3;
        let mut b = ChainBuilder::new();
        b.lamp_lit(b"=", 1, L1);
        b.lamp_lit_ci(b"x", 1, L2);
        b.lamp_lit_ci(b"alpha", 2, L3);
        b.lamp_regex(r"(?:^|[^a-z])or(?:$|[^a-z])", PatternFlags::CASELESS, 2, L4);
        let prog = b.compile().unwrap();
        let mut sc = prog.alloc_scratch();
        for sample in [
            b"".as_slice(),
            b"plain text",
            b"1=1 or alpha",
            b"X=2",
            b"order_alpha",
            b"foo OR bar = baz",
        ] {
            prog.scan_with_context(sample, ContextFlags::empty(), &mut sc);
            let full = sc.lamps;
            let fast = prog.scan_lamps_only(sample, crate::stats::compute_byte_reach(sample), &mut sc);
            assert_eq!(fast, full, "mismatch for {:?}", String::from_utf8_lossy(sample));
        }
    }
}
