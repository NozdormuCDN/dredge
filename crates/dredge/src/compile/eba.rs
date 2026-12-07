#![forbid(unsafe_code)]

use crate::common::{ByteClassMap, CharReach, ReportId};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::RawDfa;
use core::cmp::Ordering;
use core::fmt;
use dredge_syntax::PatternFlags;
use regex_syntax::hir::{Class, Hir, HirKind, Look, Repetition};
use regex_syntax::utf8::Utf8Sequences;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};
use std::collections::VecDeque;

pub const DEFAULT_NODE_BUDGET: usize = 131_072;
pub const MAX_FIXED_LOOK_STEPS: usize = 16;

const META_HAS_ANCHOR_START: u8 = 1 << 0;
const META_HAS_ANCHOR_END: u8 = 1 << 1;
const META_HAS_LF_ANCHOR: u8 = 1 << 2;
const META_HAS_END_CRLF: u8 = 1 << 3;
const META_HAS_LOOKAROUND: u8 = 1 << 4;
const META_HAS_EXT_BOOL: u8 = 1 << 5;

/// Total lexicographic comparison over 256-bit `CharReach` predicates.
#[inline]
pub fn cmp_reach(a: &CharReach, b: &CharReach) -> Ordering {
    for i in 0..4 {
        match a.0[i].cmp(&b.0[i]) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

/// Bit index in a 16-bit location truth table over `(at_start, at_end, after_lf, before_lf)`.
#[inline]
pub const fn loc_index(at_start: bool, at_end: bool, after_lf: bool, before_lf: bool) -> u8 {
    (at_start as u8) | ((at_end as u8) << 1) | ((after_lf as u8) << 2) | ((before_lf as u8) << 3)
}

const fn build_loc_masks() -> (u16, u16, u16, u16, u16) {
    let mut m_start = 0u16;
    let mut m_end = 0u16;
    let mut m_after_lf = 0u16;
    let mut m_before_lf = 0u16;
    let mut m_valid = 0u16;
    let mut i = 0u8;
    while i < 16 {
        let at_start = (i & 1) != 0;
        let at_end = (i & 2) != 0;
        let after_lf = (i & 4) != 0;
        let before_lf = (i & 8) != 0;
        let bit = 1u16 << i;
        if at_start {
            m_start |= bit;
        }
        if at_end {
            m_end |= bit;
        }
        if after_lf {
            m_after_lf |= bit;
        }
        if before_lf {
            m_before_lf |= bit;
        }
        if !(at_start && after_lf) && !(at_end && before_lf) {
            m_valid |= bit;
        }
        i += 1;
    }
    (m_start, m_end, m_after_lf, m_before_lf, m_valid)
}

const LOC_MASKS: (u16, u16, u16, u16, u16) = build_loc_masks();
pub const LOC_AT_START: u16 = LOC_MASKS.0;
pub const LOC_AT_END: u16 = LOC_MASKS.1;
pub const LOC_AFTER_LF: u16 = LOC_MASKS.2;
pub const LOC_BEFORE_LF: u16 = LOC_MASKS.3;
pub const VALID_LOC_MASK: u16 = LOC_MASKS.4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PredId(pub u32);

impl PredId {
    pub const EMPTY: Self = Self(0);
    pub const ALL: Self = Self(1);
    pub const LF: Self = Self(2);
    pub const NOT_LF: Self = Self(3);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegId(pub u32);

impl RegId {
    pub const BOT: Self = Self(0);
    pub const TOP_STAR: Self = Self(1);
    pub const EPS: Self = Self(2);
    pub const TOP: Self = Self(3);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TRegexId(pub u32);

impl TRegexId {
    pub const BOT: Self = Self(0);
    pub const TOP_STAR: Self = Self(1);
    pub const EPS: Self = Self(2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnchorKind {
    Start,
    End,
    StartLF,
    EndLF,
    EndCRLF,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LookKind {
    AheadPos,
    AheadNeg,
    BehindPos,
    BehindNeg,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegNode {
    Bot,
    TopStar,
    Eps,
    Pred(PredId),
    Anchor(AnchorKind),
    Concat(SmallVec<[RegId; 4]>),
    Union(SmallVec<[RegId; 4]>),
    Inter(SmallVec<[RegId; 4]>),
    Compl(RegId),
    Loop {
        body: RegId,
        min: u32,
        max: Option<u32>,
    },
    Look {
        kind: LookKind,
        body: RegId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegMeta {
    pub nullable_mask: u16,
    pub min_len: u32,
    pub max_len: Option<u32>,
    pub flags: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TRegex {
    Leaf(RegId),
    Ite {
        cond: PredId,
        then_br: TRegexId,
        else_br: TRegexId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbaError {
    Syntax(String),
    UnsupportedLookaround(&'static str),
    StateLimitExceeded { limit: usize },
    ArenaBudgetExceeded { limit: usize },
}

impl fmt::Display for EbaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(msg) => write!(f, "extended regex parse error: {msg}"),
            Self::UnsupportedLookaround(reason) => write!(f, "unsupported lookaround: {reason}"),
            Self::StateLimitExceeded { limit } => {
                write!(f, "deterministic EBA state limit ({limit}) exceeded")
            }
            Self::ArenaBudgetExceeded { limit } => {
                write!(f, "EBA arena node budget ({limit}) exceeded")
            }
        }
    }
}

impl std::error::Error for EbaError {}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BinOp {
    Union,
    Inter,
}

/// Hash-consed EBA regex arena with Clean Ordered `TRegex` interning and
/// Reverse Derivative Equivalence folding (`ERE#` / `EREQ`).
pub struct RegArena {
    preds: Vec<CharReach>,
    pred_map: FxHashMap<CharReach, PredId>,
    nodes: Vec<RegNode>,
    metas: Vec<RegMeta>,
    node_map: FxHashMap<RegNode, RegId>,
    tregexes: Vec<TRegex>,
    tregex_map: FxHashMap<TRegex, TRegexId>,
    deriv_cache: FxHashMap<(RegId, u8), TRegexId>,
    pub rev_deriv_map: FxHashMap<(TRegexId, TRegexId, u16), RegId>,
    node_limit: usize,
}

impl Default for RegArena {
    fn default() -> Self {
        Self::new()
    }
}

impl RegArena {
    pub fn new() -> Self {
        Self::with_node_limit(DEFAULT_NODE_BUDGET)
    }

    pub fn with_node_limit(node_limit: usize) -> Self {
        let mut arena = Self {
            preds: Vec::with_capacity(64),
            pred_map: FxHashMap::default(),
            nodes: Vec::with_capacity(256),
            metas: Vec::with_capacity(256),
            node_map: FxHashMap::default(),
            tregexes: Vec::with_capacity(256),
            tregex_map: FxHashMap::default(),
            deriv_cache: FxHashMap::default(),
            rev_deriv_map: FxHashMap::default(),
            node_limit: node_limit.max(64),
        };

        let p_empty = arena.intern_pred(CharReach::empty());
        let p_all = arena.intern_pred(CharReach::all());
        let lf_reach = CharReach::from_byte(b'\n');
        let p_lf = arena.intern_pred(lf_reach);
        let p_not_lf = arena.intern_pred(!lf_reach);
        debug_assert_eq!(p_empty, PredId::EMPTY);
        debug_assert_eq!(p_all, PredId::ALL);
        debug_assert_eq!(p_lf, PredId::LF);
        debug_assert_eq!(p_not_lf, PredId::NOT_LF);

        let r_bot = arena.alloc_raw_node(
            RegNode::Bot,
            RegMeta {
                nullable_mask: 0,
                min_len: u32::MAX,
                max_len: Some(0),
                flags: 0,
            },
        );
        let r_top_star = arena.alloc_raw_node(
            RegNode::TopStar,
            RegMeta {
                nullable_mask: VALID_LOC_MASK,
                min_len: 0,
                max_len: None,
                flags: 0,
            },
        );
        let r_eps = arena.alloc_raw_node(
            RegNode::Eps,
            RegMeta {
                nullable_mask: VALID_LOC_MASK,
                min_len: 0,
                max_len: Some(0),
                flags: 0,
            },
        );
        let r_top = arena.alloc_raw_node(
            RegNode::Pred(PredId::ALL),
            RegMeta {
                nullable_mask: 0,
                min_len: 1,
                max_len: Some(1),
                flags: 0,
            },
        );
        debug_assert_eq!(r_bot, RegId::BOT);
        debug_assert_eq!(r_top_star, RegId::TOP_STAR);
        debug_assert_eq!(r_eps, RegId::EPS);
        debug_assert_eq!(r_top, RegId::TOP);

        let t_bot = arena.intern_tregex_raw(TRegex::Leaf(RegId::BOT));
        let t_top_star = arena.intern_tregex_raw(TRegex::Leaf(RegId::TOP_STAR));
        let t_eps = arena.intern_tregex_raw(TRegex::Leaf(RegId::EPS));
        debug_assert_eq!(t_bot, TRegexId::BOT);
        debug_assert_eq!(t_top_star, TRegexId::TOP_STAR);
        debug_assert_eq!(t_eps, TRegexId::EPS);

        // Pre-seed reverse derivative map with canonical primitives.
        arena
            .rev_deriv_map
            .insert((TRegexId::BOT, TRegexId::BOT, 0), RegId::BOT);
        arena.rev_deriv_map.insert(
            (TRegexId::TOP_STAR, TRegexId::TOP_STAR, VALID_LOC_MASK),
            RegId::TOP_STAR,
        );
        arena
            .rev_deriv_map
            .insert((TRegexId::BOT, TRegexId::BOT, VALID_LOC_MASK), RegId::EPS);
        arena
            .rev_deriv_map
            .insert((TRegexId::EPS, TRegexId::EPS, 0), RegId::TOP);

        arena
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn node_limit(&self) -> usize {
        self.node_limit
    }

    #[inline]
    pub fn intern_pred(&mut self, reach: CharReach) -> PredId {
        if let Some(&id) = self.pred_map.get(&reach) {
            return id;
        }
        let id = PredId(self.preds.len() as u32);
        self.preds.push(reach);
        self.pred_map.insert(reach, id);
        id
    }

    #[inline]
    pub fn pred_reach(&self, id: PredId) -> CharReach {
        self.preds[id.0 as usize]
    }

    #[inline]
    pub fn pred_not(&mut self, id: PredId) -> PredId {
        let inv = !self.preds[id.0 as usize];
        self.intern_pred(inv)
    }

    #[inline]
    pub fn node(&self, id: RegId) -> &RegNode {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn meta(&self, id: RegId) -> RegMeta {
        self.metas[id.0 as usize]
    }

    #[inline]
    pub fn tregex(&self, id: TRegexId) -> TRegex {
        self.tregexes[id.0 as usize]
    }

    #[inline]
    pub fn is_nullable_at(
        &self,
        id: RegId,
        at_start: bool,
        at_end: bool,
        after_lf: bool,
        before_lf: bool,
    ) -> bool {
        let idx = loc_index(at_start, at_end, after_lf, before_lf);
        (self.metas[id.0 as usize].nullable_mask & (1u16 << idx)) != 0
    }

    #[inline]
    pub const fn mk_bot(&self) -> RegId {
        RegId::BOT
    }

    #[inline]
    pub const fn mk_top_star(&self) -> RegId {
        RegId::TOP_STAR
    }

    #[inline]
    pub const fn mk_eps(&self) -> RegId {
        RegId::EPS
    }

    /// Sound overapproximation of valid starting bytes for any `r` when matching a non-empty word.
    fn first_byte_overapprox(&self, id: RegId) -> CharReach {
        match &self.nodes[id.0 as usize] {
            RegNode::Bot | RegNode::Eps | RegNode::Anchor(_) | RegNode::Look { .. } => {
                CharReach::empty()
            }
            RegNode::TopStar | RegNode::Compl(_) => CharReach::all(),
            RegNode::Pred(pid) => self.preds[pid.0 as usize],
            RegNode::Loop { body, .. } => self.first_byte_overapprox(*body),
            RegNode::Union(kids) => {
                let mut acc = CharReach::empty();
                for &k in kids {
                    acc |= self.first_byte_overapprox(k);
                }
                acc
            }
            RegNode::Inter(kids) => {
                let mut acc = CharReach::all();
                for &k in kids {
                    if self.metas[k.0 as usize].min_len >= 1 {
                        acc &= self.first_byte_overapprox(k);
                    }
                }
                acc
            }
            RegNode::Concat(kids) => {
                let mut acc = CharReach::empty();
                for &k in kids {
                    let km = self.metas[k.0 as usize];
                    if km.max_len != Some(0) {
                        acc |= self.first_byte_overapprox(k);
                    }
                    if km.nullable_mask == 0 && (km.flags & META_HAS_END_CRLF) == 0 {
                        break;
                    }
                }
                acc
            }
        }
    }

    /// Sound overapproximation of valid ending bytes for any `r` when matching a non-empty word.
    fn last_byte_overapprox(&self, id: RegId) -> CharReach {
        match &self.nodes[id.0 as usize] {
            RegNode::Bot | RegNode::Eps | RegNode::Anchor(_) | RegNode::Look { .. } => {
                CharReach::empty()
            }
            RegNode::TopStar | RegNode::Compl(_) => CharReach::all(),
            RegNode::Pred(pid) => self.preds[pid.0 as usize],
            RegNode::Loop { body, .. } => self.last_byte_overapprox(*body),
            RegNode::Union(kids) => {
                let mut acc = CharReach::empty();
                for &k in kids {
                    acc |= self.last_byte_overapprox(k);
                }
                acc
            }
            RegNode::Inter(kids) => {
                let mut acc = CharReach::all();
                for &k in kids {
                    if self.metas[k.0 as usize].min_len >= 1 {
                        acc &= self.last_byte_overapprox(k);
                    }
                }
                acc
            }
            RegNode::Concat(kids) => {
                let mut acc = CharReach::empty();
                for &k in kids.iter().rev() {
                    let km = self.metas[k.0 as usize];
                    if km.max_len != Some(0) {
                        acc |= self.last_byte_overapprox(k);
                    }
                    if km.nullable_mask == 0 && (km.flags & META_HAS_END_CRLF) == 0 {
                        break;
                    }
                }
                acc
            }
        }
    }

    fn alloc_raw_node(&mut self, node: RegNode, meta: RegMeta) -> RegId {
        if let Some(&id) = self.node_map.get(&node) {
            return id;
        }
        let id = RegId(self.nodes.len() as u32);
        self.nodes.push(node.clone());
        self.metas.push(meta);
        self.node_map.insert(node, id);
        id
    }

    #[inline]
    pub fn mk_pred(&mut self, pred: PredId) -> RegId {
        if pred == PredId::EMPTY {
            return RegId::BOT;
        }
        if pred == PredId::ALL {
            return RegId::TOP;
        }
        self.alloc_raw_node(
            RegNode::Pred(pred),
            RegMeta {
                nullable_mask: 0,
                min_len: 1,
                max_len: Some(1),
                flags: 0,
            },
        )
    }

    #[inline]
    pub fn mk_pred_reach(&mut self, reach: CharReach) -> RegId {
        let pid = self.intern_pred(reach);
        self.mk_pred(pid)
    }

    pub fn mk_anchor(&mut self, kind: AnchorKind) -> RegId {
        let (mask, flags) = match kind {
            AnchorKind::Start => (LOC_AT_START & VALID_LOC_MASK, META_HAS_ANCHOR_START),
            AnchorKind::End => (LOC_AT_END & VALID_LOC_MASK, META_HAS_ANCHOR_END),
            AnchorKind::StartLF => (
                (LOC_AT_START | LOC_AFTER_LF) & VALID_LOC_MASK,
                META_HAS_LF_ANCHOR,
            ),
            AnchorKind::EndLF => (
                (LOC_AT_END | LOC_BEFORE_LF) & VALID_LOC_MASK,
                META_HAS_LF_ANCHOR,
            ),
            AnchorKind::EndCRLF => (
                LOC_AT_END & VALID_LOC_MASK,
                META_HAS_ANCHOR_END | META_HAS_LF_ANCHOR | META_HAS_END_CRLF,
            ),
        };
        self.alloc_raw_node(
            RegNode::Anchor(kind),
            RegMeta {
                nullable_mask: mask,
                min_len: 0,
                max_len: Some(0),
                flags,
            },
        )
    }

    #[inline]
    pub fn mk_concat2(&mut self, a: RegId, b: RegId) -> RegId {
        self.mk_concat(&[a, b])
    }

    pub fn mk_concat(&mut self, items: &[RegId]) -> RegId {
        let mut flat: SmallVec<[RegId; 8]> = SmallVec::new();
        for &it in items {
            if it == RegId::BOT {
                return RegId::BOT;
            }
            if it == RegId::EPS {
                continue;
            }
            if let RegNode::Concat(sub) = &self.nodes[it.0 as usize] {
                flat.extend_from_slice(sub);
            } else {
                flat.push(it);
            }
        }
        if flat.is_empty() {
            return RegId::EPS;
        }
        if flat.len() == 1 {
            return flat[0];
        }

        // Local algebraic rewrites until fixpoint on the flat spine.
        loop {
            let mut changed = false;

            // 1. Impossible start/end/CRLF anchor placements & boundary absorptions.
            let mut i = 0usize;
            while i < flat.len() {
                let cur = flat[i];
                match self.nodes[cur.0 as usize] {
                    RegNode::Anchor(AnchorKind::Start) if i > 0 => {
                        let prev = flat[i - 1];
                        let pm = self.metas[prev.0 as usize];
                        if (pm.nullable_mask & LOC_AT_START) == 0 {
                            return RegId::BOT;
                        }
                        if (pm.flags & META_HAS_LOOKAROUND) == 0
                            && (pm.nullable_mask & LOC_AT_START & VALID_LOC_MASK)
                                == (LOC_AT_START & VALID_LOC_MASK)
                        {
                            flat.remove(i - 1);
                            changed = true;
                            continue;
                        }
                    }
                    RegNode::Anchor(AnchorKind::End) if i + 1 < flat.len() => {
                        let next = flat[i + 1];
                        let nm = self.metas[next.0 as usize];
                        if (nm.nullable_mask & LOC_AT_END) == 0 {
                            return RegId::BOT;
                        }
                        if (nm.flags & META_HAS_LOOKAROUND) == 0
                            && (nm.nullable_mask & LOC_AT_END & VALID_LOC_MASK)
                                == (LOC_AT_END & VALID_LOC_MASK)
                        {
                            flat.remove(i + 1);
                            changed = true;
                            continue;
                        }
                    }
                    RegNode::Anchor(AnchorKind::EndCRLF) if i + 1 < flat.len() => {
                        let mut tail_min = 0u32;
                        for &t in &flat[i + 1..] {
                            tail_min = tail_min.saturating_add(self.metas[t.0 as usize].min_len);
                        }
                        if tail_min >= 2 {
                            return RegId::BOT;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }

            // 2. Pairwise adjacent normalizations.
            let mut j = 0usize;
            while j + 1 < flat.len() {
                let left = flat[j];
                let right = flat[j + 1];
                let lm = self.metas[left.0 as usize];
                let rm = self.metas[right.0 as usize];

                // Universal-nullable absorption into `TopStar`: `R · TopStar -> TopStar`, `TopStar · R -> TopStar`.
                if left == RegId::TOP_STAR
                    && rm.nullable_mask == VALID_LOC_MASK
                    && (rm.flags & META_HAS_LOOKAROUND) == 0
                {
                    flat.remove(j + 1);
                    changed = true;
                    continue;
                }
                if right == RegId::TOP_STAR
                    && lm.nullable_mask == VALID_LOC_MASK
                    && (lm.flags & META_HAS_LOOKAROUND) == 0
                {
                    flat.remove(j);
                    changed = true;
                    continue;
                }

                // Duplicate identical anchors: `Anchor(k) · Anchor(k) -> Anchor(k)`.
                if left == right && matches!(self.nodes[left.0 as usize], RegNode::Anchor(_)) {
                    flat.remove(j + 1);
                    changed = true;
                    continue;
                }

                // Single-byte positive lookahead before a single-byte predicate: `(?=p1) · p2 -> (p1 & p2)`.
                if let (
                    RegNode::Look {
                        kind: LookKind::AheadPos,
                        body: lb,
                    },
                    RegNode::Pred(p2),
                ) = (&self.nodes[left.0 as usize], &self.nodes[right.0 as usize])
                    && let RegNode::Pred(p1) = self.nodes[lb.0 as usize]
                {
                    let merged = self.preds[p1.0 as usize] & self.preds[p2.0 as usize];
                    let m_id = self.mk_pred_reach(merged);
                    if m_id == RegId::BOT {
                        return RegId::BOT;
                    }
                    flat[j] = m_id;
                    flat.remove(j + 1);
                    changed = true;
                    continue;
                }

                // Single-byte positive lookbehind after a single-byte predicate: `p1 · (?<=p2) -> (p1 & p2)`.
                if let (
                    RegNode::Pred(p1),
                    RegNode::Look {
                        kind: LookKind::BehindPos,
                        body: rb,
                    },
                ) = (&self.nodes[left.0 as usize], &self.nodes[right.0 as usize])
                    && let RegNode::Pred(p2) = self.nodes[rb.0 as usize]
                {
                    let merged = self.preds[p1.0 as usize] & self.preds[p2.0 as usize];
                    let m_id = self.mk_pred_reach(merged);
                    if m_id == RegId::BOT {
                        return RegId::BOT;
                    }
                    flat[j] = m_id;
                    flat.remove(j + 1);
                    changed = true;
                    continue;
                }

                // Coalesce adjacent loops over identical pure body.
                let pure_pair = match (&self.nodes[left.0 as usize], &self.nodes[right.0 as usize])
                {
                    (
                        RegNode::Loop {
                            body: b1,
                            min: m1,
                            max: x1,
                        },
                        RegNode::Loop {
                            body: b2,
                            min: m2,
                            max: x2,
                        },
                    ) if b1 == b2 => Some((*b1, *m1, *x1, *m2, *x2)),
                    (
                        RegNode::Loop {
                            body: b1,
                            min: m1,
                            max: x1,
                        },
                        _,
                    ) if *b1 == right => Some((*b1, *m1, *x1, 1, Some(1))),
                    (
                        _,
                        RegNode::Loop {
                            body: b2,
                            min: m2,
                            max: x2,
                        },
                    ) if left == *b2 => Some((*b2, 1, Some(1), *m2, *x2)),
                    _ => None,
                };
                if let Some((body, m1, x1, m2, x2)) = pure_pair {
                    let bm = self.metas[body.0 as usize];
                    let anchor_or_look = META_HAS_ANCHOR_START
                        | META_HAS_ANCHOR_END
                        | META_HAS_LF_ANCHOR
                        | META_HAS_LOOKAROUND;
                    if (bm.flags & anchor_or_look) == 0
                        && let Some(new_min) = m1.checked_add(m2)
                    {
                        let new_max = match (x1, x2) {
                            (Some(a), Some(b)) => a.checked_add(b),
                            _ => None,
                        };
                        if !(x1.is_some() && x2.is_some() && new_max.is_none()) {
                            let merged_loop = self.mk_loop(body, new_min, new_max);
                            flat[j] = merged_loop;
                            flat.remove(j + 1);
                            changed = true;
                            continue;
                        }
                    }
                }

                j += 1;
            }

            if !changed {
                break;
            }
        }

        if flat.is_empty() {
            return RegId::EPS;
        }
        if flat.len() == 1 {
            return flat[0];
        }

        let mut nullable_mask = VALID_LOC_MASK;
        let mut min_len = 0u32;
        let mut max_len = Some(0u32);
        let mut flags = 0u8;
        for &c in &flat {
            let m = self.metas[c.0 as usize];
            nullable_mask &= m.nullable_mask;
            min_len = min_len.saturating_add(m.min_len);
            max_len = match (max_len, m.max_len) {
                (Some(a), Some(b)) => a.checked_add(b),
                _ => None,
            };
            flags |= m.flags;
        }

        let children: SmallVec<[RegId; 4]> = flat.into_iter().collect();
        self.alloc_raw_node(
            RegNode::Concat(children),
            RegMeta {
                nullable_mask,
                min_len,
                max_len,
                flags,
            },
        )
    }

    #[inline]
    pub fn mk_union2(&mut self, a: RegId, b: RegId) -> RegId {
        if a == b {
            return a;
        }
        self.mk_union(&[a, b])
    }

    pub fn mk_union(&mut self, items: &[RegId]) -> RegId {
        let mut flat: SmallVec<[RegId; 8]> = SmallVec::new();
        let mut merged_pred = CharReach::empty();
        let mut has_pred = false;

        let mut stack: SmallVec<[RegId; 8]> = SmallVec::from_slice(items);
        while let Some(it) = stack.pop() {
            if it == RegId::BOT {
                continue;
            }
            if it == RegId::TOP_STAR {
                return RegId::TOP_STAR;
            }
            match &self.nodes[it.0 as usize] {
                RegNode::Union(sub) => {
                    for &s in sub.iter().rev() {
                        stack.push(s);
                    }
                }
                RegNode::Pred(pid) => {
                    merged_pred |= self.preds[pid.0 as usize];
                    has_pred = true;
                }
                _ => flat.push(it),
            }
        }

        if has_pred && !merged_pred.is_empty() {
            flat.push(self.mk_pred_reach(merged_pred));
        }

        if flat.is_empty() {
            return RegId::BOT;
        }
        flat.sort_unstable();
        flat.dedup();

        // Check `R | ~R -> TopStar` and absorption `(R & S) | R -> R`.
        for idx in 0..flat.len() {
            let c = flat[idx];
            if let RegNode::Compl(inner) = self.nodes[c.0 as usize]
                && flat.binary_search(&inner).is_ok()
            {
                return RegId::TOP_STAR;
            }
        }
        let snapshot: SmallVec<[RegId; 8]> = flat.clone();
        flat.retain(|c| {
            let cid = *c;
            if let RegNode::Inter(ikids) = &self.nodes[cid.0 as usize] {
                !ikids.iter().any(|k| snapshot.binary_search(k).is_ok())
            } else {
                true
            }
        });

        if flat.is_empty() {
            return RegId::BOT;
        }
        if flat.len() == 1 {
            return flat[0];
        }

        let mut nullable_mask = 0u16;
        let mut min_len = u32::MAX;
        let mut max_len = Some(0u32);
        let mut flags = 0u8;
        for &c in &flat {
            let m = self.metas[c.0 as usize];
            nullable_mask |= m.nullable_mask;
            min_len = min_len.min(m.min_len);
            max_len = match (max_len, m.max_len) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            flags |= m.flags;
        }

        let children: SmallVec<[RegId; 4]> = flat.into_iter().collect();
        self.alloc_raw_node(
            RegNode::Union(children),
            RegMeta {
                nullable_mask,
                min_len,
                max_len,
                flags,
            },
        )
    }

    #[inline]
    pub fn mk_inter2(&mut self, a: RegId, b: RegId) -> RegId {
        if a == b {
            return a;
        }
        self.mk_inter(&[a, b])
    }

    pub fn mk_inter(&mut self, items: &[RegId]) -> RegId {
        let mut flat: SmallVec<[RegId; 8]> = SmallVec::new();
        let mut merged_pred = CharReach::all();
        let mut has_pred = false;

        let mut stack: SmallVec<[RegId; 8]> = SmallVec::from_slice(items);
        while let Some(it) = stack.pop() {
            if it == RegId::BOT {
                return RegId::BOT;
            }
            if it == RegId::TOP_STAR {
                continue;
            }
            match &self.nodes[it.0 as usize] {
                RegNode::Inter(sub) => {
                    for &s in sub.iter().rev() {
                        stack.push(s);
                    }
                }
                RegNode::Pred(pid) => {
                    merged_pred &= self.preds[pid.0 as usize];
                    if merged_pred.is_empty() {
                        return RegId::BOT;
                    }
                    has_pred = true;
                }
                _ => flat.push(it),
            }
        }

        if has_pred {
            let p_reg = self.mk_pred_reach(merged_pred);
            if p_reg == RegId::BOT {
                return RegId::BOT;
            }
            flat.push(p_reg);
        }

        if flat.is_empty() {
            return RegId::TOP_STAR;
        }

        flat.sort_unstable();
        flat.dedup();

        // Coalesce predicate-loop bounds: `p1{m1,n1} & p2{m2,n2} -> (p1 & p2){max(m1,m2), min(n1,n2)}`.
        let mut pred_loops: SmallVec<[(CharReach, u32, Option<u32>, usize); 4]> = SmallVec::new();
        for (idx, &c) in flat.iter().enumerate() {
            if let RegNode::Loop {
                body,
                min: mn,
                max: mx,
            } = self.nodes[c.0 as usize]
                && let RegNode::Pred(pid) = self.nodes[body.0 as usize]
            {
                pred_loops.push((self.preds[pid.0 as usize], mn, mx, idx));
            }
        }
        if pred_loops.len() >= 2 {
            let mut reach_acc = CharReach::all();
            let mut min_acc = 0u32;
            let mut max_acc: Option<u32> = None;
            for &(r, mn, mx, _) in &pred_loops {
                reach_acc &= r;
                min_acc = min_acc.max(mn);
                max_acc = match (max_acc, mx) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, b) => b,
                };
            }
            if let Some(mx) = max_acc
                && min_acc > mx
            {
                return RegId::BOT;
            }
            if reach_acc.is_empty() && min_acc > 0 {
                return RegId::BOT;
            }
            let remove_indices: SmallVec<[usize; 4]> = pred_loops.iter().map(|x| x.3).collect();
            for &ridx in remove_indices.iter().rev() {
                flat.remove(ridx);
            }
            let body = self.mk_pred_reach(reach_acc);
            let combined = self.mk_loop(body, min_acc, max_acc);
            if combined == RegId::BOT {
                return RegId::BOT;
            }
            if combined != RegId::TOP_STAR {
                flat.push(combined);
                flat.sort_unstable();
                flat.dedup();
            }
        }

        // Contradiction `R & ~R -> Bot` and absorption `(R | S) & R -> R`.
        for idx in 0..flat.len() {
            let c = flat[idx];
            if let RegNode::Compl(inner) = self.nodes[c.0 as usize]
                && flat.binary_search(&inner).is_ok()
            {
                return RegId::BOT;
            }
        }
        let snapshot: SmallVec<[RegId; 8]> = flat.clone();
        flat.retain(|c| {
            let cid = *c;
            if let RegNode::Union(ukids) = &self.nodes[cid.0 as usize] {
                !ukids.iter().any(|k| snapshot.binary_search(k).is_ok())
            } else {
                true
            }
        });

        if flat.is_empty() {
            return RegId::TOP_STAR;
        }
        if flat.len() == 1 {
            return flat[0];
        }

        // Compute interval intersection `[glb_min, lub_max]` and `nullable_mask` in O(1).
        let mut nullable_mask = VALID_LOC_MASK;
        let mut glb_min = 0u32;
        let mut lub_max: Option<u32> = None;
        let mut flags = META_HAS_EXT_BOOL;
        for &c in &flat {
            let m = self.metas[c.0 as usize];
            nullable_mask &= m.nullable_mask;
            glb_min = glb_min.max(m.min_len);
            lub_max = match (lub_max, m.max_len) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, b) => b,
            };
            flags |= m.flags;
        }

        if let Some(mx) = lub_max {
            if glb_min > mx {
                return RegId::BOT;
            }
            if mx == 0 && (flags & (META_HAS_LOOKAROUND | META_HAS_END_CRLF)) == 0 {
                if nullable_mask == 0 {
                    return RegId::BOT;
                }
                if nullable_mask == VALID_LOC_MASK {
                    return RegId::EPS;
                }
            }
        }

        if glb_min >= 1 {
            let mut first_mask = CharReach::all();
            let mut last_mask = CharReach::all();
            for &c in &flat {
                if self.metas[c.0 as usize].min_len >= 1 {
                    first_mask &= self.first_byte_overapprox(c);
                    last_mask &= self.last_byte_overapprox(c);
                    if first_mask.is_empty() || last_mask.is_empty() {
                        return RegId::BOT;
                    }
                }
            }
        }

        let children: SmallVec<[RegId; 4]> = flat.into_iter().collect();
        self.alloc_raw_node(
            RegNode::Inter(children),
            RegMeta {
                nullable_mask,
                min_len: glb_min,
                max_len: lub_max,
                flags,
            },
        )
    }

    pub fn mk_compl(&mut self, inner: RegId) -> RegId {
        match &self.nodes[inner.0 as usize] {
            RegNode::Bot => return RegId::TOP_STAR,
            RegNode::TopStar => return RegId::BOT,
            RegNode::Compl(orig) => return *orig,
            RegNode::Concat(kids)
                if kids.len() == 3 && kids[0] == RegId::TOP_STAR && kids[2] == RegId::TOP_STAR =>
            {
                if let RegNode::Pred(pid) = self.nodes[kids[1].0 as usize] {
                    let inv_pid = self.pred_not(pid);
                    let inv_pred = self.mk_pred(inv_pid);
                    return self.mk_loop(inv_pred, 0, None);
                }
            }
            _ => {}
        }

        let im = self.metas[inner.0 as usize];
        let nullable_mask = (!im.nullable_mask) & VALID_LOC_MASK;

        let mut min_len = if nullable_mask == 0 { 1 } else { 0 };
        let mut max_len = None;
        if let RegNode::Loop {
            body: RegId::TOP,
            min,
            max,
        } = self.nodes[inner.0 as usize]
        {
            if min == 0
                && let Some(mx) = max
            {
                min_len = mx.saturating_add(1);
            } else if min >= 1 && max.is_none() {
                min_len = 0;
                max_len = Some(min - 1);
            }
        }

        let flags = im.flags | META_HAS_EXT_BOOL;
        self.alloc_raw_node(
            RegNode::Compl(inner),
            RegMeta {
                nullable_mask,
                min_len,
                max_len,
                flags,
            },
        )
    }

    pub fn mk_loop(&mut self, body: RegId, min: u32, max: Option<u32>) -> RegId {
        if let Some(mx) = max {
            if min > mx {
                return RegId::BOT;
            }
            if mx == 0 {
                return RegId::EPS;
            }
            if min == 1 && mx == 1 {
                return body;
            }
        }
        match self.nodes[body.0 as usize] {
            RegNode::Eps => return RegId::EPS,
            RegNode::Bot => return if min == 0 { RegId::EPS } else { RegId::BOT },
            RegNode::TopStar => return RegId::TOP_STAR,
            RegNode::Pred(PredId::ALL) if min == 0 && max.is_none() => return RegId::TOP_STAR,
            RegNode::Anchor(_) => return if min == 0 { RegId::EPS } else { body },
            RegNode::Loop {
                body: inner,
                min: imin,
                max: None,
            } if min == 0 && max.is_none() && imin <= 1 => {
                return self.mk_loop(inner, 0, None);
            }
            _ => {}
        }

        let bm = self.metas[body.0 as usize];
        let nullable_mask = if min == 0 {
            VALID_LOC_MASK
        } else {
            bm.nullable_mask
        };
        let min_len = bm.min_len.saturating_mul(min);
        let max_len = match (max, bm.max_len) {
            (_, Some(0)) => Some(0),
            (Some(mx), Some(bmx)) => bmx.checked_mul(mx),
            _ => None,
        };

        self.alloc_raw_node(
            RegNode::Loop { body, min, max },
            RegMeta {
                nullable_mask,
                min_len,
                max_len,
                flags: bm.flags,
            },
        )
    }

    pub fn mk_look(&mut self, kind: LookKind, body: RegId) -> RegId {
        if body == RegId::BOT {
            return match kind {
                LookKind::AheadPos | LookKind::BehindPos => RegId::BOT,
                LookKind::AheadNeg | LookKind::BehindNeg => RegId::EPS,
            };
        }
        if body == RegId::EPS || body == RegId::TOP_STAR {
            return match kind {
                LookKind::AheadPos | LookKind::BehindPos => RegId::EPS,
                LookKind::AheadNeg | LookKind::BehindNeg => RegId::BOT,
            };
        }
        let bm = self.metas[body.0 as usize];
        if bm.nullable_mask == VALID_LOC_MASK && (bm.flags & META_HAS_LOOKAROUND) == 0 {
            return match kind {
                LookKind::AheadPos | LookKind::BehindPos => RegId::EPS,
                LookKind::AheadNeg | LookKind::BehindNeg => RegId::BOT,
            };
        }

        // Single-byte negative lookaround ERE# rewrites:
        // `(?!ψ) -> (?=¬ψ) | \z`, `(?<!ψ) -> (?<=¬ψ) | \A`.
        if let RegNode::Pred(pid) = self.nodes[body.0 as usize] {
            match kind {
                LookKind::AheadNeg => {
                    let inv = self.pred_not(pid);
                    let pos_la = if inv == PredId::EMPTY {
                        RegId::BOT
                    } else {
                        let inv_reg = self.mk_pred(inv);
                        self.mk_look(LookKind::AheadPos, inv_reg)
                    };
                    let end = self.mk_anchor(AnchorKind::End);
                    return self.mk_union2(pos_la, end);
                }
                LookKind::BehindNeg => {
                    let inv = self.pred_not(pid);
                    let pos_lb = if inv == PredId::EMPTY {
                        RegId::BOT
                    } else {
                        let inv_reg = self.mk_pred(inv);
                        self.mk_look(LookKind::BehindPos, inv_reg)
                    };
                    let start = self.mk_anchor(AnchorKind::Start);
                    return self.mk_union2(pos_lb, start);
                }
                _ => {}
            }
        }

        let mut nullable_mask = VALID_LOC_MASK;
        match kind {
            LookKind::AheadPos => {
                if bm.min_len > 0 {
                    nullable_mask &= !LOC_AT_END;
                }
                if let RegNode::Pred(pid) = self.nodes[body.0 as usize] {
                    let r = self.preds[pid.0 as usize];
                    if !r.contains(b'\n') {
                        nullable_mask &= !LOC_BEFORE_LF;
                    } else if r.count() == 1 {
                        nullable_mask &= LOC_BEFORE_LF;
                    }
                }
            }
            LookKind::BehindPos => {
                if bm.min_len > 0 {
                    nullable_mask &= !LOC_AT_START;
                }
                if let RegNode::Pred(pid) = self.nodes[body.0 as usize] {
                    let r = self.preds[pid.0 as usize];
                    if !r.contains(b'\n') {
                        nullable_mask &= !LOC_AFTER_LF;
                    } else if r.count() == 1 {
                        nullable_mask &= LOC_AFTER_LF;
                    }
                }
            }
            LookKind::AheadNeg | LookKind::BehindNeg => {}
        }

        let mut flags = bm.flags | META_HAS_LOOKAROUND;
        if let RegNode::Pred(pid) = self.nodes[body.0 as usize] {
            let r = self.preds[pid.0 as usize];
            if r.contains(b'\n') && !r.is_all() {
                flags |= META_HAS_LF_ANCHOR;
            }
        }

        self.alloc_raw_node(
            RegNode::Look { kind, body },
            RegMeta {
                nullable_mask,
                min_len: 0,
                max_len: Some(0),
                flags,
            },
        )
    }

    fn intern_tregex_raw(&mut self, tr: TRegex) -> TRegexId {
        if let Some(&id) = self.tregex_map.get(&tr) {
            return id;
        }
        let id = TRegexId(self.tregexes.len() as u32);
        self.tregexes.push(tr);
        self.tregex_map.insert(tr, id);
        id
    }

    #[inline]
    pub fn mk_tregex_leaf(&mut self, reg: RegId) -> TRegexId {
        match reg {
            RegId::BOT => TRegexId::BOT,
            RegId::TOP_STAR => TRegexId::TOP_STAR,
            RegId::EPS => TRegexId::EPS,
            _ => self.intern_tregex_raw(TRegex::Leaf(reg)),
        }
    }

    /// Builds the unique canonical Clean Ordered `TRegex` from an arbitrary list of
    /// `(CharReach, RegId)` pairs whose reaches partition `CharReach::all()`.
    /// Two transition functions `f, g : Σ -> RegId` produce the exact same `TRegexId`
    /// if and only if `∀ b ∈ 0..=255: f(b) == g(b)`.
    fn mk_canonical_tregex_from_pairs(&mut self, pairs: &[(CharReach, RegId)]) -> TRegexId {
        let mut by_reg: SmallVec<[(RegId, CharReach); 8]> = SmallVec::new();
        let mut covered = CharReach::empty();
        for &(reach, reg) in pairs {
            let eff = reach - covered;
            if eff.is_empty() {
                continue;
            }
            covered |= eff;
            if let Some(slot) = by_reg.iter_mut().find(|(r, _)| *r == reg) {
                slot.1 |= eff;
            } else {
                by_reg.push((reg, eff));
            }
        }
        let rem = !covered;
        if !rem.is_empty() {
            if let Some(slot) = by_reg.iter_mut().find(|(r, _)| *r == RegId::BOT) {
                slot.1 |= rem;
            } else {
                by_reg.push((RegId::BOT, rem));
            }
        }
        if by_reg.is_empty() {
            return TRegexId::BOT;
        }
        by_reg.sort_unstable_by_key(|(r, _)| *r);
        if by_reg.len() == 1 {
            return self.mk_tregex_leaf(by_reg[0].0);
        }

        let last_reg = by_reg.last().unwrap().0;
        let mut acc = self.mk_tregex_leaf(last_reg);
        for &(reg, reach) in by_reg[..by_reg.len() - 1].iter().rev() {
            let cond = self.intern_pred(reach);
            let leaf = self.mk_tregex_leaf(reg);
            acc = self.intern_tregex_raw(TRegex::Ite {
                cond,
                then_br: leaf,
                else_br: acc,
            });
        }
        acc
    }

    #[inline]
    fn mk_ite_pred_eps_bot(&mut self, pred: PredId) -> TRegexId {
        let r = self.preds[pred.0 as usize];
        self.mk_canonical_tregex_from_pairs(&[(r, RegId::EPS), (!r, RegId::BOT)])
    }

    /// Evaluates a transition regex on a concrete byte `b`.
    #[inline]
    pub fn eval_tregex(&self, mut tr: TRegexId, b: u8) -> RegId {
        loop {
            match self.tregexes[tr.0 as usize] {
                TRegex::Leaf(r) => return r,
                TRegex::Ite {
                    cond,
                    then_br,
                    else_br,
                } => {
                    if self.preds[cond.0 as usize].contains(b) {
                        tr = then_br;
                    } else {
                        tr = else_br;
                    }
                }
            }
        }
    }

    /// Returns all reachable `(path_reach, leaf_reg_id)` pairs of a clean `TRegex`.
    pub fn tregex_leaves(&self, tr: TRegexId) -> Vec<(CharReach, RegId)> {
        let mut out = Vec::new();
        let mut stack = vec![(CharReach::all(), tr)];
        while let Some((beta, cur)) = stack.pop() {
            if beta.is_empty() {
                continue;
            }
            match self.tregexes[cur.0 as usize] {
                TRegex::Leaf(r) => out.push((beta, r)),
                TRegex::Ite {
                    cond,
                    then_br,
                    else_br,
                } => {
                    let cr = self.preds[cond.0 as usize];
                    let b_else = beta - cr;
                    let b_then = beta & cr;
                    if !b_else.is_empty() {
                        stack.push((b_else, else_br));
                    }
                    if !b_then.is_empty() {
                        stack.push((b_then, then_br));
                    }
                }
            }
        }
        out
    }

    fn tregex_all_leaves_eq(&self, tr: TRegexId, target: RegId) -> bool {
        match self.tregexes[tr.0 as usize] {
            TRegex::Leaf(r) => r == target,
            TRegex::Ite {
                then_br, else_br, ..
            } => {
                self.tregex_all_leaves_eq(then_br, target)
                    && self.tregex_all_leaves_eq(else_br, target)
            }
        }
    }

    /// Reverse Derivative Equivalence folding (`EREQ` Sec 8.1):
    /// Maps `(normal_deriv_tree, after_lf_deriv_tree, nullable_mask) -> canonical_reg_id` in O(1).
    pub fn canonicalize_rev_deriv(&mut self, r: RegId) -> Result<RegId, EbaError> {
        if matches!(r, RegId::BOT | RegId::TOP_STAR | RegId::EPS | RegId::TOP) {
            return Ok(r);
        }
        let m = self.metas[r.0 as usize];
        let unsafe_fold_flags = META_HAS_ANCHOR_START | META_HAS_LOOKAROUND | META_HAS_END_CRLF;
        if (m.flags & unsafe_fold_flags) != 0 {
            return Ok(r);
        }

        let d_norm = derivative_tree(self, r, false, false)?;
        let d_lf = if (m.flags & META_HAS_LF_ANCHOR) != 0 {
            derivative_tree(self, r, false, true)?
        } else {
            d_norm
        };
        let nmask = m.nullable_mask;

        if d_norm == TRegexId::BOT && d_lf == TRegexId::BOT {
            if nmask == 0 {
                return Ok(RegId::BOT);
            }
            if nmask == VALID_LOC_MASK && (m.flags & META_HAS_ANCHOR_END) == 0 {
                return Ok(RegId::EPS);
            }
        }
        if nmask == VALID_LOC_MASK
            && (m.flags & META_HAS_ANCHOR_END) == 0
            && d_lf == d_norm
            && self.tregex_all_leaves_eq(d_norm, r)
        {
            return Ok(RegId::TOP_STAR);
        }

        let key = (d_norm, d_lf, nmask);
        if let Some(&canon) = self.rev_deriv_map.get(&key) {
            return Ok(canon);
        }
        self.rev_deriv_map.insert(key, r);
        Ok(r)
    }
}

fn lift_compl(arena: &mut RegArena, tr: TRegexId) -> TRegexId {
    let leaves = arena.tregex_leaves(tr);
    let mut mapped: SmallVec<[(CharReach, RegId); 8]> = SmallVec::with_capacity(leaves.len());
    for (reach, r) in leaves {
        let cr = arena.mk_compl(r);
        mapped.push((reach, cr));
    }
    arena.mk_canonical_tregex_from_pairs(&mapped)
}

fn lift_concat_right(arena: &mut RegArena, tr: TRegexId, suffix: RegId) -> TRegexId {
    if suffix == RegId::EPS {
        return tr;
    }
    if suffix == RegId::BOT || tr == TRegexId::BOT {
        return TRegexId::BOT;
    }
    let leaves = arena.tregex_leaves(tr);
    let mut mapped: SmallVec<[(CharReach, RegId); 8]> = SmallVec::with_capacity(leaves.len());
    for (reach, r) in leaves {
        let cat = arena.mk_concat2(r, suffix);
        mapped.push((reach, cat));
    }
    arena.mk_canonical_tregex_from_pairs(&mapped)
}

fn lift_binary(arena: &mut RegArena, f: TRegexId, g: TRegexId, op: BinOp) -> TRegexId {
    if f == g {
        return f;
    }
    match op {
        BinOp::Union => {
            if f == TRegexId::BOT {
                return g;
            }
            if g == TRegexId::BOT {
                return f;
            }
            if f == TRegexId::TOP_STAR || g == TRegexId::TOP_STAR {
                return TRegexId::TOP_STAR;
            }
        }
        BinOp::Inter => {
            if f == TRegexId::BOT || g == TRegexId::BOT {
                return TRegexId::BOT;
            }
            if f == TRegexId::TOP_STAR {
                return g;
            }
            if g == TRegexId::TOP_STAR {
                return f;
            }
        }
    }

    let lf = arena.tregex_leaves(f);
    let lg = arena.tregex_leaves(g);
    let mut combined: SmallVec<[(CharReach, RegId); 16]> = SmallVec::new();
    for &(rf, reg_f) in &lf {
        for &(rg, reg_g) in &lg {
            if !rf.overlaps(&rg) {
                continue;
            }
            let inter_reach = rf & rg;
            let res_reg = match op {
                BinOp::Union => arena.mk_union2(reg_f, reg_g),
                BinOp::Inter => arena.mk_inter2(reg_f, reg_g),
            };
            combined.push((inter_reach, res_reg));
        }
    }
    arena.mk_canonical_tregex_from_pairs(&combined)
}

/// Multiplexes `(pred ? on_true : on_false)` while maintaining canonical Clean `TRegex` form.
fn mux_on_pred(
    arena: &mut RegArena,
    pred: PredId,
    on_true: TRegexId,
    on_false: TRegexId,
) -> TRegexId {
    if on_true == on_false {
        return on_true;
    }
    let r = arena.pred_reach(pred);
    let nr = !r;
    let mut pairs: SmallVec<[(CharReach, RegId); 8]> = SmallVec::new();
    if !r.is_empty() {
        for (br, reg) in arena.tregex_leaves(on_true) {
            let sub = br & r;
            if !sub.is_empty() {
                pairs.push((sub, reg));
            }
        }
    }
    if !nr.is_empty() {
        for (br, reg) in arena.tregex_leaves(on_false) {
            let sub = br & nr;
            if !sub.is_empty() {
                pairs.push((sub, reg));
            }
        }
    }
    arena.mk_canonical_tregex_from_pairs(&pairs)
}

/// Computes the Clean Ordered 1-byte symbolic derivative `TRegex` of `r` at `(at_start, after_lf)`.
pub fn derivative_tree(
    arena: &mut RegArena,
    r: RegId,
    at_start: bool,
    after_lf: bool,
) -> Result<TRegexId, EbaError> {
    if arena.len() > arena.node_limit() {
        return Err(EbaError::ArenaBudgetExceeded {
            limit: arena.node_limit(),
        });
    }
    let m = arena.meta(r);
    let eff_start = at_start && (m.flags & META_HAS_ANCHOR_START) != 0;
    let eff_lf = after_lf && (m.flags & META_HAS_LF_ANCHOR) != 0;
    let ctx = (eff_start as u8) | ((eff_lf as u8) << 1);
    if let Some(&cached) = arena.deriv_cache.get(&(r, ctx)) {
        return Ok(cached);
    }

    let node_clone = arena.node(r).clone();
    let res = match node_clone {
        RegNode::Bot | RegNode::Eps | RegNode::Anchor(_) => TRegexId::BOT,
        RegNode::TopStar => TRegexId::TOP_STAR,
        RegNode::Pred(pid) => arena.mk_ite_pred_eps_bot(pid),
        RegNode::Look { .. } => {
            return Err(EbaError::UnsupportedLookaround(
                "uneliminated lookaround inside derivative_tree",
            ));
        }
        RegNode::Compl(inner) => {
            let d_in = derivative_tree(arena, inner, at_start, after_lf)?;
            lift_compl(arena, d_in)
        }
        RegNode::Union(kids) => {
            let mut acc = TRegexId::BOT;
            for k in kids {
                let dk = derivative_tree(arena, k, at_start, after_lf)?;
                acc = lift_binary(arena, acc, dk, BinOp::Union);
                if acc == TRegexId::TOP_STAR {
                    break;
                }
            }
            acc
        }
        RegNode::Inter(kids) => {
            let mut acc = TRegexId::TOP_STAR;
            for k in kids {
                let dk = derivative_tree(arena, k, at_start, after_lf)?;
                acc = lift_binary(arena, acc, dk, BinOp::Inter);
                if acc == TRegexId::BOT {
                    break;
                }
            }
            acc
        }
        RegNode::Loop { body, min, max } => {
            let d_body = derivative_tree(arena, body, at_start, after_lf)?;
            let next_max = max.map(|mx| mx - 1);
            let bm = arena.meta(body);
            let anchor_flags = META_HAS_ANCHOR_START | META_HAS_ANCHOR_END | META_HAS_LF_ANCHOR;
            let next_min = if min > 0
                && (bm.flags & anchor_flags) != 0
                && arena.is_nullable_at(body, at_start, false, after_lf, false)
                && !arena.is_nullable_at(body, false, false, false, false)
            {
                0
            } else {
                min.saturating_sub(1)
            };
            let tail = arena.mk_loop(body, next_min, next_max);
            lift_concat_right(arena, d_body, tail)
        }
        RegNode::Concat(kids) => {
            let head = kids[0];
            let tail = arena.mk_concat(&kids[1..]);
            match arena.node(head).clone() {
                RegNode::Anchor(AnchorKind::EndCRLF) => {
                    let d_tail = derivative_tree(arena, tail, at_start, after_lf)?;
                    let after_nl = arena.eval_tregex(d_tail, b'\n');
                    let end_anch = arena.mk_anchor(AnchorKind::End);
                    let guarded = arena.mk_concat2(after_nl, end_anch);
                    let leaf = arena.mk_tregex_leaf(guarded);
                    mux_on_pred(arena, PredId::LF, leaf, TRegexId::BOT)
                }
                RegNode::Look {
                    kind: LookKind::AheadPos,
                    body: lb,
                } => {
                    if let RegNode::Pred(pid) = *arena.node(lb) {
                        let d_tail = derivative_tree(arena, tail, at_start, after_lf)?;
                        mux_on_pred(arena, pid, d_tail, TRegexId::BOT)
                    } else {
                        return Err(EbaError::UnsupportedLookaround(
                            "multi-byte lookahead inside concatenation derivative",
                        ));
                    }
                }
                _ => {
                    let d_head = derivative_tree(arena, head, at_start, after_lf)?;
                    let d_head_tail = lift_concat_right(arena, d_head, tail);
                    let null_non_lf = arena.is_nullable_at(head, at_start, false, after_lf, false);
                    let null_before_lf =
                        arena.is_nullable_at(head, at_start, false, after_lf, true);
                    if !null_non_lf && !null_before_lf {
                        d_head_tail
                    } else {
                        let d_tail = derivative_tree(arena, tail, at_start, after_lf)?;
                        let d_both = lift_binary(arena, d_head_tail, d_tail, BinOp::Union);
                        if null_non_lf && null_before_lf {
                            d_both
                        } else if null_before_lf {
                            mux_on_pred(arena, PredId::LF, d_both, d_head_tail)
                        } else {
                            mux_on_pred(arena, PredId::LF, d_head_tail, d_both)
                        }
                    }
                }
            }
        }
    };

    if arena.len() > arena.node_limit() {
        return Err(EbaError::ArenaBudgetExceeded {
            limit: arena.node_limit(),
        });
    }
    arena.deriv_cache.insert((r, ctx), res);
    Ok(res)
}

// ============================================================================
// Section 2: Extended Boolean Regex Parser & `Hir` Lowering
// ============================================================================

#[derive(Clone, Copy)]
struct ActiveFlags {
    caseless: bool,
    dotall: bool,
    multiline: bool,
    crlf: bool,
    utf8: bool,
}

impl ActiveFlags {
    fn from_pattern_flags(flags: PatternFlags) -> Self {
        Self {
            caseless: flags.contains(PatternFlags::CASELESS),
            dotall: flags.contains(PatternFlags::DOTALL),
            multiline: flags.contains(PatternFlags::MULTILINE),
            crlf: false,
            utf8: flags.contains(PatternFlags::UTF8) || flags.contains(PatternFlags::UCP),
        }
    }
}

fn reach_digit() -> CharReach {
    CharReach::from_range(b'0', b'9')
}

fn reach_word() -> CharReach {
    let mut r = CharReach::from_range(b'0', b'9');
    r |= CharReach::from_range(b'A', b'Z');
    r |= CharReach::from_range(b'a', b'z');
    r.set(b'_');
    r
}

fn reach_space() -> CharReach {
    let mut r = CharReach::empty();
    for b in [b'\t', b'\n', 0x0B, 0x0C, b'\r', b' '] {
        r.set(b);
    }
    r
}

fn reach_horiz_space() -> CharReach {
    let mut r = CharReach::empty();
    for b in [0x09, 0x20, 0xA0] {
        r.set(b);
    }
    r
}

fn reach_vert_space() -> CharReach {
    let mut r = CharReach::empty();
    for b in [0x0A, 0x0B, 0x0C, 0x0D, 0x85] {
        r.set(b);
    }
    r
}

fn posix_class_reach(name: &str) -> Option<CharReach> {
    let (neg, key) = if let Some(rest) = name.strip_prefix('^') {
        (true, rest)
    } else {
        (false, name)
    };
    let base = match key {
        "alnum" => {
            CharReach::from_range(b'0', b'9')
                | CharReach::from_range(b'A', b'Z')
                | CharReach::from_range(b'a', b'z')
        }
        "alpha" => CharReach::from_range(b'A', b'Z') | CharReach::from_range(b'a', b'z'),
        "ascii" => CharReach::from_range(0x00, 0x7F),
        "blank" => {
            let mut r = CharReach::empty();
            r.set(b' ');
            r.set(b'\t');
            r
        }
        "cntrl" => {
            let mut r = CharReach::from_range(0x00, 0x1F);
            r.set(0x7F);
            r
        }
        "digit" => reach_digit(),
        "graph" => CharReach::from_range(0x21, 0x7E),
        "lower" => CharReach::from_range(b'a', b'z'),
        "print" => CharReach::from_range(0x20, 0x7E),
        "punct" => {
            CharReach::from_range(0x21, 0x2F)
                | CharReach::from_range(0x3A, 0x40)
                | CharReach::from_range(0x5B, 0x60)
                | CharReach::from_range(0x7B, 0x7E)
        }
        "space" => reach_space(),
        "upper" => CharReach::from_range(b'A', b'Z'),
        "word" => reach_word(),
        "xdigit" => {
            CharReach::from_range(b'0', b'9')
                | CharReach::from_range(b'A', b'F')
                | CharReach::from_range(b'a', b'f')
        }
        _ => return None,
    };
    Some(if neg { !base } else { base })
}

fn mk_word_boundary(arena: &mut RegArena, negated: bool) -> RegId {
    let w = arena.mk_pred_reach(reach_word());
    if !negated {
        let nlb_w = arena.mk_look(LookKind::BehindNeg, w);
        let la_w = arena.mk_look(LookKind::AheadPos, w);
        let lb_w = arena.mk_look(LookKind::BehindPos, w);
        let nla_w = arena.mk_look(LookKind::AheadNeg, w);
        let b1 = arena.mk_concat2(nlb_w, la_w);
        let b2 = arena.mk_concat2(lb_w, nla_w);
        arena.mk_union2(b1, b2)
    } else {
        let lb_w = arena.mk_look(LookKind::BehindPos, w);
        let la_w = arena.mk_look(LookKind::AheadPos, w);
        let nlb_w = arena.mk_look(LookKind::BehindNeg, w);
        let nla_w = arena.mk_look(LookKind::AheadNeg, w);
        let b1 = arena.mk_concat2(lb_w, la_w);
        let b2 = arena.mk_concat2(nlb_w, nla_w);
        arena.mk_union2(b1, b2)
    }
}

struct ExtParser<'a> {
    arena: &'a mut RegArena,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    flags: ActiveFlags,
    enable_bool_ops: bool,
}

impl<'a> ExtParser<'a> {
    fn new(
        arena: &'a mut RegArena,
        mut expr: &'a str,
        pat_flags: PatternFlags,
        enable_bool_ops: bool,
    ) -> Self {
        let mut flags = ActiveFlags::from_pattern_flags(pat_flags);
        loop {
            if let Some(rest) = expr.strip_prefix("(*UTF8)") {
                flags.utf8 = true;
                expr = rest;
            } else if let Some(rest) = expr.strip_prefix("(*UTF)") {
                flags.utf8 = true;
                expr = rest;
            } else if let Some(rest) = expr.strip_prefix("(*UCP)") {
                flags.utf8 = true;
                expr = rest;
            } else {
                break;
            }
        }
        Self {
            arena,
            src: expr,
            bytes: expr.as_bytes(),
            pos: 0,
            flags,
            enable_bool_ops,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<RegId, EbaError> {
        let r = self.parse_union()?;
        if self.pos != self.bytes.len() {
            return Err(EbaError::Syntax(format!(
                "unexpected ')' at byte offset {}",
                self.pos
            )));
        }
        Ok(r)
    }

    fn parse_union(&mut self) -> Result<RegId, EbaError> {
        let first = self.parse_inter()?;
        if self.peek() != Some(b'|') {
            return Ok(first);
        }
        let mut branches: SmallVec<[RegId; 4]> = smallvec![first];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_inter()?);
        }
        Ok(self.arena.mk_union(&branches))
    }

    fn parse_inter(&mut self) -> Result<RegId, EbaError> {
        let first = self.parse_concat(false)?;
        if !self.enable_bool_ops || self.peek() != Some(b'&') {
            return Ok(first);
        }
        if matches!(
            self.bytes.get(self.pos.wrapping_sub(1)),
            None | Some(b'|' | b'(' | b':')
        ) && first == RegId::EPS
        {
            return Err(EbaError::Syntax(format!(
                "missing left operand for '&' at offset {}",
                self.pos
            )));
        }
        let mut arms: SmallVec<[RegId; 4]> = smallvec![first];
        while self.peek() == Some(b'&') {
            self.pos += 1;
            if matches!(self.peek(), None | Some(b'|' | b')' | b'&')) {
                return Err(EbaError::Syntax(format!(
                    "missing right operand for '&' at offset {}",
                    self.pos
                )));
            }
            arms.push(self.parse_concat(false)?);
        }
        Ok(self.arena.mk_inter(&arms))
    }

    fn at_tilde_stop(&self) -> bool {
        match self.peek() {
            None | Some(b'|' | b'&' | b')' | b'$') => true,
            Some(b'\\') => matches!(self.bytes.get(self.pos + 1), Some(b'z' | b'Z')),
            _ => false,
        }
    }

    fn parse_concat(&mut self, inside_tilde: bool) -> Result<RegId, EbaError> {
        let mut seq: SmallVec<[RegId; 8]> = SmallVec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' || (self.enable_bool_ops && b == b'&') {
                break;
            }
            if inside_tilde && self.at_tilde_stop() {
                break;
            }
            if self.enable_bool_ops && b == b'~' {
                self.pos += 1;
                let operand = self.parse_tilde_operand()?;
                seq.push(self.arena.mk_compl(operand));
                continue;
            }
            if let Some(item) = self.parse_quantified()? {
                seq.push(item);
            }
        }
        Ok(self.arena.mk_concat(&seq))
    }

    fn parse_tilde_operand(&mut self) -> Result<RegId, EbaError> {
        match self.peek() {
            None | Some(b'|' | b'&' | b')') => Err(EbaError::Syntax(format!(
                "missing operand after '~' at offset {}",
                self.pos
            ))),
            Some(b'~') => {
                self.pos += 1;
                let inner = self.parse_tilde_operand()?;
                Ok(self.arena.mk_compl(inner))
            }
            Some(b'(') => match self.parse_quantified()? {
                Some(r) => Ok(r),
                None => self.parse_tilde_operand(),
            },
            _ => self.parse_concat(true),
        }
    }

    /// Returns `Ok(None)` when a standalone inline flag group `(?i)` was consumed.
    fn parse_quantified(&mut self) -> Result<Option<RegId>, EbaError> {
        let Some(mut atom) = self.parse_atom()? else {
            return Ok(None);
        };
        while let Some(b) = self.peek() {
            match b {
                b'*' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = self.arena.mk_loop(atom, 0, None);
                }
                b'+' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = self.arena.mk_loop(atom, 1, None);
                }
                b'?' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = self.arena.mk_loop(atom, 0, Some(1));
                }
                b'{' => {
                    if let Some((min, max, adv)) = self.try_parse_brace_quant()? {
                        self.pos += adv;
                        if self.peek() == Some(b'?') {
                            self.pos += 1;
                        }
                        atom = self.arena.mk_loop(atom, min, max);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(Some(atom))
    }

    fn try_parse_brace_quant(&self) -> Result<Option<(u32, Option<u32>, usize)>, EbaError> {
        // `self.bytes[self.pos] == b'{'`
        let rest = &self.bytes[self.pos + 1..];
        let mut i = 0usize;
        while i < rest.len() && rest[i].is_ascii_digit() {
            i += 1;
        }
        if i == 0 || i >= rest.len() {
            return Ok(None);
        }
        let parse_u32 = |slice: &[u8]| -> Result<u32, EbaError> {
            let s = core::str::from_utf8(slice).unwrap();
            s.parse::<u32>()
                .map_err(|_| EbaError::Syntax(format!("quantifier bound overflow: {s}")))
        };
        if rest[i] == b'}' {
            let m = parse_u32(&rest[..i])?;
            return Ok(Some((m, Some(m), 1 + i + 1)));
        }
        if rest[i] != b',' {
            return Ok(None);
        }
        let min_slice = &rest[..i];
        i += 1;
        let max_start = i;
        while i < rest.len() && rest[i].is_ascii_digit() {
            i += 1;
        }
        if i >= rest.len() || rest[i] != b'}' {
            return Ok(None);
        }
        let m = parse_u32(min_slice)?;
        let max = if max_start == i {
            None
        } else {
            let n = parse_u32(&rest[max_start..i])?;
            if m > n {
                return Err(EbaError::Syntax(format!(
                    "invalid repetition range {{{m},{n}}}: min > max"
                )));
            }
            Some(n)
        };
        Ok(Some((m, max, 1 + i + 1)))
    }

    fn parse_atom(&mut self) -> Result<Option<RegId>, EbaError> {
        let Some(b) = self.peek() else {
            return Err(EbaError::Syntax("unexpected end of pattern".to_string()));
        };
        match b {
            b'*' | b'+' | b'?' => Err(EbaError::Syntax(format!(
                "dangling quantifier '{}' at offset {}",
                b as char, self.pos
            ))),
            b'^' => {
                self.pos += 1;
                let kind = if self.flags.multiline {
                    AnchorKind::StartLF
                } else {
                    AnchorKind::Start
                };
                Ok(Some(self.arena.mk_anchor(kind)))
            }
            b'$' => {
                self.pos += 1;
                let kind = if self.flags.crlf && self.flags.multiline {
                    AnchorKind::EndCRLF
                } else if self.flags.multiline {
                    AnchorKind::EndLF
                } else {
                    AnchorKind::End
                };
                Ok(Some(self.arena.mk_anchor(kind)))
            }
            b'.' => {
                self.pos += 1;
                let reach = CharReach::dot(self.flags.dotall);
                Ok(Some(self.arena.mk_pred_reach(reach)))
            }
            b'(' => self.parse_group(),
            b'[' => self.parse_char_class().map(Some),
            b'\\' => self.parse_escape_outside_class().map(Some),
            _ => {
                let ch = self.src[self.pos..].chars().next().unwrap();
                let ch_len = ch.len_utf8();
                self.pos += ch_len;
                if ch_len == 1 {
                    let byte = ch as u8;
                    let reach = if self.flags.caseless {
                        CharReach::from_byte_caseless(byte)
                    } else {
                        CharReach::from_byte(byte)
                    };
                    Ok(Some(self.arena.mk_pred_reach(reach)))
                } else {
                    let mut buf = [0u8; 4];
                    let encoded = ch.encode_utf8(&mut buf).as_bytes();
                    let mut seq: SmallVec<[RegId; 4]> = SmallVec::new();
                    for &eb in encoded {
                        seq.push(self.arena.mk_pred_reach(CharReach::from_byte(eb)));
                    }
                    Ok(Some(self.arena.mk_concat(&seq)))
                }
            }
        }
    }

    fn parse_group(&mut self) -> Result<Option<RegId>, EbaError> {
        let open_pos = self.pos;
        self.pos += 1; // consume '('
        if self.peek() == Some(b'?') {
            self.pos += 1; // consume '?'
            match self.peek() {
                None => {
                    return Err(EbaError::Syntax(format!(
                        "unclosed group starting at offset {open_pos}"
                    )));
                }
                Some(b':') => {
                    self.pos += 1;
                    let saved = self.flags;
                    let inner = self.parse_union()?;
                    self.flags = saved;
                    self.expect_close_paren(open_pos)?;
                    return Ok(Some(inner));
                }
                Some(b'=') => {
                    self.pos += 1;
                    let saved = self.flags;
                    let inner = self.parse_union()?;
                    self.flags = saved;
                    self.expect_close_paren(open_pos)?;
                    return Ok(Some(self.arena.mk_look(LookKind::AheadPos, inner)));
                }
                Some(b'!') => {
                    self.pos += 1;
                    let saved = self.flags;
                    let inner = self.parse_union()?;
                    self.flags = saved;
                    self.expect_close_paren(open_pos)?;
                    return Ok(Some(self.arena.mk_look(LookKind::AheadNeg, inner)));
                }
                Some(b'<') => {
                    self.pos += 1;
                    match self.peek() {
                        Some(b'=') => {
                            self.pos += 1;
                            let saved = self.flags;
                            let inner = self.parse_union()?;
                            self.flags = saved;
                            self.expect_close_paren(open_pos)?;
                            return Ok(Some(self.arena.mk_look(LookKind::BehindPos, inner)));
                        }
                        Some(b'!') => {
                            self.pos += 1;
                            let saved = self.flags;
                            let inner = self.parse_union()?;
                            self.flags = saved;
                            self.expect_close_paren(open_pos)?;
                            return Ok(Some(self.arena.mk_look(LookKind::BehindNeg, inner)));
                        }
                        _ => {
                            // Named capture group `(?<name>...)`
                            while let Some(c) = self.peek() {
                                self.pos += 1;
                                if c == b'>' {
                                    let saved = self.flags;
                                    let inner = self.parse_union()?;
                                    self.flags = saved;
                                    self.expect_close_paren(open_pos)?;
                                    return Ok(Some(inner));
                                }
                            }
                            return Err(EbaError::Syntax(format!(
                                "unclosed group name starting at offset {open_pos}"
                            )));
                        }
                    }
                }
                Some(b'P') if self.bytes.get(self.pos + 1) == Some(&b'<') => {
                    self.pos += 2;
                    while let Some(c) = self.peek() {
                        self.pos += 1;
                        if c == b'>' {
                            let saved = self.flags;
                            let inner = self.parse_union()?;
                            self.flags = saved;
                            self.expect_close_paren(open_pos)?;
                            return Ok(Some(inner));
                        }
                    }
                    return Err(EbaError::Syntax(format!(
                        "unclosed named group starting at offset {open_pos}"
                    )));
                }
                _ => {
                    // Inline flags `(?ims-ims:...)` or standalone `(?ims-ims)`.
                    let mut new_flags = self.flags;
                    let mut negated = false;
                    loop {
                        match self.peek() {
                            None => {
                                return Err(EbaError::Syntax(format!(
                                    "unclosed flag group at offset {open_pos}"
                                )));
                            }
                            Some(b'-') => {
                                negated = true;
                                self.pos += 1;
                            }
                            Some(b'^') => {
                                new_flags.caseless = false;
                                new_flags.dotall = false;
                                new_flags.multiline = false;
                                new_flags.crlf = false;
                                negated = false;
                                self.pos += 1;
                            }
                            Some(b'i') => {
                                new_flags.caseless = !negated;
                                self.pos += 1;
                            }
                            Some(b's') => {
                                new_flags.dotall = !negated;
                                self.pos += 1;
                            }
                            Some(b'm') => {
                                new_flags.multiline = !negated;
                                self.pos += 1;
                            }
                            Some(b'R') => {
                                new_flags.crlf = !negated;
                                self.pos += 1;
                            }
                            Some(b'U') => {
                                // Ungreedy toggle does not alter EBA match language.
                                self.pos += 1;
                            }
                            Some(b'u') => {
                                new_flags.utf8 = !negated;
                                self.pos += 1;
                            }
                            Some(b')') => {
                                self.pos += 1;
                                self.flags = new_flags;
                                return Ok(None);
                            }
                            Some(b':') => {
                                self.pos += 1;
                                let saved = self.flags;
                                self.flags = new_flags;
                                let inner = self.parse_union()?;
                                self.flags = saved;
                                self.expect_close_paren(open_pos)?;
                                return Ok(Some(inner));
                            }
                            Some(other) => {
                                return Err(EbaError::Syntax(format!(
                                    "unsupported inline flag '{}' at offset {}",
                                    other as char, self.pos
                                )));
                            }
                        }
                    }
                }
            }
        }

        let saved = self.flags;
        let inner = self.parse_union()?;
        self.flags = saved;
        self.expect_close_paren(open_pos)?;
        Ok(Some(inner))
    }

    fn expect_close_paren(&mut self, open_pos: usize) -> Result<(), EbaError> {
        if self.peek() == Some(b')') {
            self.pos += 1;
            Ok(())
        } else {
            Err(EbaError::Syntax(format!(
                "unclosed '(' from offset {open_pos} at offset {}",
                self.pos
            )))
        }
    }

    fn parse_hex_escape(&mut self) -> Result<u32, EbaError> {
        // `self.pos` is right after `\x`
        if self.peek() == Some(b'{') {
            self.pos += 1;
            let start = self.pos;
            let mut val = 0u32;
            let mut digits = 0usize;
            while let Some(c) = self.peek() {
                if c == b'}' {
                    break;
                }
                let d = match c {
                    b'0'..=b'9' => (c - b'0') as u32,
                    b'a'..=b'f' => (c - b'a' + 10) as u32,
                    b'A'..=b'F' => (c - b'A' + 10) as u32,
                    _ => {
                        return Err(EbaError::Syntax(format!(
                            "invalid hex digit '{}' in \\x{{...}} at offset {}",
                            c as char, self.pos
                        )));
                    }
                };
                digits += 1;
                if digits > 6 {
                    return Err(EbaError::Syntax(format!(
                        "hex escape too long at offset {start}"
                    )));
                }
                val = (val << 4) | d;
                self.pos += 1;
            }
            if digits == 0 || self.peek() != Some(b'}') {
                return Err(EbaError::Syntax(format!(
                    "unclosed or empty \\x{{...}} escape at offset {start}"
                )));
            }
            self.pos += 1;
            Ok(val)
        } else {
            if self.pos + 2 > self.bytes.len() {
                return Err(EbaError::Syntax(format!(
                    "incomplete \\xNN escape at offset {}",
                    self.pos
                )));
            }
            let mut val = 0u32;
            for k in 0..2 {
                let c = self.bytes[self.pos + k];
                let d = match c {
                    b'0'..=b'9' => (c - b'0') as u32,
                    b'a'..=b'f' => (c - b'a' + 10) as u32,
                    b'A'..=b'F' => (c - b'A' + 10) as u32,
                    _ => {
                        return Err(EbaError::Syntax(format!(
                            "invalid hex digit '{}' in \\xNN at offset {}",
                            c as char,
                            self.pos + k
                        )));
                    }
                };
                val = (val << 4) | d;
            }
            self.pos += 2;
            Ok(val)
        }
    }

    fn parse_octal_byte(&mut self, first_digit: u8) -> u8 {
        let mut val = (first_digit - b'0') as u32;
        let mut count = 1usize;
        while count < 3
            && let Some(c @ b'0'..=b'7') = self.peek()
        {
            let cand = val * 8 + (c - b'0') as u32;
            if cand > 0xFF {
                break;
            }
            val = cand;
            self.pos += 1;
            count += 1;
        }
        val as u8
    }

    fn mk_literal_byte_atom(&mut self, byte: u8) -> RegId {
        let reach = if self.flags.caseless {
            CharReach::from_byte_caseless(byte)
        } else {
            CharReach::from_byte(byte)
        };
        self.arena.mk_pred_reach(reach)
    }

    fn parse_escape_outside_class(&mut self) -> Result<RegId, EbaError> {
        let esc_pos = self.pos;
        self.pos += 1; // consume '\'
        let Some(next) = self.peek() else {
            return Err(EbaError::Syntax(format!(
                "trailing '\\' at offset {esc_pos}"
            )));
        };
        self.pos += 1;
        match next {
            b'A' => Ok(self.arena.mk_anchor(AnchorKind::Start)),
            b'z' => Ok(self.arena.mk_anchor(AnchorKind::End)),
            b'Z' => Ok(self.arena.mk_anchor(AnchorKind::EndCRLF)),
            b'b' => Ok(mk_word_boundary(self.arena, false)),
            b'B' => Ok(mk_word_boundary(self.arena, true)),
            b'd' => Ok(self.arena.mk_pred_reach(reach_digit())),
            b'D' => Ok(self.arena.mk_pred_reach(!reach_digit())),
            b'w' => Ok(self.arena.mk_pred_reach(reach_word())),
            b'W' => Ok(self.arena.mk_pred_reach(!reach_word())),
            b's' => Ok(self.arena.mk_pred_reach(reach_space())),
            b'S' => Ok(self.arena.mk_pred_reach(!reach_space())),
            b'h' => Ok(self.arena.mk_pred_reach(reach_horiz_space())),
            b'H' => Ok(self.arena.mk_pred_reach(!reach_horiz_space())),
            b'v' => Ok(self.arena.mk_pred_reach(reach_vert_space())),
            b'V' => Ok(self.arena.mk_pred_reach(!reach_vert_space())),
            b't' => Ok(self.mk_literal_byte_atom(b'\t')),
            b'n' => Ok(self.mk_literal_byte_atom(b'\n')),
            b'r' => Ok(self.mk_literal_byte_atom(b'\r')),
            b'f' => Ok(self.mk_literal_byte_atom(0x0C)),
            b'a' => Ok(self.mk_literal_byte_atom(0x07)),
            b'e' => Ok(self.mk_literal_byte_atom(0x1B)),
            b'0' => {
                let b = self.parse_octal_byte(b'0');
                Ok(self.mk_literal_byte_atom(b))
            }
            b'x' => {
                let val = self.parse_hex_escape()?;
                if val <= 0x7F || (val <= 0xFF && !self.flags.utf8) {
                    Ok(self.mk_literal_byte_atom(val as u8))
                } else if let Some(ch) = char::from_u32(val) {
                    let mut buf = [0u8; 4];
                    let encoded = ch.encode_utf8(&mut buf).as_bytes();
                    let mut seq: SmallVec<[RegId; 4]> = SmallVec::new();
                    for &eb in encoded {
                        seq.push(self.arena.mk_pred_reach(CharReach::from_byte(eb)));
                    }
                    Ok(self.arena.mk_concat(&seq))
                } else {
                    Err(EbaError::Syntax(format!(
                        "invalid Unicode scalar \\x{{{val:x}}} at offset {esc_pos}"
                    )))
                }
            }
            b'Q' => {
                let mut seq: SmallVec<[RegId; 8]> = SmallVec::new();
                while self.pos < self.bytes.len() {
                    if self.bytes[self.pos] == b'\\' && self.bytes.get(self.pos + 1) == Some(&b'E')
                    {
                        self.pos += 2;
                        break;
                    }
                    let b = self.bytes[self.pos];
                    self.pos += 1;
                    seq.push(self.mk_literal_byte_atom(b));
                }
                Ok(self.arena.mk_concat(&seq))
            }
            b'E' => Ok(RegId::EPS),
            b'1'..=b'9' => Err(EbaError::Syntax(format!(
                "backreferences are not regular (\\{}) at offset {esc_pos}",
                next as char
            ))),
            _ if next.is_ascii() => {
                if next.is_ascii_alphabetic() {
                    Err(EbaError::Syntax(format!(
                        "unsupported escape '\\{}' at offset {esc_pos}",
                        next as char
                    )))
                } else {
                    Ok(self.mk_literal_byte_atom(next))
                }
            }
            _ => {
                self.pos -= 1;
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
                let mut buf = [0u8; 4];
                let encoded = ch.encode_utf8(&mut buf).as_bytes();
                let mut seq: SmallVec<[RegId; 4]> = SmallVec::new();
                for &eb in encoded {
                    seq.push(self.arena.mk_pred_reach(CharReach::from_byte(eb)));
                }
                Ok(self.arena.mk_concat(&seq))
            }
        }
    }

    fn parse_class_single_or_set(&mut self) -> Result<ClassItem, EbaError> {
        let b = self.peek().ok_or_else(|| {
            EbaError::Syntax(format!("unclosed character class at offset {}", self.pos))
        })?;
        if b == b'\\' {
            let esc_pos = self.pos;
            self.pos += 1;
            let next = self.peek().ok_or_else(|| {
                EbaError::Syntax(format!("trailing '\\' in class at offset {esc_pos}"))
            })?;
            self.pos += 1;
            match next {
                b'd' => Ok(ClassItem::Set(reach_digit())),
                b'D' => Ok(ClassItem::Set(!reach_digit())),
                b'w' => Ok(ClassItem::Set(reach_word())),
                b'W' => Ok(ClassItem::Set(!reach_word())),
                b's' => Ok(ClassItem::Set(reach_space())),
                b'S' => Ok(ClassItem::Set(!reach_space())),
                b'h' => Ok(ClassItem::Set(reach_horiz_space())),
                b'H' => Ok(ClassItem::Set(!reach_horiz_space())),
                b'v' => Ok(ClassItem::Set(reach_vert_space())),
                b'V' => Ok(ClassItem::Set(!reach_vert_space())),
                b't' => Ok(ClassItem::Byte(b'\t')),
                b'n' => Ok(ClassItem::Byte(b'\n')),
                b'r' => Ok(ClassItem::Byte(b'\r')),
                b'f' => Ok(ClassItem::Byte(0x0C)),
                b'a' => Ok(ClassItem::Byte(0x07)),
                b'b' => Ok(ClassItem::Byte(0x08)),
                b'e' => Ok(ClassItem::Byte(0x1B)),
                b'0'..=b'7' => Ok(ClassItem::Byte(self.parse_octal_byte(next))),
                b'x' => {
                    let val = self.parse_hex_escape()?;
                    if val > 0xFF {
                        return Err(EbaError::Syntax(format!(
                            "byte class \\x{{{val:x}}} exceeds 0xFF at offset {esc_pos}"
                        )));
                    }
                    Ok(ClassItem::Byte(val as u8))
                }
                _ if next.is_ascii() => {
                    if next.is_ascii_alphabetic() {
                        Err(EbaError::Syntax(format!(
                            "unsupported class escape '\\{}' at offset {esc_pos}",
                            next as char
                        )))
                    } else {
                        Ok(ClassItem::Byte(next))
                    }
                }
                _ => Err(EbaError::Syntax(format!(
                    "non-byte escape in character class at offset {esc_pos}"
                ))),
            }
        } else if b == b'[' && self.bytes.get(self.pos + 1) == Some(&b':') {
            let start = self.pos;
            self.pos += 2;
            let name_start = self.pos;
            while self.pos + 1 < self.bytes.len() {
                if self.bytes[self.pos] == b':' && self.bytes[self.pos + 1] == b']' {
                    let name = &self.src[name_start..self.pos];
                    self.pos += 2;
                    let r = posix_class_reach(name).ok_or_else(|| {
                        EbaError::Syntax(format!(
                            "unknown POSIX class '[:{name}:]' at offset {start}"
                        ))
                    })?;
                    return Ok(ClassItem::Set(r));
                }
                self.pos += 1;
            }
            Err(EbaError::Syntax(format!(
                "unclosed POSIX character class at offset {start}"
            )))
        } else {
            self.pos += 1;
            Ok(ClassItem::Byte(b))
        }
    }

    fn parse_char_class(&mut self) -> Result<RegId, EbaError> {
        let open_pos = self.pos;
        self.pos += 1; // consume '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };

        let mut reach = CharReach::empty();
        let mut first = true;
        loop {
            let Some(b) = self.peek() else {
                return Err(EbaError::Syntax(format!(
                    "unclosed '[' starting at offset {open_pos}"
                )));
            };
            if b == b']' && !first {
                self.pos += 1;
                break;
            }
            first = false;

            let item = self.parse_class_single_or_set()?;
            match item {
                ClassItem::Set(s) => reach |= s,
                ClassItem::Byte(lo) => {
                    if self.peek() == Some(b'-')
                        && let Some(after_dash) = self.bytes.get(self.pos + 1).copied()
                        && after_dash != b']'
                    {
                        self.pos += 1; // consume '-'
                        match self.parse_class_single_or_set()? {
                            ClassItem::Byte(hi) => {
                                if lo > hi {
                                    return Err(EbaError::Syntax(format!(
                                        "invalid character class range {:02x}-{:02x} at offset {}",
                                        lo, hi, self.pos
                                    )));
                                }
                                reach |= CharReach::from_range(lo, hi);
                            }
                            ClassItem::Set(_) => {
                                return Err(EbaError::Syntax(format!(
                                    "character class shorthand cannot end a range at offset {}",
                                    self.pos
                                )));
                            }
                        }
                    } else {
                        reach.set(lo);
                    }
                }
            }
        }

        if self.flags.caseless {
            reach.make_caseless();
        }
        if negated {
            reach = !reach;
        }
        Ok(self.arena.mk_pred_reach(reach))
    }
}

enum ClassItem {
    Byte(u8),
    Set(CharReach),
}

/// Parses an extended regex (supporting `|`, `&`, prefix `~`, `{m,n}`, inline flags,
/// character classes, anchors, and lookarounds) into `RegArena`.
pub fn parse_extended_regex(
    arena: &mut RegArena,
    expr: &str,
    flags: PatternFlags,
) -> Result<RegId, EbaError> {
    let mut parser = ExtParser::new(arena, expr, flags, true);
    parser.parse_root()
}

/// Parses a PCRE-compatible regex (including `(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)`)
/// while treating unescaped `&` and `~` as literal characters rather than boolean operators.
pub fn parse_pcre_lookaround_regex(
    arena: &mut RegArena,
    expr: &str,
    flags: PatternFlags,
) -> Result<RegId, EbaError> {
    let mut parser = ExtParser::new(arena, expr, flags, false);
    parser.parse_root()
}

/// Lowers a standard `regex_syntax::hir::Hir` AST into `RegArena`.
pub fn lower_hir(arena: &mut RegArena, hir: &Hir) -> Result<RegId, EbaError> {
    if arena.len() > arena.node_limit() {
        return Err(EbaError::ArenaBudgetExceeded {
            limit: arena.node_limit(),
        });
    }
    match hir.kind() {
        HirKind::Empty => Ok(arena.mk_eps()),
        HirKind::Literal(lit) => {
            if lit.0.is_empty() {
                return Ok(arena.mk_eps());
            }
            let mut seq: SmallVec<[RegId; 8]> = SmallVec::with_capacity(lit.0.len());
            for &b in &lit.0 {
                seq.push(arena.mk_pred_reach(CharReach::from_byte(b)));
            }
            Ok(arena.mk_concat(&seq))
        }
        HirKind::Class(cls) => match cls {
            Class::Bytes(bcls) => {
                let mut reach = CharReach::empty();
                for r in bcls.ranges() {
                    reach |= CharReach::from_range(r.start(), r.end());
                }
                Ok(arena.mk_pred_reach(reach))
            }
            Class::Unicode(ucls) => {
                if ucls.ranges().iter().all(|r| r.end() <= '\x7F') {
                    let mut reach = CharReach::empty();
                    for r in ucls.ranges() {
                        reach |= CharReach::from_range(r.start() as u8, r.end() as u8);
                    }
                    return Ok(arena.mk_pred_reach(reach));
                }
                let mut alts: Vec<RegId> = Vec::new();
                for r in ucls.ranges() {
                    for seq in Utf8Sequences::new(r.start(), r.end()) {
                        let mut bytes_cat: SmallVec<[RegId; 4]> = SmallVec::new();
                        for br in seq.as_slice() {
                            bytes_cat
                                .push(arena.mk_pred_reach(CharReach::from_range(br.start, br.end)));
                        }
                        alts.push(arena.mk_concat(&bytes_cat));
                    }
                }
                Ok(arena.mk_union(&alts))
            }
        },
        HirKind::Look(look) => match look {
            Look::Start => Ok(arena.mk_anchor(AnchorKind::Start)),
            Look::End => Ok(arena.mk_anchor(AnchorKind::End)),
            Look::StartLF | Look::StartCRLF => Ok(arena.mk_anchor(AnchorKind::StartLF)),
            Look::EndLF => Ok(arena.mk_anchor(AnchorKind::EndLF)),
            Look::EndCRLF => Ok(arena.mk_anchor(AnchorKind::EndCRLF)),
            Look::WordAscii | Look::WordUnicode => Ok(mk_word_boundary(arena, false)),
            Look::WordAsciiNegate | Look::WordUnicodeNegate => Ok(mk_word_boundary(arena, true)),
            Look::WordStartAscii | Look::WordStartUnicode => {
                let w = arena.mk_pred_reach(reach_word());
                let lb = arena.mk_look(LookKind::BehindNeg, w);
                let la = arena.mk_look(LookKind::AheadPos, w);
                Ok(arena.mk_concat2(lb, la))
            }
            Look::WordEndAscii | Look::WordEndUnicode => {
                let w = arena.mk_pred_reach(reach_word());
                let lb = arena.mk_look(LookKind::BehindPos, w);
                let la = arena.mk_look(LookKind::AheadNeg, w);
                Ok(arena.mk_concat2(lb, la))
            }
            Look::WordStartHalfAscii | Look::WordStartHalfUnicode => {
                let w = arena.mk_pred_reach(reach_word());
                Ok(arena.mk_look(LookKind::BehindNeg, w))
            }
            Look::WordEndHalfAscii | Look::WordEndHalfUnicode => {
                let w = arena.mk_pred_reach(reach_word());
                Ok(arena.mk_look(LookKind::AheadNeg, w))
            }
        },
        HirKind::Repetition(Repetition { min, max, sub, .. }) => {
            let body = lower_hir(arena, sub)?;
            Ok(arena.mk_loop(body, *min, *max))
        }
        HirKind::Capture(cap) => lower_hir(arena, &cap.sub),
        HirKind::Concat(subs) => {
            let mut items: SmallVec<[RegId; 8]> = SmallVec::with_capacity(subs.len());
            for s in subs {
                items.push(lower_hir(arena, s)?);
            }
            Ok(arena.mk_concat(&items))
        }
        HirKind::Alternation(subs) => {
            let mut items: Vec<RegId> = Vec::with_capacity(subs.len());
            for s in subs {
                items.push(lower_hir(arena, s)?);
            }
            Ok(arena.mk_union(&items))
        }
    }
}

// ============================================================================
// Section 4: Lookaround Normal Form (`LNF`) & Deterministic `RawDfa` Compiler
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedLookSpec {
    pub reaches: SmallVec<[CharReach; 8]>,
    pub negated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookSpec {
    pub body: RegId,
    pub negated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LnfDecomposition {
    pub prefix_lookbehind: Option<FixedLookSpec>,
    pub core: RegId,
    pub suffix_lookahead: Option<FixedLookSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneralLnfBranch {
    pub prefix_lookbehind: Option<LookSpec>,
    pub core: RegId,
    pub suffix_lookahead: Option<LookSpec>,
}

fn try_extract_fixed_reaches(
    arena: &RegArena,
    r: RegId,
    out: &mut SmallVec<[CharReach; 8]>,
) -> bool {
    match arena.node(r) {
        RegNode::Pred(pid) => {
            if out.len() >= MAX_FIXED_LOOK_STEPS {
                return false;
            }
            out.push(arena.pred_reach(*pid));
            true
        }
        RegNode::Loop {
            body,
            min,
            max: Some(mx),
        } if min == mx && *min >= 1 && (*min as usize) <= MAX_FIXED_LOOK_STEPS => {
            let mut sub: SmallVec<[CharReach; 8]> = SmallVec::new();
            if !try_extract_fixed_reaches(arena, *body, &mut sub) {
                return false;
            }
            if out.len() + sub.len() * (*min as usize) > MAX_FIXED_LOOK_STEPS {
                return false;
            }
            for _ in 0..*min {
                out.extend_from_slice(&sub);
            }
            true
        }
        RegNode::Concat(kids) => {
            for &k in kids {
                if !try_extract_fixed_reaches(arena, k, out) {
                    return false;
                }
            }
            !out.is_empty()
        }
        _ => false,
    }
}

fn classify_prefix_lookbehind_mut(arena: &mut RegArena, r: RegId) -> Option<LookSpec> {
    match *arena.node(r) {
        RegNode::Look {
            kind: LookKind::BehindPos,
            body,
        } => {
            return Some(LookSpec {
                body,
                negated: false,
            });
        }
        RegNode::Look {
            kind: LookKind::BehindNeg,
            body,
        } => {
            return Some(LookSpec {
                body,
                negated: true,
            });
        }
        _ => {}
    }
    if let RegNode::Union(kids) = arena.node(r).clone()
        && kids.len() == 2
    {
        for (u, v) in [(kids[0], kids[1]), (kids[1], kids[0])] {
            if matches!(arena.node(u), RegNode::Anchor(AnchorKind::Start))
                && let RegNode::Look {
                    kind: LookKind::BehindPos,
                    body,
                } = *arena.node(v)
                && let RegNode::Pred(not_pid) = *arena.node(body)
            {
                let orig_pid = arena.pred_not(not_pid);
                let orig_pred = arena.mk_pred(orig_pid);
                return Some(LookSpec {
                    body: orig_pred,
                    negated: true,
                });
            }
        }
    }
    None
}

fn classify_suffix_lookahead_mut(arena: &mut RegArena, r: RegId) -> Option<LookSpec> {
    match *arena.node(r) {
        RegNode::Look {
            kind: LookKind::AheadPos,
            body,
        } => {
            return Some(LookSpec {
                body,
                negated: false,
            });
        }
        RegNode::Look {
            kind: LookKind::AheadNeg,
            body,
        } => {
            return Some(LookSpec {
                body,
                negated: true,
            });
        }
        _ => {}
    }
    if let RegNode::Union(kids) = arena.node(r).clone()
        && kids.len() == 2
    {
        for (u, v) in [(kids[0], kids[1]), (kids[1], kids[0])] {
            if matches!(arena.node(u), RegNode::Anchor(AnchorKind::End))
                && let RegNode::Look {
                    kind: LookKind::AheadPos,
                    body,
                } = *arena.node(v)
                && let RegNode::Pred(not_pid) = *arena.node(body)
            {
                let orig_pid = arena.pred_not(not_pid);
                let orig_pred = arena.mk_pred(orig_pid);
                return Some(LookSpec {
                    body: orig_pred,
                    negated: true,
                });
            }
        }
    }
    None
}

fn to_fixed_look_spec(arena: &RegArena, spec: LookSpec) -> Option<FixedLookSpec> {
    let mut reaches = SmallVec::new();
    if !try_extract_fixed_reaches(arena, spec.body, &mut reaches) {
        return None;
    }
    Some(FixedLookSpec {
        reaches,
        negated: spec.negated,
    })
}

/// Extracts outer fixed-length `(?<=L1) · core · (?=L3)` Lookaround Normal Form (`LNF`)
/// when `core` contains no remaining lookarounds and each lookaround is `<= 16` byte steps.
pub fn extract_lnf(arena: &mut RegArena, r: RegId) -> Option<LnfDecomposition> {
    let branch = extract_single_lnf_branch(arena, r)?;
    let prefix_lookbehind = match branch.prefix_lookbehind {
        Some(lb) => Some(to_fixed_look_spec(arena, lb)?),
        None => None,
    };
    let suffix_lookahead = match branch.suffix_lookahead {
        Some(la) => Some(to_fixed_look_spec(arena, la)?),
        None => None,
    };
    Some(LnfDecomposition {
        prefix_lookbehind,
        core: branch.core,
        suffix_lookahead,
    })
}

fn extract_single_lnf_branch(arena: &mut RegArena, r: RegId) -> Option<GeneralLnfBranch> {
    if (arena.meta(r).flags & META_HAS_LOOKAROUND) == 0 {
        return Some(GeneralLnfBranch {
            prefix_lookbehind: None,
            core: r,
            suffix_lookahead: None,
        });
    }
    if let Some(lb) = classify_prefix_lookbehind_mut(arena, r)
        && (arena.meta(lb.body).flags & META_HAS_LOOKAROUND) == 0
    {
        return Some(GeneralLnfBranch {
            prefix_lookbehind: Some(lb),
            core: RegId::EPS,
            suffix_lookahead: None,
        });
    }
    if let Some(la) = classify_suffix_lookahead_mut(arena, r)
        && (arena.meta(la.body).flags & META_HAS_LOOKAROUND) == 0
    {
        return Some(GeneralLnfBranch {
            prefix_lookbehind: None,
            core: RegId::EPS,
            suffix_lookahead: Some(la),
        });
    }
    let RegNode::Concat(kids) = arena.node(r).clone() else {
        return None;
    };
    let mut start = 0usize;
    let mut end = kids.len();
    let mut prefix_lb: Option<LookSpec> = None;
    let mut suffix_la: Option<LookSpec> = None;

    if start < end
        && let Some(lb) = classify_prefix_lookbehind_mut(arena, kids[start])
        && (arena.meta(lb.body).flags & META_HAS_LOOKAROUND) == 0
    {
        prefix_lb = Some(lb);
        start += 1;
    }
    if start < end
        && let Some(la) = classify_suffix_lookahead_mut(arena, kids[end - 1])
        && (arena.meta(la.body).flags & META_HAS_LOOKAROUND) == 0
    {
        suffix_la = Some(la);
        end -= 1;
    }

    let core = arena.mk_concat(&kids[start..end]);
    if (arena.meta(core).flags & META_HAS_LOOKAROUND) != 0 {
        return None;
    }
    Some(GeneralLnfBranch {
        prefix_lookbehind: prefix_lb,
        core,
        suffix_lookahead: suffix_la,
    })
}

/// Extracts a disjunction of general `(?<=L1) · core · (?=L3)` LNF branches (`ERE#` Theorem 2).
pub fn extract_lnf_branches(arena: &mut RegArena, r: RegId) -> Option<Vec<GeneralLnfBranch>> {
    if let RegNode::Union(kids) = arena.node(r).clone()
        && classify_prefix_lookbehind_mut(arena, r).is_none()
        && classify_suffix_lookahead_mut(arena, r).is_none()
    {
        let mut out = Vec::with_capacity(kids.len());
        for k in kids {
            out.extend(extract_lnf_branches(arena, k)?);
        }
        return Some(out);
    }
    Some(vec![extract_single_lnf_branch(arena, r)?])
}

/// Lowers `(?<=L1) · core · (?=L3)` (and negative variants via `NLB-ELIM` / `NLA-ELIM`)
/// into an exact lookaround-free EBA expression for block-bounded boolean match existence
/// (`SINGLEMATCH` / `QUIET`), per `ERE#` Theorem 1 & Fig. 3.
pub fn lower_block_boolean_lookaround(arena: &mut RegArena, r: RegId) -> Option<RegId> {
    if (arena.meta(r).flags & META_HAS_LOOKAROUND) == 0 {
        return Some(r);
    }
    let branches = extract_lnf_branches(arena, r)?;
    let mut lowered_arms: Vec<RegId> = Vec::with_capacity(branches.len());
    for br in branches {
        let mut seq: SmallVec<[RegId; 6]> = SmallVec::new();
        if let Some(lb) = br.prefix_lookbehind {
            if lb.negated {
                // `(?<!X) · core` matches in `w` iff `\A · ~(TopStar · X) · core` matches in `w`.
                let anch_start = arena.mk_anchor(AnchorKind::Start);
                let ts_x = arena.mk_concat2(RegId::TOP_STAR, lb.body);
                let neg_prefix = arena.mk_compl(ts_x);
                seq.push(anch_start);
                seq.push(neg_prefix);
            } else {
                seq.push(lb.body);
            }
        }
        seq.push(br.core);
        if let Some(la) = br.suffix_lookahead {
            if la.negated {
                // `core · (?!Z)` matches in `w` iff `core · ~(Z · TopStar) · \z` matches in `w`.
                let z_ts = arena.mk_concat2(la.body, RegId::TOP_STAR);
                let neg_suffix = arena.mk_compl(z_ts);
                let anch_end = arena.mk_anchor(AnchorKind::End);
                seq.push(neg_suffix);
                seq.push(anch_end);
            } else {
                seq.push(la.body);
            }
        }
        lowered_arms.push(arena.mk_concat(&seq));
    }
    let combined = arena.mk_union(&lowered_arms);
    ((arena.meta(combined).flags & META_HAS_LOOKAROUND) == 0).then_some(combined)
}

/// Zero-allocation stack-resident minterm partition refinement for `ByteClassMap`.
pub fn build_minterm_byte_classes(reaches: &[CharReach]) -> ByteClassMap {
    let mut parts = [CharReach::empty(); 256];
    parts[0] = CharReach::all();
    let mut num_parts = 1usize;

    for r in reaches {
        if r.is_empty() || r.is_all() {
            continue;
        }
        let cur_n = num_parts;
        for i in 0..cur_n {
            let p = parts[i];
            let inter = p & *r;
            if !inter.is_empty() && inter != p {
                parts[i] = p - inter;
                parts[num_parts] = inter;
                num_parts += 1;
            }
        }
    }

    let mut raw_part = [0u16; 256];
    for (pid, part) in parts.iter().enumerate().take(num_parts) {
        for b in part.iter() {
            raw_part[b as usize] = pid as u16;
        }
    }

    // Assign class IDs in ascending byte order `0..=255` for canonical determinism.
    let mut remap = [u16::MAX; 256];
    let mut classes = [0u8; 256];
    let mut next_cls = 0u16;
    for b in 0..256 {
        let p = raw_part[b] as usize;
        let cid = if remap[p] != u16::MAX {
            remap[p]
        } else {
            let c = next_cls;
            next_cls += 1;
            remap[p] = c;
            c
        };
        classes[b] = cid as u8;
    }

    let alphabet_len = next_cls.max(1);
    let stride = (alphabet_len as usize).next_power_of_two();
    let stride_shift = stride.trailing_zeros() as u8;
    ByteClassMap {
        classes,
        alphabet_len,
        stride_shift,
        pad: 0,
    }
}

fn collect_ast_reaches(
    arena: &RegArena,
    root: RegId,
    out: &mut Vec<CharReach>,
    seen_preds: &mut FxHashSet<PredId>,
) {
    let mut visited: FxHashSet<RegId> = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        match arena.node(cur) {
            RegNode::Bot | RegNode::TopStar | RegNode::Eps | RegNode::Anchor(_) => {}
            RegNode::Pred(pid) => {
                if seen_preds.insert(*pid) {
                    out.push(arena.pred_reach(*pid));
                }
            }
            RegNode::Compl(inner)
            | RegNode::Loop { body: inner, .. }
            | RegNode::Look { body: inner, .. } => {
                stack.push(*inner);
            }
            RegNode::Concat(kids) | RegNode::Union(kids) | RegNode::Inter(kids) => {
                for &k in kids {
                    stack.push(k);
                }
            }
        }
    }
}

fn expand_zero_width_dnf(
    arena: &RegArena,
    r: RegId,
    limit: usize,
) -> Option<Vec<SmallVec<[RegId; 4]>>> {
    if arena.meta(r).max_len != Some(0) {
        return None;
    }
    match arena.node(r) {
        RegNode::Eps => Some(vec![SmallVec::new()]),
        RegNode::Bot => Some(Vec::new()),
        RegNode::Union(ukids) => {
            let mut out = Vec::new();
            for &uk in ukids {
                let sub = expand_zero_width_dnf(arena, uk, limit)?;
                if out.len() + sub.len() > limit {
                    return None;
                }
                out.extend(sub);
            }
            Some(out)
        }
        RegNode::Concat(ckids) => {
            let mut acc: Vec<SmallVec<[RegId; 4]>> = vec![SmallVec::new()];
            for &ck in ckids {
                let sub = expand_zero_width_dnf(arena, ck, limit)?;
                if acc.len().saturating_mul(sub.len()) > limit {
                    return None;
                }
                let mut next = Vec::with_capacity(acc.len() * sub.len());
                for prefix in &acc {
                    for suffix in &sub {
                        let mut seq = prefix.clone();
                        seq.extend_from_slice(suffix);
                        next.push(seq);
                    }
                }
                acc = next;
            }
            Some(acc)
        }
        _ => Some(vec![smallvec![r]]),
    }
}

/// Rewrites leading lookbehinds and boundary assertions (`\b`, `\B`, `(?<=L1)`, `(?<!L1)`)
/// into exact match-end-preserving streaming EBA expressions before `RawDfa` determinization.
fn preprocess_for_streaming_dfa(arena: &mut RegArena, r: RegId) -> RegId {
    if (arena.meta(r).flags & META_HAS_LOOKAROUND) == 0 {
        return r;
    }
    match arena.node(r).clone() {
        RegNode::Union(kids) => {
            let mut mapped: Vec<RegId> = Vec::with_capacity(kids.len());
            for k in kids {
                mapped.push(preprocess_for_streaming_dfa(arena, k));
            }
            arena.mk_union(&mapped)
        }
        RegNode::Concat(kids) => {
            // Recursively distribute small zero-width assertion subtrees (`\b`, `\B`, `(?!ψ)`, `(?<!ψ)`).
            let mut branches: Vec<SmallVec<[RegId; 8]>> = vec![SmallVec::new()];
            for k in kids {
                if (arena.meta(k).flags & META_HAS_LOOKAROUND) != 0
                    && let Some(zw_dnf) = expand_zero_width_dnf(arena, k, 16)
                    && branches.len().saturating_mul(zw_dnf.len().max(1)) <= 32
                {
                    let mut next_branches = Vec::with_capacity(branches.len() * zw_dnf.len());
                    for seq in &branches {
                        for zw_seq in &zw_dnf {
                            let mut ext = seq.clone();
                            ext.extend_from_slice(zw_seq);
                            next_branches.push(ext);
                        }
                    }
                    branches = next_branches;
                } else {
                    for seq in &mut branches {
                        seq.push(k);
                    }
                }
            }

            let mut out_arms: Vec<RegId> = Vec::with_capacity(branches.len());
            for seq in branches {
                let simplified = arena.mk_concat(&seq);
                if simplified == RegId::BOT {
                    continue;
                }
                let lowered = lower_leading_lookbehind_concat(arena, simplified);
                out_arms.push(lowered);
            }
            arena.mk_union(&out_arms)
        }
        _ => lower_leading_lookbehind_concat(arena, r),
    }
}

fn lower_leading_lookbehind_concat(arena: &mut RegArena, r: RegId) -> RegId {
    match arena.node(r).clone() {
        RegNode::Look {
            kind: LookKind::BehindPos,
            body,
        } => arena.mk_concat2(RegId::TOP_STAR, body),
        RegNode::Look {
            kind: LookKind::BehindNeg,
            body,
        } => {
            let start = arena.mk_anchor(AnchorKind::Start);
            let ts_b = arena.mk_concat2(RegId::TOP_STAR, body);
            let neg = arena.mk_compl(ts_b);
            arena.mk_concat2(start, neg)
        }
        RegNode::Concat(kids) if !kids.is_empty() => {
            // Also absorb internal single-byte lookaheads/lookbehinds into `min_len >= 1` neighbors.
            let mut work: SmallVec<[RegId; 8]> = kids.into_iter().collect();
            let mut idx = 0usize;
            while idx + 1 < work.len() {
                if let RegNode::Look {
                    kind: LookKind::AheadPos,
                    body,
                } = *arena.node(work[idx])
                    && matches!(arena.node(body), RegNode::Pred(_))
                    && arena.meta(work[idx + 1]).min_len >= 1
                    && (arena.meta(work[idx + 1]).flags & META_HAS_LOOKAROUND) == 0
                {
                    let guard = arena.mk_concat2(body, RegId::TOP_STAR);
                    let merged = arena.mk_inter2(guard, work[idx + 1]);
                    work[idx] = merged;
                    work.remove(idx + 1);
                    continue;
                }
                if let RegNode::Look {
                    kind: LookKind::BehindPos,
                    body,
                } = *arena.node(work[idx + 1])
                    && matches!(arena.node(body), RegNode::Pred(_))
                    && arena.meta(work[idx]).min_len >= 1
                    && (arena.meta(work[idx]).flags & META_HAS_LOOKAROUND) == 0
                {
                    let guard = arena.mk_concat2(RegId::TOP_STAR, body);
                    let merged = arena.mk_inter2(work[idx], guard);
                    work[idx] = merged;
                    work.remove(idx + 1);
                    continue;
                }
                idx += 1;
            }
            if work.is_empty() {
                return RegId::EPS;
            }
            match *arena.node(work[0]) {
                RegNode::Look {
                    kind: LookKind::BehindPos,
                    body,
                } => {
                    let mut out: SmallVec<[RegId; 8]> = SmallVec::with_capacity(work.len() + 1);
                    out.push(RegId::TOP_STAR);
                    out.push(body);
                    out.extend_from_slice(&work[1..]);
                    arena.mk_concat(&out)
                }
                RegNode::Look {
                    kind: LookKind::BehindNeg,
                    body,
                } => {
                    let start = arena.mk_anchor(AnchorKind::Start);
                    let ts_b = arena.mk_concat2(RegId::TOP_STAR, body);
                    let neg = arena.mk_compl(ts_b);
                    let mut out: SmallVec<[RegId; 8]> = SmallVec::with_capacity(work.len() + 1);
                    out.push(start);
                    out.push(neg);
                    out.extend_from_slice(&work[1..]);
                    arena.mk_concat(&out)
                }
                _ => arena.mk_concat(&work),
            }
        }
        _ => r,
    }
}

fn has_unsupported_dfa_lookaround(arena: &RegArena, root: RegId) -> bool {
    if (arena.meta(root).flags & META_HAS_LOOKAROUND) == 0 {
        return false;
    }
    // Trailing single-byte `(?=ψ)` at the end of top-level union/concat branches is supported natively!
    match arena.node(root) {
        RegNode::Look {
            kind: LookKind::AheadPos,
            body,
        } => !matches!(arena.node(*body), RegNode::Pred(_)),
        RegNode::Look { .. } => true,
        RegNode::Union(kids) => kids
            .iter()
            .any(|&k| has_unsupported_dfa_lookaround(arena, k)),
        RegNode::Concat(kids) => {
            if kids.is_empty() {
                return false;
            }
            let prefix_bad = kids[..kids.len() - 1]
                .iter()
                .any(|&k| (arena.meta(k).flags & META_HAS_LOOKAROUND) != 0);
            if prefix_bad {
                return true;
            }
            has_unsupported_dfa_lookaround(arena, kids[kids.len() - 1])
        }
        _ => true,
    }
}

/// Evaluates whether `r` matches `\varepsilon` immediately before byte `b` (`at_end = false`).
fn eval_null_before_byte(
    arena: &RegArena,
    r: RegId,
    at_start: bool,
    after_lf: bool,
    b: u8,
) -> bool {
    let m = arena.meta(r);
    if (m.flags & META_HAS_LOOKAROUND) == 0 {
        return arena.is_nullable_at(r, at_start, false, after_lf, b == b'\n');
    }
    match arena.node(r) {
        RegNode::Bot | RegNode::Pred(_) => false,
        RegNode::TopStar | RegNode::Eps => true,
        RegNode::Anchor(AnchorKind::Start) => at_start,
        RegNode::Anchor(AnchorKind::End | AnchorKind::EndCRLF) => false,
        RegNode::Anchor(AnchorKind::StartLF) => at_start || after_lf,
        RegNode::Anchor(AnchorKind::EndLF) => b == b'\n',
        RegNode::Look {
            kind: LookKind::AheadPos,
            body,
        } => match arena.node(*body) {
            RegNode::Pred(pid) => arena.pred_reach(*pid).contains(b),
            _ => false,
        },
        RegNode::Look { .. } => false,
        RegNode::Compl(inner) => !eval_null_before_byte(arena, *inner, at_start, after_lf, b),
        RegNode::Loop { body, min, .. } => {
            *min == 0 || eval_null_before_byte(arena, *body, at_start, after_lf, b)
        }
        RegNode::Concat(kids) | RegNode::Inter(kids) => kids
            .iter()
            .all(|&k| eval_null_before_byte(arena, k, at_start, after_lf, b)),
        RegNode::Union(kids) => kids
            .iter()
            .any(|&k| eval_null_before_byte(arena, k, at_start, after_lf, b)),
    }
}

/// Evaluates whether `r` matches `\varepsilon` on entry to a state before peeking the next byte.
fn eval_null_on_entry(arena: &RegArena, r: RegId, at_start: bool, after_lf: bool) -> bool {
    let m = arena.meta(r);
    if (m.flags & META_HAS_LOOKAROUND) == 0 {
        return arena.is_nullable_at(r, at_start, false, after_lf, false);
    }
    match arena.node(r) {
        RegNode::Bot | RegNode::Pred(_) | RegNode::Look { .. } => false,
        RegNode::TopStar | RegNode::Eps => true,
        RegNode::Anchor(AnchorKind::Start) => at_start,
        RegNode::Anchor(AnchorKind::End | AnchorKind::EndLF | AnchorKind::EndCRLF) => false,
        RegNode::Anchor(AnchorKind::StartLF) => at_start || after_lf,
        RegNode::Compl(inner) => !eval_null_on_entry(arena, *inner, at_start, after_lf),
        RegNode::Loop { body, min, .. } => {
            *min == 0 || eval_null_on_entry(arena, *body, at_start, after_lf)
        }
        RegNode::Concat(kids) | RegNode::Inter(kids) => kids
            .iter()
            .all(|&k| eval_null_on_entry(arena, k, at_start, after_lf)),
        RegNode::Union(kids) => kids
            .iter()
            .any(|&k| eval_null_on_entry(arena, k, at_start, after_lf)),
    }
}

/// Evaluates whether `r` matches `\varepsilon` at EOD (`at_end = true`).
fn eval_null_at_eod(arena: &RegArena, r: RegId, at_start: bool, after_lf: bool) -> bool {
    let m = arena.meta(r);
    if (m.flags & META_HAS_LOOKAROUND) == 0 {
        return arena.is_nullable_at(r, at_start, true, after_lf, false);
    }
    match arena.node(r) {
        RegNode::Bot | RegNode::Pred(_) | RegNode::Look { .. } => false,
        RegNode::TopStar | RegNode::Eps => true,
        RegNode::Anchor(AnchorKind::Start) => at_start,
        RegNode::Anchor(AnchorKind::End | AnchorKind::EndLF | AnchorKind::EndCRLF) => true,
        RegNode::Anchor(AnchorKind::StartLF) => at_start || after_lf,
        RegNode::Compl(inner) => !eval_null_at_eod(arena, *inner, at_start, after_lf),
        RegNode::Loop { body, min, .. } => {
            *min == 0 || eval_null_at_eod(arena, *body, at_start, after_lf)
        }
        RegNode::Concat(kids) | RegNode::Inter(kids) => kids
            .iter()
            .all(|&k| eval_null_at_eod(arena, k, at_start, after_lf)),
        RegNode::Union(kids) => kids
            .iter()
            .any(|&k| eval_null_at_eod(arena, k, at_start, after_lf)),
    }
}

/// Evaluates whether `r` matches `\varepsilon` right before a trailing `\n\z` (`AnchorKind::EndCRLF`).
fn eval_null_before_final_lf(arena: &RegArena, r: RegId, at_start: bool, after_lf: bool) -> bool {
    let m = arena.meta(r);
    if (m.flags & META_HAS_END_CRLF) == 0 {
        return false;
    }
    match arena.node(r) {
        RegNode::Bot | RegNode::Pred(_) => false,
        RegNode::TopStar | RegNode::Eps => true,
        RegNode::Anchor(AnchorKind::Start) => at_start,
        RegNode::Anchor(AnchorKind::End) => false,
        RegNode::Anchor(AnchorKind::StartLF) => at_start || after_lf,
        RegNode::Anchor(AnchorKind::EndLF | AnchorKind::EndCRLF) => true,
        RegNode::Look {
            kind: LookKind::AheadPos,
            body,
        } => match arena.node(*body) {
            RegNode::Pred(pid) => arena.pred_reach(*pid).contains(b'\n'),
            _ => false,
        },
        RegNode::Look { .. } => false,
        RegNode::Compl(inner) => !eval_null_before_final_lf(arena, *inner, at_start, after_lf),
        RegNode::Loop { body, min, .. } => {
            *min == 0 || eval_null_before_final_lf(arena, *body, at_start, after_lf)
        }
        RegNode::Concat(kids) | RegNode::Inter(kids) => kids
            .iter()
            .all(|&k| eval_null_before_final_lf(arena, k, at_start, after_lf)),
        RegNode::Union(kids) => kids
            .iter()
            .any(|&k| eval_null_before_final_lf(arena, k, at_start, after_lf)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DfaStateKey {
    reg: RegId,
    at_start: bool,
    after_lf: bool,
    extra_accept_minus_one: bool,
    extra_eod_minus_one: bool,
}

/// Compiles an extended Boolean regex (including arbitrary `&`, `~`, `{m,n}`, anchors, and
/// leading lookbehinds / word boundaries) directly into a deterministic `RawDfa`.
#[allow(dead_code)]
pub(crate) fn compile_eba_raw_dfa(
    arena: &mut RegArena,
    pattern_root: RegId,
    report_id: u32,
    single_match: bool,
    state_limit: usize,
) -> Result<RawDfa, EbaError> {
    let rep = ReportId(report_id);
    compile_eba_raw_dfa_with_reports(arena, pattern_root, rep, rep, single_match, state_limit)
}

#[allow(dead_code)]
pub(crate) fn compile_eba_raw_dfa_with_reports(
    arena: &mut RegArena,
    pattern_root: RegId,
    base_report: ReportId,
    minus_one_report: ReportId,
    single_match: bool,
    state_limit: usize,
) -> Result<RawDfa, EbaError> {
    let cap = state_limit.min(65534);
    if cap == 0 {
        return Err(EbaError::StateLimitExceeded { limit: state_limit });
    }

    let lowered_root = preprocess_for_streaming_dfa(arena, pattern_root);
    if has_unsupported_dfa_lookaround(arena, lowered_root) {
        return Err(EbaError::UnsupportedLookaround(
            "variable-length lookahead cannot be compiled into a streaming single-pass RawDfa",
        ));
    }

    if lowered_root == RegId::BOT {
        let classes = build_minterm_byte_classes(&[]);
        let alpha = classes.alphabet_len();
        return Ok(RawDfa {
            classes,
            transitions: vec![vec![0; alpha]],
            accepts: vec![Vec::new()],
            eods: vec![Vec::new()],
            accels: vec![AccelScheme::none()],
            anchored_start: 0,
            unanchored_start: 0,
        });
    }

    // Unanchored stream expression `U0 = (TopStar · lowered_root) | lowered_root`.
    // Note: if `lowered_root` begins with `\A`, `mk_concat2(TopStar, lowered_root)`
    // automatically folds to `lowered_root`!
    let ts_root = arena.mk_concat2(RegId::TOP_STAR, lowered_root);
    let u0_raw = arena.mk_union2(ts_root, lowered_root);
    let u0 = arena.canonicalize_rev_deriv(u0_raw)?;

    let u0_meta = arena.meta(u0);
    let needs_lf = (u0_meta.flags & META_HAS_LF_ANCHOR) != 0;
    let has_start_dep = (u0_meta.flags & (META_HAS_ANCHOR_START | META_HAS_LF_ANCHOR)) != 0;

    let mut reaches = Vec::new();
    let mut seen_preds = FxHashSet::default();
    collect_ast_reaches(arena, u0, &mut reaches, &mut seen_preds);
    if needs_lf {
        reaches.push(CharReach::from_byte(b'\n'));
    }
    let classes = build_minterm_byte_classes(&reaches);
    let alpha = classes.alphabet_len();

    let mut rep_byte = vec![0u8; alpha];
    let mut seen_cls = vec![false; alpha];
    for b in 0..=255u8 {
        let c = classes.classify(b);
        if !seen_cls[c] {
            seen_cls[c] = true;
            rep_byte[c] = b;
        }
    }

    let mut state_map: FxHashMap<DfaStateKey, usize> = FxHashMap::default();
    let mut keys: Vec<DfaStateKey> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut transitions: Vec<Vec<usize>> = Vec::new();

    let dead_key = DfaStateKey {
        reg: RegId::BOT,
        at_start: false,
        after_lf: false,
        extra_accept_minus_one: false,
        extra_eod_minus_one: false,
    };
    state_map.insert(dead_key, 0);
    keys.push(dead_key);
    transitions.push(vec![0; alpha]);

    let insert_state = |key: DfaStateKey,
                        map: &mut FxHashMap<DfaStateKey, usize>,
                        ks: &mut Vec<DfaStateKey>,
                        q: &mut VecDeque<usize>,
                        tr: &mut Vec<Vec<usize>>|
     -> Result<usize, EbaError> {
        if key.reg == RegId::BOT && !key.extra_accept_minus_one && !key.extra_eod_minus_one {
            return Ok(0);
        }
        if let Some(&id) = map.get(&key) {
            return Ok(id);
        }
        if ks.len() >= cap {
            return Err(EbaError::StateLimitExceeded { limit: state_limit });
        }
        let id = ks.len();
        map.insert(key, id);
        ks.push(key);
        tr.push(vec![0; alpha]);
        q.push_back(id);
        Ok(id)
    };

    let anch_key = DfaStateKey {
        reg: u0,
        at_start: has_start_dep,
        after_lf: false,
        extra_accept_minus_one: false,
        extra_eod_minus_one: false,
    };
    let anchored_start = insert_state(
        anch_key,
        &mut state_map,
        &mut keys,
        &mut queue,
        &mut transitions,
    )?;

    let unanch_key = DfaStateKey {
        reg: u0,
        at_start: false,
        after_lf: false,
        extra_accept_minus_one: false,
        extra_eod_minus_one: false,
    };
    let unanchored_start = insert_state(
        unanch_key,
        &mut state_map,
        &mut keys,
        &mut queue,
        &mut transitions,
    )?;

    while let Some(sid) = queue.pop_front() {
        let k = keys[sid];
        let entry_acc =
            eval_null_on_entry(arena, k.reg, k.at_start, k.after_lf) || k.extra_accept_minus_one;

        // In `single_match` mode, any non-initial state that fires an unconditional report on
        // entry can immediately transition to dead state `0` without further scanning.
        if single_match && entry_acc && sid != anchored_start && sid != unanchored_start {
            continue;
        }

        let d_tree = if k.reg == RegId::BOT {
            TRegexId::BOT
        } else {
            // Compute derivative without trailing zero-width lookahead nodes if any exist at top-level.
            derivative_tree_streaming(arena, k.reg, k.at_start, k.after_lf)?
        };

        let normal_acc = eval_null_on_entry(arena, k.reg, k.at_start, k.after_lf);

        for cls in 0..alpha {
            let b = rep_byte[cls];
            let raw_next = arena.eval_tregex(d_tree, b);
            let next_reg = arena.canonicalize_rev_deriv(raw_next)?;
            let next_after_lf = needs_lf && (b == b'\n');

            let hit_before_byte =
                !normal_acc && eval_null_before_byte(arena, k.reg, k.at_start, k.after_lf, b);
            let hit_end_crlf = (b == b'\n')
                && !normal_acc
                && !hit_before_byte
                && eval_null_before_final_lf(arena, k.reg, k.at_start, k.after_lf);

            let next_key = DfaStateKey {
                reg: next_reg,
                at_start: false,
                after_lf: next_after_lf,
                extra_accept_minus_one: hit_before_byte,
                extra_eod_minus_one: hit_end_crlf,
            };
            let dst = insert_state(
                next_key,
                &mut state_map,
                &mut keys,
                &mut queue,
                &mut transitions,
            )?;
            transitions[sid][cls] = dst;
        }
    }

    // Prune dead non-productive states (e.g., if `unanchored_start` of `\Afoo` has all transitions to 0 and no accepts/eods).
    let total = keys.len();
    let mut accepts = vec![Vec::new(); total];
    let mut eods = vec![Vec::new(); total];
    let mut accels = vec![AccelScheme::none(); total];

    for (sid, k) in keys.iter().enumerate().skip(1) {
        let normal_acc = eval_null_on_entry(arena, k.reg, k.at_start, k.after_lf);
        if normal_acc {
            accepts[sid].push(base_report);
        }
        if k.extra_accept_minus_one && !accepts[sid].contains(&minus_one_report) {
            accepts[sid].push(minus_one_report);
        }
        accepts[sid].sort_unstable();

        let is_single_stopped = single_match
            && !accepts[sid].is_empty()
            && sid != anchored_start
            && sid != unanchored_start;
        if !is_single_stopped {
            let eod_acc = eval_null_at_eod(arena, k.reg, k.at_start, k.after_lf);
            if eod_acc && !normal_acc && !accepts[sid].contains(&base_report) {
                eods[sid].push(base_report);
            }
            if k.extra_eod_minus_one
                && !accepts[sid].contains(&minus_one_report)
                && !eods[sid].contains(&minus_one_report)
            {
                eods[sid].push(minus_one_report);
            }
            eods[sid].sort_unstable();
        }

        if accepts[sid].is_empty() {
            let mut exit_reach = CharReach::empty();
            for b in 0..=255u8 {
                let c = classes.classify(b);
                if transitions[sid][c] != sid {
                    exit_reach.set(b);
                }
            }
            accels[sid] = AccelScheme::from_exit_reach(&exit_reach);
        }
    }

    // If `unanchored_start` has no outgoing non-dead transitions and no accepts/eods, map it to `0`.
    let eff_unanchored = if unanchored_start != 0
        && accepts[unanchored_start].is_empty()
        && eods[unanchored_start].is_empty()
        && transitions[unanchored_start].iter().all(|&d| d == 0)
    {
        0
    } else {
        unanchored_start
    };
    let eff_anchored = if anchored_start != 0
        && accepts[anchored_start].is_empty()
        && eods[anchored_start].is_empty()
        && transitions[anchored_start].iter().all(|&d| d == 0)
    {
        0
    } else {
        anchored_start
    };

    Ok(RawDfa {
        classes,
        transitions,
        accepts,
        eods,
        accels,
        anchored_start: eff_anchored,
        unanchored_start: eff_unanchored,
    })
}

/// Computes `derivative_tree` while gracefully treating standalone trailing `(?=ψ)` assertions
/// as zero-width anchors (`TRegexId::BOT`, handled via `eval_null_before_byte`).
fn derivative_tree_streaming(
    arena: &mut RegArena,
    r: RegId,
    at_start: bool,
    after_lf: bool,
) -> Result<TRegexId, EbaError> {
    if (arena.meta(r).flags & META_HAS_LOOKAROUND) == 0 {
        return derivative_tree(arena, r, at_start, after_lf);
    }
    match arena.node(r).clone() {
        RegNode::Look {
            kind: LookKind::AheadPos,
            body,
        } if matches!(arena.node(body), RegNode::Pred(_)) => Ok(TRegexId::BOT),
        RegNode::Union(kids) => {
            let mut acc = TRegexId::BOT;
            for k in kids {
                let dk = derivative_tree_streaming(arena, k, at_start, after_lf)?;
                acc = lift_binary(arena, acc, dk, BinOp::Union);
            }
            Ok(acc)
        }
        RegNode::Concat(kids) => {
            let head = kids[0];
            let tail = arena.mk_concat(&kids[1..]);
            let d_head = derivative_tree_streaming(arena, head, at_start, after_lf)?;
            let d_head_tail = lift_concat_right(arena, d_head, tail);
            let null_non_lf = eval_null_before_byte(arena, head, at_start, after_lf, b' ');
            let null_before_lf = eval_null_before_byte(arena, head, at_start, after_lf, b'\n');
            if !null_non_lf
                && !null_before_lf
                && (arena.meta(head).flags & META_HAS_LOOKAROUND) == 0
            {
                return Ok(d_head_tail);
            }
            if !arena.is_nullable_at(head, at_start, false, after_lf, false)
                && !arena.is_nullable_at(head, at_start, false, after_lf, true)
            {
                return Ok(d_head_tail);
            }
            let d_tail = derivative_tree_streaming(arena, tail, at_start, after_lf)?;
            if null_non_lf && null_before_lf && (arena.meta(head).flags & META_HAS_LOOKAROUND) == 0
            {
                Ok(lift_binary(arena, d_head_tail, d_tail, BinOp::Union))
            } else {
                derivative_tree(arena, r, at_start, after_lf)
            }
        }
        _ => derivative_tree(arena, r, at_start, after_lf),
    }
}

// ============================================================================
// Section 5: Optional-Aware Literal Extraction & Emptiness / Subsumption
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedEbaLiterals {
    pub literals: Vec<Vec<u8>>,
    pub exact: bool,
    pub caseless: bool,
}

fn reach_to_caseless_folded_bytes(
    reach: &CharReach,
    caseless_mode: bool,
    max_branch: usize,
) -> Option<SmallVec<[u8; 4]>> {
    if reach.is_empty() {
        return None;
    }
    if !caseless_mode {
        let cnt = reach.count() as usize;
        if cnt > max_branch {
            return None;
        }
        let mut out = SmallVec::new();
        for b in reach.iter() {
            out.push(b);
        }
        return Some(out);
    }

    // In caseless mode, every ASCII letter present must have both cases present.
    let mut folded = SmallVec::new();
    for b in reach.iter() {
        if b.is_ascii_uppercase() {
            let lower = b + 32;
            if !reach.contains(lower) {
                return None;
            }
            continue;
        }
        if b.is_ascii_lowercase() && !reach.contains(b - 32) {
            return None;
        }
        if folded.len() >= max_branch {
            return None;
        }
        folded.push(b);
    }
    (!folded.is_empty()).then_some(folded)
}

/// Returns `Some((prefixes, all_exact))` for subtree `r`.
fn expand_lit_node(
    arena: &RegArena,
    r: RegId,
    caseless_mode: bool,
    max_branches: usize,
) -> Option<(Vec<Vec<u8>>, bool)> {
    match arena.node(r) {
        RegNode::Bot => None,
        RegNode::Eps => Some((vec![Vec::new()], true)),
        RegNode::TopStar
        | RegNode::Anchor(_)
        | RegNode::Look { .. }
        | RegNode::Compl(_)
        | RegNode::Inter(_) => Some((vec![Vec::new()], false)),
        RegNode::Pred(pid) => {
            let reach = arena.pred_reach(*pid);
            let per_pred_cap = max_branches.min(4);
            let Some(bytes) = reach_to_caseless_folded_bytes(&reach, caseless_mode, per_pred_cap)
            else {
                return Some((vec![Vec::new()], false));
            };
            let vecs = bytes.into_iter().map(|b| vec![b]).collect();
            Some((vecs, true))
        }
        RegNode::Loop { body, min, max } => {
            if *min == 0 {
                if let Some(mx) = *max
                    && mx <= 8
                {
                    let (sub_lits, sub_exact) =
                        expand_lit_node(arena, *body, caseless_mode, max_branches)?;
                    if sub_exact && !sub_lits.iter().all(Vec::is_empty) {
                        let mut acc = vec![Vec::new()];
                        let mut cur = vec![Vec::new()];
                        for _ in 1..=mx {
                            cur = cross_concat(&cur, &sub_lits, max_branches)?;
                            if acc.len() + cur.len() > max_branches {
                                return Some((vec![Vec::new()], false));
                            }
                            acc.extend(cur.iter().cloned());
                        }
                        return Some((acc, true));
                    }
                }
                return Some((vec![Vec::new()], false));
            }

            // `min >= 1`
            let (sub_lits, sub_exact) = expand_lit_node(arena, *body, caseless_mode, max_branches)?;
            if sub_lits.iter().any(Vec::is_empty) {
                return Some((vec![Vec::new()], false));
            }
            if !sub_exact {
                return Some((sub_lits, false));
            }
            if let Some(mx) = *max
                && mx <= 8
            {
                let mut cur = vec![Vec::new()];
                for _ in 0..*min {
                    cur = cross_concat(&cur, &sub_lits, max_branches)?;
                }
                let mut acc = cur.clone();
                for _ in (*min + 1)..=mx {
                    cur = cross_concat(&cur, &sub_lits, max_branches)?;
                    if acc.len() + cur.len() > max_branches {
                        // Fall back to `min`-repetition prefix!
                        return Some((acc, false));
                    }
                    acc.extend(cur.iter().cloned());
                }
                return Some((acc, true));
            }

            // Unbounded or large `max`, e.g. `(?:ab)+`: extract at least 1..=min.min(4) prefix copies.
            let reps = (*min).min(4);
            let mut cur = vec![Vec::new()];
            for _ in 0..reps {
                let Some(next) = cross_concat(&cur, &sub_lits, max_branches) else {
                    break;
                };
                cur = next;
            }
            Some((cur, false))
        }
        RegNode::Concat(kids) => {
            let mut idx = 0usize;
            let mut exact = true;
            // Skip leading zero-width assertions (`\A`, `^`, `\b`, `(?<=...)`).
            while idx < kids.len() && arena.meta(kids[idx]).max_len == Some(0) {
                exact = false;
                idx += 1;
            }
            if idx == kids.len() {
                return Some((vec![Vec::new()], false));
            }

            let mut acc: Vec<Vec<u8>> = vec![Vec::new()];
            while idx < kids.len() {
                let child = kids[idx];
                if arena.meta(child).max_len == Some(0) {
                    exact = false;
                    idx += 1;
                    continue;
                }
                let (part_lits, part_exact) =
                    expand_lit_node(arena, child, caseless_mode, max_branches)?;
                if part_lits.len() == 1 && part_lits[0].is_empty() && !part_exact {
                    exact = false;
                    break;
                }
                let Some(combined) = cross_concat(&acc, &part_lits, max_branches) else {
                    exact = false;
                    break;
                };
                acc = combined;
                if !part_exact {
                    exact = false;
                    if idx + 1 < kids.len() {
                        break;
                    }
                }
                idx += 1;
            }
            Some((acc, exact))
        }
        RegNode::Union(kids) => {
            let mut out: Vec<Vec<u8>> = Vec::new();
            let mut all_exact = true;
            for &k in kids {
                let (sub_lits, sub_exact) = expand_lit_node(arena, k, caseless_mode, max_branches)?;
                if sub_lits.iter().any(Vec::is_empty) {
                    return None;
                }
                if out.len() + sub_lits.len() > max_branches {
                    return None;
                }
                all_exact &= sub_exact;
                out.extend(sub_lits);
            }
            Some((out, all_exact))
        }
    }
}

fn cross_concat(left: &[Vec<u8>], right: &[Vec<u8>], max_branches: usize) -> Option<Vec<Vec<u8>>> {
    if left.len().saturating_mul(right.len()) > max_branches {
        return None;
    }
    let mut out = Vec::with_capacity(left.len() * right.len());
    for l in left {
        for r in right {
            let mut v = Vec::with_capacity(l.len() + r.len());
            v.extend_from_slice(l);
            v.extend_from_slice(r);
            out.push(v);
        }
    }
    Some(out)
}

/// Expands bounded optionals (`?`) and small alternations inside `Concat` / `Union`
/// (e.g. `\b(?:atan2?|ceil(?:ing)?|floor)` or `(?:add(?:dat|tim)e|atan2?|ceil(?:ing)?)`)
/// into exact or prefix byte literals when total branches `<= max_branches` and
/// every branch has byte length `>= min_lit_len`.
pub fn extract_optional_trie_literals(
    arena: &RegArena,
    r: RegId,
    max_branches: usize,
    min_lit_len: usize,
) -> Option<ExtractedEbaLiterals> {
    if max_branches == 0 {
        return None;
    }
    let min_req = min_lit_len.max(1);
    for caseless in [false, true] {
        let Some((mut lits, exact)) = expand_lit_node(arena, r, caseless, max_branches) else {
            continue;
        };
        if lits.is_empty() || lits.iter().any(|l| l.len() < min_req) {
            continue;
        }
        // Deduplicate while preserving deterministic order.
        let mut seen: FxHashSet<Vec<u8>> = FxHashSet::default();
        lits.retain(|v| seen.insert(v.clone()));
        if !lits.is_empty() && lits.len() <= max_branches {
            return Some(ExtractedEbaLiterals {
                literals: lits,
                exact,
                caseless,
            });
        }
    }
    None
}

fn push_dnf_states(arena: &mut RegArena, r: RegId, after_lf: bool, stack: &mut Vec<(RegId, bool)>) {
    match arena.node(r).clone() {
        RegNode::Bot => {}
        RegNode::Union(kids) => {
            for &k in kids.iter().rev() {
                push_dnf_states(arena, k, after_lf, stack);
            }
        }
        RegNode::Inter(kids) => {
            // Top-level DNF split (`EREQ` Sec 7.5.3): if one conjunct is a small `Union`,
            // split `(R1 | R2) & S` into separate search states `R1 & S` and `R2 & S`.
            let mut split_idx = None;
            for (idx, &k) in kids.iter().enumerate() {
                if let RegNode::Union(ukids) = arena.node(k)
                    && ukids.len() <= 8
                {
                    split_idx = Some(idx);
                    break;
                }
            }
            if let Some(sidx) = split_idx {
                let RegNode::Union(ukids) = arena.node(kids[sidx]).clone() else {
                    unreachable!();
                };
                for &uk in ukids.iter().rev() {
                    let mut conj = kids.clone();
                    conj[sidx] = uk;
                    let branch = arena.mk_inter(&conj);
                    if branch != RegId::BOT {
                        stack.push((branch, after_lf));
                    }
                }
            } else {
                stack.push((r, after_lf));
            }
        }
        _ => stack.push((r, after_lf)),
    }
}

/// Decides whether `L(r) == ∅` (`Some(true)` if empty, `Some(false)` if non-empty,
/// or `None` if `step_budget` or arena budget is exceeded).
pub fn is_language_empty(arena: &mut RegArena, r: RegId, step_budget: usize) -> Option<bool> {
    let target = if (arena.meta(r).flags & META_HAS_LOOKAROUND) != 0 {
        lower_block_boolean_lookaround(arena, r)?
    } else {
        r
    };

    if target == RegId::BOT {
        return Some(true);
    }
    // Check empty word `""` (`at_start = true, at_end = true, after_lf = false, before_lf = false`).
    if arena.is_nullable_at(target, true, true, false, false) {
        return Some(false);
    }
    let m0 = arena.meta(target);
    let pure_ere = (m0.flags
        & (META_HAS_ANCHOR_START | META_HAS_ANCHOR_END | META_HAS_LF_ANCHOR | META_HAS_LOOKAROUND))
        == 0;
    if pure_ere && m0.nullable_mask != 0 {
        return Some(false);
    }
    // Any positive-only ERE without `&`, `~`, anchors, or lookarounds that wasn't simplified to `Bot`
    // is syntactically guaranteed satisfiable (`resolver.pdf` Sec 5.2)!
    if pure_ere && (m0.flags & META_HAS_EXT_BOOL) == 0 {
        return Some(false);
    }

    if step_budget == 0 {
        return None;
    }

    let needs_lf = (m0.flags & META_HAS_LF_ANCHOR) != 0;
    let mut steps = 0usize;

    // Step 1: initial derivative from `at_start = true, after_lf = false`.
    steps += 1;
    let d0 = derivative_tree(arena, target, true, false).ok()?;
    if eval_null_before_final_lf(arena, target, true, false) {
        return Some(false);
    }

    let mut stack: Vec<(RegId, bool)> = Vec::new();
    let mut visited: FxHashSet<(RegId, bool)> = FxHashSet::default();

    for (reach, leaf) in arena.tregex_leaves(d0) {
        if leaf == RegId::BOT {
            continue;
        }
        let canon = arena.canonicalize_rev_deriv(leaf).ok()?;
        if canon == RegId::BOT {
            continue;
        }
        if !needs_lf {
            if arena.is_nullable_at(canon, false, true, false, false) {
                return Some(false);
            }
            push_dnf_states(arena, canon, false, &mut stack);
        } else {
            let has_nl = reach.contains(b'\n');
            let has_non_nl = !(reach - CharReach::from_byte(b'\n')).is_empty();
            if has_non_nl {
                if arena.is_nullable_at(canon, false, true, false, false) {
                    return Some(false);
                }
                push_dnf_states(arena, canon, false, &mut stack);
            }
            if has_nl {
                if arena.is_nullable_at(canon, false, true, true, false) {
                    return Some(false);
                }
                push_dnf_states(arena, canon, true, &mut stack);
            }
        }
    }

    while let Some((cur, after_lf)) = stack.pop() {
        if cur == RegId::BOT {
            continue;
        }
        let canon = arena.canonicalize_rev_deriv(cur).ok()?;
        if canon == RegId::BOT {
            continue;
        }
        if arena.is_nullable_at(canon, false, true, after_lf, false) {
            return Some(false);
        }
        if eval_null_before_final_lf(arena, canon, false, after_lf) {
            return Some(false);
        }
        let eff_lf = needs_lf && after_lf;
        if !visited.insert((canon, eff_lf)) {
            continue;
        }
        if steps >= step_budget {
            return None;
        }
        steps += 1;

        let d = derivative_tree(arena, canon, false, eff_lf).ok()?;
        for (reach, leaf) in arena.tregex_leaves(d) {
            if leaf == RegId::BOT {
                continue;
            }
            let next_canon = arena.canonicalize_rev_deriv(leaf).ok()?;
            if next_canon == RegId::BOT {
                continue;
            }
            if !needs_lf {
                if arena.is_nullable_at(next_canon, false, true, false, false) {
                    return Some(false);
                }
                push_dnf_states(arena, next_canon, false, &mut stack);
            } else {
                let has_nl = reach.contains(b'\n');
                let has_non_nl = !(reach - CharReach::from_byte(b'\n')).is_empty();
                if has_non_nl {
                    if arena.is_nullable_at(next_canon, false, true, false, false) {
                        return Some(false);
                    }
                    push_dnf_states(arena, next_canon, false, &mut stack);
                }
                if has_nl {
                    if arena.is_nullable_at(next_canon, false, true, true, false) {
                        return Some(false);
                    }
                    push_dnf_states(arena, next_canon, true, &mut stack);
                }
            }
        }
    }

    Some(true)
}

/// Checks whether every input stream matched by `r_specific` is also matched by `r_general`,
/// i.e., `L((TopStar · r_specific · TopStar) & ~(TopStar · r_general · TopStar)) == ∅`.
pub fn is_unanchored_subsumed(
    arena: &mut RegArena,
    r_specific: RegId,
    r_general: RegId,
    step_budget: usize,
) -> Option<bool> {
    if r_specific == r_general || r_specific == RegId::BOT || r_general == RegId::TOP_STAR {
        return Some(true);
    }
    let spec_eff = if (arena.meta(r_specific).flags & META_HAS_LOOKAROUND) != 0 {
        lower_block_boolean_lookaround(arena, r_specific)?
    } else {
        r_specific
    };
    let gen_eff = if (arena.meta(r_general).flags & META_HAS_LOOKAROUND) != 0 {
        lower_block_boolean_lookaround(arena, r_general)?
    } else {
        r_general
    };

    let u_spec = arena.mk_concat(&[RegId::TOP_STAR, spec_eff, RegId::TOP_STAR]);
    let u_gen = arena.mk_concat(&[RegId::TOP_STAR, gen_eff, RegId::TOP_STAR]);
    if u_spec == u_gen || u_spec == RegId::BOT || u_gen == RegId::TOP_STAR {
        return Some(true);
    }
    let not_gen = arena.mk_compl(u_gen);
    let diff = arena.mk_inter2(u_spec, not_gen);
    is_language_empty(arena, diff, step_budget)
}

/// Checks whether every prefix ending in `r_specific` also ends in `r_general`,
/// i.e., `L((TopStar · r_specific) & ~(TopStar · r_general)) == ∅` (exact match-end offset subsumption).
pub fn is_end_offset_subsumed(
    arena: &mut RegArena,
    r_specific: RegId,
    r_general: RegId,
    step_budget: usize,
) -> Option<bool> {
    if r_specific == r_general || r_specific == RegId::BOT || r_general == RegId::TOP_STAR {
        return Some(true);
    }
    if (arena.meta(r_specific).flags & META_HAS_LOOKAROUND) != 0
        || (arena.meta(r_general).flags & META_HAS_LOOKAROUND) != 0
    {
        return None;
    }
    let u_spec = arena.mk_concat2(RegId::TOP_STAR, r_specific);
    let u_gen = arena.mk_concat2(RegId::TOP_STAR, r_general);
    if u_spec == u_gen || u_spec == RegId::BOT || u_gen == RegId::TOP_STAR {
        return Some(true);
    }
    let not_gen = arena.mk_compl(u_gen);
    let diff = arena.mk_inter2(u_spec, not_gen);
    is_language_empty(arena, diff, step_budget)
}

// ============================================================================
// Section 6: Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use regex_syntax::ParserBuilder;

    const REP_BASE: ReportId = ReportId(100);
    const REP_MINUS_ONE: ReportId = ReportId(101);

    /// Simulates `RawDfa` execution in block mode (`anchored_start`, `is_eod = true`),
    /// returning sorted deduplicated match end offsets (`REP_MINUS_ONE` adjusts `pos - 1`).
    fn simulate_raw_dfa(dfa: &RawDfa, input: &[u8], single_match: bool) -> Vec<usize> {
        let mut hits = Vec::new();
        let mut state = dfa.anchored_start;
        if state == 0 {
            return hits;
        }
        // Check empty-match acceptance at offset 0.
        for &rep in &dfa.accepts[state] {
            if rep == REP_BASE {
                hits.push(0);
                if single_match {
                    return hits;
                }
            }
        }

        for (i, &b) in input.iter().enumerate() {
            let cls = dfa.classes.classify(b);
            state = dfa.transitions[state][cls];
            if state == 0 {
                return hits;
            }
            let pos = i + 1;
            for &rep in &dfa.accepts[state] {
                let end_off = if rep == REP_MINUS_ONE { pos - 1 } else { pos };
                hits.push(end_off);
                if single_match {
                    hits.dedup();
                    return hits;
                }
            }
        }

        if state != 0 {
            for &rep in &dfa.eods[state] {
                let end_off = if rep == REP_MINUS_ONE {
                    input.len() - 1
                } else {
                    input.len()
                };
                hits.push(end_off);
                if single_match {
                    break;
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        hits
    }

    fn compile_test_dfa(expr: &str, flags: PatternFlags, single_match: bool) -> RawDfa {
        let mut arena = RegArena::new();
        let root = parse_extended_regex(&mut arena, expr, flags).expect("parse failed");
        compile_eba_raw_dfa_with_reports(
            &mut arena,
            root,
            REP_BASE,
            REP_MINUS_ONE,
            single_match,
            4096,
        )
        .expect("compile_eba_raw_dfa failed")
    }

    #[test]
    fn algebra_rewrites_demorgan_and_disjoint_length_pruning() {
        let mut arena = RegArena::new();

        // Disjoint length intervals fold to `Bot` in O(1) without derivatives!
        let r_disjoint =
            parse_extended_regex(&mut arena, ".{10,12}&.{20,25}", PatternFlags::DOTALL).unwrap();
        assert_eq!(r_disjoint, RegId::BOT);

        // Overlapping predicate-loop intersection merges bounds directly: `[a-z]{3,8} & [a-z]{5,10} -> [a-z]{5,8}`.
        let r_overlap =
            parse_extended_regex(&mut arena, "[a-z]{3,8}&[a-z]{5,10}", PatternFlags::empty())
                .unwrap();
        let r_expected =
            parse_extended_regex(&mut arena, "[a-z]{5,8}", PatternFlags::empty()).unwrap();
        assert_eq!(r_overlap, r_expected);

        // EREQ specialized rewrite: `~(.*x.*)` in DOTALL mode -> `[^x]*`.
        let r_neg_contains =
            parse_extended_regex(&mut arena, "~(.*x.*)", PatternFlags::DOTALL).unwrap();
        let r_not_x_star = parse_extended_regex(&mut arena, "[^x]*", PatternFlags::DOTALL).unwrap();
        assert_eq!(r_neg_contains, r_not_x_star);

        // Boolean tautologies and contradictions: `R | ~R -> TopStar`, `R & ~R -> Bot`, `~~R -> R`.
        let r_foo = parse_extended_regex(&mut arena, "foo[0-9]+", PatternFlags::empty()).unwrap();
        let not_foo = arena.mk_compl(r_foo);
        assert_eq!(arena.mk_compl(not_foo), r_foo);
        assert_eq!(arena.mk_union2(r_foo, not_foo), RegId::TOP_STAR);
        assert_eq!(arena.mk_inter2(r_foo, not_foo), RegId::BOT);

        // ACI commutativity & idempotence: `(b|a|b)` == `(a|b)`.
        let u1 =
            parse_extended_regex(&mut arena, "beta|alpha|beta", PatternFlags::empty()).unwrap();
        let u2 = parse_extended_regex(&mut arena, "alpha|beta", PatternFlags::empty()).unwrap();
        assert_eq!(u1, u2);

        // DeMorgan equivalence verified via decision procedure: `~(A | B) ≡ (~A & ~B)`.
        let lhs = parse_extended_regex(&mut arena, "~(foo.*|.*bar)", PatternFlags::DOTALL).unwrap();
        let rhs =
            parse_extended_regex(&mut arena, "~(foo.*)&~(.*bar)", PatternFlags::DOTALL).unwrap();
        let not_rhs = arena.mk_compl(rhs);
        let not_lhs = arena.mk_compl(lhs);
        let d1 = arena.mk_inter2(lhs, not_rhs);
        let d2 = arena.mk_inter2(rhs, not_lhs);
        let sym_diff = arena.mk_union2(d1, d2);
        assert_eq!(is_language_empty(&mut arena, sym_diff, 1024), Some(true));
    }

    #[test]
    fn intersection_and_complement_sqli_and_word_exclusions() {
        // 1. Full-input chain fusion: `\A((.*select.*) & ~(.*information_schema.*))\z`
        let dfa_sqli = compile_test_dfa(
            r"\A((.*select.*)&~(.*information_schema.*))\z",
            PatternFlags::CASELESS | PatternFlags::DOTALL,
            false,
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_sqli, b"SELECT id, password FROM users", false),
            vec![30]
        );
        assert_eq!(
            simulate_raw_dfa(
                &dfa_sqli,
                b"SELECT table_name FROM INFORMATION_SCHEMA.tables",
                false
            ),
            Vec::<usize>::new()
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_sqli, b"UPDATE users SET active = 1", false),
            Vec::<usize>::new()
        );

        // 2. Unanchored intersection & complement: `[a-z]{3,5} & ~abc`
        let dfa_word = compile_test_dfa("[a-z]{3,5}&~abc", PatternFlags::empty(), false);
        // On "1abc2", only 3-to-5 lowercase substring is "abc", which is excluded!
        assert_eq!(
            simulate_raw_dfa(&dfa_word, b"1abc2", false),
            Vec::<usize>::new()
        );
        // On "1abcd2", "abc" (end=4) is excluded, while "abcd" (end=5) and "bcd" (end=5) match!
        assert_eq!(simulate_raw_dfa(&dfa_word, b"1abcd2", false), vec![5]);
        // On "1xyz2", "xyz" matches at end=4!
        assert_eq!(simulate_raw_dfa(&dfa_word, b"1xyz2", false), vec![4]);
    }

    #[test]
    fn raw_dfa_tricky_anchors_multiline_caseless_and_loops() {
        // `\A` and `\z`
        let dfa_anch = compile_test_dfa(r"\Aheader_[0-9]{2,4}\z", PatternFlags::CASELESS, false);
        assert_eq!(simulate_raw_dfa(&dfa_anch, b"HEADER_42", false), vec![9]);
        assert_eq!(
            simulate_raw_dfa(&dfa_anch, b"xHEADER_42", false),
            Vec::<usize>::new()
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_anch, b"HEADER_42x", false),
            Vec::<usize>::new()
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_anch, b"HEADER_1", false),
            Vec::<usize>::new()
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_anch, b"HEADER_12345", false),
            Vec::<usize>::new()
        );

        // `\Z` (matches at EOD or immediately before a single trailing `\n` at EOD)
        let dfa_end_z = compile_test_dfa(r"token\Z", PatternFlags::empty(), false);
        assert_eq!(simulate_raw_dfa(&dfa_end_z, b"my_token", false), vec![8]);
        assert_eq!(simulate_raw_dfa(&dfa_end_z, b"my_token\n", false), vec![8]);
        assert_eq!(
            simulate_raw_dfa(&dfa_end_z, b"my_token\nx", false),
            Vec::<usize>::new()
        );
        assert_eq!(
            simulate_raw_dfa(&dfa_end_z, b"my_token\n\n", false),
            Vec::<usize>::new()
        );

        // Multiline `^` and `$`
        let dfa_ml = compile_test_dfa(r"^item=[0-9]+$", PatternFlags::MULTILINE, false);
        let payload = b"bad_item=1\nitem=22\nitem=333_no\nitem=44";
        // "item=22" ends at index 18 (before '\n'), "item=44" ends at index 38 (EOD).
        assert_eq!(simulate_raw_dfa(&dfa_ml, payload, false), vec![18, 38]);

        // Word boundaries `\b` and `single_match`
        let dfa_wb = compile_test_dfa(r"\bcat\b", PatternFlags::CASELESS, false);
        assert_eq!(
            simulate_raw_dfa(&dfa_wb, b"cat scatter CAT! _cat cat", false),
            vec![3, 15, 25]
        );
        let dfa_wb_single = compile_test_dfa(r"\bcat\b", PatternFlags::CASELESS, true);
        assert_eq!(
            simulate_raw_dfa(&dfa_wb_single, b"scatter CAT! cat", true),
            vec![11]
        );
    }

    #[test]
    fn reverse_derivative_lookup_folds_isomorphic_branches() {
        let mut arena = RegArena::new();
        // `r1 = (b | c)d` and `r2 = bd | cd` have distinct AST `RegId`s (no eager distributivity),
        // yet identical derivative trees and nullability!
        let r1 =
            parse_extended_regex(&mut arena, "(?:b|c)d_[0-9]{3}", PatternFlags::empty()).unwrap();
        let r2 = parse_extended_regex(&mut arena, "bd_[0-9]{3}|cd_[0-9]{3}", PatternFlags::empty())
            .unwrap();
        assert_ne!(r1, r2);

        let c1 = arena.canonicalize_rev_deriv(r1).unwrap();
        let c2 = arena.canonicalize_rev_deriv(r2).unwrap();
        assert_eq!(c1, c2);

        // Also test inside a multi-prefix rule `x(?:b|c)d_[0-9]{3} | y(?:bd_[0-9]{3}|cd_[0-9]{3})`:
        // derivative on 'x' and derivative on 'y' collapse to the exact same state ID!
        let combined = parse_extended_regex(
            &mut arena,
            "x(?:b|c)d_[0-9]{3}|y(?:bd_[0-9]{3}|cd_[0-9]{3})",
            PatternFlags::empty(),
        )
        .unwrap();
        let dt = derivative_tree(&mut arena, combined, false, false).unwrap();
        let after_x = arena.eval_tregex(dt, b'x');
        let after_y = arena.eval_tregex(dt, b'y');
        assert_eq!(
            arena.canonicalize_rev_deriv(after_x).unwrap(),
            arena.canonicalize_rev_deriv(after_y).unwrap()
        );
    }

    #[test]
    fn subsumption_and_emptiness_decision_procedures() {
        let mut arena = RegArena::new();

        // Classic ERE# emptiness benchmark (`resolver.pdf` Sec 1): `.*\d.* & ~(.*\w.*)` is empty!
        let r_unsat =
            parse_extended_regex(&mut arena, r".*\d.*&~(.*\w.*)", PatternFlags::DOTALL).unwrap();
        assert_eq!(is_language_empty(&mut arena, r_unsat, 512), Some(true));

        // Positive unanchored subsumption: `admin_panel` is subsumed by `admin_[a-z]+`.
        let r_spec =
            parse_extended_regex(&mut arena, "admin_panel", PatternFlags::empty()).unwrap();
        let r_gen =
            parse_extended_regex(&mut arena, "admin_[a-z]+", PatternFlags::empty()).unwrap();
        assert_eq!(
            is_unanchored_subsumed(&mut arena, r_spec, r_gen, 512),
            Some(true)
        );
        // Reverse direction does NOT hold (`admin_x` matches `admin_[a-z]+` but not `admin_panel`).
        assert_eq!(
            is_unanchored_subsumed(&mut arena, r_gen, r_spec, 512),
            Some(false)
        );

        // Negative unanchored subsumption: `foo.*bar` is NOT subsumed by `foo.*baz`.
        let r_foobar = parse_extended_regex(&mut arena, "foo.*bar", PatternFlags::DOTALL).unwrap();
        let r_foobaz = parse_extended_regex(&mut arena, "foo.*baz", PatternFlags::DOTALL).unwrap();
        assert_eq!(
            is_unanchored_subsumed(&mut arena, r_foobar, r_foobaz, 512),
            Some(false)
        );

        // Anchor-aware subsumption: `\Aadmin_panel\z` is subsumed by `(?m)^admin_[a-z]+$`.
        let r_anch_spec =
            parse_extended_regex(&mut arena, r"\Aadmin_panel\z", PatternFlags::empty()).unwrap();
        let r_ml_gen =
            parse_extended_regex(&mut arena, r"^admin_[a-z]+$", PatternFlags::MULTILINE).unwrap();
        assert_eq!(
            is_unanchored_subsumed(&mut arena, r_anch_spec, r_ml_gen, 512),
            Some(true)
        );
    }

    #[test]
    fn optional_trie_literal_extraction_crs_patterns() {
        let mut arena = RegArena::new();

        // Exact expansion on `(?:add(?:dat|tim)e|atan2?|ceil(?:ing)?)`.
        let r1 = parse_extended_regex(
            &mut arena,
            "(?:add(?:dat|tim)e|atan2?|ceil(?:ing)?)",
            PatternFlags::empty(),
        )
        .unwrap();
        let ext1 = extract_optional_trie_literals(&arena, r1, 16, 3).unwrap();
        assert!(ext1.exact);
        assert!(!ext1.caseless);
        assert_eq!(
            ext1.literals,
            vec![
                b"adddate".to_vec(),
                b"addtime".to_vec(),
                b"atan".to_vec(),
                b"atan2".to_vec(),
                b"ceil".to_vec(),
                b"ceiling".to_vec(),
            ]
        );

        // Prefix expansion on CRS SQLi pattern `\b(?:atan2?|ceil(?:ing)?|floor)\s*\(` (caseless).
        let r2 = parse_extended_regex(
            &mut arena,
            r"\b(?:atan2?|ceil(?:ing)?|floor)\s*\(",
            PatternFlags::CASELESS,
        )
        .unwrap();
        let ext2 = extract_optional_trie_literals(&arena, r2, 16, 4).unwrap();
        assert!(!ext2.exact);
        assert!(ext2.caseless);
        assert_eq!(
            ext2.literals,
            vec![
                b"atan".to_vec(),
                b"atan2".to_vec(),
                b"ceil".to_vec(),
                b"ceiling".to_vec(),
                b"floor".to_vec(),
            ]
        );
    }

    #[test]
    fn lnf_extraction_boolean_lookaround_and_hir_lowering() {
        let mut arena = RegArena::new();

        // Fixed LNF extraction: `(?<=abc)foo(?=def)` and single-byte negative `(?<!a)foo(?!b)`.
        let r_lnf =
            parse_extended_regex(&mut arena, "(?<=abc)foo(?=def)", PatternFlags::empty()).unwrap();
        let dec = extract_lnf(&mut arena, r_lnf).unwrap();
        assert_eq!(dec.prefix_lookbehind.as_ref().unwrap().reaches.len(), 3);
        assert!(!dec.prefix_lookbehind.as_ref().unwrap().negated);
        assert_eq!(dec.suffix_lookahead.as_ref().unwrap().reaches.len(), 3);
        assert!(!dec.suffix_lookahead.as_ref().unwrap().negated);

        let r_neg_lnf =
            parse_extended_regex(&mut arena, "(?<!a)foo(?!b)", PatternFlags::empty()).unwrap();
        let dec_neg = extract_lnf(&mut arena, r_neg_lnf).unwrap();
        assert!(dec_neg.prefix_lookbehind.as_ref().unwrap().negated);
        assert_eq!(
            dec_neg.prefix_lookbehind.as_ref().unwrap().reaches[0],
            CharReach::from_byte(b'a')
        );
        assert!(dec_neg.suffix_lookahead.as_ref().unwrap().negated);
        assert_eq!(
            dec_neg.suffix_lookahead.as_ref().unwrap().reaches[0],
            CharReach::from_byte(b'b')
        );

        // Variable-length negative lookaround lowered in block boolean mode (`ERE#` NLB-ELIM / NLA-ELIM).
        let r_var_look = parse_extended_regex(
            &mut arena,
            "(?<!admin_)login(?!_test)",
            PatternFlags::empty(),
        )
        .unwrap();
        let r_bool = lower_block_boolean_lookaround(&mut arena, r_var_look).unwrap();
        let dfa_bool = compile_eba_raw_dfa(&mut arena, r_bool, 100, true, 4096).unwrap();
        assert!(!simulate_raw_dfa(&dfa_bool, b"user_login_ok", true).is_empty());
        assert!(simulate_raw_dfa(&dfa_bool, b"admin_login_ok", true).is_empty());
        assert!(simulate_raw_dfa(&dfa_bool, b"user_login_test", true).is_empty());
        assert!(!simulate_raw_dfa(&dfa_bool, b"admin_login and user_login_ok", true).is_empty());

        // `lower_hir` with UTF-8 multi-byte Unicode character class.
        let hir = ParserBuilder::new().build().parse("你好[0-9]{2}").unwrap();
        let r_hir = lower_hir(&mut arena, &hir).unwrap();
        let dfa_hir = compile_eba_raw_dfa(&mut arena, r_hir, 100, false, 1024).unwrap();
        assert_eq!(
            simulate_raw_dfa(&dfa_hir, "xx你好42yy".as_bytes(), false),
            vec![10]
        );
    }

    #[test]
    fn parser_escapes_inline_flags_posix_classes_and_minterm_partition() {
        let mut arena = RegArena::new();

        // Inline flags `(?i:...)`, `(?-i:...)`, `\Q...\E`, `\&`, `\~`, `[&~]`, POSIX classes, `(?Rm:$)`.
        let dfa = compile_test_dfa(
            r"(?i:foo(?-i:Bar))[&~]\Q+*?\E[[:digit:]]{2}\x21(?Rm:$)",
            PatternFlags::empty(),
            false,
        );
        assert_eq!(simulate_raw_dfa(&dfa, b"xxFOOBar&+*?99!", false), vec![15]);
        assert_eq!(
            simulate_raw_dfa(&dfa, b"xxFOOBar~+*?07!\n", false),
            vec![15]
        );
        // `(?-i:Bar)` rejects lowercase `bar`:
        assert!(simulate_raw_dfa(&dfa, b"xxFOObar&+*?99!", false).is_empty());

        // Class edge cases: leading `]` and trailing `-` inside `[...]`.
        let dfa_cls = compile_test_dfa(r"\A[]a-]\z", PatternFlags::empty(), false);
        assert_eq!(simulate_raw_dfa(&dfa_cls, b"]", false), vec![1]);
        assert_eq!(simulate_raw_dfa(&dfa_cls, b"a", false), vec![1]);
        assert_eq!(simulate_raw_dfa(&dfa_cls, b"-", false), vec![1]);
        assert!(simulate_raw_dfa(&dfa_cls, b"b", false).is_empty());

        // Verify `build_minterm_byte_classes` produces the exact same ByteClassMap as `ByteClassMap::from_reaches`.
        let reaches = [
            CharReach::from_range(b'a', b'z'),
            CharReach::from_range(b'm', b'z'),
            CharReach::from_byte_caseless(b's'),
            CharReach::from_byte(b'\n'),
        ];
        assert_eq!(
            build_minterm_byte_classes(&reaches),
            ByteClassMap::from_reaches(&reaches)
        );
        assert_eq!(
            cmp_reach(&reaches[0], &reaches[1]),
            cmp_reach(&reaches[1], &reaches[0]).reverse()
        );

        // Empty language compiles to a 1-state dead RawDfa (`anchored_start = 0, unanchored_start = 0`),
        // and tight `state_limit` returns `EbaError::StateLimitExceeded`.
        let bot_id = parse_extended_regex(&mut arena, "abc&def", PatternFlags::empty()).unwrap();
        assert_eq!(bot_id, RegId::BOT);
        let dead_dfa = compile_eba_raw_dfa(&mut arena, bot_id, 1, false, 64).unwrap();
        assert_eq!(dead_dfa.anchored_start, 0);
        assert_eq!(dead_dfa.unanchored_start, 0);

        let long_id =
            parse_extended_regex(&mut arena, "abcdefghijklmnop", PatternFlags::empty()).unwrap();
        assert!(matches!(
            compile_eba_raw_dfa(&mut arena, long_id, 1, false, 4),
            Err(EbaError::StateLimitExceeded { limit: 4 })
        ));
    }
}
