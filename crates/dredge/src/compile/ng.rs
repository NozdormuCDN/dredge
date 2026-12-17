use crate::common::{CharReach, CompileError, ReportId, ReportManager};
use dredge_syntax::{ExprExt, ParsedRegex, PatternFlags, PatternId, SomMode};
use fixedbitset::FixedBitSet;
use regex_syntax::hir::{Class, Dot, Hir, HirKind, Look};
use regex_syntax::utf8::{Utf8Sequence, Utf8Sequences};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

pub const NG_START: usize = 0;
pub const NG_START_DS: usize = 1;
pub const NG_ACCEPT: usize = 2;
pub const NG_ACCEPT_EOD: usize = 3;
pub const NG_NUM_SPECIALS: usize = 4;

const ASSERT_START: u8 = 1 << 0;
const ASSERT_START_LF: u8 = 1 << 1;
const ASSERT_END: u8 = 1 << 2;
const ASSERT_END_LF: u8 = 1 << 3;
const ASSERT_END_Z: u8 = 1 << 4;
const ASSERT_WORD: u8 = 1 << 5;
const ASSERT_NOT_WORD: u8 = 1 << 6;

#[derive(Clone, Debug)]
pub struct NgVertex {
    pub reach: CharReach,
    pub succs: Vec<usize>,
    pub accept_reports: SmallVec<[ReportId; 2]>,
    pub eod_reports: SmallVec<[ReportId; 2]>,
    pub som_reset: bool,
    pub pinned: bool,
}

impl NgVertex {
    fn empty() -> Self {
        Self {
            reach: CharReach::empty(),
            succs: Vec::new(),
            accept_reports: SmallVec::new(),
            eod_reports: SmallVec::new(),
            som_reset: false,
            pinned: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgSymbolicChain {
    pub v0: usize,
    pub min_count: u32,
    pub max_count: u32,
}

#[derive(Clone, Debug)]
pub struct NgGraph {
    pub vertices: Vec<NgVertex>,
    pub chains: Vec<NgSymbolicChain>,
}

impl Default for NgGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl NgGraph {
    pub fn new() -> Self {
        let mut vertices = vec![NgVertex::empty(); NG_NUM_SPECIALS];
        vertices[NG_START_DS].reach = CharReach::all();
        vertices[NG_START_DS].succs.push(NG_START_DS);
        Self {
            vertices,
            chains: Vec::new(),
        }
    }

    pub fn add_vertex(&mut self, reach: CharReach) -> usize {
        let idx = self.vertices.len();
        self.vertices.push(NgVertex {
            reach,
            succs: Vec::new(),
            accept_reports: SmallVec::new(),
            eod_reports: SmallVec::new(),
            som_reset: false,
            pinned: false,
        });
        idx
    }

    pub fn add_edge(&mut self, from: usize, to: usize) {
        if !self.vertices[from].succs.contains(&to) {
            self.vertices[from].succs.push(to);
        }
    }

    pub fn add_accept_report(&mut self, v: usize, rep: ReportId) {
        if !self.vertices[v].accept_reports.contains(&rep) {
            self.vertices[v].accept_reports.push(rep);
        }
    }

    pub fn add_eod_report(&mut self, v: usize, rep: ReportId) {
        if !self.vertices[v].eod_reports.contains(&rep) {
            self.vertices[v].eod_reports.push(rep);
        }
    }

    pub fn matches_empty(&self) -> bool {
        !self.vertices[NG_START].accept_reports.is_empty()
            || !self.vertices[NG_START].eod_reports.is_empty()
            || !self.vertices[NG_START_DS].accept_reports.is_empty()
            || !self.vertices[NG_START_DS].eod_reports.is_empty()
    }

    pub fn has_reachable_accept(&self) -> bool {
        if self.matches_empty() {
            return true;
        }
        self.vertices
            .iter()
            .skip(NG_NUM_SPECIALS)
            .any(|v| !v.accept_reports.is_empty() || !v.eod_reports.is_empty())
    }
}

#[derive(Clone, Copy)]
enum RawNode {
    Eps,
    Byte(CharReach),
    Chain {
        reach: CharReach,
        min_count: u32,
        max_count: u32,
    },
}

fn try_hir_single_byte_reach(hir: &Hir) -> Option<CharReach> {
    match hir.kind() {
        HirKind::Literal(lit) if lit.0.len() == 1 => Some(CharReach::from_byte(lit.0[0])),
        HirKind::Class(Class::Bytes(bcls)) => {
            let mut r = CharReach::empty();
            for rng in bcls.ranges() {
                r |= CharReach::from_range(rng.start(), rng.end());
            }
            (!r.is_empty()).then_some(r)
        }
        HirKind::Class(Class::Unicode(ucls)) => {
            let mut r = CharReach::empty();
            for rng in ucls.ranges() {
                if rng.end() > '\x7F' {
                    return None;
                }
                r |= CharReach::from_range(rng.start() as u8, rng.end() as u8);
            }
            (!r.is_empty()).then_some(r)
        }
        HirKind::Capture(cap) => try_hir_single_byte_reach(&cap.sub),
        HirKind::Alternation(subs) if !subs.is_empty() => {
            let mut r = CharReach::empty();
            for s in subs {
                r |= try_hir_single_byte_reach(s)?;
            }
            (!r.is_empty()).then_some(r)
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RawEdge {
    to: usize,
    assert_mask: u8,
}

struct RawBuilder {
    nodes: Vec<RawNode>,
    edges: Vec<Vec<RawEdge>>,
}

impl RawBuilder {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn add_node(&mut self, node: RawNode) -> usize {
        let id = self.nodes.len();
        self.nodes.push(node);
        self.edges.push(Vec::new());
        id
    }

    fn add_edge(&mut self, from: usize, to: usize, assert_mask: u8) {
        self.edges[from].push(RawEdge { to, assert_mask });
    }

    fn build_hir(&mut self, hir: &Hir, id: PatternId) -> Result<(usize, usize), CompileError> {
        match hir.kind() {
            HirKind::Empty => {
                let s = self.add_node(RawNode::Eps);
                Ok((s, s))
            }
            HirKind::Literal(lit) => {
                if lit.0.is_empty() {
                    let s = self.add_node(RawNode::Eps);
                    return Ok((s, s));
                }
                let first = self.add_node(RawNode::Byte(CharReach::from_byte(lit.0[0])));
                let mut prev = first;
                for &b in &lit.0[1..] {
                    let cur = self.add_node(RawNode::Byte(CharReach::from_byte(b)));
                    self.add_edge(prev, cur, 0);
                    prev = cur;
                }
                Ok((first, prev))
            }
            HirKind::Class(cls) => match cls {
                Class::Bytes(bcls) => {
                    let mut reach = CharReach::empty();
                    for r in bcls.ranges() {
                        reach |= CharReach::from_range(r.start(), r.end());
                    }
                    if reach.is_empty() {
                        return Err(CompileError::VacuousImpossible { id });
                    }
                    let n = self.add_node(RawNode::Byte(reach));
                    Ok((n, n))
                }
                Class::Unicode(ucls) => {
                    let start = self.add_node(RawNode::Eps);
                    let end = self.add_node(RawNode::Eps);
                    let mut any = false;
                    for r in ucls.ranges() {
                        for seq in Utf8Sequences::new(r.start(), r.end()) {
                            any = true;
                            let (s_seq, e_seq) = self.build_utf8_seq(&seq);
                            self.add_edge(start, s_seq, 0);
                            self.add_edge(e_seq, end, 0);
                        }
                    }
                    if !any {
                        return Err(CompileError::VacuousImpossible { id });
                    }
                    Ok((start, end))
                }
            },
            HirKind::Look(look) => {
                let mask = match look {
                    Look::Start => ASSERT_START,
                    Look::StartLF | Look::StartCRLF => ASSERT_START_LF,
                    Look::End => ASSERT_END,
                    Look::EndLF => ASSERT_END_LF,
                    Look::EndCRLF => ASSERT_END_Z,
                    Look::WordAscii | Look::WordUnicode => ASSERT_WORD,
                    Look::WordAsciiNegate | Look::WordUnicodeNegate => ASSERT_NOT_WORD,
                    _ => {
                        return Err(CompileError::Unsupported {
                            id,
                            reason: "unsupported lookaround assertion",
                        });
                    }
                };
                let s = self.add_node(RawNode::Eps);
                let e = self.add_node(RawNode::Eps);
                self.add_edge(s, e, mask);
                Ok((s, e))
            }
            HirKind::Capture(cap) => self.build_hir(&cap.sub, id),
            HirKind::Concat(subs) => {
                if subs.is_empty() {
                    let s = self.add_node(RawNode::Eps);
                    return Ok((s, s));
                }
                let (first_s, mut prev_e) = self.build_hir(&subs[0], id)?;
                for sub in &subs[1..] {
                    let (s, e) = self.build_hir(sub, id)?;
                    self.add_edge(prev_e, s, 0);
                    prev_e = e;
                }
                Ok((first_s, prev_e))
            }
            HirKind::Alternation(subs) => {
                let start = self.add_node(RawNode::Eps);
                let end = self.add_node(RawNode::Eps);
                for sub in subs {
                    let (s, e) = self.build_hir(sub, id)?;
                    self.add_edge(start, s, 0);
                    self.add_edge(e, end, 0);
                }
                Ok((start, end))
            }
            HirKind::Repetition(rep) => {
                let start = self.add_node(RawNode::Eps);
                let end = self.add_node(RawNode::Eps);
                if rep.max == Some(0) {
                    self.add_edge(start, end, 0);
                    return Ok((start, end));
                }
                if rep.min > 4096 || rep.max.is_some_and(|m| m > 4096) {
                    if let Some(max_v) = rep.max
                        && max_v <= 65535
                        && rep.min <= max_v
                        && let Some(reach) = try_hir_single_byte_reach(&rep.sub)
                    {
                        // Boundary-peeling decomposition: `B · Chain(B, m_mid, max_v - 2) · B`
                        // isolates word-boundary and start/end assertions onto concrete outer Byte nodes.
                        if rep.min == 0 {
                            self.add_edge(start, end, 0);
                        }
                        if rep.min <= 1 {
                            let b1 = self.add_node(RawNode::Byte(reach));
                            self.add_edge(start, b1, 0);
                            self.add_edge(b1, end, 0);
                        }
                        if rep.min <= 2 {
                            let b2a = self.add_node(RawNode::Byte(reach));
                            let b2b = self.add_node(RawNode::Byte(reach));
                            self.add_edge(start, b2a, 0);
                            self.add_edge(b2a, b2b, 0);
                            self.add_edge(b2b, end, 0);
                        }
                        let m_mid = rep.min.saturating_sub(2).max(1);
                        let n_mid = max_v - 2;
                        let first_b = self.add_node(RawNode::Byte(reach));
                        let mid_c = self.add_node(RawNode::Chain {
                            reach,
                            min_count: m_mid,
                            max_count: n_mid,
                        });
                        let last_b = self.add_node(RawNode::Byte(reach));
                        self.add_edge(start, first_b, 0);
                        self.add_edge(first_b, mid_c, 0);
                        self.add_edge(mid_c, last_b, 0);
                        self.add_edge(last_b, end, 0);
                        return Ok((start, end));
                    }
                    return Err(CompileError::ResourceLimit {
                        id,
                        reason: "bounded repeat exceeds maximum unroll limit",
                    });
                }

                let mut cur = start;
                if rep.min == 0 {
                    match rep.max {
                        None => {
                            let (s, e) = self.build_hir(&rep.sub, id)?;
                            self.add_edge(start, end, 0);
                            self.add_edge(start, s, 0);
                            self.add_edge(e, s, 0);
                            self.add_edge(e, end, 0);
                            return Ok((start, end));
                        }
                        Some(max) => {
                            self.add_edge(start, end, 0);
                            for _ in 0..max {
                                let (s, e) = self.build_hir(&rep.sub, id)?;
                                self.add_edge(cur, s, 0);
                                self.add_edge(e, end, 0);
                                cur = e;
                            }
                            return Ok((start, end));
                        }
                    }
                }

                let mut last_req_start = start;
                for _ in 0..rep.min {
                    let (s, e) = self.build_hir(&rep.sub, id)?;
                    self.add_edge(cur, s, 0);
                    last_req_start = s;
                    cur = e;
                }

                match rep.max {
                    None => {
                        self.add_edge(cur, last_req_start, 0);
                        self.add_edge(cur, end, 0);
                    }
                    Some(max) if max == rep.min => {
                        self.add_edge(cur, end, 0);
                    }
                    Some(max) => {
                        self.add_edge(cur, end, 0);
                        for _ in rep.min..max {
                            let (s, e) = self.build_hir(&rep.sub, id)?;
                            self.add_edge(cur, s, 0);
                            self.add_edge(e, end, 0);
                            cur = e;
                        }
                    }
                }
                Ok((start, end))
            }
        }
    }

    fn build_utf8_seq(&mut self, seq: &Utf8Sequence) -> (usize, usize) {
        let ranges = seq.as_slice();
        let first = self.add_node(RawNode::Byte(CharReach::from_range(
            ranges[0].start,
            ranges[0].end,
        )));
        let mut prev = first;
        for r in &ranges[1..] {
            let cur = self.add_node(RawNode::Byte(CharReach::from_range(r.start, r.end)));
            self.add_edge(prev, cur, 0);
            prev = cur;
        }
        (first, prev)
    }

    fn eps_closure(&self, origin: usize, accept_raw: usize) -> Vec<(usize, u8)> {
        let mut visited: FxHashSet<(usize, u8)> = FxHashSet::default();
        let mut stack = vec![(origin, 0u8)];
        let mut targets: Vec<(usize, u8)> = Vec::new();

        while let Some((u, mask)) = stack.pop() {
            if !is_consistent_mask(mask) || !visited.insert((u, mask)) {
                continue;
            }
            if u == accept_raw {
                targets.push((accept_raw, mask));
            }
            for &edge in &self.edges[u] {
                let next_mask = mask | edge.assert_mask;
                if !is_consistent_mask(next_mask) {
                    continue;
                }
                match self.nodes[edge.to] {
                    RawNode::Eps => stack.push((edge.to, next_mask)),
                    RawNode::Byte(_) | RawNode::Chain { .. } => targets.push((edge.to, next_mask)),
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();
        targets
    }
}

fn is_consistent_mask(mask: u8) -> bool {
    !((mask & ASSERT_WORD) != 0 && (mask & ASSERT_NOT_WORD) != 0)
}

fn ascii_word_reach() -> CharReach {
    let mut r = CharReach::from_range(b'0', b'9');
    r |= CharReach::from_range(b'A', b'Z');
    r |= CharReach::from_range(b'a', b'z');
    r.set(b'_');
    r
}

pub fn build_pattern_graph(
    parsed: &ParsedRegex,
    ext: Option<ExprExt>,
    rm: &mut ReportManager,
) -> Result<NgGraph, CompileError> {
    let flags = parsed.effective_flags;
    let som = if flags.contains(PatternFlags::SOM_LEFTMOST) {
        SomMode::Leftmost
    } else {
        SomMode::None
    };
    let base_report = rm.register_external(parsed.id, flags, ext, som);
    let mut minus_one_report: Option<ReportId> = None;
    let get_minus_one = |slot: &mut Option<ReportId>, rm: &mut ReportManager| -> ReportId {
        if let Some(r) = *slot {
            r
        } else {
            let r = rm.register_adjusted(base_report, -1);
            *slot = Some(r);
            r
        }
    };

    let mut raw = RawBuilder::new();
    let raw_start = raw.add_node(RawNode::Eps);
    let raw_accept = raw.add_node(RawNode::Eps);
    let (body_start, body_end) = raw.build_hir(&parsed.hir, parsed.id)?;
    raw.add_edge(raw_start, body_start, 0);
    raw.add_edge(body_end, raw_accept, 0);

    let word_reach = ascii_word_reach();
    let non_word_reach = !word_reach;

    let mut ng = NgGraph::new();
    let mut raw_byte_nodes: Vec<usize> = Vec::new();
    for (idx, node) in raw.nodes.iter().enumerate() {
        if matches!(node, RawNode::Byte(_) | RawNode::Chain { .. }) {
            if matches!(node, RawNode::Chain { .. }) && som != SomMode::None {
                return Err(CompileError::ResourceLimit {
                    id: parsed.id,
                    reason: "bounded repeat exceeds maximum unroll limit",
                });
            }
            raw_byte_nodes.push(idx);
        }
    }

    let mut needs_word_split = vec![false; raw.nodes.len()];
    let start_targets = raw.eps_closure(raw_start, raw_accept);
    for &(tgt, mask) in &start_targets {
        if (mask & (ASSERT_WORD | ASSERT_NOT_WORD)) != 0 && tgt != raw_accept {
            needs_word_split[tgt] = true;
        }
    }
    let mut closures: FxHashMap<usize, Vec<(usize, u8)>> = FxHashMap::default();
    for &bnode in &raw_byte_nodes {
        let cl = raw.eps_closure(bnode, raw_accept);
        for &(tgt, mask) in &cl {
            if (mask & (ASSERT_WORD | ASSERT_NOT_WORD)) != 0 {
                needs_word_split[bnode] = true;
                if tgt != raw_accept {
                    needs_word_split[tgt] = true;
                }
            }
        }
        closures.insert(bnode, cl);
    }

    #[derive(Clone, Copy)]
    struct MappedState {
        word_v: Option<usize>,
        non_word_v: Option<usize>,
        full_v: Option<usize>,
    }

    let mut mapped: FxHashMap<usize, MappedState> = FxHashMap::default();
    for &bnode in &raw_byte_nodes {
        let (reach, chain_spec) = match raw.nodes[bnode] {
            RawNode::Byte(r) => (r, None),
            RawNode::Chain {
                reach: r,
                min_count,
                max_count,
            } => (r, Some((min_count, max_count))),
            RawNode::Eps => unreachable!(),
        };
        if needs_word_split[bnode] && chain_spec.is_none() {
            let rw = reach & word_reach;
            let rnw = reach & non_word_reach;
            let word_v = (!rw.is_empty()).then(|| ng.add_vertex(rw));
            let non_word_v = (!rnw.is_empty()).then(|| ng.add_vertex(rnw));
            mapped.insert(
                bnode,
                MappedState {
                    word_v,
                    non_word_v,
                    full_v: None,
                },
            );
        } else {
            let v = ng.add_vertex(reach);
            if let Some((min_count, max_count)) = chain_spec {
                ng.vertices[v].pinned = true;
                ng.chains.push(NgSymbolicChain {
                    v0: v,
                    min_count,
                    max_count,
                });
            }
            mapped.insert(
                bnode,
                MappedState {
                    word_v: None,
                    non_word_v: None,
                    full_v: Some(v),
                },
            );
        }
    }

    let all_variants = |ms: MappedState| -> SmallVec<[usize; 2]> {
        let mut out = SmallVec::new();
        if let Some(v) = ms.full_v {
            out.push(v);
        }
        if let Some(v) = ms.word_v {
            out.push(v);
        }
        if let Some(v) = ms.non_word_v {
            out.push(v);
        }
        out
    };

    let mut start_lf_nl_vertex: Option<usize> = None;

    for &(tgt, mask) in &start_targets {
        if tgt == raw_accept {
            if (mask & ASSERT_WORD) != 0 {
                continue;
            }
            if !flags.contains(PatternFlags::ALLOWEMPTY) {
                return Err(CompileError::MatchesEmpty { id: parsed.id });
            }
            let end_flags = mask & (ASSERT_END | ASSERT_END_Z | ASSERT_END_LF);
            if end_flags != 0 {
                let mut attach_start_end = |ng: &mut NgGraph, src_v: usize| {
                    ng.add_eod_report(src_v, base_report);
                    if end_flags == ASSERT_END_Z || end_flags == ASSERT_END_LF {
                        let nl = ng.add_vertex(CharReach::from_byte(b'\n'));
                        ng.vertices[nl].pinned = true;
                        ng.add_edge(src_v, nl);
                        let adj = get_minus_one(&mut minus_one_report, rm);
                        if end_flags == ASSERT_END_Z {
                            ng.add_eod_report(nl, adj);
                        } else {
                            ng.add_accept_report(nl, adj);
                        }
                    }
                };
                if (mask & ASSERT_START) != 0 {
                    attach_start_end(&mut ng, NG_START);
                } else if (mask & ASSERT_START_LF) != 0 {
                    attach_start_end(&mut ng, NG_START);
                    let nl_v = *start_lf_nl_vertex.get_or_insert_with(|| {
                        let v = ng.add_vertex(CharReach::from_byte(b'\n'));
                        ng.vertices[v].som_reset = true;
                        ng.vertices[v].pinned = true;
                        ng.add_edge(NG_START_DS, v);
                        v
                    });
                    attach_start_end(&mut ng, nl_v);
                } else {
                    attach_start_end(&mut ng, NG_START);
                    attach_start_end(&mut ng, NG_START_DS);
                }
            } else if (mask & ASSERT_START) != 0 {
                ng.add_accept_report(NG_START, base_report);
            } else if (mask & ASSERT_START_LF) != 0 {
                ng.add_accept_report(NG_START, base_report);
                let nl_v = *start_lf_nl_vertex.get_or_insert_with(|| {
                    let v = ng.add_vertex(CharReach::from_byte(b'\n'));
                    ng.vertices[v].som_reset = true;
                    ng.vertices[v].pinned = true;
                    ng.add_edge(NG_START_DS, v);
                    v
                });
                ng.add_accept_report(nl_v, base_report);
            } else {
                ng.add_accept_report(NG_START_DS, base_report);
            }
            continue;
        }

        if (mask & (ASSERT_END | ASSERT_END_LF | ASSERT_END_Z)) != 0 {
            continue;
        }

        let ms = mapped[&tgt];
        let connect_from_non_word = |ng: &mut NgGraph, src: usize| {
            if (mask & ASSERT_WORD) != 0 {
                if let Some(vw) = ms.word_v {
                    ng.add_edge(src, vw);
                }
            } else if (mask & ASSERT_NOT_WORD) != 0 {
                if let Some(vnw) = ms.non_word_v {
                    ng.add_edge(src, vnw);
                }
            } else {
                for v in all_variants(ms) {
                    ng.add_edge(src, v);
                }
            }
        };

        if (mask & ASSERT_START) != 0 {
            connect_from_non_word(&mut ng, NG_START);
        } else if (mask & ASSERT_START_LF) != 0 {
            connect_from_non_word(&mut ng, NG_START);
            let nl_v = *start_lf_nl_vertex.get_or_insert_with(|| {
                let v = ng.add_vertex(CharReach::from_byte(b'\n'));
                ng.vertices[v].som_reset = true;
                ng.vertices[v].pinned = true;
                ng.add_edge(NG_START_DS, v);
                v
            });
            connect_from_non_word(&mut ng, nl_v);
        } else if (mask & (ASSERT_WORD | ASSERT_NOT_WORD)) != 0 {
            connect_from_non_word(&mut ng, NG_START);
            let prev_w = ng.add_vertex(word_reach);
            let prev_nw = ng.add_vertex(non_word_reach);
            ng.vertices[prev_w].som_reset = true;
            ng.vertices[prev_nw].som_reset = true;
            ng.vertices[prev_w].pinned = true;
            ng.vertices[prev_nw].pinned = true;
            ng.add_edge(NG_START_DS, prev_w);
            ng.add_edge(NG_START_DS, prev_nw);
            if (mask & ASSERT_WORD) != 0 {
                if let Some(vnw) = ms.non_word_v {
                    ng.add_edge(prev_w, vnw);
                }
                if let Some(vw) = ms.word_v {
                    ng.add_edge(prev_nw, vw);
                }
            } else {
                if let Some(vw) = ms.word_v {
                    ng.add_edge(prev_w, vw);
                }
                if let Some(vnw) = ms.non_word_v {
                    ng.add_edge(prev_nw, vnw);
                }
            }
        } else {
            for v in all_variants(ms) {
                ng.add_edge(NG_START_DS, v);
            }
        }
    }

    for &bnode in &raw_byte_nodes {
        let src_ms = mapped[&bnode];
        let cl = &closures[&bnode];

        for &(tgt, mask) in cl {
            if (mask & ASSERT_START) != 0 {
                continue;
            }
            if (mask & ASSERT_START_LF) != 0 {
                let src_reach = match raw.nodes[bnode] {
                    RawNode::Byte(r) | RawNode::Chain { reach: r, .. } => r,
                    RawNode::Eps => unreachable!(),
                };
                if !src_reach.contains(b'\n') {
                    continue;
                }
            }

            if tgt == raw_accept {
                let attach_accept = |ng: &mut NgGraph,
                                     u: usize,
                                     u_is_word: Option<bool>,
                                     slot: &mut Option<ReportId>,
                                     rm: &mut ReportManager| {
                    let end_flags = mask & (ASSERT_END | ASSERT_END_LF | ASSERT_END_Z);
                    let word_flags = mask & (ASSERT_WORD | ASSERT_NOT_WORD);

                    if word_flags == 0 {
                        if end_flags == 0 {
                            ng.add_accept_report(u, base_report);
                        } else if end_flags == ASSERT_END {
                            ng.add_eod_report(u, base_report);
                        } else if end_flags == ASSERT_END_Z {
                            ng.add_eod_report(u, base_report);
                            let nl = ng.add_vertex(CharReach::from_byte(b'\n'));
                            ng.vertices[nl].pinned = true;
                            ng.add_edge(u, nl);
                            let adj = get_minus_one(slot, rm);
                            ng.add_eod_report(nl, adj);
                        } else if end_flags == ASSERT_END_LF {
                            ng.add_eod_report(u, base_report);
                            let nl = ng.add_vertex(CharReach::from_byte(b'\n'));
                            ng.vertices[nl].pinned = true;
                            ng.add_edge(u, nl);
                            let adj = get_minus_one(slot, rm);
                            ng.add_accept_report(nl, adj);
                        }
                    } else {
                        let is_w = u_is_word.expect("word split required");
                        let want_next_word = if (mask & ASSERT_WORD) != 0 {
                            !is_w
                        } else {
                            is_w
                        };
                        let eod_matches = !want_next_word;

                        if end_flags == ASSERT_END {
                            if eod_matches {
                                ng.add_eod_report(u, base_report);
                            }
                        } else if end_flags == ASSERT_END_Z {
                            if eod_matches {
                                ng.add_eod_report(u, base_report);
                                let nl = ng.add_vertex(CharReach::from_byte(b'\n'));
                                ng.vertices[nl].pinned = true;
                                ng.add_edge(u, nl);
                                let adj = get_minus_one(slot, rm);
                                ng.add_eod_report(nl, adj);
                            }
                        } else if end_flags == ASSERT_END_LF {
                            if eod_matches {
                                ng.add_eod_report(u, base_report);
                                let nl = ng.add_vertex(CharReach::from_byte(b'\n'));
                                ng.vertices[nl].pinned = true;
                                ng.add_edge(u, nl);
                                let adj = get_minus_one(slot, rm);
                                ng.add_accept_report(nl, adj);
                            }
                        } else {
                            if eod_matches {
                                ng.add_eod_report(u, base_report);
                            }
                            let la_reach = if want_next_word {
                                word_reach
                            } else {
                                non_word_reach
                            };
                            let la_v = ng.add_vertex(la_reach);
                            ng.vertices[la_v].pinned = true;
                            ng.add_edge(u, la_v);
                            let adj = get_minus_one(slot, rm);
                            ng.add_accept_report(la_v, adj);
                        }
                    }
                };

                if let Some(fv) = src_ms.full_v {
                    attach_accept(&mut ng, fv, None, &mut minus_one_report, rm);
                } else {
                    if let Some(vw) = src_ms.word_v {
                        attach_accept(&mut ng, vw, Some(true), &mut minus_one_report, rm);
                    }
                    if let Some(vnw) = src_ms.non_word_v {
                        attach_accept(&mut ng, vnw, Some(false), &mut minus_one_report, rm);
                    }
                }
                continue;
            }

            if (mask & (ASSERT_END | ASSERT_END_LF | ASSERT_END_Z)) != 0 {
                continue;
            }

            let dst_ms = mapped[&tgt];
            if (mask & ASSERT_WORD) != 0 {
                if let (Some(uw), Some(vnw)) = (src_ms.word_v, dst_ms.non_word_v) {
                    ng.add_edge(uw, vnw);
                }
                if let (Some(unw), Some(vw)) = (src_ms.non_word_v, dst_ms.word_v) {
                    ng.add_edge(unw, vw);
                }
            } else if (mask & ASSERT_NOT_WORD) != 0 {
                if let (Some(uw), Some(vw)) = (src_ms.word_v, dst_ms.word_v) {
                    ng.add_edge(uw, vw);
                }
                if let (Some(unw), Some(vnw)) = (src_ms.non_word_v, dst_ms.non_word_v) {
                    ng.add_edge(unw, vnw);
                }
            } else {
                for u in all_variants(src_ms) {
                    for v in all_variants(dst_ms) {
                        ng.add_edge(u, v);
                    }
                }
            }
        }
    }

    reduce_graph(&mut ng);

    if !ng.chains.is_empty() && !crate::nfa::csa::can_compile_symbolic_chains(&ng) {
        return Err(CompileError::ResourceLimit {
            id: parsed.id,
            reason: "bounded repeat exceeds maximum unroll limit",
        });
    }

    if !ng.has_reachable_accept() {
        return Err(CompileError::VacuousImpossible { id: parsed.id });
    }
    let _ = Dot::AnyByte;
    Ok(ng)
}

pub fn merge_graphs(graphs: &[NgGraph]) -> NgGraph {
    let mut merged = NgGraph::new();
    for g in graphs {
        merged.vertices[NG_START]
            .accept_reports
            .extend(g.vertices[NG_START].accept_reports.iter().copied());
        merged.vertices[NG_START]
            .eod_reports
            .extend(g.vertices[NG_START].eod_reports.iter().copied());
        merged.vertices[NG_START_DS]
            .accept_reports
            .extend(g.vertices[NG_START_DS].accept_reports.iter().copied());
        merged.vertices[NG_START_DS]
            .eod_reports
            .extend(g.vertices[NG_START_DS].eod_reports.iter().copied());

        let base = merged.vertices.len();
        let map_v = |v: usize| -> usize {
            if v < NG_NUM_SPECIALS {
                v
            } else {
                base + (v - NG_NUM_SPECIALS)
            }
        };
        for v in g.vertices.iter().skip(NG_NUM_SPECIALS) {
            merged.vertices.push(NgVertex {
                reach: v.reach,
                succs: v.succs.iter().map(|&s| map_v(s)).collect(),
                accept_reports: v.accept_reports.clone(),
                eod_reports: v.eod_reports.clone(),
                som_reset: v.som_reset,
                pinned: v.pinned,
            });
        }
        for &s in &g.vertices[NG_START].succs {
            merged.add_edge(NG_START, map_v(s));
        }
        for &s in &g.vertices[NG_START_DS].succs {
            if s != NG_START_DS {
                merged.add_edge(NG_START_DS, map_v(s));
            }
        }
        for c in &g.chains {
            merged.chains.push(NgSymbolicChain {
                v0: map_v(c.v0),
                min_count: c.min_count,
                max_count: c.max_count,
            });
        }
    }
    reduce_graph(&mut merged);
    merged
}

pub fn reduce_graph(ng: &mut NgGraph) {
    let n = ng.vertices.len();
    if n <= NG_NUM_SPECIALS {
        return;
    }

    let mut fwd = FixedBitSet::with_capacity(n);
    let mut stack = vec![NG_START, NG_START_DS];
    fwd.insert(NG_START);
    fwd.insert(NG_START_DS);
    while let Some(u) = stack.pop() {
        for &v in &ng.vertices[u].succs {
            if !fwd.contains(v) {
                fwd.insert(v);
                stack.push(v);
            }
        }
    }

    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, vert) in ng.vertices.iter().enumerate() {
        for &v in &vert.succs {
            rev_adj[v].push(u);
        }
    }

    let mut bwd = FixedBitSet::with_capacity(n);
    for (u, vert) in ng.vertices.iter().enumerate() {
        if !vert.accept_reports.is_empty() || !vert.eod_reports.is_empty() {
            bwd.insert(u);
            stack.push(u);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &rev_adj[u] {
            if !bwd.contains(p) {
                bwd.insert(p);
                stack.push(p);
            }
        }
    }

    let mut remap = vec![usize::MAX; n];
    let mut new_verts = Vec::with_capacity(n);
    for sp in 0..NG_NUM_SPECIALS {
        remap[sp] = sp;
        new_verts.push(NgVertex {
            reach: ng.vertices[sp].reach,
            succs: Vec::new(),
            accept_reports: ng.vertices[sp].accept_reports.clone(),
            eod_reports: ng.vertices[sp].eod_reports.clone(),
            som_reset: ng.vertices[sp].som_reset,
            pinned: ng.vertices[sp].pinned,
        });
    }

    for u in NG_NUM_SPECIALS..n {
        if fwd.contains(u) && bwd.contains(u) && !ng.vertices[u].reach.is_empty() {
            remap[u] = new_verts.len();
            new_verts.push(NgVertex {
                reach: ng.vertices[u].reach,
                succs: Vec::new(),
                accept_reports: ng.vertices[u].accept_reports.clone(),
                eod_reports: ng.vertices[u].eod_reports.clone(),
                som_reset: ng.vertices[u].som_reset,
                pinned: ng.vertices[u].pinned,
            });
        }
    }

    for (old_u, vert) in ng.vertices.iter().enumerate() {
        let nu = remap[old_u];
        if nu == usize::MAX {
            continue;
        }
        for &old_v in &vert.succs {
            let nv = remap[old_v];
            if nv != usize::MAX && !new_verts[nu].succs.contains(&nv) {
                new_verts[nu].succs.push(nv);
            }
        }
        new_verts[nu].succs.sort_unstable();
        new_verts[nu].accept_reports.sort_unstable();
        new_verts[nu].eod_reports.sort_unstable();
    }

    ng.vertices = new_verts;
    ng.chains.retain_mut(|c| {
        let nv = remap[c.v0];
        if nv == usize::MAX {
            false
        } else {
            c.v0 = nv;
            true
        }
    });

    loop {
        let cur_n = ng.vertices.len();
        let mut is_chain_v = vec![false; cur_n];
        for c in &ng.chains {
            if c.v0 < cur_n {
                is_chain_v[c.v0] = true;
            }
        }
        let mut sig_map: FxHashMap<
            (
                CharReach,
                Vec<usize>,
                SmallVec<[ReportId; 2]>,
                SmallVec<[ReportId; 2]>,
                bool,
                bool,
            ),
            usize,
        > = FxHashMap::default();
        let mut merge_to: Vec<usize> = (0..cur_n).collect();
        let mut merged_any = false;

        for u in NG_NUM_SPECIALS..cur_n {
            let has_self = ng.vertices[u].succs.contains(&u);
            if has_self || is_chain_v[u] {
                continue;
            }
            let key = (
                ng.vertices[u].reach,
                ng.vertices[u].succs.clone(),
                ng.vertices[u].accept_reports.clone(),
                ng.vertices[u].eod_reports.clone(),
                ng.vertices[u].som_reset,
                ng.vertices[u].pinned,
            );
            if let Some(&canon) = sig_map.get(&key) {
                merge_to[u] = canon;
                merged_any = true;
            } else {
                sig_map.insert(key, u);
            }
        }

        if !merged_any {
            break;
        }

        let mut compact_remap = vec![usize::MAX; cur_n];
        let mut compacted = Vec::with_capacity(cur_n);
        for u in 0..cur_n {
            if merge_to[u] == u {
                compact_remap[u] = compacted.len();
                compacted.push(ng.vertices[u].clone());
            }
        }
        for u in 0..cur_n {
            if merge_to[u] != u {
                compact_remap[u] = compact_remap[merge_to[u]];
            }
        }
        for v in &mut compacted {
            for s in &mut v.succs {
                *s = compact_remap[*s];
            }
            v.succs.sort_unstable();
            v.succs.dedup();
        }
        ng.vertices = compacted;
        for c in &mut ng.chains {
            c.v0 = compact_remap[c.v0];
        }
    }
}
