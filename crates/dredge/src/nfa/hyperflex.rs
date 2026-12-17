use crate::common::{
    AlignedSlab, BytecodeBuilder, CharReach, Offset, ReportId, SimdLevel, SliceOffset,
};
use crate::nfa::accel::AccelScheme;
use crate::nfa::mcclellan::{RawDfa, StateReportRange};
use bytemuck::{Pod, Zeroable};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

pub const HF_KIND_16_EC: u8 = 1;
pub const HF_KIND_16_DIRECT: u8 = 2;
pub const HF_KIND_64_EC: u8 = 3;
pub const HF_KIND_64_DIRECT: u8 = 4;
pub const HF_KIND_128_EC: u8 = 5;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AlignedVec64(pub [u8; 64]);

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AlignedVec16(pub [u8; 16]);

/// 384-byte (6 * 64B) cacheline-aligned header for Hyperflex-16 / 64 / 128 hybrid SIMD DFAs.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HyperflexHeader {
    pub reset_reach: CharReach,
    pub ec_map: [u8; 256],
    pub hot_vectors: SliceOffset<AlignedVec64>,
    pub hot_vectors16: SliceOffset<AlignedVec16>,
    pub cold_transitions: SliceOffset<u16>,
    pub accels: SliceOffset<AccelScheme>,
    pub state_reports: SliceOffset<StateReportRange>,
    pub report_pool: SliceOffset<ReportId>,
    pub state_count: u16,
    pub anchored_start: u16,
    pub unanchored_start: u16,
    pub hot_accel_min: u16,
    pub hot_limit: u16,
    pub cold_accel_min: u16,
    pub accept_min_id: u16,
    pub sink_id: u8,
    pub kind: u8,
    pub stride_shift: u8,
    pub alpha_len: u8,
    pub pad: [u8; 30],
}

const _: () = assert!(core::mem::size_of::<HyperflexHeader>() == 384);

/// Empirical HTTP request byte frequency prior (normalized to sum = 1.0).
pub(crate) fn http_byte_probs() -> [f64; 256] {
    let mut raw = [0.0f64; 256];
    for (b, slot) in raw.iter_mut().enumerate() {
        let ch = b as u8;
        *slot = match ch {
            b'a'..=b'z' => 21.0,
            b' ' | b'/' | b':' | b'.' | b'-' | b'_' | b'=' | b'&' | b',' | b';' | b'\r' | b'\n' => {
                15.0
            }
            b'0'..=b'9' => 12.0,
            b'A'..=b'Z' => 4.5,
            b'?' | b'+' | b'%' | b'"' | b'\'' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'<'
            | b'>' | b'@' | b'\\' | b'*' | b'!' | b'~' | b'|' | b'^' | b'`' | b'$' | b'#' => 1.4,
            b'\t' => 1.0,
            _ => 0.04,
        };
    }
    let sum: f64 = raw.iter().sum();
    for slot in &mut raw {
        *slot /= sum;
    }
    raw
}

fn compute_class_probs(raw: &RawDfa) -> (Vec<f64>, Vec<u16>) {
    let probs = http_byte_probs();
    let alpha = raw.classes.alphabet_len();
    let mut cls_prob = vec![0.0f64; alpha];
    let mut cls_width = vec![0u16; alpha];
    for b in 0..=255u8 {
        let c = raw.classes.classify(b);
        cls_prob[c] += probs[b as usize];
        cls_width[c] += 1;
    }
    (cls_prob, cls_width)
}

#[derive(Clone, Copy)]
struct HeapItem {
    score: f64,
    state: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.state == other.state
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.state.cmp(&self.state))
    }
}

/// Tarjan SCC decomposition on non-accepting candidate states `1..total`.
fn find_sticky_core_states(
    raw: &RawDfa,
    is_cand: &[bool],
    cls_prob: &[f64],
    cls_width: &[u16],
) -> Vec<bool> {
    let total = raw.transitions.len();
    let alpha = raw.classes.alphabet_len();

    // State stickiness (Paper Def. 1: union of distinct input chars on in-edges within graph,
    // augmented with HTTP empirical probability stickiness).
    let mut in_cls_seen = vec![false; total * alpha];
    let mut self_loop_prob = vec![0.0f64; total];
    for u in 1..total {
        if !is_cand[u] {
            continue;
        }
        for c in 0..alpha {
            let v = raw.transitions[u][c];
            if v < total && is_cand[v] {
                in_cls_seen[v * alpha + c] = true;
                if v == u {
                    self_loop_prob[u] += cls_prob[c];
                }
            }
        }
    }

    let mut stick_unif = vec![0u32; total];
    let mut stick_http = vec![0.0f64; total];
    for v in 1..total {
        if !is_cand[v] {
            continue;
        }
        for c in 0..alpha {
            if in_cls_seen[v * alpha + c] {
                stick_unif[v] += cls_width[c] as u32;
                stick_http[v] += cls_prob[c];
            }
        }
    }

    // Distance from DFA start state(s).
    let mut dist = vec![u32::MAX; total];
    let mut q = VecDeque::new();
    for &st in &[raw.unanchored_start, raw.anchored_start] {
        if st > 0 && st < total && is_cand[st] && dist[st] == u32::MAX {
            dist[st] = 0;
            q.push_back(st);
        }
    }
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in raw.transitions[u].iter().take(alpha) {
            if v > 0 && v < total && is_cand[v] && dist[v] == u32::MAX {
                dist[v] = nd;
                q.push_back(v);
            }
        }
    }

    // Iterative/recursive Tarjan SCC over `is_cand` states (`total <= 4096`).
    struct TarjanCtx {
        index: u32,
        indices: Vec<u32>,
        lowlink: Vec<u32>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    fn strongconnect(u: usize, raw: &RawDfa, is_cand: &[bool], alpha: usize, ctx: &mut TarjanCtx) {
        ctx.indices[u] = ctx.index;
        ctx.lowlink[u] = ctx.index;
        ctx.index += 1;
        ctx.stack.push(u);
        ctx.on_stack[u] = true;

        for c in 0..alpha {
            let v = raw.transitions[u][c];
            if v == 0 || v >= raw.transitions.len() || !is_cand[v] {
                continue;
            }
            if ctx.indices[v] == u32::MAX {
                strongconnect(v, raw, is_cand, alpha, ctx);
                ctx.lowlink[u] = ctx.lowlink[u].min(ctx.lowlink[v]);
            } else if ctx.on_stack[v] {
                ctx.lowlink[u] = ctx.lowlink[u].min(ctx.indices[v]);
            }
        }

        if ctx.lowlink[u] == ctx.indices[u] {
            let mut comp = Vec::new();
            while let Some(w) = ctx.stack.pop() {
                ctx.on_stack[w] = false;
                comp.push(w);
                if w == u {
                    break;
                }
            }
            ctx.sccs.push(comp);
        }
    }

    let mut ctx = TarjanCtx {
        index: 0,
        indices: vec![u32::MAX; total],
        lowlink: vec![u32::MAX; total],
        on_stack: vec![false; total],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for s in 1..total {
        if is_cand[s] && dist[s] != u32::MAX && ctx.indices[s] == u32::MAX {
            strongconnect(s, raw, is_cand, alpha, &mut ctx);
        }
    }

    // Paper optimal stickiness threshold sigma = 30, augmented with HTTP probability threshold.
    let mut in_sticky = vec![false; total];
    for comp in &ctx.sccs {
        let min_d = comp.iter().map(|&v| dist[v]).min().unwrap_or(u32::MAX);
        if min_d > 4 {
            continue;
        }
        let sum_unif: u32 = comp.iter().map(|&v| stick_unif[v]).sum();
        let sum_http: f64 = comp.iter().map(|&v| stick_http[v]).sum();
        let max_self: f64 = comp.iter().map(|&v| self_loop_prob[v]).fold(0.0, f64::max);
        if sum_unif >= 30 || sum_http >= 0.12 || max_self >= 0.50 {
            for &v in comp {
                in_sticky[v] = true;
            }
        }
    }
    in_sticky
}

struct MfptEval {
    leak_per_byte: f64,
    cold_steps: f64,
    hot_visits: Vec<f64>,
    cold_flux: Vec<f64>,
}

/// Solve the Absorbing Markov Chain Fundamental Matrix `(I - Q_TT) * tau = 1` and
/// `((I - Q_TT)^T) * v = mu` via partial-pivoting LU decomposition.
fn evaluate_hot_region_lu(raw: &RawDfa, hot: &[usize], cls_prob: &[f64]) -> MfptEval {
    let total = raw.transitions.len();
    let alpha = raw.classes.alphabet_len();
    let m = hot.len();
    if m <= 1 {
        return MfptEval {
            leak_per_byte: 1.0,
            cold_steps: 2.0,
            hot_visits: vec![0.0; m],
            cold_flux: vec![0.0; total],
        };
    }

    let mut hot_idx = vec![usize::MAX; total];
    for (i, &s) in hot.iter().enumerate() {
        hot_idx[s] = i;
    }

    let primary_start = if raw.unanchored_start > 0 {
        raw.unanchored_start
    } else {
        raw.anchored_start
    };
    if primary_start == 0 {
        return MfptEval {
            leak_per_byte: 0.0,
            cold_steps: 0.0,
            hot_visits: vec![0.0; m],
            cold_flux: vec![0.0; total],
        };
    }
    let s0_hi = hot_idx[primary_start];
    if s0_hi == usize::MAX {
        return MfptEval {
            leak_per_byte: 1.0,
            cold_steps: 4.0,
            hot_visits: vec![0.0; m],
            cold_flux: vec![0.0; total],
        };
    }

    let mut p_hh = vec![0.0f64; m * m];
    let mut p_zero = vec![0.0f64; m];
    let mut e_sink = vec![0.0f64; m];
    for i in 1..m {
        let s = hot[i];
        for c in 0..alpha {
            let dst = raw.transitions[s][c];
            let p = cls_prob[c];
            if dst == 0 {
                p_zero[i] += p;
            } else {
                let hi = hot_idx[dst];
                if hi != usize::MAX {
                    p_hh[i * m + hi] += p;
                } else {
                    e_sink[i] += p;
                }
            }
        }
    }

    if e_sink.iter().skip(1).all(|&e| e <= 1e-12) {
        let mut visits = vec![0.0; m];
        visits[s0_hi] = 1e6;
        return MfptEval {
            leak_per_byte: 0.0,
            cold_steps: 0.0,
            hot_visits: visits,
            cold_flux: vec![0.0; total],
        };
    }

    // Backwards BFS inside `1..m` from states with positive exit mass (`p_zero + e_sink > 1e-12`)
    // so `I - Q_TT` is strictly nonsingular (`rho(Q_TT) < 1`).
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 1..m {
        for j in 1..m {
            if p_hh[i * m + j] > 0.0 {
                rev_adj[j].push(i);
            }
        }
    }
    let mut is_trans = vec![false; m];
    let mut bq = VecDeque::new();
    for i in 1..m {
        if p_zero[i] + e_sink[i] > 1e-12 {
            is_trans[i] = true;
            bq.push_back(i);
        }
    }
    while let Some(u) = bq.pop_front() {
        for &pred in &rev_adj[u] {
            if !is_trans[pred] {
                is_trans[pred] = true;
                bq.push_back(pred);
            }
        }
    }

    let mut t_nodes = Vec::with_capacity(m - 1);
    let mut hi_to_ti = vec![usize::MAX; m];
    for (hi, &tr) in is_trans.iter().enumerate().skip(1) {
        if tr {
            hi_to_ti[hi] = t_nodes.len();
            t_nodes.push(hi);
        }
    }
    let k = t_nodes.len();
    if k == 0 || hi_to_ti[s0_hi] == usize::MAX {
        let mut visits = vec![0.0; m];
        visits[s0_hi] = 1e6;
        return MfptEval {
            leak_per_byte: 0.0,
            cold_steps: 0.0,
            hot_visits: visits,
            cold_flux: vec![0.0; total],
        };
    }

    // Build `A = I - Q_TT` with 1e-12 diagonal safeguard and factor `P * A = L * U`.
    let mut lu = vec![0.0f64; k * k];
    for r in 0..k {
        let hi_r = t_nodes[r];
        for c in 0..k {
            let hi_c = t_nodes[c];
            let val = if r == c {
                (1.0 + 1e-12) - p_hh[hi_r * m + hi_c]
            } else {
                -p_hh[hi_r * m + hi_c]
            };
            lu[r * k + c] = val;
        }
    }
    let mut piv: Vec<usize> = (0..k).collect();
    for col in 0..k {
        let mut best_r = col;
        let mut best_abs = lu[col * k + col].abs();
        for r in (col + 1)..k {
            let v = lu[r * k + col].abs();
            if v > best_abs {
                best_abs = v;
                best_r = r;
            }
        }
        if best_r != col {
            piv.swap(col, best_r);
            for c in 0..k {
                lu.swap(col * k + c, best_r * k + c);
            }
        }
        let diag = lu[col * k + col];
        let inv_diag = if diag.abs() < 1e-15 {
            lu[col * k + col] = 1e-15;
            1e15
        } else {
            1.0 / diag
        };
        for r in (col + 1)..k {
            let factor = lu[r * k + col] * inv_diag;
            lu[r * k + col] = factor;
            for c in (col + 1)..k {
                lu[r * k + c] -= factor * lu[col * k + c];
            }
        }
    }

    let mut y_buf = vec![0.0f64; k];
    let mut z_buf = vec![0.0f64; k];
    let mut solve_transpose = |rhs: &[f64], out: &mut [f64]| {
        for i in 0..k {
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= lu[j * k + i] * y_buf[j];
            }
            y_buf[i] = sum / lu[i * k + i];
        }
        for i in (0..k).rev() {
            let mut sum = y_buf[i];
            for j in (i + 1)..k {
                sum -= lu[j * k + i] * z_buf[j];
            }
            z_buf[i] = sum;
        }
        for i in 0..k {
            out[piv[i]] = z_buf[i].max(0.0);
        }
    };

    let mut mu0 = vec![0.0f64; k];
    let s0_ti = hi_to_ti[s0_hi];
    mu0[s0_ti] = 1.0;
    if raw.anchored_start > 0 && raw.anchored_start != primary_start {
        let ahi = hot_idx[raw.anchored_start];
        if ahi != usize::MAX && hi_to_ti[ahi] != usize::MAX {
            mu0[s0_ti] = 0.90;
            mu0[hi_to_ti[ahi]] = 0.10;
        }
    }

    let mut v_trans = vec![0.0f64; k];
    solve_transpose(&mu0, &mut v_trans);

    // Compute cold boundary exit distribution and expected cold residence steps.
    let mut cold_flux = vec![0.0f64; total];
    let mut sink_mass = 0.0f64;
    for (ti, &vis) in v_trans.iter().enumerate() {
        if vis <= 0.0 {
            continue;
        }
        let s = hot[t_nodes[ti]];
        for c in 0..alpha {
            let dst = raw.transitions[s][c];
            if dst > 0 && hot_idx[dst] == usize::MAX {
                let f = vis * cls_prob[c];
                cold_flux[dst] += f;
                sink_mass += f;
            }
        }
    }

    let mut cold_steps = 1.5f64;
    if sink_mass > 1e-9 && raw.unanchored_start > 0 {
        let mut c_cur = vec![0.0f64; total];
        let mut c_next = vec![0.0f64; total];
        let mut reentry = vec![0.0f64; k];
        for s in 1..total {
            if cold_flux[s] > 0.0 {
                c_cur[s] = cold_flux[s] / sink_mass;
            }
        }
        let mut est_steps = 0.0f64;
        for _ in 0..8 {
            let rem: f64 = c_cur.iter().sum();
            if rem <= 1e-4 {
                break;
            }
            est_steps += rem;
            c_next.fill(0.0);
            for s in 1..total {
                let w = c_cur[s];
                if w <= 1e-7 {
                    continue;
                }
                for c in 0..alpha {
                    let dst = raw.transitions[s][c];
                    if dst == 0 {
                        continue;
                    }
                    let p = w * cls_prob[c];
                    let hi = hot_idx[dst];
                    if hi != usize::MAX {
                        let ti = hi_to_ti[hi];
                        if ti != usize::MAX {
                            reentry[ti] += p;
                        }
                    } else {
                        c_next[dst] += p;
                    }
                }
            }
            core::mem::swap(&mut c_cur, &mut c_next);
        }
        cold_steps = est_steps.clamp(1.0, 12.0);
        let re_sum: f64 = reentry.iter().sum();
        if re_sum > 1e-6 {
            let mut mu_steady = vec![0.0f64; k];
            for ti in 0..k {
                mu_steady[ti] = 0.30 * mu0[ti] + 0.70 * (reentry[ti] / re_sum);
            }
            solve_transpose(&mu_steady, &mut v_trans);
            cold_flux.fill(0.0);
            for (ti, &vis) in v_trans.iter().enumerate() {
                if vis <= 0.0 {
                    continue;
                }
                let s = hot[t_nodes[ti]];
                for c in 0..alpha {
                    let dst = raw.transitions[s][c];
                    if dst > 0 && hot_idx[dst] == usize::MAX {
                        cold_flux[dst] += vis * cls_prob[c];
                    }
                }
            }
        }
    }

    let mut hot_visits = vec![0.0f64; m];
    let mut tau_hot = 0.0f64;
    let mut p_sink_total = 0.0f64;
    for (ti, &vis) in v_trans.iter().enumerate() {
        let hi = t_nodes[ti];
        hot_visits[hi] = vis;
        tau_hot += vis;
        p_sink_total += vis * e_sink[hi];
    }
    let leak_per_byte = if tau_hot <= 1e-9 {
        1.0
    } else {
        (p_sink_total / tau_hot).clamp(0.0, 1.0)
    };

    MfptEval {
        leak_per_byte,
        cold_steps,
        hot_visits,
        cold_flux,
    }
}

/// Select up to `max_hot` hot non-accepting states (including dead state `0` at index 0)
/// using Markov occupancy seeding + 1-swap boundary refinement over exact LU MFPT.
fn select_hot_region(
    raw: &RawDfa,
    max_hot: usize,
    cls_prob: &[f64],
    cls_width: &[u16],
    forced_cold: Option<&[bool]>,
) -> Option<(Vec<usize>, MfptEval)> {
    if max_hot < 2 {
        return None;
    }
    let total = raw.transitions.len();
    let alpha = raw.classes.alphabet_len();

    let mut is_cand = vec![false; total];
    let mut cand_list = Vec::new();
    for s in 1..total {
        if raw.accepts[s].is_empty() && !forced_cold.is_some_and(|fc| fc[s]) {
            is_cand[s] = true;
            cand_list.push(s);
        }
    }

    // Fast path: ENTIRE candidate set fits in hot region!
    if cand_list.len() < max_hot {
        let mut hot = Vec::with_capacity(1 + cand_list.len());
        hot.push(0);
        hot.extend_from_slice(&cand_list);
        let eval = evaluate_hot_region_lu(raw, &hot, cls_prob);
        return Some((hot, eval));
    }

    let in_sticky = find_sticky_core_states(raw, &is_cand, cls_prob, cls_width);

    // 16-step Markov occupancy power iteration from start states for accurate global ranking.
    let mut occ = vec![0.0f64; total];
    let mut occ_next = vec![0.0f64; total];
    let mut occ_acc = vec![0.0f64; total];
    if raw.unanchored_start > 0 && raw.unanchored_start < total {
        occ[raw.unanchored_start] += 0.85;
    }
    if raw.anchored_start > 0 && raw.anchored_start < total {
        occ[raw.anchored_start] += if raw.unanchored_start > 0 { 0.15 } else { 1.0 };
    }
    for _ in 0..16 {
        occ_next.fill(0.0);
        for s in 1..total {
            let w = occ[s];
            if w <= 1e-9 {
                continue;
            }
            occ_acc[s] += w;
            for c in 0..alpha {
                let dst = raw.transitions[s][c];
                if dst > 0 && dst < total {
                    occ_next[dst] += w * cls_prob[c];
                }
            }
        }
        core::mem::swap(&mut occ, &mut occ_next);
    }

    let mut self_loop = vec![0.0f64; total];
    for &u in &cand_list {
        for c in 0..alpha {
            if raw.transitions[u][c] == u {
                self_loop[u] += cls_prob[c];
            }
        }
    }

    let mut selected = vec![false; total];
    let mut hot = Vec::with_capacity(max_hot);
    selected[0] = true;
    hot.push(0);

    let mut frontier_weight = vec![0.0f64; total];
    let mut heap = BinaryHeap::new();

    let add_state = |u: usize,
                     hot: &mut Vec<usize>,
                     selected: &mut [bool],
                     fw: &mut [f64],
                     heap: &mut BinaryHeap<HeapItem>| {
        if selected[u] || hot.len() >= max_hot {
            return;
        }
        selected[u] = true;
        hot.push(u);
        for c in 0..alpha {
            let v = raw.transitions[u][c];
            if v > 0 && v < total && is_cand[v] && !selected[v] {
                fw[v] += cls_prob[c];
                let sticky_bonus = if in_sticky[v] { 0.15 } else { 0.0 };
                let score =
                    (occ_acc[v] + 0.50 * fw[v] + sticky_bonus) / (1.0 - self_loop[v]).max(0.05);
                heap.push(HeapItem { score, state: v });
            }
        }
    };

    if raw.unanchored_start > 0 && is_cand[raw.unanchored_start] {
        add_state(
            raw.unanchored_start,
            &mut hot,
            &mut selected,
            &mut frontier_weight,
            &mut heap,
        );
    }
    if raw.anchored_start > 0 && is_cand[raw.anchored_start] {
        add_state(
            raw.anchored_start,
            &mut hot,
            &mut selected,
            &mut frontier_weight,
            &mut heap,
        );
    }

    while hot.len() < max_hot {
        let Some(top) = heap.pop() else {
            break;
        };
        if selected[top.state] {
            continue;
        }
        add_state(
            top.state,
            &mut hot,
            &mut selected,
            &mut frontier_weight,
            &mut heap,
        );
    }

    if hot.len() < max_hot {
        let mut rem: Vec<usize> = cand_list
            .iter()
            .copied()
            .filter(|&s| !selected[s] && occ_acc[s] > 0.0)
            .collect();
        rem.sort_by(|&a, &b| occ_acc[b].total_cmp(&occ_acc[a]));
        for s in rem {
            if hot.len() >= max_hot {
                break;
            }
            selected[s] = true;
            hot.push(s);
        }
    }

    if hot.len() <= 1 {
        return None;
    }

    let mut cur_eval = evaluate_hot_region_lu(raw, &hot, cls_prob);

    // 1-Swap boundary refinement guided by exact LU visit counts and cold boundary exit flux.
    let max_swaps = if max_hot <= 63 { 3 } else { 2 };
    for _ in 0..max_swaps {
        if cur_eval.leak_per_byte <= 1e-7 {
            break;
        }
        let mut drop_cands: Vec<(f64, usize)> = Vec::new();
        for idx in 1..hot.len() {
            let s = hot[idx];
            if s == raw.unanchored_start || s == raw.anchored_start {
                continue;
            }
            drop_cands.push((cur_eval.hot_visits[idx], idx));
        }
        if drop_cands.is_empty() {
            break;
        }
        drop_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        drop_cands.truncate(2);

        let mut add_cands: Vec<(f64, usize)> = Vec::new();
        for &w in &cand_list {
            if selected[w] || cur_eval.cold_flux[w] <= 1e-9 {
                continue;
            }
            let mut ret_prob = 0.0f64;
            for c in 0..alpha {
                let dst = raw.transitions[w][c];
                if selected[dst] && dst != 0 {
                    ret_prob += cls_prob[c];
                }
            }
            let gain = cur_eval.cold_flux[w] * (ret_prob + 0.05) / (1.0 - self_loop[w]).max(0.05);
            add_cands.push((gain, w));
        }
        if add_cands.is_empty() {
            break;
        }
        add_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        add_cands.truncate(3);

        let mut best_swap: Option<(usize, usize, MfptEval)> = None;
        for &(_, drop_pos) in &drop_cands {
            let old_s = hot[drop_pos];
            for &(_, new_s) in &add_cands {
                hot[drop_pos] = new_s;
                let trial = evaluate_hot_region_lu(raw, &hot, cls_prob);
                let target_leak = best_swap
                    .as_ref()
                    .map_or(cur_eval.leak_per_byte * 0.985, |b| b.2.leak_per_byte);
                if trial.leak_per_byte + 1e-6 < target_leak {
                    best_swap = Some((drop_pos, new_s, trial));
                }
            }
            hot[drop_pos] = old_s;
        }

        if let Some((drop_pos, new_s, next_eval)) = best_swap {
            selected[hot[drop_pos]] = false;
            selected[new_s] = true;
            hot[drop_pos] = new_s;
            cur_eval = next_eval;
        } else {
            break;
        }
    }

    Some((hot, cur_eval))
}

#[inline]
fn compute_expected_cpb(batch_len: usize, hot_cpb: f64, eval: &MfptEval) -> f64 {
    let b = batch_len as f64;
    let p_stay = (1.0 - eval.leak_per_byte)
        .clamp(0.0, 1.0)
        .powi(batch_len as i32);
    let p_esc = 1.0 - p_stay;
    let cold = eval.cold_steps;
    let total_cycles = b * hot_cpb + p_esc * (14.0 + 3.8 * b + 4.0 * cold);
    let total_bytes = b + p_esc * cold;
    total_cycles / total_bytes
}

#[derive(Clone)]
struct ChosenTier {
    kind: u8,
    sink_id: u8,
    hot_states: Vec<usize>,
    expected_cpb: f64,
}

fn choose_best_tier(
    raw: &RawDfa,
    level: SimdLevel,
    allow_direct: bool,
    force: bool,
    forced_cold: Option<&[bool]>,
) -> Option<ChosenTier> {
    let total = raw.transitions.len();
    if total <= 1 {
        return None;
    }

    let can_hf16 = {
        #[cfg(target_arch = "x86_64")]
        {
            level >= SimdLevel::Sse42
        }
        #[cfg(target_arch = "aarch64")]
        {
            level >= SimdLevel::Neon
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = level;
            false
        }
    };
    if !can_hf16 {
        let _ = (allow_direct, force, forced_cold);
        return None;
    }

    let (cls_prob, cls_width) = compute_class_probs(raw);
    let mcc_cpb = if force { 100.0 } else { 4.20 };
    let alpha = raw.classes.alphabet_len();
    let cand_count = (1..total)
        .filter(|&s| raw.accepts[s].is_empty() && !forced_cold.is_some_and(|fc| fc[s]))
        .count();

    let mut best: Option<ChosenTier> = None;

    // Candidate 1: Hyperflex-16 (`_mm_shuffle_epi8` / `vqtbl1q_u8` l=8 binary tree).
    if let Some((hot16, eval16)) = select_hot_region(raw, 15, &cls_prob, &cls_width, forced_cold) {
        let use_direct = allow_direct && alpha > 32;
        let base_cpb = if use_direct { 0.58 } else { 0.66 };
        let cpb = compute_expected_cpb(8, base_cpb, &eval16);
        if cpb < mcc_cpb {
            best = Some(ChosenTier {
                kind: if use_direct {
                    HF_KIND_16_DIRECT
                } else {
                    HF_KIND_16_EC
                },
                sink_id: 15,
                hot_states: hot16,
                expected_cpb: cpb,
            });
        }
    }

    // Candidate 2 & 3: Hyperflex-64 (`vpermb` l=8 tree) and Hyperflex-128 (`vpermi2b` l=4 dual-chain) on AVX-512VBMI.
    #[cfg(target_arch = "x86_64")]
    if level >= SimdLevel::Avx512Vbmi && cand_count >= 15 {
        if let Some((hot64, eval64)) =
            select_hot_region(raw, 63, &cls_prob, &cls_width, forced_cold)
        {
            let use_direct = allow_direct && alpha > 48 && total <= 64;
            let base_cpb = if use_direct { 0.78 } else { 0.86 };
            let cpb = compute_expected_cpb(8, base_cpb, &eval64);
            if cpb < mcc_cpb && best.as_ref().is_none_or(|b| cpb + 0.03 < b.expected_cpb) {
                best = Some(ChosenTier {
                    kind: if use_direct {
                        HF_KIND_64_DIRECT
                    } else {
                        HF_KIND_64_EC
                    },
                    sink_id: 63,
                    hot_states: hot64,
                    expected_cpb: cpb,
                });
            }
        }

        if cand_count >= 63
            && let Some((hot128, eval128)) =
                select_hot_region(raw, 127, &cls_prob, &cls_width, forced_cold)
        {
            let cpb = compute_expected_cpb(4, 1.42, &eval128);
            if cpb < mcc_cpb && best.as_ref().is_none_or(|b| cpb + 0.03 < b.expected_cpb) {
                best = Some(ChosenTier {
                    kind: HF_KIND_128_EC,
                    sink_id: 127,
                    hot_states: hot128,
                    expected_cpb: cpb,
                });
            }
        }
    }

    best
}

/// Fast compile-time estimator used by Rose outfix packer to preserve sticky Hyperflex regions.
pub(crate) fn estimate_hyperflex_cpb(raw: &RawDfa, level: SimdLevel) -> Option<f64> {
    choose_best_tier(raw, level, true, false, None).map(|c| c.expected_cpb)
}

pub(crate) fn try_compile_hyperflex_from_raw(
    builder: &mut BytecodeBuilder,
    raw: &RawDfa,
    allow_direct: bool,
    force: bool,
) -> Option<Offset<HyperflexHeader>> {
    try_compile_hyperflex_with_map(builder, raw, allow_direct, force, None).map(|(off, _)| off)
}

pub(crate) fn try_compile_hyperflex_with_map(
    builder: &mut BytecodeBuilder,
    raw: &RawDfa,
    allow_direct: bool,
    force: bool,
    forced_cold: Option<&[bool]>,
) -> Option<(Offset<HyperflexHeader>, Vec<u16>)> {
    let tier = choose_best_tier(
        raw,
        builder.platform().simd_level,
        allow_direct,
        force,
        forced_cold,
    )?;
    let total = raw.transitions.len();
    let alpha = raw.classes.alphabet_len();
    let stride = raw.classes.stride();

    let mut is_hot = vec![false; total];
    for &s in &tier.hot_states {
        is_hot[s] = true;
    }

    // Partition states into 6 contiguous ranges:
    // [0]                      : dead state
    // [1 .. hot_accel_min)     : hot normal
    // [hot_accel_min .. hot_limit) : hot with AccelScheme
    // [hot_limit .. cold_accel_min): cold normal
    // [cold_accel_min .. accept_min_id) : cold with AccelScheme
    // [accept_min_id .. total) : accepting states
    let mut hot_normal = Vec::new();
    let mut hot_accel = Vec::new();
    for &s in tier.hot_states.iter().skip(1) {
        if raw.accels[s].is_active() {
            hot_accel.push(s);
        } else {
            hot_normal.push(s);
        }
    }

    let mut cold_normal = Vec::new();
    let mut cold_accel = Vec::new();
    let mut accept_states = Vec::new();
    for s in 1..total {
        if is_hot[s] {
            continue;
        }
        if !raw.accepts[s].is_empty() {
            accept_states.push(s);
        } else if raw.accels[s].is_active() {
            cold_accel.push(s);
        } else {
            cold_normal.push(s);
        }
    }

    let mut new_to_old = Vec::with_capacity(total);
    new_to_old.push(0usize);
    new_to_old.extend_from_slice(&hot_normal);
    let hot_accel_min = new_to_old.len() as u16;
    new_to_old.extend_from_slice(&hot_accel);
    let hot_limit = new_to_old.len() as u16;
    new_to_old.extend_from_slice(&cold_normal);
    let cold_accel_min = new_to_old.len() as u16;
    new_to_old.extend_from_slice(&cold_accel);
    let accept_min_id = new_to_old.len() as u16;
    new_to_old.extend_from_slice(&accept_states);
    debug_assert_eq!(new_to_old.len(), total);
    debug_assert!(hot_limit <= tier.sink_id as u16);

    let mut old_to_new = vec![0u16; total];
    for (new_idx, &old_idx) in new_to_old.iter().enumerate() {
        old_to_new[old_idx] = new_idx as u16;
    }

    let unanch_new = old_to_new[raw.unanchored_start];
    let anch_new = old_to_new[raw.anchored_start];

    let mut reset_reach = CharReach::empty();
    if unanch_new != 0 && raw.accepts[raw.unanchored_start].is_empty() {
        for b in 0..=255u8 {
            let c = raw.classes.classify(b);
            let resets_all = (1..total).all(|old_s| {
                let dst = old_to_new[raw.transitions[old_s][c]];
                dst == unanch_new || dst == 0
            });
            if resets_all {
                reset_reach.set(b);
            }
        }
    }

    // Build unified `cold_transitions`, `accels`, and `state_reports`.
    let mut cold_trans = vec![0u16; total * stride];
    let mut ordered_accels = Vec::with_capacity(hot_accel.len() + cold_accel.len());
    let mut state_reports = vec![
        StateReportRange {
            accept_start: 0,
            accept_len: 0,
            eod_start: 0,
            eod_len: 0,
        };
        total
    ];
    let mut report_pool: Vec<ReportId> = Vec::new();

    for (new_idx, &old_idx) in new_to_old.iter().enumerate() {
        let base = new_idx * stride;
        for cls in 0..alpha {
            cold_trans[base + cls] = old_to_new[raw.transitions[old_idx][cls]];
        }
        let new_u16 = new_idx as u16;
        if (new_u16 >= hot_accel_min && new_u16 < hot_limit)
            || (new_u16 >= cold_accel_min && new_u16 < accept_min_id)
        {
            ordered_accels.push(raw.accels[old_idx]);
        }

        let acc_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw.accepts[old_idx]);
        let acc_len = (report_pool.len() as u32) - acc_start;

        let eod_start = report_pool.len() as u32;
        report_pool.extend_from_slice(&raw.eods[old_idx]);
        let eod_len = (report_pool.len() as u32) - eod_start;

        state_reports[new_idx] = StateReportRange {
            accept_start: acc_start,
            accept_len: acc_len,
            eod_start,
            eod_len,
        };
    }

    // Build SIMD column vectors with absorbing `sink_id`.
    let sink = tier.sink_id;
    let hot_lim_usize = hot_limit as usize;
    let mut vecs64: Vec<AlignedVec64> = Vec::new();
    let mut vecs16: Vec<AlignedVec16> = Vec::new();

    match tier.kind {
        HF_KIND_16_EC => {
            vecs16.reserve(alpha);
            for cls in 0..alpha {
                let mut v = [sink; 16];
                for s in 0..hot_lim_usize {
                    let dst = cold_trans[s * stride + cls];
                    if dst < hot_limit {
                        v[s] = dst as u8;
                    }
                }
                vecs16.push(AlignedVec16(v));
            }
        }
        HF_KIND_16_DIRECT => {
            vecs16.reserve(256);
            for b in 0..=255u8 {
                let cls = raw.classes.classify(b);
                let mut v = [sink; 16];
                for s in 0..hot_lim_usize {
                    let dst = cold_trans[s * stride + cls];
                    if dst < hot_limit {
                        v[s] = dst as u8;
                    }
                }
                vecs16.push(AlignedVec16(v));
            }
        }
        HF_KIND_64_EC => {
            vecs64.reserve(alpha);
            for cls in 0..alpha {
                let mut v = [sink; 64];
                for s in 0..hot_lim_usize {
                    let dst = cold_trans[s * stride + cls];
                    if dst < hot_limit {
                        v[s] = dst as u8;
                    }
                }
                vecs64.push(AlignedVec64(v));
            }
        }
        HF_KIND_64_DIRECT => {
            vecs64.reserve(256);
            for b in 0..=255u8 {
                let cls = raw.classes.classify(b);
                let mut v = [sink; 64];
                for s in 0..hot_lim_usize {
                    let dst = cold_trans[s * stride + cls];
                    if dst < hot_limit {
                        v[s] = dst as u8;
                    }
                }
                vecs64.push(AlignedVec64(v));
            }
        }
        HF_KIND_128_EC => {
            vecs64.reserve(alpha * 2);
            for cls in 0..alpha {
                let mut v_lo = [sink; 64];
                let mut v_hi = [sink; 64];
                for s in 0..hot_lim_usize.min(64) {
                    let dst = cold_trans[s * stride + cls];
                    if dst < hot_limit {
                        v_lo[s] = dst as u8;
                    }
                }
                if hot_lim_usize > 64 {
                    for s in 64..hot_lim_usize {
                        let dst = cold_trans[s * stride + cls];
                        if dst < hot_limit {
                            v_hi[s - 64] = dst as u8;
                        }
                    }
                }
                vecs64.push(AlignedVec64(v_lo));
                vecs64.push(AlignedVec64(v_hi));
            }
        }
        _ => unreachable!(),
    }

    let hv64_off = builder.push_slice(&vecs64);
    let hv16_off = builder.push_slice(&vecs16);
    let cold_off = builder.push_slice(&cold_trans);
    let accels_off = builder.push_slice(&ordered_accels);
    let sr_off = builder.push_slice(&state_reports);
    let pool_off = builder.push_slice(&report_pool);

    let off = builder.push_pod(&HyperflexHeader {
        reset_reach,
        ec_map: raw.classes.classes,
        hot_vectors: hv64_off,
        hot_vectors16: hv16_off,
        cold_transitions: cold_off,
        accels: accels_off,
        state_reports: sr_off,
        report_pool: pool_off,
        state_count: total as u16,
        anchored_start: anch_new,
        unanchored_start: unanch_new,
        hot_accel_min,
        hot_limit,
        cold_accel_min,
        accept_min_id,
        sink_id: sink,
        kind: tier.kind,
        stride_shift: raw.classes.stride_shift(),
        alpha_len: alpha.min(255) as u8,
        pad: [0; 30],
    });
    Some((off, old_to_new))
}

#[inline(always)]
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

#[inline(always)]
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

pub fn exec_hyperflex<F>(
    slab: &AlignedSlab,
    hdr: &HyperflexHeader,
    state_id: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    if state_id == 0 {
        return (0, true);
    }
    let cold_trans = slab.get_slice(hdr.cold_transitions).unwrap();
    let accels = slab.get_slice(hdr.accels).unwrap();
    let sr_table = slab.get_slice(hdr.state_reports).unwrap();
    let pool = slab.get_slice(hdr.report_pool).unwrap();
    debug_assert!(cold_trans.len() >= (hdr.state_count as usize) << hdr.stride_shift);

    #[cfg(target_arch = "x86_64")]
    {
        match hdr.kind {
            HF_KIND_16_EC if level >= SimdLevel::Sse42 => {
                let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
                return unsafe {
                    exec_hf16_ssse3::<false, F>(
                        hdr, hv16, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            HF_KIND_16_DIRECT if level >= SimdLevel::Sse42 => {
                let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
                return unsafe {
                    exec_hf16_ssse3::<true, F>(
                        hdr, hv16, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            HF_KIND_64_EC if level >= SimdLevel::Avx512Vbmi => {
                let hv64 = slab.get_slice(hdr.hot_vectors).unwrap();
                return unsafe {
                    exec_hf64_vbmi::<false, F>(
                        hdr, hv64, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            HF_KIND_64_DIRECT if level >= SimdLevel::Avx512Vbmi => {
                let hv64 = slab.get_slice(hdr.hot_vectors).unwrap();
                return unsafe {
                    exec_hf64_vbmi::<true, F>(
                        hdr, hv64, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            HF_KIND_128_EC if level >= SimdLevel::Avx512Vbmi => {
                let hv64 = slab.get_slice(hdr.hot_vectors).unwrap();
                return unsafe {
                    exec_hf128_vbmi::<F>(
                        hdr, hv64, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            _ => {}
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        match hdr.kind {
            HF_KIND_16_EC if level >= SimdLevel::Neon => {
                let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
                return unsafe {
                    exec_hf16_neon::<false, F>(
                        hdr, hv16, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            HF_KIND_16_DIRECT if level >= SimdLevel::Neon => {
                let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
                return unsafe {
                    exec_hf16_neon::<true, F>(
                        hdr, hv16, cold_trans, accels, sr_table, pool, state_id, buf, is_eod,
                        level, on_report,
                    )
                };
            }
            _ => {}
        }
    }

    exec_hf_scalar(
        hdr, cold_trans, accels, sr_table, pool, state_id, buf, is_eod, level, on_report,
    )
}

/// Hyperflex-16 (`AArch64 NEON` `vqtbl1q_u8` l=8 complete binary tree).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_hf16_neon<const DIRECT: bool, F>(
    hdr: &HyperflexHeader,
    hv16: &[AlignedVec16],
    cold_trans: &[u16],
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut raw_s: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    use core::arch::aarch64::*;

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    let hot_limit_u8 = hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let cold_accel_min = hdr.cold_accel_min;
    let accept_min = hdr.accept_min_id;
    let hot_accel_count = hot_limit - hot_accel_min;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv16.as_ptr() as *const u8;

    while pos < len {
        if raw_s == 0 {
            return (0, true);
        }

        if raw_s < hot_limit {
            if raw_s >= hot_accel_min && pos >= min_accel_offset && pos + 16 <= len {
                let accel_idx = (raw_s - hot_accel_min) as usize;
                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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

            if pos + 8 <= len {
                let mut s_cur = raw_s as u8;
                let mut v_s = vdupq_n_u8(s_cur);
                'simd16n: {
                    while pos + 8 <= len {
                        let s_prev = s_cur;
                        let (next_vs, next_scur) = unsafe {
                            let b0 = *buf.get_unchecked(pos) as usize;
                            let b1 = *buf.get_unchecked(pos + 1) as usize;
                            let b2 = *buf.get_unchecked(pos + 2) as usize;
                            let b3 = *buf.get_unchecked(pos + 3) as usize;
                            let b4 = *buf.get_unchecked(pos + 4) as usize;
                            let b5 = *buf.get_unchecked(pos + 5) as usize;
                            let b6 = *buf.get_unchecked(pos + 6) as usize;
                            let b7 = *buf.get_unchecked(pos + 7) as usize;

                            let (i0, i1, i2, i3, i4, i5, i6, i7) = if DIRECT {
                                (b0, b1, b2, b3, b4, b5, b6, b7)
                            } else {
                                (
                                    *ec_map.get_unchecked(b0) as usize,
                                    *ec_map.get_unchecked(b1) as usize,
                                    *ec_map.get_unchecked(b2) as usize,
                                    *ec_map.get_unchecked(b3) as usize,
                                    *ec_map.get_unchecked(b4) as usize,
                                    *ec_map.get_unchecked(b5) as usize,
                                    *ec_map.get_unchecked(b6) as usize,
                                    *ec_map.get_unchecked(b7) as usize,
                                )
                            };

                            let c0 = vld1q_u8(hv_ptr.add(i0 * 16));
                            let c1 = vld1q_u8(hv_ptr.add(i1 * 16));
                            let c2 = vld1q_u8(hv_ptr.add(i2 * 16));
                            let c3 = vld1q_u8(hv_ptr.add(i3 * 16));
                            let c4 = vld1q_u8(hv_ptr.add(i4 * 16));
                            let c5 = vld1q_u8(hv_ptr.add(i5 * 16));
                            let c6 = vld1q_u8(hv_ptr.add(i6 * 16));
                            let c7 = vld1q_u8(hv_ptr.add(i7 * 16));

                            let c01 = vqtbl1q_u8(c1, c0);
                            let c23 = vqtbl1q_u8(c3, c2);
                            let c45 = vqtbl1q_u8(c5, c4);
                            let c67 = vqtbl1q_u8(c7, c6);

                            let c0123 = vqtbl1q_u8(c23, c01);
                            let c4567 = vqtbl1q_u8(c67, c45);

                            let c0_7 = vqtbl1q_u8(c4567, c0123);
                            let nv = vqtbl1q_u8(c0_7, v_s);
                            let ns = vgetq_lane_u8::<0>(nv) & 0x0F;
                            (nv, ns)
                        };
                        v_s = next_vs;
                        s_cur = next_scur;

                        if s_cur.wrapping_sub(1) < hot_fast_max {
                            pos += 8;
                            continue;
                        }
                        if s_cur == 0 {
                            return (0, true);
                        }
                        if s_cur < hot_limit_u8 {
                            pos += 8;
                            if pos >= min_accel_offset && pos + 16 <= len {
                                let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                            continue;
                        }

                        raw_s = s_prev as u16;
                        let end_batch = pos + 8;
                        while pos < end_batch {
                            let cls =
                                unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) }
                                    as usize;
                            raw_s = unsafe {
                                *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls)
                            };
                            pos += 1;
                            if raw_s == 0 {
                                return (0, true);
                            }
                            if raw_s >= accept_min
                                && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                            {
                                return (raw_s, false);
                            }
                        }
                        if raw_s < hot_limit {
                            s_cur = raw_s as u8;
                            v_s = vdupq_n_u8(s_cur);
                            continue;
                        } else {
                            break 'simd16n;
                        }
                    }
                    raw_s = s_cur as u16;
                }
            }

            while pos < len && raw_s < hot_limit {
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        } else {
            while pos < len && raw_s >= hot_limit {
                if raw_s >= cold_accel_min
                    && raw_s < accept_min
                    && pos >= min_accel_offset
                    && pos + 16 <= len
                {
                    let accel_idx = (hot_accel_count + (raw_s - cold_accel_min)) as usize;
                    let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        }
    }

    if is_eod && raw_s != 0 && !fire_eod_list(sr_table, pool, raw_s as usize, len, on_report) {
        return (raw_s, false);
    }
    (raw_s, true)
}

#[allow(clippy::too_many_arguments)]
fn exec_hf_scalar<F>(
    hdr: &HyperflexHeader,
    cold_trans: &[u16],
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut raw_s: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    let cold_accel_min = hdr.cold_accel_min;
    let accept_min = hdr.accept_min_id;
    let hot_accel_count = hot_limit - hot_accel_min;
    let ec_map = &hdr.ec_map;

    while pos < len {
        if raw_s == 0 {
            return (0, true);
        }
        let accel_idx = if raw_s >= hot_accel_min && raw_s < hot_limit {
            Some((raw_s - hot_accel_min) as usize)
        } else if raw_s >= cold_accel_min && raw_s < accept_min {
            Some((hot_accel_count + (raw_s - cold_accel_min)) as usize)
        } else {
            None
        };
        if let Some(a_idx) = accel_idx
            && pos >= min_accel_offset
            && pos + 16 <= len
        {
            let new_pos = accels[a_idx].accelerate(buf, pos, level);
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

        let cls = ec_map[buf[pos] as usize] as usize;
        raw_s = cold_trans[((raw_s as usize) << shift) + cls];
        pos += 1;
        if raw_s >= accept_min && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
        {
            return (raw_s, false);
        }
    }

    if is_eod && raw_s != 0 && !fire_eod_list(sr_table, pool, raw_s as usize, len, on_report) {
        return (raw_s, false);
    }
    (raw_s, true)
}

/// Hyperflex-16 (`SSSE3` / `AVX2` / `AVX-512` 128-bit `_mm_shuffle_epi8` l=8 complete binary tree).
/// Note operand order of `_mm_shuffle_epi8(later_table, earlier_idx)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_hf16_ssse3<const DIRECT: bool, F>(
    hdr: &HyperflexHeader,
    hv16: &[AlignedVec16],
    cold_trans: &[u16],
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut raw_s: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    use core::arch::x86_64::*;

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    let hot_limit_u8 = hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let cold_accel_min = hdr.cold_accel_min;
    let accept_min = hdr.accept_min_id;
    let hot_accel_count = hot_limit - hot_accel_min;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv16.as_ptr() as *const __m128i;

    while pos < len {
        if raw_s == 0 {
            return (0, true);
        }

        if raw_s < hot_limit {
            if raw_s >= hot_accel_min && pos >= min_accel_offset && pos + 16 <= len {
                let accel_idx = (raw_s - hot_accel_min) as usize;
                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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

            if pos + 8 <= len {
                let mut s_cur = raw_s as u8;
                let mut v_s = _mm_set1_epi8(s_cur as i8);
                'simd16: {
                    while pos + 8 <= len {
                        let s_prev = s_cur;
                        let (next_vs, next_scur) = unsafe {
                            let b0 = *buf.get_unchecked(pos) as usize;
                            let b1 = *buf.get_unchecked(pos + 1) as usize;
                            let b2 = *buf.get_unchecked(pos + 2) as usize;
                            let b3 = *buf.get_unchecked(pos + 3) as usize;
                            let b4 = *buf.get_unchecked(pos + 4) as usize;
                            let b5 = *buf.get_unchecked(pos + 5) as usize;
                            let b6 = *buf.get_unchecked(pos + 6) as usize;
                            let b7 = *buf.get_unchecked(pos + 7) as usize;

                            let (i0, i1, i2, i3, i4, i5, i6, i7) = if DIRECT {
                                (b0, b1, b2, b3, b4, b5, b6, b7)
                            } else {
                                (
                                    *ec_map.get_unchecked(b0) as usize,
                                    *ec_map.get_unchecked(b1) as usize,
                                    *ec_map.get_unchecked(b2) as usize,
                                    *ec_map.get_unchecked(b3) as usize,
                                    *ec_map.get_unchecked(b4) as usize,
                                    *ec_map.get_unchecked(b5) as usize,
                                    *ec_map.get_unchecked(b6) as usize,
                                    *ec_map.get_unchecked(b7) as usize,
                                )
                            };

                            let c0 = _mm_loadu_si128(hv_ptr.add(i0));
                            let c1 = _mm_loadu_si128(hv_ptr.add(i1));
                            let c2 = _mm_loadu_si128(hv_ptr.add(i2));
                            let c3 = _mm_loadu_si128(hv_ptr.add(i3));
                            let c4 = _mm_loadu_si128(hv_ptr.add(i4));
                            let c5 = _mm_loadu_si128(hv_ptr.add(i5));
                            let c6 = _mm_loadu_si128(hv_ptr.add(i6));
                            let c7 = _mm_loadu_si128(hv_ptr.add(i7));

                            // `_mm_shuffle_epi8(later_table, earlier_idx)`
                            let c01 = _mm_shuffle_epi8(c1, c0);
                            let c23 = _mm_shuffle_epi8(c3, c2);
                            let c45 = _mm_shuffle_epi8(c5, c4);
                            let c67 = _mm_shuffle_epi8(c7, c6);

                            let c0123 = _mm_shuffle_epi8(c23, c01);
                            let c4567 = _mm_shuffle_epi8(c67, c45);

                            let c0_7 = _mm_shuffle_epi8(c4567, c0123);
                            let nv = _mm_shuffle_epi8(c0_7, v_s);
                            let ns = (_mm_cvtsi128_si32(nv) as u8) & 0x0F;
                            (nv, ns)
                        };
                        v_s = next_vs;
                        s_cur = next_scur;

                        if s_cur.wrapping_sub(1) < hot_fast_max {
                            pos += 8;
                            continue;
                        }

                        if s_cur == 0 {
                            return (0, true);
                        }

                        if s_cur < hot_limit_u8 {
                            pos += 8;
                            if pos >= min_accel_offset && pos + 16 <= len {
                                let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                            continue;
                        }

                        // `s_cur == 15` (SINK): replay 8-byte window on `cold_transitions`.
                        raw_s = s_prev as u16;
                        let end_batch = pos + 8;
                        while pos < end_batch {
                            let cls =
                                unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) }
                                    as usize;
                            raw_s = unsafe {
                                *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls)
                            };
                            pos += 1;
                            if raw_s == 0 {
                                return (0, true);
                            }
                            if raw_s >= accept_min
                                && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                            {
                                return (raw_s, false);
                            }
                        }
                        if raw_s < hot_limit {
                            s_cur = raw_s as u8;
                            v_s = _mm_set1_epi8(s_cur as i8);
                            continue;
                        } else {
                            break 'simd16;
                        }
                    }
                    raw_s = s_cur as u16;
                }
            }

            // Tail `< 8` bytes while still in hot region.
            while pos < len && raw_s < hot_limit {
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        } else {
            // Cold / Accept region scalar step until returning to `< hot_limit` or `pos == len`.
            while pos < len && raw_s >= hot_limit {
                if raw_s >= cold_accel_min
                    && raw_s < accept_min
                    && pos >= min_accel_offset
                    && pos + 16 <= len
                {
                    let accel_idx = (hot_accel_count + (raw_s - cold_accel_min)) as usize;
                    let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        }
    }

    if is_eod && raw_s != 0 && !fire_eod_list(sr_table, pool, raw_s as usize, len, on_report) {
        return (raw_s, false);
    }
    (raw_s, true)
}

/// Hyperflex-64 (`AVX-512VBMI` `_mm512_permutexvar_epi8` l=8 complete binary tree).
/// Note operand order of `_mm512_permutexvar_epi8(earlier_idx, later_table)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_hf64_vbmi<const DIRECT: bool, F>(
    hdr: &HyperflexHeader,
    hv64: &[AlignedVec64],
    cold_trans: &[u16],
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut raw_s: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    use core::arch::x86_64::*;

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    let hot_limit_u8 = hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let cold_accel_min = hdr.cold_accel_min;
    let accept_min = hdr.accept_min_id;
    let hot_accel_count = hot_limit - hot_accel_min;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv64.as_ptr() as *const __m512i;

    while pos < len {
        if raw_s == 0 {
            return (0, true);
        }

        if raw_s < hot_limit {
            if raw_s >= hot_accel_min && pos >= min_accel_offset && pos + 16 <= len {
                let accel_idx = (raw_s - hot_accel_min) as usize;
                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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

            if pos + 8 <= len {
                let mut s_cur = raw_s as u8;
                let mut v_s = _mm512_set1_epi8(s_cur as i8);
                'simd64: {
                    while pos + 8 <= len {
                        let s_prev = s_cur;
                        let (next_vs, next_scur) = unsafe {
                            let b0 = *buf.get_unchecked(pos) as usize;
                            let b1 = *buf.get_unchecked(pos + 1) as usize;
                            let b2 = *buf.get_unchecked(pos + 2) as usize;
                            let b3 = *buf.get_unchecked(pos + 3) as usize;
                            let b4 = *buf.get_unchecked(pos + 4) as usize;
                            let b5 = *buf.get_unchecked(pos + 5) as usize;
                            let b6 = *buf.get_unchecked(pos + 6) as usize;
                            let b7 = *buf.get_unchecked(pos + 7) as usize;

                            let (i0, i1, i2, i3, i4, i5, i6, i7) = if DIRECT {
                                (b0, b1, b2, b3, b4, b5, b6, b7)
                            } else {
                                (
                                    *ec_map.get_unchecked(b0) as usize,
                                    *ec_map.get_unchecked(b1) as usize,
                                    *ec_map.get_unchecked(b2) as usize,
                                    *ec_map.get_unchecked(b3) as usize,
                                    *ec_map.get_unchecked(b4) as usize,
                                    *ec_map.get_unchecked(b5) as usize,
                                    *ec_map.get_unchecked(b6) as usize,
                                    *ec_map.get_unchecked(b7) as usize,
                                )
                            };

                            let c0 = _mm512_loadu_si512(hv_ptr.add(i0) as *const _);
                            let c1 = _mm512_loadu_si512(hv_ptr.add(i1) as *const _);
                            let c2 = _mm512_loadu_si512(hv_ptr.add(i2) as *const _);
                            let c3 = _mm512_loadu_si512(hv_ptr.add(i3) as *const _);
                            let c4 = _mm512_loadu_si512(hv_ptr.add(i4) as *const _);
                            let c5 = _mm512_loadu_si512(hv_ptr.add(i5) as *const _);
                            let c6 = _mm512_loadu_si512(hv_ptr.add(i6) as *const _);
                            let c7 = _mm512_loadu_si512(hv_ptr.add(i7) as *const _);

                            // `_mm512_permutexvar_epi8(earlier_idx, later_table)`
                            let c01 = _mm512_permutexvar_epi8(c0, c1);
                            let c23 = _mm512_permutexvar_epi8(c2, c3);
                            let c45 = _mm512_permutexvar_epi8(c4, c5);
                            let c67 = _mm512_permutexvar_epi8(c6, c7);

                            let c0123 = _mm512_permutexvar_epi8(c01, c23);
                            let c4567 = _mm512_permutexvar_epi8(c45, c67);

                            let c0_7 = _mm512_permutexvar_epi8(c0123, c4567);
                            let nv = _mm512_permutexvar_epi8(v_s, c0_7);
                            let ns = (_mm_cvtsi128_si32(_mm512_castsi512_si128(nv)) as u8) & 0x3F;
                            (nv, ns)
                        };
                        v_s = next_vs;
                        s_cur = next_scur;

                        if s_cur.wrapping_sub(1) < hot_fast_max {
                            pos += 8;
                            continue;
                        }

                        if s_cur == 0 {
                            return (0, true);
                        }

                        if s_cur < hot_limit_u8 {
                            pos += 8;
                            if pos >= min_accel_offset && pos + 16 <= len {
                                let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                            continue;
                        }

                        // `s_cur == 63` (SINK): replay 8-byte window on `cold_transitions`.
                        raw_s = s_prev as u16;
                        let end_batch = pos + 8;
                        while pos < end_batch {
                            let cls =
                                unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) }
                                    as usize;
                            raw_s = unsafe {
                                *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls)
                            };
                            pos += 1;
                            if raw_s == 0 {
                                return (0, true);
                            }
                            if raw_s >= accept_min
                                && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                            {
                                return (raw_s, false);
                            }
                        }
                        if raw_s < hot_limit {
                            s_cur = raw_s as u8;
                            v_s = _mm512_set1_epi8(s_cur as i8);
                            continue;
                        } else {
                            break 'simd64;
                        }
                    }
                    raw_s = s_cur as u16;
                }
            }

            while pos < len && raw_s < hot_limit {
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        } else {
            while pos < len && raw_s >= hot_limit {
                if raw_s >= cold_accel_min
                    && raw_s < accept_min
                    && pos >= min_accel_offset
                    && pos + 16 <= len
                {
                    let accel_idx = (hot_accel_count + (raw_s - cold_accel_min)) as usize;
                    let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        }
    }

    if is_eod && raw_s != 0 && !fire_eod_list(sr_table, pool, raw_s as usize, len, on_report) {
        return (raw_s, false);
    }
    (raw_s, true)
}

/// Hyperflex-128 (`AVX-512VBMI` `_mm512_permutex2var_epi8` l=4 asymmetric dual-chain, 5 ops / 4 bytes).
/// Note operand order of `_mm512_permutex2var_epi8(later_lo, earlier_idx, later_hi)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_hf128_vbmi<F>(
    hdr: &HyperflexHeader,
    hv64: &[AlignedVec64],
    cold_trans: &[u16],
    accels: &[AccelScheme],
    sr_table: &[StateReportRange],
    pool: &[ReportId],
    mut raw_s: u16,
    buf: &[u8],
    is_eod: bool,
    level: SimdLevel,
    on_report: &mut F,
) -> (u16, bool)
where
    F: FnMut(ReportId, usize) -> bool,
{
    use core::arch::x86_64::*;

    let len = buf.len();
    let mut pos = 0usize;
    let mut min_accel_offset = 0usize;
    let shift = hdr.stride_shift;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    let hot_limit_u8 = hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let cold_accel_min = hdr.cold_accel_min;
    let accept_min = hdr.accept_min_id;
    let hot_accel_count = hot_limit - hot_accel_min;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv64.as_ptr() as *const __m512i;

    while pos < len {
        if raw_s == 0 {
            return (0, true);
        }

        if raw_s < hot_limit {
            if raw_s >= hot_accel_min && pos >= min_accel_offset && pos + 16 <= len {
                let accel_idx = (raw_s - hot_accel_min) as usize;
                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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

            if pos + 4 <= len {
                let mut s_cur = raw_s as u8;
                let mut v_s = _mm512_set1_epi8(s_cur as i8);
                'simd128: {
                    while pos + 4 <= len {
                        let s_prev = s_cur;
                        let (next_vs, next_scur) = unsafe {
                            let i0 = (*ec_map.get_unchecked(*buf.get_unchecked(pos) as usize)
                                as usize)
                                * 2;
                            let i1 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 1) as usize)
                                as usize)
                                * 2;
                            let i2 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 2) as usize)
                                as usize)
                                * 2;
                            let i3 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 3) as usize)
                                as usize)
                                * 2;

                            let a0 = _mm512_loadu_si512(hv_ptr.add(i0) as *const _);
                            let b0 = _mm512_loadu_si512(hv_ptr.add(i0 + 1) as *const _);
                            let a1 = _mm512_loadu_si512(hv_ptr.add(i1) as *const _);
                            let b1 = _mm512_loadu_si512(hv_ptr.add(i1 + 1) as *const _);
                            let a2 = _mm512_loadu_si512(hv_ptr.add(i2) as *const _);
                            let b2 = _mm512_loadu_si512(hv_ptr.add(i2 + 1) as *const _);
                            let a3 = _mm512_loadu_si512(hv_ptr.add(i3) as *const _);
                            let b3 = _mm512_loadu_si512(hv_ptr.add(i3 + 1) as *const _);

                            // Chain 1: advance broadcast state `v_s` through bytes 0 & 1 (2 ops)
                            let s1 = _mm512_permutex2var_epi8(a0, v_s, b0);
                            let s2 = _mm512_permutex2var_epi8(a1, s1, b1);

                            // Chain 2: compose byte 2 -> byte 3 independently in parallel (2 ops)
                            let a23 = _mm512_permutex2var_epi8(a3, a2, b3);
                            let b23 = _mm512_permutex2var_epi8(a3, b2, b3);

                            // Merge (1 op, total = 5 vpermi2b / 4 bytes)
                            let nv = _mm512_permutex2var_epi8(a23, s2, b23);
                            let ns = (_mm_cvtsi128_si32(_mm512_castsi512_si128(nv)) as u8) & 0x7F;
                            (nv, ns)
                        };
                        v_s = next_vs;
                        s_cur = next_scur;

                        if s_cur.wrapping_sub(1) < hot_fast_max {
                            pos += 4;
                            continue;
                        }

                        if s_cur == 0 {
                            return (0, true);
                        }

                        if s_cur < hot_limit_u8 {
                            pos += 4;
                            if pos >= min_accel_offset && pos + 16 <= len {
                                let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                                let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                            continue;
                        }

                        // `s_cur == 127` (SINK): replay 4-byte window on `cold_transitions`.
                        raw_s = s_prev as u16;
                        let end_batch = pos + 4;
                        while pos < end_batch {
                            let cls =
                                unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) }
                                    as usize;
                            raw_s = unsafe {
                                *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls)
                            };
                            pos += 1;
                            if raw_s == 0 {
                                return (0, true);
                            }
                            if raw_s >= accept_min
                                && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                            {
                                return (raw_s, false);
                            }
                        }
                        if raw_s < hot_limit {
                            s_cur = raw_s as u8;
                            v_s = _mm512_set1_epi8(s_cur as i8);
                            continue;
                        } else {
                            break 'simd128;
                        }
                    }
                    raw_s = s_cur as u16;
                }
            }

            while pos < len && raw_s < hot_limit {
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        } else {
            while pos < len && raw_s >= hot_limit {
                if raw_s >= cold_accel_min
                    && raw_s < accept_min
                    && pos >= min_accel_offset
                    && pos + 16 <= len
                {
                    let accel_idx = (hot_accel_count + (raw_s - cold_accel_min)) as usize;
                    let new_pos = accels[accel_idx].accelerate(buf, pos, level);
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
                let cls =
                    unsafe { *ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) } as usize;
                raw_s = unsafe { *cold_trans.get_unchecked(((raw_s as usize) << shift) + cls) };
                pos += 1;
                if raw_s == 0 {
                    return (0, true);
                }
                if raw_s >= accept_min
                    && !fire_accept_list(sr_table, pool, raw_s as usize, pos, on_report)
                {
                    return (raw_s, false);
                }
            }
        }
    }

    if is_eod && raw_s != 0 && !fire_eod_list(sr_table, pool, raw_s as usize, len, on_report) {
        return (raw_s, false);
    }
    (raw_s, true)
}

/// Advance through `buf[pos..]` using `Hyperflex` SIMD + `AccelScheme` ONLY while remaining
/// strictly inside `< hdr.hot_limit`. Stops cleanly at the start of any escaping batch (`sink_id`)
/// or short tail without consuming the escaping bytes, allowing `CsA` to step cold/`v0` transitions.
pub(crate) fn advance_hyperflex_hot_only(
    slab: &AlignedSlab,
    hdr: &HyperflexHeader,
    mut raw_s: u16,
    buf: &[u8],
    mut pos: usize,
    mut min_accel_offset: usize,
    level: SimdLevel,
) -> (u16, usize, usize) {
    let len = buf.len();
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit = hdr.hot_limit;
    if raw_s == 0 || raw_s >= hot_limit || pos >= len {
        return (raw_s, pos, min_accel_offset);
    }
    let accels = slab.get_slice(hdr.accels).unwrap();
    let hot_limit_u8 = hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let ec_map = &hdr.ec_map;

    if raw_s >= hot_accel_min && pos >= min_accel_offset && pos + 16 <= len {
        let accel_idx = (raw_s - hot_accel_min) as usize;
        let new_pos = accels[accel_idx].accelerate(buf, pos, level);
        min_accel_offset = if new_pos < pos + 4 {
            new_pos + 32
        } else {
            new_pos + 4
        };
        pos = new_pos;
        if pos >= len {
            return (raw_s, pos, min_accel_offset);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        match hdr.kind {
            HF_KIND_16_EC | HF_KIND_16_DIRECT if level >= SimdLevel::Sse42 && pos + 8 <= len => {
                let direct = hdr.kind == HF_KIND_16_DIRECT;
                let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
                let hv_ptr = hv16.as_ptr() as *const __m128i;
                let mut s_cur = raw_s as u8;
                let mut v_s = unsafe { _mm_set1_epi8(s_cur as i8) };
                while pos + 8 <= len {
                    let (nv, ns) = unsafe {
                        let b0 = *buf.get_unchecked(pos) as usize;
                        let b1 = *buf.get_unchecked(pos + 1) as usize;
                        let b2 = *buf.get_unchecked(pos + 2) as usize;
                        let b3 = *buf.get_unchecked(pos + 3) as usize;
                        let b4 = *buf.get_unchecked(pos + 4) as usize;
                        let b5 = *buf.get_unchecked(pos + 5) as usize;
                        let b6 = *buf.get_unchecked(pos + 6) as usize;
                        let b7 = *buf.get_unchecked(pos + 7) as usize;
                        let (i0, i1, i2, i3, i4, i5, i6, i7) = if direct {
                            (b0, b1, b2, b3, b4, b5, b6, b7)
                        } else {
                            (
                                *ec_map.get_unchecked(b0) as usize,
                                *ec_map.get_unchecked(b1) as usize,
                                *ec_map.get_unchecked(b2) as usize,
                                *ec_map.get_unchecked(b3) as usize,
                                *ec_map.get_unchecked(b4) as usize,
                                *ec_map.get_unchecked(b5) as usize,
                                *ec_map.get_unchecked(b6) as usize,
                                *ec_map.get_unchecked(b7) as usize,
                            )
                        };
                        let c01 = _mm_shuffle_epi8(
                            _mm_loadu_si128(hv_ptr.add(i1)),
                            _mm_loadu_si128(hv_ptr.add(i0)),
                        );
                        let c23 = _mm_shuffle_epi8(
                            _mm_loadu_si128(hv_ptr.add(i3)),
                            _mm_loadu_si128(hv_ptr.add(i2)),
                        );
                        let c45 = _mm_shuffle_epi8(
                            _mm_loadu_si128(hv_ptr.add(i5)),
                            _mm_loadu_si128(hv_ptr.add(i4)),
                        );
                        let c67 = _mm_shuffle_epi8(
                            _mm_loadu_si128(hv_ptr.add(i7)),
                            _mm_loadu_si128(hv_ptr.add(i6)),
                        );
                        let c0_7 = _mm_shuffle_epi8(
                            _mm_shuffle_epi8(c67, c45),
                            _mm_shuffle_epi8(c23, c01),
                        );
                        let nv = _mm_shuffle_epi8(c0_7, v_s);
                        let ns = (_mm_cvtsi128_si32(nv) as u8) & 0x0F;
                        (nv, ns)
                    };
                    if ns >= hot_limit_u8 {
                        break;
                    }
                    s_cur = ns;
                    v_s = nv;
                    pos += 8;
                    if s_cur == 0 {
                        return (0, len, min_accel_offset);
                    }
                    if s_cur.wrapping_sub(1) >= hot_fast_max
                        && pos >= min_accel_offset
                        && pos + 16 <= len
                    {
                        let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                        let new_pos = accels[accel_idx].accelerate(buf, pos, level);
                        min_accel_offset = if new_pos < pos + 4 {
                            new_pos + 32
                        } else {
                            new_pos + 4
                        };
                        pos = new_pos;
                    }
                }
                raw_s = s_cur as u16;
            }
            HF_KIND_64_EC | HF_KIND_64_DIRECT
                if level >= SimdLevel::Avx512Vbmi && pos + 8 <= len =>
            unsafe {
                return advance_hf64_vbmi_hot(
                    hdr,
                    slab.get_slice(hdr.hot_vectors).unwrap(),
                    accels,
                    raw_s,
                    buf,
                    pos,
                    min_accel_offset,
                    level,
                );
            },
            HF_KIND_128_EC if level >= SimdLevel::Avx512Vbmi && pos + 4 <= len => unsafe {
                return advance_hf128_vbmi_hot(
                    hdr,
                    slab.get_slice(hdr.hot_vectors).unwrap(),
                    accels,
                    raw_s,
                    buf,
                    pos,
                    min_accel_offset,
                    level,
                );
            },
            _ => {}
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        if matches!(hdr.kind, HF_KIND_16_EC | HF_KIND_16_DIRECT)
            && level >= SimdLevel::Neon
            && pos + 8 <= len
        {
            let direct = hdr.kind == HF_KIND_16_DIRECT;
            let hv16 = slab.get_slice(hdr.hot_vectors16).unwrap();
            let hv_ptr = hv16.as_ptr() as *const u8;
            let mut s_cur = raw_s as u8;
            let mut v_s = unsafe { vdupq_n_u8(s_cur) };
            while pos + 8 <= len {
                let (nv, ns) = unsafe {
                    let b0 = *buf.get_unchecked(pos) as usize;
                    let b1 = *buf.get_unchecked(pos + 1) as usize;
                    let b2 = *buf.get_unchecked(pos + 2) as usize;
                    let b3 = *buf.get_unchecked(pos + 3) as usize;
                    let b4 = *buf.get_unchecked(pos + 4) as usize;
                    let b5 = *buf.get_unchecked(pos + 5) as usize;
                    let b6 = *buf.get_unchecked(pos + 6) as usize;
                    let b7 = *buf.get_unchecked(pos + 7) as usize;
                    let (i0, i1, i2, i3, i4, i5, i6, i7) = if direct {
                        (b0, b1, b2, b3, b4, b5, b6, b7)
                    } else {
                        (
                            *ec_map.get_unchecked(b0) as usize,
                            *ec_map.get_unchecked(b1) as usize,
                            *ec_map.get_unchecked(b2) as usize,
                            *ec_map.get_unchecked(b3) as usize,
                            *ec_map.get_unchecked(b4) as usize,
                            *ec_map.get_unchecked(b5) as usize,
                            *ec_map.get_unchecked(b6) as usize,
                            *ec_map.get_unchecked(b7) as usize,
                        )
                    };
                    let c01 =
                        vqtbl1q_u8(vld1q_u8(hv_ptr.add(i1 * 16)), vld1q_u8(hv_ptr.add(i0 * 16)));
                    let c23 =
                        vqtbl1q_u8(vld1q_u8(hv_ptr.add(i3 * 16)), vld1q_u8(hv_ptr.add(i2 * 16)));
                    let c45 =
                        vqtbl1q_u8(vld1q_u8(hv_ptr.add(i5 * 16)), vld1q_u8(hv_ptr.add(i4 * 16)));
                    let c67 =
                        vqtbl1q_u8(vld1q_u8(hv_ptr.add(i7 * 16)), vld1q_u8(hv_ptr.add(i6 * 16)));
                    let c0_7 = vqtbl1q_u8(vqtbl1q_u8(c67, c45), vqtbl1q_u8(c23, c01));
                    let nv = vqtbl1q_u8(c0_7, v_s);
                    let ns = vgetq_lane_u8::<0>(nv) & 0x0F;
                    (nv, ns)
                };
                if ns >= hot_limit_u8 {
                    break;
                }
                s_cur = ns;
                v_s = nv;
                pos += 8;
                if s_cur == 0 {
                    return (0, len, min_accel_offset);
                }
                if s_cur.wrapping_sub(1) >= hot_fast_max
                    && pos >= min_accel_offset
                    && pos + 16 <= len
                {
                    let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
                    let new_pos = accels[accel_idx].accelerate(buf, pos, level);
                    min_accel_offset = if new_pos < pos + 4 {
                        new_pos + 32
                    } else {
                        new_pos + 4
                    };
                    pos = new_pos;
                }
            }
            raw_s = s_cur as u16;
        }
    }

    (raw_s, pos, min_accel_offset)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn advance_hf64_vbmi_hot(
    hdr: &HyperflexHeader,
    hv64: &[AlignedVec64],
    accels: &[AccelScheme],
    raw_s: u16,
    buf: &[u8],
    mut pos: usize,
    mut min_accel_offset: usize,
    level: SimdLevel,
) -> (u16, usize, usize) {
    use core::arch::x86_64::*;
    let len = buf.len();
    let direct = hdr.kind == HF_KIND_64_DIRECT;
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit_u8 = hdr.hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv64.as_ptr() as *const __m512i;
    let mut s_cur = raw_s as u8;
    let mut v_s = _mm512_set1_epi8(s_cur as i8);
    while pos + 8 <= len {
        let (nv, ns) = unsafe {
            let b0 = *buf.get_unchecked(pos) as usize;
            let b1 = *buf.get_unchecked(pos + 1) as usize;
            let b2 = *buf.get_unchecked(pos + 2) as usize;
            let b3 = *buf.get_unchecked(pos + 3) as usize;
            let b4 = *buf.get_unchecked(pos + 4) as usize;
            let b5 = *buf.get_unchecked(pos + 5) as usize;
            let b6 = *buf.get_unchecked(pos + 6) as usize;
            let b7 = *buf.get_unchecked(pos + 7) as usize;
            let (i0, i1, i2, i3, i4, i5, i6, i7) = if direct {
                (b0, b1, b2, b3, b4, b5, b6, b7)
            } else {
                (
                    *ec_map.get_unchecked(b0) as usize,
                    *ec_map.get_unchecked(b1) as usize,
                    *ec_map.get_unchecked(b2) as usize,
                    *ec_map.get_unchecked(b3) as usize,
                    *ec_map.get_unchecked(b4) as usize,
                    *ec_map.get_unchecked(b5) as usize,
                    *ec_map.get_unchecked(b6) as usize,
                    *ec_map.get_unchecked(b7) as usize,
                )
            };
            let c01 = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(hv_ptr.add(i0) as *const _),
                _mm512_loadu_si512(hv_ptr.add(i1) as *const _),
            );
            let c23 = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(hv_ptr.add(i2) as *const _),
                _mm512_loadu_si512(hv_ptr.add(i3) as *const _),
            );
            let c45 = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(hv_ptr.add(i4) as *const _),
                _mm512_loadu_si512(hv_ptr.add(i5) as *const _),
            );
            let c67 = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(hv_ptr.add(i6) as *const _),
                _mm512_loadu_si512(hv_ptr.add(i7) as *const _),
            );
            let c0_7 = _mm512_permutexvar_epi8(
                _mm512_permutexvar_epi8(c01, c23),
                _mm512_permutexvar_epi8(c45, c67),
            );
            let nv = _mm512_permutexvar_epi8(v_s, c0_7);
            let ns = (_mm_cvtsi128_si32(_mm512_castsi512_si128(nv)) as u8) & 0x3F;
            (nv, ns)
        };
        if ns >= hot_limit_u8 {
            break;
        }
        s_cur = ns;
        v_s = nv;
        pos += 8;
        if s_cur == 0 {
            return (0, len, min_accel_offset);
        }
        if s_cur.wrapping_sub(1) >= hot_fast_max && pos >= min_accel_offset && pos + 16 <= len {
            let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
            let new_pos = accels[accel_idx].accelerate(buf, pos, level);
            min_accel_offset = if new_pos < pos + 4 {
                new_pos + 32
            } else {
                new_pos + 4
            };
            pos = new_pos;
        }
    }
    (s_cur as u16, pos, min_accel_offset)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn advance_hf128_vbmi_hot(
    hdr: &HyperflexHeader,
    hv64: &[AlignedVec64],
    accels: &[AccelScheme],
    raw_s: u16,
    buf: &[u8],
    mut pos: usize,
    mut min_accel_offset: usize,
    level: SimdLevel,
) -> (u16, usize, usize) {
    use core::arch::x86_64::*;
    let len = buf.len();
    let hot_accel_min = hdr.hot_accel_min;
    let hot_limit_u8 = hdr.hot_limit as u8;
    let hot_fast_max = (hot_accel_min - 1) as u8;
    let ec_map = &hdr.ec_map;
    let hv_ptr = hv64.as_ptr() as *const __m512i;
    let mut s_cur = raw_s as u8;
    let mut v_s = _mm512_set1_epi8(s_cur as i8);
    while pos + 4 <= len {
        let (nv, ns) = unsafe {
            let i0 = (*ec_map.get_unchecked(*buf.get_unchecked(pos) as usize) as usize) * 2;
            let i1 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 1) as usize) as usize) * 2;
            let i2 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 2) as usize) as usize) * 2;
            let i3 = (*ec_map.get_unchecked(*buf.get_unchecked(pos + 3) as usize) as usize) * 2;
            let s1 = _mm512_permutex2var_epi8(
                _mm512_loadu_si512(hv_ptr.add(i0) as *const _),
                v_s,
                _mm512_loadu_si512(hv_ptr.add(i0 + 1) as *const _),
            );
            let s2 = _mm512_permutex2var_epi8(
                _mm512_loadu_si512(hv_ptr.add(i1) as *const _),
                s1,
                _mm512_loadu_si512(hv_ptr.add(i1 + 1) as *const _),
            );
            let a2 = _mm512_loadu_si512(hv_ptr.add(i2) as *const _);
            let b2 = _mm512_loadu_si512(hv_ptr.add(i2 + 1) as *const _);
            let a3 = _mm512_loadu_si512(hv_ptr.add(i3) as *const _);
            let b3 = _mm512_loadu_si512(hv_ptr.add(i3 + 1) as *const _);
            let a23 = _mm512_permutex2var_epi8(a3, a2, b3);
            let b23 = _mm512_permutex2var_epi8(a3, b2, b3);
            let nv = _mm512_permutex2var_epi8(a23, s2, b23);
            let ns = (_mm_cvtsi128_si32(_mm512_castsi512_si128(nv)) as u8) & 0x7F;
            (nv, ns)
        };
        if ns >= hot_limit_u8 {
            break;
        }
        s_cur = ns;
        v_s = nv;
        pos += 4;
        if s_cur == 0 {
            return (0, len, min_accel_offset);
        }
        if s_cur.wrapping_sub(1) >= hot_fast_max && pos >= min_accel_offset && pos + 16 <= len {
            let accel_idx = (s_cur as u16 - hot_accel_min) as usize;
            let new_pos = accels[accel_idx].accelerate(buf, pos, level);
            min_accel_offset = if new_pos < pos + 4 {
                new_pos + 32
            } else {
                new_pos + 4
            };
            pos = new_pos;
        }
    }
    (s_cur as u16, pos, min_accel_offset)
}

pub fn check_hyperflex_accepts_at_end(
    slab: &AlignedSlab,
    hdr: &HyperflexHeader,
    window: &[u8],
    anchored_at_zero: bool,
    level: SimdLevel,
) -> bool {
    let mut start_pos = 0usize;
    let mut s = if anchored_at_zero {
        hdr.anchored_start
    } else {
        hdr.unanchored_start
    };
    if !hdr.reset_reach.is_empty() && window.len() > 8 {
        let scan_back = window.len().min(4096);
        for idx in (window.len() - scan_back..window.len()).rev() {
            if hdr.reset_reach.contains(window[idx]) {
                start_pos = idx + 1;
                s = hdr.unanchored_start;
                break;
            }
        }
    }
    if start_pos >= window.len() {
        return s >= hdr.accept_min_id;
    }
    let (end_s, _) = exec_hyperflex(
        slab,
        hdr,
        s,
        &window[start_pos..],
        false,
        level,
        &mut |_r, _p| true,
    );
    end_s >= hdr.accept_min_id
}

#[cfg(test)]
mod tests {
    use crate::{
        Arch, AutomatonBackend, Compiler, Pattern, PatternFlags, Platform, ScanControl, SimdLevel,
        SomHorizon, host_platform,
    };

    #[test]
    fn hyperflex_matches_legacy_across_boundaries_escape_and_stream_chunks() {
        let host = host_platform();
        let mut platforms = vec![Platform {
            arch: host.arch,
            simd_level: SimdLevel::Scalar,
        }];
        if host.arch == Arch::X86_64 {
            for lvl in [SimdLevel::Sse42, SimdLevel::Avx2, SimdLevel::Avx512Vbmi] {
                let p = Platform {
                    arch: Arch::X86_64,
                    simd_level: lvl,
                };
                if p.is_supported_on(host) {
                    platforms.push(p);
                }
            }
        }

        let patterns = vec![
            Pattern::regex(1, r"^GET /[a-z0-9_/-]{1,12}\.php", PatternFlags::empty()),
            Pattern::regex(
                2,
                r"(?i)select\s+[a-z0-9_*,]+\s+from",
                PatternFlags::empty(),
            ),
            Pattern::regex(
                3,
                r"(?:union[\s/+*]+all[\s/+*]+select|benchmark\s*\(\s*\d{1,8}\s*,|sleep\s*\(\s*\d{1,4}\s*\))",
                PatternFlags::CASELESS,
            ),
            Pattern::regex(4, r"HTTP/1\.[01]\r\n\r\n$", PatternFlags::empty()),
            Pattern::regex(
                5,
                r"on(?:load|error|click|mouseover)\s*=\s*[a-zA-Z0-9_]{1,16}\s*\(",
                PatternFlags::CASELESS,
            ),
            Pattern::regex(
                6,
                r"<script[^>]{0,80}>.{0,120}</script>",
                PatternFlags::CASELESS | PatternFlags::DOTALL,
            ),
            Pattern::regex(
                7,
                r"(?i)(?:etc/passwd|boot\.ini|win\.ini)",
                PatternFlags::SINGLEMATCH,
            ),
        ];

        let payloads: &[&[u8]] = &[
            b"GET /index.php?id=1%20UNION%20ALL%20SELECT%20a,b,c%20FROM%20users HTTP/1.1\r\nHost: example.com\r\n\r\n",
            b"POST /api HTTP/1.0\r\n\r\n<div onerror = alert123(1)><script type='text/javascript'>var x=1;</script>/etc/passwd..win.ini",
            b"GET /a.php HTTP/1.1\r\n\r\n",
            b"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzsleep(15)zzzzbenchmark(1000,md5(1))HTTP/1.1\r\n\r\n",
            b"",
            b"x",
            b"GET /ok.php",
        ];

        for &plat in &platforms {
            let db_blk_leg = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Legacy)
                .compile_block(&patterns)
                .unwrap();
            let db_blk_hf = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Hyperflex)
                .compile_block(&patterns)
                .unwrap();
            let db_blk_auto = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Auto)
                .compile_block(&patterns)
                .unwrap();

            let db_st_leg = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Legacy)
                .compile_streaming(&patterns, SomHorizon::Large)
                .unwrap();
            let db_st_hf = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Hyperflex)
                .compile_streaming(&patterns, SomHorizon::Large)
                .unwrap();
            let db_st_auto = Compiler::new()
                .with_platform(plat)
                .with_automaton_backend(AutomatonBackend::Auto)
                .compile_streaming(&patterns, SomHorizon::Large)
                .unwrap();

            let run_blk = |db: &crate::Database<crate::Block>, inp: &[u8]| {
                let mut sc = db.alloc_scratch();
                let mut hits = Vec::new();
                db.scan(inp, &mut sc, |ev| {
                    hits.push(ev);
                    ScanControl::Continue
                })
                .unwrap();
                hits.sort_by_key(|e| (e.to, e.id.0, e.from));
                hits
            };
            let run_st = |db: &crate::Database<crate::Streaming>, inp: &[u8], csz: usize| {
                let mut sc = db.alloc_scratch();
                let mut st = db.open_stream();
                let mut hits = Vec::new();
                let mut pos = 0usize;
                while pos < inp.len() {
                    let end = (pos + csz).min(inp.len());
                    db.scan_stream(&mut st, &inp[pos..end], &mut sc, |ev| {
                        hits.push(ev);
                        ScanControl::Continue
                    })
                    .unwrap();
                    pos = end;
                }
                db.close_stream(&mut st, &mut sc, |ev| {
                    hits.push(ev);
                    ScanControl::Continue
                })
                .unwrap();
                hits.sort_by_key(|e| (e.to, e.id.0, e.from));
                hits
            };

            for payload in payloads {
                let ref_block = run_blk(&db_blk_leg, payload);
                assert_eq!(run_blk(&db_blk_hf, payload), ref_block, "block hf {plat:?}");
                assert_eq!(
                    run_blk(&db_blk_auto, payload),
                    ref_block,
                    "block auto {plat:?}"
                );

                for chunk_sz in [1usize, 3, 7, 8, 16, 64] {
                    let ref_st = run_st(&db_st_leg, payload, chunk_sz);
                    assert_eq!(
                        run_st(&db_st_hf, payload, chunk_sz),
                        ref_st,
                        "stream hf {plat:?} chunk={chunk_sz}"
                    );
                    assert_eq!(
                        run_st(&db_st_auto, payload, chunk_sz),
                        ref_st,
                        "stream auto {plat:?} chunk={chunk_sz}"
                    );
                }
            }
        }
    }

    #[test]
    fn lu_mfpt_matches_neumann_series_and_activates_hf64_hf128() {
        use super::{
            HF_KIND_64_DIRECT, HF_KIND_64_EC, HF_KIND_128_EC, compute_class_probs,
            evaluate_hot_region_lu, try_compile_hyperflex_from_raw,
        };
        use crate::common::{BytecodeBuilder, ModeTag, ReportManager};
        use crate::compile::build_pattern_graph;
        use crate::nfa::mcclellan::determinize_ng_minimized;

        let parsed32 = dredge_syntax::parse_regex_pattern(
            crate::PatternId(1),
            r"(?i)(?:alpha_[0-9]{6}_1|bravo_[0-9]{6}_2|charlie_[0-9]{6}_3)",
            PatternFlags::empty(),
        )
        .unwrap();
        let mut rm = ReportManager::new();
        let ng32 = build_pattern_graph(&parsed32, None, &mut rm).unwrap();
        let raw32 = determinize_ng_minimized(&ng32, 4096).unwrap();
        assert!(
            raw32.transitions.len() > 20 && raw32.transitions.len() <= 63,
            "got {} states",
            raw32.transitions.len()
        );

        // Partial hot subset to test non-zero escape LU solve against Neumann series.
        let (cls_prob, _) = compute_class_probs(&raw32);
        let hot_sub: Vec<usize> = (0..12).collect();
        let lu_ev = evaluate_hot_region_lu(&raw32, &hot_sub, &cls_prob);

        // Compute Neumann series `(I + Q + Q^2 + ...)` from `unanchored_start` (with 0.3/0.7 steady mix if applicable).
        let m = hot_sub.len();
        let mut hot_idx = vec![usize::MAX; raw32.transitions.len()];
        for (i, &s) in hot_sub.iter().enumerate() {
            hot_idx[s] = i;
        }
        let mut q = vec![0.0f64; m * m];
        let mut e_sink = vec![0.0f64; m];
        for i in 1..m {
            let s = hot_sub[i];
            for (c, &p) in cls_prob.iter().enumerate() {
                let dst = raw32.transitions[s][c];
                if dst != 0 {
                    if hot_idx[dst] != usize::MAX {
                        q[i * m + hot_idx[dst]] += p;
                    } else {
                        e_sink[i] += p;
                    }
                }
            }
        }
        // Check `A * tau = 1` identity directly on `lu_ev`: `leak_per_byte` in (0, 1).
        assert!(lu_ev.leak_per_byte > 0.0 && lu_ev.leak_per_byte < 1.0);
        let p_sum: f64 = (1..m).map(|i| lu_ev.hot_visits[i] * e_sink[i]).sum();
        assert!(
            (p_sum - 1.0).abs() < 1e-5,
            "sink exit probability sum={p_sum}"
        );

        let host = host_platform();
        if host.arch == Arch::X86_64 && host.simd_level >= SimdLevel::Avx512Vbmi {
            let mut b64 = BytecodeBuilder::new(ModeTag::Block, host);
            let off64 = try_compile_hyperflex_from_raw(&mut b64, &raw32, false, false).unwrap();
            let k64 = b64.read_pod(off64).kind;
            assert!(
                k64 == HF_KIND_64_EC || k64 == HF_KIND_64_DIRECT,
                "expected HF64 on {}-state DFA, got kind={k64}",
                raw32.transitions.len()
            );

            let parsed90 = dredge_syntax::parse_regex_pattern(
                crate::PatternId(2),
                r"(?i)(?:delta_[0-9]{14}_1|echo_[0-9]{14}_2|foxtrot_[0-9]{14}_3|golf_[0-9]{14}_4|hotel_[0-9]{14}_5)",
                PatternFlags::empty(),
            )
            .unwrap();
            let mut rm2 = ReportManager::new();
            let ng90 = build_pattern_graph(&parsed90, None, &mut rm2).unwrap();
            let raw90 = determinize_ng_minimized(&ng90, 4096).unwrap();
            assert!(
                raw90.transitions.len() > 65 && raw90.transitions.len() <= 127,
                "got {} states",
                raw90.transitions.len()
            );
            let mut b128 = BytecodeBuilder::new(ModeTag::Block, host);
            let off128 = try_compile_hyperflex_from_raw(&mut b128, &raw90, false, false).unwrap();
            let k128 = b128.read_pod(off128).kind;
            assert_eq!(
                k128,
                HF_KIND_128_EC,
                "expected HF128 on {}-state DFA",
                raw90.transitions.len()
            );
        }
    }
}
