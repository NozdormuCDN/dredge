use crate::common::{CharReach, CompileError, ReportId};
use crate::compile::ng::{NG_NUM_SPECIALS, NG_START, NG_START_DS, NgGraph, reduce_graph};
use dredge_syntax::PatternId;
use rustc_hash::FxHashSet;
use smallvec::SmallVec;

#[derive(Clone, Copy)]
enum FuzzyRawNode {
    Eps,
    Byte(CharReach),
}

pub fn apply_fuzzy_graph(
    base: &NgGraph,
    distance: u32,
    hamming: bool,
    allow_empty: bool,
    id: PatternId,
) -> Result<NgGraph, CompileError> {
    if distance == 0 {
        return Ok(base.clone());
    }
    if !base.chains.is_empty() {
        return Err(CompileError::ResourceLimit {
            id,
            reason: "bounded repeat exceeds maximum unroll limit",
        });
    }
    if distance > 16 {
        return Err(CompileError::ResourceLimit {
            id,
            reason: "approximate distance exceeds limit",
        });
    }

    let k = distance as usize;
    let m = base.vertices.len() - NG_NUM_SPECIALS;
    if m == 0 {
        return Ok(base.clone());
    }

    if hamming {
        return build_hamming_graph(base, k, id);
    }

    let mut nodes: Vec<FuzzyRawNode> = Vec::new();
    let mut edges: Vec<Vec<usize>> = Vec::new();
    let mut add_node = |n: FuzzyRawNode, edges: &mut Vec<Vec<usize>>| -> usize {
        let idx = nodes.len();
        nodes.push(n);
        edges.push(Vec::new());
        idx
    };

    let raw_anch = add_node(FuzzyRawNode::Eps, &mut edges);
    let raw_unanch = add_node(FuzzyRawNode::Eps, &mut edges);
    let raw_accept = add_node(FuzzyRawNode::Eps, &mut edges);
    let raw_eod = add_node(FuzzyRawNode::Eps, &mut edges);

    let mut in_eps = vec![vec![0usize; k + 1]; m];
    let mut out_eps = vec![vec![0usize; k + 1]; m];
    for i in 0..m {
        for d in 0..=k {
            in_eps[i][d] = add_node(FuzzyRawNode::Eps, &mut edges);
            out_eps[i][d] = add_node(FuzzyRawNode::Eps, &mut edges);
        }
    }

    let mut start_ins_out = vec![0usize; k + 1];
    start_ins_out[0] = raw_anch;
    for d in 0..k {
        let ins_byte = add_node(FuzzyRawNode::Byte(CharReach::all()), &mut edges);
        let next_eps = add_node(FuzzyRawNode::Eps, &mut edges);
        edges[start_ins_out[d]].push(ins_byte);
        edges[ins_byte].push(next_eps);
        start_ins_out[d + 1] = next_eps;
    }

    for &dst in &base.vertices[NG_START].succs {
        if dst >= NG_NUM_SPECIALS {
            let j = dst - NG_NUM_SPECIALS;
            for d in 0..=k {
                edges[start_ins_out[d]].push(in_eps[j][d]);
            }
        }
    }
    for &dst in &base.vertices[NG_START_DS].succs {
        if dst >= NG_NUM_SPECIALS {
            let j = dst - NG_NUM_SPECIALS;
            edges[raw_unanch].push(in_eps[j][0]);
            edges[raw_anch].push(in_eps[j][0]);
        }
    }

    for i in 0..m {
        let bv = &base.vertices[NG_NUM_SPECIALS + i];
        let comp_reach = !bv.reach;

        for d in 0..=k {
            let exact_b = add_node(FuzzyRawNode::Byte(bv.reach), &mut edges);
            edges[in_eps[i][d]].push(exact_b);
            edges[exact_b].push(out_eps[i][d]);

            if d < k && !bv.pinned {
                if !comp_reach.is_empty() {
                    let sub_b = add_node(FuzzyRawNode::Byte(comp_reach), &mut edges);
                    edges[in_eps[i][d]].push(sub_b);
                    edges[sub_b].push(out_eps[i][d + 1]);
                }

                edges[in_eps[i][d]].push(out_eps[i][d + 1]);

                let ins_b = add_node(FuzzyRawNode::Byte(CharReach::all()), &mut edges);
                edges[out_eps[i][d]].push(ins_b);
                edges[ins_b].push(out_eps[i][d + 1]);
            }

            for &dst in &bv.succs {
                if dst >= NG_NUM_SPECIALS {
                    let j = dst - NG_NUM_SPECIALS;
                    edges[out_eps[i][d]].push(in_eps[j][d]);
                }
            }
            if !bv.accept_reports.is_empty() {
                edges[out_eps[i][d]].push(raw_accept);
            }
            if !bv.eod_reports.is_empty() {
                edges[out_eps[i][d]].push(raw_eod);
            }
        }
    }

    let mut out_accept_map: Vec<SmallVec<[ReportId; 2]>> = vec![SmallVec::new(); nodes.len()];
    let mut out_eod_map: Vec<SmallVec<[ReportId; 2]>> = vec![SmallVec::new(); nodes.len()];
    for i in 0..m {
        let bv = &base.vertices[NG_NUM_SPECIALS + i];
        for d in 0..=k {
            out_accept_map[out_eps[i][d]] = bv.accept_reports.clone();
            out_eod_map[out_eps[i][d]] = bv.eod_reports.clone();
        }
    }

    let eps_reach =
        |origin: usize| -> (Vec<usize>, SmallVec<[ReportId; 2]>, SmallVec<[ReportId; 2]>) {
            let mut visited = FxHashSet::default();
            let mut stack = vec![origin];
            let mut byte_targets = Vec::new();
            let mut accs = SmallVec::new();
            let mut eods = SmallVec::new();

            while let Some(u) = stack.pop() {
                if !visited.insert(u) {
                    continue;
                }
                for &r in &out_accept_map[u] {
                    if !accs.contains(&r) {
                        accs.push(r);
                    }
                }
                for &r in &out_eod_map[u] {
                    if !eods.contains(&r) {
                        eods.push(r);
                    }
                }
                for &nxt in &edges[u] {
                    if nxt == raw_accept || nxt == raw_eod {
                        continue;
                    }
                    match nodes[nxt] {
                        FuzzyRawNode::Eps => stack.push(nxt),
                        FuzzyRawNode::Byte(_) => {
                            if !byte_targets.contains(&nxt) {
                                byte_targets.push(nxt);
                            }
                        }
                    }
                }
            }
            (byte_targets, accs, eods)
        };

    let mut ng = NgGraph::new();
    let mut raw_to_ng = vec![usize::MAX; nodes.len()];
    for (idx, n) in nodes.iter().enumerate() {
        if let FuzzyRawNode::Byte(reach) = n {
            raw_to_ng[idx] = ng.add_vertex(*reach);
        }
    }

    let (anch_tgts, anch_accs, anch_eods) = eps_reach(raw_anch);
    let (unanch_tgts, unanch_accs, unanch_eods) = eps_reach(raw_unanch);

    if (!anch_accs.is_empty()
        || !anch_eods.is_empty()
        || !unanch_accs.is_empty()
        || !unanch_eods.is_empty())
        && !allow_empty
    {
        return Err(CompileError::MatchesEmpty { id });
    }
    for r in anch_accs {
        ng.add_accept_report(NG_START, r);
    }
    for r in anch_eods {
        ng.add_eod_report(NG_START, r);
    }
    for r in unanch_accs {
        ng.add_accept_report(NG_START_DS, r);
    }
    for r in unanch_eods {
        ng.add_eod_report(NG_START_DS, r);
    }

    for t in anch_tgts {
        ng.add_edge(NG_START, raw_to_ng[t]);
    }
    for t in unanch_tgts {
        ng.add_edge(NG_START_DS, raw_to_ng[t]);
    }

    for (idx, n) in nodes.iter().enumerate() {
        if matches!(n, FuzzyRawNode::Byte(_)) {
            let u_ng = raw_to_ng[idx];
            let mut all_tgts = Vec::new();
            let mut all_accs = SmallVec::<[ReportId; 2]>::new();
            let mut all_eods = SmallVec::<[ReportId; 2]>::new();
            for &out in &edges[idx] {
                let (tgts, accs, eods) = eps_reach(out);
                for t in tgts {
                    if !all_tgts.contains(&t) {
                        all_tgts.push(t);
                    }
                }
                for r in accs {
                    if !all_accs.contains(&r) {
                        all_accs.push(r);
                    }
                }
                for r in eods {
                    if !all_eods.contains(&r) {
                        all_eods.push(r);
                    }
                }
            }
            for t in all_tgts {
                ng.add_edge(u_ng, raw_to_ng[t]);
            }
            for r in all_accs {
                ng.add_accept_report(u_ng, r);
            }
            for r in all_eods {
                ng.add_eod_report(u_ng, r);
            }
        }
    }

    let _ = (raw_accept, raw_eod);
    reduce_graph(&mut ng);
    if !ng.has_reachable_accept() {
        return Err(CompileError::VacuousImpossible { id });
    }
    Ok(ng)
}

fn build_hamming_graph(base: &NgGraph, k: usize, id: PatternId) -> Result<NgGraph, CompileError> {
    let m = base.vertices.len() - NG_NUM_SPECIALS;
    let mut ng = NgGraph::new();
    ng.vertices[NG_START].accept_reports = base.vertices[NG_START].accept_reports.clone();
    ng.vertices[NG_START].eod_reports = base.vertices[NG_START].eod_reports.clone();
    ng.vertices[NG_START_DS].accept_reports = base.vertices[NG_START_DS].accept_reports.clone();
    ng.vertices[NG_START_DS].eod_reports = base.vertices[NG_START_DS].eod_reports.clone();

    let mut exact = vec![vec![usize::MAX; k + 1]; m];
    let mut sub = vec![vec![usize::MAX; k + 1]; m];

    for i in 0..m {
        let bv = &base.vertices[NG_NUM_SPECIALS + i];
        let comp = !bv.reach;
        for d in 0..=k {
            let ev = ng.add_vertex(bv.reach);
            ng.vertices[ev].accept_reports = bv.accept_reports.clone();
            ng.vertices[ev].eod_reports = bv.eod_reports.clone();
            exact[i][d] = ev;
            if d >= 1 && !bv.pinned && !comp.is_empty() {
                let sv = ng.add_vertex(comp);
                ng.vertices[sv].accept_reports = bv.accept_reports.clone();
                ng.vertices[sv].eod_reports = bv.eod_reports.clone();
                sub[i][d] = sv;
            }
        }
    }

    for &sp in &[NG_START, NG_START_DS] {
        for &dst in &base.vertices[sp].succs {
            if dst >= NG_NUM_SPECIALS {
                let j = dst - NG_NUM_SPECIALS;
                ng.add_edge(sp, exact[j][0]);
                if k >= 1 && sub[j][1] != usize::MAX {
                    ng.add_edge(sp, sub[j][1]);
                }
            }
        }
    }

    for i in 0..m {
        let bv = &base.vertices[NG_NUM_SPECIALS + i];
        for d in 0..=k {
            let srcs: [usize; 2] = [exact[i][d], sub[i][d]];
            for src in srcs {
                if src == usize::MAX {
                    continue;
                }
                for &dst in &bv.succs {
                    if dst >= NG_NUM_SPECIALS {
                        let j = dst - NG_NUM_SPECIALS;
                        ng.add_edge(src, exact[j][d]);
                        if d < k && sub[j][d + 1] != usize::MAX {
                            ng.add_edge(src, sub[j][d + 1]);
                        }
                    }
                }
            }
        }
    }

    reduce_graph(&mut ng);
    if !ng.has_reachable_accept() {
        return Err(CompileError::VacuousImpossible { id });
    }
    Ok(ng)
}
