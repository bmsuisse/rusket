#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::itemsets::{SENTINEL, rank_frequent, tally_items};
use crate::mining::result::FrequentItemsets;

#[derive(Clone, Copy)]
struct PpcNode {
    item: u32,
    count: u64,
    child: u32,
    sibling: u32,
    pre: u32,
    post: u32,
}

#[derive(Clone, Copy)]
struct NsEntry {
    pre: u32,
    post: u32,
    count: u64,
}

struct NodeSet {
    entries: Vec<NsEntry>,
    support: u64,
}

impl NodeSet {
    fn intersect(&self, descendant_set: &Self, min_count: u64) -> Option<Self> {
        let mut out = Vec::with_capacity(self.entries.len().min(descendant_set.entries.len()));
        let mut sup = 0u64;
        let (mut i, mut j) = (0usize, 0usize);
        let a = &self.entries;
        let b = &descendant_set.entries;
        while i < a.len() && j < b.len() {
            if a[i].pre <= b[j].pre {
                if b[j].post <= a[i].post {
                    out.push(b[j]);
                    sup += b[j].count;
                    j += 1;
                } else {
                    i += 1;
                }
            } else {
                j += 1;
            }
        }
        (sup >= min_count).then_some(Self {
            entries: out,
            support: sup,
        })
    }
}

fn fin_recurse(
    prefix: &[u32],
    prefix_ns: &NodeSet,
    tail: &[(u32, NodeSet)],
    min_count: u64,
    max_len: Option<usize>,
    out: &mut Vec<(u64, Vec<u32>)>,
) {
    let depth = prefix.len() + 1;
    let can_recurse = max_len.is_none_or(|ml| depth < ml);
    for (idx, (item, ns)) in tail.iter().enumerate() {
        if let Some(merged) = prefix_ns.intersect(ns, min_count) {
            let mut iset = Vec::with_capacity(depth);
            iset.extend_from_slice(prefix);
            iset.push(*item);
            out.push((merged.support, iset.clone()));
            if can_recurse && idx + 1 < tail.len() {
                fin_recurse(&iset, &merged, &tail[idx + 1..], min_count, max_len, out);
            }
        }
    }
}

pub(crate) fn run_fin(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> Result<FrequentItemsets> {
    let n_txns = txns.n_transactions() as u64;
    let freq = tally_items(txns);
    let Some((to_local, orig_ids)) = rank_frequent(&freq, min_count, false) else {
        return Ok(FrequentItemsets::empty(n_txns));
    };

    let n_items = orig_ids.len();
    let mut nodes = Vec::with_capacity(n_items.saturating_mul(2).max(64));
    nodes.push(PpcNode {
        item: SENTINEL,
        count: 0,
        child: SENTINEL,
        sibling: SENTINEL,
        pre: 0,
        post: 0,
    });
    let mut root_lut = vec![SENTINEL; n_items];
    let mut headers = vec![Vec::<u32>::new(); n_items];
    let mut row_buf = Vec::with_capacity(64);

    for row in txns.iter() {
        row_buf.clear();
        for &it in row {
            let loc = to_local[it as usize];
            if loc != SENTINEL {
                row_buf.push(loc);
            }
        }
        if row_buf.is_empty() {
            continue;
        }
        row_buf.sort_unstable();
        nodes[0].count += 1;
        let mut cur = 0u32;
        for &item in &row_buf {
            let found = if cur == 0 {
                root_lut[item as usize]
            } else {
                let mut ch = nodes[cur as usize].child;
                while ch != SENTINEL && nodes[ch as usize].item != item {
                    ch = nodes[ch as usize].sibling;
                }
                ch
            };
            if found != SENTINEL {
                nodes[found as usize].count += 1;
                cur = found;
            } else {
                let idx = nodes.len() as u32;
                let prev = nodes[cur as usize].child;
                nodes.push(PpcNode {
                    item,
                    count: 1,
                    child: SENTINEL,
                    sibling: prev,
                    pre: 0,
                    post: 0,
                });
                nodes[cur as usize].child = idx;
                if cur == 0 {
                    root_lut[item as usize] = idx;
                }
                headers[item as usize].push(idx);
                cur = idx;
            }
        }
    }

    // Iterative pre/post-order numbering to avoid recursion overflow on deep trees.
    let mut pre = 0u32;
    let mut post = 0u32;
    let mut stack = Vec::with_capacity(64);
    nodes[0].pre = pre;
    pre += 1;
    stack.push((0u32, nodes[0].child));
    while let Some((nid, next_ch)) = stack.last_mut() {
        let ch = *next_ch;
        if ch != SENTINEL {
            *next_ch = nodes[ch as usize].sibling;
            nodes[ch as usize].pre = pre;
            pre += 1;
            let grand = nodes[ch as usize].child;
            stack.push((ch, grand));
        } else {
            nodes[*nid as usize].post = post;
            post += 1;
            stack.pop();
        }
    }

    let nodesets: Vec<(u32, NodeSet)> = headers
        .iter()
        .enumerate()
        .map(|(loc, nids)| {
            let mut entries = Vec::with_capacity(nids.len());
            let mut support = 0u64;
            for &nid in nids {
                let nd = &nodes[nid as usize];
                entries.push(NsEntry {
                    pre: nd.pre,
                    post: nd.post,
                    count: nd.count,
                });
                support += nd.count;
            }
            entries.sort_unstable_by_key(|e| e.pre);
            (orig_ids[loc], NodeSet { entries, support })
        })
        .collect();

    let run_root = |i: usize| {
        let mut sub = Vec::new();
        let (orig, ref ns) = nodesets[i];
        if ns.support < min_count {
            return sub;
        }
        let iset = vec![orig];
        sub.push((ns.support, iset.clone()));
        if max_len.is_none_or(|ml| ml > 1) && i + 1 < nodesets.len() {
            fin_recurse(&iset, ns, &nodesets[i + 1..], min_count, max_len, &mut sub);
        }
        sub
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..nodesets.len()).into_par_iter().flat_map_iter(run_root).collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..nodesets.len()).flat_map(run_root).collect();

    Ok(FrequentItemsets::from_pairs(n_txns, pairs))
}
