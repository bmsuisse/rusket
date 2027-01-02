#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::itemsets::{SENTINEL, rank_frequent, tally_items};
use crate::mining::result::FrequentItemsets;

#[derive(Clone, Copy)]
struct FpNode {
    item: u32,
    count: u64,
    parent: u32,
    child: u32,
    sibling: u32,
}

struct FpTree {
    nodes: Vec<FpNode>,
    headers: Vec<Vec<u32>>,
    orig_ids: Vec<u32>,
    suffix: Vec<u32>,
    root_lut: Vec<u32>,
    is_chain: bool,
}

impl FpTree {
    fn create(n_items: usize, orig_ids: Vec<u32>, suffix: Vec<u32>) -> Self {
        let mut nodes = Vec::with_capacity(n_items.saturating_mul(2).max(64));
        nodes.push(FpNode {
            item: SENTINEL,
            count: 0,
            parent: 0,
            child: SENTINEL,
            sibling: SENTINEL,
        });
        Self {
            nodes,
            headers: vec![Vec::new(); n_items],
            orig_ids,
            suffix,
            root_lut: vec![SENTINEL; n_items],
            is_chain: true,
        }
    }

    fn insert(&mut self, sorted_items: &[u32], weight: u64) {
        self.nodes[0].count += weight;
        let mut cur = 0u32;
        for &item in sorted_items {
            let found = if cur == 0 {
                self.root_lut[item as usize]
            } else {
                let mut ch = self.nodes[cur as usize].child;
                while ch != SENTINEL && self.nodes[ch as usize].item != item {
                    ch = self.nodes[ch as usize].sibling;
                }
                ch
            };
            if found != SENTINEL {
                self.nodes[found as usize].count += weight;
                cur = found;
            } else {
                let idx = self.nodes.len() as u32;
                let prev_first = self.nodes[cur as usize].child;
                if prev_first != SENTINEL {
                    self.is_chain = false;
                }
                self.nodes.push(FpNode {
                    item,
                    count: weight,
                    parent: cur,
                    child: SENTINEL,
                    sibling: prev_first,
                });
                self.nodes[cur as usize].child = idx;
                if cur == 0 {
                    self.root_lut[item as usize] = idx;
                }
                self.headers[item as usize].push(idx);
                cur = idx;
            }
        }
    }

    fn project(&self, local_item: u32, min_count: u64) -> (Self, u64) {
        let loc = local_item as usize;
        let bucket = &self.headers[loc];
        let mut ancestor_freq = vec![0u64; loc];
        let mut flat_paths = Vec::with_capacity(bucket.len() * 6);
        let mut path_ends = Vec::with_capacity(bucket.len() + 1);
        let mut path_weights = Vec::with_capacity(bucket.len());
        path_ends.push(0usize);

        let mut total_sup = 0u64;
        for &nid in bucket {
            let w = self.nodes[nid as usize].count;
            total_sup += w;
            let mut p = self.nodes[nid as usize].parent;
            while p != 0 {
                let pnode = &self.nodes[p as usize];
                flat_paths.push(pnode.item);
                ancestor_freq[pnode.item as usize] += w;
                p = pnode.parent;
            }
            path_ends.push(flat_paths.len());
            path_weights.push(w);
        }

        let mut next_suffix = Vec::with_capacity(self.suffix.len() + 1);
        next_suffix.extend_from_slice(&self.suffix);
        next_suffix.push(self.orig_ids[loc]);

        let Some((remap, mut orig_ids)) = rank_frequent(&ancestor_freq, min_count, false) else {
            return (Self::create(0, Vec::new(), next_suffix), total_sup);
        };
        for id in &mut orig_ids {
            *id = self.orig_ids[*id as usize];
        }

        let mut cond = Self::create(orig_ids.len(), orig_ids, next_suffix);
        let mut buf = Vec::with_capacity(32);
        for (idx, &w) in path_weights.iter().enumerate() {
            buf.clear();
            for &old in &flat_paths[path_ends[idx]..path_ends[idx + 1]] {
                let mapped = remap[old as usize];
                if mapped != SENTINEL {
                    buf.push(mapped);
                }
            }
            if !buf.is_empty() {
                buf.sort_unstable();
                cond.insert(&buf, w);
            }
        }
        (cond, total_sup)
    }
}

fn emit_chain_subsets(
    chain: &[(u32, u64)],
    from: usize,
    budget: usize,
    min_sup: u64,
    cur: &mut Vec<u32>,
    out: &mut FrequentItemsets,
) {
    if budget == 0 || from >= chain.len() {
        return;
    }
    for pos in from..chain.len() {
        let (item, cnt) = chain[pos];
        let next_sup = min_sup.min(cnt);
        cur.push(item);
        out.push(next_sup, cur);
        if budget > 1 {
            emit_chain_subsets(chain, pos + 1, budget - 1, next_sup, cur, out);
        }
        cur.pop();
    }
}

fn mine_fptree(tree: &FpTree, min_count: u64, max_len: Option<usize>, out: &mut FrequentItemsets) {
    let n_items = tree.orig_ids.len();
    let depth = tree.suffix.len();
    if n_items == 0 || max_len.is_some_and(|ml| depth >= ml) {
        return;
    }

    if tree.is_chain {
        let budget = max_len.map_or(n_items, |ml| ml - depth);
        let mut chain = Vec::with_capacity(n_items);
        let mut cur = tree.nodes[0].child;
        while cur != SENTINEL {
            let n = &tree.nodes[cur as usize];
            if n.count >= min_count {
                chain.push((tree.orig_ids[n.item as usize], n.count));
            }
            cur = n.child;
        }
        let mut buf = tree.suffix.clone();
        emit_chain_subsets(&chain, 0, budget, u64::MAX, &mut buf, out);
        return;
    }

    let step = |loc: u32, dst: &mut FrequentItemsets| {
        let (cond, sup) = tree.project(loc, min_count);
        if sup < min_count {
            return;
        }
        dst.push(sup, &cond.suffix);
        if max_len.is_none_or(|ml| cond.suffix.len() < ml) {
            mine_fptree(&cond, min_count, max_len, dst);
        }
    };

    #[cfg(feature = "parallel")]
    if depth == 0 || tree.nodes.len() > 2000 {
        let parts: Vec<FrequentItemsets> = (0..n_items as u32)
            .into_par_iter()
            .rev()
            .map(|loc| {
                let mut local = FrequentItemsets::empty(out.n_transactions);
                step(loc, &mut local);
                local
            })
            .collect();
        for p in &parts {
            out.extend_from(p);
        }
        return;
    }

    for loc in (0..n_items as u32).rev() {
        step(loc, out);
    }
}

pub(crate) fn run_fpgrowth(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> Result<FrequentItemsets> {
    let n_txns = txns.n_transactions() as u64;
    let freq = tally_items(txns);
    let Some((to_local, orig_ids)) = rank_frequent(&freq, min_count, false) else {
        return Ok(FrequentItemsets::empty(n_txns));
    };

    let mut tree = FpTree::create(orig_ids.len(), orig_ids, Vec::new());
    let mut row_buf = Vec::with_capacity(64);
    for row in txns.iter() {
        row_buf.clear();
        for &it in row {
            let loc = to_local[it as usize];
            if loc != SENTINEL {
                row_buf.push(loc);
            }
        }
        if !row_buf.is_empty() {
            row_buf.sort_unstable();
            tree.insert(&row_buf, 1);
        }
    }

    let mut out = FrequentItemsets::empty(n_txns);
    mine_fptree(&tree, min_count, max_len, &mut out);
    Ok(out)
}
