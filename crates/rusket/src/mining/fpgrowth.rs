//! Pure-Rust FP-Growth frequent itemset mining.

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::common::{
    count_items, filter_and_sort_items, resolve_min_count, transactions_from_csr, validate_max_len,
};
use crate::mining::result::FrequentItemsets;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const NONE_IDX: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct FpNode {
    item: u32,
    count: u64,
    parent: u32,
    first_child: u32,
    next_sibling: u32,
}

impl FpNode {
    #[inline]
    fn new(item: u32, count: u64, parent: u32) -> Self {
        Self {
            item,
            count,
            parent,
            first_child: NONE_IDX,
            next_sibling: NONE_IDX,
        }
    }
}

struct FpTree {
    nodes: Vec<FpNode>,
    item_nodes: Vec<Vec<u32>>,
    original_items: Vec<u32>,
    cond_items: Vec<u32>,
    root_children: Vec<u32>,
    single_path: bool,
}

impl FpTree {
    fn new(num_items: usize, original_items: Vec<u32>) -> Self {
        let mut nodes = Vec::with_capacity(num_items.saturating_mul(2).max(64));
        nodes.push(FpNode::new(NONE_IDX, 0, 0));
        Self {
            nodes,
            item_nodes: vec![Vec::new(); num_items],
            original_items,
            cond_items: Vec::new(),
            root_children: vec![NONE_IDX; num_items],
            single_path: true,
        }
    }

    #[inline]
    fn find_child(&self, parent_idx: u32, item: u32) -> u32 {
        if parent_idx == 0 {
            return self.root_children[item as usize];
        }
        let mut cur = self.nodes[parent_idx as usize].first_child;
        while cur != NONE_IDX {
            let node = &self.nodes[cur as usize];
            if node.item == item {
                return cur;
            }
            cur = node.next_sibling;
        }
        NONE_IDX
    }

    #[inline]
    fn insert_child(&mut self, parent_idx: u32, item: u32, child_idx: u32) {
        if parent_idx == 0 {
            self.root_children[item as usize] = child_idx;
        }
        let old_first = self.nodes[parent_idx as usize].first_child;
        if old_first != NONE_IDX {
            self.single_path = false;
        }
        self.nodes[child_idx as usize].next_sibling = old_first;
        self.nodes[parent_idx as usize].first_child = child_idx;
    }

    fn insert_itemset(&mut self, itemset: &[u32], count: u64) {
        self.nodes[0].count += count;
        let mut node_idx = 0u32;
        for &item in itemset {
            let existing = self.find_child(node_idx, item);
            if existing != NONE_IDX {
                self.nodes[existing as usize].count += count;
                node_idx = existing;
            } else {
                let new_idx = self.nodes.len() as u32;
                self.nodes.push(FpNode::new(item, count, node_idx));
                self.insert_child(node_idx, item, new_idx);
                self.item_nodes[item as usize].push(new_idx);
                node_idx = new_idx;
            }
        }
    }

    fn conditional_tree(&self, item: u32, min_count: u64) -> (Self, u64) {
        let node_indices = &self.item_nodes[item as usize];
        let item_usize = item as usize;
        let mut counts = vec![0u64; item_usize];

        let mut branch_items: Vec<u32> = Vec::with_capacity(node_indices.len() * 8);
        let mut branch_offsets: Vec<usize> = Vec::with_capacity(node_indices.len() + 1);
        let mut branch_counts: Vec<u64> = Vec::with_capacity(node_indices.len());
        branch_offsets.push(0);

        let mut item_support = 0u64;
        let mut branch_buf = Vec::with_capacity(32);

        for &ni in node_indices {
            branch_buf.clear();
            let node = &self.nodes[ni as usize];
            let node_count = node.count;
            item_support += node_count;

            let mut idx = node.parent;
            while self.nodes[idx as usize].item != NONE_IDX {
                let p = &self.nodes[idx as usize];
                branch_buf.push(p.item);
                counts[p.item as usize] += node_count;
                idx = p.parent;
            }
            branch_items.extend_from_slice(&branch_buf);
            branch_offsets.push(branch_items.len());
            branch_counts.push(node_count);
        }

        let Some((old_to_new, mut valid_orig)) = filter_and_sort_items(&counts, min_count, false)
        else {
            let mut empty = Self::new(0, Vec::new());
            empty.cond_items = Vec::with_capacity(self.cond_items.len() + 1);
            empty.cond_items.extend_from_slice(&self.cond_items);
            empty.cond_items.push(self.original_items[item_usize]);
            return (empty, item_support);
        };

        for id in &mut valid_orig {
            *id = self.original_items[*id as usize];
        }

        let mut cond_tree = Self::new(valid_orig.len(), valid_orig);
        cond_tree.cond_items = Vec::with_capacity(self.cond_items.len() + 1);
        cond_tree.cond_items.extend_from_slice(&self.cond_items);
        cond_tree.cond_items.push(self.original_items[item_usize]);

        let mut filtered = Vec::with_capacity(32);
        for (b, &cnt) in branch_counts.iter().enumerate() {
            let start = branch_offsets[b];
            let end = branch_offsets[b + 1];
            filtered.clear();
            for &old_id in &branch_items[start..end] {
                let new_id = old_to_new[old_id as usize];
                if new_id != NONE_IDX {
                    filtered.push(new_id);
                }
            }
            if filtered.is_empty() {
                continue;
            }
            filtered.sort_unstable();
            cond_tree.insert_itemset(&filtered, cnt);
        }
        (cond_tree, item_support)
    }
}

/// Emit all non-empty subsets of a single-path tree up to `remaining_max_len`
/// with O(1) running-minimum support tracking.
fn emit_single_path(
    path: &[(u32, u64)],
    start: usize,
    remaining_max_len: usize,
    current_min: u64,
    iset_buf: &mut Vec<u32>,
    results: &mut FrequentItemsets,
) {
    if remaining_max_len == 0 || start >= path.len() {
        return;
    }
    for (idx, &(orig_item, count)) in path.iter().enumerate().skip(start) {
        let next_min = current_min.min(count);
        iset_buf.push(orig_item);
        results.push(next_min, iset_buf);
        if remaining_max_len > 1 {
            emit_single_path(
                path,
                idx + 1,
                remaining_max_len - 1,
                next_min,
                iset_buf,
                results,
            );
        }
        iset_buf.pop();
    }
}

fn fpg_step(tree: &FpTree, min_count: u64, max_len: Option<usize>, results: &mut FrequentItemsets) {
    let num_items = tree.original_items.len();
    let cond_len = tree.cond_items.len();
    if num_items == 0 {
        return;
    }

    if tree.single_path {
        let remaining = max_len.map_or(num_items, |ml| ml.saturating_sub(cond_len));
        if remaining == 0 {
            return;
        }
        // Walk the single path from root to leaf.
        let mut path = Vec::with_capacity(num_items);
        let mut cur = tree.nodes[0].first_child;
        while cur != NONE_IDX {
            let node = &tree.nodes[cur as usize];
            if node.count >= min_count {
                path.push((tree.original_items[node.item as usize], node.count));
            }
            cur = node.first_child;
        }
        let mut iset_buf = tree.cond_items.clone();
        emit_single_path(&path, 0, remaining, u64::MAX, &mut iset_buf, results);
        return;
    }

    if max_len.is_some_and(|ml| ml <= cond_len) {
        return;
    }

    let prefix = &tree.cond_items;
    let mine_one = |local_id: u32, out: &mut FrequentItemsets| {
        let (cond_tree, support) = tree.conditional_tree(local_id, min_count);
        if support < min_count {
            return;
        }
        let mut iset = Vec::with_capacity(prefix.len() + 1);
        iset.extend_from_slice(prefix);
        iset.push(tree.original_items[local_id as usize]);
        out.push(support, &iset);
        if max_len.is_none_or(|ml| iset.len() < ml) {
            fpg_step(&cond_tree, min_count, max_len, out);
        }
    };

    #[cfg(feature = "parallel")]
    {
        let use_par = cond_len == 0 || tree.nodes.len() > 2000;
        if use_par {
            let sub_results: Vec<FrequentItemsets> = (0..num_items as u32)
                .into_par_iter()
                .rev()
                .map(|local_id| {
                    let mut sub = FrequentItemsets::empty(results.n_transactions);
                    mine_one(local_id, &mut sub);
                    sub
                })
                .collect();
            for chunk in &sub_results {
                results.append(chunk);
            }
            return;
        }
    }

    for local_id in (0..num_items as u32).rev() {
        mine_one(local_id, results);
    }
}

/// FP-Growth frequent itemset miner.
#[derive(Debug, Clone)]
pub struct FpGrowth {
    min_support: f64,
    min_count: Option<u64>,
    max_len: Option<usize>,
}

impl Default for FpGrowth {
    fn default() -> Self {
        Self::new()
    }
}

impl FpGrowth {
    /// Create a new [`FpGrowth`] miner with default settings (`min_support = 0.5`).
    pub fn new() -> Self {
        Self {
            min_support: 0.5,
            min_count: None,
            max_len: None,
        }
    }

    /// Set the minimum relative support threshold in `(0.0, 1.0]`.
    pub fn min_support(mut self, min_support: f64) -> Self {
        self.min_support = min_support;
        self.min_count = None;
        self
    }

    /// Set the minimum absolute support count (`>= 1`).
    pub fn min_count(mut self, min_count: u64) -> Self {
        self.min_count = Some(min_count);
        self
    }

    /// Limit the maximum length of mined itemsets.
    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Mine frequent itemsets from a validated [`Transactions`] database.
    pub fn mine(&self, txns: &Transactions) -> Result<FrequentItemsets> {
        validate_max_len(self.max_len)?;
        let n_rows = txns.n_transactions();
        if n_rows == 0 || txns.n_items() == 0 {
            return Ok(FrequentItemsets::empty(n_rows as u64));
        }
        let min_count = resolve_min_count(n_rows, self.min_support, self.min_count)?;
        mine_fpgrowth_txns(txns, min_count, self.max_len)
    }

    /// Mine frequent itemsets from a binary CSR matrix (`indptr`, `indices`, `n_items`).
    pub fn mine_csr(
        &self,
        indptr: &[i32],
        indices: &[i32],
        n_items: usize,
    ) -> Result<FrequentItemsets> {
        let txns = transactions_from_csr(indptr, indices, n_items)?;
        self.mine(&txns)
    }

    /// Mine frequent itemsets from a row-major dense `u8` matrix.
    pub fn mine_dense(&self, data: &[u8], n_rows: usize, n_cols: usize) -> Result<FrequentItemsets> {
        let txns = Transactions::from_dense(data, n_rows, n_cols)?;
        self.mine(&txns)
    }
}

pub(crate) fn mine_fpgrowth_txns(
    txns: &Transactions,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    let n_rows = txns.n_transactions() as u64;
    let item_counts = count_items(txns);
    let Some((global_to_local, original_items)) =
        filter_and_sort_items(&item_counts, min_count, false)
    else {
        return Ok(FrequentItemsets::empty(n_rows));
    };

    let mut tree = FpTree::new(original_items.len(), original_items);
    let mut mapped = Vec::with_capacity(64);
    for row in txns.iter() {
        mapped.clear();
        for &col in row {
            let local = global_to_local[col as usize];
            if local != NONE_IDX {
                mapped.push(local);
            }
        }
        if mapped.is_empty() {
            continue;
        }
        mapped.sort_unstable();
        tree.insert_itemset(&mapped, 1);
    }

    let mut results = FrequentItemsets::empty(n_rows);
    fpg_step(&tree, min_count, max_len, &mut results);
    Ok(results)
}

/// Mine frequent itemsets from validated CSR slices using FP-Growth.
pub fn mine_fpgrowth_csr(
    indptr: &[i32],
    indices: &[i32],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    FpGrowth::new()
        .min_count(min_count)
        .max_len(max_len)
        .mine_csr(indptr, indices, n_items)
}
