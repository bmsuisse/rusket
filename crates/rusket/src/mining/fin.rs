//! Pure-Rust FIN frequent itemset mining using Nodesets and an iterative PPC-tree DFS.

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
struct PpNode {
    item: u32,
    count: u64,
    first_child: u32,
    next_sibling: u32,
    pre: u32,
    post: u32,
}

impl PpNode {
    #[inline]
    fn new(item: u32, count: u64) -> Self {
        Self {
            item,
            count,
            first_child: NONE_IDX,
            next_sibling: NONE_IDX,
            pre: 0,
            post: 0,
        }
    }
}

struct PpcTree {
    nodes: Vec<PpNode>,
    item_nodes: Vec<Vec<u32>>,
    original_items: Vec<u32>,
    root_children: Vec<u32>,
}

impl PpcTree {
    fn new(num_items: usize, original_items: Vec<u32>) -> Self {
        let mut nodes = Vec::with_capacity(num_items.saturating_mul(2).max(64));
        nodes.push(PpNode::new(NONE_IDX, 0));
        Self {
            nodes,
            item_nodes: vec![Vec::new(); num_items],
            original_items,
            root_children: vec![NONE_IDX; num_items],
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
                self.nodes.push(PpNode::new(item, count));
                self.insert_child(node_idx, item, new_idx);
                self.item_nodes[item as usize].push(new_idx);
                node_idx = new_idx;
            }
        }
    }

    /// Assign pre-order and post-order traversal indices iteratively (no recursion stack overflow).
    fn compute_pre_post(&mut self) {
        let mut pre_counter = 0u32;
        let mut post_counter = 0u32;
        // Stack stores `(node_idx, next_child_to_visit)`.
        let mut stack: Vec<(u32, u32)> = Vec::with_capacity(64);
        let root_first = self.nodes[0].first_child;
        self.nodes[0].pre = pre_counter;
        pre_counter += 1;
        stack.push((0, root_first));

        while let Some((node_idx, next_child)) = stack.last_mut() {
            let child = *next_child;
            if child != NONE_IDX {
                *next_child = self.nodes[child as usize].next_sibling;
                let grandchild = self.nodes[child as usize].first_child;
                self.nodes[child as usize].pre = pre_counter;
                pre_counter += 1;
                stack.push((child, grandchild));
            } else {
                let finished = *node_idx;
                self.nodes[finished as usize].post = post_counter;
                post_counter += 1;
                stack.pop();
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct NodesetNode {
    pre: u32,
    post: u32,
    count: u64,
}

#[derive(Clone, Debug)]
struct Nodeset {
    nodes: Vec<NodesetNode>,
    support: u64,
}

impl Nodeset {
    fn intersect(&self, other: &Self) -> Option<Self> {
        let mut result_nodes = Vec::with_capacity(self.nodes.len().min(other.nodes.len()));
        let mut support = 0u64;
        let mut i = 0usize;
        let mut j = 0usize;

        while i < self.nodes.len() && j < other.nodes.len() {
            let a = &self.nodes[i];
            let b = &other.nodes[j];
            if a.pre <= b.pre {
                if b.post <= a.post {
                    result_nodes.push(*b);
                    support += b.count;
                    j += 1;
                } else {
                    i += 1;
                }
            } else {
                j += 1;
            }
        }

        if support > 0 {
            Some(Self {
                nodes: result_nodes,
                support,
            })
        } else {
            None
        }
    }
}

fn build_initial_nodesets(tree: &PpcTree) -> Vec<(u32, Nodeset)> {
    let mut active = Vec::with_capacity(tree.item_nodes.len());
    for (local_id, node_indices) in tree.item_nodes.iter().enumerate() {
        let mut ns_nodes = Vec::with_capacity(node_indices.len());
        let mut support = 0u64;
        for &ni in node_indices {
            let node = &tree.nodes[ni as usize];
            ns_nodes.push(NodesetNode {
                pre: node.pre,
                post: node.post,
                count: node.count,
            });
            support += node.count;
        }
        ns_nodes.sort_unstable_by_key(|n| n.pre);
        active.push((
            tree.original_items[local_id],
            Nodeset {
                nodes: ns_nodes,
                support,
            },
        ));
    }
    active
}

fn fin_dfs(
    prefix: &[u32],
    prefix_ns: &Nodeset,
    active_items: &[(u32, Nodeset)],
    min_count: u64,
    max_len: Option<usize>,
    results: &mut Vec<(u64, Vec<u32>)>,
) {
    let new_len = prefix.len() + 1;
    if max_len.is_some_and(|ml| new_len > ml) {
        return;
    }

    for (i, (item_b, ns_b)) in active_items.iter().enumerate() {
        if let Some(ns_ab) = prefix_ns.intersect(ns_b)
            && ns_ab.support >= min_count
        {
            let mut iset = Vec::with_capacity(new_len);
            iset.extend_from_slice(prefix);
            iset.push(*item_b);
            results.push((ns_ab.support, iset.clone()));

            if max_len.is_none_or(|ml| new_len < ml) {
                let remaining = &active_items[i + 1..];
                if !remaining.is_empty() {
                    fin_dfs(&iset, &ns_ab, remaining, min_count, max_len, results);
                }
            }
        }
    }
}

/// FIN frequent itemset miner using Nodesets.
#[derive(Debug, Clone)]
pub struct Fin {
    min_support: f64,
    min_count: Option<u64>,
    max_len: Option<usize>,
}

impl Default for Fin {
    fn default() -> Self {
        Self::new()
    }
}

impl Fin {
    /// Create a new [`Fin`] miner with default settings (`min_support = 0.5`).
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
        mine_fin_txns(txns, min_count, self.max_len)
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

pub(crate) fn mine_fin_txns(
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

    let mut tree = PpcTree::new(original_items.len(), original_items);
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
    tree.compute_pre_post();

    let all_nodesets = build_initial_nodesets(&tree);
    let mine_root = |i: usize| {
        let (orig_item, ns_a) = &all_nodesets[i];
        let mut sub = Vec::new();
        if ns_a.support >= min_count {
            let iset = vec![*orig_item];
            sub.push((ns_a.support, iset.clone()));
            if max_len.is_none_or(|ml| ml > 1) {
                let remaining = &all_nodesets[i + 1..];
                if !remaining.is_empty() {
                    fin_dfs(&iset, ns_a, remaining, min_count, max_len, &mut sub);
                }
            }
        }
        sub
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..all_nodesets.len())
        .into_par_iter()
        .flat_map_iter(mine_root)
        .collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..all_nodesets.len()).flat_map(mine_root).collect();

    Ok(FrequentItemsets::from_pairs(n_rows, pairs))
}

/// Mine frequent itemsets from validated CSR slices using FIN.
pub fn mine_fin_csr(
    indptr: &[i32],
    indices: &[i32],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    Fin::new()
        .min_count(min_count)
        .max_len(max_len)
        .mine_csr(indptr, indices, n_items)
}
