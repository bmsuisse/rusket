//! Result containers for frequent itemset mining and association rules.

/// Frequent itemsets stored in flat Compressed Sparse Row (CSR) layout.
///
/// The `i`-th itemset has raw occurrence count `counts[i]` and consists of the
/// slice `&items[offsets[i] as usize .. offsets[i + 1] as usize]`.
/// Relative support is `counts[i] as f64 / n_transactions as f64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrequentItemsets {
    /// Total number of transactions in the mined database.
    pub n_transactions: u64,
    /// Raw support count for each discovered itemset.
    pub counts: Vec<u64>,
    /// Flat CSR offsets into `items` (length `counts.len() + 1`, starting at `0`).
    pub offsets: Vec<u64>,
    /// Concatenated item IDs for all discovered itemsets.
    pub items: Vec<u32>,
}

impl FrequentItemsets {
    /// Construct a new [`FrequentItemsets`] container.
    pub fn new(n_transactions: u64, counts: Vec<u64>, offsets: Vec<u64>, items: Vec<u32>) -> Self {
        Self {
            n_transactions,
            counts,
            offsets,
            items,
        }
    }

    /// Construct an empty [`FrequentItemsets`] container.
    pub fn empty(n_transactions: u64) -> Self {
        Self {
            n_transactions,
            counts: Vec::new(),
            offsets: vec![0],
            items: Vec::new(),
        }
    }

    /// Build from a list of `(count, itemset)` pairs.
    pub(crate) fn from_pairs(n_transactions: u64, pairs: Vec<(u64, Vec<u32>)>) -> Self {
        let mut counts = Vec::with_capacity(pairs.len());
        let mut offsets = Vec::with_capacity(pairs.len() + 1);
        let total_items: usize = pairs.iter().map(|(_, items)| items.len()).sum();
        let mut items = Vec::with_capacity(total_items);
        offsets.push(0);
        for (count, iset) in pairs {
            counts.push(count);
            items.extend_from_slice(&iset);
            offsets.push(items.len() as u64);
        }
        Self {
            n_transactions,
            counts,
            offsets,
            items,
        }
    }

    /// Push a single `(count, itemset)` entry.
    #[inline]
    pub(crate) fn push(&mut self, count: u64, itemset: &[u32]) {
        self.counts.push(count);
        self.items.extend_from_slice(itemset);
        self.offsets.push(self.items.len() as u64);
    }

    /// Append all itemsets from `other` into `self`.
    #[cfg(feature = "parallel")]
    #[inline]
    pub(crate) fn append(&mut self, other: &Self) {
        self.counts.extend_from_slice(&other.counts);
        let base = self.items.len() as u64;
        for &off in other.offsets.iter().skip(1) {
            self.offsets.push(base + off);
        }
        self.items.extend_from_slice(&other.items);
    }

    /// Remap all stored item IDs through `inv_remap`.
    pub(crate) fn remap_items(&mut self, inv_remap: &[u32]) {
        for item in &mut self.items {
            *item = inv_remap[*item as usize];
        }
    }

    /// Number of discovered itemsets.
    #[inline]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    /// Returns `true` if no itemsets were discovered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Total number of transactions in the mined database.
    #[inline]
    pub fn n_transactions(&self) -> u64 {
        self.n_transactions
    }

    /// Slice of raw support counts.
    #[inline]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Slice of CSR offsets (`len() + 1`).
    #[inline]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Flat slice of concatenated item IDs.
    #[inline]
    pub fn items(&self) -> &[u32] {
        &self.items
    }

    /// Consume and return `(n_transactions, counts, offsets, items)`.
    pub fn into_parts(self) -> (u64, Vec<u64>, Vec<u64>, Vec<u32>) {
        (self.n_transactions, self.counts, self.offsets, self.items)
    }

    /// Iterate over `(count, &[u32])` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &[u32])> + '_ {
        self.counts.iter().enumerate().map(|(i, &c)| {
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            (c, &self.items[start..end])
        })
    }

    /// Compute relative supports (`count / n_transactions`) for every itemset.
    pub fn supports(&self) -> Vec<f64> {
        if self.n_transactions == 0 {
            return vec![0.0; self.counts.len()];
        }
        let inv = 1.0 / self.n_transactions as f64;
        self.counts.iter().map(|&c| c as f64 * inv).collect()
    }

    /// Materialize itemsets as owned `(count, Vec<u32>)` pairs.
    pub fn to_itemsets(&self) -> Vec<(u64, Vec<u32>)> {
        self.iter().map(|(c, s)| (c, s.to_vec())).collect()
    }
}

/// A single mined association rule `antecedent -> consequent` with computed metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// Antecedent (LHS) item IDs, sorted ascending.
    pub antecedent: Vec<u32>,
    /// Consequent (RHS) item IDs, sorted ascending.
    pub consequent: Vec<u32>,
    /// Metric values aligned with [`AssociationRuleSet::metric_names`].
    pub metrics: Vec<f64>,
}

/// Collection of mined association rules and their metric column names.
#[derive(Debug, Clone, PartialEq)]
pub struct AssociationRuleSet {
    /// Names of the metrics stored in each [`Rule::metrics`] vector.
    pub metric_names: Vec<String>,
    /// Mined rules meeting the configured threshold.
    pub rules: Vec<Rule>,
}

impl AssociationRuleSet {
    /// Construct a new [`AssociationRuleSet`].
    pub fn new(metric_names: Vec<String>, rules: Vec<Rule>) -> Self {
        Self {
            metric_names,
            rules,
        }
    }

    /// Number of mined rules.
    #[inline]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if no rules met the threshold.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Iterate over mined [`Rule`] references.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Rule> {
        self.rules.iter()
    }

    /// Return the column index for a metric name, if present.
    pub fn metric_index(&self, name: &str) -> Option<usize> {
        self.metric_names.iter().position(|m| m == name)
    }
}
