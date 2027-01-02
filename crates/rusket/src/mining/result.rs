#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrequentItemsets {
    pub n_transactions: u64,
    pub counts: Vec<u64>,
    pub offsets: Vec<u64>,
    pub items: Vec<u32>,
}

impl FrequentItemsets {
    pub fn new(n_transactions: u64, counts: Vec<u64>, offsets: Vec<u64>, items: Vec<u32>) -> Self {
        Self {
            n_transactions,
            counts,
            offsets,
            items,
        }
    }

    pub fn empty(n_transactions: u64) -> Self {
        Self {
            n_transactions,
            counts: Vec::new(),
            offsets: vec![0],
            items: Vec::new(),
        }
    }

    pub(crate) fn from_pairs(n_transactions: u64, pairs: Vec<(u64, Vec<u32>)>) -> Self {
        let total_items = pairs.iter().map(|(_, s)| s.len()).sum();
        let mut out = Self {
            n_transactions,
            counts: Vec::with_capacity(pairs.len()),
            offsets: Vec::with_capacity(pairs.len() + 1),
            items: Vec::with_capacity(total_items),
        };
        out.offsets.push(0);
        for (c, iset) in pairs {
            out.push(c, &iset);
        }
        out
    }

    #[inline]
    pub(crate) fn push(&mut self, count: u64, itemset: &[u32]) {
        self.counts.push(count);
        self.items.extend_from_slice(itemset);
        self.offsets.push(self.items.len() as u64);
    }

    #[cfg(feature = "parallel")]
    #[inline]
    pub(crate) fn extend_from(&mut self, other: &Self) {
        if other.counts.is_empty() {
            return;
        }
        let base = self.items.len() as u64;
        self.counts.extend_from_slice(&other.counts);
        self.items.extend_from_slice(&other.items);
        self.offsets.extend(other.offsets[1..].iter().map(|&o| base + o));
    }

    pub(crate) fn remap_items(&mut self, table: &[u32]) {
        for x in &mut self.items {
            *x = table[*x as usize];
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    #[inline]
    pub fn n_transactions(&self) -> u64 {
        self.n_transactions
    }

    #[inline]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    #[inline]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    #[inline]
    pub fn items(&self) -> &[u32] {
        &self.items
    }

    pub fn into_parts(self) -> (u64, Vec<u64>, Vec<u64>, Vec<u32>) {
        (self.n_transactions, self.counts, self.offsets, self.items)
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, &[u32])> + '_ {
        self.counts
            .iter()
            .zip(self.offsets.windows(2))
            .map(|(&c, w)| (c, &self.items[w[0] as usize..w[1] as usize]))
    }

    pub fn supports(&self) -> Vec<f64> {
        if self.n_transactions == 0 {
            return vec![0.0; self.counts.len()];
        }
        let denom = self.n_transactions as f64;
        self.counts.iter().map(|&c| c as f64 / denom).collect()
    }

    pub fn to_itemsets(&self) -> Vec<(u64, Vec<u32>)> {
        self.iter().map(|(c, s)| (c, s.to_vec())).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UtilityItemsets {
    pub utilities: Vec<f64>,
    pub offsets: Vec<u64>,
    pub items: Vec<u32>,
}

impl UtilityItemsets {
    pub fn empty() -> Self {
        Self {
            utilities: Vec::new(),
            offsets: vec![0],
            items: Vec::new(),
        }
    }

    pub(crate) fn from_pairs(pairs: Vec<(f64, Vec<u32>)>) -> Self {
        let total = pairs.iter().map(|(_, s)| s.len()).sum();
        let mut utilities = Vec::with_capacity(pairs.len());
        let mut offsets = Vec::with_capacity(pairs.len() + 1);
        let mut items = Vec::with_capacity(total);
        offsets.push(0);
        for (u, iset) in pairs {
            utilities.push(u);
            items.extend_from_slice(&iset);
            offsets.push(items.len() as u64);
        }
        Self {
            utilities,
            offsets,
            items,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.utilities.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.utilities.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (f64, &[u32])> + '_ {
        self.utilities
            .iter()
            .zip(self.offsets.windows(2))
            .map(|(&u, w)| (u, &self.items[w[0] as usize..w[1] as usize]))
    }

    pub fn to_itemsets(&self) -> Vec<(f64, Vec<u32>)> {
        self.iter().map(|(u, s)| (u, s.to_vec())).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    pub antecedent: Vec<u32>,
    pub consequent: Vec<u32>,
    pub metrics: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssociationRuleSet {
    pub metric_names: Vec<String>,
    pub rules: Vec<Rule>,
}

impl AssociationRuleSet {
    pub fn new(metric_names: Vec<String>, rules: Vec<Rule>) -> Self {
        Self { metric_names, rules }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Rule> {
        self.rules.iter()
    }

    pub fn metric_index(&self, name: &str) -> Option<usize> {
        self.metric_names.iter().position(|m| m == name)
    }
}
