//! Association rule generation and metric evaluation.

use ahash::AHashMap;

use crate::error::{Error, Result};
use crate::mining::result::{AssociationRuleSet, FrequentItemsets, Rule};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Canonical names of all 12 supported association rule metrics.
pub const METRIC_NAMES: [&str; 12] = [
    "antecedent support",
    "consequent support",
    "support",
    "confidence",
    "lift",
    "representativity",
    "leverage",
    "conviction",
    "zhangs_metric",
    "jaccard",
    "certainty",
    "kulczynski",
];

const IDX_SUPPORT: usize = 2;
const IDX_CONFIDENCE: usize = 3;

#[inline]
pub(crate) fn compute_metrics(s_ac: f64, s_a: f64, s_c: f64) -> [f64; 12] {
    let confidence = if s_a <= 0.0 { f64::NAN } else { s_ac / s_a };
    let conf_ca = if s_c <= 0.0 { f64::NAN } else { s_ac / s_c };
    let support = s_ac;
    let lift = if s_c <= 0.0 || !confidence.is_finite() {
        f64::NAN
    } else {
        confidence / s_c
    };
    let representativity = 1.0;
    let leverage = support - s_a * s_c;
    let conviction = if !confidence.is_finite() {
        f64::NAN
    } else if confidence >= 1.0 {
        f64::INFINITY
    } else {
        (1.0 - s_c) / (1.0 - confidence)
    };
    let zd = f64::max(s_ac * (1.0 - s_a), s_a * (s_c - s_ac));
    let zhangs_metric = if zd == 0.0 { 0.0 } else { leverage / zd };
    let jd = s_a + s_c - support;
    let jaccard = if jd == 0.0 { 0.0 } else { support / jd };
    let cd = 1.0 - s_c;
    let certainty = if !confidence.is_finite() {
        f64::NAN
    } else if cd == 0.0 {
        0.0
    } else {
        (confidence - s_c) / cd
    };
    let kulczynski = (confidence + conf_ca) / 2.0;
    [
        s_a,
        s_c,
        support,
        confidence,
        lift,
        representativity,
        leverage,
        conviction,
        zhangs_metric,
        jaccard,
        certainty,
        kulczynski,
    ]
}

#[inline]
fn make_key(items: &[u32]) -> Vec<u32> {
    let mut k = items.to_vec();
    k.sort_unstable();
    k
}

fn lookup_support(map: &AHashMap<Vec<u32>, f64>, items: &[u32], role: &str) -> Result<f64> {
    if let Some(&s) = map.get(items) {
        return Ok(s);
    }
    Err(Error::InvalidParameter(format!(
        "missing support for {role} {items:?}; provide complete frequent itemsets or enable support_only"
    )))
}

/// Fill `ant_buf` with all elements of `sorted_iset` not at positions listed in `con_positions`.
#[inline]
fn fill_complement(sorted_iset: &[u32], con_positions: &[usize], ant_buf: &mut Vec<u32>) {
    ant_buf.clear();
    let mut p = 0usize;
    for (i, &item) in sorted_iset.iter().enumerate() {
        if p < con_positions.len() && con_positions[p] == i {
            p += 1;
        } else {
            ant_buf.push(item);
        }
    }
}

/// Evaluate a single rule split `(ant_buf, con_buf)` and append it to `out` if it passes.
#[allow(clippy::too_many_arguments)]
fn evaluate_split(
    s_ac: f64,
    ant: &[u32],
    con: &[u32],
    support_map: &AHashMap<Vec<u32>, f64>,
    support_only: bool,
    filter_idx: usize,
    min_threshold: f64,
    return_indices: &[usize],
    out: &mut Vec<Rule>,
) -> Result<bool> {
    if support_only {
        let passed = s_ac >= min_threshold;
        if passed {
            let metrics = return_indices
                .iter()
                .map(|&ri| if ri == IDX_SUPPORT { s_ac } else { f64::NAN })
                .collect();
            out.push(Rule {
                antecedent: ant.to_vec(),
                consequent: con.to_vec(),
                metrics,
            });
        }
        return Ok(passed);
    }

    let s_a = lookup_support(support_map, ant, "antecedent")?;
    let s_c = lookup_support(support_map, con, "consequent")?;
    let all = compute_metrics(s_ac, s_a, s_c);
    let score = all[filter_idx];
    let eps = if filter_idx == IDX_CONFIDENCE { 1e-12 } else { 0.0 };
    let passed = !score.is_nan() && score + eps >= min_threshold;
    if passed {
        let metrics = return_indices.iter().map(|&ri| all[ri]).collect();
        out.push(Rule {
            antecedent: ant.to_vec(),
            consequent: con.to_vec(),
            metrics,
        });
    }
    Ok(passed)
}

/// Streaming rule generation for a single sorted itemset.
///
/// Uses `ap-genrules` confidence pruning when `filter_idx == IDX_CONFIDENCE`
/// and `!support_only`: because confidence is anti-monotone as items move
/// from antecedent to consequent, any consequent failing `min_threshold`
/// cannot yield passing supersets.
#[allow(clippy::too_many_arguments)]
fn generate_for_itemset(
    iset: &[u32],
    s_ac: f64,
    support_map: &AHashMap<Vec<u32>, f64>,
    support_only: bool,
    filter_idx: usize,
    min_threshold: f64,
    return_indices: &[usize],
) -> Result<Vec<Rule>> {
    let n = iset.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    // Support is constant across all splits of this itemset.
    if (support_only || filter_idx == IDX_SUPPORT) && s_ac < min_threshold {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut ant_buf = Vec::with_capacity(n);
    let mut con_buf = Vec::with_capacity(n);
    let mut con_pos = Vec::with_capacity(n);

    let sorted_owned;
    let sorted: &[u32] = if iset.windows(2).all(|w| w[0] <= w[1]) {
        iset
    } else {
        sorted_owned = make_key(iset);
        &sorted_owned
    };

    // Fast Apriori ap-genrules pruning when filtering strictly by confidence.
    if !support_only && filter_idx == IDX_CONFIDENCE {
        let mut level: Vec<Vec<usize>> = Vec::with_capacity(n);
        for pos in 0..n {
            con_pos.clear();
            con_pos.push(pos);
            con_buf.clear();
            con_buf.push(sorted[pos]);
            fill_complement(sorted, &con_pos, &mut ant_buf);
            if evaluate_split(
                s_ac,
                &ant_buf,
                &con_buf,
                support_map,
                false,
                filter_idx,
                min_threshold,
                return_indices,
                &mut out,
            )? {
                level.push(vec![pos]);
            }
        }

        let mut k = 1usize;
        while k + 1 < n && level.len() >= 2 {
            let mut next_level: Vec<Vec<usize>> = Vec::new();
            for i in 0..level.len() {
                for j in (i + 1)..level.len() {
                    let a = &level[i];
                    let b = &level[j];
                    if a[..k - 1] != b[..k - 1] {
                        break;
                    }
                    con_pos.clear();
                    con_pos.extend_from_slice(a);
                    con_pos.push(b[k - 1]);
                    con_buf.clear();
                    for &p in &con_pos {
                        con_buf.push(sorted[p]);
                    }
                    fill_complement(sorted, &con_pos, &mut ant_buf);
                    if evaluate_split(
                        s_ac,
                        &ant_buf,
                        &con_buf,
                        support_map,
                        false,
                        filter_idx,
                        min_threshold,
                        return_indices,
                        &mut out,
                    )? {
                        next_level.push(con_pos.clone());
                    }
                }
            }
            level = next_level;
            k += 1;
        }
        return Ok(out);
    }

    // General streaming recursive split enumeration with reused buffers.
    fn recurse(
        sorted: &[u32],
        start: usize,
        target_con_len: usize,
        s_ac: f64,
        support_map: &AHashMap<Vec<u32>, f64>,
        support_only: bool,
        filter_idx: usize,
        min_threshold: f64,
        return_indices: &[usize],
        con_pos: &mut Vec<usize>,
        con_buf: &mut Vec<u32>,
        ant_buf: &mut Vec<u32>,
        out: &mut Vec<Rule>,
    ) -> Result<()> {
        let remaining_needed = target_con_len - con_pos.len();
        if remaining_needed == 0 {
            fill_complement(sorted, con_pos, ant_buf);
            let _ = evaluate_split(
                s_ac,
                ant_buf,
                con_buf,
                support_map,
                support_only,
                filter_idx,
                min_threshold,
                return_indices,
                out,
            )?;
            return Ok(());
        }
        let max_start = sorted.len() - remaining_needed;
        for pos in start..=max_start {
            con_pos.push(pos);
            con_buf.push(sorted[pos]);
            recurse(
                sorted,
                pos + 1,
                target_con_len,
                s_ac,
                support_map,
                support_only,
                filter_idx,
                min_threshold,
                return_indices,
                con_pos,
                con_buf,
                ant_buf,
                out,
            )?;
            con_buf.pop();
            con_pos.pop();
        }
        Ok(())
    }

    for con_len in 1..n {
        con_pos.clear();
        con_buf.clear();
        recurse(
            sorted,
            0,
            con_len,
            s_ac,
            support_map,
            support_only,
            filter_idx,
            min_threshold,
            return_indices,
            &mut con_pos,
            &mut con_buf,
            &mut ant_buf,
            &mut out,
        )?;
    }

    Ok(out)
}

/// Association rule generator operating on [`FrequentItemsets`].
#[derive(Debug, Clone)]
pub struct AssociationRules {
    metric: String,
    min_threshold: f64,
    support_only: bool,
    return_metrics: Vec<String>,
}

impl Default for AssociationRules {
    fn default() -> Self {
        Self::new()
    }
}

impl AssociationRules {
    /// Create a new [`AssociationRules`] builder (`metric = "confidence"`, `min_threshold = 0.8`).
    pub fn new() -> Self {
        Self {
            metric: "confidence".to_string(),
            min_threshold: 0.8,
            support_only: false,
            return_metrics: METRIC_NAMES.iter().map(|&s| s.to_string()).collect(),
        }
    }

    /// Set the metric used to filter rules (one of [`METRIC_NAMES`]).
    pub fn metric(mut self, metric: impl Into<String>) -> Self {
        self.metric = metric.into();
        self
    }

    /// Set the minimum threshold for the selected metric.
    pub fn min_threshold(mut self, min_threshold: f64) -> Self {
        self.min_threshold = min_threshold;
        self
    }

    /// If `true`, only compute rule support and fill other metrics with `NaN`.
    pub fn support_only(mut self, support_only: bool) -> Self {
        self.support_only = support_only;
        self
    }

    /// Restrict the metric columns computed and returned in [`AssociationRuleSet`].
    pub fn return_metrics(mut self, metrics: Vec<String>) -> Self {
        self.return_metrics = metrics;
        self
    }

    /// Generate association rules from mined [`FrequentItemsets`].
    pub fn generate(&self, itemsets: &FrequentItemsets) -> Result<AssociationRuleSet> {
        let supports = itemsets.supports();
        let pairs: Vec<(&[u32], f64)> = itemsets
            .iter()
            .zip(supports.iter().copied())
            .map(|((_, items), sup)| (items, sup))
            .collect();
        self.generate_from_slices(&pairs)
    }

    /// Generate association rules from raw `(itemset, relative_support)` pairs.
    pub fn generate_from_slices(&self, itemsets: &[(&[u32], f64)]) -> Result<AssociationRuleSet> {
        let filter_idx = if self.support_only {
            IDX_SUPPORT
        } else {
            METRIC_NAMES
                .iter()
                .position(|&m| m == self.metric.as_str())
                .ok_or_else(|| Error::InvalidParameter(format!("unknown metric '{}'", self.metric)))?
        };

        let return_indices: Vec<usize> = self
            .return_metrics
            .iter()
            .map(|m| {
                METRIC_NAMES
                    .iter()
                    .position(|&name| name == m.as_str())
                    .ok_or_else(|| Error::InvalidParameter(format!("unknown metric '{m}'")))
            })
            .collect::<Result<_>>()?;

        let mut support_map: AHashMap<Vec<u32>, f64> = AHashMap::with_capacity(itemsets.len());
        for &(items, sup) in itemsets {
            if !sup.is_finite() || !(0.0..=1.0).contains(&sup) {
                return Err(Error::InvalidParameter(format!(
                    "itemset support must be finite and in [0.0, 1.0], got {sup}"
                )));
            }
            support_map.insert(make_key(items), sup);
        }

        let eval_one = |&(items, sup): &(&[u32], f64)| -> Result<Vec<Rule>> {
            generate_for_itemset(
                items,
                sup,
                &support_map,
                self.support_only,
                filter_idx,
                self.min_threshold,
                &return_indices,
            )
        };

        #[cfg(feature = "parallel")]
        let nested: Result<Vec<Vec<Rule>>> = itemsets.par_iter().map(eval_one).collect();

        #[cfg(not(feature = "parallel"))]
        let nested: Result<Vec<Vec<Rule>>> = itemsets.iter().map(eval_one).collect();

        let mut rules = Vec::new();
        for chunk in nested? {
            rules.extend(chunk);
        }
        Ok(AssociationRuleSet::new(self.return_metrics.clone(), rules))
    }
}
