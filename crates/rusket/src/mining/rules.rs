use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::mining::result::{AssociationRuleSet, FrequentItemsets, Rule};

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

const SUPPORT_COL: usize = 2;
const CONFIDENCE_COL: usize = 3;

#[inline]
pub(crate) fn compute_metrics(s_ac: f64, s_a: f64, s_c: f64) -> [f64; 12] {
    let conf = if s_a > 0.0 { s_ac / s_a } else { f64::NAN };
    let rev_conf = if s_c > 0.0 { s_ac / s_c } else { f64::NAN };
    let lift = if s_c > 0.0 && conf.is_finite() {
        conf / s_c
    } else {
        f64::NAN
    };
    let leverage = s_ac - s_a * s_c;
    let conviction = if !conf.is_finite() {
        f64::NAN
    } else if conf >= 1.0 {
        f64::INFINITY
    } else {
        (1.0 - s_c) / (1.0 - conf)
    };
    let z_denom = (s_ac * (1.0 - s_a)).max(s_a * (s_c - s_ac));
    let zhangs = if z_denom == 0.0 { 0.0 } else { leverage / z_denom };
    let j_denom = s_a + s_c - s_ac;
    let jaccard = if j_denom == 0.0 { 0.0 } else { s_ac / j_denom };
    let c_denom = 1.0 - s_c;
    let certainty = if !conf.is_finite() {
        f64::NAN
    } else if c_denom == 0.0 {
        0.0
    } else {
        (conf - s_c) / c_denom
    };
    let kulczynski = 0.5 * (conf + rev_conf);
    [
        s_a, s_c, s_ac, conf, lift, 1.0, leverage, conviction, zhangs, jaccard, certainty, kulczynski,
    ]
}

fn sorted_key(items: &[u32]) -> Vec<u32> {
    let mut k = items.to_vec();
    k.sort_unstable();
    k
}

struct RuleEvalCtx<'a> {
    supports: &'a AHashMap<Vec<u32>, f64>,
    support_only: bool,
    filter_col: usize,
    min_threshold: f64,
    return_cols: &'a [usize],
}

impl<'a> RuleEvalCtx<'a> {
    fn score_and_push(&self, s_ac: f64, ant: &[u32], con: &[u32], out: &mut Vec<Rule>) -> Result<bool> {
        if self.support_only {
            if s_ac.partial_cmp(&self.min_threshold).is_none_or(|o| o.is_lt()) {
                return Ok(false);
            }
            let metrics = self
                .return_cols
                .iter()
                .map(|&c| if c == SUPPORT_COL { s_ac } else { f64::NAN })
                .collect();
            out.push(Rule {
                antecedent: ant.to_vec(),
                consequent: con.to_vec(),
                metrics,
            });
            return Ok(true);
        }

        let s_a = self.supports.get(ant).copied().ok_or_else(|| {
            Error::InvalidParameter(format!(
                "missing support for antecedent {ant:?}; supply complete frequent itemsets or set support_only"
            ))
        })?;
        let s_c = self.supports.get(con).copied().ok_or_else(|| {
            Error::InvalidParameter(format!(
                "missing support for consequent {con:?}; supply complete frequent itemsets or set support_only"
            ))
        })?;

        let all = compute_metrics(s_ac, s_a, s_c);
        let val = all[self.filter_col];
        let tol = if self.filter_col == CONFIDENCE_COL { 1e-12 } else { 0.0 };
        if !(!val.is_nan() && val + tol >= self.min_threshold) {
            return Ok(false);
        }
        let metrics = self.return_cols.iter().map(|&c| all[c]).collect();
        out.push(Rule {
            antecedent: ant.to_vec(),
            consequent: con.to_vec(),
            metrics,
        });
        Ok(true)
    }
}

#[inline]
fn build_complement(sorted: &[u32], picked: &[usize], ant: &mut Vec<u32>) {
    ant.clear();
    let mut j = 0usize;
    for (i, &item) in sorted.iter().enumerate() {
        if j < picked.len() && picked[j] == i {
            j += 1;
        } else {
            ant.push(item);
        }
    }
}

fn expand_itemset(ctx: &RuleEvalCtx<'_>, raw_items: &[u32], s_ac: f64) -> Result<Vec<Rule>> {
    let n = raw_items.len();
    if n < 2
        || ((ctx.support_only || ctx.filter_col == SUPPORT_COL)
            && s_ac.partial_cmp(&ctx.min_threshold).is_none_or(|o| o.is_lt()))
    {
        return Ok(Vec::new());
    }

    let owned;
    let sorted: &[u32] = if raw_items.windows(2).all(|w| w[0] <= w[1]) {
        raw_items
    } else {
        owned = sorted_key(raw_items);
        &owned
    };

    let mut out = Vec::new();
    let mut ant = Vec::with_capacity(n);
    let mut con = Vec::with_capacity(n);
    let mut picked = Vec::with_capacity(n);

    // Apriori ap-genrules: confidence decreases monotonically as items move to the consequent.
    if !ctx.support_only && ctx.filter_col == CONFIDENCE_COL {
        let mut level: Vec<Vec<usize>> = Vec::with_capacity(n);
        for p in 0..n {
            picked.clear();
            picked.push(p);
            con.clear();
            con.push(sorted[p]);
            build_complement(sorted, &picked, &mut ant);
            if ctx.score_and_push(s_ac, &ant, &con, &mut out)? {
                level.push(vec![p]);
            }
        }
        let mut k = 1usize;
        while k + 1 < n && level.len() >= 2 {
            let mut next_level = Vec::new();
            for i in 0..level.len() {
                for j in (i + 1)..level.len() {
                    if level[i][..k - 1] != level[j][..k - 1] {
                        break;
                    }
                    picked.clear();
                    picked.extend_from_slice(&level[i]);
                    picked.push(level[j][k - 1]);
                    con.clear();
                    con.extend(picked.iter().map(|&idx| sorted[idx]));
                    build_complement(sorted, &picked, &mut ant);
                    if ctx.score_and_push(s_ac, &ant, &con, &mut out)? {
                        next_level.push(picked.clone());
                    }
                }
            }
            level = next_level;
            k += 1;
        }
        return Ok(out);
    }

    struct SplitState<'a, 'b> {
        ctx: &'a RuleEvalCtx<'b>,
        sorted: &'a [u32],
        s_ac: f64,
        picked: Vec<usize>,
        con: Vec<u32>,
        ant: Vec<u32>,
        out: Vec<Rule>,
    }

    impl SplitState<'_, '_> {
        fn emit(&mut self, start: usize, need: usize) -> Result<()> {
            if need == 0 {
                build_complement(self.sorted, &self.picked, &mut self.ant);
                self.ctx
                    .score_and_push(self.s_ac, &self.ant, &self.con, &mut self.out)?;
                return Ok(());
            }
            for pos in start..=(self.sorted.len() - need) {
                self.picked.push(pos);
                self.con.push(self.sorted[pos]);
                self.emit(pos + 1, need - 1)?;
                self.con.pop();
                self.picked.pop();
            }
            Ok(())
        }
    }

    let mut state = SplitState {
        ctx,
        sorted,
        s_ac,
        picked,
        con,
        ant,
        out,
    };
    for con_len in 1..n {
        state.picked.clear();
        state.con.clear();
        state.emit(0, con_len)?;
    }
    Ok(state.out)
}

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
    pub fn new() -> Self {
        Self {
            metric: "confidence".to_string(),
            min_threshold: 0.8,
            support_only: false,
            return_metrics: METRIC_NAMES.iter().map(|&s| s.to_string()).collect(),
        }
    }

    pub fn metric(mut self, metric: impl Into<String>) -> Self {
        self.metric = metric.into();
        self
    }

    pub fn min_threshold(mut self, min_threshold: f64) -> Self {
        self.min_threshold = min_threshold;
        self
    }

    pub fn support_only(mut self, support_only: bool) -> Self {
        self.support_only = support_only;
        self
    }

    pub fn return_metrics(mut self, metrics: Vec<String>) -> Self {
        self.return_metrics = metrics;
        self
    }

    pub fn generate(&self, itemsets: &FrequentItemsets) -> Result<AssociationRuleSet> {
        let sups = itemsets.supports();
        let pairs: Vec<(&[u32], f64)> = itemsets
            .iter()
            .zip(sups)
            .map(|((_, items), sup)| (items, sup))
            .collect();
        self.generate_from_slices(&pairs)
    }

    pub fn generate_from_slices(&self, itemsets: &[(&[u32], f64)]) -> Result<AssociationRuleSet> {
        let metric_idx = |name: &str| {
            METRIC_NAMES
                .iter()
                .position(|&m| m == name)
                .ok_or_else(|| Error::InvalidParameter(format!("unknown metric '{name}'")))
        };

        let filter_col = if self.support_only {
            SUPPORT_COL
        } else {
            metric_idx(&self.metric)?
        };
        let return_cols: Vec<usize> = self
            .return_metrics
            .iter()
            .map(|m| metric_idx(m))
            .collect::<Result<_>>()?;

        let mut supports = AHashMap::with_capacity(itemsets.len());
        for &(items, sup) in itemsets {
            if !sup.is_finite() || !(0.0..=1.0).contains(&sup) {
                return Err(Error::InvalidParameter(format!(
                    "itemset support must be finite and in [0.0, 1.0], got {sup}"
                )));
            }
            supports.insert(sorted_key(items), sup);
        }

        let ctx = RuleEvalCtx {
            supports: &supports,
            support_only: self.support_only,
            filter_col,
            min_threshold: self.min_threshold,
            return_cols: &return_cols,
        };

        #[cfg(feature = "parallel")]
        let batches: Result<Vec<Vec<Rule>>> = itemsets
            .par_iter()
            .map(|&(items, sup)| expand_itemset(&ctx, items, sup))
            .collect();

        #[cfg(not(feature = "parallel"))]
        let batches: Result<Vec<Vec<Rule>>> = itemsets
            .iter()
            .map(|&(items, sup)| expand_itemset(&ctx, items, sup))
            .collect();

        let mut rules = Vec::new();
        for batch in batches? {
            rules.extend(batch);
        }
        Ok(AssociationRuleSet::new(self.return_metrics.clone(), rules))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_min_threshold_fails_closed() {
        let itemsets: Vec<(&[u32], f64)> = vec![(&[0], 0.5), (&[1], 0.5), (&[0, 1], 0.4)];
        let rules = AssociationRules::new()
            .metric("confidence")
            .min_threshold(f64::NAN)
            .generate_from_slices(&itemsets)
            .unwrap();
        assert_eq!(rules.len(), 0);

        let rules_sup = AssociationRules::new()
            .support_only(true)
            .min_threshold(f64::NAN)
            .generate_from_slices(&itemsets)
            .unwrap();
        assert_eq!(rules_sup.len(), 0);
    }
}
