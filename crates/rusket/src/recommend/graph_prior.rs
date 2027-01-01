//! Directed sparse typed item-item prior graphs and blending (Amazon COSMO hook).

use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::cmp_score_desc;

/// Per-row normalization applied to a [`SparsePrior`] graph after edge aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "serde", feature = "safetensors"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum RowNorm {
    /// Leave aggregated edge weights unnormalized.
    None,
    /// Scale each non-empty row so its edge weights sum to `1.0`.
    L1,
    /// Scale each non-empty row to unit Euclidean (`L2`) norm.
    L2,
}

/// Directed sparse typed item-item prior graph stored as canonical ascending-column CSR.
///
/// Each stored edge `(src, dst)` retains its aggregated per-relation provenance
/// `Vec<(relation_id, scaled_weight)>` sorted by ascending `relation_id`, normalized
/// by the exact same row factor as `data` so provenance sums match `data`.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "SparsePriorRaw"))]
pub struct SparsePrior {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    row_norm: RowNorm,
    edge_relations: Vec<Vec<(u32, f32)>>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct SparsePriorRaw {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    row_norm: RowNorm,
    edge_relations: Vec<Vec<(u32, f32)>>,
}

#[cfg(feature = "serde")]
impl TryFrom<SparsePriorRaw> for SparsePrior {
    type Error = String;

    fn try_from(raw: SparsePriorRaw) -> std::result::Result<Self, Self::Error> {
        let prior = Self {
            n_items: raw.n_items,
            indptr: raw.indptr,
            indices: raw.indices,
            data: raw.data,
            row_norm: raw.row_norm,
            edge_relations: raw.edge_relations,
        };
        prior.validate()?;
        Ok(prior)
    }
}

impl SparsePrior {
    /// Construct a canonical directed [`SparsePrior`] from typed COO edges `src -> dst`.
    ///
    /// Duplicate `(src, dst)` edges are aggregated deterministically by summing scaled
    /// weights (`weight * relation_weights[rel_id]`) and merging per-relation provenance
    /// sorted by ascending `relation_id`. Self-edges are dropped when `drop_self_edges` is `true`,
    /// and zero-weight edges are omitted after aggregation.
    #[allow(clippy::too_many_arguments)]
    pub fn from_edges(
        n_items: usize,
        src: &[i32],
        dst: &[i32],
        weights: &[f32],
        relation_ids: Option<&[u32]>,
        relation_weights: Option<&[f32]>,
        drop_self_edges: bool,
        row_norm: RowNorm,
    ) -> Result<Self> {
        if i32::try_from(n_items).is_err() {
            return Err(Error::CapacityExceeded(format!("n_items ({n_items}) exceeds i32::MAX")));
        }
        let n_edges = src.len();
        if dst.len() != n_edges || weights.len() != n_edges {
            return Err(Error::InvalidShape(format!(
                "edge array lengths must match: src={n_edges}, dst={}, weights={}",
                dst.len(),
                weights.len()
            )));
        }
        if let Some(rids) = relation_ids
            && rids.len() != n_edges
        {
            return Err(Error::InvalidShape(format!(
                "relation_ids length ({}) must match src length ({n_edges})",
                rids.len()
            )));
        }
        if let Some(rw) = relation_weights {
            for (rel_idx, &w) in rw.iter().enumerate() {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "relation_weights[{rel_idx}] must be finite and >= 0, got {w}"
                    )));
                }
            }
        }

        // Pass 1: validate all edges and count retained entries per source row.
        let mut counts = vec![0usize; n_items + 1];
        for idx in 0..n_edges {
            let s = src[idx];
            let d = dst[idx];
            let w = weights[idx];
            if s < 0 || (s as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "src[{idx}]={s} out of bounds for n_items={n_items}"
                )));
            }
            if d < 0 || (d as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "dst[{idx}]={d} out of bounds for n_items={n_items}"
                )));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "weights[{idx}] must be finite and >= 0, got {w}"
                )));
            }
            let rel_id = relation_ids.map_or(0, |rids| rids[idx]);
            let rel_scale = match relation_weights {
                Some(rw) => {
                    let r_idx = rel_id as usize;
                    if r_idx >= rw.len() {
                        return Err(Error::InvalidIndex(format!(
                            "relation_ids[{idx}]={rel_id} out of bounds for relation_weights len {}",
                            rw.len()
                        )));
                    }
                    rw[r_idx]
                }
                None => 1.0,
            };
            let scaled = (w as f64) * (rel_scale as f64);
            if !scaled.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "scaled edge weight overflowed at edge {idx}"
                )));
            }
            if !(drop_self_edges && s == d) && scaled > 0.0 {
                counts[s as usize + 1] += 1;
            }
        }

        for r in 0..n_items {
            counts[r + 1] += counts[r];
        }
        let total_kept = counts[n_items];
        if total_kept == 0 {
            return Ok(Self {
                n_items,
                indptr: vec![0_i64; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                row_norm,
                edge_relations: Vec::new(),
            });
        }

        // Pass 2: scatter retained edges into a single flat buffer grouped by source row.
        let mut flat = vec![(0_i32, 0_u32, 0.0_f64); total_kept];
        let mut cursor = counts[..n_items].to_vec();
        for idx in 0..n_edges {
            let s = src[idx];
            let d = dst[idx];
            if drop_self_edges && s == d {
                continue;
            }
            let rel_id = relation_ids.map_or(0, |rids| rids[idx]);
            let rel_scale = relation_weights.map_or(1.0, |rw| rw[rel_id as usize]);
            let scaled = (weights[idx] as f64) * (rel_scale as f64);
            if scaled > 0.0 {
                let row = s as usize;
                let pos = cursor[row];
                flat[pos] = (d, rel_id, scaled);
                cursor[row] += 1;
            }
        }

        // Pass 3: per row, sort by (dst, rel_id), aggregate duplicates, and apply row norm.
        let mut indptr = Vec::with_capacity(n_items + 1);
        let mut indices = Vec::with_capacity(total_kept);
        let mut data = Vec::with_capacity(total_kept);
        let mut edge_relations = Vec::with_capacity(total_kept);
        indptr.push(0_i64);

        type RowEdge = (i32, f64, Vec<(u32, f64)>);
        let mut row_edges: Vec<RowEdge> = Vec::new();
        for r in 0..n_items {
            let start = counts[r];
            let end = counts[r + 1];
            if start < end {
                let slice = &mut flat[start..end];
                slice.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                row_edges.clear();
                let mut pos = 0usize;
                while pos < slice.len() {
                    let cur_dst = slice[pos].0;
                    let mut rels: Vec<(u32, f64)> = Vec::new();
                    let mut edge_sum = 0.0_f64;
                    while pos < slice.len() && slice[pos].0 == cur_dst {
                        let cur_rel = slice[pos].1;
                        let mut rel_sum = 0.0_f64;
                        while pos < slice.len() && slice[pos].0 == cur_dst && slice[pos].1 == cur_rel {
                            rel_sum += slice[pos].2;
                            pos += 1;
                        }
                        if rel_sum > 0.0 {
                            edge_sum += rel_sum;
                            rels.push((cur_rel, rel_sum));
                        }
                    }
                    if edge_sum > 0.0 {
                        if !edge_sum.is_finite() {
                            return Err(Error::NumericalFailure(format!(
                                "aggregated edge weight overflowed at ({r}, {cur_dst})"
                            )));
                        }
                        row_edges.push((cur_dst, edge_sum, rels));
                    }
                }

                let scale = match row_norm {
                    RowNorm::None => 1.0_f64,
                    RowNorm::L1 => {
                        let sum: f64 = row_edges.iter().map(|&(_, w, _)| w).sum();
                        if sum > 0.0 { 1.0 / sum } else { 1.0 }
                    }
                    RowNorm::L2 => {
                        let sum_sq: f64 = row_edges.iter().map(|&(_, w, _)| w * w).sum();
                        let norm = sum_sq.sqrt();
                        if norm > 0.0 { 1.0 / norm } else { 1.0 }
                    }
                };
                if !scale.is_finite() {
                    return Err(Error::NumericalFailure(format!(
                        "row normalization factor is non-finite for row {r}"
                    )));
                }

                for (dst_id, edge_sum, rels) in row_edges.drain(..) {
                    let val = (edge_sum * scale) as f32;
                    if !val.is_finite() {
                        return Err(Error::NumericalFailure(format!(
                            "normalized edge weight overflowed f32 at ({r}, {dst_id})"
                        )));
                    }
                    if val > 0.0 {
                        let scaled_rels: Vec<(u32, f32)> = rels
                            .into_iter()
                            .filter_map(|(rel_id, rw)| {
                                let v = (rw * scale) as f32;
                                (v > 0.0 && v.is_finite()).then_some((rel_id, v))
                            })
                            .collect();
                        indices.push(dst_id);
                        data.push(val);
                        edge_relations.push(scaled_rels);
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        Ok(Self {
            n_items,
            indptr,
            indices,
            data,
            row_norm,
            edge_relations,
        })
    }

    /// Number of items (both rows and columns) in this prior graph.
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// CSR row pointer array of length `n_items + 1`.
    #[inline]
    pub fn indptr(&self) -> &[i64] {
        &self.indptr
    }

    /// Canonical ascending column index array aligned with [`Self::data`].
    #[inline]
    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// Aggregated (and optionally normalized) edge weight array aligned with [`Self::indices`].
    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Validate deserialized CSR and provenance invariants.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if i32::try_from(self.n_items).is_err() {
            return Err(format!("SparsePrior n_items ({}) exceeds i32::MAX", self.n_items));
        }
        let expected_indptr = self
            .n_items
            .checked_add(1)
            .ok_or_else(|| "SparsePrior n_items + 1 overflow".to_string())?;
        if self.indptr.len() != expected_indptr {
            return Err(format!(
                "SparsePrior indptr len ({}) != n_items + 1 ({expected_indptr})",
                self.indptr.len()
            ));
        }
        if self.indices.len() != self.data.len() || self.indices.len() != self.edge_relations.len() {
            return Err(format!(
                "SparsePrior buffer length mismatch: indices={}, data={}, edge_relations={}",
                self.indices.len(),
                self.data.len(),
                self.edge_relations.len()
            ));
        }
        if self.indptr[0] != 0 {
            return Err(format!("SparsePrior indptr[0] must be 0, got {}", self.indptr[0]));
        }
        for w in self.indptr.windows(2) {
            if w[0] < 0 || w[1] < w[0] {
                return Err(format!("SparsePrior non-monotonic indptr [{}, {}]", w[0], w[1]));
            }
        }
        let last = usize::try_from(*self.indptr.last().unwrap_or(&0))
            .map_err(|_| "SparsePrior final indptr overflows usize".to_string())?;
        if last != self.indices.len() {
            return Err(format!(
                "SparsePrior final indptr ({last}) != nnz ({})",
                self.indices.len()
            ));
        }
        for &col in &self.indices {
            if col < 0 || (col as usize) >= self.n_items {
                return Err(format!(
                    "SparsePrior column index {col} out of bounds for n_items={}",
                    self.n_items
                ));
            }
        }
        for &val in &self.data {
            if !val.is_finite() {
                return Err(format!("SparsePrior contains non-finite edge weight {val}"));
            }
        }
        for rels in &self.edge_relations {
            for &(_, w) in rels {
                if !w.is_finite() {
                    return Err(format!("SparsePrior contains non-finite relation weight {w}"));
                }
            }
        }
        Ok(())
    }

    /// Normalization mode applied to each row of this prior graph.
    #[inline]
    pub fn row_norm(&self) -> RowNorm {
        self.row_norm
    }

    /// Borrow per-edge relation provenance aligned with [`Self::indices`] and [`Self::data`].
    #[inline]
    pub fn edge_relations(&self) -> &[Vec<(u32, f32)>] {
        &self.edge_relations
    }

    /// Reconstruct a [`SparsePrior`] from validated CSR arrays and per-edge relation provenance.
    #[cfg_attr(not(feature = "safetensors"), allow(dead_code))]
    pub(crate) fn from_parts(
        n_items: usize,
        indptr: Vec<i64>,
        indices: Vec<i32>,
        data: Vec<f32>,
        row_norm: RowNorm,
        edge_relations: Vec<Vec<(u32, f32)>>,
    ) -> Result<Self> {
        let prior = Self {
            n_items,
            indptr,
            indices,
            data,
            row_norm,
            edge_relations,
        };
        prior.validate().map_err(Error::InvalidModel)?;
        Ok(prior)
    }

    /// Return per-relation provenance `(relation_id, scaled_weight)` for directed edge `src -> dst`.
    ///
    /// Returns an empty slice when `src` or `dst` is out of bounds or the edge is absent.
    pub fn relations_for_edge(&self, src: usize, dst: usize) -> &[(u32, f32)] {
        if src >= self.n_items || dst >= self.n_items {
            return &[];
        }
        let Ok(dst_i32) = i32::try_from(dst) else {
            return &[];
        };
        let start = self.indptr[src] as usize;
        let end = self.indptr[src + 1] as usize;
        match self.indices[start..end].binary_search(&dst_i32) {
            Ok(offset) => &self.edge_relations[start + offset],
            Err(_) => &[],
        }
    }
}

/// Blend a collaborative-filtering CSR item-item graph with a directed [`SparsePrior`].
///
/// For each item row `i`:
/// - When `preserve_empty_prior_rows` is `true` and row `i` of `prior` is empty, the CF row
///   is kept unscaled (`cf_i`).
/// - Otherwise entries are combined as `(1.0 - alpha) * cf_i + alpha * prior_i`.
///
/// Handles arbitrary CF row orderings (ascending column ID or descending score) and sums
/// duplicate column entries safely via a per-row accumulator. Zero and non-finite entries are
/// dropped, at most `top_k` entries are kept (`None` retains all, `Some(0)` keeps no edges),
/// and each output row is sorted by ascending column ID when `!sort_by_score_desc` or by
/// [`cmp_score_desc`] when `sort_by_score_desc` is `true`.
#[allow(clippy::too_many_arguments)]
pub fn blend_csr_graphs(
    cf_indptr: &[i64],
    cf_indices: &[i32],
    cf_data: &[f32],
    prior: &SparsePrior,
    alpha: f32,
    top_k: Option<usize>,
    preserve_empty_prior_rows: bool,
    sort_by_score_desc: bool,
) -> Result<(Vec<i64>, Vec<i32>, Vec<f32>)> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidParameter(format!(
            "alpha must be finite and in [0.0, 1.0], got {alpha}"
        )));
    }
    let n_items = prior.n_items();
    let expected_indptr = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflows usize".into()))?;
    if cf_indptr.len() != expected_indptr {
        return Err(Error::InvalidShape(format!(
            "cf_indptr length ({}) must equal prior.n_items() + 1 ({expected_indptr})",
            cf_indptr.len()
        )));
    }
    // Validates structural CSR invariants, column bounds, and finiteness of all CF values.
    let _ = CsrView::new(cf_indptr, cf_indices, cf_data, n_items, n_items)?;

    if n_items == 0 || top_k == Some(0) {
        return Ok((vec![0_i64; expected_indptr], Vec::new(), Vec::new()));
    }

    let alpha_f64 = alpha as f64;
    let one_minus_alpha = 1.0_f64 - alpha_f64;

    let blend_row = |i: usize| -> Vec<(i32, f32)> {
        let cf_s = cf_indptr[i] as usize;
        let cf_e = cf_indptr[i + 1] as usize;
        let pr_s = prior.indptr[i] as usize;
        let pr_e = prior.indptr[i + 1] as usize;
        let prior_empty = pr_s == pr_e;

        let mut acc: AHashMap<i32, f64> = AHashMap::with_capacity((cf_e - cf_s) + (pr_e - pr_s));
        if preserve_empty_prior_rows && prior_empty {
            for pos in cf_s..cf_e {
                *acc.entry(cf_indices[pos]).or_insert(0.0) += cf_data[pos] as f64;
            }
        } else {
            if one_minus_alpha != 0.0 {
                for pos in cf_s..cf_e {
                    *acc.entry(cf_indices[pos]).or_insert(0.0) += one_minus_alpha * (cf_data[pos] as f64);
                }
            }
            if alpha_f64 != 0.0 {
                for pos in pr_s..pr_e {
                    *acc.entry(prior.indices[pos]).or_insert(0.0) += alpha_f64 * (prior.data[pos] as f64);
                }
            }
        }

        if acc.is_empty() {
            return Vec::new();
        }
        let mut entries: Vec<(i32, f32)> = acc
            .into_iter()
            .filter_map(|(col, val)| {
                let vf = val as f32;
                (vf.is_finite() && vf != 0.0).then_some((col, vf))
            })
            .collect();

        if let Some(k) = top_k
            && entries.len() > k
        {
            entries.select_nth_unstable_by(k - 1, cmp_score_desc);
            entries.truncate(k);
        }
        if sort_by_score_desc {
            entries.sort_unstable_by(cmp_score_desc);
        } else {
            entries.sort_unstable_by_key(|&(col, _)| col);
        }
        entries
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_items).into_par_iter().map(blend_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_items).map(blend_row).collect();

    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(expected_indptr);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    indptr.push(0_i64);
    for row in rows {
        for (col, val) in row {
            indices.push(col);
            data.push(val);
        }
        indptr.push(indices.len() as i64);
    }

    Ok((indptr, indices, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_edges_merges_duplicates_tracks_provenance_and_normalizes() {
        let src = [0, 0, 0, 0, 1];
        let dst = [2, 1, 2, 0, 2];
        let weights = [1.0_f32, 3.0, 2.0, 9.0, 4.0];
        let rel_ids = [2_u32, 0, 1, 0, 1];
        let rel_weights = [1.0_f32, 2.0, 3.0];

        let prior = SparsePrior::from_edges(
            3,
            &src,
            &dst,
            &weights,
            Some(&rel_ids),
            Some(&rel_weights),
            true,
            RowNorm::L1,
        )
        .unwrap();

        assert_eq!(prior.n_items(), 3);
        assert_eq!(prior.row_norm(), RowNorm::L1);
        // Row 0 raw: (0,1)=3*1=3, (0,2)=1*3 + 2*2=7; total=10 -> [0.3, 0.7]
        assert_eq!(prior.indices(), &[1, 2, 2]);
        assert!((prior.data()[0] - 0.3).abs() < 1e-6);
        assert!((prior.data()[1] - 0.7).abs() < 1e-6);
        assert!((prior.data()[2] - 1.0).abs() < 1e-6);

        let rels_02 = prior.relations_for_edge(0, 2);
        assert_eq!(rels_02.len(), 2);
        assert_eq!(rels_02[0].0, 1);
        assert!((rels_02[0].1 - 0.4).abs() < 1e-6);
        assert_eq!(rels_02[1].0, 2);
        assert!((rels_02[1].1 - 0.3).abs() < 1e-6);
        let rel_sum: f32 = rels_02.iter().map(|&(_, w)| w).sum();
        assert!((rel_sum - prior.data()[1]).abs() < 1e-6);

        // Self-edge was dropped; missing/oob edges return empty slice.
        assert!(prior.relations_for_edge(0, 0).is_empty());
        assert!(prior.relations_for_edge(2, 0).is_empty());
        assert!(prior.relations_for_edge(99, 0).is_empty());
    }

    #[test]
    fn from_edges_l2_norm_and_validation() {
        let prior = SparsePrior::from_edges(2, &[0, 0], &[1, 0], &[3.0, 4.0], None, None, false, RowNorm::L2).unwrap();
        assert_eq!(prior.indices(), &[0, 1]);
        assert!((prior.data()[0] - 0.8).abs() < 1e-6);
        assert!((prior.data()[1] - 0.6).abs() < 1e-6);
        assert_eq!(prior.relations_for_edge(0, 0)[0].0, 0);
        assert!((prior.relations_for_edge(0, 0)[0].1 - 0.8).abs() < 1e-6);

        // Reject negative weight, NaN, Inf, oob index, bad rel weight, bad rel id.
        assert!(SparsePrior::from_edges(2, &[0], &[1], &[-1.0], None, None, false, RowNorm::None).is_err());
        assert!(SparsePrior::from_edges(2, &[0], &[1], &[f32::NAN], None, None, false, RowNorm::None).is_err());
        assert!(SparsePrior::from_edges(2, &[0], &[1], &[f32::INFINITY], None, None, false, RowNorm::None).is_err());
        assert!(SparsePrior::from_edges(2, &[0], &[2], &[1.0], None, None, false, RowNorm::None).is_err());
        assert!(
            SparsePrior::from_edges(2, &[0], &[1], &[1.0], Some(&[0]), Some(&[-0.5]), false, RowNorm::None).is_err()
        );
        assert!(
            SparsePrior::from_edges(2, &[0], &[1], &[1.0], Some(&[1]), Some(&[1.0]), false, RowNorm::None).is_err()
        );
        assert!(SparsePrior::from_edges(2, &[0], &[1], &[1.0], None, Some(&[]), false, RowNorm::None).is_err());
        assert!(SparsePrior::from_edges(2, &[0, 1], &[1], &[1.0], None, None, false, RowNorm::None).is_err());
    }

    #[test]
    fn blend_csr_handles_unsorted_cf_and_preserve_empty_prior_rows() {
        // Prior only has row 0 -> item 2 (weight 1.0); rows 1 and 2 are empty.
        let prior = SparsePrior::from_edges(3, &[0], &[2], &[1.0], None, None, true, RowNorm::None).unwrap();

        // CF row 0 is intentionally sorted descending by score (col 2 then col 1).
        // CF row 1 has col 0 (score 0.8).
        let cf_indptr = [0_i64, 2, 3, 3];
        let cf_indices = [2_i32, 1, 0];
        let cf_data = [0.2_f32, 0.8, 0.8];

        // Preserve empty prior rows, canonical ascending column sort.
        let (ip, ix, dt) = blend_csr_graphs(&cf_indptr, &cf_indices, &cf_data, &prior, 0.5, None, true, false).unwrap();
        assert_eq!(ip, vec![0, 2, 3, 3]);
        assert_eq!(ix, vec![1, 2, 0]);
        assert!((dt[0] - 0.4).abs() < 1e-6); // 0.5 * 0.8
        assert!((dt[1] - 0.6).abs() < 1e-6); // 0.5 * 0.2 + 0.5 * 1.0
        assert!((dt[2] - 0.8).abs() < 1e-6); // row 1 preserved unscaled

        // Do not preserve empty prior rows, descending score sort, top_k = Some(1).
        let (ip2, ix2, dt2) =
            blend_csr_graphs(&cf_indptr, &cf_indices, &cf_data, &prior, 0.5, Some(1), false, true).unwrap();
        assert_eq!(ip2, vec![0, 1, 2, 2]);
        assert_eq!(ix2, vec![2, 0]);
        assert!((dt2[0] - 0.6).abs() < 1e-6);
        assert!((dt2[1] - 0.4).abs() < 1e-6);

        // top_k = Some(0) keeps no edges.
        let (ip0, ix0, dt0) =
            blend_csr_graphs(&cf_indptr, &cf_indices, &cf_data, &prior, 0.5, Some(0), true, true).unwrap();
        assert_eq!(ip0, vec![0, 0, 0, 0]);
        assert!(ix0.is_empty() && dt0.is_empty());

        // Validation checks.
        assert!(blend_csr_graphs(&cf_indptr, &cf_indices, &cf_data, &prior, 1.5, None, false, false).is_err());
        assert!(blend_csr_graphs(&cf_indptr, &cf_indices, &cf_data, &prior, f32::NAN, None, false, false).is_err());
        assert!(blend_csr_graphs(&[0, 1], &cf_indices, &cf_data, &prior, 0.5, None, false, false).is_err());
    }
}
