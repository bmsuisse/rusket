use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::cmp_score_desc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "serde", feature = "safetensors"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum RowNorm {
    None,
    L1,
    L2,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "SparsePriorWire"))]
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
struct SparsePriorWire {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    row_norm: RowNorm,
    edge_relations: Vec<Vec<(u32, f32)>>,
}

#[cfg(feature = "serde")]
impl TryFrom<SparsePriorWire> for SparsePrior {
    type Error = String;

    fn try_from(wire: SparsePriorWire) -> std::result::Result<Self, Self::Error> {
        let prior = Self {
            n_items: wire.n_items,
            indptr: wire.indptr,
            indices: wire.indices,
            data: wire.data,
            row_norm: wire.row_norm,
            edge_relations: wire.edge_relations,
        };
        prior.validate()?;
        Ok(prior)
    }
}

type MergedEdge = (i32, f64, Vec<(u32, f64)>);

fn compute_row_scale(weights: &[MergedEdge], norm: RowNorm, row_idx: usize) -> Result<f64> {
    let denom = match norm {
        RowNorm::None => return Ok(1.0),
        RowNorm::L1 => weights.iter().map(|&(_, w, _)| w).sum::<f64>(),
        RowNorm::L2 => weights.iter().map(|&(_, w, _)| w * w).sum::<f64>().sqrt(),
    };
    let scale = if denom > 0.0 { 1.0 / denom } else { 1.0 };
    if !scale.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite row normalization factor at row {row_idx}"
        )));
    }
    Ok(scale)
}

impl SparsePrior {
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
                "edge slice length mismatch: src={n_edges}, dst={}, weights={}",
                dst.len(),
                weights.len()
            )));
        }
        if let Some(rids) = relation_ids
            && rids.len() != n_edges
        {
            return Err(Error::InvalidShape(format!(
                "relation_ids len ({}) != src len ({n_edges})",
                rids.len()
            )));
        }
        if let Some(rw) = relation_weights {
            for (idx, &w) in rw.iter().enumerate() {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "relation_weights[{idx}] must be finite and >= 0, got {w}"
                    )));
                }
            }
        }

        // Validate edges and count kept entries per source row before scattering.
        let mut offsets = vec![0usize; n_items + 1];
        for i in 0..n_edges {
            let (s, d, w) = (src[i], dst[i], weights[i]);
            if s < 0 || (s as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "src[{i}]={s} out of bounds for n_items={n_items}"
                )));
            }
            if d < 0 || (d as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "dst[{i}]={d} out of bounds for n_items={n_items}"
                )));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "weights[{i}] must be finite and >= 0, got {w}"
                )));
            }
            let rid = relation_ids.map_or(0u32, |r| r[i]);
            let r_scale = match relation_weights {
                Some(rw) => *rw.get(rid as usize).ok_or_else(|| {
                    Error::InvalidIndex(format!(
                        "relation_ids[{i}]={rid} out of bounds for relation_weights len {}",
                        rw.len()
                    ))
                })?,
                None => 1.0,
            };
            let scaled = (w as f64) * (r_scale as f64);
            if !scaled.is_finite() {
                return Err(Error::NumericalFailure(format!("edge weight overflow at index {i}")));
            }
            if scaled > 0.0 && !(drop_self_edges && s == d) {
                offsets[s as usize + 1] += 1;
            }
        }

        for r in 0..n_items {
            offsets[r + 1] += offsets[r];
        }
        let kept = offsets[n_items];
        if kept == 0 {
            return Ok(Self {
                n_items,
                indptr: vec![0i64; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                row_norm,
                edge_relations: Vec::new(),
            });
        }

        let mut bucketed = vec![(0i32, 0u32, 0.0f64); kept];
        let mut write_pos = offsets[..n_items].to_vec();
        for i in 0..n_edges {
            let (s, d) = (src[i], dst[i]);
            if drop_self_edges && s == d {
                continue;
            }
            let rid = relation_ids.map_or(0u32, |r| r[i]);
            let r_scale = relation_weights.map_or(1.0, |rw| rw[rid as usize]);
            let scaled = (weights[i] as f64) * (r_scale as f64);
            if scaled > 0.0 {
                let row = s as usize;
                let dst_slot = write_pos[row];
                bucketed[dst_slot] = (d, rid, scaled);
                write_pos[row] += 1;
            }
        }

        let mut indptr = Vec::with_capacity(n_items + 1);
        let mut indices = Vec::with_capacity(kept);
        let mut data = Vec::with_capacity(kept);
        let mut edge_relations = Vec::with_capacity(kept);
        indptr.push(0i64);

        let mut merged_row: Vec<MergedEdge> = Vec::new();
        for r in 0..n_items {
            let lo = offsets[r];
            let hi = offsets[r + 1];
            if lo < hi {
                let entries = &mut bucketed[lo..hi];
                entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                merged_row.clear();

                let mut p = 0;
                while p < entries.len() {
                    let col = entries[p].0;
                    let mut total_w = 0.0f64;
                    let mut rel_acc: Vec<(u32, f64)> = Vec::new();
                    while p < entries.len() && entries[p].0 == col {
                        let rid = entries[p].1;
                        let mut rel_w = 0.0f64;
                        while p < entries.len() && entries[p].0 == col && entries[p].1 == rid {
                            rel_w += entries[p].2;
                            p += 1;
                        }
                        if rel_w > 0.0 {
                            total_w += rel_w;
                            rel_acc.push((rid, rel_w));
                        }
                    }
                    if total_w > 0.0 {
                        if !total_w.is_finite() {
                            return Err(Error::NumericalFailure(format!(
                                "aggregated edge weight overflow at ({r}, {col})"
                            )));
                        }
                        merged_row.push((col, total_w, rel_acc));
                    }
                }

                let scale = compute_row_scale(&merged_row, row_norm, r)?;
                for (col, total_w, rel_acc) in merged_row.drain(..) {
                    let val_f32 = (total_w * scale) as f32;
                    if !val_f32.is_finite() {
                        return Err(Error::NumericalFailure(format!(
                            "normalized edge weight overflowed f32 at ({r}, {col})"
                        )));
                    }
                    if val_f32 > 0.0 {
                        let rels = rel_acc
                            .into_iter()
                            .filter_map(|(rid, rw)| {
                                let scaled_rw = (rw * scale) as f32;
                                (scaled_rw > 0.0 && scaled_rw.is_finite()).then_some((rid, scaled_rw))
                            })
                            .collect();
                        indices.push(col);
                        data.push(val_f32);
                        edge_relations.push(rels);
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

    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    #[inline]
    pub fn indptr(&self) -> &[i64] {
        &self.indptr
    }

    #[inline]
    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    #[inline]
    pub fn row_norm(&self) -> RowNorm {
        self.row_norm
    }

    #[inline]
    pub fn edge_relations(&self) -> &[Vec<(u32, f32)>] {
        &self.edge_relations
    }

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

    pub fn validate(&self) -> std::result::Result<(), String> {
        if i32::try_from(self.n_items).is_err() {
            return Err(format!("SparsePrior n_items ({}) exceeds i32::MAX", self.n_items));
        }
        let expected_ptr = self
            .n_items
            .checked_add(1)
            .ok_or_else(|| "SparsePrior n_items + 1 overflow".to_string())?;
        if self.indptr.len() != expected_ptr {
            return Err(format!(
                "SparsePrior indptr len ({}) != n_items + 1 ({expected_ptr})",
                self.indptr.len()
            ));
        }
        let nnz = self.indices.len();
        if self.data.len() != nnz || self.edge_relations.len() != nnz {
            return Err(format!(
                "SparsePrior buffer length mismatch: indices={nnz}, data={}, edge_relations={}",
                self.data.len(),
                self.edge_relations.len()
            ));
        }
        if self.indptr[0] != 0 {
            return Err(format!("SparsePrior indptr[0] must be 0, got {}", self.indptr[0]));
        }
        if let Some(pair) = self.indptr.windows(2).find(|w| w[0] < 0 || w[1] < w[0]) {
            return Err(format!("SparsePrior non-monotonic indptr [{}, {}]", pair[0], pair[1]));
        }
        let last = usize::try_from(self.indptr[self.n_items])
            .map_err(|_| "SparsePrior final indptr overflows usize".to_string())?;
        if last != nnz {
            return Err(format!("SparsePrior final indptr ({last}) != nnz ({nnz})"));
        }
        if let Some(&col) = self.indices.iter().find(|&&c| c < 0 || (c as usize) >= self.n_items) {
            return Err(format!(
                "SparsePrior col {col} out of bounds for n_items={}",
                self.n_items
            ));
        }
        if let Some(&v) = self.data.iter().find(|v| !v.is_finite()) {
            return Err(format!("SparsePrior contains non-finite edge weight {v}"));
        }
        for rels in &self.edge_relations {
            if let Some(&(_, w)) = rels.iter().find(|&&(_, w)| !w.is_finite()) {
                return Err(format!("SparsePrior contains non-finite relation weight {w}"));
            }
        }
        Ok(())
    }

    pub fn relations_for_edge(&self, src: usize, dst: usize) -> &[(u32, f32)] {
        if src >= self.n_items || dst >= self.n_items {
            return &[];
        }
        let Ok(target) = i32::try_from(dst) else {
            return &[];
        };
        let lo = self.indptr[src] as usize;
        let hi = self.indptr[src + 1] as usize;
        match self.indices[lo..hi].binary_search(&target) {
            Ok(pos) => &self.edge_relations[lo + pos],
            Err(_) => &[],
        }
    }
}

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
    let expected_ptr = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if cf_indptr.len() != expected_ptr {
        return Err(Error::InvalidShape(format!(
            "cf_indptr len ({}) != prior.n_items() + 1 ({expected_ptr})",
            cf_indptr.len()
        )));
    }
    let _ = CsrView::new(cf_indptr, cf_indices, cf_data, n_items, n_items)?;

    if n_items == 0 || top_k == Some(0) {
        return Ok((vec![0i64; expected_ptr], Vec::new(), Vec::new()));
    }

    let w_prior = alpha as f64;
    let w_cf = 1.0 - w_prior;

    let combine_row = |row: usize| -> Vec<(i32, f32)> {
        let (cf_lo, cf_hi) = (cf_indptr[row] as usize, cf_indptr[row + 1] as usize);
        let (pr_lo, pr_hi) = (prior.indptr[row] as usize, prior.indptr[row + 1] as usize);
        let keep_unscaled = preserve_empty_prior_rows && pr_lo == pr_hi;

        let mut sums: AHashMap<i32, f64> = AHashMap::with_capacity((cf_hi - cf_lo) + (pr_hi - pr_lo));
        let cf_scale = if keep_unscaled { 1.0 } else { w_cf };
        if cf_scale != 0.0 {
            for (&c, &v) in cf_indices[cf_lo..cf_hi].iter().zip(&cf_data[cf_lo..cf_hi]) {
                *sums.entry(c).or_insert(0.0) += cf_scale * (v as f64);
            }
        }
        if !keep_unscaled && w_prior != 0.0 {
            for (&c, &v) in prior.indices[pr_lo..pr_hi].iter().zip(&prior.data[pr_lo..pr_hi]) {
                *sums.entry(c).or_insert(0.0) += w_prior * (v as f64);
            }
        }

        let mut out: Vec<(i32, f32)> = sums
            .into_iter()
            .filter_map(|(c, v)| {
                let f = v as f32;
                (f.is_finite() && f != 0.0).then_some((c, f))
            })
            .collect();

        if let Some(k) = top_k
            && out.len() > k
        {
            out.select_nth_unstable_by(k - 1, cmp_score_desc);
            out.truncate(k);
        }
        if sort_by_score_desc {
            out.sort_unstable_by(cmp_score_desc);
        } else {
            out.sort_unstable_by_key(|&(c, _)| c);
        }
        out
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_items).into_par_iter().map(combine_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_items).map(combine_row).collect();

    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(expected_ptr);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    indptr.push(0i64);
    for row in rows {
        for (c, v) in row {
            indices.push(c);
            data.push(v);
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
