use std::collections::HashSet;
use std::fmt::Write as _;

use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
#[cfg(feature = "serde")]
use crate::math::serde_helpers::serde_amap_sorted;
use crate::math::simd::{axpy, dist_sq, dot};

const NORM_EPS: f32 = 1e-12;
const LEVEL_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Debug, Clone)]
pub struct RqKMeans {
    pub n_levels: usize,
    pub codebook_size: usize,
    pub max_iter: usize,
    pub projected: bool,
    pub deduplicate: bool,
    pub seed: u64,
}

impl Default for RqKMeans {
    fn default() -> Self {
        Self {
            n_levels: 3,
            codebook_size: 256,
            max_iter: 25,
            projected: true,
            deduplicate: false,
            seed: 42,
        }
    }
}

impl RqKMeans {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn n_levels(mut self, n_levels: usize) -> Self {
        self.n_levels = n_levels;
        self
    }

    pub fn codebook_size(mut self, codebook_size: usize) -> Self {
        self.codebook_size = codebook_size;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn projected(mut self, projected: bool) -> Self {
        self.projected = projected;
        self
    }

    pub fn deduplicate(mut self, deduplicate: bool) -> Self {
        self.deduplicate = deduplicate;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, embeddings: &[f32], n_samples: usize, dim: usize) -> Result<RqKMeansModel> {
        if n_samples == 0 || dim == 0 {
            return Err(Error::InvalidParameter("n_samples and dim must be > 0".into()));
        }
        if self.n_levels == 0 || self.codebook_size == 0 {
            return Err(Error::InvalidParameter("n_levels and codebook_size must be > 0".into()));
        }
        verify_matrix_len(embeddings.len(), n_samples, dim, "embeddings")?;

        let k_active = self.codebook_size.min(n_samples);
        let mut work = embeddings.to_vec();
        let mut global_mean = vec![0.0f32; dim];
        let mut raw_residuals = Vec::new();

        if self.projected {
            for row in work.chunks_exact_mut(dim) {
                unit_normalize(row);
                axpy(1.0, row, &mut global_mean);
            }
            let inv_n = 1.0 / n_samples as f32;
            for m in &mut global_mean {
                *m *= inv_n;
            }
            for row in work.chunks_exact_mut(dim) {
                axpy(-1.0, &global_mean, row);
            }
            raw_residuals = work.clone();
            for row in work.chunks_exact_mut(dim) {
                unit_normalize(row);
            }
        }

        let mut codebooks = Vec::with_capacity(self.n_levels);
        let mut level_scales = Vec::with_capacity(self.n_levels);
        let iters = self.max_iter.max(1);

        for level in 0..self.n_levels {
            let level_seed = self.seed.wrapping_add((level as u64).wrapping_mul(LEVEL_SEED_STEP));
            let mut centers = seed_kmeans_pp(&work, n_samples, dim, k_active, level_seed);
            let mut labels = vec![0usize; n_samples];

            for _ in 0..iters {
                let next = assign_clusters(&work, n_samples, dim, &centers, k_active, self.projected);
                let converged = next == labels;
                labels = next;
                recompute_centers(&work, n_samples, dim, k_active, &labels, &mut centers, self.projected);
                if converged {
                    break;
                }
            }
            labels = assign_clusters(&work, n_samples, dim, &centers, k_active, self.projected);

            if self.projected {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (row_i, &cid) in labels.iter().enumerate() {
                    let c = &centers[cid * dim..(cid + 1) * dim];
                    let cc = dot(c, c);
                    if cc > NORM_EPS {
                        let y = &raw_residuals[row_i * dim..(row_i + 1) * dim];
                        num += dot(y, c) as f64;
                        den += cc as f64;
                    }
                }
                let scale = if den > NORM_EPS as f64 {
                    (num / den).max(0.0) as f32
                } else {
                    0.0
                };
                level_scales.push(scale);
                for (row_i, &cid) in labels.iter().enumerate() {
                    let c = &centers[cid * dim..(cid + 1) * dim];
                    let range = row_i * dim..(row_i + 1) * dim;
                    orthogonal_residual(&mut raw_residuals[range.clone()], c, false);
                    orthogonal_residual(&mut work[range], c, true);
                }
            } else {
                level_scales.push(1.0);
                for (row_i, &cid) in labels.iter().enumerate() {
                    let c = &centers[cid * dim..(cid + 1) * dim];
                    axpy(-1.0, c, &mut work[row_i * dim..(row_i + 1) * dim]);
                }
            }

            let mut padded = vec![0.0f32; self.codebook_size * dim];
            for slot in 0..self.codebook_size {
                let src = (slot % k_active) * dim;
                padded[slot * dim..(slot + 1) * dim].copy_from_slice(&centers[src..src + dim]);
            }
            codebooks.push(padded);
        }

        Ok(RqKMeansModel {
            n_levels: self.n_levels,
            codebook_size: self.codebook_size,
            dim,
            projected: self.projected,
            global_mean,
            level_scales,
            codebooks,
            next_suffix_by_prefix: AHashMap::new(),
            assigned_codes: AHashMap::new(),
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RqKMeansModelSerde"))]
pub struct RqKMeansModel {
    n_levels: usize,
    codebook_size: usize,
    dim: usize,
    projected: bool,
    global_mean: Vec<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    level_scales: Vec<f32>,
    codebooks: Vec<Vec<f32>>,
    #[cfg_attr(feature = "serde", serde(default, with = "serde_amap_sorted"))]
    next_suffix_by_prefix: AHashMap<Vec<i32>, i32>,
    #[cfg_attr(feature = "serde", serde(default, with = "serde_amap_sorted"))]
    assigned_codes: AHashMap<String, Vec<i32>>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct RqKMeansModelSerde {
    n_levels: usize,
    codebook_size: usize,
    dim: usize,
    projected: bool,
    global_mean: Vec<f32>,
    #[serde(default)]
    level_scales: Vec<f32>,
    codebooks: Vec<Vec<f32>>,
    #[serde(default, with = "serde_amap_sorted")]
    next_suffix_by_prefix: AHashMap<Vec<i32>, i32>,
    #[serde(default, with = "serde_amap_sorted")]
    assigned_codes: AHashMap<String, Vec<i32>>,
}

#[cfg(feature = "serde")]
impl TryFrom<RqKMeansModelSerde> for RqKMeansModel {
    type Error = String;

    fn try_from(raw: RqKMeansModelSerde) -> std::result::Result<Self, Self::Error> {
        let model = Self {
            n_levels: raw.n_levels,
            codebook_size: raw.codebook_size,
            dim: raw.dim,
            projected: raw.projected,
            global_mean: raw.global_mean,
            level_scales: raw.level_scales,
            codebooks: raw.codebooks,
            next_suffix_by_prefix: raw.next_suffix_by_prefix,
            assigned_codes: raw.assigned_codes,
        };
        model.validate()?;
        Ok(model)
    }
}

impl RqKMeansModel {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.n_levels == 0 || self.codebook_size == 0 || self.dim == 0 {
            return Err("RqKMeansModel dimensions must be positive".into());
        }
        if self.global_mean.len() != self.dim {
            return Err(format!(
                "global_mean len {} != dim {}",
                self.global_mean.len(),
                self.dim
            ));
        }
        if self.codebooks.len() != self.n_levels {
            return Err(format!(
                "codebooks len {} != n_levels {}",
                self.codebooks.len(),
                self.n_levels
            ));
        }
        let expected_cb = self
            .codebook_size
            .checked_mul(self.dim)
            .ok_or("codebook buffer size overflow")?;
        for (lvl, cb) in self.codebooks.iter().enumerate() {
            if cb.len() != expected_cb {
                return Err(format!("codebooks[{lvl}] len {} != {expected_cb}", cb.len()));
            }
        }
        if !self.level_scales.is_empty() && self.level_scales.len() != self.n_levels {
            return Err(format!(
                "level_scales len {} != n_levels {}",
                self.level_scales.len(),
                self.n_levels
            ));
        }
        let valid_code = |c: i32| c >= 0 && (c as usize) < self.codebook_size;
        for (prefix, &next) in &self.next_suffix_by_prefix {
            if prefix.len() != self.n_levels || !prefix.iter().all(|&c| valid_code(c)) {
                return Err("invalid prefix in next_suffix_by_prefix".into());
            }
            if next < 0 {
                return Err(format!("negative next_suffix {next}"));
            }
        }
        let full_width = self.n_levels.checked_add(1).ok_or("n_levels + 1 overflow")?;
        let mut unique_full: HashSet<&[i32]> = HashSet::with_capacity(self.assigned_codes.len());
        for (key, full) in &self.assigned_codes {
            if key.is_empty() || full.len() != full_width {
                return Err(format!("invalid assigned_codes entry for {key:?}"));
            }
            let (prefix, suffix) = (&full[..self.n_levels], full[self.n_levels]);
            if !prefix.iter().all(|&c| valid_code(c)) || suffix < 0 {
                return Err(format!("out-of-range code in assigned_codes for {key:?}"));
            }
            match self.next_suffix_by_prefix.get(prefix) {
                Some(&next) if suffix < next => {}
                _ => return Err(format!("inconsistent suffix counter for {key:?}")),
            }
            if !unique_full.insert(full.as_slice()) {
                return Err(format!("duplicate assigned code for {key:?}"));
            }
        }
        Ok(())
    }

    pub fn encode(&self, embeddings: &[f32], n_samples: usize) -> Result<Vec<i32>> {
        verify_matrix_len(embeddings.len(), n_samples, self.dim, "embeddings")?;
        if n_samples == 0 {
            return Ok(Vec::new());
        }

        let mut work = embeddings.to_vec();
        if self.projected {
            for row in work.chunks_exact_mut(self.dim) {
                unit_normalize(row);
                axpy(-1.0, &self.global_mean, row);
                unit_normalize(row);
            }
        }

        let mut codes = vec![0i32; n_samples * self.n_levels];
        for (level, cb) in self.codebooks.iter().enumerate() {
            let labels = assign_clusters(&work, n_samples, self.dim, cb, self.codebook_size, self.projected);
            for (i, &cid) in labels.iter().enumerate() {
                codes[i * self.n_levels + level] = cid as i32;
                let c = &cb[cid * self.dim..(cid + 1) * self.dim];
                let r = &mut work[i * self.dim..(i + 1) * self.dim];
                if self.projected {
                    orthogonal_residual(r, c, true);
                } else {
                    axpy(-1.0, c, r);
                }
            }
        }
        Ok(codes)
    }

    pub fn encode_unique(&self, embeddings: &[f32], n_samples: usize) -> Result<Vec<i32>> {
        let base = self.encode(embeddings, n_samples)?;
        let stride = self.n_levels + 1;
        let mut out = vec![0i32; n_samples * stride];
        let mut seen: AHashMap<&[i32], i32> = AHashMap::with_capacity(n_samples);
        for i in 0..n_samples {
            let prefix = &base[i * self.n_levels..(i + 1) * self.n_levels];
            let counter = seen.entry(prefix).or_insert(0);
            let dst = &mut out[i * stride..(i + 1) * stride];
            dst[..self.n_levels].copy_from_slice(prefix);
            dst[self.n_levels] = *counter;
            *counter += 1;
        }
        Ok(out)
    }

    pub fn assign_unique_codes(&mut self, item_keys: &[String], embeddings: &[f32]) -> Result<Vec<i32>> {
        verify_matrix_len(embeddings.len(), item_keys.len(), self.dim, "embeddings")?;
        if item_keys.is_empty() {
            return Ok(Vec::new());
        }
        let stride = self
            .n_levels
            .checked_add(1)
            .ok_or_else(|| Error::CapacityExceeded("n_levels overflow".into()))?;
        let out_len = item_keys
            .len()
            .checked_mul(stride)
            .ok_or_else(|| Error::CapacityExceeded("output buffer overflow".into()))?;

        if let Some(bad) = item_keys.iter().position(String::is_empty) {
            return Err(Error::InvalidParameter(format!("item_keys[{bad}] must be non-empty")));
        }
        if let Some((idx, &val)) = embeddings.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::NumericalFailure(format!(
                "embeddings[{idx}] is not finite: {val}"
            )));
        }

        let mut new_indices = Vec::new();
        let mut batch_seen: AHashSet<&str> = AHashSet::new();
        let mut new_vecs = Vec::new();
        for (i, key) in item_keys.iter().enumerate() {
            if !self.assigned_codes.contains_key(key) && batch_seen.insert(key.as_str()) {
                new_indices.push(i);
                new_vecs.extend_from_slice(&embeddings[i * self.dim..(i + 1) * self.dim]);
            }
        }

        let mut staged_counters: AHashMap<Vec<i32>, i32> = AHashMap::new();
        let mut staged_codes: AHashMap<String, Vec<i32>> = AHashMap::with_capacity(new_indices.len());
        if !new_indices.is_empty() {
            let encoded = self.encode(&new_vecs, new_indices.len())?;
            for (pos, &row_idx) in new_indices.iter().enumerate() {
                let prefix = &encoded[pos * self.n_levels..(pos + 1) * self.n_levels];
                let suffix = staged_counters
                    .get(prefix)
                    .or_else(|| self.next_suffix_by_prefix.get(prefix))
                    .copied()
                    .unwrap_or(0);
                let next_val = suffix
                    .checked_add(1)
                    .ok_or_else(|| Error::CapacityExceeded("suffix counter overflow".into()))?;
                let mut full = Vec::with_capacity(stride);
                full.extend_from_slice(prefix);
                full.push(suffix);
                staged_counters.insert(prefix.to_vec(), next_val);
                staged_codes.insert(item_keys[row_idx].clone(), full);
            }
        }

        let mut out = vec![0i32; out_len];
        for (i, key) in item_keys.iter().enumerate() {
            let full = self
                .assigned_codes
                .get(key)
                .or_else(|| staged_codes.get(key))
                .ok_or_else(|| Error::InvalidModel(format!("missing code for key {key:?}")))?;
            out[i * stride..(i + 1) * stride].copy_from_slice(full);
        }

        self.next_suffix_by_prefix.extend(staged_counters);
        self.assigned_codes.extend(staged_codes);
        Ok(out)
    }

    pub fn assigned_count(&self) -> usize {
        self.assigned_codes.len()
    }

    pub fn get_assigned_code(&self, item_key: &str) -> Option<&[i32]> {
        self.assigned_codes.get(item_key).map(Vec::as_slice)
    }

    pub fn decode(&self, codes: &[i32], n_samples: usize) -> Result<Vec<f32>> {
        let stride = if n_samples.checked_mul(self.n_levels) == Some(codes.len()) {
            self.n_levels
        } else if self.n_levels.checked_add(1).and_then(|s| n_samples.checked_mul(s)) == Some(codes.len()) {
            self.n_levels + 1
        } else {
            return Err(Error::InvalidShape(format!(
                "codes length {} does not match stride {} or {}",
                codes.len(),
                self.n_levels,
                self.n_levels + 1
            )));
        };

        let mut out = vec![0.0f32; n_samples * self.dim];
        for i in 0..n_samples {
            let dst = &mut out[i * self.dim..(i + 1) * self.dim];
            if self.projected {
                dst.copy_from_slice(&self.global_mean);
            }
            for level in 0..self.n_levels {
                let raw = codes[i * stride + level];
                if raw < 0 || raw as usize >= self.codebook_size {
                    return Err(Error::InvalidIndex(format!(
                        "code {raw} out of bounds [0, {}) at row {i}, level {level}",
                        self.codebook_size
                    )));
                }
                let cid = raw as usize;
                let scale = self.level_scales.get(level).copied().unwrap_or(1.0);
                let c = &self.codebooks[level][cid * self.dim..(cid + 1) * self.dim];
                axpy(scale, c, dst);
            }
        }
        Ok(out)
    }

    pub fn reconstruction_error(&self, embeddings: &[f32], n_samples: usize) -> Result<f32> {
        let codes = self.encode(embeddings, n_samples)?;
        if n_samples == 0 {
            return Ok(0.0);
        }
        let recon = self.decode(&codes, n_samples)?;
        let mut sse = 0.0f64;
        let mut buf = vec![0.0f32; self.dim];
        for i in 0..n_samples {
            let range = i * self.dim..(i + 1) * self.dim;
            let orig = if self.projected {
                buf.copy_from_slice(&embeddings[range.clone()]);
                unit_normalize(&mut buf);
                &buf[..]
            } else {
                &embeddings[range.clone()]
            };
            for (&a, &b) in orig.iter().zip(&recon[range]) {
                let diff = (a - b) as f64;
                sse += diff * diff;
            }
        }
        Ok((sse / (n_samples * self.dim) as f64) as f32)
    }

    pub fn codebooks(&self) -> &[Vec<f32>] {
        &self.codebooks
    }

    pub fn n_levels(&self) -> usize {
        self.n_levels
    }

    pub fn codebook_size(&self) -> usize {
        self.codebook_size
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn projected(&self) -> bool {
        self.projected
    }
}

pub fn to_prefix_tokens(
    codes: &[i32],
    n_samples: usize,
    stride: usize,
    n_levels: usize,
    prefix: &str,
    include_suffix: bool,
) -> Result<Vec<Vec<String>>> {
    if n_levels == 0 || stride < n_levels || (include_suffix && stride <= n_levels) {
        return Err(Error::InvalidParameter(format!(
            "invalid to_prefix_tokens parameters: stride={stride}, n_levels={n_levels}, include_suffix={include_suffix}"
        )));
    }
    verify_matrix_len(codes.len(), n_samples, stride, "codes")?;

    let per_row = n_levels + usize::from(include_suffix);
    let mut result = Vec::with_capacity(n_samples);
    let mut suffix_path = String::new();
    for row in codes.chunks_exact(stride) {
        let mut row_tokens = Vec::with_capacity(per_row);
        suffix_path.clear();
        for (lvl, &code) in row[..n_levels].iter().enumerate() {
            let _ = write!(suffix_path, "_{code}");
            row_tokens.push(format!("{prefix}_{lvl}{suffix_path}"));
        }
        if include_suffix {
            row_tokens.push(format!("{prefix}_s{suffix_path}_{}", row[n_levels]));
        }
        result.push(row_tokens);
    }
    Ok(result)
}

fn verify_matrix_len(actual: usize, rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::InvalidShape(format!("{label} dimensions overflow usize")))?;
    if actual != expected {
        return Err(Error::InvalidShape(format!(
            "{label} length {actual} != expected {expected}"
        )));
    }
    Ok(())
}

#[inline]
fn unit_normalize(v: &mut [f32]) {
    let n = dot(v, v).sqrt();
    if n > NORM_EPS {
        let inv = 1.0 / n;
        for slot in v.iter_mut() {
            *slot *= inv;
        }
    }
}

#[inline]
fn orthogonal_residual(r: &mut [f32], c: &[f32], renorm: bool) {
    let cc = dot(c, c);
    if cc <= NORM_EPS {
        return;
    }
    axpy(-(dot(r, c) / cc), c, r);
    if renorm {
        unit_normalize(r);
    }
}

#[inline]
fn best_center(x: &[f32], centers: &[f32], norms: &[f32], dim: usize, projected: bool) -> usize {
    let mut best = 0usize;
    let mut best_val = f32::INFINITY;
    for (cid, &cnorm) in norms.iter().enumerate() {
        let c = &centers[cid * dim..(cid + 1) * dim];
        let val = if projected {
            cnorm - 2.0 * dot(x, c)
        } else {
            dist_sq(x, c)
        };
        if val < best_val {
            best_val = val;
            best = cid;
        }
    }
    best
}

fn assign_clusters(data: &[f32], n: usize, dim: usize, centers: &[f32], k: usize, projected: bool) -> Vec<usize> {
    let norms: Vec<f32> = (0..k)
        .map(|cid| {
            let c = &centers[cid * dim..(cid + 1) * dim];
            if projected { dot(c, c) } else { 0.0 }
        })
        .collect();

    #[cfg(feature = "parallel")]
    {
        (0..n)
            .into_par_iter()
            .map(|i| best_center(&data[i * dim..(i + 1) * dim], centers, &norms, dim, projected))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n)
            .map(|i| best_center(&data[i * dim..(i + 1) * dim], centers, &norms, dim, projected))
            .collect()
    }
}

fn seed_kmeans_pp(data: &[f32], n: usize, dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let mut centers = vec![0.0f32; k * dim];
    let first = rng.next_usize(n);
    centers[..dim].copy_from_slice(&data[first * dim..(first + 1) * dim]);

    let mut nearest_d2: Vec<f32> = (0..n)
        .map(|i| dist_sq(&data[i * dim..(i + 1) * dim], &centers[..dim]))
        .collect();

    for cid in 1..k {
        let total: f64 = nearest_d2.iter().map(|&d| d as f64).sum();
        let pick = if total <= NORM_EPS as f64 || !total.is_finite() {
            cid % n
        } else {
            let target = rng.next_f64() * total;
            let mut running = 0.0f64;
            nearest_d2
                .iter()
                .position(|&d| {
                    running += d as f64;
                    running >= target
                })
                .unwrap_or(n - 1)
        };
        let chosen = &data[pick * dim..(pick + 1) * dim];
        centers[cid * dim..(cid + 1) * dim].copy_from_slice(chosen);
        for (i, d_slot) in nearest_d2.iter_mut().enumerate() {
            let d = dist_sq(&data[i * dim..(i + 1) * dim], chosen);
            if d < *d_slot {
                *d_slot = d;
            }
        }
    }
    centers
}

fn recompute_centers(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    labels: &[usize],
    centers: &mut [f32],
    normalize: bool,
) {
    let mut accum = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];
    for (i, &cid) in labels.iter().enumerate() {
        counts[cid] += 1;
        axpy(
            1.0,
            &data[i * dim..(i + 1) * dim],
            &mut accum[cid * dim..(cid + 1) * dim],
        );
    }

    let mut vacant = Vec::new();
    for (cid, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            vacant.push(cid);
            continue;
        }
        let inv = 1.0 / cnt as f32;
        let dst = &mut centers[cid * dim..(cid + 1) * dim];
        for (d, &s) in dst.iter_mut().zip(&accum[cid * dim..(cid + 1) * dim]) {
            *d = s * inv;
        }
        if normalize {
            unit_normalize(dst);
        }
    }

    if vacant.is_empty() {
        return;
    }

    let mut ranked: Vec<(f32, usize)> = (0..n)
        .map(|i| {
            let cid = labels[i];
            let err = dist_sq(&data[i * dim..(i + 1) * dim], &centers[cid * dim..(cid + 1) * dim]);
            (err, i)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (slot, cid) in vacant.into_iter().enumerate() {
        let src_row = ranked[slot % n].1;
        let dst = &mut centers[cid * dim..(cid + 1) * dim];
        dst.copy_from_slice(&data[src_row * dim..(src_row + 1) * dim]);
        if normalize {
            unit_normalize(dst);
        }
    }
}

#[cfg(test)]
#[path = "rq_kmeans_tests.rs"]
mod tests;
