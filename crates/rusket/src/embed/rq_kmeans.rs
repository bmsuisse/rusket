//! RQ-KMeans and PRQ-KMeans (Projected Residual Quantization K-Means) Semantic ID Tokenizer.
//!
//! Compatible with TIGER / OneRec hierarchical Semantic IDs (Snap Research GRID 2025,
//! SIGIR 2026, PRQ-KMeans Aug 2026). When `projected` is enabled, inputs are L2-normalized,
//! the global mean is removed, and each level updates residuals via orthogonal projection
//! `r' = norm(r - (<r, c> / <c, c>) * c)` instead of plain subtraction `r - c`.

use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
#[cfg(feature = "serde")]
use crate::math::serde_helpers::serde_amap_sorted;
use crate::math::simd::dot;

const EPS: f32 = 1e-12;

/// Configuration and builder for RQ-KMeans / PRQ-KMeans quantization.
#[derive(Debug, Clone)]
pub struct RqKMeans {
    /// Number of hierarchical quantization levels (Semantic ID length).
    pub n_levels: usize,
    /// Number of centroids per level codebook.
    pub codebook_size: usize,
    /// Maximum Lloyd iterations per quantization level.
    pub max_iter: usize,
    /// Use PRQ-KMeans orthogonal projection residuals (default `true`).
    pub projected: bool,
    /// Whether collision-disambiguation suffix encoding is preferred.
    pub deduplicate: bool,
    /// Deterministic PRNG seed for k-means++ initialization.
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
    /// Create a new [`RqKMeans`] builder with default parameters.
    pub fn new() -> Self {
        Self::default()
    }
    /// Set the number of hierarchical quantization levels.
    pub fn n_levels(mut self, n_levels: usize) -> Self {
        self.n_levels = n_levels;
        self
    }
    /// Set the number of centroids per level codebook.
    pub fn codebook_size(mut self, codebook_size: usize) -> Self {
        self.codebook_size = codebook_size;
        self
    }
    /// Set the maximum number of Lloyd iterations per level.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    /// Enable or disable PRQ-KMeans orthogonal projection residuals.
    pub fn projected(mut self, projected: bool) -> Self {
        self.projected = projected;
        self
    }
    /// Enable or disable deduplication preference for unique ID encoding.
    pub fn deduplicate(mut self, deduplicate: bool) -> Self {
        self.deduplicate = deduplicate;
        self
    }
    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit an [`RqKMeansModel`] on row-major `embeddings` of shape `(n_samples, dim)`.
    pub fn fit(&self, embeddings: &[f32], n_samples: usize, dim: usize) -> Result<RqKMeansModel> {
        if n_samples == 0 || dim == 0 {
            return Err(Error::InvalidParameter("n_samples and dim must both be > 0".into()));
        }
        if self.n_levels == 0 || self.codebook_size == 0 {
            return Err(Error::InvalidParameter(
                "n_levels and codebook_size must both be > 0".into(),
            ));
        }
        check_len(embeddings.len(), n_samples, dim, "embeddings")?;

        let eff_k = self.codebook_size.min(n_samples);
        let mut global_mean = vec![0.0f32; dim];
        let mut residuals = embeddings.to_vec();
        let mut unnorm_residuals = Vec::new();

        if self.projected {
            for row in residuals.chunks_exact_mut(dim) {
                normalize_in_place(row);
            }
            for row in residuals.chunks_exact(dim) {
                for (m, &v) in global_mean.iter_mut().zip(row) {
                    *m += v;
                }
            }
            let inv_n = 1.0 / n_samples as f32;
            for m in &mut global_mean {
                *m *= inv_n;
            }
            for row in residuals.chunks_exact_mut(dim) {
                for (v, &m) in row.iter_mut().zip(&global_mean) {
                    *v -= m;
                }
            }
            unnorm_residuals = residuals.clone();
            for row in residuals.chunks_exact_mut(dim) {
                normalize_in_place(row);
            }
        }

        let mut codebooks = Vec::with_capacity(self.n_levels);
        let mut level_scales = Vec::with_capacity(self.n_levels);

        for level in 0..self.n_levels {
            let level_seed = self
                .seed
                .wrapping_add((level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut centroids = kmeans_plus_plus_init(&residuals, n_samples, dim, eff_k, level_seed);
            let mut assignments = vec![0usize; n_samples];

            for _ in 0..self.max_iter.max(1) {
                let c_norms = compute_row_norms_sq(&centroids, eff_k, dim);
                let next = assign_all(&residuals, n_samples, dim, &centroids, &c_norms, !self.projected);
                let changed = next != assignments;
                assignments = next;
                update_centroids(
                    &residuals,
                    n_samples,
                    dim,
                    eff_k,
                    &assignments,
                    &mut centroids,
                    self.projected,
                );
                if !changed {
                    break;
                }
            }

            let c_norms = compute_row_norms_sq(&centroids, eff_k, dim);
            assignments = assign_all(&residuals, n_samples, dim, &centroids, &c_norms, !self.projected);

            if self.projected {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (i, &c_idx) in assignments.iter().enumerate() {
                    let y = &unnorm_residuals[i * dim..(i + 1) * dim];
                    let c = &centroids[c_idx * dim..(c_idx + 1) * dim];
                    let cc = dot(c, c);
                    if cc > EPS {
                        num += dot(y, c) as f64;
                        den += cc as f64;
                    }
                }
                level_scales.push(if den > EPS as f64 {
                    (num / den).max(0.0) as f32
                } else {
                    0.0
                });
                for (i, &c_idx) in assignments.iter().enumerate() {
                    let c = &centroids[c_idx * dim..(c_idx + 1) * dim];
                    subtract_projection(&mut unnorm_residuals[i * dim..(i + 1) * dim], c, false);
                    subtract_projection(&mut residuals[i * dim..(i + 1) * dim], c, true);
                }
            } else {
                level_scales.push(1.0);
                for (i, &c_idx) in assignments.iter().enumerate() {
                    let c = &centroids[c_idx * dim..(c_idx + 1) * dim];
                    for (rv, &cv) in residuals[i * dim..(i + 1) * dim].iter_mut().zip(c) {
                        *rv -= cv;
                    }
                }
            }

            let mut full_cb = vec![0.0f32; self.codebook_size * dim];
            for c_idx in 0..self.codebook_size {
                let src = (c_idx % eff_k) * dim;
                let dst = c_idx * dim;
                full_cb[dst..dst + dim].copy_from_slice(&centroids[src..src + dim]);
            }
            codebooks.push(full_cb);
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

/// Fitted RQ-KMeans / PRQ-KMeans model for encoding and decoding Semantic IDs.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RqKMeansModelRaw"))]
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
struct RqKMeansModelRaw {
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
impl TryFrom<RqKMeansModelRaw> for RqKMeansModel {
    type Error = String;

    fn try_from(raw: RqKMeansModelRaw) -> std::result::Result<Self, Self::Error> {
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
    /// Validate deserialized dimensions and codebook buffers.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.n_levels == 0 || self.codebook_size == 0 || self.dim == 0 {
            return Err("RqKMeansModel n_levels, codebook_size, and dim must be > 0".into());
        }
        if self.global_mean.len() != self.dim {
            return Err(format!(
                "RqKMeansModel global_mean len {} != dim ({})",
                self.global_mean.len(),
                self.dim
            ));
        }
        if self.codebooks.len() != self.n_levels {
            return Err(format!(
                "RqKMeansModel codebooks len {} != n_levels ({})",
                self.codebooks.len(),
                self.n_levels
            ));
        }
        let cb_len = self
            .codebook_size
            .checked_mul(self.dim)
            .ok_or("RqKMeansModel codebook size overflow")?;
        for (l, cb) in self.codebooks.iter().enumerate() {
            if cb.len() != cb_len {
                return Err(format!(
                    "RqKMeansModel codebooks[{l}] len {} != expected {cb_len}",
                    cb.len()
                ));
            }
        }
        if !self.level_scales.is_empty() && self.level_scales.len() != self.n_levels {
            return Err(format!(
                "RqKMeansModel level_scales len {} != n_levels ({})",
                self.level_scales.len(),
                self.n_levels
            ));
        }
        let check_prefix = |p: &[i32], ctx: &str| -> std::result::Result<(), String> {
            p.iter().try_for_each(|&c| {
                (c >= 0 && (c as usize) < self.codebook_size)
                    .then_some(())
                    .ok_or_else(|| format!("RqKMeansModel {ctx} code {c} out of bounds [0, {})", self.codebook_size))
            })
        };
        for (prefix, &next) in &self.next_suffix_by_prefix {
            if prefix.len() != self.n_levels {
                return Err(format!(
                    "RqKMeansModel prefix len {} != {}",
                    prefix.len(),
                    self.n_levels
                ));
            }
            check_prefix(prefix, "next_suffix_by_prefix")?;
            if next < 0 {
                return Err(format!("RqKMeansModel next_suffix {next} must be >= 0"));
            }
        }
        let full_len = self
            .n_levels
            .checked_add(1)
            .ok_or("RqKMeansModel n_levels + 1 overflow")?;
        let mut seen_full: std::collections::HashSet<&[i32]> =
            std::collections::HashSet::with_capacity(self.assigned_codes.len());
        for (key, code) in &self.assigned_codes {
            if key.is_empty() || code.len() != full_len {
                return Err(format!("RqKMeansModel invalid assigned_codes entry for {key:?}"));
            }
            let (prefix, suffix) = (&code[..self.n_levels], code[self.n_levels]);
            check_prefix(prefix, "assigned_codes")?;
            if suffix < 0 {
                return Err(format!("RqKMeansModel assigned_codes[{key:?}] suffix {suffix} < 0"));
            }
            match self.next_suffix_by_prefix.get(prefix) {
                Some(&next) if next > suffix => {}
                Some(&next) => {
                    return Err(format!(
                        "RqKMeansModel suffix {suffix} >= next_suffix {next} for {key:?}"
                    ));
                }
                None => return Err(format!("RqKMeansModel missing next_suffix_by_prefix for {key:?}")),
            }
            if !seen_full.insert(code.as_slice()) {
                return Err(format!("RqKMeansModel duplicate assigned code for {key:?}"));
            }
        }
        Ok(())
    }
    /// Encode row-major `embeddings` `(n_samples, dim)` into codes `(n_samples, n_levels)`.
    pub fn encode(&self, embeddings: &[f32], n_samples: usize) -> Result<Vec<i32>> {
        check_len(embeddings.len(), n_samples, self.dim, "embeddings")?;
        if n_samples == 0 {
            return Ok(Vec::new());
        }

        let mut residuals = embeddings.to_vec();
        if self.projected {
            for row in residuals.chunks_exact_mut(self.dim) {
                normalize_in_place(row);
                for (v, &m) in row.iter_mut().zip(&self.global_mean) {
                    *v -= m;
                }
                normalize_in_place(row);
            }
        }

        let mut codes = vec![0i32; n_samples * self.n_levels];
        for level in 0..self.n_levels {
            let cb = &self.codebooks[level];
            let cb_norms = compute_row_norms_sq(cb, self.codebook_size, self.dim);
            let assigns = assign_all(&residuals, n_samples, self.dim, cb, &cb_norms, !self.projected);
            for (i, &c_idx) in assigns.iter().enumerate() {
                codes[i * self.n_levels + level] = c_idx as i32;
                let c = &cb[c_idx * self.dim..(c_idx + 1) * self.dim];
                let r = &mut residuals[i * self.dim..(i + 1) * self.dim];
                if self.projected {
                    subtract_projection(r, c, true);
                } else {
                    for (rv, &cv) in r.iter_mut().zip(c) {
                        *rv -= cv;
                    }
                }
            }
        }
        Ok(codes)
    }

    /// Encode `embeddings` into strictly unique tuples `(n_samples, n_levels + 1)` by
    /// appending a per-prefix collision counter `0, 1, 2, ...`.
    pub fn encode_unique(&self, embeddings: &[f32], n_samples: usize) -> Result<Vec<i32>> {
        let base = self.encode(embeddings, n_samples)?;
        let stride = self.n_levels + 1;
        let mut out = vec![0i32; n_samples * stride];
        let mut counts: AHashMap<Vec<i32>, i32> = AHashMap::with_capacity(n_samples);
        for i in 0..n_samples {
            let prefix = &base[i * self.n_levels..(i + 1) * self.n_levels];
            let entry = counts.entry(prefix.to_vec()).or_insert(0);
            let suffix = *entry;
            *entry += 1;
            let dst = &mut out[i * stride..(i + 1) * stride];
            dst[..self.n_levels].copy_from_slice(prefix);
            dst[self.n_levels] = suffix;
        }
        Ok(out)
    }

    /// Assign persistent, strictly unique Semantic IDs `(item_keys.len(), n_levels + 1)`.
    ///
    /// Known keys keep their previously assigned full codes even if their embeddings change,
    /// duplicate keys within a batch reuse the code assigned to their first occurrence, and
    /// suffix counters only increment. Updates are staged and committed atomically.
    pub fn assign_unique_codes(&mut self, item_keys: &[String], embeddings: &[f32]) -> Result<Vec<i32>> {
        check_len(embeddings.len(), item_keys.len(), self.dim, "embeddings")?;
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
            .ok_or_else(|| Error::CapacityExceeded("output overflow".into()))?;
        if let Some(i) = item_keys.iter().position(String::is_empty) {
            return Err(Error::InvalidParameter(format!("item_keys[{i}] must be non-empty")));
        }
        if let Some((i, &v)) = embeddings.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::NumericalFailure(format!(
                "embeddings[{i}] must be finite, got {v}"
            )));
        }
        let (mut unseen_pos, mut unseen_seen, mut unseen_embs) = (Vec::new(), ahash::AHashSet::new(), Vec::new());
        for (i, key) in item_keys.iter().enumerate() {
            if !self.assigned_codes.contains_key(key) && unseen_seen.insert(key.as_str()) {
                unseen_pos.push(i);
                unseen_embs.extend_from_slice(&embeddings[i * self.dim..(i + 1) * self.dim]);
            }
        }
        let (mut staged_next, mut staged_codes) = (AHashMap::new(), AHashMap::with_capacity(unseen_pos.len()));
        if !unseen_pos.is_empty() {
            let encoded = self.encode(&unseen_embs, unseen_pos.len())?;
            for (u_idx, &row_idx) in unseen_pos.iter().enumerate() {
                let prefix = &encoded[u_idx * self.n_levels..(u_idx + 1) * self.n_levels];
                let next = staged_next
                    .get(prefix)
                    .or_else(|| self.next_suffix_by_prefix.get(prefix))
                    .copied()
                    .unwrap_or(0);
                let updated = next
                    .checked_add(1)
                    .ok_or_else(|| Error::CapacityExceeded(format!("suffix counter overflow for prefix {prefix:?}")))?;
                let mut full_code = Vec::with_capacity(stride);
                full_code.extend_from_slice(prefix);
                full_code.push(next);
                staged_next.insert(prefix.to_vec(), updated);
                staged_codes.insert(item_keys[row_idx].clone(), full_code);
            }
        }
        let mut out = vec![0i32; out_len];
        for (i, key) in item_keys.iter().enumerate() {
            let code = self
                .assigned_codes
                .get(key)
                .or_else(|| staged_codes.get(key))
                .ok_or_else(|| Error::InvalidModel(format!("missing assigned code for key {key:?}")))?;
            out[i * stride..(i + 1) * stride].copy_from_slice(code);
        }
        self.next_suffix_by_prefix.extend(staged_next);
        self.assigned_codes.extend(staged_codes);
        Ok(out)
    }

    /// Return the number of item keys stored in the persistent collision registry.
    pub fn assigned_count(&self) -> usize {
        self.assigned_codes.len()
    }

    /// Return the persistently assigned full Semantic ID code (including suffix) for `item_key`.
    pub fn get_assigned_code(&self, item_key: &str) -> Option<&[i32]> {
        self.assigned_codes.get(item_key).map(Vec::as_slice)
    }

    /// Decode row-major Semantic ID `codes` of shape `(n_samples, n_levels)` or
    /// `(n_samples, n_levels + 1)` (ignoring the trailing suffix) to `(n_samples, dim)`.
    pub fn decode(&self, codes: &[i32], n_samples: usize) -> Result<Vec<f32>> {
        let stride = if n_samples.checked_mul(self.n_levels) == Some(codes.len()) {
            self.n_levels
        } else if self.n_levels.checked_add(1).and_then(|s| n_samples.checked_mul(s)) == Some(codes.len()) {
            self.n_levels + 1
        } else {
            return Err(Error::InvalidShape(format!(
                "expected codes for stride {} or {}, got {}",
                self.n_levels,
                self.n_levels + 1,
                codes.len()
            )));
        };
        let mut out = vec![0.0f32; n_samples * self.dim];
        for i in 0..n_samples {
            let row = &mut out[i * self.dim..(i + 1) * self.dim];
            if self.projected {
                row.copy_from_slice(&self.global_mean);
            }
            for level in 0..self.n_levels {
                let raw = codes[i * stride + level];
                if raw < 0 || raw as usize >= self.codebook_size {
                    return Err(Error::InvalidIndex(format!(
                        "code {raw} at sample {i} level {level} out of bounds [0, {})",
                        self.codebook_size
                    )));
                }
                let c_idx = raw as usize;
                let c = &self.codebooks[level][c_idx * self.dim..(c_idx + 1) * self.dim];
                let scale = self.level_scales.get(level).copied().unwrap_or(1.0);
                for (rv, &cv) in row.iter_mut().zip(c) {
                    *rv += scale * cv;
                }
            }
        }
        Ok(out)
    }

    /// Compute mean squared reconstruction error over `embeddings` `(n_samples, dim)`.
    ///
    /// When `projected` is enabled, errors are measured against L2-normalized inputs.
    pub fn reconstruction_error(&self, embeddings: &[f32], n_samples: usize) -> Result<f32> {
        let codes = self.encode(embeddings, n_samples)?;
        if n_samples == 0 {
            return Ok(0.0);
        }
        let decoded = self.decode(&codes, n_samples)?;
        let mut total = 0.0f64;
        let mut target = vec![0.0f32; self.dim];
        for i in 0..n_samples {
            target.copy_from_slice(&embeddings[i * self.dim..(i + 1) * self.dim]);
            if self.projected {
                normalize_in_place(&mut target);
            }
            for (&t, &r) in target.iter().zip(&decoded[i * self.dim..(i + 1) * self.dim]) {
                let d = (t - r) as f64;
                total += d * d;
            }
        }
        Ok((total / (n_samples * self.dim) as f64) as f32)
    }

    /// Return the learned codebooks, one flat `(codebook_size * dim)` slice per level.
    pub fn codebooks(&self) -> &[Vec<f32>] {
        &self.codebooks
    }
    /// Return the number of quantization levels.
    pub fn n_levels(&self) -> usize {
        self.n_levels
    }
    /// Return the number of centroids per level codebook.
    pub fn codebook_size(&self) -> usize {
        self.codebook_size
    }
    /// Return the embedding dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Return whether PRQ-KMeans orthogonal projection mode is enabled.
    pub fn projected(&self) -> bool {
        self.projected
    }
}

/// Convert row-major Semantic ID `codes` `(n_samples, stride)` into cumulative prefix tokens.
///
/// Each sample emits `["{prefix}_0_{c0}", "{prefix}_1_{c0}_{c1}", ...]` for all `n_levels`,
/// and when `include_suffix` is `true`, appends `"{prefix}_s_{c0}_..._{c_{L-1}}_{suffix}"`.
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
            "invalid to_prefix_tokens args: stride={stride}, n_levels={n_levels}, include_suffix={include_suffix}"
        )));
    }
    check_len(codes.len(), n_samples, stride, "codes")?;
    use std::fmt::Write as _;
    let mut out = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let row = &codes[i * stride..(i + 1) * stride];
        let (mut tokens, mut path) = (
            Vec::with_capacity(n_levels + usize::from(include_suffix)),
            String::new(),
        );
        for (level, &code) in row[..n_levels].iter().enumerate() {
            let _ = write!(path, "_{code}");
            tokens.push(format!("{prefix}_{level}{path}"));
        }
        if include_suffix {
            tokens.push(format!("{prefix}_s{path}_{}", row[n_levels]));
        }
        out.push(tokens);
    }
    Ok(out)
}

fn check_len(actual: usize, rows: usize, cols: usize, name: &str) -> Result<()> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::InvalidShape(format!("{name} shape overflows usize")))?;
    if actual != expected {
        return Err(Error::InvalidShape(format!(
            "expected {name} length {expected}, got {actual}"
        )));
    }
    Ok(())
}

#[inline]
fn normalize_in_place(vec: &mut [f32]) {
    let norm = dot(vec, vec).sqrt();
    if norm > EPS {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
fn subtract_projection(r: &mut [f32], c: &[f32], renormalize: bool) {
    let cc = dot(c, c);
    if cc > EPS {
        let alpha = dot(r, c) / cc;
        for (rv, &cv) in r.iter_mut().zip(c) {
            *rv -= alpha * cv;
        }
        if renormalize {
            normalize_in_place(r);
        }
    }
}

fn compute_row_norms_sq(mat: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row = &mat[r * dim..(r + 1) * dim];
            dot(row, row)
        })
        .collect()
}

#[inline]
fn nearest_centroid(x: &[f32], centroids: &[f32], centroid_norms: &[f32], dim: usize, exact: bool) -> usize {
    let (mut best_idx, mut best_score) = (0usize, f32::INFINITY);
    for (c_idx, &c_norm) in centroid_norms.iter().enumerate() {
        let c = &centroids[c_idx * dim..(c_idx + 1) * dim];
        let score = if exact {
            sq_euclidean(x, c)
        } else {
            c_norm - 2.0 * dot(x, c)
        };
        if score < best_score {
            best_score = score;
            best_idx = c_idx;
        }
    }
    best_idx
}

fn assign_all(data: &[f32], n: usize, dim: usize, centroids: &[f32], c_norms: &[f32], exact: bool) -> Vec<usize> {
    #[cfg(feature = "parallel")]
    {
        (0..n)
            .into_par_iter()
            .map(|i| nearest_centroid(&data[i * dim..(i + 1) * dim], centroids, c_norms, dim, exact))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n)
            .map(|i| nearest_centroid(&data[i * dim..(i + 1) * dim], centroids, c_norms, dim, exact))
            .collect()
    }
}

fn sq_euclidean(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

fn kmeans_plus_plus_init(data: &[f32], n: usize, dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let mut centroids = vec![0.0f32; k * dim];
    let first = rng.next_usize(n);
    centroids[..dim].copy_from_slice(&data[first * dim..(first + 1) * dim]);

    let mut min_dists: Vec<f32> = (0..n)
        .map(|i| sq_euclidean(&data[i * dim..(i + 1) * dim], &centroids[..dim]))
        .collect();

    for c_idx in 1..k {
        let total: f64 = min_dists.iter().map(|&d| d as f64).sum();
        let chosen = if total <= EPS as f64 || !total.is_finite() {
            c_idx % n
        } else {
            let threshold = rng.next_f64() * total;
            let mut acc = 0.0f64;
            min_dists
                .iter()
                .position(|&d| {
                    acc += d as f64;
                    acc >= threshold
                })
                .unwrap_or(n - 1)
        };
        let c_slice = &data[chosen * dim..(chosen + 1) * dim];
        centroids[c_idx * dim..(c_idx + 1) * dim].copy_from_slice(c_slice);
        for (i, d_out) in min_dists.iter_mut().enumerate() {
            let d = sq_euclidean(&data[i * dim..(i + 1) * dim], c_slice);
            if d < *d_out {
                *d_out = d;
            }
        }
    }
    centroids
}

fn update_centroids(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    assignments: &[usize],
    centroids: &mut [f32],
    normalize: bool,
) {
    let mut sums = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];
    for (i, &c_idx) in assignments.iter().enumerate() {
        counts[c_idx] += 1;
        let x = &data[i * dim..(i + 1) * dim];
        for (sv, &xv) in sums[c_idx * dim..(c_idx + 1) * dim].iter_mut().zip(x) {
            *sv += xv;
        }
    }

    let mut empty = Vec::new();
    for (c_idx, &count) in counts.iter().enumerate() {
        if count == 0 {
            empty.push(c_idx);
        } else {
            let inv = 1.0 / count as f32;
            let dst = &mut centroids[c_idx * dim..(c_idx + 1) * dim];
            for (dv, &sv) in dst.iter_mut().zip(&sums[c_idx * dim..(c_idx + 1) * dim]) {
                *dv = sv * inv;
            }
            if normalize {
                normalize_in_place(dst);
            }
        }
    }

    if !empty.is_empty() {
        let mut errs: Vec<(f32, usize)> = (0..n)
            .map(|i| {
                (
                    sq_euclidean(
                        &data[i * dim..(i + 1) * dim],
                        &centroids[assignments[i] * dim..(assignments[i] + 1) * dim],
                    ),
                    i,
                )
            })
            .collect();
        errs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (rank, c_idx) in empty.into_iter().enumerate() {
            let s = errs[rank % n].1;
            let dst = &mut centroids[c_idx * dim..(c_idx + 1) * dim];
            dst.copy_from_slice(&data[s * dim..(s + 1) * dim]);
            if normalize {
                normalize_in_place(dst);
            }
        }
    }
}

#[cfg(test)]
#[path = "rq_kmeans_tests.rs"]
mod tests;
