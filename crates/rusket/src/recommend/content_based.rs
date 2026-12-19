//! Content-based filtering using sparse CSR TF-IDF and cosine similarity.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use ahash::{AHashMap, AHashSet};

use crate::data::CsrMatrix;
use crate::error::{Error, Result};
use crate::recommend::knn::{KnnMode, fused_gram_top_k};

fn stop_words() -> &'static AHashSet<&'static str> {
    static SET: OnceLock<AHashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
            "by", "from", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "will", "would", "could", "should", "may", "might", "shall",
            "can", "need", "dare", "ought", "used", "not", "no", "nor", "so", "if", "than", "too",
            "very", "just", "about", "above", "after", "again", "all", "also", "am", "any",
            "because", "before", "between", "both", "each", "few", "further", "get", "got", "her",
            "here", "him", "his", "how", "i", "into", "it", "its", "me", "more", "most", "my",
            "new", "now", "only", "other", "our", "out", "over", "own", "s", "same", "she", "some",
            "still", "such", "t", "that", "their", "them", "then", "there", "these", "they",
            "this", "those", "through", "under", "up", "us", "we", "what", "when", "where",
            "which", "while", "who", "whom", "why", "you", "your",
        ]
        .into_iter()
        .collect()
    })
}

/// Tokenize text into lowercase alphanumeric n-grams with English stop-word removal.
fn tokenize(text: &str, ngram_min: usize, ngram_max: usize) -> Vec<String> {
    let stops = stop_words();
    let words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1 && !stops.contains(w))
        .map(str::to_string)
        .collect();

    let mut ngrams = Vec::new();
    for n in ngram_min..=ngram_max {
        if n == 0 || n > words.len() {
            continue;
        }
        for i in 0..=(words.len() - n) {
            ngrams.push(words[i..i + n].join(" "));
        }
    }
    ngrams
}

/// Build an L2-normalized sparse CSR TF-IDF matrix of shape `(n_docs, n_features)`.
pub fn build_tfidf_csr(
    texts: &[String],
    max_features: usize,
    ngram_min: usize,
    ngram_max: usize,
) -> Result<CsrMatrix> {
    if ngram_min == 0 || ngram_min > ngram_max {
        return Err(Error::InvalidParameter(format!(
            "invalid ngram range [{ngram_min}, {ngram_max}]"
        )));
    }
    let n_docs = texts.len();
    if n_docs == 0 || max_features == 0 {
        return CsrMatrix::new(vec![0i64; n_docs + 1], Vec::new(), Vec::new(), n_docs, 0);
    }

    let doc_tokens: Vec<Vec<String>> = texts
        .iter()
        .map(|t| tokenize(t, ngram_min, ngram_max))
        .collect();

    let mut df: AHashMap<String, usize> = AHashMap::new();
    for tokens in &doc_tokens {
        let mut seen: AHashSet<&str> = AHashSet::new();
        for tok in tokens {
            if seen.insert(tok.as_str()) {
                *df.entry(tok.clone()).or_insert(0) += 1;
            }
        }
    }

    let mut terms_by_df: Vec<(String, usize)> = df.into_iter().collect();
    terms_by_df.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    terms_by_df.truncate(max_features);

    if terms_by_df.is_empty() {
        return CsrMatrix::new(vec![0i64; n_docs + 1], Vec::new(), Vec::new(), n_docs, 0);
    }

    // Deterministic feature index assignment sorted by term.
    let vocab: BTreeMap<String, (usize, usize)> = terms_by_df
        .into_iter()
        .enumerate()
        .map(|(i, (term, doc_freq))| (term, (i, doc_freq)))
        .collect();
    let n_features = vocab.len();
    let n_docs_f64 = n_docs as f64;

    let mut indptr = Vec::with_capacity(n_docs + 1);
    indptr.push(0i64);
    let mut indices = Vec::new();
    let mut data = Vec::new();

    for tokens in &doc_tokens {
        let mut tf: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for tok in tokens {
            if let Some(&(feat_idx, doc_freq)) = vocab.get(tok) {
                let entry = tf.entry(feat_idx).or_insert((0.0, doc_freq));
                entry.0 += 1.0;
            }
        }

        let mut row: Vec<(usize, f64)> = tf
            .into_iter()
            .map(|(feat_idx, (count, doc_freq))| {
                let idf = ((1.0 + n_docs_f64) / (1.0 + doc_freq as f64)).ln() + 1.0;
                (feat_idx, count * idf)
            })
            .collect();
        row.sort_unstable_by_key(|&(idx, _)| idx);

        let norm: f64 = row.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for (feat_idx, val) in row {
                indices.push(feat_idx as i32);
                data.push((val / norm) as f32);
            }
        }
        indptr.push(indices.len() as i64);
    }

    CsrMatrix::new(indptr, indices, data, n_docs, n_features)
}

/// Compute sparse top-`k` TF-IDF cosine similarity matrix using [`fused_gram_top_k`].
///
/// Diagonal (self-similarity) entries are excluded, matching [`Knn`](crate::recommend::Knn).
pub fn tfidf_cosine_top_k(
    texts: &[String],
    max_features: usize,
    ngram_min: usize,
    ngram_max: usize,
    top_k: usize,
) -> Result<CsrMatrix> {
    let tfidf = build_tfidf_csr(texts, max_features, ngram_min, ngram_max)?;
    let view = tfidf.as_view();
    fused_gram_top_k(&view, &view, KnnMode::User, top_k, 0.0)
}

/// Compute the full dense row-major `n_docs x n_docs` TF-IDF cosine similarity matrix.
///
/// Includes self-similarity on the diagonal (`1.0` for non-empty documents).
pub fn tfidf_cosine_dense(
    texts: &[String],
    max_features: usize,
    ngram_min: usize,
    ngram_max: usize,
) -> Result<Vec<f32>> {
    let n_docs = texts.len();
    let tfidf = build_tfidf_csr(texts, max_features, ngram_min, ngram_max)?;
    let view = tfidf.as_view();
    let mut sim = vec![0.0f32; n_docs * n_docs];

    for i in 0..n_docs {
        let (ci, vi) = view.row(i)?;
        if ci.is_empty() {
            continue;
        }
        sim[i * n_docs + i] = 1.0;
        for j in (i + 1)..n_docs {
            let (cj, vj) = view.row(j)?;
            if cj.is_empty() {
                continue;
            }
            // Merge-join on strictly sorted column indices.
            let (mut pi, mut pj) = (0usize, 0usize);
            let mut dot = 0.0f64;
            while pi < ci.len() && pj < cj.len() {
                match ci[pi].cmp(&cj[pj]) {
                    std::cmp::Ordering::Less => pi += 1,
                    std::cmp::Ordering::Greater => pj += 1,
                    std::cmp::Ordering::Equal => {
                        dot += vi[pi] as f64 * vj[pj] as f64;
                        pi += 1;
                        pj += 1;
                    }
                }
            }
            let val = dot as f32;
            sim[i * n_docs + j] = val;
            sim[j * n_docs + i] = val;
        }
    }

    Ok(sim)
}

/// Builder for sparse TF-IDF content-based similarity.
#[derive(Debug, Clone)]
pub struct ContentBased {
    /// Maximum vocabulary size ordered by document frequency.
    pub max_features: usize,
    /// Minimum n-gram length (inclusive).
    pub ngram_min: usize,
    /// Maximum n-gram length (inclusive).
    pub ngram_max: usize,
}

impl Default for ContentBased {
    fn default() -> Self {
        Self {
            max_features: 10_000,
            ngram_min: 1,
            ngram_max: 2,
        }
    }
}

impl ContentBased {
    /// Create a new [`ContentBased`] TF-IDF similarity builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum TF-IDF vocabulary size.
    pub fn max_features(mut self, max_features: usize) -> Self {
        self.max_features = max_features;
        self
    }

    /// Set the n-gram range `[min, max]`.
    pub fn ngram_range(mut self, min: usize, max: usize) -> Self {
        self.ngram_min = min;
        self.ngram_max = max;
        self
    }

    /// Compute the top-`top_k` sparse similarity CSR matrix.
    pub fn fit_top_k(&self, texts: &[String], top_k: usize) -> Result<CsrMatrix> {
        tfidf_cosine_top_k(texts, self.max_features, self.ngram_min, self.ngram_max, top_k)
    }

    /// Compute the dense `n_docs x n_docs` cosine similarity matrix.
    pub fn fit_dense(&self, texts: &[String]) -> Result<Vec<f32>> {
        tfidf_cosine_dense(texts, self.max_features, self.ngram_min, self.ngram_max)
    }
}
