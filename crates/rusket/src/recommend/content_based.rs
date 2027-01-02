use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use ahash::{AHashMap, AHashSet};

use crate::data::CsrMatrix;
use crate::error::{Error, Result};
use crate::recommend::knn::{KnnMode, fused_gram_top_k};

fn english_stopwords() -> &'static AHashSet<&'static str> {
    static WORDS: OnceLock<AHashSet<&'static str>> = OnceLock::new();
    WORDS.get_or_init(|| {
        [
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from", "is",
            "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "shall", "can", "need", "dare", "ought", "used", "not", "no", "nor",
            "so", "if", "than", "too", "very", "just", "about", "above", "after", "again", "all", "also", "am", "any",
            "because", "before", "between", "both", "each", "few", "further", "get", "got", "her", "here", "him",
            "his", "how", "i", "into", "it", "its", "me", "more", "most", "my", "new", "now", "only", "other", "our",
            "out", "over", "own", "s", "same", "she", "some", "still", "such", "t", "that", "their", "them", "then",
            "there", "these", "they", "this", "those", "through", "under", "up", "us", "we", "what", "when", "where",
            "which", "while", "who", "whom", "why", "you", "your",
        ]
        .into_iter()
        .collect()
    })
}

fn extract_ngrams(text: &str, ngram_min: usize, ngram_max: usize) -> Vec<String> {
    let stops = english_stopwords();
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1 && !stops.contains(w))
        .collect();

    let mut out = Vec::new();
    for n in ngram_min..=ngram_max {
        if n == 0 || n > words.len() {
            continue;
        }
        for win in words.windows(n) {
            out.push(win.join(" "));
        }
    }
    out
}

pub fn build_tfidf_csr(texts: &[String], max_features: usize, ngram_min: usize, ngram_max: usize) -> Result<CsrMatrix> {
    if ngram_min == 0 || ngram_min > ngram_max {
        return Err(Error::InvalidParameter(format!(
            "invalid ngram range [{ngram_min}, {ngram_max}]"
        )));
    }
    let n_docs = texts.len();
    if n_docs == 0 || max_features == 0 {
        return CsrMatrix::new(vec![0i64; n_docs + 1], Vec::new(), Vec::new(), n_docs, 0);
    }

    let docs: Vec<Vec<String>> = texts.iter().map(|t| extract_ngrams(t, ngram_min, ngram_max)).collect();

    let mut doc_freq: AHashMap<&str, usize> = AHashMap::new();
    for tokens in &docs {
        let mut seen: AHashSet<&str> = AHashSet::new();
        for tok in tokens {
            if seen.insert(tok.as_str()) {
                *doc_freq.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
    }
    if doc_freq.is_empty() {
        return CsrMatrix::new(vec![0i64; n_docs + 1], Vec::new(), Vec::new(), n_docs, 0);
    }

    let mut ranked: Vec<(&str, usize)> = doc_freq.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked.truncate(max_features);

    let vocab: BTreeMap<&str, (usize, usize)> = ranked
        .into_iter()
        .enumerate()
        .map(|(idx, (term, df))| (term, (idx, df)))
        .collect();
    let n_features = vocab.len();
    let n_docs_f64 = n_docs as f64;

    let mut indptr = Vec::with_capacity(n_docs + 1);
    indptr.push(0i64);
    let mut indices = Vec::new();
    let mut data = Vec::new();

    for tokens in &docs {
        let mut counts: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for tok in tokens {
            if let Some(&(feat, df)) = vocab.get(tok.as_str()) {
                counts.entry(feat).or_insert((0.0, df)).0 += 1.0;
            }
        }
        let mut row: Vec<(usize, f64)> = counts
            .into_iter()
            .map(|(feat, (tf, df))| {
                let idf = ((1.0 + n_docs_f64) / (1.0 + df as f64)).ln() + 1.0;
                (feat, tf * idf)
            })
            .collect();
        row.sort_unstable_by_key(|&(feat, _)| feat);

        let norm = row.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for (feat, val) in row {
                indices.push(feat as i32);
                data.push((val * inv) as f32);
            }
        }
        indptr.push(indices.len() as i64);
    }

    CsrMatrix::new(indptr, indices, data, n_docs, n_features)
}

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

pub fn tfidf_cosine_dense(
    texts: &[String],
    max_features: usize,
    ngram_min: usize,
    ngram_max: usize,
) -> Result<Vec<f32>> {
    let n_docs = texts.len();
    let tfidf = build_tfidf_csr(texts, max_features, ngram_min, ngram_max)?;
    let view = tfidf.as_view();
    let mut dense = vec![0.0f32; n_docs * n_docs];

    for i in 0..n_docs {
        let (ci, vi) = view.row(i)?;
        if ci.is_empty() {
            continue;
        }
        dense[i * n_docs + i] = 1.0;
        for j in (i + 1)..n_docs {
            let (cj, vj) = view.row(j)?;
            if cj.is_empty() {
                continue;
            }
            let (mut a, mut b) = (0usize, 0usize);
            let mut acc = 0.0f64;
            while a < ci.len() && b < cj.len() {
                match ci[a].cmp(&cj[b]) {
                    Ordering::Less => a += 1,
                    Ordering::Greater => b += 1,
                    Ordering::Equal => {
                        acc += vi[a] as f64 * vj[b] as f64;
                        a += 1;
                        b += 1;
                    }
                }
            }
            let sim = acc as f32;
            dense[i * n_docs + j] = sim;
            dense[j * n_docs + i] = sim;
        }
    }
    Ok(dense)
}

#[derive(Debug, Clone)]
pub struct ContentBased {
    pub max_features: usize,
    pub ngram_min: usize,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max_features(mut self, max_features: usize) -> Self {
        self.max_features = max_features;
        self
    }

    pub fn ngram_range(mut self, min: usize, max: usize) -> Self {
        self.ngram_min = min;
        self.ngram_max = max;
        self
    }

    pub fn fit_top_k(&self, texts: &[String], top_k: usize) -> Result<CsrMatrix> {
        tfidf_cosine_top_k(texts, self.max_features, self.ngram_min, self.ngram_max, top_k)
    }

    pub fn fit_dense(&self, texts: &[String]) -> Result<Vec<f32>> {
        tfidf_cosine_dense(texts, self.max_features, self.ngram_min, self.ngram_max)
    }
}
