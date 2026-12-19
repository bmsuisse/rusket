//! Dimensionality reduction (PCA, Incremental PCA, PaCMAP) and approximate nearest neighbors.

pub mod ann;
pub mod incremental_pca;
pub mod nn_descent;
pub mod pacmap;
pub mod pca;

pub use ann::{AnnIndex, AnnIndexState, AnnNode, DistanceMetric};
pub use incremental_pca::IncrementalPca;
pub use nn_descent::{nn_descent_build, NnDescentResult};
pub use pacmap::{pacmap_fit, PacmapConfig};
pub use pca::{Pca, PcaResult, PcaSolver};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::rng::XorShift64;
    use crate::math::simd;

    fn make_synthetic(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut rng = XorShift64::new(seed);
        let mut out = vec![0.0f32; n * d];
        for i in 0..n {
            let t = (i as f32) * 0.05;
            for j in 0..d {
                let signal = if j == 0 {
                    t * 3.0
                } else if j == 1 {
                    (t * 2.0).sin() * 2.0
                } else {
                    0.0
                };
                out[i * d + j] = signal + (rng.next_f32() - 0.5) * 0.2;
            }
        }
        out
    }

    #[test]
    fn pca_randomized_matches_exact_variance() {
        let (n, d) = (120, 12);
        let data = make_synthetic(n, d, 123);

        let exact = Pca::new(3).solver(PcaSolver::Exact).fit(&data, n, d).unwrap();
        let cov = Pca::new(3)
            .solver(PcaSolver::Covariance)
            .fit(&data, n, d)
            .unwrap();
        let rand_pca = Pca::new(3)
            .solver(PcaSolver::Randomized)
            .n_iter(4)
            .seed(7)
            .fit(&data, n, d)
            .unwrap();

        for c in 0..3 {
            assert!(
                (exact.explained_variance[c] - cov.explained_variance[c]).abs() < 1e-2,
                "cov mismatch at component {c}"
            );
            assert!(
                (exact.explained_variance_ratio[c] - rand_pca.explained_variance_ratio[c]).abs()
                    < 1e-2,
                "randomized ratio mismatch at component {c}: exact={} rand={}",
                exact.explained_variance_ratio[c],
                rand_pca.explained_variance_ratio[c]
            );
        }
    }

    #[test]
    fn incremental_pca_tracks_variance_and_transform() {
        let (n, d) = (100, 6);
        let data = make_synthetic(n, d, 99);
        let full = Pca::new(2).solver(PcaSolver::Exact).fit(&data, n, d).unwrap();

        let mut ipca = IncrementalPca::new(2, d).unwrap();
        // Empty batch is a safe no-op.
        ipca.partial_fit(&[], 0, d).unwrap();
        assert_eq!(ipca.n_samples_seen(), 0);

        ipca.partial_fit(&data[..50 * d], 50, d).unwrap();
        ipca.partial_fit(&data[50 * d..], 50, d).unwrap();
        assert_eq!(ipca.n_samples_seen(), n);

        let ratio_sum: f32 = ipca.explained_variance_ratio().iter().sum();
        assert!(ratio_sum > 0.9 && ratio_sum <= 1.001);
        assert!((ipca.explained_variance()[0] - full.explained_variance[0]).abs() < 1e-1);

        let proj = ipca.transform(&data[..10 * d], 10, d).unwrap();
        assert_eq!(proj.len(), 20);
        assert!(proj.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn nn_descent_recall_on_small_grid() {
        let side = 8usize;
        let n = side * side;
        let d = 2;
        let mut data = Vec::with_capacity(n * d);
        for y in 0..side {
            for x in 0..side {
                data.push(x as f32);
                data.push(y as f32);
            }
        }
        let k = 4;
        let res = nn_descent_build(&data, n, d, k, 12, 0.001, 20, 42).unwrap();
        assert_eq!(res.indices.len(), n * k);

        // Compute exact top-k recall.
        let mut hits = 0usize;
        for i in 0..n {
            let mut exact: Vec<(f32, u32)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    (
                        simd::dist_sq(&data[i * d..(i + 1) * d], &data[j * d..(j + 1) * d]),
                        j as u32,
                    )
                })
                .collect();
            exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let cutoff = exact[k - 1].0 + 1e-5;
            for &nb in &res.indices[i * k..(i + 1) * k] {
                if nb != u32::MAX {
                    let dist = simd::dist_sq(
                        &data[i * d..(i + 1) * d],
                        &data[nb as usize * d..(nb as usize + 1) * d],
                    );
                    if dist <= cutoff {
                        hits += 1;
                    }
                }
            }
        }
        let recall = hits as f32 / (n * k) as f32;
        assert!(recall > 0.90, "NN-Descent recall too low: {recall}");
    }

    #[test]
    fn pacmap_small_embedding_sanity() {
        let (n, d) = (40, 6);
        let mut data = make_synthetic(n, d, 55);
        // Shift second half to form two distinct clusters.
        for i in 20..n {
            for j in 0..d {
                data[i * d + j] += 10.0;
            }
        }
        let cfg = PacmapConfig {
            n_components: 2,
            n_neighbors: 5,
            num_iters: 60,
            seed: 42,
            ..PacmapConfig::default()
        };
        let emb = pacmap_fit(&data, n, d, &cfg, None).unwrap();
        assert_eq!(emb.len(), n * 2);
        assert!(emb.iter().all(|v| v.is_finite()));

        // Also verifies safe clamping when n_components > d.
        let cfg_clamp = PacmapConfig {
            n_components: 10,
            n_neighbors: 4,
            num_iters: 5,
            seed: 7,
            ..PacmapConfig::default()
        };
        let emb_clamped = pacmap_fit(&data, n, d, &cfg_clamp, None).unwrap();
        assert_eq!(emb_clamped.len(), n * d);
    }

    #[test]
    fn ann_metrics_recall_and_state_roundtrip() {
        let (n, d) = (80, 8);
        let mut rng = XorShift64::new(321);
        let data: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

        for &metric in &[
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
            DistanceMetric::InnerProduct,
        ] {
            let index = AnnIndex::build(&data, n, d, 12, 8, metric, 42).unwrap();

            // n_neighbors == 0 returns cleanly.
            let (empty_i, empty_d) = index.kneighbors(&data[..d], 1, 0, None).unwrap();
            assert!(empty_i.is_empty() && empty_d.is_empty());

            // Query first 5 points with generous search_k -> top-1 should be itself.
            let (idxs, _dists) = index.kneighbors(&data[..5 * d], 5, 3, Some(80)).unwrap();
            for q in 0..5 {
                let expected = if metric == DistanceMetric::InnerProduct {
                    // For InnerProduct, self isn't necessarily max dot product; verify exact top-1 match.
                    let qv = &data[q * d..(q + 1) * d];
                    (0..n)
                        .max_by(|&a, &b| {
                            simd::dot(qv, &data[a * d..(a + 1) * d])
                                .total_cmp(&simd::dot(qv, &data[b * d..(b + 1) * d]))
                        })
                        .unwrap() as u32
                } else {
                    q as u32
                };
                assert_eq!(
                    idxs[q * 3],
                    expected,
                    "metric {metric:?} top-1 mismatch for query {q}"
                );
            }

            // State serialization roundtrip.
            let restored = AnnIndex::from_state(index.get_state()).unwrap();
            let (r_idxs, r_dists) = restored.kneighbors(&data[..5 * d], 5, 3, Some(80)).unwrap();
            assert_eq!(idxs, r_idxs);
            assert_eq!(_dists, r_dists);
        }
    }
}
