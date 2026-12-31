//! Ranking metrics, dataset splitting, cross-validation, and multi-stage pipelines.

pub mod cross_validate;
pub mod metrics;
pub mod pipeline;
pub mod splitting;

pub use cross_validate::{
    CvConfig, CvConfigResult, CvFold, CvFoldScores, CvMetric, CvResult, FittedFactors, FoldCallback, build_cv_folds,
    cross_validate_with,
};
pub use metrics::{BatchMetrics, hit_rate_at_k, metrics_batch, ndcg_at_k, precision_at_k, recall_at_k};
pub use pipeline::{MergeStrategy, PipelineResult, RerankerFactors, RetrieverFactors, pipeline_batch_recommend};
pub use splitting::{leave_one_out, train_test_split};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::scoring::ScoreBiases;

    #[test]
    fn metrics_batch_matches_single_user_functions() {
        let actual_indptr = vec![0i64, 3, 5, 5];
        let actual_flat = vec![1, 3, 5, 2, 4];
        // Row width 4, padded with -1 for short rows.
        let pred = vec![
            1, 2, 3, 9, // user 0: hits at 0, 2
            4, 0, -1, -1, // user 1: hit at 0
            0, 1, 2, 3, // user 2: no actual items
        ];
        let k = 4;
        let batch = metrics_batch(&actual_indptr, &actual_flat, &pred, 3, 4, k).unwrap();

        let cases = [
            (&actual_flat[0..3], &pred[0..4]),
            (&actual_flat[3..5], &pred[4..6]),
            (&actual_flat[5..5], &pred[8..12]),
        ];
        for (u, (act, pr)) in cases.iter().enumerate() {
            assert!((batch.ndcg[u] - ndcg_at_k(act, pr, k)).abs() < 1e-6);
            assert!((batch.hit_rate[u] - hit_rate_at_k(act, pr, k)).abs() < 1e-6);
            assert!((batch.precision[u] - precision_at_k(act, pr, k)).abs() < 1e-6);
            assert!((batch.recall[u] - recall_at_k(act, pr, k)).abs() < 1e-6);
        }

        // Invalid indptr returns Err instead of panicking.
        assert!(metrics_batch(&[0, 5, 2], &actual_flat, &pred[..8], 2, 4, k).is_err());
    }

    #[test]
    fn splitting_determinism_and_validation() {
        assert!(train_test_split(10, 0.0, 42).is_err());
        assert!(train_test_split(10, 1.0, 42).is_err());
        assert!(train_test_split(10, -0.2, 42).is_err());
        assert!(train_test_split(10, f64::NAN, 42).is_err());

        let m1 = train_test_split(50, 0.2, 0).unwrap();
        let m2 = train_test_split(50, 0.2, 0).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1.iter().filter(|&&b| b).count(), 10);

        // Leave-one-out preserves full i64 precision beyond f32 mantissa.
        let users = [0, 0, 0, 1];
        let ts = [
            1_700_000_000_000_000i64,
            1_700_000_000_000_002,
            1_700_000_000_000_001,
            42,
        ];
        let loo = leave_one_out(&users, Some(&ts), 0).unwrap();
        assert_eq!(loo, vec![false, true, false, false]);

        let loo_rand_a = leave_one_out(&users, None, 7).unwrap();
        let loo_rand_b = leave_one_out(&users, None, 7).unwrap();
        assert_eq!(loo_rand_a, loo_rand_b);
        assert!(!loo_rand_a[3]); // single-interaction user stays in train
        assert_eq!(loo_rand_a[..3].iter().filter(|&&b| b).count(), 1);
    }

    #[test]
    fn pipeline_rrf_and_tiled_subset_scoring() {
        // 3 users, 4 items, k=2
        let uf1 = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let itf1 = vec![1.0, 0.0, 0.8, 0.0, 0.0, 1.0, 0.1, 0.1];
        // Retriever 2 reverses preference for items 0 and 1
        let uf2 = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let itf2 = vec![0.5, 0.0, 1.0, 0.0, 0.0, 1.0, 0.2, 0.2];

        let r1 = RetrieverFactors {
            user_factors: &uf1,
            item_factors: &itf1,
            n_items: 4,
            k_factors: 2,
            biases: ScoreBiases::default(),
        };
        let r2 = RetrieverFactors {
            user_factors: &uf2,
            item_factors: &itf2,
            n_items: 4,
            k_factors: 2,
            biases: ScoreBiases::default(),
        };

        // Score ONLY user 0 with RRF(k=60). Items 0 and 1 appear at ranks 0 and 1
        // in opposite orders -> identical RRF score 1/61 + 1/62.
        let res = pipeline_batch_recommend(
            &[r1, r2],
            3,
            Some(&[0]),
            2,
            4,
            MergeStrategy::Rrf { k: 60.0 },
            None,
            None,
            None,
            1024,
        )
        .unwrap();

        assert_eq!(res.user_ids, vec![0, 0]);
        assert_eq!(res.item_ids, vec![0, 1]); // deterministic tie-break ascending id
        let expected_rrf = 1.0 / 61.0 + 1.0 / 62.0;
        assert!((res.scores[0] - expected_rrf).abs() < 1e-6);
        assert!((res.scores[1] - expected_rrf).abs() < 1e-6);

        assert!(
            pipeline_batch_recommend(
                &[r1],
                3,
                None,
                2,
                4,
                MergeStrategy::Rrf { k: -1.0 },
                None,
                None,
                None,
                1024,
            )
            .is_err()
        );
    }

    #[test]
    fn pipeline_honors_retriever_and_reranker_biases() {
        let uf = vec![0.0f32, 0.0, 0.0, 0.0];
        let itf = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let ib = [0.1f32, 5.0, 2.0];
        let ub = [0.5f32, 1.0];
        let ret = RetrieverFactors {
            user_factors: &uf,
            item_factors: &itf,
            n_items: 3,
            k_factors: 2,
            biases: ScoreBiases {
                global: 0.25,
                user: Some(&ub),
                item: Some(&ib),
            },
        };
        let res =
            pipeline_batch_recommend(&[ret], 2, Some(&[0]), 2, 3, MergeStrategy::Max, None, None, None, 1024).unwrap();
        assert_eq!(res.item_ids, vec![1, 2]);
        assert!((res.scores[0] - 5.75).abs() < 1e-5);
        assert!((res.scores[1] - 2.75).abs() < 1e-5);

        let rerank_ib = [10.0f32, 0.0, 1.0];
        let rr = RerankerFactors {
            user_factors: &uf,
            item_factors: &itf,
            n_items: 3,
            k_factors: 2,
            biases: ScoreBiases {
                global: 1.0,
                user: Some(&ub),
                item: Some(&rerank_ib),
            },
        };
        let res_rr = pipeline_batch_recommend(
            &[ret],
            2,
            Some(&[1]),
            3,
            3,
            MergeStrategy::Max,
            None,
            None,
            Some(rr),
            1024,
        )
        .unwrap();
        assert_eq!(res_rr.item_ids, vec![0, 2, 1]);
        assert!((res_rr.scores[0] - 12.0).abs() < 1e-5);
        assert!((res_rr.scores[1] - 3.0).abs() < 1e-5);
        assert!((res_rr.scores[2] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn cross_validate_with_biases_and_pruning() {
        let users = vec![0, 0, 1, 1, 2, 2];
        let items = vec![0, 1, 1, 2, 0, 2];
        let vals = vec![1.0f32; 6];
        let folds = build_cv_folds(&users, &items, &vals, 3, 3, 2, 0).unwrap();
        let configs = vec![
            CvConfig {
                factors: 2,
                use_biases: true,
                label: "good".into(),
                ..CvConfig::default()
            },
            CvConfig {
                factors: 2,
                use_biases: false,
                label: "pruned".into(),
                ..CvConfig::default()
            },
        ];

        let res = cross_validate_with(
            &folds,
            &configs,
            2,
            CvMetric::Ndcg,
            |_view, cfg, _fi| {
                let item_biases = if cfg.use_biases {
                    Some(vec![1.0, 2.0, 3.0])
                } else {
                    None
                };
                Ok(FittedFactors {
                    user_factors: vec![0.1; 3 * 2],
                    item_factors: vec![0.1; 3 * 2],
                    global_bias: 0.0,
                    user_biases: None,
                    item_biases,
                })
            },
            Some(&|ci, fi, _s| !(ci == 1 && fi == 0)),
            None,
        )
        .unwrap();

        assert_eq!(res.configs.len(), 2);
        assert!(!res.configs[0].pruned);
        assert!(res.configs[1].pruned);
        assert_eq!(res.configs[1].fold_scores.len(), 1);
        assert_eq!(res.best_config_idx, 0);
    }
}
