//! Pure-Rust collaborative filtering, graph, matrix factorization, and content-based recommenders.

pub mod als;
pub mod bpr;
pub mod content_based;
pub mod covisit;
pub mod ease;
pub mod elsa;
pub mod explain;
pub mod fm;
pub mod gfcf;
pub mod graph_prior;
pub mod knn;
pub mod lightfm;
pub mod lightgcn;
pub mod nmf;
pub mod rp3beta;
pub mod sansa;
pub mod svd;

pub use als::{Als, AlsConfig, AlsModel, AlsSolver};
pub use bpr::{Bpr, BprModel};
pub use content_based::{ContentBased, build_tfidf_csr, tfidf_cosine_dense, tfidf_cosine_top_k};
pub use covisit::{CoVisitation, CoVisitationModel, TimeDecay};
pub use ease::{Ease, EaseModel};
pub use elsa::{
    Elsa, ElsaModel, elsa_recommend_batch_from_slice, elsa_recommend_from_slice, elsa_score_candidates_from_slice,
    elsa_similar_items_batch_from_slice, elsa_similar_items_from_slice,
};
pub use explain::{
    FactorContribution, FactorExplanation, ItemContribution, ScoreExplanation, explain_csr_score,
    explain_dense_ease_score, explain_factor_score, recommend_from_items_csr,
};
pub use fm::{Fm, FmModel};
pub use gfcf::{
    Gfcf, GfcfModel, gfcf_recommend_batch_from_slices, gfcf_recommend_from_slices, gfcf_score_candidates_from_slices,
    gfcf_similar_items_batch_from_slices, gfcf_similar_items_from_slices,
};
pub use graph_prior::{RowNorm, SparsePrior, blend_csr_graphs};
pub use knn::{
    Knn, KnnMode, KnnModel, fused_gram_top_k, itemknn_recommend_from_csr, itemknn_score_candidates_from_csr,
    itemknn_similar_items_batch_from_csr, itemknn_similar_items_from_csr,
};
pub use lightfm::{LightFm, LightFmLoss, LightFmModel};
pub use lightgcn::{LightGcn, LightGcnModel};
pub use nmf::{Nmf, NmfModel};
pub use rp3beta::{
    Rp3Beta, Rp3BetaModel, rp3beta_recommend_batch_from_csr, rp3beta_recommend_from_csr,
    rp3beta_score_candidates_from_csr, rp3beta_similar_items_batch_from_csr, rp3beta_similar_items_from_csr,
};
pub use sansa::{
    Sansa, SansaModel, sansa_recommend_batch_from_slices, sansa_recommend_from_slices,
    sansa_score_candidates_from_slices, sansa_similar_items_batch_from_slices, sansa_similar_items_from_slices,
};
pub use svd::{FunkSvd, SvdModel, SvdPp, SvdPpModel};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;

    fn sample_implicit_csr() -> CsrMatrix {
        // Two clear user/item clusters: users 0,1 prefer items 0,1,2; users 2,3 prefer items 3,4,5.
        let rows = [0, 0, 1, 1, 2, 2, 3, 3];
        let cols = [0, 1, 0, 2, 3, 4, 3, 5];
        let vals = [1.0; 8];
        CsrMatrix::from_coo(&rows, &cols, &vals, 4, 6).unwrap()
    }

    #[test]
    fn als_reduces_loss_and_recommends_unseen_all_solvers() {
        let csr = sample_implicit_csr();
        let view = csr.as_view();

        for solver in [AlsSolver::Cg, AlsSolver::Cholesky, AlsSolver::Eals] {
            let init = Als::new()
                .factors(4)
                .alpha(10.0)
                .regularization(0.1)
                .iterations(1)
                .solver(solver)
                .seed(7)
                .fit(&view)
                .unwrap();
            let loss_1 = init.loss(&view, 10.0, 0.1);

            let fitted = Als::new()
                .factors(4)
                .alpha(10.0)
                .regularization(0.1)
                .iterations(15)
                .solver(solver)
                .seed(7)
                .use_biases(true)
                .fit(&view)
                .unwrap();
            let loss_15 = fitted.loss(&view, 10.0, 0.1);
            assert!(
                loss_15 <= loss_1 + 1e-3,
                "solver {solver:?} failed to reduce loss: {loss_1} -> {loss_15}"
            );

            let (excl, _) = view.row(0).unwrap();
            let (ids, scores) = fitted.recommend_items(0, 3, Some(excl)).unwrap();
            assert_eq!(ids.len(), 3);
            for &id in &ids {
                assert!(excl.binary_search(&id).is_err());
            }
            assert!(scores.iter().all(|s| s.is_finite()));

            // Recalculate user & recommend_users
            let cfg = AlsConfig {
                factors: 4,
                regularization: 0.1,
                alpha: 10.0,
                solver,
                ..AlsConfig::default()
            };
            let folded = fitted.recalculate_user(&[0, 1], &[1.0, 1.0], &cfg).unwrap();
            assert_eq!(folded.len(), 4);
            let (u_ids, _) = fitted.recommend_users(0, 2).unwrap();
            assert_eq!(u_ids.len(), 2);
        }
    }

    #[test]
    fn bpr_trains_with_four_interactions() {
        // Verifies the legacy chunk_size = n_samples / num_threads zero-update bug is fixed.
        let csr = CsrMatrix::from_coo(&[0, 1, 2, 3], &[0, 1, 2, 3], &[1.0; 4], 4, 5).unwrap();
        let view = csr.as_view();

        let init = Bpr::new().factors(4).iterations(0).seed(11).fit(&view).unwrap();
        let trained = Bpr::new()
            .factors(4)
            .learning_rate(0.1)
            .regularization(0.01)
            .iterations(25)
            .neg_popularity_alpha(0.75)
            .seed(11)
            .fit(&view)
            .unwrap();

        assert_ne!(
            init.user_factors, trained.user_factors,
            "BPR must update parameters even with n_interactions = 4"
        );
        // Each user should score their positive item higher than item 4 (never seen).
        for u in 0..4 {
            let s_pos = trained.score(u, u).unwrap();
            let s_neg = trained.score(u, 4).unwrap();
            assert!(
                s_pos > s_neg,
                "user {u}: expected positive score {s_pos} > negative score {s_neg}"
            );
        }
    }

    #[test]
    fn svd_and_svdpp_fit_and_reduce_rmse_with_biases() {
        let rows = [0, 0, 1, 1, 2, 2, 3, 3];
        let cols = [0, 1, 0, 2, 3, 4, 3, 4];
        let vals = [5.0f32, 4.0, 5.0, 4.5, 1.0, 2.0, 1.5, 2.0];
        let csr = CsrMatrix::from_coo(&rows, &cols, &vals, 4, 5).unwrap();
        let view = csr.as_view();

        let svd_init = FunkSvd::new().factors(4).iterations(0).seed(3).fit(&view).unwrap();
        let svd_fit = FunkSvd::new()
            .factors(4)
            .learning_rate(0.02)
            .regularization(0.01)
            .iterations(60)
            .seed(3)
            .fit(&view)
            .unwrap();
        assert!(svd_fit.rmse(&view).unwrap() < svd_init.rmse(&view).unwrap());

        let pp_init = SvdPp::new().factors(4).iterations(0).seed(3).fit(&view).unwrap();
        let pp_fit = SvdPp::new()
            .factors(4)
            .learning_rate(0.02)
            .regularization(0.01)
            .iterations(60)
            .seed(3)
            .fit(&view)
            .unwrap();
        assert!(pp_fit.rmse(&view).unwrap() < pp_init.rmse(&view).unwrap());
        let (recs, scores) = pp_fit.recommend_items(0, 2, &[0, 1], Some(&[0, 1])).unwrap();
        assert_eq!(recs.len(), 2);
        assert!(scores.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn ease_matches_closed_form_and_woodbury() {
        // 3 users x 4 items triggers Woodbury path; compare against 4 users x 4 items direct.
        let csr_tall =
            CsrMatrix::from_coo(&[0, 0, 1, 1, 2, 2, 3, 3], &[0, 1, 0, 1, 2, 3, 2, 3], &[1.0; 8], 4, 4).unwrap();
        let model = Ease::new().regularization(1.0).fit(&csr_tall.as_view()).unwrap();

        // Expected diagonal is zero.
        for i in 0..4 {
            assert_eq!(model.weights[i * 4 + i], 0.0);
        }
        // X^T X + I = diag([3,3], [3,3]) with off-diagonals 2 in each 2x2 block.
        // Inverse 2x2 block = (1/5) * [[3, -2], [-2, 3]].
        // B[0,1] = -P[0,1]/P[1,1] = 2/3.
        assert!((model.weights[1] - (2.0 / 3.0)).abs() < 1e-4);
        assert!((model.weights[4] - (2.0 / 3.0)).abs() < 1e-4);
        assert!((model.weights[2]).abs() < 1e-6);

        // Woodbury path: 2 users x 4 items (n_users < n_items).
        let csr_wide = CsrMatrix::from_coo(&[0, 0, 1, 1], &[0, 1, 2, 3], &[1.0; 4], 2, 4).unwrap();
        let model_w = Ease::new().regularization(1.0).fit(&csr_wide.as_view()).unwrap();
        // G = [[2,-1],[-1,2]]/1 -> P[0,1] = -1/3, P[1,1] = 2/3 -> B[0,1] = 1/2.
        assert!((model_w.weights[1] - 0.5).abs() < 1e-4);
        assert!((model_w.weights[4] - 0.5).abs() < 1e-4);
        assert!((model_w.weights[2]).abs() < 1e-6);
    }

    #[test]
    fn knn_item_and_user_cosine_top_k() {
        let csr = sample_implicit_csr();
        let view = csr.as_view();

        let item_knn = Knn::new(KnnMode::Item).k(2).shrinkage(0.0).fit(&view).unwrap();
        let (recs, scores) = item_knn.top_n_recommend(&view, 0, 2, Some(&[0, 1])).unwrap();
        assert!(!recs.is_empty());
        assert_eq!(recs[0], 2);
        assert!(scores[0] > 0.0);

        let user_knn = Knn::new(KnnMode::User).k(2).shrinkage(1.0).fit(&view).unwrap();
        let (u_recs, u_scores) = user_knn.top_n_recommend(&view, 0, 2, Some(&[0, 1])).unwrap();
        assert!(!u_recs.is_empty());
        assert_eq!(u_recs[0], 2);
        assert!(u_scores[0] > 0.0);
    }

    #[test]
    fn nmf_non_negative_and_error_drops() {
        let csr = sample_implicit_csr();
        let view = csr.as_view();

        let init = Nmf::new().factors(2).iterations(1).seed(5).fit(&view).unwrap();
        let err_1 = init.reconstruction_error(&view);
        let fitted = Nmf::new().factors(2).iterations(40).seed(5).fit(&view).unwrap();
        let err_40 = fitted.reconstruction_error(&view);

        assert!(fitted.user_factors.iter().all(|&v| v >= 0.0));
        assert!(fitted.item_factors.iter().all(|&v| v >= 0.0));
        assert!(err_40 <= err_1 + 1e-4, "expected error drop: {err_1} -> {err_40}");

        // Reject negative inputs.
        let neg = CsrMatrix::from_coo(&[0], &[0], &[-1.0], 1, 1).unwrap();
        assert!(Nmf::new().factors(2).fit(&neg.as_view()).is_err());
    }

    #[test]
    fn fm_respects_non_unit_feature_values() {
        // Feature 0 has large positive value for class 1 and small/negative for class 0.
        let csr = CsrMatrix::from_coo(&[0, 1, 2, 3], &[0, 0, 0, 0], &[10.0, 8.0, -8.0, -10.0], 4, 2).unwrap();
        let y = [1.0f32, 1.0, 0.0, 0.0];
        let model = Fm::new()
            .factors(2)
            .learning_rate(0.2)
            .reg_w(0.0)
            .reg_v(0.0)
            .iterations(30)
            .seed(1)
            .fit(&csr.as_view(), &y)
            .unwrap();
        let probs = model.predict_proba(&csr.as_view()).unwrap();
        assert!(probs[0] > 0.8 && probs[1] > 0.8);
        assert!(probs[2] < 0.2 && probs[3] < 0.2);
    }

    #[test]
    fn lightgcn_propagates_and_avoids_nan_infonce() {
        let csr = sample_implicit_csr();
        let view = csr.as_view();

        let model = LightGcn::new()
            .factors(4)
            .n_layers(2)
            .learning_rate(0.05)
            .ssl_ratio(0.2)
            .ssl_temp(0.2)
            .ssl_weight(0.1)
            .iterations(10)
            .seed(9)
            .fit(&view)
            .unwrap();

        assert!(model.user_embeddings.iter().all(|v| v.is_finite()));
        assert!(model.item_embeddings.iter().all(|v| v.is_finite()));

        let (ids, scores) = model.recommend_items(0, 2, Some(&[0, 1])).unwrap();
        assert_eq!(ids.len(), 2);
        assert!(scores.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn content_based_cosine_symmetry_and_self_similarity() {
        let texts = vec![
            "rust systems programming fast safe memory".to_string(),
            "rust programming language systems safe".to_string(),
            "cooking pasta tomato basil garlic italian".to_string(),
        ];
        let dense = tfidf_cosine_dense(&texts, 100, 1, 1).unwrap();
        let n = texts.len();
        for i in 0..n {
            assert!((dense[i * n + i] - 1.0).abs() < 1e-5);
            for j in 0..n {
                assert!((dense[i * n + j] - dense[j * n + i]).abs() < 1e-5);
            }
        }
        assert!(dense[1] > dense[2]);

        let sparse = tfidf_cosine_top_k(&texts, 100, 1, 1, 2).unwrap();
        assert_eq!(sparse.n_rows(), n);
        assert_eq!(sparse.n_cols(), n);
        let (nbrs, _) = sparse.as_view().row(0).unwrap();
        assert_eq!(nbrs[0], 1);
    }
}
