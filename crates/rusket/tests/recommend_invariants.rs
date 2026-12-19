#![cfg(all(feature = "recommend", feature = "evaluation"))]

use std::collections::BTreeMap;

use rusket::data::CsrMatrix;
use rusket::evaluation::{
    build_cv_folds, cross_validate_with, hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k,
    CvConfig, CvMetric, FittedFactors,
};
use rusket::recommend::{Als, AlsSolver, Bpr, Ease, Fm, FunkSvd, LightGcn, Nmf};

fn sample_implicit_csr() -> CsrMatrix {
    let rows = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5];
    let cols = [0, 1, 2, 0, 2, 3, 3, 4, 5, 4, 5, 6, 1, 6, 2, 5];
    let vals = [1.0f32; 16];
    CsrMatrix::from_coo(&rows, &cols, &vals, 6, 7).unwrap()
}

#[test]
fn cross_validate_biased_als_matches_serving_recommend_items() {
    let rows = [
        0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7,
    ];
    let cols = [
        0, 1, 2, 0, 2, 3, 1, 2, 4, 3, 4, 5, 4, 5, 6, 0, 5, 6, 1, 3, 2, 6,
    ];
    let vals = [
        1.0f32, 2.0, 1.5, 1.0, 3.0, 1.0, 2.0, 1.0, 2.5, 1.0, 2.0, 1.5, 1.0, 3.0, 2.0, 1.0, 2.0,
        1.0, 1.5, 1.0, 2.0, 1.0,
    ];
    let n_users = 8;
    let n_items = 7;
    let k = 3;

    let folds = build_cv_folds(&rows, &cols, &vals, n_users, n_items, 2, 42).unwrap();
    let cfg = CvConfig {
        factors: 4,
        regularization: 0.1,
        alpha: 5.0,
        iterations: 10,
        use_biases: true,
        seed: 123,
        label: "biased-als".into(),
        ..CvConfig::default()
    };

    let cv_res = cross_validate_with(
        &folds,
        std::slice::from_ref(&cfg),
        k,
        CvMetric::Ndcg,
        |train, c, _fi| {
            let m = Als::new()
                .factors(c.factors)
                .regularization(c.regularization)
                .alpha(c.alpha)
                .iterations(c.iterations)
                .solver(AlsSolver::Cg)
                .use_biases(c.use_biases)
                .seed(c.seed)
                .fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_factors,
                item_factors: m.item_factors,
                global_bias: m.global_bias,
                user_biases: (!m.user_biases.is_empty()).then_some(m.user_biases),
                item_biases: (!m.item_biases.is_empty()).then_some(m.item_biases),
            })
        },
        None,
        None,
    )
    .unwrap();

    // Recompute exact ranking metrics using serving `AlsModel::recommend_items`.
    let mut sum_p = 0.0f32;
    let mut sum_r = 0.0f32;
    let mut sum_n = 0.0f32;
    let mut sum_h = 0.0f32;
    for fold in &folds {
        let model = Als::new()
            .factors(cfg.factors)
            .regularization(cfg.regularization)
            .alpha(cfg.alpha)
            .iterations(cfg.iterations)
            .solver(AlsSolver::Cg)
            .use_biases(cfg.use_biases)
            .seed(cfg.seed)
            .fit(&fold.train.as_view())
            .unwrap();

        assert!(!model.user_biases.is_empty());
        assert!(!model.item_biases.is_empty());

        let mut ground_truth: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        for (&u, &i) in fold.test_users.iter().zip(&fold.test_items) {
            ground_truth.entry(u as usize).or_default().push(i);
        }

        let mut fp = 0.0f32;
        let mut fr = 0.0f32;
        let mut fn_ = 0.0f32;
        let mut fh = 0.0f32;
        let n_eval = ground_truth.len() as f32;
        for (&u, rel) in &ground_truth {
            let (excl, _) = fold.train.as_view().row(u).unwrap();
            let (recs, _scores) = model.recommend_items(u, k, Some(excl)).unwrap();
            let recs_i32: Vec<i32> = recs;
            fp += precision_at_k(rel, &recs_i32, k);
            fr += recall_at_k(rel, &recs_i32, k);
            fn_ += ndcg_at_k(rel, &recs_i32, k);
            fh += hit_rate_at_k(rel, &recs_i32, k);
        }
        if n_eval > 0.0 {
            sum_p += fp / n_eval;
            sum_r += fr / n_eval;
            sum_n += fn_ / n_eval;
            sum_h += fh / n_eval;
        }
    }
    let nf = folds.len() as f32;
    let mean = cv_res.configs[0].mean;
    assert!(
        (mean.precision - sum_p / nf).abs() < 1e-5,
        "precision mismatch: cv={} serving={}",
        mean.precision,
        sum_p / nf
    );
    assert!(
        (mean.recall - sum_r / nf).abs() < 1e-5,
        "recall mismatch: cv={} serving={}",
        mean.recall,
        sum_r / nf
    );
    assert!(
        (mean.ndcg - sum_n / nf).abs() < 1e-5,
        "ndcg mismatch: cv={} serving={}",
        mean.ndcg,
        sum_n / nf
    );
    assert!(
        (mean.hit_rate - sum_h / nf).abs() < 1e-5,
        "hit_rate mismatch: cv={} serving={}",
        mean.hit_rate,
        sum_h / nf
    );
}

#[test]
fn fixed_seed_determinism_all_recommenders() {
    let csr = sample_implicit_csr();
    let view = csr.as_view();

    // ALS (with biases)
    let als_a = Als::new()
        .factors(4)
        .iterations(6)
        .use_biases(true)
        .seed(42)
        .fit(&view)
        .unwrap();
    let als_b = Als::new()
        .factors(4)
        .iterations(6)
        .use_biases(true)
        .seed(42)
        .fit(&view)
        .unwrap();
    assert_eq!(als_a.user_factors, als_b.user_factors);
    assert_eq!(als_a.item_factors, als_b.item_factors);
    assert_eq!(als_a.user_biases, als_b.user_biases);
    assert_eq!(als_a.item_biases, als_b.item_biases);

    // BPR
    let bpr_a = Bpr::new().factors(4).iterations(10).seed(42).fit(&view).unwrap();
    let bpr_b = Bpr::new().factors(4).iterations(10).seed(42).fit(&view).unwrap();
    assert_eq!(bpr_a.user_factors, bpr_b.user_factors);
    assert_eq!(bpr_a.item_factors, bpr_b.item_factors);

    // SVD
    let svd_a = FunkSvd::new()
        .factors(4)
        .iterations(10)
        .seed(42)
        .fit(&view)
        .unwrap();
    let svd_b = FunkSvd::new()
        .factors(4)
        .iterations(10)
        .seed(42)
        .fit(&view)
        .unwrap();
    assert_eq!(svd_a.user_factors, svd_b.user_factors);
    assert_eq!(svd_a.item_factors, svd_b.item_factors);

    // FM
    let y = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
    let fm_a = Fm::new()
        .factors(4)
        .iterations(10)
        .seed(42)
        .fit(&view, &y)
        .unwrap();
    let fm_b = Fm::new()
        .factors(4)
        .iterations(10)
        .seed(42)
        .fit(&view, &y)
        .unwrap();
    assert_eq!(fm_a.w, fm_b.w);
    assert_eq!(fm_a.v, fm_b.v);

    // LightGCN
    let lg_a = LightGcn::new()
        .factors(4)
        .n_layers(2)
        .iterations(5)
        .seed(42)
        .fit(&view)
        .unwrap();
    let lg_b = LightGcn::new()
        .factors(4)
        .n_layers(2)
        .iterations(5)
        .seed(42)
        .fit(&view)
        .unwrap();
    assert_eq!(lg_a.user_embeddings, lg_b.user_embeddings);
    assert_eq!(lg_a.item_embeddings, lg_b.item_embeddings);

    // NMF
    let nmf_a = Nmf::new().factors(3).iterations(10).seed(42).fit(&view).unwrap();
    let nmf_b = Nmf::new().factors(3).iterations(10).seed(42).fit(&view).unwrap();
    assert_eq!(nmf_a.user_factors, nmf_b.user_factors);
    assert_eq!(nmf_a.item_factors, nmf_b.item_factors);

    // EASE (closed-form deterministic)
    let ease_a = Ease::new().regularization(1.0).fit(&view).unwrap();
    let ease_b = Ease::new().regularization(1.0).fit(&view).unwrap();
    assert_eq!(ease_a.weights, ease_b.weights);
}

#[test]
fn invalid_inputs_return_err_and_never_panic() {
    let empty_0x0 = CsrMatrix::from_coo(&[], &[], &[], 0, 0).unwrap();
    let empty_0x5 = CsrMatrix::from_coo(&[], &[], &[], 0, 5).unwrap();
    let empty_5x0 = CsrMatrix::from_coo(&[], &[], &[], 5, 0).unwrap();
    let valid = sample_implicit_csr();

    // Empty CSR matrices must never panic; if a model fits an empty matrix it must
    // still refuse out-of-bounds queries cleanly.
    for empty in [&empty_0x0, &empty_0x5, &empty_5x0] {
        let ev = empty.as_view();
        if let Ok(m) = Als::new().factors(4).fit(&ev) {
            assert!(m.recommend_items(0, 3, None).is_err() || empty.n_cols() == 0);
        }
        let _ = Bpr::new().factors(4).fit(&ev);
        let _ = FunkSvd::new().factors(4).fit(&ev);
        let _ = LightGcn::new().factors(4).fit(&ev);
        let _ = Nmf::new().factors(4).fit(&ev);
        let _ = Ease::new().fit(&ev);
    }

    // factors = 0 returns Err.
    let vv = valid.as_view();
    assert!(Als::new().factors(0).fit(&vv).is_err());
    assert!(Bpr::new().factors(0).fit(&vv).is_err());
    assert!(FunkSvd::new().factors(0).fit(&vv).is_err());
    assert!(LightGcn::new().factors(0).fit(&vv).is_err());
    assert!(Nmf::new().factors(0).fit(&vv).is_err());
    assert!(Fm::new().factors(0).fit(&vv, &[1.0; 6]).is_err());

    // Out-of-bounds user ID returns Err.
    let als = Als::new().factors(4).iterations(2).fit(&vv).unwrap();
    assert!(als.recommend_items(999, 3, None).is_err());
    let bpr = Bpr::new().factors(4).iterations(2).fit(&vv).unwrap();
    assert!(bpr.score(999, 0).is_err());
    let lg = LightGcn::new().factors(4).iterations(2).fit(&vv).unwrap();
    assert!(lg.recommend_items(999, 3, None).is_err());

    // Negative / NaN / Inf weights rejected where invalid.
    let neg_csr = CsrMatrix::from_coo(&[0], &[0], &[-1.0], 1, 1).unwrap();
    assert!(Nmf::new().factors(2).fit(&neg_csr.as_view()).is_err());

    assert!(CsrMatrix::from_coo(&[0], &[0], &[f32::NAN], 1, 1).is_err());
    assert!(CsrMatrix::from_coo(&[0], &[0], &[f32::INFINITY], 1, 1).is_err());
    assert!(CsrMatrix::from_coo(&[0], &[0], &[f32::NEG_INFINITY], 1, 1).is_err());
}
