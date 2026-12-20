//! Private PyO3 extension module (`rusket._rusket`) wrapping the pure-Rust `rusket` crate.

use pyo3::prelude::*;

#[cfg(feature = "fast-allocator")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod arrow_ffi;
mod embed;
mod errors;
mod evaluation;
mod mining;
mod next_item;
mod onnx;
mod recommend;
mod sequential;
mod sota_recommend;
mod sota_v3;

/// Extension module entry point.
///
/// Explicitly pins `gil_used = true` until borrowed NumPy/Arrow buffers and Python-side
/// globals are audited for free-threaded CPython.
#[pymodule(gil_used = true)]
fn _rusket(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Arrow PyCapsule bridge
    m.add_class::<arrow_ffi::PyTable>()?;
    m.add_function(wrap_pyfunction!(arrow_ffi::arrow_to_csr, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_ffi::make_recommendations_table, m)?)?;

    // Mining
    m.add_function(wrap_pyfunction!(mining::fpgrowth_from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(mining::fpgrowth_from_csr, m)?)?;
    m.add_function(wrap_pyfunction!(mining::eclat_from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(mining::eclat_from_csr, m)?)?;
    m.add_function(wrap_pyfunction!(mining::fin_from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(mining::fin_from_csr, m)?)?;
    m.add_function(wrap_pyfunction!(mining::negfin_from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(mining::negfin_from_csr, m)?)?;
    m.add_function(wrap_pyfunction!(mining::lcm_from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(mining::lcm_from_csr, m)?)?;
    m.add_function(wrap_pyfunction!(mining::association_rules_inner, m)?)?;
    m.add_function(wrap_pyfunction!(mining::prefixspan_mine_py, m)?)?;
    m.add_function(wrap_pyfunction!(mining::hupm_mine_py, m)?)?;
    m.add_class::<mining::FPMiner>()?;

    // Recommenders
    m.add_function(wrap_pyfunction!(recommend::als_fit_implicit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::als_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::als_recalculate_user, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::als_recommend_all, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::als_recommend_users, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::bpr_fit_implicit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::ease_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::ease_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::itemknn_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::itemknn_gram_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::itemknn_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::userknn_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::userknn_gram_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::userknn_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svd_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svd_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svd_recommend_users, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svd_recommend_all, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svdpp_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svdpp_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svdpp_recommend_users, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::svdpp_recommend_all, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::fm_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::fm_predict, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::lightgcn_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::nmf_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::tfidf_cosine_similarity, m)?)?;

    // SOTA recommenders (RP3Beta, ELSA, SANSA, GFCF)
    m.add_function(wrap_pyfunction!(sota_recommend::rp3beta_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::rp3beta_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::rp3beta_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::rp3beta_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::elsa_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::elsa_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::elsa_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::elsa_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::sansa_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::sansa_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::sansa_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::sansa_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::gfcf_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::gfcf_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::gfcf_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sota_recommend::gfcf_similar_items, m)?)?;

    // Sequential
    m.add_function(wrap_pyfunction!(sequential::fpmc_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::sasrec_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::sasrec_predict, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::sasrec_fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::bert4rec_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::bert4rec_predict, m)?)?;
    m.add_function(wrap_pyfunction!(sequential::bert4rec_fit_model, m)?)?;
    m.add_class::<sequential::PySasRecModel>()?;
    m.add_class::<sequential::PyBert4RecModel>()?;
    m.add_class::<next_item::PyGru4RecModel>()?;
    m.add_class::<next_item::PyTransitionModel>()?;
    m.add_function(wrap_pyfunction!(next_item::gru4rec_fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(next_item::transition_fit_model, m)?)?;

    // SOTA v3 (CoVisitation, LightFM, RQ-KMeans Semantic IDs)
    m.add_class::<sota_v3::PyCoVisitationModel>()?;
    m.add_function(wrap_pyfunction!(sota_v3::covisit_fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(sota_v3::lightfm_fit, m)?)?;
    m.add_class::<sota_v3::PyRqKMeansModel>()?;
    m.add_function(wrap_pyfunction!(sota_v3::rq_kmeans_fit, m)?)?;

    // Zero-dependency ONNX exporter
    m.add_function(wrap_pyfunction!(onnx::onnx_export_mf, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_linear, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_elsa, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_sansa, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_gfcf, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_fm, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_fpmc, m)?)?;
    m.add_function(wrap_pyfunction!(onnx::onnx_export_pca, m)?)?;

    // Evaluation
    m.add_function(wrap_pyfunction!(evaluation::ndcg_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::precision_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::recall_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::hit_rate_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::metrics_batch, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::leave_one_out, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::train_test_split, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::pipeline_batch_recommend, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::cross_validate_als, m)?)?;
    m.add_function(wrap_pyfunction!(evaluation::cross_validate_generic, m)?)?;

    // Embed
    m.add_function(wrap_pyfunction!(embed::pca_fit, m)?)?;
    m.add_function(wrap_pyfunction!(embed::pca_transform, m)?)?;
    m.add_function(wrap_pyfunction!(embed::nn_descent_build, m)?)?;
    m.add_function(wrap_pyfunction!(embed::pacmap_fit, m)?)?;
    m.add_class::<embed::AnnIndex>()?;
    m.add_class::<embed::RustIncrementalPCA>()?;

    Ok(())
}
