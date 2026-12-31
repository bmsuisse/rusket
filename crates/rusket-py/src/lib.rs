//! Private PyO3 extension module (`rusket._rusket`) wrapping the pure-Rust `rusket` crate.

use pyo3::prelude::*;

#[cfg(feature = "fast-allocator")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod arrow_ffi;
mod covisit;
mod embed;
mod errors;
mod evaluation;
mod graph_prior;
mod graph_recommend;
mod knn_recommend;
mod lightfm;
mod linear_recommend;
mod mining;
mod next_item;
mod onnx;
mod recommend;
mod rq_kmeans;
mod sequential;
mod svd_recommend;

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
    m.add_function(wrap_pyfunction!(recommend::factor_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::bpr_fit_implicit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::ease_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::ease_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_gram_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_similar_items_batch, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::itemknn_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::userknn_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::userknn_gram_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(knn_recommend::userknn_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svd_fit, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svd_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svd_recommend_users, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svd_recommend_all, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svdpp_fit, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svdpp_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svdpp_recommend_users, m)?)?;
    m.add_function(wrap_pyfunction!(svd_recommend::svdpp_recommend_all, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::fm_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::fm_predict, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::lightgcn_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::nmf_fit, m)?)?;
    m.add_function(wrap_pyfunction!(recommend::tfidf_cosine_similarity, m)?)?;

    // Graph & linear recommenders (RP3Beta, ELSA, SANSA, GFCF)
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_fit, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_similar_items_batch, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::rp3beta_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_fit, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_similar_items_batch, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::elsa_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_fit, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_similar_items_batch, m)?)?;
    m.add_function(wrap_pyfunction!(linear_recommend::sansa_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_fit, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_recommend_items, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_recommend_batch, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_similar_items, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_similar_items_batch, m)?)?;
    m.add_function(wrap_pyfunction!(graph_recommend::gfcf_score_candidates, m)?)?;

    // Sparse typed priors and exact score attribution
    m.add_class::<graph_prior::PySparsePrior>()?;
    m.add_function(wrap_pyfunction!(graph_prior::blend_csr_graphs, m)?)?;
    m.add_function(wrap_pyfunction!(graph_prior::explain_csr_score, m)?)?;
    m.add_function(wrap_pyfunction!(graph_prior::explain_dense_ease_score, m)?)?;
    m.add_function(wrap_pyfunction!(graph_prior::explain_factor_score, m)?)?;
    m.add_function(wrap_pyfunction!(graph_prior::recommend_from_items_csr, m)?)?;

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

    // CoVisitation, LightFM, and RQ-KMeans Semantic IDs
    m.add_class::<covisit::PyCoVisitationModel>()?;
    m.add_function(wrap_pyfunction!(covisit::covisit_fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(lightfm::lightfm_fit, m)?)?;
    m.add_class::<rq_kmeans::PyRqKMeansModel>()?;
    m.add_function(wrap_pyfunction!(rq_kmeans::rq_kmeans_fit, m)?)?;
    m.add_function(wrap_pyfunction!(rq_kmeans::to_prefix_tokens, m)?)?;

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
    m.add_class::<embed::PyEmbeddingAlignerModel>()?;
    m.add_function(wrap_pyfunction!(embed::align_embeddings_fit, m)?)?;
    m.add_function(wrap_pyfunction!(embed::blend_embeddings, m)?)?;
    m.add_function(wrap_pyfunction!(embed::mips_to_cosine_items, m)?)?;
    m.add_function(wrap_pyfunction!(embed::mips_to_cosine_queries, m)?)?;
    m.add_function(wrap_pyfunction!(embed::l2_normalize_rows, m)?)?;
    m.add_function(wrap_pyfunction!(embed::rrf_fuse, m)?)?;

    Ok(())
}
