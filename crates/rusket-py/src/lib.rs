use pyo3::prelude::*;

#[cfg(feature = "fast-allocator")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod arrow_ffi;
mod common;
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

macro_rules! register_fns {
    ($m:expr, $( $path:path ),* $(,)?) => {
        $( $m.add_function(wrap_pyfunction!($path, $m)?)?; )*
    };
}

macro_rules! register_classes {
    ($m:expr, $( $cls:path ),* $(,)?) => {
        $( $m.add_class::<$cls>()?; )*
    };
}

#[pymodule(gil_used = true)]
fn _rusket(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_classes!(
        m,
        arrow_ffi::PyTable,
        mining::FPMiner,
        graph_prior::PySparsePrior,
        sequential::PySasRecModel,
        sequential::PyBert4RecModel,
        sequential::PyGru4RecModel,
        next_item::PyTransitionModel,
        covisit::PyCoVisitationModel,
        rq_kmeans::PyRqKMeansModel,
        embed::AnnIndex,
        embed::RustIncrementalPCA,
        embed::PyEmbeddingAlignerModel,
    );

    register_fns!(
        m,
        // Arrow FFI
        arrow_ffi::arrow_to_csr,
        arrow_ffi::make_recommendations_table,
        // Mining
        mining::fpgrowth_from_dense,
        mining::fpgrowth_from_csr,
        mining::eclat_from_dense,
        mining::eclat_from_csr,
        mining::fin_from_dense,
        mining::fin_from_csr,
        mining::negfin_from_dense,
        mining::negfin_from_csr,
        mining::lcm_from_dense,
        mining::lcm_from_csr,
        mining::association_rules_inner,
        mining::prefixspan_mine_py,
        mining::hupm_mine_py,
        // Factor, linear, and general recommenders
        recommend::als_fit_implicit,
        recommend::als_recommend_items,
        recommend::als_recalculate_user,
        recommend::als_recommend_all,
        recommend::als_recommend_users,
        recommend::factor_score_candidates,
        recommend::bpr_fit_implicit,
        recommend::ease_fit,
        recommend::ease_recommend_items,
        svd_recommend::svd_fit,
        svd_recommend::svd_recommend_items,
        svd_recommend::svd_recommend_users,
        svd_recommend::svd_recommend_all,
        svd_recommend::svdpp_fit,
        svd_recommend::svdpp_recommend_items,
        svd_recommend::svdpp_recommend_users,
        svd_recommend::svdpp_recommend_all,
        recommend::fm_fit,
        recommend::fm_predict,
        recommend::lightgcn_fit,
        recommend::nmf_fit,
        recommend::tfidf_cosine_similarity,
        lightfm::lightfm_fit,
        // Sparse, graph, and low-rank recommenders
        knn_recommend::itemknn_top_k,
        knn_recommend::itemknn_gram_top_k,
        knn_recommend::itemknn_recommend_items,
        knn_recommend::itemknn_similar_items,
        knn_recommend::itemknn_similar_items_batch,
        knn_recommend::itemknn_score_candidates,
        knn_recommend::userknn_top_k,
        knn_recommend::userknn_gram_top_k,
        knn_recommend::userknn_recommend_items,
        graph_recommend::rp3beta_fit,
        graph_recommend::rp3beta_recommend_items,
        graph_recommend::rp3beta_recommend_batch,
        graph_recommend::rp3beta_similar_items,
        graph_recommend::rp3beta_similar_items_batch,
        graph_recommend::rp3beta_score_candidates,
        linear_recommend::elsa_fit,
        linear_recommend::elsa_recommend_items,
        linear_recommend::elsa_recommend_batch,
        linear_recommend::elsa_similar_items,
        linear_recommend::elsa_similar_items_batch,
        linear_recommend::elsa_score_candidates,
        linear_recommend::sansa_fit,
        linear_recommend::sansa_recommend_items,
        linear_recommend::sansa_recommend_batch,
        linear_recommend::sansa_similar_items,
        linear_recommend::sansa_similar_items_batch,
        linear_recommend::sansa_score_candidates,
        graph_recommend::gfcf_fit,
        graph_recommend::gfcf_recommend_items,
        graph_recommend::gfcf_recommend_batch,
        graph_recommend::gfcf_similar_items,
        graph_recommend::gfcf_similar_items_batch,
        graph_recommend::gfcf_score_candidates,
        // Sparse typed priors & score attribution
        graph_prior::blend_csr_graphs,
        graph_prior::explain_csr_score,
        graph_prior::explain_dense_ease_score,
        graph_prior::explain_factor_score,
        graph_prior::recommend_from_items_csr,
        // Sequential & next-item models
        sequential::fpmc_fit,
        sequential::sasrec_fit,
        sequential::sasrec_predict,
        sequential::sasrec_fit_model,
        sequential::bert4rec_fit,
        sequential::bert4rec_predict,
        sequential::bert4rec_fit_model,
        sequential::gru4rec_fit_model,
        next_item::transition_fit_model,
        // CoVisitation & RQ-KMeans
        covisit::covisit_fit_model,
        rq_kmeans::rq_kmeans_fit,
        rq_kmeans::to_prefix_tokens,
        // ONNX export
        onnx::onnx_export_mf,
        onnx::onnx_export_linear,
        onnx::onnx_export_elsa,
        onnx::onnx_export_sansa,
        onnx::onnx_export_gfcf,
        onnx::onnx_export_fm,
        onnx::onnx_export_fpmc,
        onnx::onnx_export_pca,
        // Evaluation
        evaluation::ndcg_at_k,
        evaluation::precision_at_k,
        evaluation::recall_at_k,
        evaluation::hit_rate_at_k,
        evaluation::metrics_batch,
        evaluation::leave_one_out,
        evaluation::train_test_split,
        evaluation::pipeline_batch_recommend,
        evaluation::cross_validate_als,
        evaluation::cross_validate_generic,
        // Embeddings & MIPS/RRF
        embed::pca_fit,
        embed::pca_transform,
        embed::nn_descent_build,
        embed::pacmap_fit,
        embed::align_embeddings_fit,
        embed::blend_embeddings,
        embed::mips_to_cosine_items,
        embed::mips_to_cosine_queries,
        embed::l2_normalize_rows,
        embed::rrf_fuse,
    );

    Ok(())
}
