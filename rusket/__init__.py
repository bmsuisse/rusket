"""rusket — High-performance market basket analysis and recommender systems in Rust."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._internal._config import (
    _auto_detect_cuda,
    disable_cuda,
    disable_gpu,
    enable_cuda,
    enable_gpu,
    is_cuda_enabled,
    is_gpu_enabled,
)
from ._shims import install as _install_legacy_shims

if TYPE_CHECKING:
    from . import viz
    from ._internal.analytics import customer_saturation, find_substitutes
    from ._internal.similarity import similar_items
    from ._rusket import Table
    from .evaluation.metrics import coverage_at_k, evaluate, evaluate_next_item, novelty_at_k
    from .evaluation.model_selection import (
        CrossValidationResult,
        OptunaSearchSpace,
        chronological_split,
        cross_validate,
        group_temporal_split,
        leave_one_out_split,
        optuna_optimize,
        train_test_split,
        user_stratified_split,
    )
    from .evaluation.pipeline import Pipeline
    from .export import mlflow
    from .export.alignment import (
        EmbeddingAligner,
        align_embeddings,
        blend_embeddings,
        l2_normalize_rows,
        mips_to_cosine_items,
        mips_to_cosine_queries,
        rrf_fuse,
    )
    from .export.ann import ApproximateNearestNeighbors
    from .export.factors import export_item_factors, export_user_factors
    from .export.faiss_ann import FAISSIndex, build_faiss_index
    from .export.hybrid_embedding import HybridEmbeddingIndex, fuse_embeddings
    from .export.meilisearch import (
        MeilisearchRetriever,
        export_meilisearch,
        export_meilisearch_dual_cf,
        export_meilisearch_multi,
    )
    from .export.onnx import OnnxSession, export_onnx
    from .export.semantic_ids import RQKMeans, SemanticIDTokenizer
    from .export.vector_export import export_multi_vectors, export_vectors
    from .integrations.cuda import check_cuda_available
    from .integrations.cuda import check_cuda_available as check_gpu_available
    from .miners.association_rules import association_rules
    from .miners.eclat import Eclat, eclat
    from .miners.fin import FIN
    from .miners.fpgrowth import FPGrowth, fpgrowth
    from .miners.hupm import HUPM, hupm, mine_hupm
    from .miners.lcm import LCM
    from .miners.mine import mine
    from .miners.negfin import NegFIN
    from .miners.prefixspan import PrefixSpan, prefixspan, sequences_from_event_log
    from .miners.streaming import FPMiner, mine_duckdb, mine_spark
    from .miners.transactions import (
        from_arrow,
        from_pandas,
        from_polars,
        from_ratings,
        from_spark,
        from_transactions,
        from_transactions_csr,
    )
    from .model import BaseModel, load_model
    from .recommenders.als import ALS, eALS
    from .recommenders.bpr import BPR
    from .recommenders.content_based import ContentBased
    from .recommenders.covisit import CoVisitation
    from .recommenders.ease import EASE
    from .recommenders.elsa import ELSA
    from .recommenders.fm import FM
    from .recommenders.gfcf import GFCF
    from .recommenders.graph_prior import (
        FactorContribution,
        FactorExplanation,
        ItemContribution,
        ScoreExplanation,
        SparsePrior,
    )
    from .recommenders.hybrid import HybridRecommender
    from .recommenders.item_knn import ItemKNN
    from .recommenders.lightfm import LightFM
    from .recommenders.lightgcn import LightGCN
    from .recommenders.nmf import NMF
    from .recommenders.popularity import PopularityRecommender
    from .recommenders.recommend import NextBestAction, Recommender, score_potential
    from .recommenders.rp3beta import RP3Beta
    from .recommenders.rp3beta import RP3Beta as RP3beta
    from .recommenders.rules import RuleBasedRecommender
    from .recommenders.sansa import SANSA
    from .recommenders.svd import SVD
    from .recommenders.user_knn import UserKNN
    from .sequential.bert4rec import BERT4Rec
    from .sequential.fpmc import FPMC
    from .sequential.gru4rec import GRU4Rec
    from .sequential.sasrec import SASRec
    from .sequential.transition import NextItemTransition
    from .viz.incremental_pca import IncrementalPCA
    from .viz.pacmap import PaCMAP, pacmap, pacmap2, pacmap3
    from .viz.pca import PCA, pca, pca2, pca3
    from .viz.plots import to_networkx, to_networkxr

__all__ = [
    "fpgrowth",
    "FPGrowth",
    "eclat",
    "Eclat",
    "FIN",
    "NegFIN",
    "LCM",
    "mine",
    "mine_duckdb",
    "mine_spark",
    "association_rules",
    "from_ratings",
    "from_transactions",
    "from_transactions_csr",
    "from_pandas",
    "from_polars",
    "from_spark",
    "from_arrow",
    "FPMiner",
    "BaseModel",
    "load_model",
    "Table",
    "ALS",
    "eALS",
    "BPR",
    "CoVisitation",
    "EASE",
    "RP3Beta",
    "RP3beta",
    "ELSA",
    "SANSA",
    "GFCF",
    "ItemKNN",
    "UserKNN",
    "FPMC",
    "FM",
    "SVD",
    "LightFM",
    "LightGCN",
    "SemanticIDTokenizer",
    "RQKMeans",
    "export_onnx",
    "OnnxSession",
    "SASRec",
    "BERT4Rec",
    "GRU4Rec",
    "NextItemTransition",
    "prefixspan",
    "PrefixSpan",
    "sequences_from_event_log",
    "hupm",
    "HUPM",
    "mine_hupm",
    "similar_items",
    "Recommender",
    "NextBestAction",
    "score_potential",
    "find_substitutes",
    "customer_saturation",
    "export_item_factors",
    "export_user_factors",
    "viz",
    "evaluate",
    "evaluate_next_item",
    "coverage_at_k",
    "novelty_at_k",
    "train_test_split",
    "leave_one_out_split",
    "chronological_split",
    "group_temporal_split",
    "user_stratified_split",
    "cross_validate",
    "optuna_optimize",
    "CrossValidationResult",
    "OptunaSearchSpace",
    "PCA",
    "pca",
    "pca2",
    "pca3",
    "IncrementalPCA",
    "PopularityRecommender",
    "ContentBased",
    "HybridRecommender",
    "HybridEmbeddingIndex",
    "fuse_embeddings",
    "NMF",
    "Pipeline",
    "to_networkx",
    "to_networkxr",
    "ApproximateNearestNeighbors",
    "PaCMAP",
    "pacmap",
    "pacmap2",
    "pacmap3",
    "mlflow",
    "RuleBasedRecommender",
    "FAISSIndex",
    "build_faiss_index",
    "export_vectors",
    "export_multi_vectors",
    "export_meilisearch",
    "export_meilisearch_multi",
    "export_meilisearch_dual_cf",
    "MeilisearchRetriever",
    "EmbeddingAligner",
    "align_embeddings",
    "blend_embeddings",
    "mips_to_cosine_items",
    "mips_to_cosine_queries",
    "l2_normalize_rows",
    "rrf_fuse",
    "SparsePrior",
    "ScoreExplanation",
    "ItemContribution",
    "FactorExplanation",
    "FactorContribution",
    # CUDA API (primary)
    "check_cuda_available",
    "enable_cuda",
    "disable_cuda",
    "is_cuda_enabled",
    # Backward compat (GPU aliases)
    "check_gpu_available",
    "enable_gpu",
    "disable_gpu",
    "is_gpu_enabled",
]

# Mapping: exported name -> (relative module path, attribute name | None for module itself)
_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    # Arrow bridge
    "Table": ("._rusket", "Table"),
    # Internal analytics & similarity
    "customer_saturation": ("._internal.analytics", "customer_saturation"),
    "find_substitutes": ("._internal.analytics", "find_substitutes"),
    "similar_items": ("._internal.similarity", "similar_items"),
    # Evaluation
    "coverage_at_k": (".evaluation.metrics", "coverage_at_k"),
    "evaluate": (".evaluation.metrics", "evaluate"),
    "evaluate_next_item": (".evaluation.metrics", "evaluate_next_item"),
    "novelty_at_k": (".evaluation.metrics", "novelty_at_k"),
    "CrossValidationResult": (".evaluation.model_selection", "CrossValidationResult"),
    "OptunaSearchSpace": (".evaluation.model_selection", "OptunaSearchSpace"),
    "chronological_split": (".evaluation.model_selection", "chronological_split"),
    "cross_validate": (".evaluation.model_selection", "cross_validate"),
    "group_temporal_split": (".evaluation.model_selection", "group_temporal_split"),
    "leave_one_out_split": (".evaluation.model_selection", "leave_one_out_split"),
    "optuna_optimize": (".evaluation.model_selection", "optuna_optimize"),
    "train_test_split": (".evaluation.model_selection", "train_test_split"),
    "user_stratified_split": (".evaluation.model_selection", "user_stratified_split"),
    "Pipeline": (".evaluation.pipeline", "Pipeline"),
    # Export
    "mlflow": (".export.mlflow", None),
    "ApproximateNearestNeighbors": (".export.ann", "ApproximateNearestNeighbors"),
    "export_item_factors": (".export.factors", "export_item_factors"),
    "export_user_factors": (".export.factors", "export_user_factors"),
    "HybridEmbeddingIndex": (".export.hybrid_embedding", "HybridEmbeddingIndex"),
    "fuse_embeddings": (".export.hybrid_embedding", "fuse_embeddings"),
    "export_onnx": (".export.onnx", "export_onnx"),
    "OnnxSession": (".export.onnx", "OnnxSession"),
    "SemanticIDTokenizer": (".export.semantic_ids", "SemanticIDTokenizer"),
    "RQKMeans": (".export.semantic_ids", "RQKMeans"),
    "FAISSIndex": (".export.faiss_ann", "FAISSIndex"),
    "build_faiss_index": (".export.faiss_ann", "build_faiss_index"),
    "export_vectors": (".export.vector_export", "export_vectors"),
    "export_multi_vectors": (".export.vector_export", "export_multi_vectors"),
    "export_meilisearch": (".export.meilisearch", "export_meilisearch"),
    "export_meilisearch_multi": (".export.meilisearch", "export_meilisearch_multi"),
    "export_meilisearch_dual_cf": (".export.meilisearch", "export_meilisearch_dual_cf"),
    "MeilisearchRetriever": (".export.meilisearch", "MeilisearchRetriever"),
    "EmbeddingAligner": (".export.alignment", "EmbeddingAligner"),
    "align_embeddings": (".export.alignment", "align_embeddings"),
    "blend_embeddings": (".export.alignment", "blend_embeddings"),
    "mips_to_cosine_items": (".export.alignment", "mips_to_cosine_items"),
    "mips_to_cosine_queries": (".export.alignment", "mips_to_cosine_queries"),
    "l2_normalize_rows": (".export.alignment", "l2_normalize_rows"),
    "rrf_fuse": (".export.alignment", "rrf_fuse"),
    # Integrations
    "check_cuda_available": (".integrations.cuda", "check_cuda_available"),
    "check_gpu_available": (".integrations.cuda", "check_cuda_available"),
    # Miners
    "association_rules": (".miners.association_rules", "association_rules"),
    "Eclat": (".miners.eclat", "Eclat"),
    "eclat": (".miners.eclat", "eclat"),
    "FIN": (".miners.fin", "FIN"),
    "FPGrowth": (".miners.fpgrowth", "FPGrowth"),
    "fpgrowth": (".miners.fpgrowth", "fpgrowth"),
    "HUPM": (".miners.hupm", "HUPM"),
    "hupm": (".miners.hupm", "hupm"),
    "mine_hupm": (".miners.hupm", "mine_hupm"),
    "LCM": (".miners.lcm", "LCM"),
    "mine": (".miners.mine", "mine"),
    "NegFIN": (".miners.negfin", "NegFIN"),
    "PrefixSpan": (".miners.prefixspan", "PrefixSpan"),
    "prefixspan": (".miners.prefixspan", "prefixspan"),
    "sequences_from_event_log": (".miners.prefixspan", "sequences_from_event_log"),
    "FPMiner": (".miners.streaming", "FPMiner"),
    "mine_duckdb": (".miners.streaming", "mine_duckdb"),
    "mine_spark": (".miners.streaming", "mine_spark"),
    "from_arrow": (".miners.transactions", "from_arrow"),
    "from_pandas": (".miners.transactions", "from_pandas"),
    "from_polars": (".miners.transactions", "from_polars"),
    "from_ratings": (".miners.transactions", "from_ratings"),
    "from_spark": (".miners.transactions", "from_spark"),
    "from_transactions": (".miners.transactions", "from_transactions"),
    "from_transactions_csr": (".miners.transactions", "from_transactions_csr"),
    # Model base
    "BaseModel": (".model", "BaseModel"),
    "load_model": (".model", "load_model"),
    # Recommenders
    "ALS": (".recommenders.als", "ALS"),
    "eALS": (".recommenders.als", "eALS"),
    "BPR": (".recommenders.bpr", "BPR"),
    "ContentBased": (".recommenders.content_based", "ContentBased"),
    "CoVisitation": (".recommenders.covisit", "CoVisitation"),
    "EASE": (".recommenders.ease", "EASE"),
    "ELSA": (".recommenders.elsa", "ELSA"),
    "FM": (".recommenders.fm", "FM"),
    "GFCF": (".recommenders.gfcf", "GFCF"),
    "SparsePrior": (".recommenders.graph_prior", "SparsePrior"),
    "ScoreExplanation": (".recommenders.graph_prior", "ScoreExplanation"),
    "ItemContribution": (".recommenders.graph_prior", "ItemContribution"),
    "FactorExplanation": (".recommenders.graph_prior", "FactorExplanation"),
    "FactorContribution": (".recommenders.graph_prior", "FactorContribution"),
    "HybridRecommender": (".recommenders.hybrid", "HybridRecommender"),
    "ItemKNN": (".recommenders.item_knn", "ItemKNN"),
    "LightFM": (".recommenders.lightfm", "LightFM"),
    "LightGCN": (".recommenders.lightgcn", "LightGCN"),
    "NMF": (".recommenders.nmf", "NMF"),
    "PopularityRecommender": (".recommenders.popularity", "PopularityRecommender"),
    "NextBestAction": (".recommenders.recommend", "NextBestAction"),
    "Recommender": (".recommenders.recommend", "Recommender"),
    "RP3Beta": (".recommenders.rp3beta", "RP3Beta"),
    "RP3beta": (".recommenders.rp3beta", "RP3Beta"),
    "score_potential": (".recommenders.recommend", "score_potential"),
    "RuleBasedRecommender": (".recommenders.rules", "RuleBasedRecommender"),
    "SANSA": (".recommenders.sansa", "SANSA"),
    "SVD": (".recommenders.svd", "SVD"),
    "UserKNN": (".recommenders.user_knn", "UserKNN"),
    # Sequential
    "BERT4Rec": (".sequential.bert4rec", "BERT4Rec"),
    "FPMC": (".sequential.fpmc", "FPMC"),
    "GRU4Rec": (".sequential.gru4rec", "GRU4Rec"),
    "NextItemTransition": (".sequential.transition", "NextItemTransition"),
    "SASRec": (".sequential.sasrec", "SASRec"),
    # Viz
    "viz": (".viz", None),
    "IncrementalPCA": (".viz.incremental_pca", "IncrementalPCA"),
    "PaCMAP": (".viz.pacmap", "PaCMAP"),
    "pacmap": (".viz.pacmap", "pacmap"),
    "pacmap2": (".viz.pacmap", "pacmap2"),
    "pacmap3": (".viz.pacmap", "pacmap3"),
    "PCA": (".viz.pca", "PCA"),
    "pca": (".viz.pca", "pca"),
    "pca2": (".viz.pca", "pca2"),
    "pca3": (".viz.pca", "pca3"),
    "to_networkx": (".viz.plots", "to_networkx"),
    "to_networkxr": (".viz.plots", "to_networkxr"),
}


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute loader — keeps ``import rusket`` fast and dependency-free."""
    entry = _LAZY_IMPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module 'rusket' has no attribute {name!r}")
    mod_path, attr = entry
    mod = importlib.import_module(mod_path, package=__name__)
    obj = mod if attr is None else getattr(mod, attr)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(__all__)


# Auto-detect CUDA on import (find_spec only; never imports cupy/torch)
_auto_detect_cuda()

# Install backward-compatibility aliases for old top-level module paths.
# Runs AFTER _LAZY_IMPORTS is defined so colliding public symbols are never overwritten.
_install_legacy_shims()
