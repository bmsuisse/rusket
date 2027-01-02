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
    "check_cuda_available",
    "enable_cuda",
    "disable_cuda",
    "is_cuda_enabled",
    "check_gpu_available",
    "enable_gpu",
    "disable_gpu",
    "is_gpu_enabled",
]

_LAZY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("._rusket", ("Table",)),
    ("._internal.analytics", ("customer_saturation", "find_substitutes")),
    ("._internal.similarity", ("similar_items",)),
    (".evaluation.metrics", ("coverage_at_k", "evaluate", "evaluate_next_item", "novelty_at_k")),
    (
        ".evaluation.model_selection",
        (
            "CrossValidationResult",
            "OptunaSearchSpace",
            "chronological_split",
            "cross_validate",
            "group_temporal_split",
            "leave_one_out_split",
            "optuna_optimize",
            "train_test_split",
            "user_stratified_split",
        ),
    ),
    (".evaluation.pipeline", ("Pipeline",)),
    (".export.ann", ("ApproximateNearestNeighbors",)),
    (".export.factors", ("export_item_factors", "export_user_factors")),
    (".export.hybrid_embedding", ("HybridEmbeddingIndex", "fuse_embeddings")),
    (".export.onnx", ("export_onnx", "OnnxSession")),
    (".export.semantic_ids", ("SemanticIDTokenizer", "RQKMeans")),
    (".export.faiss_ann", ("FAISSIndex", "build_faiss_index")),
    (".export.vector_export", ("export_vectors", "export_multi_vectors")),
    (
        ".export.meilisearch",
        ("export_meilisearch", "export_meilisearch_multi", "export_meilisearch_dual_cf", "MeilisearchRetriever"),
    ),
    (
        ".export.alignment",
        (
            "EmbeddingAligner",
            "align_embeddings",
            "blend_embeddings",
            "mips_to_cosine_items",
            "mips_to_cosine_queries",
            "l2_normalize_rows",
            "rrf_fuse",
        ),
    ),
    (".integrations.cuda", ("check_cuda_available",)),
    (".miners.association_rules", ("association_rules",)),
    (".miners.eclat", ("Eclat", "eclat")),
    (".miners.fin", ("FIN",)),
    (".miners.fpgrowth", ("FPGrowth", "fpgrowth")),
    (".miners.hupm", ("HUPM", "hupm", "mine_hupm")),
    (".miners.lcm", ("LCM",)),
    (".miners.mine", ("mine",)),
    (".miners.negfin", ("NegFIN",)),
    (".miners.prefixspan", ("PrefixSpan", "prefixspan", "sequences_from_event_log")),
    (".miners.streaming", ("FPMiner", "mine_duckdb", "mine_spark")),
    (
        ".miners.transactions",
        (
            "from_arrow",
            "from_pandas",
            "from_polars",
            "from_ratings",
            "from_spark",
            "from_transactions",
            "from_transactions_csr",
        ),
    ),
    (".model", ("BaseModel", "load_model")),
    (".recommenders.als", ("ALS", "eALS")),
    (".recommenders.bpr", ("BPR",)),
    (".recommenders.content_based", ("ContentBased",)),
    (".recommenders.covisit", ("CoVisitation",)),
    (".recommenders.ease", ("EASE",)),
    (".recommenders.elsa", ("ELSA",)),
    (".recommenders.fm", ("FM",)),
    (".recommenders.gfcf", ("GFCF",)),
    (
        ".recommenders.graph_prior",
        ("SparsePrior", "ScoreExplanation", "ItemContribution", "FactorExplanation", "FactorContribution"),
    ),
    (".recommenders.hybrid", ("HybridRecommender",)),
    (".recommenders.item_knn", ("ItemKNN",)),
    (".recommenders.lightfm", ("LightFM",)),
    (".recommenders.lightgcn", ("LightGCN",)),
    (".recommenders.nmf", ("NMF",)),
    (".recommenders.popularity", ("PopularityRecommender",)),
    (".recommenders.recommend", ("NextBestAction", "Recommender", "score_potential")),
    (".recommenders.rp3beta", ("RP3Beta",)),
    (".recommenders.rules", ("RuleBasedRecommender",)),
    (".recommenders.sansa", ("SANSA",)),
    (".recommenders.svd", ("SVD",)),
    (".recommenders.user_knn", ("UserKNN",)),
    (".sequential.bert4rec", ("BERT4Rec",)),
    (".sequential.fpmc", ("FPMC",)),
    (".sequential.gru4rec", ("GRU4Rec",)),
    (".sequential.transition", ("NextItemTransition",)),
    (".sequential.sasrec", ("SASRec",)),
    (".viz.incremental_pca", ("IncrementalPCA",)),
    (".viz.pacmap", ("PaCMAP", "pacmap", "pacmap2", "pacmap3")),
    (".viz.pca", ("PCA", "pca", "pca2", "pca3")),
    (".viz.plots", ("to_networkx", "to_networkxr")),
)

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    **{attr: (mod, attr) for mod, attrs in _LAZY_GROUPS for attr in attrs},
    "mlflow": (".export.mlflow", None),
    "viz": (".viz", None),
    "check_gpu_available": (".integrations.cuda", "check_cuda_available"),
    "RP3beta": (".recommenders.rp3beta", "RP3Beta"),
}


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute loader — keeps ``import rusket`` fast and dependency-free."""
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'rusket' has no attribute {name!r}")
    mod_path, attr = target
    mod = importlib.import_module(mod_path, package=__name__)
    val = mod if attr is None else getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)


_auto_detect_cuda()
_install_legacy_shims()
