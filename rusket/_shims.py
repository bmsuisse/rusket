"""Consolidated backward-compatibility import table.

Replaces the many one-file-per-module shims that used to live directly
under ``rusket/`` (each doing ``sys.modules[__name__] = importlib.import_module(...)``).
This module holds the same old-name -> canonical-module-path mapping in a
single table and installs it into :data:`sys.modules` once, from
``rusket/__init__.py``, so that e.g. ``import rusket.als`` keeps resolving
to ``rusket.recommenders.als`` with identical behavior.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

_SUBPACKAGE_SHIMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "rusket._internal",
        (
            "_config",
            "_compat",
            "_dependencies",
            "_core",
            "_validation",
            "_embedding_mixin",
            "_type_utils",
            "analytics",
            "similarity",
            "typing",
        ),
    ),
    (
        "rusket.recommenders",
        (
            "als",
            "bpr",
            "content_based",
            "ease",
            "fm",
            "hybrid",
            "item_knn",
            "lightgcn",
            "nmf",
            "popularity",
            "recommend",
            "rules",
            "svd",
            "user_knn",
        ),
    ),
    (
        "rusket.miners",
        (
            "association_rules",
            "eclat",
            "fin",
            "fpgrowth",
            "hupm",
            "lcm",
            "negfin",
            "prefixspan",
            "streaming",
            "transactions",
        ),
    ),
    ("rusket.sequential", ("bert4rec", "fpmc", "sasrec")),
    ("rusket.evaluation", ("model_selection", "optuna", "pipeline", "splitting")),
    ("rusket.export", ("ann", "faiss_ann", "hybrid_embedding", "vector_export")),
    ("rusket.integrations", ("cuda", "gpu", "grouped", "spark")),
    ("rusket.viz", ("incremental_pca",)),
)

LEGACY_MODULE_MAP: dict[str, str] = {name: f"{pkg}.{name}" for pkg, names in _SUBPACKAGE_SHIMS for name in names}


def install() -> None:
    """Register every legacy ``rusket.<old>`` name as an alias in ``sys.modules``.

    Also sets each old name as an attribute of the ``rusket`` package so
    that ``rusket.<old>`` resolves even without an explicit
    ``import rusket.<old>`` statement, matching the behavior of the
    individual shim files this replaces.

    A few old module basenames (e.g. ``association_rules``) collide with a
    same-named public function/class already exported from
    ``rusket/__init__.py``. In that case the existing package attribute
    (the function/class) takes precedence and is left untouched — only
    ``sys.modules['rusket.<old_name>']`` is registered, so
    ``import rusket.association_rules`` still resolves to the submodule
    while ``rusket.association_rules(...)`` keeps calling the function,
    exactly as before this consolidation.

    Most canonical targets (``rusket.recommenders.als`` and friends) are
    already imported eagerly by ``rusket/__init__.py`` itself, so aliasing
    them here is free. A handful (``integrations.spark``, ``integrations.cuda``,
    ``export.faiss_ann``, ``export.vector_export``, ``integrations.grouped``, …)
    are NOT imported by ``__init__.py`` on purpose, since they pull in heavy
    optional deps (pyspark, cupy/torch, faiss). For those we register an
    ``importlib.util.LazyLoader`` instead of importing them for real, so
    ``rusket.spark`` / ``import rusket.spark`` still resolve but the actual
    module body (and its heavy imports) only runs on first attribute access.
    """
    pkg = sys.modules.get("rusket")
    lazy_exports = set(getattr(pkg, "_LAZY_IMPORTS", ())) if pkg is not None else set()

    for old_name, canonical in LEGACY_MODULE_MAP.items():
        alias = f"rusket.{old_name}"
        if alias in sys.modules:
            continue

        loaded = sys.modules.get(canonical)
        if loaded is not None:
            sys.modules[alias] = loaded
            if pkg is not None and old_name not in pkg.__dict__ and old_name not in lazy_exports:
                setattr(pkg, old_name, loaded)
            continue

        try:
            spec = importlib.util.find_spec(canonical)
        except ModuleNotFoundError:
            continue
        if spec is None or spec.loader is None:
            continue

        spec.loader = importlib.util.LazyLoader(spec.loader)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        sys.modules.setdefault(canonical, mod)
        spec.loader.exec_module(mod)

        if pkg is not None and old_name not in pkg.__dict__ and old_name not in lazy_exports:
            setattr(pkg, old_name, mod)

        parent_name, _, leaf = canonical.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name) or importlib.import_module(parent_name)
            setattr(parent, leaf, mod)
