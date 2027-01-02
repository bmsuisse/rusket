"""rusket.evaluation — metrics, splitting, and model selection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .metrics import MetricName, coverage_at_k, evaluate, novelty_at_k

__all__ = ["MetricName", "coverage_at_k", "evaluate", "novelty_at_k"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import metrics

        obj = getattr(metrics, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
