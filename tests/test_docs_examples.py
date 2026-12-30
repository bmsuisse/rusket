"""Verify that Python code examples in README.md, docs/*.md, and examples/*.py work."""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
EXAMPLES_DIR = REPO_ROOT / "examples"

_FENCE_RE = re.compile(r"^```(?:python|py)\b[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)

# Files whose snippets exclusively illustrate external infrastructure (Spark, Databricks,
# external vector DBs, 1B-row datasets, or external DB/Parquet files). Every block in
# these files is still AST syntax-checked.
_EXTERNAL_ONLY_DOCS = frozenset(
    {
        "1b-challenge.md",
        "databricks_cookbook.md",
        "spark.md",
        "streaming.md",
        "vectordb.md",
    }
)

# Tokens identifying individual blocks that require external data, cloud storage,
# Spark clusters, or optional third-party services not installed in CI.
_EXTERNAL_BLOCK_MARKERS = (
    "pyspark",
    "spark.",
    "spark_df",
    "spark_session",
    "display(",
    "s3://",
    ".parquet",
    ".duckdb",
    "data/ml-1b",
    "mmap_indices",
    "your_n_items",
    "lancedb",
    "qdrant_client",
    "meilisearch",
    "psycopg2",
    "chromadb",
    "weaviate",
    "fastapi",
    "sentence_transformers",
    "networkx",
    "OnnxSession",
    "saveAsTable",
    'format="spark"',
    "pg_conn",
    "faiss",
    "http://localhost",
)


def _doc_files() -> list[Path]:
    files = [REPO_ROOT / "README.md"]
    if DOCS_DIR.is_dir():
        files.extend(sorted(p for p in DOCS_DIR.glob("*.md") if p.name not in {"api-reference.md", "changelog.md"}))
    return [p for p in files if p.is_file()]


def _extract_python_blocks(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    blocks: list[tuple[int, str]] = []
    for match in _FENCE_RE.finditer(text):
        line_no = text[: match.start()].count("\n") + 1
        blocks.append((line_no, match.group(1)))
    return blocks


def _is_external_block(path: Path, code: str) -> bool:
    if path.name in _EXTERNAL_ONLY_DOCS:
        return True
    if "# test: skip" in code:
        return True
    return any(marker in code for marker in _EXTERNAL_BLOCK_MARKERS)


@pytest.mark.parametrize("doc_path", _doc_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_doc_python_blocks_valid_and_runnable(
    doc_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Syntax-check all Python doc blocks and execute all self-contained offline blocks."""
    blocks = _extract_python_blocks(doc_path)
    if not blocks:
        return

    monkeypatch.setenv("PLOTLY_RENDERER", "json")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)

    prev_mlflow_uri: str | None = None
    try:
        import mlflow

        prev_mlflow_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    except Exception:
        pass

    ns: dict[str, Any] = {}
    try:
        for idx, (line_no, code) in enumerate(blocks, start=1):
            # Every Python block in docs must at least parse as valid Python syntax.
            ast.parse(code, filename=f"{doc_path.name}:L{line_no}")

            if _is_external_block(doc_path, code):
                continue

            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    exec(compile(code, f"{doc_path.name}:L{line_no}", "exec"), ns)
            except Exception as exc:
                pytest.fail(
                    f"Doc snippet failed in {doc_path.relative_to(REPO_ROOT)} "
                    f"(block #{idx}, line {line_no}): {type(exc).__name__}: {exc}\n\n{code}"
                )
    finally:
        # Ensure MLflow autologging / tracking URI from docs/mlops.md or docs/cookbook.md
        # never leaks into subsequent tests.
        try:
            import rusket

            rusket.mlflow.autolog(disable=True)
        except Exception:
            pass
        if prev_mlflow_uri is not None:
            try:
                import mlflow

                mlflow.set_tracking_uri(prev_mlflow_uri)
            except Exception:
                pass


def test_examples_and_cookbook_valid_syntax() -> None:
    """Every script in examples/*.py and docs/cookbook.py must parse cleanly."""
    scripts = [DOCS_DIR / "cookbook.py"] + sorted(EXAMPLES_DIR.glob("*.py"))
    for script in scripts:
        if script.is_file():
            ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


@pytest.mark.parametrize(
    "script_rel",
    [
        "examples/01_getting_started.py",
        "examples/03_polars_input.py",
        "examples/04_sparse_input.py",
        "examples/06_recommender_hybrid.py",
        "examples/16_duckdb_integration.py",
        "examples/17_next_item_prediction.py",
        "examples/18_sota_covisit_lightfm_sid.py",
    ],
)
def test_offline_example_scripts_run(script_rel: str, tmp_path: Path) -> None:
    """Fast self-contained offline example scripts execute without error."""
    script = REPO_ROOT / script_rel
    env = os.environ.copy()
    env["PLOTLY_RENDERER"] = "json"
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{script_rel} failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
