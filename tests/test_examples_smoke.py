"""Smoke tests verifying self-contained example scripts execute cleanly."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

EXAMPLES = [
    ("01_getting_started.py", []),
    ("03_polars_input.py", []),
    ("04_sparse_input.py", []),
    ("06_recommender_hybrid.py", []),
    ("09_online_retail_basket_analysis.py", ["--synthetic"]),
    ("10_online_retail_hupm_profit.py", ["--synthetic"]),
    ("11_instacart_recommender.py", ["--synthetic"]),
    ("14_lancedb_serving.py", []),
    ("15_time_aware_sequences.py", []),
    ("16_duckdb_integration.py", []),
    ("17_next_item_prediction.py", []),
    ("19_onnx_export_and_serving.py", []),
]


@pytest.mark.parametrize("script,args", EXAMPLES)
def test_example_runs(script: str, args: list[str]) -> None:
    path = REPO_ROOT / "examples" / script
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, str(path), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"{script} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
