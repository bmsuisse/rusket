"""Verify parity between runtime `rusket._rusket` exports and `rusket/_rusket.pyi` stubs."""

from __future__ import annotations

import ast
from pathlib import Path

import rusket._rusket as _rust


def _stub_public_names() -> set[str]:
    stub_path = Path(_rust.__file__).resolve().parent / "_rusket.pyi"
    if not stub_path.exists():
        stub_path = Path(__file__).resolve().parent.parent / "rusket" / "_rusket.pyi"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    names.add(target.id)
    return names


def _runtime_public_names() -> set[str]:
    return {name for name in dir(_rust) if not name.startswith("_")}


def test_rusket_stub_matches_runtime() -> None:
    runtime = _runtime_public_names()
    stub = _stub_public_names()
    missing_in_stub = sorted(runtime - stub)
    extra_in_stub = sorted(stub - runtime)
    assert not missing_in_stub, f"Missing in rusket/_rusket.pyi: {missing_in_stub}"
    assert not extra_in_stub, f"Extra in rusket/_rusket.pyi (not in runtime): {extra_in_stub}"
