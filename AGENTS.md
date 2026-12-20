# rusket Agent Guidelines

## Project Overview
`rusket` is a high-performance library for association rule mining, recommender systems, and embeddings. It is organized as a **2-crate Cargo workspace**:
- **`crates/rusket`** — pure-Rust core crate (no Python/PyO3 dependencies, no global allocator, published to crates.io).
- **`crates/rusket-py`** — thin PyO3 + maturin extension module (`rusket._rusket`) with Arrow PyCapsule zero-copy bridging and optional `mimalloc` (`fast-allocator`).
- **`rusket/`** — Python 3.10+ public API with PEP 562 lazy imports and zero required runtime dependencies.

## Critical Rules

### Always Use `uv`
- **All Python commands MUST use `uv run`** — never use `.venv/bin/python` or bare `python`.
- Tests: `uv run pytest tests/ -x -q`
- Linting: `uv run ruff check rusket/ tests/ examples/`
- Type checking: `uv run basedpyright`
- Smoke test: `uv run python -c "import rusket; print('rusket imported successfully')"`

### Build Workflow
1. `cargo check` — fast check for the pure-Rust core crate (`default-members = ["crates/rusket"]`).
2. `cargo test` — run Rust unit & property tests.
3. `uv run maturin develop --release` — build optimized PyO3 extension (`crates/rusket-py`) and inject it into `.venv`.

### Pre-Commit Checklist
1. `cargo check` and `cargo test` — no Rust errors or failing tests.
2. `uv run maturin develop --release` — build extension (when Rust bindings or core changed).
3. `uv run pytest tests/ -x -q` — Python test suite passes.
4. `uv run ruff check rusket/ tests/ examples/` — lint passes.
5. `uv run basedpyright` — type checking passes.

### General Development Guidelines
- **File Size Limit**: Keep files focused and under 1000 lines where practical.
- **Branching**: This project operates **exclusively on the `main` branch**. Do not create feature branches. All commits and pushes go directly to `main`.
- **Temporary / scratch files**: Never drop throwaway files in the repo root or tracked directories. Use `.temp/` (in `.gitignore`).

## Main-Branch Workflow & Releasing

Version bumps must stay synchronized across:
- `Cargo.toml` (`[workspace.package] version`)
- `pyproject.toml` (`[project] version`)

Steps:
1. Bump version in `Cargo.toml` and `pyproject.toml`.
2. Commit: `git commit -am "release: vX.Y.Z"`
3. Push: `git push origin main`
   The `CI` workflow (`.github/workflows/ci.yml`) automatically builds wheels/sdist, publishes to PyPI and crates.io, pushes the `vX.Y.Z` tag, and creates the GitHub Release when `vX.Y.Z` does not exist yet.

### One-Time crates.io Trusted Publisher Bootstrap
Before automated crates.io publishing in `ci.yml` can succeed for the very first time:
1. Run an initial manual publish to claim the crate name on crates.io (with an existing API token):
   ```bash
   cargo publish -p rusket --dry-run
   cargo publish -p rusket
   ```
2. On [crates.io](https://crates.io/crates/rusket/settings), configure a **Trusted Publisher** (GitHub Actions OIDC):
   - **Repository**: `bmsuisse/rusket`
   - **Workflow filename**: `ci.yml`
   - **Environment name**: `crates-io`
3. Create the matching GitHub environment `crates-io` in repository settings (Settings → Environments) if it does not already exist.
4. Subsequent `v*` tag pushes will publish `rusket` automatically via OIDC without needing a long-lived `CARGO_REGISTRY_TOKEN` secret.

### Commit Convention
Use [Conventional Commits](https://www.conventionalcommits.org/) for `git-cliff` changelog generation:
`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `ci:`, `chore:`, `release:`.

## Class Hierarchy & API Conventions

```text
BaseModel (ABC)
├── Miner ─── FPGrowth, Eclat, FIN, NegFIN, LCM (+ RuleMinerMixin)
│             PrefixSpan, HUPM (specialized miners)
├── ImplicitRecommender ─── ALS, eALS, BPR, EASE, RP3Beta, ELSA, SANSA, GFCF,
│                           ItemKNN, UserKNN, SVD, LightGCN, NMF
├── SequentialRecommender ─── FPMC, SASRec, BERT4Rec
└── FM (standalone, uses explicit feature matrices)
```

| Convention | Rule |
|---|---|
| `from_transactions(data, transaction_col, item_col, verbose, **kwargs)` | Class method on miners and recommenders. Does NOT auto-fit recommenders — chain `.fit()`. |
| `from_pandas()`, `from_polars()`, `from_spark()`, `from_arrow()` | Aliases delegating to `from_transactions()`. |
| `verbose: int` | `0` = silent, `1+` = progress. Never use `bool`. |
| `seed: int` | Random seed parameter. Never use `random_state`. |
| `fitted: bool` | Set to `True` after `.fit()` or `.mine()`. |
| `export_item_factors()` / `export_user_factors()` | Standard factor export methods on `ImplicitRecommender` subclasses. |
| `timestamp_col` | Timestamp column parameter on `SequentialRecommender` (`FPMC`, `SASRec`, `BERT4Rec`). |
| Docstrings | NumPy-style (`Parameters`, `Returns`, `Raises`). |

## Documentation & Generation Commands
- **API Reference**: `uv run python scripts/gen_api_reference.py` → `docs/api-reference.md`
- **LLM context**: `uv run python scripts/gen_llm_txt.py` → `llm.txt` and `docs/llm.txt`
- **Docs site**: Built with **Zensical** (`zensical.toml`), deployed to `gh-pages` via `.github/workflows/docs.yml` (never commit `site/`).
- **All repo references** must use `bmsuisse/rusket`.
