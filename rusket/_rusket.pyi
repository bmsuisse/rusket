from typing import Any

import numpy as np
import numpy.typing as npt

# ── Arrow PyCapsule bridge ──────────────────────────────────────────────────

class Table:
    @property
    def num_rows(self) -> int: ...
    @property
    def num_columns(self) -> int: ...
    @property
    def column_names(self) -> list[str]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_stream__(self, requested_schema: Any | None = None) -> Any: ...

def arrow_to_csr(
    stream_obj: Any,
    row_col: str,
    col_col: str,
    val_col: str | None = None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    list[str],
    list[str],
]: ...
def make_recommendations_table(
    user_ids: list[str],
    item_ids: list[str],
    scores: list[float],
) -> Table: ...

# ── Mining ──────────────────────────────────────────────────────────────────

def fpgrowth_from_dense(
    data: npt.NDArray[np.uint8] | Any, min_count: int, max_len: int | None = None
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def fpgrowth_from_csr(
    indptr: npt.NDArray[np.int32],
    indices: npt.NDArray[np.int32],
    n_items: int,
    min_count: int,
    max_len: int | None = None,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def eclat_from_dense(
    data: npt.NDArray[np.uint8] | Any, min_count: int, max_len: int | None = None
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def eclat_from_csr(
    indptr: npt.NDArray[np.int32],
    indices: npt.NDArray[np.int32],
    n_items: int,
    min_count: int,
    max_len: int | None = None,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def fin_from_dense(
    data: npt.NDArray[np.uint8] | Any, min_count: int, max_len: int | None = None
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def fin_from_csr(
    indptr: npt.NDArray[np.int32],
    indices: npt.NDArray[np.int32],
    n_items: int,
    min_count: int,
    max_len: int | None = None,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def negfin_from_dense(
    data: npt.NDArray[np.uint8] | Any, min_count: int, max_len: int | None = None
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def negfin_from_csr(
    indptr: npt.NDArray[np.int32],
    indices: npt.NDArray[np.int32],
    n_items: int,
    min_count: int,
    max_len: int | None = None,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def lcm_from_dense(
    data: npt.NDArray[np.uint8] | Any, min_count: int, max_len: int | None = None
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def lcm_from_csr(
    indptr: npt.NDArray[np.int32],
    indices: npt.NDArray[np.int32],
    n_items: int,
    min_count: int,
    max_len: int | None = None,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
def association_rules_inner(
    itemsets: list[list[int]],
    supports: list[float],
    num_itemsets: int,
    metric: str,
    min_threshold: float,
    support_only: bool,
    return_metrics: list[str],
) -> tuple[list[list[int]], list[list[int]], list[list[float]]]: ...
def hupm_mine_py(
    items_list: list[list[int]],
    utils_list: list[list[float]],
    min_utility: float,
    max_len: int | None = None,
) -> tuple[list[float], list[list[int]]]: ...
def prefixspan_mine_py(
    indptr: npt.NDArray[np.uintp],
    indices: npt.NDArray[np.uint32],
    min_count: int,
    max_len: int | None = None,
) -> tuple[list[int], list[list[int]]]: ...

class FPMiner:
    @property
    def n_rows(self) -> int: ...
    @property
    def n_items(self) -> int: ...
    @property
    def n_transactions(self) -> int: ...
    @property
    def max_ram_mb(self) -> int | None: ...
    def __init__(
        self,
        n_items: int,
        max_ram_mb: int | None = None,
        hint_n_transactions: int | None = None,
    ) -> None: ...
    def add_chunk(self, txn_ids: npt.NDArray[np.int64], item_ids: npt.NDArray[np.int32]) -> None: ...
    def add_arrow_stream(self, stream_obj: Any, txn_col: str, item_col: str) -> None: ...
    def mine_fpgrowth(
        self, min_support: float, max_len: int | None = None
    ) -> tuple[int, npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
    def mine_eclat(
        self, min_support: float, max_len: int | None = None
    ) -> tuple[int, npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
    def mine_fin(
        self, min_support: float, max_len: int | None = None
    ) -> tuple[int, npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
    def mine_negfin(
        self, min_support: float, max_len: int | None = None
    ) -> tuple[int, npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
    def mine_lcm(
        self, min_support: float, max_len: int | None = None
    ) -> tuple[int, npt.NDArray[np.uint64], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]: ...
    def reset(self) -> None: ...

# ── Recommenders ────────────────────────────────────────────────────────────

def als_fit_implicit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int,
    regularization: float,
    alpha: float,
    iterations: int,
    seed: int,
    verbose: bool,
    cg_iters: int = 10,
    use_cholesky: bool = False,
    anderson_m: int = 0,
    use_eals: bool = False,
    eals_iters: int = 1,
    item_pop_weights: npt.NDArray[np.float32] | None = None,
    use_biases: bool = False,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]: ...
def als_recalculate_user(
    item_factors: npt.NDArray[np.float32],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    regularization: float,
    alpha: float,
    cg_iters: int = 10,
    use_cholesky: bool = False,
    use_eals: bool = False,
    eals_iters: int = 1,
    item_pop_weights: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32]: ...
def als_recommend_items(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    global_bias: float = 0.0,
    user_biases: npt.NDArray[np.float32] | None = None,
    item_biases: npt.NDArray[np.float32] | None = None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def factor_score_candidates(
    user_vec: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    candidate_ids: npt.NDArray[np.int32],
    *,
    global_bias: float = 0.0,
    user_bias: float = 0.0,
    item_biases: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32]: ...
def als_recommend_all(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    global_bias: float = 0.0,
    user_biases: npt.NDArray[np.float32] | None = None,
    item_biases: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def als_recommend_users(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    item_id: int,
    n: int,
    global_bias: float = 0.0,
    user_biases: npt.NDArray[np.float32] | None = None,
    item_biases: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def bpr_fit_implicit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    n_users: int,
    n_items: int,
    factors: int,
    learning_rate: float,
    regularization: float,
    iterations: int,
    seed: int,
    verbose: bool,
    data: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def ease_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_items: int,
    regularization: float,
    diag_max: float | None = None,
    content_prior: npt.NDArray[np.float32] | None = None,
    delta: float = 0.0,
) -> npt.NDArray[np.float32]: ...
def ease_recommend_items(
    weights: npt.NDArray[np.float32],
    user_indptr: npt.NDArray[np.int64],
    user_indices: npt.NDArray[np.int32],
    user_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_top_k(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_gram_top_k(
    a_indptr: npt.NDArray[np.int64],
    a_indices: npt.NDArray[np.int32],
    a_data: npt.NDArray[np.float32],
    b_indptr: npt.NDArray[np.int64],
    b_indices: npt.NDArray[np.int32],
    b_data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_recommend_items(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    user_indptr: npt.NDArray[np.int64],
    user_indices: npt.NDArray[np.int32],
    user_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_similar_items(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    item_id: int,
    n: int,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_similar_items_batch(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    item_ids: npt.NDArray[np.int64],
    n: int,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def itemknn_score_candidates(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    user_indptr: npt.NDArray[np.int64],
    user_indices: npt.NDArray[np.int32],
    user_data: npt.NDArray[np.float32],
    user_id: int,
    candidate_ids: npt.NDArray[np.int32],
    n_items: int,
) -> npt.NDArray[np.float32]: ...
def userknn_top_k(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def userknn_gram_top_k(
    a_indptr: npt.NDArray[np.int64],
    a_indices: npt.NDArray[np.int32],
    a_data: npt.NDArray[np.float32],
    b_indptr: npt.NDArray[np.int64],
    b_indices: npt.NDArray[np.int32],
    b_data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def userknn_recommend_items(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    user_indptr: npt.NDArray[np.int64],
    user_indices: npt.NDArray[np.int32],
    user_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svd_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int,
    learning_rate: float,
    regularization: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
]: ...
def svd_recommend_items(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svd_recommend_users(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    item_id: int,
    n: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svd_recommend_all(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    n: int,
    exclude_indptr: npt.NDArray[np.int64],
    exclude_indices: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svdpp_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int,
    learning_rate: float,
    regularization: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
]: ...
def svdpp_recommend_items(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    y_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    user_id: int,
    n: int,
    exclude_indptr: npt.NDArray[np.int64] | None,
    exclude_indices: npt.NDArray[np.int32] | None,
    interact_indptr: npt.NDArray[np.int64],
    interact_indices: npt.NDArray[np.int32],
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svdpp_recommend_users(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    y_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    item_id: int,
    n: int,
    interact_indptr: npt.NDArray[np.int64],
    interact_indices: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def svdpp_recommend_all(
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    y_factors: npt.NDArray[np.float32],
    user_biases: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32],
    global_mean: float,
    n: int,
    exclude_indptr: npt.NDArray[np.int64],
    exclude_indices: npt.NDArray[np.int32],
    interact_indptr: npt.NDArray[np.int64],
    interact_indices: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def fm_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    y: npt.NDArray[np.float32],
    n_samples: int,
    n_features: int,
    factors: int,
    learning_rate: float,
    regularization: float,
    iterations: int,
    seed: int,
    verbose: bool,
    data: npt.NDArray[np.float32] | None = None,
) -> tuple[float, npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def fm_predict(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    w0: float,
    w: npt.NDArray[np.float32],
    v: npt.NDArray[np.float32],
    factors: int,
    n_samples: int,
    data: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32]: ...
def lightgcn_fit(
    u_indptr: npt.NDArray[np.int64],
    u_indices: npt.NDArray[np.int32],
    i_indptr: npt.NDArray[np.int64],
    i_indices: npt.NDArray[np.int32],
    n_users: int,
    n_items: int,
    factors: int,
    k_layers: int,
    learning_rate: float,
    lambda_: float,
    ssl_ratio: float,
    ssl_temp: float,
    ssl_weight: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def nmf_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float64],
    n_users: int,
    n_items: int,
    factors: int,
    iterations: int,
    regularization: float,
    seed: int,
    verbose: bool,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def tfidf_cosine_similarity(
    texts: list[str],
    max_features: int,
    ngram_min: int,
    ngram_max: int,
) -> npt.NDArray[np.float32]: ...

# ── Sequential ──────────────────────────────────────────────────────────────

def fpmc_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    timestamps: npt.NDArray[np.int64] | None,
    n_users: int,
    n_items: int,
    factors: int,
    max_time_steps: int,
    learning_rate: float,
    regularization: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32] | None,
]: ...
def sasrec_fit(
    sequences: list[list[int]],
    timestamps: list[list[int]] | None,
    n_items: int,
    factors: int,
    n_layers: int,
    max_seq: int,
    max_time_steps: int,
    learning_rate: float,
    lambda_: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32] | None]: ...
def sasrec_predict(
    item_emb_matrix: npt.NDArray[np.float32],
    time_emb_matrix: npt.NDArray[np.float32] | None,
    sequences: list[list[int]],
    timestamps: list[list[int]] | None,
    max_seq: int,
    max_time_steps: int,
    exclude_seen: bool,
    n_items: int,
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
def bert4rec_fit(
    sequences: list[list[int]],
    n_items: int,
    factors: int,
    n_layers: int,
    max_seq: int,
    mask_prob: float,
    learning_rate: float,
    lambda_: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> npt.NDArray[np.float32]: ...
def bert4rec_predict(
    item_emb_matrix: npt.NDArray[np.float32],
    sequences: list[list[int]],
    max_seq: int,
    exclude_seen: bool,
    n_items: int,
    k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...

class SasRecModel:
    def recommend_batch(
        self,
        sequences: list[list[int]],
        k: int,
        exclude_seen: bool = True,
        timestamps: list[list[int]] | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    def item_embeddings(self) -> npt.NDArray[np.float32]: ...
    def position_embeddings(self) -> npt.NDArray[np.float32]: ...
    def time_embeddings(self) -> npt.NDArray[np.float32] | None: ...
    def export_onnx(self, path: str) -> None: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> SasRecModel: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    @staticmethod
    def _from_bytes(state: bytes) -> SasRecModel: ...
    def __reduce__(self) -> tuple[Any, tuple[bytes]]: ...

def sasrec_fit_model(
    sequences: list[list[int]],
    timestamps: list[list[int]] | None,
    n_items: int,
    factors: int,
    n_layers: int,
    n_heads: int,
    max_seq: int,
    dropout: float,
    max_time_steps: int,
    learning_rate: float,
    weight_decay: float,
    n_negatives: int,
    gbce_t: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> SasRecModel: ...

class Bert4RecModel:
    def recommend_batch(
        self,
        sequences: list[list[int]],
        k: int,
        exclude_seen: bool = True,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    def item_embeddings(self) -> npt.NDArray[np.float32]: ...
    def position_embeddings(self) -> npt.NDArray[np.float32]: ...
    def export_onnx(self, path: str) -> None: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> Bert4RecModel: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    @staticmethod
    def _from_bytes(state: bytes) -> Bert4RecModel: ...
    def __reduce__(self) -> tuple[Any, tuple[bytes]]: ...

def bert4rec_fit_model(
    sequences: list[list[int]],
    n_items: int,
    factors: int,
    n_layers: int,
    n_heads: int,
    max_seq: int,
    dropout: float,
    mask_prob: float,
    learning_rate: float,
    weight_decay: float,
    n_negatives: int,
    gbce_t: float,
    iterations: int,
    seed: int,
    verbose: bool,
) -> Bert4RecModel: ...

# ── SOTA Recommenders ───────────────────────────────────────────────────────

def rp3beta_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    alpha: float,
    beta: float,
    top_k: int,
    normalize_similarity: bool,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def rp3beta_recommend_items(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exc_indptr: npt.NDArray[np.int64] | None = None,
    exc_indices: npt.NDArray[np.int32] | None = None,
    n_items: int | None = None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def rp3beta_recommend_batch(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_ids: npt.NDArray[np.int64],
    n: int,
    exclude_seen: bool,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def rp3beta_similar_items(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    item_id: int,
    n: int,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def rp3beta_similar_items_batch(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    item_ids: npt.NDArray[np.int64],
    n: int,
    n_items: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def rp3beta_score_candidates(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    candidate_ids: npt.NDArray[np.int32],
    n_items: int | None = None,
) -> npt.NDArray[np.float32]: ...
def elsa_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int,
    iterations: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> npt.NDArray[np.float32]: ...
def elsa_recommend_items(
    item_weights: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exc_indptr: npt.NDArray[np.int64] | None = None,
    exc_indices: npt.NDArray[np.int32] | None = None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def elsa_recommend_batch(
    item_weights: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_ids: npt.NDArray[np.int64],
    n: int,
    exclude_seen: bool,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def elsa_similar_items(
    item_weights: npt.NDArray[np.float32],
    item_id: int,
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def elsa_similar_items_batch(
    item_weights: npt.NDArray[np.float32],
    item_ids: npt.NDArray[np.int64],
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def elsa_score_candidates(
    item_weights: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    candidate_ids: npt.NDArray[np.int32],
) -> npt.NDArray[np.float32]: ...
def sansa_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    l2: float,
    density: float,
    target_nnz_per_row: int,
    refinement_steps: int,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]: ...
def sansa_recommend_items(
    w1_indptr: npt.NDArray[np.int64],
    w1_indices: npt.NDArray[np.int32],
    w1_data: npt.NDArray[np.float32],
    w2_indptr: npt.NDArray[np.int64],
    w2_indices: npt.NDArray[np.int32],
    w2_data: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exc_indptr: npt.NDArray[np.int64] | None = None,
    exc_indices: npt.NDArray[np.int32] | None = None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def sansa_recommend_batch(
    w1_indptr: npt.NDArray[np.int64],
    w1_indices: npt.NDArray[np.int32],
    w1_data: npt.NDArray[np.float32],
    w2_indptr: npt.NDArray[np.int64],
    w2_indices: npt.NDArray[np.int32],
    w2_data: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_ids: npt.NDArray[np.int64],
    n: int,
    exclude_seen: bool,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def sansa_similar_items(
    w1_indptr: npt.NDArray[np.int64],
    w1_indices: npt.NDArray[np.int32],
    w1_data: npt.NDArray[np.float32],
    w2_indptr: npt.NDArray[np.int64],
    w2_indices: npt.NDArray[np.int32],
    w2_data: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
    item_id: int,
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def sansa_similar_items_batch(
    w1_indptr: npt.NDArray[np.int64],
    w1_indices: npt.NDArray[np.int32],
    w1_data: npt.NDArray[np.float32],
    w2_indptr: npt.NDArray[np.int64],
    w2_indices: npt.NDArray[np.int32],
    w2_data: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
    item_ids: npt.NDArray[np.int64],
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def sansa_score_candidates(
    w1_indptr: npt.NDArray[np.int64],
    w1_indices: npt.NDArray[np.int32],
    w1_data: npt.NDArray[np.float32],
    w2_indptr: npt.NDArray[np.int64],
    w2_indices: npt.NDArray[np.int32],
    w2_data: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    candidate_ids: npt.NDArray[np.int32],
) -> npt.NDArray[np.float32]: ...
def gfcf_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int,
    alpha: float,
    n_iter: int,
    seed: int,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
]: ...
def gfcf_recommend_items(
    user_norm: npt.NDArray[np.float32],
    item_norm: npt.NDArray[np.float32],
    v_k: npt.NDArray[np.float32],
    a_norm_indptr: npt.NDArray[np.int64],
    a_norm_indices: npt.NDArray[np.int32],
    a_norm_data: npt.NDArray[np.float32],
    a_norm_t_indptr: npt.NDArray[np.int64],
    a_norm_t_indices: npt.NDArray[np.int32],
    a_norm_t_data: npt.NDArray[np.float32],
    alpha: float,
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    n: int,
    exc_indptr: npt.NDArray[np.int64] | None = None,
    exc_indices: npt.NDArray[np.int32] | None = None,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def gfcf_recommend_batch(
    user_norm: npt.NDArray[np.float32],
    item_norm: npt.NDArray[np.float32],
    v_k: npt.NDArray[np.float32],
    a_norm_indptr: npt.NDArray[np.int64],
    a_norm_indices: npt.NDArray[np.int32],
    a_norm_data: npt.NDArray[np.float32],
    a_norm_t_indptr: npt.NDArray[np.int64],
    a_norm_t_indices: npt.NDArray[np.int32],
    a_norm_t_data: npt.NDArray[np.float32],
    alpha: float,
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_ids: npt.NDArray[np.int64],
    n: int,
    exclude_seen: bool,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def gfcf_similar_items(
    user_norm: npt.NDArray[np.float32],
    item_norm: npt.NDArray[np.float32],
    v_k: npt.NDArray[np.float32],
    a_norm_indptr: npt.NDArray[np.int64],
    a_norm_indices: npt.NDArray[np.int32],
    a_norm_data: npt.NDArray[np.float32],
    a_norm_t_indptr: npt.NDArray[np.int64],
    a_norm_t_indices: npt.NDArray[np.int32],
    a_norm_t_data: npt.NDArray[np.float32],
    alpha: float,
    item_id: int,
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def gfcf_similar_items_batch(
    user_norm: npt.NDArray[np.float32],
    item_norm: npt.NDArray[np.float32],
    v_k: npt.NDArray[np.float32],
    a_norm_indptr: npt.NDArray[np.int64],
    a_norm_indices: npt.NDArray[np.int32],
    a_norm_data: npt.NDArray[np.float32],
    a_norm_t_indptr: npt.NDArray[np.int64],
    a_norm_t_indices: npt.NDArray[np.int32],
    a_norm_t_data: npt.NDArray[np.float32],
    alpha: float,
    item_ids: npt.NDArray[np.int64],
    n: int,
    active_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def gfcf_score_candidates(
    user_norm: npt.NDArray[np.float32],
    item_norm: npt.NDArray[np.float32],
    v_k: npt.NDArray[np.float32],
    a_norm_indptr: npt.NDArray[np.int64],
    a_norm_indices: npt.NDArray[np.int32],
    a_norm_data: npt.NDArray[np.float32],
    a_norm_t_indptr: npt.NDArray[np.int64],
    a_norm_t_indices: npt.NDArray[np.int32],
    a_norm_t_data: npt.NDArray[np.float32],
    alpha: float,
    fit_indptr: npt.NDArray[np.int64],
    fit_indices: npt.NDArray[np.int32],
    fit_data: npt.NDArray[np.float32],
    user_id: int,
    candidate_ids: npt.NDArray[np.int32],
) -> npt.NDArray[np.float32]: ...

# ── Evaluation ──────────────────────────────────────────────────────────────

def ndcg_at_k(actual: list[int], predicted: list[int], k: int) -> float: ...
def precision_at_k(actual: list[int], predicted: list[int], k: int) -> float: ...
def recall_at_k(actual: list[int], predicted: list[int], k: int) -> float: ...
def hit_rate_at_k(actual: list[int], predicted: list[int], k: int) -> float: ...
def metrics_batch(
    actual_indptr: npt.NDArray[np.int64],
    actual_flat: npt.NDArray[np.int32],
    pred: npt.NDArray[np.int32],
    k: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def leave_one_out(
    user_ids: list[int],
    item_ids: list[int],
    timestamps: list[int] | list[float] | None = None,
    seed: int = 42,
) -> tuple[list[int], list[int]]: ...
def train_test_split(
    user_ids: list[int],
    test_ratio: float,
    seed: int = 42,
) -> tuple[list[int], list[int]]: ...
def pipeline_batch_recommend(
    retriever_user_factors_list: list[npt.NDArray[np.float32]],
    retriever_item_factors_list: list[npt.NDArray[np.float32]],
    n_users: int,
    n_items_list: list[int],
    k_factors_list: list[int],
    top_k: int,
    retrieve_k: int,
    merge_strategy: int,
    exclude_indptr: npt.NDArray[np.int64],
    exclude_indices: npt.NDArray[np.int32],
    reranker_user_factors: npt.NDArray[np.float32] | None = None,
    reranker_item_factors: npt.NDArray[np.float32] | None = None,
    n_reranker_items: int = 0,
    k_rerank: int = 0,
    user_ids: npt.NDArray[np.uintp] | None = None,
    budget_bytes: int = 67_108_864,
    retriever_global_biases: list[float] | None = None,
    retriever_user_biases_list: list[npt.NDArray[np.float32] | None] | None = None,
    retriever_item_biases_list: list[npt.NDArray[np.float32] | None] | None = None,
    reranker_global_bias: float = 0.0,
    reranker_user_biases: npt.NDArray[np.float32] | None = None,
    reranker_item_biases: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def cross_validate_als(
    users: list[int],
    items: list[int],
    values: list[float],
    n_users: int,
    n_items: int,
    factors_list: list[int],
    regularization_list: list[float],
    alpha_list: list[float],
    iterations_list: list[int],
    use_eals_list: list[bool],
    eals_iters_list: list[int],
    cg_iters_list: list[int],
    use_cholesky_list: list[bool],
    seed_list: list[int],
    anderson_m_list: list[int],
    popularity_weighting_list: list[str],
    use_biases_list: list[bool],
    n_folds: int,
    k: int,
    metric: str,
    fold_seed: int,
    verbose: bool,
) -> tuple[int, float, list[list[float]], list[list[float]], list[list[list[float]]]]: ...
def cross_validate_generic(
    kind: str,
    users: list[int],
    items: list[int],
    values: list[float],
    n_users: int,
    n_items: int,
    factors_list: list[int],
    regularization_list: list[float],
    iterations_list: list[int],
    seed_list: list[int],
    alpha_list: list[float],
    use_eals_list: list[bool],
    eals_iters_list: list[int],
    cg_iters_list: list[int],
    use_cholesky_list: list[bool],
    anderson_m_list: list[int],
    popularity_weighting_list: list[str],
    use_biases_list: list[bool],
    learning_rate_list: list[float],
    k_layers_list: list[int],
    n_folds: int,
    k: int,
    metric: str,
    fold_seed: int,
    verbose: bool,
) -> tuple[int, float, list[list[float]], list[list[float]], list[list[list[float]]]]: ...

# ── Embed ───────────────────────────────────────────────────────────────────

def pca_fit(
    data: npt.NDArray[np.float32],
    n_components: int,
    svd_solver: str = "auto",
    n_iter: int = 4,
    seed: int = 42,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]: ...
def pca_transform(
    data: npt.NDArray[np.float32],
    mean: npt.NDArray[np.float32],
    components: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]: ...
def nn_descent_build(
    data: npt.NDArray[np.float32],
    k: int,
    max_iters: int = 12,
    delta: float = 0.001,
    seed: int = 42,
    n_candidates: int = 50,
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32]]: ...
def pacmap_fit(
    data: npt.NDArray[np.float32],
    n_components: int = 2,
    n_neighbors: int = 10,
    mn_ratio: float = 0.5,
    fp_ratio: float = 2.0,
    num_iters: int = 450,
    lr: float = 1.0,
    seed: int = 42,
) -> npt.NDArray[np.float32]: ...

class AnnIndex:
    def __init__(
        self,
        data: npt.NDArray[np.float32],
        n_trees: int = 10,
        leaf_size: int = 16,
        seed: int = 42,
        metric: str = "euclidean",
    ) -> None: ...
    def kneighbors(
        self,
        queries: npt.NDArray[np.float32],
        n_neighbors: int,
        search_k: int | None = None,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32]]: ...

class RustIncrementalPCA:
    def __init__(self, n_components: int, n_features: int) -> None: ...
    def partial_fit(self, data: npt.NDArray[np.float32]) -> None: ...
    def transform(self, data: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
    @property
    def components(self) -> npt.NDArray[np.float32]: ...
    @property
    def singular_values(self) -> npt.NDArray[np.float32]: ...
    @property
    def mean(self) -> npt.NDArray[np.float32]: ...
    @property
    def explained_variance(self) -> npt.NDArray[np.float32]: ...
    @property
    def explained_variance_ratio(self) -> npt.NDArray[np.float32]: ...
    @property
    def n_samples_seen(self) -> int: ...

class EmbeddingAlignerModel:
    def transform(self, semantic_embeddings: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
    def blend(
        self,
        observed_factors: npt.NDArray[np.float32],
        semantic_embeddings: npt.NDArray[np.float32],
        interaction_counts: npt.NDArray[np.float32],
        prior_strength: float = 10.0,
    ) -> npt.NDArray[np.float32]: ...
    @property
    def semantic_dim(self) -> int: ...
    @property
    def cf_dim(self) -> int: ...
    @property
    def regularization(self) -> float: ...
    @property
    def fit_intercept(self) -> bool: ...
    @property
    def n_effective(self) -> float: ...
    @property
    def weights(self) -> npt.NDArray[np.float32]: ...
    @property
    def bias(self) -> npt.NDArray[np.float32]: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> EmbeddingAlignerModel: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    @staticmethod
    def _from_bytes(state: bytes) -> EmbeddingAlignerModel: ...

def align_embeddings_fit(
    semantic_embeddings: npt.NDArray[np.float32],
    cf_factors: npt.NDArray[np.float32],
    weights: npt.NDArray[np.float32] | None = None,
    regularization: float = 1.0,
    fit_intercept: bool = True,
    normalize_weights: bool = True,
) -> EmbeddingAlignerModel: ...
def blend_embeddings(
    observed_factors: npt.NDArray[np.float32],
    aligned_factors: npt.NDArray[np.float32],
    interaction_counts: npt.NDArray[np.float32],
    prior_strength: float = 10.0,
) -> npt.NDArray[np.float32]: ...
def mips_to_cosine_items(
    item_factors: npt.NDArray[np.float32],
    item_biases: npt.NDArray[np.float32] | None = None,
    max_norm: float | None = None,
    headroom: float = 1.05,
) -> tuple[npt.NDArray[np.float32], float]: ...
def mips_to_cosine_queries(
    user_factors: npt.NDArray[np.float32],
    has_bias: bool = False,
) -> npt.NDArray[np.float32]: ...
def l2_normalize_rows(matrix: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
def rrf_fuse(
    rankings: list[list[int]],
    weights: list[float] | None = None,
    rrf_k: float = 60.0,
    top_n: int = 10,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...

# ── Next-Item Prediction (GRU4Rec & NextItemTransition) ─────────────────────

class Gru4RecModel:
    def recommend_batch(
        self,
        prefixes: list[list[int]],
        k: int,
        users: list[int] | None = None,
        contexts: list[int] | None = None,
        exclude_seen: bool = False,
        active_items: list[int] | None = None,
        multi_contexts: list[list[int]] | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    def score_batch(
        self,
        prefixes: list[list[int]],
        users: list[int] | None = None,
        contexts: list[int] | None = None,
        multi_contexts: list[list[int]] | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def predict_end_probabilities(
        self,
        prefixes: list[list[int]],
        users: list[int] | None = None,
        contexts: list[int] | None = None,
        multi_contexts: list[list[int]] | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def has_eos_head(self) -> bool: ...
    def n_items(self) -> int: ...
    def n_aux_tokens(self) -> int: ...
    def n_context_slots(self) -> int: ...
    def is_quantized_int8(self) -> bool: ...
    def quantize_int8(self) -> Gru4RecModel: ...
    def quantize_int8_inplace(self) -> None: ...
    def item_embeddings(self) -> npt.NDArray[np.float32]: ...
    def user_embeddings(self) -> npt.NDArray[np.float32]: ...
    def context_embeddings(self) -> npt.NDArray[np.float32]: ...
    def context_slot_embeddings(self, slot: int) -> npt.NDArray[np.float32]: ...
    def export_onnx(self, path: str, quantize: str | None = None) -> None: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> Gru4RecModel: ...

def gru4rec_fit_model(
    sequences: list[list[int]],
    n_items: int,
    factors: int = 64,
    max_seq: int = 32,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    weight_decay: float = 1e-4,
    n_negatives: int = 256,
    sampled_softmax_threshold: int = 1024,
    unknown_dropout: float = 0.05,
    context_dropout: float = 0.15,
    max_grad_norm: float = 5.0,
    seed: int = 42,
    users: list[int] | None = None,
    n_users: int = 0,
    contexts: list[int] | None = None,
    n_contexts: int = 0,
    warm_start_model: Gru4RecModel | None = None,
    item_matches: list[tuple[int, int]] | None = None,
    user_matches: list[tuple[int, int]] | None = None,
    context_matches: list[tuple[int, int]] | None = None,
    n_aux_tokens: int = 0,
    predict_end: bool = True,
    multi_contexts: list[list[int]] | None = None,
    context_slot_sizes: list[int] | None = None,
    aux_matches: list[tuple[int, int]] | None = None,
    context_slot_matches: list[tuple[int, int, list[tuple[int, int]]]] | None = None,
) -> Gru4RecModel: ...

class NextItemTransitionModel:
    def recommend_batch(
        self,
        prefixes: list[list[int]],
        k: int,
        users: list[int] | None = None,
        contexts: list[int] | None = None,
        profile_keys: list[list[str | None]] | None = None,
        boost_keys: list[list[str | None]] | None = None,
        exclude_seen: bool = False,
        active_items: list[int] | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    def predict_end_probabilities(
        self,
        prefixes: list[list[int]],
        contexts: list[int] | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def set_active_items(self, active_items: list[int] | None = None) -> None: ...
    def eligible_items(self) -> list[int]: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> NextItemTransitionModel: ...

def transition_fit_model(
    sequences: list[list[int]],
    n_items: int,
    window: int = 4,
    distance_decay: float = 1.0,
    first_item_weight: float = 0.0,
    anchor_positions: int = 3,
    user_weight: float = 0.50,
    context_weight: float = 0.20,
    start_weight: float = 0.05,
    popularity_weight: float = 0.01,
    min_item_groups: int = 1,
    min_user_groups: int = 1,
    recency_half_life: float = 90.0,
    profile_top_k: int = 20,
    users: list[int] | None = None,
    contexts: list[int] | None = None,
    groups: list[int] | None = None,
    timestamps: list[float] | None = None,
    profile_tiers: list[tuple[int, list[str | None]]] | None = None,
    boost_profiles: list[tuple[float, int, list[str | None]]] | None = None,
    active_items: list[int] | None = None,
    user_purchase_weight: float = 0.0,
) -> NextItemTransitionModel: ...

# ── Sparse Priors, Explainability, CoVisitation, LightFM, RQ-KMeans ─────────

class SparsePrior:
    @staticmethod
    def from_edges(
        src: npt.NDArray[np.int32],
        dst: npt.NDArray[np.int32],
        weights: npt.NDArray[np.float32],
        n_items: int,
        relations: list[str] | None = None,
        row_norm: str = "l1",
        relation_weights: list[float] | None = None,
        drop_self_edges: bool = True,
    ) -> SparsePrior: ...
    def relations_for_edge(self, src: int, dst: int) -> list[str]: ...
    @property
    def n_items(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    @property
    def row_norm(self) -> str: ...
    @property
    def relation_names(self) -> list[str]: ...
    def csr(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> SparsePrior: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    @staticmethod
    def _from_bytes(state: bytes) -> SparsePrior: ...

def blend_csr_graphs(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_items: int,
    prior: SparsePrior,
    weight: float = 0.2,
    row_norm: str | None = None,
    top_k: int | None = None,
    preserve_empty_prior_rows: bool = True,
    sort_by_score_desc: bool = False,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
def explain_csr_score(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    hist_indices: npt.NDArray[np.int32],
    hist_weights: npt.NDArray[np.float32],
    item_id: int,
    top_k: int = 5,
    prior: SparsePrior | None = None,
    bias: float = 0.0,
    sort_by_abs: bool = True,
) -> tuple[float, float, float, list[tuple[int, float, float, float, list[str]]]]: ...
def explain_dense_ease_score(
    weights: npt.NDArray[np.float32],
    n_items: int,
    hist_indices: npt.NDArray[np.int32],
    hist_weights: npt.NDArray[np.float32],
    item_id: int,
    top_k: int = 5,
    bias: float = 0.0,
    sort_by_abs: bool = True,
) -> tuple[float, float, float, list[tuple[int, float, float, float, list[str]]]]: ...
def explain_factor_score(
    user_vec: npt.NDArray[np.float32],
    item_vec: npt.NDArray[np.float32],
    top_k: int = 5,
    bias: float = 0.0,
    item_id: int = 0,
    sort_by_abs: bool = True,
) -> tuple[float, float, float, list[tuple[int, float, float, float]]]: ...
def recommend_from_items_csr(
    w_indptr: npt.NDArray[np.int64],
    w_indices: npt.NDArray[np.int32],
    w_data: npt.NDArray[np.float32],
    n_items: int,
    hist_indices: npt.NDArray[np.int32],
    hist_weights: npt.NDArray[np.float32] | None,
    n: int,
    exclude_seen: bool = True,
    active_mask: npt.NDArray[np.bool_] | None = None,
    positive_only: bool = True,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...

class CoVisitationModel:
    def blend_prior(
        self,
        prior: SparsePrior,
        weight: float = 0.2,
        top_k: int | None = None,
        preserve_empty_prior_rows: bool = True,
        row_norm: str | None = None,
    ) -> None: ...
    def recommend_items(
        self,
        history_items: list[int],
        k: int,
        history_times: list[float] | None = None,
        history_events: list[int] | None = None,
        exclude_seen: bool = True,
        active_mask: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
    def recommend_batch(
        self,
        histories: list[list[int]],
        k: int,
        exclude_seen: bool = True,
        active_mask: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
    def similar_items(
        self,
        item_id: int,
        k: int,
        active_mask: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
    def similar_items_batch(
        self,
        item_ids: list[int],
        n: int,
        active_mask: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
    def score_candidates(
        self,
        history: list[int],
        candidate_ids: list[int],
        history_times: list[float] | None = None,
        history_events: list[int] | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def explain_score(
        self,
        history: list[int],
        item_id: int,
        top_k: int = 5,
        history_times: list[float] | None = None,
        history_events: list[int] | None = None,
        prior: SparsePrior | None = None,
        sort_by_abs: bool = True,
    ) -> tuple[float, float, float, list[tuple[int, float, float, float, list[str]]]]: ...
    def csr(
        self,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32], int]: ...
    def n_items(self) -> int: ...
    def nnz(self) -> int: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> CoVisitationModel: ...

def covisit_fit_model(
    session_items: list[list[int]],
    n_items: int,
    session_times: list[list[float]] | None = None,
    session_events: list[list[int]] | None = None,
    max_time_gap: float = 86400.0,
    time_decay: str = "inverse",
    time_decay_tau: float = 3600.0,
    recency_half_life: float = 0.0,
    alpha: float = 0.5,
    beta: float = 0.5,
    top_k_neighbors: int = 50,
    max_session_len: int = 50,
    symmetric: bool = False,
    event_weights: list[tuple[int, int, float]] | None = None,
) -> CoVisitationModel: ...
def lightfm_fit(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int32],
    data: npt.NDArray[np.float32],
    n_users: int,
    n_items: int,
    factors: int = 32,
    loss: str = "warp",
    learning_rate: float = 0.05,
    user_alpha: float = 0.0,
    item_alpha: float = 0.0,
    max_sampled: int = 10,
    epochs: int = 20,
    seed: int = 42,
    uf_indptr: npt.NDArray[np.int64] | None = None,
    uf_indices: npt.NDArray[np.int32] | None = None,
    uf_data: npt.NDArray[np.float32] | None = None,
    n_user_features: int = 0,
    if_indptr: npt.NDArray[np.int64] | None = None,
    if_indices: npt.NDArray[np.int32] | None = None,
    if_data: npt.NDArray[np.float32] | None = None,
    n_item_features: int = 0,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]: ...

class RqKMeansModel:
    def encode(self, embeddings: npt.NDArray[np.float32]) -> npt.NDArray[np.int32]: ...
    def encode_unique(self, embeddings: npt.NDArray[np.float32]) -> npt.NDArray[np.int32]: ...
    def assign_unique_codes(
        self,
        item_keys: list[str],
        embeddings: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.int32]: ...
    def assigned_count(self) -> int: ...
    def get_assigned_code(self, item_key: str) -> list[int] | None: ...
    def decode(self, codes: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]: ...
    def reconstruction_error(self, embeddings: npt.NDArray[np.float32]) -> float: ...
    def codebooks(self) -> list[npt.NDArray[np.float32]]: ...
    def to_json_str(self) -> str: ...
    @staticmethod
    def from_json_str(s: str) -> RqKMeansModel: ...

def to_prefix_tokens(
    codes: npt.NDArray[np.int32],
    n_levels: int | None = None,
    prefix: str = "sid",
    include_suffix: bool = False,
) -> list[list[str]]: ...
def rq_kmeans_fit(
    embeddings: npt.NDArray[np.float32],
    n_levels: int = 3,
    codebook_size: int = 256,
    max_iter: int = 25,
    projected: bool = True,
    deduplicate: bool = False,
    seed: int = 42,
) -> RqKMeansModel: ...

# ── ONNX Export ─────────────────────────────────────────────────────────────

def onnx_export_mf(
    path: str,
    model_type: str,
    user_factors: npt.NDArray[np.float32],
    item_factors: npt.NDArray[np.float32],
    global_bias: float | None = None,
    user_biases: npt.NDArray[np.float32] | None = None,
    item_biases: npt.NDArray[np.float32] | None = None,
) -> None: ...
def onnx_export_linear(path: str, model_type: str, weights: npt.NDArray[np.float32]) -> None: ...
def onnx_export_elsa(path: str, factors: npt.NDArray[np.float32]) -> None: ...
def onnx_export_sansa(
    path: str,
    w1: npt.NDArray[np.float32],
    w2: npt.NDArray[np.float32],
    diag_inv: npt.NDArray[np.float32],
) -> None: ...
def onnx_export_gfcf(
    path: str,
    item_norm: npt.NDArray[np.float32],
    alpha: float,
    a_norm_dense: npt.NDArray[np.float32] | None = None,
    v_k: npt.NDArray[np.float32] | None = None,
) -> None: ...
def onnx_export_fm(
    path: str,
    w0: float,
    w: npt.NDArray[np.float32],
    v: npt.NDArray[np.float32],
) -> None: ...
def onnx_export_fpmc(
    path: str,
    v_ui: npt.NDArray[np.float32],
    v_iu: npt.NDArray[np.float32],
    v_il: npt.NDArray[np.float32],
    v_li: npt.NDArray[np.float32],
) -> None: ...
def onnx_export_pca(
    path: str,
    mean: npt.NDArray[np.float32],
    components: npt.NDArray[np.float32],
) -> None: ...
