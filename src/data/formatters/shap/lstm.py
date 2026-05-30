import numpy as np

# tf_data emits scalar features as (B, T, 1) — a rank-3 array.
_SCALAR_FEATURE_NDIM = 3


def embed(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    safe = np.clip(ids.astype(np.int64), 0, table.shape[0] - 1)
    return table[safe].astype(np.float32)


def _flatten_steps(a: np.ndarray) -> np.ndarray:
    # tf_data emits scalar features as (B, T, 1); the SHAP model wants (B, T).
    return a[..., 0] if a.ndim == 3 and a.shape[-1] == 1 else a


def make_inputs(
    X_train: dict[str, np.ndarray],
    doc_w: np.ndarray,
    topic_w: np.ndarray,
    sl: slice,
) -> list[np.ndarray]:
    X = X_train
    return [
        _flatten_steps(X["correct"][sl]).astype(np.float32),
        embed(X["document_id"][sl], doc_w),
        embed(X["topic_id"][sl],    topic_w),
        _flatten_steps(X["difficulty"][sl]).astype(np.float32),
        _flatten_steps(X["response_time"][sl]).astype(np.float32),
        _flatten_steps(X["user_id"][sl]).astype(np.float32),
    ]
