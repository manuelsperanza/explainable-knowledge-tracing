import numpy as np


def last_real_t(qa_arr: np.ndarray, seq_len: int) -> np.ndarray:
    lengths = (qa_arr != 0).sum(axis=1)
    out: np.ndarray = np.clip(lengths - 1, 0, seq_len - 1).astype(int)
    return out


def last_nonzero_idx(qa_full: np.ndarray) -> np.ndarray:
    nonzero = (qa_full != 0)                     # (B, T)  bool
    has_data = nonzero.any(axis=1)               # (B,)
    flipped_argmax = np.argmax(nonzero[:, ::-1], axis=1)   # (B,)
    T = qa_full.shape[1]
    return np.where(has_data, T - 1 - flipped_argmax, 0).astype(np.int64)


def make_window_flat(  # noqa: PLR0913
    train_qa: np.ndarray,
    train_t: np.ndarray,
    train_d: np.ndarray,
    last_n_steps: int,
    seq_len: int,
    sl: slice,
) -> np.ndarray:
    N  = last_n_steps
    qa = train_qa[sl].copy()
    t  = train_t[sl].copy()
    d  = train_d[sl].copy()

    last_t = last_real_t(qa, seq_len)
    n_rows = len(last_t)

    flat_qa = np.zeros((n_rows, N), dtype=np.float64)
    flat_t  = np.zeros_like(flat_qa)
    flat_d  = np.zeros_like(flat_qa)

    for i, lt in enumerate(last_t):
        start  = max(0, lt - N + 1)
        n_real = lt - start + 1
        flat_qa[i, :n_real] = qa[i, start: lt + 1]
        flat_t[i,  :n_real] = t[i,  start: lt + 1]
        flat_d[i,  :n_real] = d[i,  start: lt + 1]

    return np.concatenate([flat_qa, flat_t, flat_d], axis=1)
