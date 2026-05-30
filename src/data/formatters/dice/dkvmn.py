import numpy as np
from pandas import DataFrame

from src.models.dkvmn.core import DKVMN


def get_dice_data_from_dkvmn(model: DKVMN) -> tuple[DataFrame, list[str]]:
    q_arr, qa_arr, t_arr, d_arr = model.get_full_arrays()

    n_question = model.params.n_question
    seqlen     = model.params.seqlen

    correct_arr = np.where(
        q_arr > 0,
        (qa_arr - q_arr) // n_question,
        0,
    ).astype(np.int64).clip(0, 1)

    # Length of each sequence (number of non-padded steps)
    seq_lengths = (q_arr != 0).sum(axis=1)           # (N,)
    valid_mask  = seq_lengths > 0
    last_idx    = np.clip(seq_lengths - 1, 0, seqlen - 1)

    # Target = correctness at the last valid timestep
    targets = correct_arr[np.arange(len(q_arr)), last_idx]

    # Keep only sequences with at least one real interaction
    q_arr       = q_arr[valid_mask]
    t_arr       = t_arr[valid_mask]
    d_arr       = d_arr[valid_mask]
    correct_arr = correct_arr[valid_mask]
    targets     = targets[valid_mask]

    # Build flat feature matrix
    parts = [
        correct_arr.astype(np.float64),  # feature_0
        q_arr.astype(np.float64),        # feature_1
        t_arr.astype(np.float64),        # feature_2
        d_arr.astype(np.float64),        # feature_3
    ]
    feature_names = [
        f"feature_{feat_idx}_{t}"
        for feat_idx in range(4)
        for t in range(seqlen)
    ]

    X_flat = np.concatenate(parts, axis=1)
    df = DataFrame(X_flat, columns=feature_names)
    df["target"] = targets.astype(int)

    return df, feature_names
