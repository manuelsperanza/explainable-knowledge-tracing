import math
from typing import Any

import numpy as np
import pandas as pd

from src.data.formatters.base import format_df_base


def format_df_dkvmn(df: pd.DataFrame, n_diff_bins: int = 5, seq_len: int = 200,
                    ) -> dict[str, Any]:
    df = format_df_base(df)
    df["binary_correct"] = (df["correct"] == 1).astype(int)
    df = df.sort_values(["user_id", "start_time"])

    all_questions = sorted(df["document_id"].dropna().unique())
    question_to_idx = {q: i + 1 for i, q in enumerate(all_questions)}
    n_questions = len(question_to_idx)

    df["topic_key"] = df["topic_id"].fillna(-1).astype(int).astype(str)
    all_topics = sorted(df["topic_key"].unique())
    topic_to_idx = {t: i + 1 for i, t in enumerate(all_topics)}
    n_topics = len(topic_to_idx)

    df["diff_bucket"] = 0
    valid_diff = df["difficulty"].notna()
    if valid_diff.sum() > 0:
        df.loc[valid_diff, "diff_bucket"] = (
            pd.qcut(df.loc[valid_diff, "difficulty"],
                    q=n_diff_bins, labels=False, duplicates="drop")
            .astype(int) + 1
        )
    n_difficulties = int(df["diff_bucket"].max())

    q_seqs, qa_seqs, t_seqs, d_seqs = [], [], [], []

    for _, group in df.groupby("user_id"):
        qs  = [question_to_idx[q] for q in group["document_id"]]
        ans = group["binary_correct"].tolist()
        ts  = [topic_to_idx[t] for t in group["topic_key"]]
        ds  = group["diff_bucket"].tolist()

        n_split = math.ceil(len(qs) / seq_len)
        for k in range(n_split):
            start = k * seq_len
            end   = min((k + 1) * seq_len, len(qs))
            q_seqs.append(qs[start:end])
            qa_seqs.append([q + a * n_questions for q, a
                            in zip(qs[start:end], ans[start:end], strict=True)])
            t_seqs.append(ts[start:end])
            d_seqs.append(ds[start:end])

    N = len(q_seqs)
    q_arr  = np.zeros((N, seq_len), dtype=np.int64)
    qa_arr = np.zeros((N, seq_len), dtype=np.int64)
    t_arr  = np.zeros((N, seq_len), dtype=np.int64)
    d_arr  = np.zeros((N, seq_len), dtype=np.int64)

    for j in range(N):
        L = len(q_seqs[j])
        q_arr[j,  :L] = q_seqs[j]
        qa_arr[j, :L] = qa_seqs[j]
        t_arr[j,  :L] = t_seqs[j]
        d_arr[j,  :L] = d_seqs[j]

    meta = {
        "n_question":      n_questions,
        "n_topic":         n_topics,
        "n_difficulty":    n_difficulties,
        "question_to_idx": question_to_idx,
        "topic_to_idx":    topic_to_idx,
    }

    return {"q_arr": q_arr, "qa_arr": qa_arr, "t_arr": t_arr,
             "d_arr": d_arr, "meta": meta}
