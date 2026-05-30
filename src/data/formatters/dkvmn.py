import math
from typing import Any

import numpy as np
import pandas as pd

from src.data.formatters.base import format_df_base


class DKVMNFormatter:
    """Stateful formatter for DKVMN.

    Index mappings (questions, topics) and difficulty-bin edges are *learned*
    on the training set (``train=True``) and *reused* on the test set
    (``train=False``). This guarantees that a given integer code means the same
    thing at train and eval time — otherwise the model's learned embeddings are
    fed misaligned indices and AUC collapses.

    Reserved index conventions (shared by train and test):
        0                      → padding
        1 .. n_known           → known questions / topics
        n_known + 1            → out-of-vocabulary (cold-start items unseen
                                 during training)

    ``n_question`` / ``n_topic`` therefore *include* the OOV slot, so the model
    embeddings allocated from these counts already have room for cold-start
    items. The answer-augmented encoding ``qa = q + a * n_question`` also uses
    the training ``n_question`` so that run-time label reconstruction
    (``(qa - 1) >= model.n_question``) stays consistent across train and test.
    """

    def __init__(self, n_diff_bins: int = 5, seq_len: int = 200) -> None:
        self.n_diff_bins = n_diff_bins
        self.seq_len = seq_len

        self.question_to_idx: dict[Any, int] = {}
        self.topic_to_idx: dict[str, int] = {}
        self.q_oov: int = 0
        self.t_oov: int = 0
        self.diff_edges: np.ndarray | None = None

        # Include the OOV slot in the vocabulary sizes reported to the model.
        self.n_question: int = 0
        self.n_topic: int = 0
        self.n_difficulty: int = 0

    def format_df_dkvmn(self, df: pd.DataFrame, *, train: bool = False) -> dict[str, Any]:
        if train:
            self._fit(df)
        elif not self.question_to_idx:
            raise RuntimeError(
                "DKVMNFormatter must be fitted (train=True) before transforming "
                "a test set.",
            )
        return self._encode(df)

    def _fit(self, df: pd.DataFrame) -> None:
        df = format_df_base(df)

        all_questions = sorted(df["document_id"].dropna().unique())
        self.question_to_idx = {q: i + 1 for i, q in enumerate(all_questions)}
        self.q_oov = len(self.question_to_idx) + 1
        self.n_question = self.q_oov  # known questions + OOV slot

        topic_key = df["topic_id"].fillna(-1).astype(int).astype(str)
        all_topics = sorted(topic_key.unique())
        self.topic_to_idx = {t: i + 1 for i, t in enumerate(all_topics)}
        self.t_oov = len(self.topic_to_idx) + 1
        self.n_topic = self.t_oov  # known topics + OOV slot

        valid_diff = df["difficulty"].notna()
        if valid_diff.sum() > 0:
            _, self.diff_edges = pd.qcut(
                df.loc[valid_diff, "difficulty"], q=self.n_diff_bins,
                labels=False, duplicates="drop", retbins=True,
            )
            self.n_difficulty = len(self.diff_edges) - 1
        else:
            self.diff_edges = None
            self.n_difficulty = 0

    def _encode(self, df: pd.DataFrame) -> dict[str, Any]:
        df = format_df_base(df)
        df["binary_correct"] = (df["correct"] == 1).astype(int)
        df = df.sort_values(["user_id", "start_time"])

        # Map identities through the *fitted* mappings; unseen items → OOV slot.
        df["q_idx"] = (
            df["document_id"].map(self.question_to_idx).fillna(self.q_oov).astype(int)
        )
        topic_key = df["topic_id"].fillna(-1).astype(int).astype(str)
        df["t_idx"] = topic_key.map(self.topic_to_idx).fillna(self.t_oov).astype(int)

        # Difficulty: apply the bin edges learned on train. Values outside the
        # training range are clipped into the edge bins; missing → 0 (padding).
        df["diff_bucket"] = 0
        if self.diff_edges is not None:
            valid_diff = df["difficulty"].notna()
            if valid_diff.sum() > 0:
                clipped = df.loc[valid_diff, "difficulty"].clip(
                    self.diff_edges[0], self.diff_edges[-1],
                )
                buckets = pd.cut(  # type: ignore[call-overload]
                    clipped, bins=self.diff_edges, labels=False, include_lowest=True,
                )
                df.loc[valid_diff, "diff_bucket"] = buckets.astype(int) + 1

        seq_len = self.seq_len
        q_seqs, qa_seqs, t_seqs, d_seqs = [], [], [], []

        for _, group in df.groupby("user_id"):
            qs  = group["q_idx"].tolist()
            ans = group["binary_correct"].tolist()
            ts  = group["t_idx"].tolist()
            ds  = group["diff_bucket"].tolist()

            n_split = math.ceil(len(qs) / seq_len)
            for k in range(n_split):
                start = k * seq_len
                end   = min((k + 1) * seq_len, len(qs))
                q_seqs.append(qs[start:end])
                qa_seqs.append([q + a * self.n_question for q, a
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
            "n_question":      self.n_question,
            "n_topic":         self.n_topic,
            "n_difficulty":    self.n_difficulty,
            "question_to_idx": self.question_to_idx,
            "topic_to_idx":    self.topic_to_idx,
        }

        return {"q_arr": q_arr, "qa_arr": qa_arr, "t_arr": t_arr,
                 "d_arr": d_arr, "meta": meta}
