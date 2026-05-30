from typing import ClassVar

import dice_ml
import numpy as np
import torch
from dice_ml.counterfactual_explanations import CounterfactualExplanations
from pandas import DataFrame
from torch import device as Device  # noqa: N812
from torch.nn import Module

from src.data.formatters.dice.dkvmn import get_dice_data_from_dkvmn
from src.explainability.dice.core import DiCE
from src.explainability.dice.wrapper import BaseDiceWrapper
from src.models.dkvmn.core import DKVMN


class DKVMNWrapper(BaseDiceWrapper[Module]):
    def __init__(self, dkvmn_model: Module, n_question: int, seqlen: int, device: Device) -> None:
        super().__init__(dkvmn_model, seqlen)
        self.n_question = n_question
        self.device     = device
        self.threshold  = 0.5

    def _parse_flat(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X  = np.asarray(X, dtype=np.float64)
        T  = self.sequence_len
        nq = self.n_question

        # Round floats to nearest integer; clip to valid ranges
        correct = np.round(X[:, 0*T:1*T]).astype(np.int64).clip(0, 1)
        q       = np.round(X[:, 1*T:2*T]).astype(np.int64).clip(0, nq)
        topic   = np.round(X[:, 2*T:3*T]).astype(np.int64).clip(0, None)
        diff    = np.round(X[:, 3*T:4*T]).astype(np.int64).clip(0, None)

        # Rebuild qa encoding
        qa = q + correct * nq

        return correct, q, qa, topic, diff

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _correct, q, qa, topic, diff = self._parse_flat(X)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(
                torch.tensor(q,     dtype=torch.long, device=self.device),
                torch.tensor(qa,    dtype=torch.long, device=self.device),
                torch.tensor(topic, dtype=torch.long, device=self.device),
                torch.tensor(diff,  dtype=torch.long, device=self.device),
            )                                                    # (B, T)
            preds_np = preds.cpu().numpy()

        # Use the last non-padded prediction (last step where q != 0)
        last_valid = np.clip((q != 0).sum(axis=1) - 1, 0, self.sequence_len - 1)
        p1 = preds_np[np.arange(len(q)), last_valid]            # (B,)

        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        out: np.ndarray = (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
        return out


class DiCEFromDkvmn(DiCE):
    _FEATURE_LABELS: ClassVar[dict[int, str]] = {
        0: "correct",
        1: "question_id",
        2: "topic_id",
        3: "difficulty",
    }

    def __init__(self, model: DKVMN) -> None:
        df, feature_names = get_dice_data_from_dkvmn(model)
        self.sequence_len = model.params.seqlen
        self.n_question   = model.params.n_question
        self.threshold = 0.5

        dkvmn_model = model.model
        if dkvmn_model is None:
            raise ValueError("Model has not been trained yet.")
        wrapper = DKVMNWrapper(
            dkvmn_model,
            model.params.n_question,
            model.params.seqlen,
            model.device,
        )

        data_obj  = dice_ml.Data(
            dataframe=df,
            continuous_features=feature_names,
            outcome_name="target",
        )
        model_obj = dice_ml.Model(model=wrapper, backend="sklearn")
        self.exp  = dice_ml.Dice(data_obj, model_obj)

        data_iface = self.exp.data_interface
        for col in data_iface.continuous_feature_names:
            data_iface.data_df[col] = data_iface.data_df[col].astype(np.float64)

    def get_uncertain_query(self, n_candidates: int = 500) -> DataFrame:
        df_sample = self.exp.data_interface.data_df.head(n_candidates)
        X = df_sample.drop(columns=["target"]).to_numpy()
        proba = self.exp.model.model.predict_proba(X)[:, 1]
        best_idx = int(np.argmin(np.abs(proba - 0.5)))
        print(f"  Selected row {best_idx} — predicted prob = {proba[best_idx]:.3f}")
        out: DataFrame = df_sample.iloc[best_idx : best_idx + 1].drop(columns=["target"])
        return out

    def explain(
        self,
        query_df: DataFrame,
        last_n_steps: int = 10,
        sample_size: int = 2000,
        limit_steps: int = 50,
    ) -> CounterfactualExplanations | None:
        q_cols = sorted(
            [c for c in query_df.columns if c.startswith("feature_1_")],
            key=lambda c: int(c.split("_")[-1]),
        )
        q_vals = query_df[q_cols].to_numpy()[0]
        nonzero_t = np.where(q_vals != 0)[0]
        if len(nonzero_t) == 0:
            raise ValueError("Query sequence has no real interactions (all padding).")

        last_valid_t = int(nonzero_t[-1])
        min_t        = max(0, last_valid_t - last_n_steps + 1)
        print(f"  Sequence length: {len(nonzero_t)} steps | "
              f"varying timesteps {min_t}–{last_valid_t}")

        features_to_vary = [
            c for c in query_df.columns
            if "feature_1_" not in c   # question_id — fixed
            and "feature_2_" not in c  # topic_id    — fixed
            and min_t <= int(c.split("_")[-1]) <= last_valid_t
        ]

        # Keep correct_* strictly binary (DiCE samples continuous values)
        permitted_range = {
            c: [0.0, 1.0]
            for c in features_to_vary
            if c.startswith("feature_0_")
        }

        return self._generate(
            query_df,
            features_to_vary=features_to_vary,
            permitted_range=permitted_range,
            sample_size=sample_size,
            limit_steps_ls=limit_steps,
        )
