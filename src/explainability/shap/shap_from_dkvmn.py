import warnings
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import shap
import torch

from src.data.formatters.shap.dkvmn import (
    last_nonzero_idx,
    last_real_t,
    make_window_flat,
)
from src.models.dkvmn.core import DKVMN

_INPUT_KEYS = ["qa", "topic", "difficulty"]
_EMB_NDIM = 3   # embedding SHAP arrays would be 3-D: (B, T, emb_dim)


class SHAPFromDkvmn:
    def __init__(self, model: DKVMN, *, quick: bool = False,
                 last_n_steps: int = 10) -> None:
        self._model_obj    = model
        self._device       = model.device
        self._n_question   = model.n_question
        self._seq_len      = model.params.seqlen
        self._last_n_steps = last_n_steps
        self._quick        = quick

        # (N, seqlen) int64, left-aligned
        self._train_qa, self._train_t, self._train_d = model.get_train_arrays()

        # Background flat features — stored once, reused per student
        n_bg  = 10 if quick else 50
        n_exp = 3  if quick else 10
        # Use different sequences than the samples to avoid trivial zero SHAP values
        self._bg_flat = self._make_window_flat(slice(n_exp, n_exp + n_bg))

    def _last_real_t(self, qa_arr: np.ndarray) -> np.ndarray:
        return last_real_t(qa_arr, self._seq_len)

    @staticmethod
    def _last_nonzero_idx(qa_full: np.ndarray) -> np.ndarray:
        return last_nonzero_idx(qa_full)

    def _make_window_flat(self, sl: slice) -> np.ndarray:
        return make_window_flat(
            self._train_qa, self._train_t, self._train_d,
            self._last_n_steps, self._seq_len, sl,
        )

    def _make_predict_fn(self, qa_full_ctx: np.ndarray, t_full_ctx: np.ndarray,
                         d_full_ctx: np.ndarray, window_start: int,
                         ) -> Callable[[np.ndarray], np.ndarray]:
        N  = self._last_n_steps
        T  = self._seq_len
        nq = self._n_question
        dev = self._device
        model = self._model_obj.model
        if model is None:
            raise ValueError("Model has not been trained yet.")

        def predict_fn(X_flat: np.ndarray) -> np.ndarray:
            B = len(X_flat)

            qa_win = np.round(X_flat[:, :N]).astype(np.int64).clip(0, None)
            t_win  = np.round(X_flat[:, N:2*N]).astype(np.int64).clip(0, None)
            d_win  = np.round(X_flat[:, 2*N:]).astype(np.int64).clip(0, None)

            # Start from the student's actual full sequence
            qa_full = np.tile(qa_full_ctx, (B, 1)).copy()  # (B, T)
            t_full  = np.tile(t_full_ctx,  (B, 1)).copy()
            d_full  = np.tile(d_full_ctx,  (B, 1)).copy()

            # Overwrite only the explained window with SHAP's perturbations
            end = min(window_start + N, T)
            n_win = end - window_start
            qa_full[:, window_start:end] = qa_win[:, :n_win]
            t_full[:,  window_start:end] = t_win[:, :n_win]
            d_full[:,  window_start:end] = d_win[:, :n_win]

            # Recover question indices: qa = q + correct * n_question
            q_full = np.where(qa_full > nq, qa_full - nq, qa_full)

            # Robust last-valid index (handles non-contiguous gaps from blending)
            last_valid_np = SHAPFromDkvmn._last_nonzero_idx(qa_full)

            with torch.no_grad():
                model.eval()
                preds = model(
                    torch.tensor(q_full,  dtype=torch.long, device=dev),
                    torch.tensor(qa_full, dtype=torch.long, device=dev),
                    torch.tensor(t_full,  dtype=torch.long, device=dev),
                    torch.tensor(d_full,  dtype=torch.long, device=dev),
                )                                           # (B, T)
                lv = torch.tensor(last_valid_np, dtype=torch.long, device=dev)
                result = preds.gather(1, lv.unsqueeze(1)).squeeze(1)

            out: np.ndarray = result.cpu().numpy().astype(np.float64)
            return out

        return predict_fn

    def explain(self)-> list[np.ndarray]:
        N        = self._last_n_steps
        n_exp    = 3   if self._quick else 10
        nsamples = 50  if self._quick else 200

        last_t_arr = self._last_real_t(self._train_qa[:n_exp])

        sv_qa = np.zeros((n_exp, self._seq_len), dtype=np.float64)
        sv_t  = np.zeros_like(sv_qa)
        sv_d  = np.zeros_like(sv_qa)

        for i in range(n_exp):
            lt     = last_t_arr[i]
            start  = max(0, lt - N + 1)
            n_real = lt - start + 1

            # Flat features for this student's explained window
            sample_flat = np.zeros((1, 3 * N), dtype=np.float64)
            sample_flat[0, :n_real]          = self._train_qa[i, start: lt + 1]
            sample_flat[0, N     :N + n_real] = self._train_t[i,  start: lt + 1]
            sample_flat[0, 2*N   :2*N+n_real] = self._train_d[i,  start: lt + 1]

            # Per-student predict function: keeps early history fixed
            predict_fn = self._make_predict_fn(
                self._train_qa[i].copy(),
                self._train_t[i].copy(),
                self._train_d[i].copy(),
                window_start=start,
            )

            print(f"  Student {i+1:2d}/{n_exp} — "
                  f"context {start} steps, window {n_real} steps …")
            exp_i  = shap.KernelExplainer(predict_fn, self._bg_flat)
            sv_i   = exp_i.shap_values(sample_flat, nsamples=nsamples)

            sv_qa[i, start: lt + 1] = sv_i[0, :n_real]
            sv_t[i,  start: lt + 1] = sv_i[0, N     :N + n_real]
            sv_d[i,  start: lt + 1] = sv_i[0, 2*N   :2*N + n_real]

        return [sv_qa, sv_t, sv_d]

    _CONT: ClassVar[dict[int, str]] = {0: "qa", 1: "topic", 2: "difficulty"}

    @staticmethod
    def _valid_range(sv_qa: np.ndarray) -> tuple[int, int]:
        col_used = (sv_qa != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_qa.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values:list[np.ndarray]) -> None:
        sv_qa = shap_values[0]
        n_students = sv_qa.shape[0]
        first_t, last_t = self._valid_range(sv_qa)
        span = last_t - first_t

        print("=" * 65)
        print("SHAP EXPLANATION — DKVMN Knowledge Tracing")
        print("=" * 65)
        print(f"\nStudents analysed : {n_students}")
        print(f"Active timesteps  : {first_t} – {last_t - 1}  ({span} steps)\n")
        print("Reading the values:")
        print("  SHAP > 0 → feature at that step INCREASED P(next correct)")
        print("  SHAP < 0 → feature at that step DECREASED P(next correct)")
        print("  SHAP = 0 → no influence (or padded / masked timestep)\n")

        print("─" * 65)
        print("FEATURE IMPORTANCE  (mean |SHAP| across students & timesteps)")
        print("─" * 65)
        imps = {
            name: float(np.abs(shap_values[idx][:, first_t:last_t]).mean())
            for idx, name in self._CONT.items()
        }
        max_imp = max(imps.values()) or 1.0
        for name, imp in sorted(imps.items(), key=lambda x: -x[1]):
            bar = "█" * max(1, round(imp / max_imp * 30))
            print(f"  {name:<20} {imp:.5f}  {bar}")

        print("\n" + "─" * 65)
        print("TEMPORAL IMPORTANCE  ('qa' feature, split into thirds)")
        print("─" * 65)
        avg_len = float((sv_qa != 0).sum(axis=1).mean())
        print(f"  Average non-padded length: {avg_len:.0f} steps")

        third = max(1, span // 3)
        buckets = [
            ("Early  ", first_t,            first_t + third),
            ("Middle ", first_t + third,     first_t + 2 * third),
            ("Recent ", first_t + 2 * third, last_t),
        ]
        bucket_imps = [
            (label, float(np.abs(sv_qa[:, a:b]).mean()))
            for label, a, b in buckets
        ]
        max_b = max(v for _, v in bucket_imps) or 1.0
        for label, val in bucket_imps:
            bar = "█" * max(1, round(val / max_b * 30))
            print(f"  {label}  {val:.5f}  {bar}")

        print("\n" + "─" * 65)
        print("TOP INFLUENCE PER STUDENT  (feature: 'qa')")
        print("─" * 65)
        for s in range(n_students):
            row = sv_qa[s, first_t:last_t]
            if row.size == 0 or np.abs(row).max() == 0:
                print(f"  Student {s+1:2d}: no signal (fully padded?)")
                continue
            rel_idx = int(np.argmax(np.abs(row)))
            abs_idx = first_t + rel_idx
            val = float(row[rel_idx])
            arrow = "↑ pushed HIGHER" if val > 0 else "↓ pushed LOWER "
            print(f"  Student {s+1:2d}: step {abs_idx:3d}  SHAP={val:+.4f}  {arrow}")

        print("=" * 65 + "\n")

    @staticmethod
    def _aggregate(shap_values: list[np.ndarray]) -> np.ndarray:
        # Collapse each input over time to one scalar per feature → (n_students, 3)
        agg = []
        for sv in shap_values:
            if sv.ndim == _EMB_NDIM:   # (B, T, emb_dim) → (B,)
                agg.append(np.abs(sv).mean(axis=(1, 2)))
            else:                      # scalar: (B, T) → (B,)
                agg.append(np.abs(sv).mean(axis=1))
        return np.stack(agg, axis=1)

    def visualize(self, shap_values: list[np.ndarray], n_students: int = 3) -> None:
        agg = self._aggregate(shap_values)
        n = min(n_students, agg.shape[0])

        # Silence shap's NumPy global-RNG FutureWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(n):
                explanation = shap.Explanation(
                    values=agg[i],
                    base_values=0.0,
                    feature_names=_INPUT_KEYS,
                )
                print(f"Student {i + 1}")
                shap.plots.waterfall(explanation)

            # Global summary across the analysed students
            shap.summary_plot(agg, feature_names=_INPUT_KEYS, plot_type="bar")
