from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import shap

if TYPE_CHECKING:
    import tensorflow as tf


class SHAP:
    # Per-model hooks — subclasses set these.
    _INPUT_KEYS: ClassVar[list[str]] = []   # feature names, slot order
    _CONT: ClassVar[dict[int, str]] = {}     # scalar slot index -> name
    _MODEL_LABEL: ClassVar[str] = "SHAP"     # shown in summary headers

    def __init__(self, model: tf.keras.Model[Any, Any],
                 background: list[np.ndarray]) -> None:
        self.explainer = shap.GradientExplainer(
           model,
           background,
        )

    def explain(self, samples: list[np.ndarray], nsamples: int = 200) -> list[np.ndarray]:
        out: list[np.ndarray] = self.explainer.shap_values(samples, nsamples=nsamples)
        return out

    def _aggregate(self, shap_values: list[np.ndarray]) -> np.ndarray:
        """Collapse each input over time -> (n_students, n_features)."""
        raise NotImplementedError

    @staticmethod
    def _valid_range(sv_primary: np.ndarray) -> tuple[int, int]:
        col_used = (sv_primary != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_primary.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values: list[np.ndarray]) -> None:
        primary = self._CONT[0]
        sv_primary = shap_values[0]
        n_students = sv_primary.shape[0]
        first_t, last_t = self._valid_range(sv_primary)
        span = last_t - first_t

        print("=" * 65)
        print(f"SHAP EXPLANATION — {self._MODEL_LABEL} Knowledge Tracing")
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
        print(f"TEMPORAL IMPORTANCE  ({primary!r} feature, split into thirds)")
        print("─" * 65)
        avg_len = float((sv_primary != 0).sum(axis=1).mean())
        print(f"  Average non-padded length: {avg_len:.0f} steps")

        third = max(1, span // 3)
        buckets = [
            ("Early  ", first_t,            first_t + third),
            ("Middle ", first_t + third,     first_t + 2 * third),
            ("Recent ", first_t + 2 * third, last_t),
        ]
        bucket_imps = [
            (label, float(np.abs(sv_primary[:, a:b]).mean()))
            for label, a, b in buckets
        ]
        max_b = max(v for _, v in bucket_imps) or 1.0
        for label, val in bucket_imps:
            bar = "█" * max(1, round(val / max_b * 30))
            print(f"  {label}  {val:.5f}  {bar}")

        print("\n" + "─" * 65)
        print(f"TOP INFLUENCE PER STUDENT  (feature: {primary!r})")
        print("─" * 65)
        for s in range(n_students):
            row = sv_primary[s, first_t:last_t]
            if row.size == 0 or np.abs(row).max() == 0:
                print(f"  Student {s+1:2d}: no signal (fully padded?)")
                continue
            rel_idx = int(np.argmax(np.abs(row)))
            abs_idx = first_t + rel_idx
            val = float(row[rel_idx])
            arrow = "↑ pushed HIGHER" if val > 0 else "↓ pushed LOWER "
            print(f"  Student {s+1:2d}: step {abs_idx:3d}  SHAP={val:+.4f}  {arrow}")

        print("=" * 65 + "\n")

    def visualize(self, shap_values: list[np.ndarray], n_students: int = 3) -> None:
        # Reorder students by importance, then keep only the top `n_students`.
        shap_values = self.rank_by_shap_value(shap_values)
        n = min(n_students, shap_values[0].shape[0])
        top = [sv[:n] for sv in shap_values]
        agg = self._aggregate(top)

        # Silence shap's NumPy global-RNG FutureWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.plot_waterfalls(agg, n)
            # Global summary across the top students
            shap.summary_plot(agg, feature_names=self._INPUT_KEYS, plot_type="bar")

    def plot_waterfalls(self, agg: np.ndarray, n: int) -> None:
        for i in range(n):
            self.plot_explaination(shap.Explanation(
                values=agg[i],
                base_values=0.0,
                feature_names=self._INPUT_KEYS,
            ), i)

    def plot_explaination(self, explaination, i: int) -> None:
        print(f"Student {i + 1}")
        shap.plots.waterfall(explaination)

    def rank_by_shap_value(self, shap_values: list[np.ndarray]) -> list[np.ndarray]:
        # Rank students by total SHAP importance, most influential first;
        # return every feature array reordered to match.
        per_student = self._aggregate(shap_values).sum(axis=1)
        order = np.argsort(per_student)[::-1]
        return [sv[order] for sv in shap_values]
