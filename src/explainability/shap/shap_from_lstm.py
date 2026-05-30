import warnings
from typing import Any, ClassVar

import numpy as np
import shap
import tensorflow as tf
from tensorflow.keras.layers import Concatenate, Dropout, Input, Lambda, Masking, Reshape
from tensorflow.keras.models import Model

from src.data.formatters.shap.lstm import embed, make_inputs
from src.explainability.shap.core import SHAP
from src.models.lstm.core import LSTM

MASK_VALUE = -1.0
_EMB_NDIM = 3   # embedding SHAP arrays are 3-D: (B, T, emb_dim)

# Human-readable names for each SHAP input slot.
_INPUT_KEYS = ["correct", "doc_emb", "topic_emb", "difficulty",
               "response_time", "user_id"]


class SHAPFromLstm(SHAP):
    def __init__(self, model: LSTM, *, quick: bool = False) -> None:
        self.X_train, self.y_train = model.get_train_data()
        seq_len    = model.sequence_len
        self._quick = quick

        keras_model = model.model
        if keras_model is None:
            raise ValueError("Model has not been trained yet.")

        emb_layers = [
            layer for layer in keras_model.layers
            if isinstance(layer, tf.keras.layers.Embedding)
        ]
        doc_w   = emb_layers[0].get_weights()[0]   # (n_docs+1,  emb_dim)
        topic_w = emb_layers[1].get_weights()[0]   # (n_topics+1, emb_dim)
        emb_dim = doc_w.shape[-1]

        self._doc_w   = doc_w
        self._topic_w = topic_w
        self._emb_dim = emb_dim
        self._seq_len = seq_len

        lstm_layers = [
            layer for layer in keras_model.layers
            if isinstance(layer, tf.keras.layers.LSTM)
        ]
        td_dense_layers = [
            layer for layer in keras_model.layers
            if isinstance(layer, tf.keras.layers.TimeDistributed)
        ]
        dropout_rate = model.params.dropout_dense

        correct_in   = Input(shape=(seq_len,),         dtype="float32",
                              name="shap_correct")
        doc_emb_in   = Input(shape=(seq_len, emb_dim), dtype="float32",
                              name="shap_doc_emb")
        topic_emb_in = Input(shape=(seq_len, emb_dim), dtype="float32",
                              name="shap_topic_emb")
        diff_in      = Input(shape=(seq_len,),         dtype="float32",
                              name="shap_difficulty")
        rt_in        = Input(shape=(seq_len,),         dtype="float32",
                              name="shap_rt")
        uid_in       = Input(shape=(seq_len,),         dtype="float32",
                              name="shap_uid")

        x = Concatenate()([
            doc_emb_in,
            topic_emb_in,
            Reshape((seq_len, 1))(correct_in),
            Reshape((seq_len, 1))(diff_in),
            Reshape((seq_len, 1))(rt_in),
            Reshape((seq_len, 1))(uid_in),
        ])
        x = Masking(mask_value=MASK_VALUE)(x)

        x = lstm_layers[0](x)
        x = Dropout(dropout_rate)(x)
        if len(lstm_layers) > 1:
            x = lstm_layers[1](x)
            x = Dropout(dropout_rate)(x)

        x = td_dense_layers[0](x)
        x = Dropout(dropout_rate)(x)
        x = td_dense_layers[1](x)

        # The Lambda takes only the last timestep, so the mask is intentionally
        # dropped here — silence keras' "does not support masking" warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = Lambda(lambda z: z[:, -1, 0], name="last_timestep")(x)

        shap_model: Model[Any, Any] = Model(
            inputs=[correct_in, doc_emb_in, topic_emb_in, diff_in, rt_in, uid_in],
            outputs=out,
        )

        n_bg = 10 if quick else 50
        background = self._make_inputs(slice(None, n_bg))
        super().__init__(shap_model, background)

    def _embed(self, ids: np.ndarray, table: np.ndarray) -> np.ndarray:
        return embed(ids, table)

    def _make_inputs(self, sl: slice) -> list[np.ndarray]:
        return make_inputs(self.X_train, self._doc_w, self._topic_w, sl)

    def explain(self) -> list[np.ndarray]:  # type: ignore[override]
        n_explain = 3   if self._quick else 10
        nsamples  = 50  if self._quick else 200

        samples = self._make_inputs(slice(None, n_explain))
        mask    = samples[0] != MASK_VALUE   # (n_explain, seq_len) bool

        # Silence noisy third-party notices (keras mask / tqdm IProgress).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_values = super().explain(samples, nsamples=nsamples)

        # SHAP quirk: for multi-input Keras models it always stacks output
        # classes along a trailing axis → shape (..., n_outputs).
        # Our model has 1 output, so squeeze the trailing 1 off every array.
        shap_values = [sv.squeeze(-1) if sv.shape[-1] == 1 else sv
                       for sv in shap_values]

        shap_values[0] *= mask               # zero padded timesteps on 'correct'
        return shap_values

    _CONT: ClassVar[dict[int, str]] = {
        0: "correct", 3: "difficulty", 4: "response_time", 5: "user_id",
    }

    @staticmethod
    def _valid_range(sv_correct: np.ndarray) -> tuple[int, int]:
        col_used = (sv_correct != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_correct.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values: list[np.ndarray]) -> None:
        sv_correct = shap_values[0]          # (n_students, seq_len)
        n_students = sv_correct.shape[0]
        first_t, last_t = self._valid_range(sv_correct)
        span = last_t - first_t

        print("=" * 65)
        print("SHAP EXPLANATION — LSTM Knowledge Tracing")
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
        print("TEMPORAL IMPORTANCE  ('correct' feature, split into thirds)")
        print("─" * 65)
        avg_len = float((sv_correct != 0).sum(axis=1).mean())
        print(f"  Average non-padded length: {avg_len:.0f} steps")

        third = max(1, span // 3)
        buckets = [
            ("Early  ", first_t,          first_t + third),
            ("Middle ", first_t + third,   first_t + 2 * third),
            ("Recent ", first_t + 2*third, last_t),
        ]
        bucket_imps = [
            (label, float(np.abs(sv_correct[:, a:b]).mean()))
            for label, a, b in buckets
        ]
        max_b = max(v for _, v in bucket_imps) or 1.0
        for label, val in bucket_imps:
            bar = "█" * max(1, round(val / max_b * 30))
            print(f"  {label}  {val:.5f}  {bar}")

        print("\n" + "─" * 65)
        print("TOP INFLUENCE PER STUDENT  (feature: 'correct')")
        print("─" * 65)
        for s in range(n_students):
            row = sv_correct[s, first_t:last_t]
            if row.size == 0 or np.abs(row).max() == 0:
                print(f"  Student {s+1:2d}: no signal (fully padded?)")
                continue
            rel_idx = int(np.argmax(np.abs(row)))
            abs_idx = first_t + rel_idx
            val     = float(row[rel_idx])
            arrow   = "↑ pushed HIGHER" if val > 0 else "↓ pushed LOWER "
            print(f"  Student {s+1:2d}: step {abs_idx:3d}  SHAP={val:+.4f}  {arrow}")

        print("=" * 65 + "\n")

    @staticmethod
    def _aggregate(shap_values: list[np.ndarray]) -> np.ndarray:
        # Collapse each input over time to one scalar per feature → (n_students, 6)
        agg = []
        for sv in shap_values:
            if sv.ndim == _EMB_NDIM:   # embedding: (B, T, emb_dim) → (B,)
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
