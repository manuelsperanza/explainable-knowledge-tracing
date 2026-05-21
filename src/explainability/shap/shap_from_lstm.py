from matplotlib import pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Concatenate, Masking, Reshape, Lambda, Dropout
from src.explainability.shap.core import SHAP
from src.models.lstm import LSTM_Model

MASK_VALUE = -1.0

# Human-readable names for each SHAP input slot.
_INPUT_KEYS = ['correct', 'doc_emb', 'topic_emb', 'difficulty', 'response_time', 'user_id']


class SHAPFromLstm(SHAP):
    """
    SHAP (GradientExplainer) wrapper for LSTM_Model.

    GradientExplainer requires every model input to be float32 so that
    tf.GradientTape can watch them. The LSTM has two int32 embedding inputs
    (document_id, topic_id) whose gradient path goes through a non-
    differentiable tf.cast, which @tf.function materialises as a 0-d scalar
    instead of a proper zero array, crashing np.concatenate inside SHAP.

    Solution: pre-compute the embedding look-ups in numpy and build a
    "post-embedding" Keras model whose six inputs are all float32.  The
    trained LSTM / Dense layer weights are reused (Keras layer sharing).
    """

    def __init__(self, model: LSTM_Model, quick: bool = False):
        self.X_train, self.y_train = model.get_train_data()
        seq_len    = model.sequence_len
        self._quick = quick

        # ── Extract embedding tables ──────────────────────────────────────
        emb_layers = [
            l for l in model.model.layers
            if isinstance(l, tf.keras.layers.Embedding)
        ]
        doc_w   = emb_layers[0].get_weights()[0]   # (n_docs+1,  emb_dim)
        topic_w = emb_layers[1].get_weights()[0]   # (n_topics+1, emb_dim)
        emb_dim = doc_w.shape[-1]

        self._doc_w   = doc_w
        self._topic_w = topic_w
        self._emb_dim = emb_dim
        self._seq_len = seq_len

        # ── Locate reusable stateful layers ──────────────────────────────
        lstm_layers = [
            l for l in model.model.layers
            if isinstance(l, tf.keras.layers.LSTM)
        ]
        td_dense_layers = [
            l for l in model.model.layers
            if isinstance(l, tf.keras.layers.TimeDistributed)
        ]
        dropout_rate = model.params['dropout_dense']

        # ── Build post-embedding SHAP model ──────────────────────────────
        # All inputs are float32 — no cast, no None gradients.
        correct_in   = Input(shape=(seq_len,),         dtype='float32', name='shap_correct')
        doc_emb_in   = Input(shape=(seq_len, emb_dim), dtype='float32', name='shap_doc_emb')
        topic_emb_in = Input(shape=(seq_len, emb_dim), dtype='float32', name='shap_topic_emb')
        diff_in      = Input(shape=(seq_len,),         dtype='float32', name='shap_difficulty')
        rt_in        = Input(shape=(seq_len,),         dtype='float32', name='shap_rt')
        uid_in       = Input(shape=(seq_len,),         dtype='float32', name='shap_uid')

        # Mirror original model's concatenation order
        x = Concatenate()([
            doc_emb_in,
            topic_emb_in,
            Reshape((seq_len, 1))(correct_in),
            Reshape((seq_len, 1))(diff_in),
            Reshape((seq_len, 1))(rt_in),
            Reshape((seq_len, 1))(uid_in),
        ])
        x = Masking(mask_value=MASK_VALUE)(x)

        # Reuse trained LSTM weights
        x = lstm_layers[0](x)
        x = Dropout(dropout_rate)(x)
        if len(lstm_layers) > 1:
            x = lstm_layers[1](x)
            x = Dropout(dropout_rate)(x)

        # Reuse trained Dense weights
        x = td_dense_layers[0](x)
        x = Dropout(dropout_rate)(x)
        x = td_dense_layers[1](x)

        # Lambda layer so model.layers[-1].output is 1-D (SHAP requirement)
        out = Lambda(lambda z: z[:, -1, 0], name='last_timestep')(x)

        shap_model = Model(
            inputs=[correct_in, doc_emb_in, topic_emb_in, diff_in, rt_in, uid_in],
            outputs=out
        )

        # ── Background ───────────────────────────────────────────────────
        n_bg = 10 if quick else 50
        background = self._make_inputs(slice(None, n_bg))
        super().__init__(shap_model, background)

    # ── helpers ──────────────────────────────────────────────────────────

    def _embed(self, ids, table):
        """Numpy embedding lookup; clips padding indices (-1) to 0."""
        safe = np.clip(ids.astype(np.int64), 0, table.shape[0] - 1)
        return table[safe].astype(np.float32)

    def _make_inputs(self, sl):
        """Return the 6 float32 arrays that the SHAP model expects."""
        X = self.X_train
        return [
            X['correct'][sl].astype(np.float32),
            self._embed(X['document_id'][sl], self._doc_w),
            self._embed(X['topic_id'][sl],    self._topic_w),
            X['difficulty'][sl].astype(np.float32),
            X['response_time'][sl].astype(np.float32),
            X['user_id'][sl].astype(np.float32),
        ]

    # ── public API ───────────────────────────────────────────────────────

    def explain(self):
        n_explain = 3   if self._quick else 10
        nsamples  = 50  if self._quick else 200

        samples = self._make_inputs(slice(None, n_explain))
        mask    = samples[0] != MASK_VALUE   # (n_explain, seq_len) bool

        shap_values = super().explain(samples, nsamples=nsamples)

        # SHAP quirk: for multi-input Keras models it always stacks output
        # classes along a trailing axis → shape (..., n_outputs).
        # Our model has 1 output, so squeeze the trailing 1 off every array.
        shap_values = [sv.squeeze(-1) if sv.shape[-1] == 1 else sv
                       for sv in shap_values]

        shap_values[0] *= mask               # zero padded timesteps on 'correct'
        return shap_values

    # ── continuous feature indices (skip embeddings at 1 and 2) ─────────
    _CONT = {0: 'correct', 3: 'difficulty', 4: 'response_time', 5: 'user_id'}

    @staticmethod
    def _valid_range(sv_correct):
        """Return (first, last+1) of the non-padded timestep window."""
        col_used = (sv_correct != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_correct.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values):
        """Print a human-readable interpretation of SHAP values."""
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

        # ── 1. Feature importance (mean |SHAP| over students × timesteps) ──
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

        # ── 2. Temporal recency (early / middle / recent thirds) ──────────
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

        # ── 3. Per-student top-influence timestep ─────────────────────────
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

    def visualize(self, shap_values, input_idx: int = 0, zoom: bool = True):
        """
        Heatmap of SHAP values for one input feature.

        Parameters
        ----------
        input_idx : 0=correct  3=difficulty  4=response_time  5=user_id
                    1=doc_emb  2=topic_emb  (aggregated over emb_dim)
        zoom      : if True (default) trims the padded leading zeros so the
                    colour scale is not washed out by empty columns.
        """
        key = _INPUT_KEYS[input_idx] if input_idx < len(_INPUT_KEYS) else str(input_idx)
        sv  = shap_values[input_idx].copy()

        if sv.ndim == 3:              # embedding: (B, T, emb_dim) → (B, T)
            sv = np.abs(sv).mean(axis=-1)

        first_t, last_t = self._valid_range(shap_values[0])
        if zoom:
            sv = sv[:, first_t:last_t]
            x_label = f'Timestep  (shown: {first_t}–{last_t - 1})'
        else:
            x_label = 'Timestep  (0–199)'

        abs_max = np.abs(sv).max() or 1.0
        fig, ax = plt.subplots(figsize=(12, max(3, sv.shape[0] * 0.6)))
        im = ax.imshow(sv, aspect='auto', cmap='RdBu_r',
                       vmin=-abs_max, vmax=abs_max)
        plt.colorbar(im, ax=ax, label='SHAP value  (red=↑ correct, blue=↓ correct)')
        ax.set_xlabel(x_label)
        ax.set_ylabel('Student')
        ax.set_yticks(range(sv.shape[0]))
        ax.set_yticklabels([f'S{i+1}' for i in range(sv.shape[0])])
        ax.set_title(f'SHAP values — feature: {key}')
        plt.tight_layout()
        plt.show()
