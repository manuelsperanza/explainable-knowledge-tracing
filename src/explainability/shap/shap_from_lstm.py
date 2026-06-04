import warnings
from typing import Any, ClassVar

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Concatenate, Dropout, Input, Lambda, Masking, Reshape
from tensorflow.keras.models import Model

from src.data.formatters.shap.lstm import embed, make_inputs
from src.explainability.shap.core import SHAP
from src.models.lstm.core import LSTM

MASK_VALUE = -1.0
_EMB_NDIM = 3   # embedding SHAP arrays are 3-D: (B, T, emb_dim)


def _gather_last_valid(args: list[tf.Tensor]) -> tf.Tensor:
    """Output prediction at each sample's last *valid* timestep.

    Sequences are post-padded (real data at t=0..L-1, padding after), so the
    absolute last timestep (t=199) is padding and yields a constant value. We
    derive L from the un-padded 'correct' feature and gather t=L-1, which — for
    a forward LSTM — is unaffected by the downstream padding.
    """
    seq_out, correct = args              # (B, T, 1), (B, T)
    valid = tf.cast(tf.not_equal(correct, MASK_VALUE), tf.int32)
    last_idx = tf.maximum(tf.reduce_sum(valid, axis=1) - 1, 0)   # (B,)
    return tf.gather(seq_out[:, :, 0], last_idx, batch_dims=1)   # (B,)

class SHAPFromLstm(SHAP):
    # Human-readable names for each SHAP input slot.
    _INPUT_KEYS: ClassVar[list[str]] = [
        "correct", "doc_emb", "topic_emb", "difficulty",
        "response_time", "user_id",
    ]
    _CONT: ClassVar[dict[int, str]] = {
        0: "correct", 3: "difficulty", 4: "response_time", 5: "user_id",
    }
    _MODEL_LABEL: ClassVar[str] = "LSTM"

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

        # Gather each sample's last valid timestep (post-padding means the
        # absolute last step is padding); the mask is intentionally dropped
        # here — silence keras' "does not support masking" warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = Lambda(_gather_last_valid, name="last_valid_timestep")(
                [x, correct_in]
            )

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

    @staticmethod
    def _valid_lengths(shap_values: list[np.ndarray]) -> np.ndarray:
        # Real sequence length per student: post-padding means valid steps are
        # the leading block. 'correct' (slot 0) is masked to exactly 0 on padded
        # steps, so the last non-zero index + 1 gives the valid length.
        sv_correct = shap_values[0]            # (B, T), padded steps == 0
        lengths = [
            int(np.nonzero(row)[0].max()) + 1 if row.any() else 1
            for row in sv_correct
        ]
        return np.asarray(lengths)

    @staticmethod
    def _aggregate(shap_values: list[np.ndarray]) -> np.ndarray:
        # Collapse each input over time to one scalar per feature → (n_students, 6).
        # Averaged over VALID timesteps only (per student) so the ~195 padded
        # steps don't dilute the magnitudes.
        lengths = SHAPFromLstm._valid_lengths(shap_values)
        agg = []
        for sv in shap_values:
            absv = np.abs(sv)
            if sv.ndim == _EMB_NDIM:   # embedding: (B, T, emb_dim) → (B,)
                emb_dim = sv.shape[2]
                per = np.array([
                    absv[b, :lengths[b], :].sum() / (lengths[b] * emb_dim)
                    for b in range(sv.shape[0])
                ])
            else:                      # scalar: (B, T) → (B,)
                per = np.array([
                    absv[b, :lengths[b]].sum() / lengths[b]
                    for b in range(sv.shape[0])
                ])
            agg.append(per)
        return np.stack(agg, axis=1)
