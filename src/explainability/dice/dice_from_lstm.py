from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import tensorflow as tf
from tensorflow import Tensor

from src.data.formatters.dice.lstm import get_dice_data_from_lstm
from src.explainability.dice.core import DiCE
from src.explainability.dice.wrapper import BaseDiceWrapper

if TYPE_CHECKING:
    from dice_ml.counterfactual_explanations import CounterfactualExplanations
    from pandas import DataFrame

    from src.models.lstm.core import LSTM


class LSTMWrapper(BaseDiceWrapper[Any], tf.keras.Model):  # type: ignore[type-arg]

    def __init__(self, model: tf.keras.Model[Any, Any], sequence_len: int)-> None:
        tf.keras.Model.__init__(self)
        BaseDiceWrapper.__init__(self, model, sequence_len)

    @tf.function(reduce_retracing=True)  # type: ignore[untyped-decorator]
    def call(self, inputs: Tensor) -> Tensor:
        split_size = self.sequence_len
        # correct is binary — snap so the model always sees {0,1}
        # even when DiCE samples fractional values like 0.7.
        correct = tf.round(inputs[:, 0:split_size])
        document = tf.cast(
            inputs[:, split_size:2*split_size],
            tf.int32,
        )

        topic = tf.cast(
            inputs[:, 2*split_size:3*split_size],
            tf.int32,
        )
        difficulty = inputs[:, 3*split_size:4*split_size]
        response_time = inputs[:, 4*split_size:5*split_size]
        user_id = inputs[:, 5*split_size:6*split_size]
        preds = self.model([
            correct,
            document,
            topic,
            difficulty,
            response_time,
            user_id,
        ])
        out: Tensor = tf.squeeze(preds[:, -1, :], axis=-1)
        return out


class DiCEFromLstm(DiCE):
    def __init__(self, model : LSTM) -> None:
        df, feature_names = get_dice_data_from_lstm(model)
        self.sequence_len = model.sequence_len
        keras_model = model.model
        if keras_model is None:
            raise ValueError("Model has not been trained yet.")
        wrapper = LSTMWrapper(
            keras_model,
            model.sequence_len,
        )
        super().__init__(
            dataframe=df,
            feature_names=feature_names,
            wrapper_model=wrapper,
        )
        data_iface = self.exp.data_interface
        for col in data_iface.continuous_feature_names:
            data_iface.data_df[col] = data_iface.data_df[col].astype(np.float64)

    _FEATURE_LABELS: ClassVar[dict[int, str]] = {
        0: "correct",
        1: "document_id",
        2: "topic_id",
        3: "difficulty",
        4: "response_time",
        5: "user_id",
    }

    def explain(self, query_df: DataFrame, last_n_steps:int=10, sample_size:int=200, limit_steps:int=50) -> CounterfactualExplanations | None:
        min_t = self.sequence_len - last_n_steps
        features_to_vary = [
            c for c in query_df.columns
            if "feature_1_" not in c   # document_id — fixed
            and "feature_2_" not in c  # topic_id    — fixed
            and "feature_5_" not in c  # user_id     — fixed
            and int(c.split("_")[-1]) >= min_t
        ]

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
