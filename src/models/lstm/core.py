import pickle
from pathlib import Path
from typing import Any

import numpy as np
from pandas import DataFrame
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow import Tensor
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM as KERAS_LSTM,
)
from tensorflow.keras.layers import (
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    Masking,
    TimeDistributed,
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import L2

from src.data.formatters.lstm import (
    LSTMFormatter,
    build_input,
    build_sequences,
    tf_data,
)
from src.models.base import ModelBase
from src.models.lstm.metrics import MASK_VALUE, CustomAUC, custom_binary_crossentropy
from src.models.visualization import model_parameters_to_string, model_result_to_string
from src.types import LSTMInputs, LSTMParameters, ModelResult


class LSTM(ModelBase[LSTMParameters]):
    def __init__(self, parameters: LSTMParameters | None = None) -> None:
        super().__init__(parameters or LSTMParameters())
        self.formatter = LSTMFormatter()
        self.model: Model[Any, Any] | None = None
        self.history: Any = None

    @property
    def sequence_len(self) -> int:
        return self.params.max_sequence_len

    def print_parameters(self) -> None:
        print(model_parameters_to_string("LSTM", self.params))

    def train(self, train_df: DataFrame) -> None:
        lstm_df = self.formatter.format_df_lstm(train_df, train=True)
        n_documents = lstm_df["document_id_enc"].max() + 1
        n_topics = int(lstm_df["topic_id"].max()) + 1
        inputs = self._build_inputs()
        doc_emb, topic_emb = self._build_embeddings(inputs, n_documents, n_topics)
        x = self._stack_features(inputs, doc_emb, topic_emb)

        x = Masking(mask_value=MASK_VALUE)(x)

        x = KERAS_LSTM(self.params.hidden_size_1, dropout=self.params.dropout,
                       return_sequences=True,
                 use_cudnn=False)(x)
        x = Dropout(self.params.dropout_dense)(x)

        if self.params.n_layers > 1:
            x = KERAS_LSTM(self.params.hidden_size_2, dropout=self.params.dropout,
                           return_sequences=True, use_cudnn=False)(x)
            x = Dropout(self.params.dropout_dense)(x)

        x = TimeDistributed(Dense(32, activation=self.params.activation_hidden,
                                  kernel_regularizer=L2(0.001)))(x)
        x = Dropout(self.params.dropout_dense)(x)
        output = TimeDistributed(Dense(1, activation=self.params.activation_output))(x)

        self.model = Model(
            inputs=inputs.as_list(),
            outputs=output,
        )
        self.model.compile(
            optimizer=Adam(learning_rate=self.params.learning_rate),
            loss=custom_binary_crossentropy,  # type: ignore[arg-type]
            metrics=[CustomAUC()],
        )
        sequences = build_sequences(lstm_df)
        train_sequences, val_sequences = train_test_split(sequences,
                                        test_size=0.2, shuffle=False)

        self.X_train, self.y_train = tf_data(train_sequences,
                                        max_len=self.params.max_sequence_len)
        self.X_val, self.y_val = tf_data(val_sequences,
                                        max_len=self.params.max_sequence_len)

        early_stop = EarlyStopping(patience=self.params.patience,
                                    restore_best_weights=True,
                                    monitor="val_auc", mode="max")

        self.history = self.model.fit(
            self.X_train,  # type: ignore[arg-type]
            self.y_train,
            epochs=self.params.max_iter,
            batch_size=self.params.batch_size,
            validation_data=(self.X_val, self.y_val),  # type: ignore[arg-type]
            callbacks=[early_stop],
            verbose=self.params.verbose,  # type: ignore[arg-type]
        )

    def _build_inputs(self) -> LSTMInputs:
        return LSTMInputs(
            correct_input=build_input(self.params.max_sequence_len,
                                    "float32", "correct"),
            document_input=build_input(self.params.max_sequence_len,
                                    "int32", "document_id"),
            topic_input=build_input(self.params.max_sequence_len,
                                    "int32", "topic_id"),
            difficulty_input=build_input(self.params.max_sequence_len,
                                    "float32", "difficulty"),
            response_time_input=build_input(self.params.max_sequence_len,
                                    "float32", "response_time"),
            user_id_input=build_input(self.params.max_sequence_len,
                                    "float32", "user_id"),
        )

    def _build_embeddings(self, inputs: LSTMInputs, n_documents: int, n_topics: int,
                          ) -> tuple[Tensor, Tensor]:
        doc_emb = Embedding(n_documents + 1, self.params.emb_dim,
                             mask_zero=True)(inputs.document_input)
        topic_emb = Embedding(n_topics + 1, self.params.emb_dim,
                               mask_zero=True)(inputs.topic_input)
        return doc_emb, topic_emb

    def _stack_features(self, inputs: LSTMInputs, doc_emb: Tensor,
                        topic_emb: Tensor) -> Tensor:
        stacked: Tensor = Concatenate()([
            doc_emb,
            topic_emb,
            inputs.correct_input,
            inputs.difficulty_input,
            inputs.response_time_input,
            inputs.user_id_input,
        ])
        return stacked

    def evaluate(self, test_df: DataFrame) -> ModelResult:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        lstm_df = self.formatter.format_df_lstm(test_df)
        sequences = build_sequences(lstm_df)
        X_test, y_test = tf_data(sequences, max_len=self.params.max_sequence_len)

        y_pred_proba = self.model.predict(X_test, verbose=0)  # type: ignore[arg-type]
        y_pred = (y_pred_proba >= self.params.threshold).astype(int)

        y_test_flat = y_test.reshape(-1)
        y_pred_flat = y_pred.reshape(-1)
        y_pred_proba_flat = y_pred_proba.reshape(-1)

        valid_mask = y_test_flat != MASK_VALUE

        accuracy = accuracy_score(y_test_flat[valid_mask], y_pred_flat[valid_mask])
        auc = roc_auc_score(y_test_flat[valid_mask], y_pred_proba_flat[valid_mask])

        model_result = ModelResult(
            model_name=self.params.model_name,
            accuracy=accuracy,
            auc=auc,
        )
        print(model_result_to_string(model_result))
        return model_result


    def get_train_data(self)-> tuple[dict[str, np.ndarray], np.ndarray]:
        return self.X_train, self.y_train

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

        meta_path = Path(f"{path}.meta.pkl")
        with meta_path.open("wb") as f:
            pickle.dump({
                "params":    self.params.model_dump(),
                "formatter": self.formatter,
                # Cached training tensors are needed by the SHAP/DiCE explainers.
                "X_train":   getattr(self, "X_train", None),
                "y_train":   getattr(self, "y_train", None),
            }, f)
        print(f"LSTM model saved to {path} (+ {meta_path.name})")

    @classmethod
    def load(cls, path: str | Path) -> "LSTM":
        path = Path(path)
        with Path(f"{path}.meta.pkl").open("rb") as f:
            meta = pickle.load(f)

        model = cls(LSTMParameters(**meta["params"]))
        model.formatter = meta["formatter"]
        if meta["X_train"] is not None:
            model.X_train = meta["X_train"]
            model.y_train = meta["y_train"]

        # compile=False: only inference is needed, so skip the custom loss/metric
        # wiring. The custom layer/metric must still be resolvable on load.
        model.model = load_model(
            path,
            custom_objects={
                "custom_binary_crossentropy": custom_binary_crossentropy,
                "CustomAUC": CustomAUC,
            },
            compile=False,
        )
        print(f"LSTM model loaded from {path}")
        return model
