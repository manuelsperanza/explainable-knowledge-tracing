from typing import Any

import numpy as np
from pandas import DataFrame
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.data.formatters.base import format_df_base


class LSTMFormatter:
    def __init__(self) -> None:
        self.encoders = LabelEncoder()
        self.scaler_time = MinMaxScaler()
        self.scaler_difficulty = MinMaxScaler()

    def format_df_lstm(self, df: DataFrame, *, train: bool=False) -> DataFrame:
        df = format_df_base(df)

        df["difficulty"] = df["difficulty"].fillna(df["difficulty"].median())
        df["response_time"] = df["response_time"].fillna(df["response_time"].median())
        df["topic_id"] = df["topic_id"].fillna(df["topic_id"].median()).astype(int)

        if train:
            df["document_id_enc"] = self.encoders.fit_transform(df["document_id"]) + 1
        else:
            # Known docs keep their training codes (1..N); 0 is reserved for padding.
            # Documents unseen during training (cold-start items) are mapped to a
            # dedicated out-of-vocabulary index (N+1), which the embedding already
            # has a free slot for.
            doc_to_code = {doc: i + 1 for i, doc in enumerate(self.encoders.classes_)}
            unknown_code = len(self.encoders.classes_) + 1
            df["document_id_enc"] = (
                df["document_id"].map(doc_to_code).fillna(unknown_code).astype(int)
            )

        df = df.sort_values(["user_id", "topic_name", "start_time"])
        df = df.rename(columns={"topic_name": "skill_name"})

        if train:
            df["response_time_norm"] = self.scaler_time.fit_transform(df[["response_time"]])
            df["difficulty_norm"] = self.scaler_difficulty.fit_transform(df[["difficulty"]])
        else:
            df["response_time_norm"] = self.scaler_time.transform(df[["response_time"]])
            df["difficulty_norm"] = self.scaler_difficulty.transform(df[["difficulty"]])


        return df[["user_id", "skill_name", "correct", "document_id_enc",
                "topic_id", "difficulty_norm", "response_time_norm"]]

def build_sequences(
    df: DataFrame, min_len: int = 2,
) -> list[tuple[list[tuple[float, ...]], list[float]]]:
    sequences = []
    grouped = df.groupby(["user_id", "skill_name"])

    # Normalize user_id to [0, 1] range
    user_id_min = df["user_id"].min()
    user_id_max = df["user_id"].max()

    for (user_id, _), g in grouped:
        correct_seq = g["correct"].tolist()
        document_seq = g["document_id_enc"].tolist()
        topic_seq = g["topic_id"].tolist()
        difficulty_seq = g["difficulty_norm"].tolist()
        response_time_seq = g["response_time_norm"].tolist()
        user_id_norm = (user_id - user_id_min) / (user_id_max - user_id_min)

        if len(correct_seq) < min_len:
            continue

        x = list(zip(correct_seq[:-1], document_seq[:-1],
                     topic_seq[:-1], difficulty_seq[:-1],
                     response_time_seq[:-1], [user_id_norm] * (len(correct_seq) - 1),
                     strict=True))
        y = correct_seq[1:]  # Predict indices 1..T-1
        sequences.append((x, y))

    return sequences

def tf_data(
    sequences: list[tuple[list[tuple[float, ...]], list[float]]],
    max_len: int | None = 100,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # noqa: PLC0415
    xs = [x for x, _ in sequences]
    ys = [y for _, y in sequences]

    if len(xs) == 0:
        return {}, np.array([])

    if max_len is None:
        max_len = max(len(x) for x in xs)

    mask_value = -1.0
    correct_padded = pad_sequences([[c for c, _, _, _, _, _ in x] for x in xs],
                        maxlen=max_len, padding="post", value=mask_value, dtype="float32")
    document_padded = pad_sequences([[d for _, d, _, _, _, _ in x] for x in xs],
                        maxlen=max_len, padding="post", value=0, dtype="int32")
    topic_padded = pad_sequences([[t for _, _, t, _, _, _ in x] for x in xs],
                        maxlen=max_len, padding="post", value=0, dtype="int32")
    difficulty_padded = pad_sequences([[d for _, _, _, d, _, _ in x] for x in xs],
                        maxlen=max_len, padding="post", value=mask_value, dtype="float32")
    response_time_padded = pad_sequences([[r for _, _, _, _, r, _ in x] for x in xs],
                        maxlen=max_len, padding="post", value=mask_value, dtype="float32")
    user_id_padded = pad_sequences([[u for _, _, _, _, _, u in x] for x in xs],
                        maxlen=max_len, padding="post", value=mask_value, dtype="float32")

    # Pad targets (per-timestep predictions)
    ys_padded = pad_sequences(ys, maxlen=max_len, padding="post",
                            value=mask_value, dtype="float32")
    ys_padded = np.expand_dims(ys_padded, -1)  # (B, T) -> (B, T, 1)

    correct_tensor = np.expand_dims(correct_padded, axis=-1)  # (B, T) -> (B, T, 1)
    difficulty_tensor = np.expand_dims(difficulty_padded, axis=-1)
    response_time_tensor = np.expand_dims(response_time_padded, axis=-1)
    user_id_tensor = np.expand_dims(user_id_padded, axis=-1)

    xs_dict = {
        "correct": correct_tensor,           # (B, T, 1)
        "document_id": document_padded,      # (B, T)
        "topic_id": topic_padded,            # (B, T)
        "difficulty": difficulty_tensor,     # (B, T, 1)
        "response_time": response_time_tensor, # (B, T, 1)
        "user_id": user_id_tensor,           # (B, T, 1)
    }

    return xs_dict, ys_padded


def build_input(max_len: int, dtype: str, name: str) -> Any:  # noqa: ANN401
    from tensorflow.keras.layers import Input  # noqa: PLC0415
    if dtype == "float32":
        return Input(shape=(max_len, 1), dtype=dtype, name=name)
    return Input(shape=(max_len,), dtype=dtype, name=name)
