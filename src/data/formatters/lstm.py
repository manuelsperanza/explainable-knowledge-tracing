from typing import Any

import numpy as np
from pandas import DataFrame
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.data.formatters.base import format_df_base


def format_df_lstm(
    df: DataFrame) -> DataFrame:
    df = format_df_base(df)

    df["difficulty"] = df["difficulty"].fillna(df["difficulty"].median())
    df["response_time"] = df["response_time"].fillna(df["response_time"].median())
    df["topic_id"] = df["topic_id"].fillna(df["topic_id"].median()).astype(int)

    le_doc = LabelEncoder()
    df["document_id_enc"] = le_doc.fit_transform(df["document_id"]) + 1

    df = df.sort_values(["user_id", "topic_name", "start_time"])
    df = df.rename(columns={"topic_name": "skill_name"})

    scaler = MinMaxScaler()
    df["response_time_norm"] = scaler.fit_transform(df[["response_time"]])
    df["difficulty_norm"] = scaler.fit_transform(df[["difficulty"]])

    return df[["user_id", "skill_name", "correct", "document_id_enc",
               "topic_id", "difficulty_norm", "response_time_norm"]]

def build_sequences(df: DataFrame, min_len: int = 2):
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

def tf_data(sequences, max_len=100):
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # lazy import
    xs = [x for x, _ in sequences]
    ys = [y for _, y in sequences]

    if len(xs) == 0:
        return {}, np.array([])

    if max_len is None:
        max_len = max(len(x) for x in xs)

    mask_value = -1.0
    correct_padded = pad_sequences([[c for c, _, _, _, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    # Embedding inputs pad with index 0 (the mask_zero index). An out-of-bounds
    # index like -1 is a stray GPU memory read that intermittently triggers
    # CUDA_ERROR_ILLEGAL_ADDRESS; CPU tolerates it, so it only fails on GPU.
    document_padded = pad_sequences([[d for _, d, _, _, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=0, dtype='int32')
    topic_padded = pad_sequences([[t for _, _, t, _, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=0, dtype='int32')
    difficulty_padded = pad_sequences([[d for _, _, _, d, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    response_time_padded = pad_sequences([[r for _, _, _, _, r, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    user_id_padded = pad_sequences([[u for _, _, _, _, _, u in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')

    # Pad targets (per-timestep predictions)
    ys_padded = pad_sequences(ys, maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    ys_padded = np.expand_dims(ys_padded, -1)  # (B, T) -> (B, T, 1)

    correct_tensor = np.expand_dims(correct_padded, axis=-1)  # (B, T) -> (B, T, 1)
    difficulty_tensor = np.expand_dims(difficulty_padded, axis=-1)
    response_time_tensor = np.expand_dims(response_time_padded, axis=-1)
    user_id_tensor = np.expand_dims(user_id_padded, axis=-1)
    
    xs_dict = {
        'correct': correct_tensor,           # (B, T, 1)
        'document_id': document_padded,      # (B, T)
        'topic_id': topic_padded,            # (B, T)
        'difficulty': difficulty_tensor,     # (B, T, 1)
        'response_time': response_time_tensor, # (B, T, 1)
        'user_id': user_id_tensor,           # (B, T, 1)
    }
    
    return xs_dict, ys_padded 


def build_input(max_len: int, dtype: str, name: str) -> Any:
    from tensorflow.keras.layers import Input
    if dtype == "float32":
        return Input(shape=(max_len, 1), dtype=dtype, name=name)
    else:
        return Input(shape=(max_len,), dtype=dtype, name=name)