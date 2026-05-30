import numpy as np
from pandas import DataFrame

from src.models.lstm.core import LSTM


def get_dice_data_from_lstm(model: LSTM) -> tuple[DataFrame, list[str]]:
    X, y = model.get_train_data()

    y = y[:, -1, 0]

    valid_mask = y != -1.0

    y = y[valid_mask]

    flat_parts: list[np.ndarray] = []

    feature_names: list[str] = []

    for i, x in enumerate(X.values()):

        x_valid = x[valid_mask]

        x_flat = x_valid.reshape(x_valid.shape[0], -1)

        flat_parts.append(x_flat)

        feature_names.extend(f"feature_{i}_{t}" for t in range(x_flat.shape[1]))

    X_flat = np.concatenate(flat_parts, axis=1).astype(np.float64)
    df = DataFrame(X_flat, columns=feature_names)
    df["target"] = y.astype(int)

    return df, feature_names
