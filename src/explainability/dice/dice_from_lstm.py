import pandas as pd
from IPython.display import display

from src.explainability.dice.core import DiCE
from src.models.lstm import LSTM_Model

import numpy as np
import tensorflow as tf
import dice_ml

def get_dice_data_from_lstm(model: LSTM_Model):
    X, y = model.get_train_data()

    y = y[:, -1, 0]

    valid_mask = y != -1.0

    y = y[valid_mask]

    flat_parts = []

    feature_names = []

    for i, (name, x) in enumerate(X.items()):

        x = x[valid_mask]

        x_flat = x.reshape(x.shape[0], -1)

        flat_parts.append(x_flat)

        for t in range(x_flat.shape[1]):
            feature_names.append(f"feature_{i}_{t}")

    X_flat = np.concatenate(flat_parts, axis=1).astype(np.float64)
    df = pd.DataFrame(X_flat, columns=feature_names)
    df['target'] = y.astype(int)

    return df, feature_names



class LSTMWrapper(tf.keras.Model):

    def __init__(self, model, sequence_len):
        super().__init__()

        self.model = model
        self.sequence_len = sequence_len

    @tf.function(reduce_retracing=True)
    def call(self, inputs):
        split_size = self.sequence_len
        # correct is binary — snap so the model always sees {0,1}
        # even when DiCE samples fractional values like 0.7.
        correct = tf.round(inputs[:, 0:split_size])
        document = tf.cast(
            inputs[:, split_size:2*split_size],
            tf.int32
        )

        topic = tf.cast(
            inputs[:, 2*split_size:3*split_size],
            tf.int32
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
            user_id
        ])
        return tf.squeeze(preds[:, -1, :], axis=-1)


class DiCEFromLstm(DiCE):
    def __init__(self, model : LSTM_Model):
        df, feature_names = get_dice_data_from_lstm(model)
        self.sequence_len = model.sequence_len
        wrapper = LSTMWrapper(
            model.model,
            model.sequence_len
        )
        super().__init__(
            dataframe=df,
            feature_names=feature_names,
            wrapper_model=wrapper
        )
        # DiCE internally casts all continuous features to float32, but pandas
        # raises on assigning float64 scalars into float32 columns during CF
        # generation. Force the stored data back to float64 as a workaround.
        data_iface = self.exp.data_interface
        for col in data_iface.continuous_feature_names:
            data_iface.data_df[col] = data_iface.data_df[col].astype(np.float64)

    _FEATURE_LABELS = {
        0: 'correct',
        1: 'document_id',
        2: 'topic_id',
        3: 'difficulty',
        4: 'response_time',
        5: 'user_id',
    }

    def _readable_col(self, col):
        _, feat_idx, t = col.split('_')
        return f"{self._FEATURE_LABELS.get(int(feat_idx), col)}_t{t}"

    def visualize_diff(self, query_df, cf):
        cfs_df = cf.cf_examples_list[0].final_cfs_df
        if cfs_df is None or len(cfs_df) == 0:
            print("No counterfactuals found.")
            return

        changed = [
            c for c in query_df.columns
            if not (cfs_df[c].values == query_df[c].values[0]).all()
        ]
        if not changed:
            print("No features changed (model boundary may be too sharp).")
            return

        rename = {c: self._readable_col(c) for c in changed}
        correct_cols = [c for c in changed if c.startswith("feature_0_")]

        q = query_df[changed].rename(columns=rename)
        q.insert(0, 'outcome', cf.cf_examples_list[0].test_instance_df['target'].values[0])

        r = cfs_df[changed].copy().reset_index(drop=True)
        for c in correct_cols:
            r[c] = r[c].round().astype(int)
        r = r.rename(columns=rename)
        r.insert(0, 'outcome', cfs_df['target'].values)

        print("Query (original):")
        display(q)
        print("Counterfactuals (changed columns only):")
        display(r)

    def explain(self, query_df, last_n_steps=10, sample_size=200, limit_steps=5):
        # Only vary the last `last_n_steps` timesteps of the mutable features
        # (correct=0, difficulty=3, response_time=4). Varying all 200 timesteps
        # of 3 features (600 columns) makes DiCE's random sampler intractable.
        min_t = self.sequence_len - last_n_steps
        features_to_vary = [
            c for c in query_df.columns
            if "feature_1_" not in c   # document_id — fixed
            and "feature_2_" not in c  # topic_id    — fixed
            and "feature_5_" not in c  # user_id     — fixed
            and int(c.split("_")[-1]) >= min_t
        ]

        # Constrain correct_* features to {0, 1} — they are binary but DiCE
        # treats them as continuous and would otherwise sample outside [0, 1].
        permitted_range = {
            c: [0.0, 1.0]
            for c in features_to_vary
            if c.startswith("feature_0_")
        }

        # limit_steps_ls caps how many outer-loop rounds DiCE runs
        # (it tries varying 1 feature, then 2, then 3... up to limit_steps).
        # Total LSTM calls = limit_steps × sample_size.
        cf = self.exp.generate_counterfactuals(
            query_df,
            total_CFs=3,
            desired_class="opposite",
            features_to_vary=features_to_vary,
            permitted_range=permitted_range,
            sample_size=sample_size,
            limit_steps_ls=limit_steps,
            posthoc_sparsity_param=None
        )
        return cf