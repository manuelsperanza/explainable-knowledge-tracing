import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import numpy as np
import tensorflow as tf
import random

from ..data.format_data import build_sequences, format_df, tf_data
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Concatenate, Input, Reshape, TimeDistributed, Masking
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import L2

tf.get_logger().setLevel(logging.ERROR)

np.random.seed(17)
random.seed(17)
tf.random.set_seed(17)

MASK_VALUE = -1.0

class CustomAUC(tf.keras.metrics.AUC):
    """Custom AUC that ignores masked values (-1.0)."""
    def __init__(self):
        super(CustomAUC, self).__init__(name='auc')

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Flatten from (B, T, 1) to (B*T,) and keep only valid entries.
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])

        valid_mask = tf.not_equal(y_true_flat, MASK_VALUE)
        y_true_valid = tf.boolean_mask(y_true_flat, valid_mask)
        y_pred_valid = tf.boolean_mask(y_pred_flat, valid_mask)

        # Safe to call even if the batch has no valid entries.
        super(CustomAUC, self).update_state(
            y_true=y_true_valid,
            y_pred=y_pred_valid,
            sample_weight=sample_weight
        )

def custom_binary_crossentropy(y_true, y_pred):
    """Binary crossentropy loss that ignores masked values."""
    # Flatten to a simple vector so the loss works in graph mode.
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    # Create mask: 1 where y_true != MASK_VALUE, 0 elsewhere
    mask = tf.cast(tf.not_equal(y_true, MASK_VALUE), y_true.dtype)

    # Replace masked values with 0 before computing loss (avoid invalid values)
    y_true_masked = tf.where(tf.equal(y_true, MASK_VALUE), 0.0, y_true)

    # Compute loss on safe values
    loss = tf.keras.losses.binary_crossentropy(y_true_masked, y_pred)

    # Apply mask to loss
    masked_loss = loss * mask

    # Return mean of non-masked values
    return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-9)

class LSTM_Model():
    def __init__(self, n_documents=4448, n_topics=75, emb_dim=32, hidden_size_1=128,
                 hidden_size_2=64, n_layers=2, dropout=0.122, dropout_dense=0.3,
                 sequence_len=200, learning_rate=0.00485):
        self.sequence_len = sequence_len
        self.metrics = {}
        self.params = {
            'n_documents': n_documents,
            'n_topics': n_topics,
            'emb_dim': emb_dim,
            'hidden_size_1': hidden_size_1,
            'hidden_size_2': hidden_size_2,
            'n_layers': n_layers,
            'dropout': dropout,
            'dropout_dense': dropout_dense,
            'sequence_len': sequence_len,
            'learning_rate': learning_rate
        }

        # Inputs
        correct_input = Input(shape=(sequence_len,), dtype='float32', name='correct')
        document_input = Input(shape=(sequence_len,), dtype='int32', name='document_id')
        topic_input = Input(shape=(sequence_len,), dtype='int32', name='topic_id')
        difficulty_input = Input(shape=(sequence_len,), dtype='float32', name='difficulty')
        response_time_input = Input(shape=(sequence_len,), dtype='float32', name='response_time')
        user_id_input = Input(shape=(sequence_len,), dtype='float32', name='user_id')

        # Embeddings
        doc_emb = Embedding(n_documents + 1, emb_dim, mask_zero=True)(document_input)  # (B, T, emb_dim)
        topic_emb = Embedding(n_topics + 1, emb_dim, mask_zero=True)(topic_input)      # (B, T, emb_dim)

        # Stack features: [emb_doc, emb_topic, correct, difficulty, response_time, user_id]
        correct_expanded = Reshape((sequence_len, 1))(correct_input)                  # (B, T, 1)
        difficulty_expanded = Reshape((sequence_len, 1))(difficulty_input)            # (B, T, 1)
        response_time_expanded = Reshape((sequence_len, 1))(response_time_input)      # (B, T, 1)
        user_id_expanded = Reshape((sequence_len, 1))(user_id_input)                  # (B, T, 1)

        x = Concatenate()([doc_emb, topic_emb, correct_expanded, difficulty_expanded,
                           response_time_expanded, user_id_expanded])                  # (B, T, 2*emb_dim + 4)

        # Masking layer to ignore -1.0 values
        x = Masking(mask_value=MASK_VALUE)(x)

        # LSTM layers
        x = LSTM(hidden_size_1, dropout=dropout, return_sequences=True,
                 use_cudnn=False)(x)
        x = Dropout(dropout_dense)(x)

        if n_layers > 1:
            x = LSTM(hidden_size_2, dropout=dropout, return_sequences=True, use_cudnn=False)(x)
            x = Dropout(dropout_dense)(x)

        # TimeDistributed dense layers for per-timestep prediction
        x = TimeDistributed(Dense(32, activation='relu', kernel_regularizer=L2(0.001)))(x)
        x = Dropout(dropout_dense)(x)
        output = TimeDistributed(Dense(1, activation='sigmoid'))(x)  # (B, T, 1)

        self.model = Model(
            inputs=[correct_input, document_input, topic_input, difficulty_input,
                    response_time_input, user_id_input],
            outputs=output
        )
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=custom_binary_crossentropy,
            metrics=[CustomAUC()]
        )

    def print_params(self):
        output = "\n" + "="*60 + "\n"
        output += "LSTM Model - Parameters\n"
        output += "="*60 + "\n"
        for key, val in self.params.items():
            output += f"  {key:.<40} {val}\n"
        output += "="*60 + "\n"
        print(output)

    def train(self, df):
        lstm_df = format_df(df, "lstm")
        n_documents = lstm_df['document_id_enc'].max() + 1
        n_topics = int(lstm_df['topic_id'].max()) + 1

        self.__init__(n_documents=n_documents, n_topics=n_topics)

        sequences = build_sequences(lstm_df)
        train_sequences, test_sequences = train_test_split(sequences, test_size=0.2, shuffle=False)

        self.X_train, self.y_train = tf_data(train_sequences, max_len=self.sequence_len)
        self.X_test, self.y_test = tf_data(test_sequences, max_len=self.sequence_len)

        early_stop = EarlyStopping(patience=3, restore_best_weights=True, monitor='val_auc', mode='max')
        self.history = self.model.fit(
            self.X_train,
            self.y_train,
            epochs=100,
            batch_size=64,
            validation_data=(self.X_test, self.y_test),
            callbacks=[early_stop],
            verbose=0
        )

    def evaluate(self):
        from sklearn.metrics import accuracy_score

        final_val_auc = self.history.history['val_auc'][-1]

        # Compute accuracy by rounding predictions
        y_pred_rounded = np.round(self.model.predict(self.X_test, verbose=0))
        y_test_flat = self.y_test.reshape(-1)
        y_pred_flat = y_pred_rounded.reshape(-1)

        # Only consider non-masked values (-1.0)
        valid_mask = y_test_flat != MASK_VALUE
        accuracy = accuracy_score(y_test_flat[valid_mask], y_pred_flat[valid_mask])

        self.metrics['auc'] = final_val_auc
        self.metrics['accuracy'] = accuracy

        self._print_metrics()
        result = {
            'model_name': 'LSTM',
            'params': self.params,
            'metrics': self.metrics
        }
        return result

    def _print_metrics(self):
        output = "\n" + "="*60 + "\n"
        output += "LSTM Model - Results\n"
        output += "="*60 + "\n"
        output += "\nMetrics:\n"
        output += "-" * 60 + "\n"
        for key, val in self.metrics.items():
            if isinstance(val, float):
                output += f"  {key.upper():.<40} {val:.4f}\n"
            else:
                output += f"  {key.upper():.<40} {val}\n"
        output += "="*60 + "\n"
        print(output)

    def _print_copyable_result(self, result):
        import pprint
        output = "\n" + "="*60 + "\n"
        output += "Copy and paste this into the last cell:\n"
        output += "="*60 + "\n"
        output += "lstm_results = "
        output += pprint.pformat(result)
        output += "\n" + "="*60 + "\n"
        print(output)

    def run(self, df):
        self.print_params()
        self.train(df)
        return self.evaluate()
    

    def get_train_data(self):
        return self.X_train, self.y_train