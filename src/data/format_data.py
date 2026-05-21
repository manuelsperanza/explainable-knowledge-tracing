import os
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# NOTE: tensorflow is imported lazily inside tf_data() to avoid grabbing
# all GPU memory at module load time, which would conflict with PyTorch.
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def format_df(df, model_type:str):
    if model_type == "bkt":
        return format_df_bkt(df)
    elif model_type == "lstm":
        return format_df_lstm(df)
    elif model_type == "dkvmn":
        return format_df_dkvmn(df)

def format_df_bkt(df):
    df = df.copy()
    df['correct'] = df['correct'].astype(int)
    df = df.sort_values(['user_id', 'topic_name', 'start_time'])
    df['order_id'] = df.groupby(['user_id', 'topic_name']).cumcount()
    df = df.rename(columns={
        'topic_name': 'skill_name'
    })
    df_pybkt = df[['user_id', 'skill_name', 'correct', 'order_id']]
    return df_pybkt


def split_sequences(df, model_type: str, test_size: float = 0.2, random_state: int = 17):
    users = df["user_id"].drop_duplicates().to_numpy()
    train_users, test_users = train_test_split(
        users,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    train_df = df[df["user_id"].isin(train_users)].reset_index(drop=True)
    test_df = df[df["user_id"].isin(test_users)].reset_index(drop=True)
    return train_df, test_df

def format_df_lstm(df):
    df = df.copy()
    df['correct'] = df['correct'].astype(int)

    df['difficulty'] = df['difficulty'].fillna(df['difficulty'].median())
    df['response_time'] = df['response_time'].fillna(df['response_time'].median())
    df['topic_id'] = df['topic_id'].fillna(df['topic_id'].median()).astype(int)

    # Encode document_id as integer
    from sklearn.preprocessing import LabelEncoder
    le_doc = LabelEncoder()
    df['document_id_enc'] = le_doc.fit_transform(df['document_id']) + 1  # +1 to avoid 0 for padding

    df = df.sort_values(['user_id', 'topic_name', 'start_time'])
    df = df.rename(columns={'topic_name': 'skill_name'})

    scaler = MinMaxScaler()
    df['response_time_norm'] = scaler.fit_transform(df[['response_time']])
    df['difficulty_norm'] = scaler.fit_transform(df[['difficulty']])

    return df[['user_id', 'skill_name', 'correct', 'document_id_enc', 'topic_id', 'difficulty_norm', 'response_time_norm']]

def build_sequences(df, min_len=2):
    sequences = []
    grouped = df.groupby(['user_id', 'skill_name'])

    # Normalize user_id to [0, 1] range
    user_id_min = df['user_id'].min()
    user_id_max = df['user_id'].max()

    for (user_id, _), g in grouped:
        correct_seq = g['correct'].tolist()
        document_seq = g['document_id_enc'].tolist()
        topic_seq = g['topic_id'].tolist()
        difficulty_seq = g['difficulty_norm'].tolist()
        response_time_seq = g['response_time_norm'].tolist()
        user_id_norm = (user_id - user_id_min) / (user_id_max - user_id_min)

        if len(correct_seq) < min_len:
            continue

        # Input: indices 0..T-2, Target: indices 1..T-1 (predict next step at each timestep)
        x = list(zip(correct_seq[:-1], document_seq[:-1], topic_seq[:-1], difficulty_seq[:-1],
                     response_time_seq[:-1], [user_id_norm] * (len(correct_seq) - 1)))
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
    document_padded = pad_sequences([[d for _, d, _, _, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='int32')
    topic_padded = pad_sequences([[t for _, _, t, _, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='int32')
    difficulty_padded = pad_sequences([[d for _, _, _, d, _, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    response_time_padded = pad_sequences([[r for _, _, _, _, r, _ in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    user_id_padded = pad_sequences([[u for _, _, _, _, _, u in x] for x in xs], maxlen=max_len, padding='post', value=mask_value, dtype='float32')

    # Pad targets (per-timestep predictions)
    ys_padded = pad_sequences(ys, maxlen=max_len, padding='post', value=mask_value, dtype='float32')
    ys_padded = np.expand_dims(ys_padded, -1)  # (B, T) -> (B, T, 1)

    xs_dict = {
        'correct': correct_padded,
        'document_id': document_padded,
        'topic_id': topic_padded,
        'difficulty': difficulty_padded,
        'response_time': response_time_padded,
        'user_id': user_id_padded,
    }

    return xs_dict, ys_padded


def format_df_dkvmn(df, n_diff_bins=5):
    """
    Reproduit la logique de conversion_v2.py en mémoire.

    Retourne un dict avec :
        - q_arr    : np.ndarray (N, max_seq_len) int64  — indices document, 0=pad
        - qa_arr   : np.ndarray (N, max_seq_len) int64  — indices qa,       0=pad
        - t_arr    : np.ndarray (N, max_seq_len) int64  — indices topic,    0=pad
        - d_arr    : np.ndarray (N, max_seq_len) int64  — difficulty bucket, 0=pad
        - meta : dict avec n_question, n_topic, n_difficulty, mappings
    """
    import math

    df = df.copy()
    df['binary_correct'] = (df['correct'] == 1).astype(int)
    df = df.sort_values(['user_id', 'start_time'])

    all_questions = sorted(df['document_id'].dropna().unique())
    question_to_idx = {q: i + 1 for i, q in enumerate(all_questions)}
    n_questions = len(question_to_idx)

    df['topic_key'] = df['topic_id'].fillna(-1).astype(int).astype(str)
    all_topics = sorted(df['topic_key'].unique())
    topic_to_idx = {t: i + 1 for i, t in enumerate(all_topics)}
    n_topics = len(topic_to_idx)

    df['diff_bucket'] = 0
    valid_diff = df['difficulty'].notna()
    if valid_diff.sum() > 0:
        df.loc[valid_diff, 'diff_bucket'] = pd.qcut(
            df.loc[valid_diff, 'difficulty'],
            q=n_diff_bins,
            labels=False,
            duplicates='drop'
        ).astype(int) + 1   # 1-indexed
    n_difficulties = int(df['diff_bucket'].max())

    q_seqs, qa_seqs, t_seqs, d_seqs = [], [], [], []

    for user_id, group in df.groupby('user_id'):
        qs  = [question_to_idx[q] for q in group['document_id']]
        ans = group['binary_correct'].tolist()
        ts  = [topic_to_idx[t] for t in group['topic_key']]
        ds  = group['diff_bucket'].tolist()

        # Découper en chunks de max_seq_len si nécessaire
        # (identique au comportement de load_data_v2.py)
        seqlen = 200
        n_split = math.ceil(len(qs) / seqlen)
        for k in range(n_split):
            start = k * seqlen
            end   = min((k + 1) * seqlen, len(qs))
            q_seqs.append(qs[start:end])
            qa_seqs.append([q + a * n_questions
                            for q, a in zip(qs[start:end], ans[start:end])])
            t_seqs.append(ts[start:end])
            d_seqs.append(ds[start:end])

    # ── Padding (0) → arrays numpy ────────────────────────────────────────
    N      = len(q_seqs)
    max_len = seqlen

    q_arr  = np.zeros((N, max_len), dtype=np.int64)
    qa_arr = np.zeros((N, max_len), dtype=np.int64)
    t_arr  = np.zeros((N, max_len), dtype=np.int64)
    d_arr  = np.zeros((N, max_len), dtype=np.int64)

    for j in range(N):
        L = len(q_seqs[j])
        q_arr[j,  :L] = q_seqs[j]
        qa_arr[j, :L] = qa_seqs[j]
        t_arr[j,  :L] = t_seqs[j]
        d_arr[j,  :L] = d_seqs[j]

    meta = {
        'n_question':    n_questions,
        'n_topic':       n_topics,
        'n_difficulty':  n_difficulties,
        'question_to_idx': question_to_idx,
        'topic_to_idx':    topic_to_idx,
    }

    return {
        'q_arr':  q_arr,
        'qa_arr': qa_arr,
        't_arr':  t_arr,
        'd_arr':  d_arr,
        'meta':   meta,
    }