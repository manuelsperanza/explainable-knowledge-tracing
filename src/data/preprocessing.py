from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_lernnavi_candidates = [
    PROJECT_ROOT / 'Lernnavi',
    PROJECT_ROOT.parent / 'Lernnavi',
    *(PROJECT_ROOT.parent.glob('Lernnavi*') if PROJECT_ROOT.parent.exists() else []),
]
DATA_PATH = next(
    (p / 'Lernnavi' if (p / 'Lernnavi').exists() else p
     for p in _lernnavi_candidates if p.exists()),
    PROJECT_ROOT / 'Lernnavi'
)
MODULE_DIR = Path(__file__).resolve().parent.parent.parent  # mlbd project root

assert DATA_PATH.exists(), f"Data directory not found: {DATA_PATH}"

for filename in ['documents.csv', 'topics_translated.csv', 'topic_trees.csv']:
    filepath = DATA_PATH / filename
    assert filepath.exists(), f"{filename} not found in {DATA_PATH}"

# transactions.csv may only exist as .gz
_transactions_path = DATA_PATH / 'transactions.csv'
_transactions_gz_path = DATA_PATH / 'transactions.csv.gz'
assert _transactions_path.exists() or _transactions_gz_path.exists(), \
    f"transactions.csv(.gz) not found in {DATA_PATH}"

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import shutil

PLOT_DIR = "Preprocessing_plot"
MIN_INTERACTIONS = 10


def _setup_plot_dir():
    if os.path.exists(PLOT_DIR):
        shutil.rmtree(PLOT_DIR)
    os.makedirs(PLOT_DIR)


def _save_plot(filename):
    plt.show()
    plt.close()


def preprocess_data():
    """
    Run the full KT preprocessing pipeline and return the final dataset.

    Parameters
    ----------
    data_path : str
        Path to the directory containing: transactions.csv, documents.csv,
        topic_trees.csv (stored as a folder), and topics_translated.csv.

    Returns
    -------
    kt_data : pd.DataFrame
        Preprocessed dataset ready for Knowledge Tracing models with columns:
        user_id, document_id, topic_id, topic_name, is_math, correct,
        start_time, response_time, session_id, session_type, difficulty,
        question_type, evaluation.
    """
    _setup_plot_dir()
    data_path = DATA_PATH

    # ── Load data ──────────────────────────────────────────────────────────
    _tx_path = os.path.join(data_path, 'transactions.csv')
    if not os.path.exists(_tx_path):
        _tx_path = os.path.join(data_path, 'transactions.csv.gz')
    transactions = pd.read_csv(_tx_path)
    documents    = pd.read_csv(os.path.join(data_path, 'documents.csv'))

    print("Transactions:", transactions.shape)
    print("Documents:   ", documents.shape)

    # ── STEP 2a: Drop transactions with no evaluation ──────────────────────
    print(f"\nTransactions before dropping NaN evaluation: {len(transactions):,}")
    trans_clean = transactions.dropna(subset=['evaluation']).copy()
    print(f"Transactions after dropping NaN evaluation:  {len(trans_clean):,}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    eval_counts_raw = transactions['evaluation'].value_counts(dropna=False)
    colors_raw = ['#2ecc71', '#f39c12', '#e74c3c', '#95a5a6']
    axes[0].bar(eval_counts_raw.index.fillna('NaN'), eval_counts_raw.values, color=colors_raw)
    axes[0].set_title('Raw Evaluation Distribution (incl. NaN)', fontsize=13)
    axes[0].set_ylabel('Count')
    for i, v in enumerate(eval_counts_raw.values):
        axes[0].text(i, v + 10000, f'{v:,}\n({v/len(transactions)*100:.1f}%)',
                     ha='center', fontsize=9)
    eval_counts = trans_clean['evaluation'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    axes[1].bar(eval_counts.index, eval_counts.values, color=colors)
    axes[1].set_title('Evaluation Distribution (NaN removed)', fontsize=13)
    axes[1].set_ylabel('Count')
    for i, v in enumerate(eval_counts.values):
        axes[1].text(i, v + 10000, f'{v:,}\n({v/len(trans_clean)*100:.1f}%)',
                     ha='center', fontsize=9)
    plt.tight_layout()
    _save_plot('01_evaluation_distribution.png')

    # ── STEP 2b: Binarize evaluation (CORRECT=1, PARTIAL+WRONG=0) ─────────
    trans_clean['correct'] = (trans_clean['evaluation'] == 'CORRECT').astype(int)
    print(f"Accuracy rate after binarization: {trans_clean['correct'].mean():.3f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    binary_counts = trans_clean['correct'].value_counts().sort_index()
    bars = ax.bar(['Incorrect (0)\n(WRONG + PARTIAL)', 'Correct (1)'],
                  binary_counts.values, color=['#e74c3c', '#2ecc71'])
    ax.set_title('Binarized Evaluation Distribution\n(PARTIAL treated as Incorrect)', fontsize=13)
    ax.set_ylabel('Count')
    for bar, v in zip(bars, binary_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, v + 10000,
                f'{v:,}\n({v/len(trans_clean)*100:.1f}%)', ha='center', fontsize=10)
    plt.tight_layout()
    _save_plot('02_binary_evaluation.png')

    # ── STEP 2c: Compute response time and remove outliers ─────────────────
    trans_clean['start_time']  = pd.to_datetime(trans_clean['start_time'])
    trans_clean['commit_time'] = pd.to_datetime(trans_clean['commit_time'])
    trans_clean['response_time'] = (
        trans_clean['commit_time'] - trans_clean['start_time']
    ).dt.total_seconds()

    print("\n=== Response time statistics (seconds) ===")
    print(trans_clean['response_time'].describe())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].hist(trans_clean['response_time'], bins=100, color='#3498db', edgecolor='white')
    axes[0].set_title('Response Time - Full Distribution', fontsize=13)
    axes[0].set_xlabel('Seconds')
    axes[0].set_ylabel('Count')
    axes[0].axvline(x=1800, color='red', linestyle='--', label='30 min threshold')
    axes[0].legend()
    valid_rt = trans_clean[
        (trans_clean['response_time'] >= 0) & (trans_clean['response_time'] <= 1800)
    ]['response_time']
    axes[1].hist(valid_rt, bins=100, color='#3498db', edgecolor='white')
    axes[1].set_title('Response Time - Zoomed (0-30 min)', fontsize=13)
    axes[1].set_xlabel('Seconds')
    axes[1].set_ylabel('Count')
    short_rt = trans_clean[
        (trans_clean['response_time'] >= 0) & (trans_clean['response_time'] <= 300)
    ]['response_time']
    axes[2].hist(short_rt, bins=100, color='#3498db', edgecolor='white')
    axes[2].set_title('Response Time - Zoomed (0-5 min)', fontsize=13)
    axes[2].set_xlabel('Seconds')
    axes[2].set_ylabel('Count')
    plt.tight_layout()
    _save_plot('03_response_time_distribution.png')

    outlier_mask = (trans_clean['response_time'] < 0) | (trans_clean['response_time'] > 1800)
    print(f"Negative response times:    {(trans_clean['response_time'] < 0).sum():,}")
    print(f"Response times > 30 min:    {(trans_clean['response_time'] > 1800).sum():,}")
    print(f"Total outliers removed:     {outlier_mask.sum():,} ({outlier_mask.mean()*100:.2f}%)")
    trans_clean = trans_clean[~outlier_mask].copy()
    print(f"Transactions after removing outliers: {len(trans_clean):,}")

    # ── STEP 2d: Keep session-based transactions only ──────────────────────
    # Capture count before filtering (used in pipeline summary plot)
    n_session_in_clean = int(trans_clean['session_id'].notna().sum())

    print(f"\nWith session_id:    {trans_clean['session_id'].notna().sum():,}")
    print(f"Without session_id: {trans_clean['session_id'].isna().sum():,}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    session_counts = [trans_clean['session_id'].notna().sum(),
                      trans_clean['session_id'].isna().sum()]
    axes[0].pie(session_counts,
                labels=['With session_id\n(Learn/Level-check)',
                        'Without session_id\n(Challenges/Other)'],
                autopct='%1.1f%%', colors=['#3498db', '#e74c3c'],
                startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Session-based vs Non-session Transactions', fontsize=13)
    session_with = trans_clean[trans_clean['session_id'].notna()]
    stype_counts = session_with['session_type'].value_counts().sort_index()
    axes[1].bar(['Learn (type 1)', 'Level-check (type 2)'],
                stype_counts.values, color=['#2ecc71', '#9b59b6'])
    axes[1].set_title('Session Type Distribution\n(Session-based transactions only)', fontsize=13)
    axes[1].set_ylabel('Count')
    for i, v in enumerate(stype_counts.values):
        axes[1].text(i, v + 5000, f'{v:,}\n({v/len(session_with)*100:.1f}%)',
                     ha='center', fontsize=10)
    plt.tight_layout()
    _save_plot('04_session_vs_challenge.png')

    trans_sessions = trans_clean[trans_clean['session_id'].notna()].copy()
    print(f"Keeping only session-based transactions: {len(trans_sessions):,}")

    # ── STEP 2e: Sort by user_id and start_time ────────────────────────────
    trans_sessions = trans_sessions.sort_values(['user_id', 'start_time']).reset_index(drop=True)

    # ── STEP 2f: Remove users with too few interactions ────────────────────
    interactions_per_user = trans_sessions.groupby('user_id').size()
    print("\n=== Interactions per user statistics ===")
    print(interactions_per_user.describe())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(interactions_per_user.values, bins=100, color='#3498db', edgecolor='white')
    axes[0].set_title('Interactions per User - Full Distribution', fontsize=13)
    axes[0].set_xlabel('Number of interactions')
    axes[0].set_ylabel('Number of users')
    axes[0].axvline(x=MIN_INTERACTIONS, color='red', linestyle='--',
                    label=f'Threshold = {MIN_INTERACTIONS}')
    axes[0].legend()
    axes[1].hist(interactions_per_user[interactions_per_user <= 200].values,
                 bins=100, color='#3498db', edgecolor='white')
    axes[1].set_title('Interactions per User - Zoomed (0-200)', fontsize=13)
    axes[1].set_xlabel('Number of interactions')
    axes[1].set_ylabel('Number of users')
    axes[1].axvline(x=MIN_INTERACTIONS, color='red', linestyle='--',
                    label=f'Threshold = {MIN_INTERACTIONS}')
    axes[1].legend()
    plt.tight_layout()
    _save_plot('05_interactions_per_user.png')

    active_users  = interactions_per_user[interactions_per_user >= MIN_INTERACTIONS].index
    users_removed = trans_sessions['user_id'].nunique() - len(active_users)
    trans_sessions = trans_sessions[trans_sessions['user_id'].isin(active_users)].copy()
    print(f"Users removed (< {MIN_INTERACTIONS} interactions): {users_removed:,}")
    print(f"Users remaining:                                    {len(active_users):,}")
    print(f"Transactions after user filtering:                  {len(trans_sessions):,}")

    # Plot 06: Pipeline summary
    fig, ax = plt.subplots(figsize=(10, 6))
    steps = [
        f'Raw transactions\n({len(transactions):,})',
        f'Drop NaN evaluation\n({len(transactions) - transactions["evaluation"].isna().sum():,})',
        f'Remove time outliers\n({len(trans_clean):,})',
        f'Session-based only\n({n_session_in_clean:,})',
        f'Min {MIN_INTERACTIONS} interactions\n({len(trans_sessions):,})',
    ]
    values = [
        len(transactions),
        len(transactions) - transactions['evaluation'].isna().sum(),
        len(trans_clean),
        n_session_in_clean,
        len(trans_sessions),
    ]
    bars = ax.barh(range(len(steps)), values,
                   color=['#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#e74c3c'])
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels(steps, fontsize=11)
    ax.set_xlabel('Number of transactions', fontsize=12)
    ax.set_title('Preprocessing Pipeline: Data Reduction at Each Step', fontsize=14)
    ax.invert_yaxis()
    for bar, v in zip(bars, values):
        ax.text(v + 10000, bar.get_y() + bar.get_height()/2,
                f'{v:,}', va='center', fontsize=10)
    plt.tight_layout()
    _save_plot('06_preprocessing_pipeline_summary.png')

    # ── STEP 3a: Extract estimated difficulty from documents ───────────────
    def get_difficulty(doc):
        try:
            parsed = json.loads(doc)
            meta = parsed.get('metaData')
            if meta is not None:
                return meta.get('estimatedDifficulty')
        except (json.JSONDecodeError, TypeError):
            return None
        return None

    documents['difficulty'] = documents['content'].apply(get_difficulty)
    print("\n=== Difficulty scale analysis ===")
    print(documents['difficulty'].value_counts().sort_index())

    colors_diff = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    diff_counts = documents['difficulty'].value_counts().sort_index()
    bars = axes[0].bar(['1\n(Easy)', '2\n(Medium)', '3\n(Hard)', '4\n(Very Hard)'],
                       diff_counts.values, color=colors_diff)
    axes[0].set_title('Distribution of Estimated Difficulty\n(Scale: 1=Easy to 4=Very Hard)',
                      fontsize=13)
    axes[0].set_xlabel('Difficulty Level')
    axes[0].set_ylabel('Number of Document Versions')
    for bar, v in zip(bars, diff_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 200,
                     f'{v:,}\n({v/diff_counts.sum()*100:.1f}%)', ha='center', fontsize=10)
    doc_with_diff = documents[documents['difficulty'].notna()]
    type_diff = (doc_with_diff.groupby('type')['difficulty']
                 .agg(['mean', 'count'])
                 .sort_values('mean'))
    type_diff = type_diff[type_diff['count'] >= 10]
    axes[1].barh(type_diff.index, type_diff['mean'], color='#3498db')
    axes[1].set_title('Mean Difficulty by Question Type\n(Types with ≥ 10 documents)', fontsize=13)
    axes[1].set_xlabel('Mean Estimated Difficulty')
    axes[1].axvline(x=2.0, color='red', linestyle='--', alpha=0.5, label='Overall median (2.0)')
    axes[1].legend()
    plt.tight_layout()
    _save_plot('07_difficulty_distribution.png')

    # ── STEP 3b: Merge difficulty into transactions ────────────────────────
    doc_info = (documents[['document_id', 'version', 'type', 'difficulty']]
                .copy()
                .rename(columns={'version': 'document_version', 'type': 'question_type'}))

    print(f"\nTransactions before merge: {len(trans_sessions):,}")
    trans_enriched = trans_sessions.merge(doc_info, on=['document_id', 'document_version'],
                                          how='left')
    print(f"Transactions after merge:  {len(trans_enriched):,}")

    if len(trans_enriched) > len(trans_sessions):
        print("WARNING: Merge created extra rows. Deduplicating on transaction_id...")
        trans_enriched = trans_enriched.drop_duplicates(subset=['transaction_id'], keep='first')
        print(f"After deduplication: {len(trans_enriched):,}")

    print(f"\nWith difficulty:    {trans_enriched['difficulty'].notna().sum():,} "
          f"({trans_enriched['difficulty'].notna().mean()*100:.1f}%)")
    print(f"Without difficulty: {trans_enriched['difficulty'].isna().sum():,} "
          f"({trans_enriched['difficulty'].isna().mean()*100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    coverage = [trans_enriched['difficulty'].notna().sum(),
                trans_enriched['difficulty'].isna().sum()]
    axes[0].pie(coverage,
                labels=['With difficulty\n(usable as feature)', 'Without difficulty\n(missing)'],
                autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Difficulty Coverage in Transactions\nAfter Merging with Documents Table',
                      fontsize=13)
    diff_trans_counts = trans_enriched['difficulty'].dropna().value_counts().sort_index()
    bars = axes[1].bar(['1\n(Easy)', '2\n(Medium)', '3\n(Hard)', '4\n(Very Hard)'],
                       diff_trans_counts.values, color=colors_diff)
    axes[1].set_title('Difficulty Distribution in Transactions\n'
                      '(What students actually encounter)', fontsize=13)
    axes[1].set_xlabel('Difficulty Level')
    axes[1].set_ylabel('Number of Transactions')
    for bar, v in zip(bars, diff_trans_counts.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, v + 3000,
                     f'{v:,}\n({v/diff_trans_counts.sum()*100:.1f}%)', ha='center', fontsize=9)
    plt.tight_layout()
    _save_plot('08_difficulty_coverage.png')

    # ── STEP 3c: Enrich with topic information ─────────────────────────────
    # topic_trees.csv may be a real CSV file OR a folder whose filenames
    # encode the CSV rows – handle both cases.
    topic_trees_path = os.path.join(data_path, 'topic_trees.csv')
    if os.path.isfile(topic_trees_path):
        topic_trees = pd.read_csv(topic_trees_path)
    elif os.path.isdir(topic_trees_path):
        file_names = os.listdir(topic_trees_path)
        header = None
        data_rows = []
        for f in file_names:
            clean = f.replace(' (0)', '').strip()
            if any(c.isalpha() for c in clean):
                header = clean.split(',')
            else:
                data_rows.append(clean.split(','))
        topic_trees = pd.DataFrame(data_rows, columns=header)
        for col in topic_trees.columns:
            topic_trees[col] = topic_trees[col].replace('', pd.NA)
            topic_trees[col] = pd.to_numeric(topic_trees[col], errors='coerce')
    else:
        raise FileNotFoundError(f"topic_trees.csv not found at {topic_trees_path}")
    print(f"\ntopic_trees: {topic_trees.shape}")

    topics = pd.read_csv(os.path.join(data_path, 'topics_translated.csv'))
    print(f"Total topics: {len(topics)} | Math: {int(topics['math'].sum())} | "
          f"German: {int((topics['math'] == 0).sum())}")

    # Flag error/deleted topics (informational only)
    error_keywords = ['delete', 'error', 'invalid', 'mistake']
    error_topic_ids = set()
    for kw in error_keywords:
        mask = topics['description'].str.lower().str.contains(kw, na=False)
        if mask.sum() > 0:
            error_topic_ids.update(topics[mask]['id'].tolist())
    print(f"Error/deleted topic IDs found: {len(error_topic_ids)}")

    topic_info = (topics[['id', 'name', 'math']]
                  .copy()
                  .rename(columns={'id': 'topic_id', 'name': 'topic_name', 'math': 'is_math'}))
    # Ensure topic_id dtypes match to avoid silent merge failures
    topic_info['topic_id'] = pd.to_numeric(topic_info['topic_id'], errors='coerce')
    trans_enriched['topic_id'] = pd.to_numeric(trans_enriched['topic_id'], errors='coerce')
    trans_enriched = trans_enriched.merge(topic_info, on='topic_id', how='left')

    print(f"\nMath transactions:    {(trans_enriched['is_math'] == 1).sum():,} "
          f"({(trans_enriched['is_math'] == 1).mean()*100:.1f}%)")
    print(f"German transactions:  {(trans_enriched['is_math'] == 0).sum():,} "
          f"({(trans_enriched['is_math'] == 0).mean()*100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    subject_counts = trans_enriched['is_math'].value_counts().sort_index()
    valid_counts = [subject_counts.get(0, 0), subject_counts.get(1, 0)]
    axes[0].pie(valid_counts, labels=['German (Deutsch)', 'Math'],
                autopct='%1.1f%%', colors=['#e74c3c', '#3498db'],
                startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Subject Distribution in Transactions', fontsize=13)
    topic_counts = (trans_enriched.groupby('topic_name').size()
                    .sort_values(ascending=True).tail(15))
    axes[1].barh(topic_counts.index, topic_counts.values, color='#3498db')
    axes[1].set_title('Top 15 Most Common Topics\n(Knowledge Components for KT)', fontsize=13)
    axes[1].set_xlabel('Number of transactions')
    plt.tight_layout()
    _save_plot('09_topic_distribution.png')

    # ── STEP 3d: Select final columns ─────────────────────────────────────
    kt_columns = [
        'user_id', 'document_id', 'topic_id', 'topic_name', 'is_math',
        'correct', 'start_time', 'response_time', 'session_id', 'session_type',
        'difficulty', 'question_type', 'evaluation',
    ]
    kt_data = trans_enriched[kt_columns].copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    correct_counts = kt_data['correct'].value_counts().sort_index()
    axes[0, 0].bar(['Incorrect (0)', 'Correct (1)'], correct_counts.values,
                   color=['#e74c3c', '#2ecc71'])
    axes[0, 0].set_title(f'Label Distribution\n(Accuracy: {kt_data["correct"].mean():.3f})',
                         fontsize=12)
    axes[0, 0].set_ylabel('Count')
    for i, v in enumerate(correct_counts.values):
        axes[0, 0].text(i, v + 3000, f'{v:,}', ha='center', fontsize=10)
    diff_counts_kt = kt_data['difficulty'].dropna().value_counts().sort_index()
    bars = axes[0, 1].bar([f'Level {int(k)}' for k in diff_counts_kt.index],
                          diff_counts_kt.values, color=colors_diff[:len(diff_counts_kt)])
    axes[0, 1].set_title('Question Difficulty Distribution', fontsize=12)
    axes[0, 1].set_ylabel('Count')
    for bar, v in zip(bars, diff_counts_kt.values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, v + 2000,
                        f'{v:,}', ha='center', fontsize=9)
    interactions = kt_data.groupby('user_id').size()
    axes[1, 0].hist(interactions.values, bins=50, color='#3498db', edgecolor='white')
    axes[1, 0].set_title(f'Interactions per User\n'
                         f'(Mean: {interactions.mean():.0f}, Median: {interactions.median():.0f})',
                         fontsize=12)
    axes[1, 0].set_xlabel('Number of interactions')
    axes[1, 0].set_ylabel('Number of users')
    subject_counts_kt = kt_data['is_math'].value_counts().sort_index()
    valid_counts_kt = [subject_counts_kt.get(0, 0), subject_counts_kt.get(1, 0)]
    axes[1, 1].pie(valid_counts_kt, labels=['German', 'Math'],
                   autopct='%1.1f%%', colors=['#e74c3c', '#3498db'],
                   startangle=90, textprops={'fontsize': 11})
    axes[1, 1].set_title('Subject Distribution', fontsize=12)
    plt.suptitle(
        f'Final KT Dataset Summary\n'
        f'{len(kt_data):,} transactions | {kt_data["user_id"].nunique():,} users | '
        f'{kt_data["document_id"].nunique():,} questions | '
        f'{kt_data["topic_id"].nunique()} topics',
        fontsize=14, fontweight='bold', y=1.02,
    )
    plt.tight_layout()
    _save_plot('10_final_dataset_summary.png')

    print("\n=== FINAL KT DATASET ===")
    print(f"Total transactions: {len(kt_data):,}")
    print(f"Unique users:       {kt_data['user_id'].nunique():,}")
    print(f"Unique documents:   {kt_data['document_id'].nunique():,}")
    print(f"Unique topics:      {kt_data['topic_id'].nunique():,}")
    print(f"Accuracy rate:      {kt_data['correct'].mean():.3f}")
    print(f"Time range:         {kt_data['start_time'].min()} -> {kt_data['start_time'].max()}")

    return kt_data


def save_preprocessed_data(kt_data):
    output_path = os.path.join(MODULE_DIR, 'kt_preprocessed.csv')
    kt_data.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")
    print(f"Size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")
    print(f"Shape: {kt_data.shape}")
    print(f"Columns: {list(kt_data.columns)}")
    return kt_data.head()