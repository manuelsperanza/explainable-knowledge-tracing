import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import os


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_data(data_path):
    transactions = pd.read_csv(data_path + 'transactions.csv')
    events = pd.read_csv(data_path + 'events.csv')
    documents = pd.read_csv(data_path + 'documents.csv')
    print("Transactions:", transactions.shape)
    print(transactions.head())
    print("\nEvents:", events.shape)
    print(events.head())
    print("\nDocuments:", documents.shape)
    print(documents.head())
    return transactions, events, documents


# ── STEP 1 ────────────────────────────────────────────────────────────────────

def explore_data(transactions, events, documents):
    print("=== Evaluation values ===")
    print(transactions['evaluation'].value_counts())
    print(f"\nNaN in evaluation: {transactions['evaluation'].isna().sum()}")
    print("\n=== Transactions with session vs challenge ===")
    print(f"With session_id: {transactions['session_id'].notna().sum()}")
    print(f"Without session_id (NaN): {transactions['session_id'].isna().sum()}")
    print(f"Challenge=True: {transactions['challenge'].sum()}")
    print("\n=== Session types ===")
    print(transactions['session_type'].value_counts(dropna=False))
    print("\n=== Unique users ===")
    print(f"In transactions: {transactions['user_id'].nunique()}")
    print(f"In events: {events['user_id'].nunique()}")
    print("\n=== Time range ===")
    print(f"Transactions: {transactions['start_time'].min()} -> {transactions['start_time'].max()}")
    print(f"Events: {events['event_date'].min()} -> {events['event_date'].max()}")
    print("\n=== Actions in events ===")
    print(events['action'].value_counts())


# ── STEP 2 — PREPROCESSING ────────────────────────────────────────────────────

def drop_nan_evaluation(transactions):
    """2a – Drop transactions where no answer was submitted (NaN evaluation)."""
    print(f"Transactions before dropping NaN evaluation: {len(transactions)}")
    trans_clean = transactions.dropna(subset=['evaluation']).copy()
    print(f"Transactions after dropping NaN evaluation: {len(trans_clean)}")
    return trans_clean


def binarize_evaluation(trans_clean):
    """2b – Binarize evaluation: CORRECT=1, PARTIAL+WRONG=0."""
    trans_clean['correct'] = (trans_clean['evaluation'] == 'CORRECT').astype(int)
    print(f"Accuracy rate after binarization: {trans_clean['correct'].mean():.3f}")
    return trans_clean


def add_response_time(trans_clean):
    """2c (part 1) – Compute response_time column from timestamps."""
    trans_clean['start_time'] = pd.to_datetime(trans_clean['start_time'])
    trans_clean['commit_time'] = pd.to_datetime(trans_clean['commit_time'])
    trans_clean['response_time'] = (
        trans_clean['commit_time'] - trans_clean['start_time']
    ).dt.total_seconds()
    print("=== Response time statistics (seconds) ===")
    print(trans_clean['response_time'].describe())
    return trans_clean


def remove_rt_outliers(trans_clean):
    """2c (part 2) – Remove response time outliers (< 0 or > 30 min)."""
    outlier_negative = (trans_clean['response_time'] < 0).sum()
    outlier_long = (trans_clean['response_time'] > 1800).sum()
    print(f"Negative response times: {outlier_negative}")
    print(f"Response times > 30 min: {outlier_long}")
    print(f"Total outliers: {outlier_negative + outlier_long} "
          f"({(outlier_negative + outlier_long)/len(trans_clean)*100:.2f}%)")
    outlier_mask = (trans_clean['response_time'] < 0) | (trans_clean['response_time'] > 1800)
    trans_clean = trans_clean[~outlier_mask].copy()
    print(f"Transactions after removing outliers: {len(trans_clean)}")
    return trans_clean


def filter_session_transactions(trans_clean):
    """2d – Keep only session-based transactions (remove teacher-created challenges)."""
    print("=== Session vs Non-session breakdown ===")
    print(f"With session_id: {trans_clean['session_id'].notna().sum()}")
    print(f"Without session_id: {trans_clean['session_id'].isna().sum()}")
    trans_sessions = trans_clean[trans_clean['session_id'].notna()].copy()
    print(f"\nKeeping only session-based transactions: {len(trans_sessions)}")
    print(f"  Learn sessions (type 1): {(trans_sessions['session_type'] == 1).sum()}")
    print(f"  Level check sessions (type 2): {(trans_sessions['session_type'] == 2).sum()}")
    return trans_sessions


def sort_transactions(trans_sessions):
    """2e – Sort by user_id and start_time for chronological KT sequences."""
    trans_sessions = trans_sessions.sort_values(['user_id', 'start_time']).reset_index(drop=True)
    print("Transactions sorted by user_id and start_time")
    print(trans_sessions[['user_id', 'start_time', 'document_id', 'correct']].head(15))
    return trans_sessions


def filter_min_interactions(trans_sessions, min_interactions=10):
    """2f – Remove users with fewer than min_interactions transactions.
    Returns (trans_sessions_filtered, interactions_per_user_series).
    """
    interactions_per_user = trans_sessions.groupby('user_id').size()
    print("=== Interactions per user statistics ===")
    print(interactions_per_user.describe())

    active_users = interactions_per_user[interactions_per_user >= min_interactions].index
    users_removed = trans_sessions['user_id'].nunique() - len(active_users)
    trans_sessions = trans_sessions[trans_sessions['user_id'].isin(active_users)].copy()

    print(f"\nUsers removed (< {min_interactions} interactions): {users_removed}")
    print(f"Users remaining: {len(active_users)}")
    print(f"Transactions after filtering: {len(trans_sessions)}")
    return trans_sessions, interactions_per_user


# ── STEP 3 — ENRICHMENT ───────────────────────────────────────────────────────

def extract_difficulty(documents):
    """3a – Extract estimatedDifficulty from the JSON content field of documents."""
    def _get_difficulty(doc):
        try:
            parsed = json.loads(doc)
            if parsed.get('metaData') is not None:
                return parsed.get('metaData').get('estimatedDifficulty')
        except (json.JSONDecodeError, TypeError):
            return None
        return None

    documents['difficulty'] = documents['content'].apply(_get_difficulty)
    print("=== Difficulty scale analysis ===")
    print(f"Min: {documents['difficulty'].min()}")
    print(f"Max: {documents['difficulty'].max()}")
    print(f"Mean: {documents['difficulty'].mean():.2f}")
    print(f"Median: {documents['difficulty'].median()}")
    print(f"\nValue counts (unique difficulty levels):")
    print(documents['difficulty'].value_counts().sort_index())
    return documents


def merge_difficulty(trans_sessions, documents):
    """3b – Merge difficulty and question_type from documents into transactions."""
    doc_info = documents[['document_id', 'version', 'type', 'difficulty']].copy()
    doc_info = doc_info.rename(columns={'version': 'document_version', 'type': 'question_type'})

    print(f"Transactions before merge: {len(trans_sessions)}")
    trans_enriched = trans_sessions.merge(doc_info, on=['document_id', 'document_version'], how='left')
    print(f"Transactions after merge: {len(trans_enriched)}")

    if len(trans_enriched) > len(trans_sessions):
        print(f"\nWARNING: Merge created {len(trans_enriched) - len(trans_sessions)} extra rows!")
        trans_enriched = trans_enriched.drop_duplicates(subset=['transaction_id'], keep='first')
        print(f"After deduplication: {len(trans_enriched)}")

    print(f"\n=== Difficulty coverage ===")
    print(f"With difficulty: {trans_enriched['difficulty'].notna().sum()} "
          f"({trans_enriched['difficulty'].notna().mean()*100:.1f}%)")
    print(f"Without difficulty: {trans_enriched['difficulty'].isna().sum()} "
          f"({trans_enriched['difficulty'].isna().mean()*100:.1f}%)")
    print(f"\n=== Question types ===")
    print(trans_enriched['question_type'].value_counts())
    return trans_enriched


def enrich_with_topics(trans_enriched, data_path):
    """3c – Reconstruct topic_trees, load topics, and merge topic metadata."""
    # topic_trees.csv was incorrectly extracted as a folder; reconstruct from file names
    topic_trees_path = data_path + 'topic_trees.csv'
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
    print(f"Reconstructed topic_trees shape: {topic_trees.shape}")

    topics = pd.read_csv(data_path + 'topics_translated.csv')
    print(f"\n=== Topics overview ===")
    print(f"Total topics: {len(topics)}")
    print(f"Math topics: {int(topics['math'].sum())}")
    print(f"German topics: {int((topics['math'] == 0).sum())}")
    print(f"Topics used in transactions: {trans_enriched['topic_id'].nunique()}")

    print(f"\n=== Checking for error/deleted topics ===")
    error_topic_ids = set()
    for kw in ['delete', 'error', 'invalid', 'mistake']:
        mask = topics['description'].str.lower().str.contains(kw, na=False)
        if mask.sum() > 0:
            print(f"Topics containing '{kw}': {mask.sum()}")
            print(topics[mask][['id', 'name', 'description']].to_string())
            error_topic_ids.update(topics[mask]['id'].tolist())
    print(f"Total error/deleted topic IDs: {len(error_topic_ids)}")
    error_in_trans = trans_enriched['topic_id'].isin(error_topic_ids).sum()
    print(f"Transactions with error/deleted topics: {error_in_trans} "
          f"({error_in_trans/len(trans_enriched)*100:.2f}%)")

    topic_info = topics[['id', 'name', 'math']].copy()
    topic_info = topic_info.rename(columns={'id': 'topic_id', 'name': 'topic_name', 'math': 'is_math'})
    trans_enriched = trans_enriched.merge(topic_info, on='topic_id', how='left')

    print(f"\n=== Subject distribution ===")
    print(f"Math: {(trans_enriched['is_math'] == 1).sum()} "
          f"({(trans_enriched['is_math'] == 1).mean()*100:.1f}%)")
    print(f"German: {(trans_enriched['is_math'] == 0).sum()} "
          f"({(trans_enriched['is_math'] == 0).mean()*100:.1f}%)")
    return trans_enriched


def select_kt_columns(trans_enriched):
    """3d – Select the relevant columns for the Knowledge Tracing dataset."""
    kt_columns = [
        'user_id', 'document_id', 'topic_id', 'topic_name', 'is_math',
        'correct', 'start_time', 'response_time', 'session_id', 'session_type',
        'difficulty', 'question_type', 'evaluation',
    ]
    kt_data = trans_enriched[kt_columns].copy()
    print("=== Final KT Dataset ===")
    print(f"Shape: {kt_data.shape}")
    print(f"\nColumn types:\n{kt_data.dtypes}")
    print(f"\nMissing values:\n{kt_data.isna().sum()}")
    print(f"\nSample rows:\n{kt_data.head(10)}")
    return kt_data


def save_dataset(kt_data, data_path):
    """Save the final preprocessed KT dataset to CSV."""
    output_path = data_path + 'kt_preprocessed.csv'
    kt_data.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")


# ── VISUALIZATION FUNCTIONS ───────────────────────────────────────────────────

def visu_step2a(transactions, trans_clean):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    eval_counts_raw = transactions['evaluation'].value_counts(dropna=False)
    colors_raw = ['#2ecc71', '#f39c12', '#e74c3c', '#95a5a6']
    axes[0].bar(eval_counts_raw.index.fillna('NaN'), eval_counts_raw.values, color=colors_raw)
    axes[0].set_title('Raw Evaluation Distribution (incl. NaN)', fontsize=13)
    axes[0].set_ylabel('Count')
    for i, v in enumerate(eval_counts_raw.values):
        axes[0].text(i, v + 10000, f'{v:,}\n({v/len(transactions)*100:.1f}%)', ha='center', fontsize=9)

    eval_counts = trans_clean['evaluation'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    axes[1].bar(eval_counts.index, eval_counts.values, color=colors)
    axes[1].set_title('Evaluation Distribution (NaN removed)', fontsize=13)
    axes[1].set_ylabel('Count')
    for i, v in enumerate(eval_counts.values):
        axes[1].text(i, v + 10000, f'{v:,}\n({v/len(trans_clean)*100:.1f}%)', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('01_evaluation_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step2b(trans_clean):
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
    plt.savefig('02_binary_evaluation.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step2c(trans_clean):
    """Call after add_response_time(), before remove_rt_outliers()."""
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
    plt.savefig('03_response_time_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step2d(trans_clean):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    session_counts = [
        trans_clean['session_id'].notna().sum(),
        trans_clean['session_id'].isna().sum()
    ]
    axes[0].pie(session_counts,
                labels=['With session_id\n(Learn/Level-check)', 'Without session_id\n(Challenges/Other)'],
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
        axes[1].text(i, v + 5000, f'{v:,}\n({v/len(session_with)*100:.1f}%)', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('04_session_vs_challenge.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step2f(interactions_per_user, min_interactions=10):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(interactions_per_user.values, bins=100, color='#3498db', edgecolor='white')
    axes[0].set_title('Interactions per User - Full Distribution', fontsize=13)
    axes[0].set_xlabel('Number of interactions')
    axes[0].set_ylabel('Number of users')
    axes[0].axvline(x=min_interactions, color='red', linestyle='--',
                    label=f'Threshold = {min_interactions}')
    axes[0].legend()

    axes[1].hist(interactions_per_user[interactions_per_user <= 200].values,
                 bins=100, color='#3498db', edgecolor='white')
    axes[1].set_title('Interactions per User - Zoomed (0-200)', fontsize=13)
    axes[1].set_xlabel('Number of interactions')
    axes[1].set_ylabel('Number of users')
    axes[1].axvline(x=min_interactions, color='red', linestyle='--',
                    label=f'Threshold = {min_interactions}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('05_interactions_per_user.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step_summary(transactions, trans_clean, trans_sessions, min_interactions=10):
    fig, ax = plt.subplots(figsize=(10, 6))

    steps = [
        f'Raw transactions\n({len(transactions):,})',
        f'Drop NaN evaluation\n({len(transactions) - transactions["evaluation"].isna().sum():,})',
        f'Remove time outliers\n({len(trans_clean):,})',
        f'Session-based only\n({trans_clean["session_id"].notna().sum():,})',
        f'Min {min_interactions} interactions\n({len(trans_sessions):,})'
    ]
    values = [
        len(transactions),
        len(transactions) - transactions['evaluation'].isna().sum(),
        len(trans_clean),
        trans_clean['session_id'].notna().sum(),
        len(trans_sessions)
    ]

    bars = ax.barh(range(len(steps)), values,
                   color=['#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#e74c3c'])
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels(steps, fontsize=11)
    ax.set_xlabel('Number of transactions', fontsize=12)
    ax.set_title('Preprocessing Pipeline: Data Reduction at Each Step', fontsize=14)
    ax.invert_yaxis()
    for bar, v in zip(bars, values):
        ax.text(v + 10000, bar.get_y() + bar.get_height()/2, f'{v:,}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('06_preprocessing_pipeline_summary.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("=== FINAL CLEANED DATASET ===")
    print(f"Total transactions: {len(trans_sessions):,}")
    print(f"Unique users: {trans_sessions['user_id'].nunique():,}")
    print(f"Unique documents: {trans_sessions['document_id'].nunique():,}")
    print(f"Unique topics: {trans_sessions['topic_id'].nunique():,}")
    print(f"Accuracy rate: {trans_sessions['correct'].mean():.3f}")
    print(f"Time range: {trans_sessions['start_time'].min()} -> {trans_sessions['start_time'].max()}")


def visu_step3a(documents):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    diff_counts = documents['difficulty'].value_counts().sort_index()
    colors_diff = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    bars = axes[0].bar(
        ['1\n(Easy)', '2\n(Medium)', '3\n(Hard)', '4\n(Very Hard)'],
        diff_counts.values, color=colors_diff
    )
    axes[0].set_title('Distribution of Estimated Difficulty\n(Scale: 1=Easy to 4=Very Hard)', fontsize=13)
    axes[0].set_xlabel('Difficulty Level')
    axes[0].set_ylabel('Number of Document Versions')
    for bar, v in zip(bars, diff_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 200,
                     f'{v:,}\n({v/diff_counts.sum()*100:.1f}%)', ha='center', fontsize=10)

    doc_with_diff = documents[documents['difficulty'].notna()]
    type_diff = doc_with_diff.groupby('type')['difficulty'].agg(['mean', 'count']).sort_values('mean')
    type_diff = type_diff[type_diff['count'] >= 10]
    axes[1].barh(type_diff.index, type_diff['mean'], color='#3498db')
    axes[1].set_title('Mean Difficulty by Question Type\n(Types with ≥ 10 documents)', fontsize=13)
    axes[1].set_xlabel('Mean Estimated Difficulty')
    axes[1].axvline(x=2.0, color='red', linestyle='--', alpha=0.5, label='Overall median (2.0)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('07_difficulty_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step3b(trans_enriched):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    coverage = [
        trans_enriched['difficulty'].notna().sum(),
        trans_enriched['difficulty'].isna().sum()
    ]
    axes[0].pie(coverage,
                labels=['With difficulty\n(usable as feature)', 'Without difficulty\n(missing)'],
                autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Difficulty Coverage in Transactions\nAfter Merging with Documents Table', fontsize=13)

    diff_matched = trans_enriched['difficulty'].dropna()
    diff_trans_counts = diff_matched.value_counts().sort_index()
    colors_diff = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    bars = axes[1].bar(
        ['1\n(Easy)', '2\n(Medium)', '3\n(Hard)', '4\n(Very Hard)'],
        diff_trans_counts.values, color=colors_diff
    )
    axes[1].set_title('Difficulty Distribution in Transactions\n(What students actually encounter)', fontsize=13)
    axes[1].set_xlabel('Difficulty Level')
    axes[1].set_ylabel('Number of Transactions')
    for bar, v in zip(bars, diff_trans_counts.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, v + 3000,
                     f'{v:,}\n({v/diff_trans_counts.sum()*100:.1f}%)', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('08_difficulty_coverage.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step3c(trans_enriched):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    subject_counts = trans_enriched['is_math'].value_counts().sort_index()
    valid_counts = [subject_counts.get(0, 0), subject_counts.get(1, 0)]
    axes[0].pie(valid_counts, labels=['German (Deutsch)', 'Math'], autopct='%1.1f%%',
                colors=['#e74c3c', '#3498db'], startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Subject Distribution in Transactions', fontsize=13)

    topic_counts = trans_enriched.groupby('topic_name').size().sort_values(ascending=True).tail(15)
    axes[1].barh(topic_counts.index, topic_counts.values, color='#3498db')
    axes[1].set_title('Top 15 Most Common Topics\n(Knowledge Components for KT)', fontsize=13)
    axes[1].set_xlabel('Number of transactions')

    plt.tight_layout()
    plt.savefig('09_topic_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()


def visu_step3d(kt_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    correct_counts = kt_data['correct'].value_counts().sort_index()
    axes[0, 0].bar(['Incorrect (0)', 'Correct (1)'],
                   correct_counts.values, color=['#e74c3c', '#2ecc71'])
    axes[0, 0].set_title(f'Label Distribution\n(Accuracy: {kt_data["correct"].mean():.3f})', fontsize=12)
    axes[0, 0].set_ylabel('Count')
    for i, v in enumerate(correct_counts.values):
        axes[0, 0].text(i, v + 3000, f'{v:,}', ha='center', fontsize=10)

    diff_counts = kt_data['difficulty'].dropna().value_counts().sort_index()
    colors_diff = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    bars = axes[0, 1].bar(
        [f'Level {int(k)}' for k in diff_counts.index],
        diff_counts.values, color=colors_diff[:len(diff_counts)])
    axes[0, 1].set_title('Question Difficulty Distribution', fontsize=12)
    axes[0, 1].set_ylabel('Count')
    for bar, v in zip(bars, diff_counts.values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, v + 2000, f'{v:,}', ha='center', fontsize=9)

    interactions = kt_data.groupby('user_id').size()
    axes[1, 0].hist(interactions.values, bins=50, color='#3498db', edgecolor='white')
    axes[1, 0].set_title(f'Interactions per User\n(Mean: {interactions.mean():.0f}, '
                         f'Median: {interactions.median():.0f})', fontsize=12)
    axes[1, 0].set_xlabel('Number of interactions')
    axes[1, 0].set_ylabel('Number of users')

    subject_counts = kt_data['is_math'].value_counts().sort_index()
    valid_counts = [subject_counts.get(0, 0), subject_counts.get(1, 0)]
    axes[1, 1].pie(valid_counts, labels=['German', 'Math'], autopct='%1.1f%%',
                   colors=['#e74c3c', '#3498db'], startangle=90, textprops={'fontsize': 11})
    axes[1, 1].set_title('Subject Distribution', fontsize=12)

    plt.suptitle(f'Final KT Dataset Summary\n'
                 f'{len(kt_data):,} transactions | {kt_data["user_id"].nunique():,} users | '
                 f'{kt_data["document_id"].nunique():,} questions | '
                 f'{kt_data["topic_id"].nunique()} topics',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('10_final_dataset_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
