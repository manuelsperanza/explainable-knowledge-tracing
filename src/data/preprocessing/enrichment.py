import json
from pathlib import Path

import pandas as pd
from pandas import DataFrame

from src.data.preprocessing.paths import DATA_PATH


def extract_difficulty(documents: DataFrame) -> DataFrame:
    """3a - Extract estimatedDifficulty from the JSON content field of documents."""
    def _get_difficulty(doc: str) -> float | None:
        try:
            parsed = json.loads(doc)
        except (json.JSONDecodeError, TypeError):
            return None
        meta = parsed.get("metaData")
        if meta is not None:
            value = meta.get("estimatedDifficulty")
            return float(value) if value is not None else None
        return None

    documents["difficulty"] = documents["content"].apply(_get_difficulty)
    print("=== Difficulty scale analysis ===")
    print(f"Min: {documents['difficulty'].min()}")
    print(f"Max: {documents['difficulty'].max()}")
    print(f"Mean: {documents['difficulty'].mean():.2f}")
    print(f"Median: {documents['difficulty'].median()}")
    print("\nValue counts (unique difficulty levels):")
    print(documents["difficulty"].value_counts().sort_index())
    return documents


def merge_difficulty(trans_sessions: DataFrame, documents: DataFrame) -> DataFrame:
    """3b - Merge difficulty and question_type from documents into transactions."""
    doc_info = documents[["document_id", "version", "type", "difficulty"]].copy()
    doc_info = doc_info.rename(
        columns={"version": "document_version", "type": "question_type"},
    )

    print(f"Transactions before merge: {len(trans_sessions)}")
    trans_enriched = trans_sessions.merge(
        doc_info, on=["document_id", "document_version"], how="left",
    )
    print(f"Transactions after merge: {len(trans_enriched)}")

    if len(trans_enriched) > len(trans_sessions):
        extra = len(trans_enriched) - len(trans_sessions)
        print(f"\nWARNING: Merge created {extra} extra rows!")
        trans_enriched = trans_enriched.drop_duplicates(
            subset=["transaction_id"], keep="first",
        )
        print(f"After deduplication: {len(trans_enriched)}")

    print("\n=== Difficulty coverage ===")
    print(f"With difficulty: {trans_enriched['difficulty'].notna().sum()} "
          f"({trans_enriched['difficulty'].notna().mean()*100:.1f}%)")
    print(f"Without difficulty: {trans_enriched['difficulty'].isna().sum()} "
          f"({trans_enriched['difficulty'].isna().mean()*100:.1f}%)")
    print("\n=== Question types ===")
    print(trans_enriched["question_type"].value_counts())
    return trans_enriched


def enrich_with_topics(
    trans_enriched: DataFrame, data_path: Path = DATA_PATH,
) -> DataFrame:
    """3c - Reconstruct topic_trees, load topics, and merge topic metadata."""
    # topic_trees.csv was incorrectly extracted as a folder; reconstruct from file names
    topic_trees_path = data_path / "topic_trees.csv"
    if topic_trees_path.is_file():
        topic_trees = pd.read_csv(topic_trees_path)
    elif topic_trees_path.is_dir():
        file_names = [p.name for p in topic_trees_path.iterdir()]
        header = None
        data_rows = []
        for f in file_names:
            clean = f.replace(" (0)", "").strip()
            if any(c.isalpha() for c in clean):
                header = clean.split(",")
            else:
                data_rows.append(clean.split(","))
        topic_trees = pd.DataFrame(data_rows, columns=header)
        for col in topic_trees.columns:
            topic_trees[col] = topic_trees[col].replace("", pd.NA)
            topic_trees[col] = pd.to_numeric(topic_trees[col], errors="coerce")
    else:
        raise FileNotFoundError(f"topic_trees.csv not found at {topic_trees_path}")
    print(f"Reconstructed topic_trees shape: {topic_trees.shape}")

    topics = pd.read_csv(data_path / "topics_translated.csv")
    print("\n=== Topics overview ===")
    print(f"Total topics: {len(topics)}")
    print(f"Math topics: {int(topics['math'].sum())}")
    print(f"German topics: {int((topics['math'] == 0).sum())}")
    print(f"Topics used in transactions: {trans_enriched['topic_id'].nunique()}")

    print("\n=== Checking for error/deleted topics ===")
    error_topic_ids = set()
    for kw in ["delete", "error", "invalid", "mistake"]:
        mask = topics["description"].str.lower().str.contains(kw, na=False)
        if mask.sum() > 0:
            print(f"Topics containing '{kw}': {mask.sum()}")
            print(topics[mask][["id", "name", "description"]].to_string())
            error_topic_ids.update(topics[mask]["id"].tolist())
    print(f"Total error/deleted topic IDs: {len(error_topic_ids)}")
    error_in_trans = trans_enriched["topic_id"].isin(error_topic_ids).sum()
    print(f"Transactions with error/deleted topics: {error_in_trans} "
          f"({error_in_trans/len(trans_enriched)*100:.2f}%)")

    topic_info = topics[["id", "name", "math"]].copy()
    topic_info = topic_info.rename(
        columns={"id": "topic_id", "name": "topic_name", "math": "is_math"},
    )
    trans_enriched = trans_enriched.merge(topic_info, on="topic_id", how="left")

    print("\n=== Subject distribution ===")
    print(f"Math: {(trans_enriched['is_math'] == 1).sum()} "
          f"({(trans_enriched['is_math'] == 1).mean()*100:.1f}%)")
    print(f"German: {(trans_enriched['is_math'] == 0).sum()} "
          f"({(trans_enriched['is_math'] == 0).mean()*100:.1f}%)")
    return trans_enriched


def select_kt_columns(trans_enriched: DataFrame) -> DataFrame:
    """3d - Select the relevant columns for the Knowledge Tracing dataset."""
    kt_columns = [
        "user_id", "document_id", "topic_id", "topic_name", "is_math",
        "correct", "start_time", "response_time", "session_id", "session_type",
        "difficulty", "question_type", "evaluation",
    ]
    kt_data = trans_enriched[kt_columns].copy()
    print("=== Final KT Dataset ===")
    print(f"Shape: {kt_data.shape}")
    print(f"\nColumn types:\n{kt_data.dtypes}")
    print(f"\nMissing values:\n{kt_data.isna().sum()}")
    print(f"\nSample rows:\n{kt_data.head(10)}")
    return kt_data


def save_dataset(kt_data: DataFrame, data_path: Path = DATA_PATH) -> None:
    """Save the final preprocessed KT dataset to CSV."""
    output_path = data_path / "kt_preprocessed.csv"
    kt_data.to_csv(output_path, index=False)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Dataset saved to {output_path}")
    print(f"File size: {size_mb:.1f} MB")
