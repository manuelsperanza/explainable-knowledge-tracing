import pandas as pd
from pandas import DataFrame, Series

MAX_RESPONSE_TIME_SECONDS = 1800  # 30 minutes
LEARN_SESSION_TYPE = 1
LEVEL_CHECK_SESSION_TYPE = 2


def drop_nan_evaluation(transactions: DataFrame) -> DataFrame:
    """2a - Drop transactions where no answer was submitted (NaN evaluation)."""
    print(f"Transactions before dropping NaN evaluation: {len(transactions)}")
    trans_clean = transactions.dropna(subset=["evaluation"]).copy()
    print(f"Transactions after dropping NaN evaluation: {len(trans_clean)}")
    return trans_clean


def binarize_evaluation(trans_clean: DataFrame) -> DataFrame:
    """2b - Binarize evaluation: CORRECT=1, PARTIAL+WRONG=0."""
    trans_clean["correct"] = (trans_clean["evaluation"] == "CORRECT").astype(int)
    print(f"Accuracy rate after binarization: {trans_clean['correct'].mean():.3f}")
    return trans_clean


def add_response_time(trans_clean: DataFrame) -> DataFrame:
    """2c (part 1) - Compute response_time column from timestamps."""
    trans_clean["start_time"] = pd.to_datetime(trans_clean["start_time"])
    trans_clean["commit_time"] = pd.to_datetime(trans_clean["commit_time"])
    trans_clean["response_time"] = (
        trans_clean["commit_time"] - trans_clean["start_time"]
    ).dt.total_seconds()
    print("=== Response time statistics (seconds) ===")
    print(trans_clean["response_time"].describe())
    return trans_clean


def remove_rt_outliers(trans_clean: DataFrame) -> DataFrame:
    """2c (part 2) - Remove response time outliers (< 0 or > 30 min)."""
    outlier_negative = (trans_clean["response_time"] < 0).sum()
    outlier_long = (trans_clean["response_time"] > MAX_RESPONSE_TIME_SECONDS).sum()
    total_outliers = outlier_negative + outlier_long
    print(f"Negative response times: {outlier_negative}")
    print(f"Response times > 30 min: {outlier_long}")
    print(f"Total outliers: {total_outliers} "
          f"({total_outliers/len(trans_clean)*100:.2f}%)")
    outlier_mask = (
        (trans_clean["response_time"] < 0)
        | (trans_clean["response_time"] > MAX_RESPONSE_TIME_SECONDS)
    )
    trans_clean = trans_clean[~outlier_mask].copy()
    print(f"Transactions after removing outliers: {len(trans_clean)}")
    return trans_clean


def filter_session_transactions(trans_clean: DataFrame) -> DataFrame:
    """2d - Keep only session-based transactions (remove teacher-created challenges)."""
    print("=== Session vs Non-session breakdown ===")
    print(f"With session_id: {trans_clean['session_id'].notna().sum()}")
    print(f"Without session_id: {trans_clean['session_id'].isna().sum()}")
    trans_sessions = trans_clean[trans_clean["session_id"].notna()].copy()
    learn = (trans_sessions["session_type"] == LEARN_SESSION_TYPE).sum()
    level_check = (trans_sessions["session_type"] == LEVEL_CHECK_SESSION_TYPE).sum()
    print(f"\nKeeping only session-based transactions: {len(trans_sessions)}")
    print(f"  Learn sessions (type 1): {learn}")
    print(f"  Level check sessions (type 2): {level_check}")
    return trans_sessions


def sort_transactions(trans_sessions: DataFrame) -> DataFrame:
    """2e - Sort by user_id and start_time for chronological KT sequences."""
    trans_sessions = trans_sessions.sort_values(
        ["user_id", "start_time"],
    ).reset_index(drop=True)
    print("Transactions sorted by user_id and start_time")
    print(trans_sessions[["user_id", "start_time", "document_id", "correct"]].head(15))
    return trans_sessions


def filter_min_interactions(
    trans_sessions: DataFrame, min_interactions: int = 10,
) -> tuple[DataFrame, Series]:
    """2f - Remove users with fewer than min_interactions transactions.

    Returns (trans_sessions_filtered, interactions_per_user_series).
    """
    interactions_per_user = trans_sessions.groupby("user_id").size()
    print("=== Interactions per user statistics ===")
    print(interactions_per_user.describe())

    active_users = interactions_per_user[interactions_per_user >= min_interactions].index
    users_removed = trans_sessions["user_id"].nunique() - len(active_users)
    trans_sessions = trans_sessions[trans_sessions["user_id"].isin(active_users)].copy()

    print(f"\nUsers removed (< {min_interactions} interactions): {users_removed}")
    print(f"Users remaining: {len(active_users)}")
    print(f"Transactions after filtering: {len(trans_sessions)}")
    return trans_sessions, interactions_per_user
