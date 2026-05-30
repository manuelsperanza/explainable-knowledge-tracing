import matplotlib.pyplot as plt
from pandas import DataFrame, Series

from src.data.preprocessing.paths import PLOTS_DIR

MAX_RESPONSE_TIME_SECONDS = 1800  # 30 minutes
SHORT_RESPONSE_TIME_SECONDS = 300  # 5 minutes
ZOOM_MAX_INTERACTIONS = 200
MIN_DOCS_PER_TYPE = 10


def _save_and_show(name: str) -> None:
    """Save the current figure under PLOTS_DIR (creating it if needed) and display it."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.show()


def visu_step2a(transactions: DataFrame, trans_clean: DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    eval_counts_raw = transactions["evaluation"].value_counts(dropna=False)
    colors_raw = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]
    axes[0].bar(
        eval_counts_raw.index.fillna("NaN"), eval_counts_raw.values, color=colors_raw,
    )
    axes[0].set_title("Raw Evaluation Distribution (incl. NaN)", fontsize=13)
    axes[0].set_ylabel("Count")
    for i, v in enumerate(eval_counts_raw.values):
        axes[0].text(
            i, v + 10000, f"{v:,}\n({v/len(transactions)*100:.1f}%)",
            ha="center", fontsize=9,
        )

    eval_counts = trans_clean["evaluation"].value_counts()
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    axes[1].bar(eval_counts.index, eval_counts.values, color=colors)
    axes[1].set_title("Evaluation Distribution (NaN removed)", fontsize=13)
    axes[1].set_ylabel("Count")
    for i, v in enumerate(eval_counts.values):
        axes[1].text(
            i, v + 10000, f"{v:,}\n({v/len(trans_clean)*100:.1f}%)",
            ha="center", fontsize=9,
        )

    plt.tight_layout()
    _save_and_show("01_evaluation_distribution.png")


def visu_step2b(trans_clean: DataFrame) -> None:
    _fig, ax = plt.subplots(figsize=(6, 5))
    binary_counts = trans_clean["correct"].value_counts().sort_index()
    bars = ax.bar(["Incorrect (0)\n(WRONG + PARTIAL)", "Correct (1)"],
                  binary_counts.to_numpy(), color=["#e74c3c", "#2ecc71"])
    ax.set_title(
        "Binarized Evaluation Distribution\n(PARTIAL treated as Incorrect)",
        fontsize=13,
    )
    ax.set_ylabel("Count")
    for bar, v in zip(bars, binary_counts.values, strict=True):
        ax.text(bar.get_x() + bar.get_width()/2, v + 10000,
                f"{v:,}\n({v/len(trans_clean)*100:.1f}%)", ha="center", fontsize=10)
    plt.tight_layout()
    _save_and_show("02_binary_evaluation.png")


def visu_step2c(trans_clean: DataFrame) -> None:
    """Call after add_response_time(), before remove_rt_outliers()."""
    _fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(
        trans_clean["response_time"], bins=100, color="#3498db", edgecolor="white",
    )
    axes[0].set_title("Response Time - Full Distribution", fontsize=13)
    axes[0].set_xlabel("Seconds")
    axes[0].set_ylabel("Count")
    axes[0].axvline(
        x=MAX_RESPONSE_TIME_SECONDS, color="red", linestyle="--",
        label="30 min threshold",
    )
    axes[0].legend()

    valid_rt = trans_clean[
        (trans_clean["response_time"] >= 0)
        & (trans_clean["response_time"] <= MAX_RESPONSE_TIME_SECONDS)
    ]["response_time"]
    axes[1].hist(valid_rt, bins=100, color="#3498db", edgecolor="white")
    axes[1].set_title("Response Time - Zoomed (0-30 min)", fontsize=13)
    axes[1].set_xlabel("Seconds")
    axes[1].set_ylabel("Count")

    short_rt = trans_clean[
        (trans_clean["response_time"] >= 0)
        & (trans_clean["response_time"] <= SHORT_RESPONSE_TIME_SECONDS)
    ]["response_time"]
    axes[2].hist(short_rt, bins=100, color="#3498db", edgecolor="white")
    axes[2].set_title("Response Time - Zoomed (0-5 min)", fontsize=13)
    axes[2].set_xlabel("Seconds")
    axes[2].set_ylabel("Count")

    plt.tight_layout()
    _save_and_show("03_response_time_distribution.png")


def visu_step2d(trans_clean: DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    session_counts = [
        trans_clean["session_id"].notna().sum(),
        trans_clean["session_id"].isna().sum(),
    ]
    axes[0].pie(
        session_counts,
        labels=[
            "With session_id\n(Learn/Level-check)",
            "Without session_id\n(Challenges/Other)",
        ],
        autopct="%1.1f%%", colors=["#3498db", "#e74c3c"],
        startangle=90, textprops={"fontsize": 11},
    )
    axes[0].set_title("Session-based vs Non-session Transactions", fontsize=13)

    session_with = trans_clean[trans_clean["session_id"].notna()]
    stype_counts = session_with["session_type"].value_counts().sort_index()
    axes[1].bar(["Learn (type 1)", "Level-check (type 2)"],
                stype_counts.values, color=["#2ecc71", "#9b59b6"])
    axes[1].set_title(
        "Session Type Distribution\n(Session-based transactions only)", fontsize=13,
    )
    axes[1].set_ylabel("Count")
    for i, v in enumerate(stype_counts.values):
        axes[1].text(
            i, v + 5000, f"{v:,}\n({v/len(session_with)*100:.1f}%)",
            ha="center", fontsize=10,
        )

    plt.tight_layout()
    _save_and_show("04_session_vs_challenge.png")


def visu_step2f(interactions_per_user: Series, min_interactions: int = 10) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        interactions_per_user.values, bins=100, color="#3498db", edgecolor="white",
    )
    axes[0].set_title("Interactions per User - Full Distribution", fontsize=13)
    axes[0].set_xlabel("Number of interactions")
    axes[0].set_ylabel("Number of users")
    axes[0].axvline(x=min_interactions, color="red", linestyle="--",
                    label=f"Threshold = {min_interactions}")
    axes[0].legend()

    axes[1].hist(
        interactions_per_user[interactions_per_user <= ZOOM_MAX_INTERACTIONS].values,
        bins=100, color="#3498db", edgecolor="white",
    )
    axes[1].set_title("Interactions per User - Zoomed (0-200)", fontsize=13)
    axes[1].set_xlabel("Number of interactions")
    axes[1].set_ylabel("Number of users")
    axes[1].axvline(x=min_interactions, color="red", linestyle="--",
                    label=f"Threshold = {min_interactions}")
    axes[1].legend()

    plt.tight_layout()
    _save_and_show("05_interactions_per_user.png")


def visu_step_summary(
    transactions: DataFrame,
    trans_clean: DataFrame,
    trans_sessions: DataFrame,
    min_interactions: int = 10,
) -> None:
    _fig, ax = plt.subplots(figsize=(10, 6))

    n_valid_eval = len(transactions) - transactions["evaluation"].isna().sum()
    steps = [
        f"Raw transactions\n({len(transactions):,})",
        f"Drop NaN evaluation\n({n_valid_eval:,})",
        f"Remove time outliers\n({len(trans_clean):,})",
        f'Session-based only\n({trans_clean["session_id"].notna().sum():,})',
        f"Min {min_interactions} interactions\n({len(trans_sessions):,})",
    ]
    values = [
        len(transactions),
        n_valid_eval,
        len(trans_clean),
        trans_clean["session_id"].notna().sum(),
        len(trans_sessions),
    ]

    bars = ax.barh(range(len(steps)), values,
                   color=["#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#e74c3c"])
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels(steps, fontsize=11)
    ax.set_xlabel("Number of transactions", fontsize=12)
    ax.set_title("Preprocessing Pipeline: Data Reduction at Each Step", fontsize=14)
    ax.invert_yaxis()
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            v + 10000, bar.get_y() + bar.get_height()/2, f"{v:,}",
            va="center", fontsize=10,
        )

    plt.tight_layout()
    _save_and_show("06_preprocessing_pipeline_summary.png")

    print("=== FINAL CLEANED DATASET ===")
    print(f"Total transactions: {len(trans_sessions):,}")
    print(f"Unique users: {trans_sessions['user_id'].nunique():,}")
    print(f"Unique documents: {trans_sessions['document_id'].nunique():,}")
    print(f"Unique topics: {trans_sessions['topic_id'].nunique():,}")
    print(f"Accuracy rate: {trans_sessions['correct'].mean():.3f}")
    print(
        f"Time range: {trans_sessions['start_time'].min()} -> "
        f"{trans_sessions['start_time'].max()}",
    )


def visu_step3a(documents: DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    diff_counts = documents["difficulty"].value_counts().sort_index()
    colors_diff = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    bars = axes[0].bar(
        ["1\n(Easy)", "2\n(Medium)", "3\n(Hard)", "4\n(Very Hard)"],
        diff_counts.values, color=colors_diff,
    )
    axes[0].set_title(
        "Distribution of Estimated Difficulty\n(Scale: 1=Easy to 4=Very Hard)",
        fontsize=13,
    )
    axes[0].set_xlabel("Difficulty Level")
    axes[0].set_ylabel("Number of Document Versions")
    for bar, v in zip(bars, diff_counts.values, strict=True):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 200,
                     f"{v:,}\n({v/diff_counts.sum()*100:.1f}%)", ha="center", fontsize=10)

    doc_with_diff = documents[documents["difficulty"].notna()]
    type_diff = (
        doc_with_diff.groupby("type")["difficulty"]
        .agg(["mean", "count"])
        .sort_values("mean")
    )
    type_diff = type_diff[type_diff["count"] >= MIN_DOCS_PER_TYPE]
    axes[1].barh(type_diff.index, type_diff["mean"], color="#3498db")
    axes[1].set_title(
        "Mean Difficulty by Question Type\n(Types with >= 10 documents)",
        fontsize=13,
    )
    axes[1].set_xlabel("Mean Estimated Difficulty")
    axes[1].axvline(
        x=2.0, color="red", linestyle="--", alpha=0.5,
        label="Overall median (2.0)",
    )
    axes[1].legend()

    plt.tight_layout()
    _save_and_show("07_difficulty_distribution.png")


def visu_step3b(trans_enriched: DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    coverage = [
        trans_enriched["difficulty"].notna().sum(),
        trans_enriched["difficulty"].isna().sum(),
    ]
    axes[0].pie(
        coverage,
        labels=[
            "With difficulty\n(usable as feature)",
            "Without difficulty\n(missing)",
        ],
        autopct="%1.1f%%", colors=["#2ecc71", "#e74c3c"],
        startangle=90, textprops={"fontsize": 11},
    )
    axes[0].set_title(
        "Difficulty Coverage in Transactions\nAfter Merging with Documents Table",
        fontsize=13,
    )

    diff_matched = trans_enriched["difficulty"].dropna()
    diff_trans_counts = diff_matched.value_counts().sort_index()
    colors_diff = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    bars = axes[1].bar(
        ["1\n(Easy)", "2\n(Medium)", "3\n(Hard)", "4\n(Very Hard)"],
        diff_trans_counts.values, color=colors_diff,
    )
    axes[1].set_title(
        "Difficulty Distribution in Transactions\n"
        "(What students actually encounter)",
        fontsize=13,
    )
    axes[1].set_xlabel("Difficulty Level")
    axes[1].set_ylabel("Number of Transactions")
    for bar, v in zip(bars, diff_trans_counts.values, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width()/2, v + 3000,
            f"{v:,}\n({v/diff_trans_counts.sum()*100:.1f}%)",
            ha="center", fontsize=9,
        )

    plt.tight_layout()
    _save_and_show("08_difficulty_coverage.png")


def visu_step3c(trans_enriched: DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    subject_counts = trans_enriched["is_math"].value_counts().sort_index()
    valid_counts = [subject_counts.get(0, 0), subject_counts.get(1, 0)]
    axes[0].pie(valid_counts, labels=["German (Deutsch)", "Math"], autopct="%1.1f%%",
                colors=["#e74c3c", "#3498db"], startangle=90, textprops={"fontsize": 11})
    axes[0].set_title("Subject Distribution in Transactions", fontsize=13)

    topic_counts = (
        trans_enriched.groupby("topic_name").size().sort_values(ascending=True).tail(15)
    )
    axes[1].barh(topic_counts.index, topic_counts.values, color="#3498db")
    axes[1].set_title(
        "Top 15 Most Common Topics\n(Knowledge Components for KT)", fontsize=13,
    )
    axes[1].set_xlabel("Number of transactions")

    plt.tight_layout()
    _save_and_show("09_topic_distribution.png")


def visu_step3d(kt_data: DataFrame) -> None:
    _fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    correct_counts = kt_data["correct"].value_counts().sort_index()
    axes[0, 0].bar(["Incorrect (0)", "Correct (1)"],
                   correct_counts.values, color=["#e74c3c", "#2ecc71"])
    axes[0, 0].set_title(
        f'Label Distribution\n(Accuracy: {kt_data["correct"].mean():.3f})',
        fontsize=12,
    )
    axes[0, 0].set_ylabel("Count")
    for i, v in enumerate(correct_counts.values):
        axes[0, 0].text(i, v + 3000, f"{v:,}", ha="center", fontsize=10)

    diff_counts = kt_data["difficulty"].dropna().value_counts().sort_index()
    colors_diff = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    bars = axes[0, 1].bar(
        [f"Level {int(k)}" for k in diff_counts.index],
        diff_counts.values, color=colors_diff[:len(diff_counts)])
    axes[0, 1].set_title("Question Difficulty Distribution", fontsize=12)
    axes[0, 1].set_ylabel("Count")
    for bar, v in zip(bars, diff_counts.values, strict=True):
        axes[0, 1].text(
            bar.get_x() + bar.get_width()/2, v + 2000, f"{v:,}",
            ha="center", fontsize=9,
        )

    interactions = kt_data.groupby("user_id").size()
    axes[1, 0].hist(interactions.values, bins=50, color="#3498db", edgecolor="white")
    axes[1, 0].set_title(f"Interactions per User\n(Mean: {interactions.mean():.0f}, "
                         f"Median: {interactions.median():.0f})", fontsize=12)
    axes[1, 0].set_xlabel("Number of interactions")
    axes[1, 0].set_ylabel("Number of users")

    subject_counts = kt_data["is_math"].value_counts().sort_index()
    valid_counts = [subject_counts.get(0, 0), subject_counts.get(1, 0)]
    axes[1, 1].pie(
        valid_counts, labels=["German", "Math"], autopct="%1.1f%%",
        colors=["#e74c3c", "#3498db"], startangle=90, textprops={"fontsize": 11},
    )
    axes[1, 1].set_title("Subject Distribution", fontsize=12)

    plt.suptitle(
        f"Final KT Dataset Summary\n"
        f'{len(kt_data):,} transactions | {kt_data["user_id"].nunique():,} users | '
        f'{kt_data["document_id"].nunique():,} questions | '
        f'{kt_data["topic_id"].nunique()} topics',
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save_and_show("10_final_dataset_summary.png")
