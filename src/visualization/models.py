
import pprint

import matplotlib.pyplot as plt
from pandas import DataFrame

from src.types import ModelParameters, ModelResult


def model_parameters_to_string(model: str, params: ModelParameters) -> str:
    lines = [
        "",
        "=" * 60,
        f"{model} - Parameters",
        "=" * 60,
    ]
    for key, val in params.model_dump().items():
        lines.append(f"  {key:.<40} {val}")
    lines.append("=" * 60)

    return "\n".join(lines)

def model_result_to_string(results: ModelResult) -> str:
    output = "\n" + "="*60 + "\n"
    output += f"{results.model_name} - Results\n"
    output += "="*60 + "\n"
    output += "\nMetrics:\n"
    output += "-" * 60 + "\n"
    output += f"  {'AUC':.<40} {results.auc:.4f}\n"
    output += f"  {'ACCURACY':.<40} {results.accuracy:.4f}\n"
    output += "="*60 + "\n"
    return output

def model_copyable_result(model: str, result: ModelResult) -> str:
    output = "\n" + "="*60 + "\n"
    output += f"{model.lower()}_results = "
    output += pprint.pformat(result)
    output += "\n" + "="*60 + "\n"
    return output

def plot_model_comparison(model_results: list[ModelResult]) -> None:
    # Extract data directly from Pydantic models
    models = [result.model_name for result in model_results]
    auc_values = [result.auc for result in model_results]
    accuracy_values = [result.accuracy for result in model_results]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # --- Figure 1: AUC comparison ---
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    fig1.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")

    bars1 = ax1.bar(
        models,
        auc_values,
        color=colors[: len(models)],
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
    )

    ax1.set_ylabel("AUC", fontsize=11, fontweight="bold")
    ax1.set_title("AUC by Model", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 1)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    for bar in bars1:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    fig1.tight_layout()
    plt.show()

    # --- Figure 2: Accuracy comparison ---
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    fig2.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")

    bars2 = ax2.bar(
        models,
        accuracy_values,
        color=colors[: len(models)],
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
    )

    ax2.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
    ax2.set_title("Accuracy by Model", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 1)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    for bar in bars2:
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    fig2.tight_layout()
    plt.show()

    # Print summary table
    print("\n" + "=" * 60)
    print("SUMMARY".center(60))
    print("=" * 60)

    summary_df = DataFrame(
        [
            {
                "model_name": result.model_name,
                "auc": result.auc,
                "accuracy": result.accuracy,
            }
            for result in model_results
        ],
    ).set_index("model_name")

    print(summary_df)
    print("=" * 60)
