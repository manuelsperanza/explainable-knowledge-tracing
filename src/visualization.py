import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_model_comparison(model_results : list["model_results"]):
    # Collect results from all models
    results = {model_result["model_name"]: model_result["metrics"] for model_result in model_results}

    # Create comparison DataFrames
    auc_data = {model: metrics.get('auc', 0) for model, metrics in results.items()}
    accuracy_data = {model: metrics.get('accuracy', 0) for model, metrics in results.items()}

    models = list(auc_data.keys())

    # --- Figure 1: AUC comparison ---
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    fig1.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
    auc_values = list(auc_data.values())
    bars1 = ax1.bar(models, auc_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                    alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('AUC', fontsize=11, fontweight='bold')
    ax1.set_title('AUC by Model', fontsize=12, fontweight='bold')
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}',
                 ha='center', va='bottom', fontweight='bold', fontsize=10)

    fig1.tight_layout()
    plt.show()

    # --- Figure 2: Accuracy comparison ---
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    fig2.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
    accuracy_values = list(accuracy_data.values())
    bars2 = ax2.bar(models, accuracy_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                    alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax2.set_title('Accuracy by Model', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, 1])
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}',
                 ha='center', va='bottom', fontweight='bold', fontsize=10)

    fig2.tight_layout()
    plt.show()

    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY".center(60))
    print("="*60)
    summary_df = pd.DataFrame(results).T
    print(summary_df)
    print("="*60)
