import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_model_comparison(bkt_results, lstm_results, pfa_results):
    """
    Generate side-by-side comparison graphs for AUC and Accuracy across models.

    Args:
        bkt_results: Dictionary with 'metrics' key from BKT model
        lstm_results: Dictionary with 'metrics' key from LSTM model
        pfa_results: Dictionary with 'metrics' key from PFA model
    """
    # Collect results from all models
    results = {
        'BKT': bkt_results['metrics'],
        'LSTM': lstm_results['metrics'],
        'PFA': pfa_results['metrics']
    }

    # Create comparison DataFrames
    auc_data = {model: metrics.get('auc', 0) for model, metrics in results.items()}
    accuracy_data = {model: metrics.get('accuracy', 0) for model, metrics in results.items()}

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')

    # AUC comparison
    models = list(auc_data.keys())
    auc_values = list(auc_data.values())
    bars1 = axes[0].bar(models, auc_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                        alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('AUC', fontsize=11, fontweight='bold')
    axes[0].set_title('AUC by Model', fontsize=12, fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

    # Accuracy comparison
    accuracy_values = list(accuracy_data.values())
    bars2 = axes[1].bar(models, accuracy_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                        alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    axes[1].set_title('Accuracy by Model', fontsize=12, fontweight='bold')
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.show()

    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY".center(60))
    print("="*60)
    summary_df = pd.DataFrame(results).T
    print(summary_df)
    print("="*60)
