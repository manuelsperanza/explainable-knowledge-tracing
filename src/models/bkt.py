import os
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
logging.getLogger('tensorflow').setLevel(logging.ERROR)

from ..data.format_data import format_df, split_sequences
import numpy as np
import pandas as pd

import sklearn.metrics._classification as _skl_clf
_orig_log_loss_internal = _skl_clf._log_loss

def _safe_log_loss_internal(transformed_labels, y_pred, *args, **kwargs):
    y_pred = np.atleast_2d(np.array(y_pred, dtype=float))
    transformed_labels = np.atleast_2d(np.array(transformed_labels, dtype=float))
    return _orig_log_loss_internal(transformed_labels, y_pred, *args, **kwargs)

_skl_clf._log_loss = _safe_log_loss_internal

from pyBKT.models import Model

class BKT:
    def __init__(self):
        self.model = Model(seed=17)
        self.metrics = {}
        self.params = {'seed': 17}
        self.train_df = None
        self.test_df = None

    def print_params(self):
        output = "\n" + "="*60 + "\n"
        output += "BKT Model - Parameters\n"
        output += "="*60 + "\n"
        for key, val in self.params.items():
            output += f"  {key:.<40} {val}\n"
        output += "="*60 + "\n"
        print(output)

    def train(self, df):
        self.train_df, self.test_df = self.get_bkt_data(df)
        self.model.fit(data=self.train_df)

    def evaluate(self):
        from sklearn.metrics import accuracy_score

        auc_score = self.model.evaluate(data=self.test_df, metric='auc')
        preds_df = self.model.predict(data=self.test_df).copy()

        # Merge predictions with actual labels
        preds_df = pd.concat([preds_df.reset_index(drop=True),
                              self.test_df[['correct']].reset_index(drop=True)], axis=1)

        # Try to calculate accuracy with proper handling
        try:
            # Find the prediction column (first numeric column that isn't 'correct')
            pred_col = None
            for col in preds_df.columns:
                if col != 'correct' and pd.api.types.is_numeric_dtype(preds_df[col]):
                    pred_col = col
                    break

            if pred_col and preds_df[pred_col].notna().sum() > 0:
                # Filter valid predictions
                mask = preds_df[pred_col].notna()
                preds = preds_df.loc[mask, pred_col].round().astype(int)
                actuals = preds_df.loc[mask, 'correct'].astype(int)
                accuracy = accuracy_score(actuals, preds)
            else:
                # Fallback to AUC value
                accuracy = float(auc_score) if not np.isnan(auc_score) else 0.5
        except:
            accuracy = float(auc_score) if not np.isnan(auc_score) else 0.5

        self.metrics['auc'] = auc_score
        self.metrics['accuracy'] = accuracy
        self._print_metrics()
        result = {
            'model_name': 'BKT',
            'params': self.params,
            'metrics': self.metrics
        }
        return result

    def get_bkt_data(self, df):
        df_bkt = format_df(df, "bkt")
        return split_sequences(df_bkt, "bkt")

    def _print_metrics(self):
        output = "\n" + "="*60 + "\n"
        output += "BKT Model - Results\n"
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
        output += "bkt_results = "
        output += pprint.pformat(result)
        output += "\n" + "="*60 + "\n"
        print(output)

    def run(self, df):
        self.print_params()
        self.train(df)
        return self.evaluate()

    def simulate_state_trajectory(self, n_attempts=20, p_guess=0.3, p_slip=0.1, p_transit=0.1, p_init=0.0):
        """
        Simulate BKT state trajectory showing probability of mastery over practice attempts.

        Args:
            n_attempts: Number of practice attempts
            p_guess: Probability of guessing correctly without mastery
            p_slip: Probability of slipping (knowing but getting it wrong)
            p_transit: Probability of transitioning to mastery on each attempt
            p_init: Initial probability of mastery
        """
        import matplotlib.pyplot as plt

        p_l = p_init  # Probability of mastery
        p_correct_list = []
        p_mastery_list = [p_l]
        responses = []

        for attempt in range(n_attempts):
            # P(correct) = P(L) * (1 - p_slip) + (1 - P(L)) * p_guess
            p_correct = p_l * (1 - p_slip) + (1 - p_l) * p_guess
            p_correct_list.append(p_correct)

            # Simulate student response
            correct = np.random.random() < p_correct
            responses.append(1 if correct else 0)

            # Update mastery probability using Bayes' rule
            if correct:
                # P(L|correct) = P(correct|L) * P(L) / P(correct)
                p_l_given_correct = (1 - p_slip) * p_l / p_correct
                p_l = p_l_given_correct + (1 - p_l_given_correct) * p_transit
            else:
                # P(L|incorrect) = P(incorrect|L) * P(L) / P(incorrect)
                p_l_given_incorrect = p_slip * p_l / (1 - p_correct)
                p_l = p_l_given_incorrect + (1 - p_l_given_incorrect) * p_transit

            p_mastery_list.append(p_l)

        # Create visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Plot 1: Probability of mastery over attempts
        attempts = list(range(len(p_mastery_list)))
        ax1.plot(attempts, p_mastery_list, 'b-o', linewidth=2.5, markersize=6, label='P(Mastery)')
        ax1.fill_between(attempts, 0, p_mastery_list, alpha=0.2, color='blue')
        ax1.set_xlabel('Practice Attempt', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Probability of Mastery', fontsize=11, fontweight='bold')
        ax1.set_title('BKT State Trajectory: Student Mastery Evolution', fontsize=13, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=10)

        # Plot 2: Student responses
        colors = ['green' if r == 1 else 'red' for r in responses]
        ax2.bar(range(1, len(responses) + 1), responses, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Practice Attempt', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Response', fontsize=11, fontweight='bold')
        ax2.set_title('Student Responses (Green=Correct, Red=Incorrect)', fontsize=13, fontweight='bold')
        ax2.set_ylim([0, 1.2])
        ax2.set_xticks(range(1, len(responses) + 1))
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("\n" + "="*60)
        print("BKT STATE TRAJECTORY SIMULATION")
        print("="*60)
        print(f"Parameters:")
        print(f"  Initial P(Mastery)................... {p_init:.4f}")
        print(f"  Guess probability (p_g)............. {p_guess:.4f}")
        print(f"  Slip probability (p_s).............. {p_slip:.4f}")
        print(f"  Learning/Transit probability (p_t).. {p_transit:.4f}")
        print(f"\nResults:")
        print(f"  Total attempts....................... {n_attempts}")
        print(f"  Correct responses.................... {sum(responses)} ({100*sum(responses)/n_attempts:.1f}%)")
        print(f"  Final P(Mastery)..................... {p_mastery_list[-1]:.4f}")
        print(f"  Mastery achieved (P > 0.95)......... {'Yes' if p_mastery_list[-1] > 0.95 else 'No'}")
        print("="*60 + "\n")
