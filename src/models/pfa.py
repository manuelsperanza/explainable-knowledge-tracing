import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score


class PFA:
    def __init__(self, test_size=0.2, random_state=17, max_rows=None):
        self.test_size = test_size
        self.random_state = random_state
        self.max_rows = max_rows
        self.model = None
        self.metrics = {}
        self.params = {
            'test_size': test_size,
            'random_state': random_state,
            'max_rows': max_rows
        }
        self.feature_columns = [
            "user_id",
            "skill_name",
            "prev_attempts",
            "before_correct_num",
            "before_wrong_num",
        ]
        self._skill_encoder = None

    def preprocess_data(self, data):
        data = data.copy()
        if "skill_name" not in data.columns and "topic_name" in data.columns:
            data = data.rename(columns={"topic_name": "skill_name"})

        if "order_id" not in data.columns:
            data = data.sort_values(["user_id", "skill_name"]).reset_index(drop=True)
            data["order_id"] = data.groupby(["user_id", "skill_name"]).cumcount()

        data["correct"] = data["correct"].astype(int)
        data = data.sort_values("order_id").copy()

        data["aux"] = 1
        data["prev_attempts"] = (
            data.groupby(["user_id", "skill_name"])["aux"].cumsum() - 1
        )

        data["correct_aux"] = (
            data.groupby(["user_id", "skill_name"])["correct"].cumsum()
        )
        data["before_correct_num"] = (
            data.groupby(["user_id", "skill_name"])["correct_aux"]
            .shift(periods=1, fill_value=0)
        )
        data["before_wrong_num"] = data["prev_attempts"] - data["before_correct_num"]
        return data

    def split_data(self, df):
        split_idx = int(len(df) * (1 - self.test_size))
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    def _build_features(self, df, fit=False):
        """Build sparse feature matrix: skill intercepts + per-skill γ*correct + ρ*wrong."""
        if fit:
            self._skill_encoder = LabelEncoder()
            skill_ids = self._skill_encoder.fit_transform(df["skill_name"])
        else:
            known = set(self._skill_encoder.classes_)
            skill_ids = np.array([
                self._skill_encoder.transform([s])[0] if s in known else 0
                for s in df["skill_name"]
            ])

        n = len(df)
        n_skills = len(self._skill_encoder.classes_)
        rows = np.arange(n)

        skill_intercept = sp.csr_matrix(
            (np.ones(n), (rows, skill_ids)), shape=(n, n_skills)
        )
        skill_correct = sp.csr_matrix(
            (df["before_correct_num"].values.astype(float), (rows, skill_ids)),
            shape=(n, n_skills)
        )
        skill_wrong = sp.csr_matrix(
            (df["before_wrong_num"].values.astype(float), (rows, skill_ids)),
            shape=(n, n_skills)
        )

        return sp.hstack([skill_intercept, skill_correct, skill_wrong], format="csr")

    def fit(self, train_df):
        X = self._build_features(train_df, fit=True)
        y = train_df["correct"].values
        self.model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        self.model.fit(X, y)
        return self

    def predict(self, df):
        X = self._build_features(df, fit=False)
        return self.model.predict_proba(X)[:, 1]

    def print_params(self):
        output = "\n" + "="*60 + "\n"
        output += "PFA Model - Parameters\n"
        output += "="*60 + "\n"
        for key, val in self.params.items():
            output += f"  {key:.<40} {val}\n"
        output += "="*60 + "\n"
        print(output)

    def train(self, df):
        if self.max_rows is not None and len(df) > self.max_rows:
            df = df.iloc[:self.max_rows].copy()
        data = self.preprocess_data(df)
        self.train_df, self.test_df = self.split_data(data)
        self.fit(self.train_df)

    def evaluate(self):
        self.test_df = self.test_df.copy()
        self.test_df["pfa_predictions"] = self.predict(self.test_df)

        auc = roc_auc_score(self.test_df["correct"], self.test_df["pfa_predictions"])
        accuracy = (self.test_df["pfa_predictions"].round() == self.test_df["correct"]).mean()

        self.metrics['auc'] = auc
        self.metrics['accuracy'] = accuracy

        self._print_metrics()
        result = {
            'model_name': 'PFA',
            'params': self.params,
            'metrics': self.metrics
        }
        return result

    def _print_metrics(self):
        output = "\n" + "="*60 + "\n"
        output += "PFA Model - Results\n"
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
        output += "pfa_results = "
        output += pprint.pformat(result)
        output += "\n" + "="*60 + "\n"
        print(output)

    def run(self, df):
        self.print_params()
        self.train(df)
        return self.evaluate()
