import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score


class PFA:
    def __init__(self, test_size=0.2, random_state=17, max_rows=None, C=1.0, solver="saga"):
        self.test_size = test_size
        self.random_state = random_state
        self.max_rows = max_rows
        self.C = C
        self.solver = solver
        self.model = None
        self.metrics = {}
        self.params = {
            'test_size': test_size,
            'random_state': random_state,
            'max_rows': max_rows,
            'C': C,
            'solver': solver
        }
        self.feature_columns = [
            "user_id",
            "skill_name",
            "prev_attempts",
            "before_correct_num",
            "before_wrong_num",
        ]
        self._skill_encoder = None
        self._user_encoder = None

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

    def _encode(self, encoder, values, fit=False):
        if fit:
            encoder.fit(values)
        known = set(encoder.classes_)
        return np.array([
            encoder.transform([v])[0] if v in known else 0
            for v in values
        ])

    def _build_features(self, df, fit=False):
        """Sparse features: skill intercepts + user intercepts +
        per-skill log(1+correct) + per-skill log(1+wrong)."""
        if fit:
            self._skill_encoder = LabelEncoder()
            self._user_encoder = LabelEncoder()

        skill_ids = self._encode(self._skill_encoder, df["skill_name"], fit=fit)
        user_ids  = self._encode(self._user_encoder,  df["user_id"],    fit=fit)

        n        = len(df)
        n_skills = len(self._skill_encoder.classes_)
        n_users  = len(self._user_encoder.classes_)
        rows     = np.arange(n)

        log_correct = np.log1p(df["before_correct_num"].values.astype(float))
        log_wrong   = np.log1p(df["before_wrong_num"].values.astype(float))

        skill_intercept = sp.csr_matrix(
            (np.ones(n), (rows, skill_ids)), shape=(n, n_skills)
        )
        skill_correct = sp.csr_matrix(
            (log_correct, (rows, skill_ids)), shape=(n, n_skills)
        )
        skill_wrong = sp.csr_matrix(
            (log_wrong, (rows, skill_ids)), shape=(n, n_skills)
        )
        user_intercept = sp.csr_matrix(
            (np.ones(n), (rows, user_ids)), shape=(n, n_users)
        )

        return sp.hstack(
            [skill_intercept, skill_correct, skill_wrong, user_intercept],
            format="csr"
        )

    def fit(self, train_df):
        X = self._build_features(train_df, fit=True)
        y = train_df["correct"].values
        self.model = LogisticRegression(max_iter=1000, C=self.C, solver=self.solver, n_jobs=-1)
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
