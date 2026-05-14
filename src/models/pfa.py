import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None

try:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
except ImportError:  # pragma: no cover
    ro = None
    pandas2ri = None

try:
    from pymer4.models import glmer
except Exception:  # pragma: no cover
    glmer = None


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

    def fit(self, train_df):
        formula = (
            "correct ~ (1|user_id) + (1|skill_name) + "
            "(0 + before_correct_num|skill_name) + (0 + before_wrong_num|skill_name)"
        )
        data = self._to_pymer_data(train_df)
        self.model = glmer(formula, data=data, family="binomial")
        self.model.fit()
        return self

    def predict(self, df):
        data = self._to_pymer_data(df)
        return self.model.predict(data=data, allow_new_levels=True)

    def _to_pymer_data(self, df):
        if pl is not None:
            return pl.DataFrame(df)
        if ro is not None and pandas2ri is not None:
            with ro.conversion.localconverter(ro.default_converter + pandas2ri.converter):
                return ro.conversion.py2rpy(df)
        return df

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
