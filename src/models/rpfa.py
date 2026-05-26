import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class RPFA:
    def __init__(self, df, beta=0.7, test_size=0.2, random_state=17, max_rows=None, ghost_rows_count=3, C=1.0, solver="lbfgs"):
        self.beta = beta
        self.test_size = test_size
        self.random_state = random_state
        self.max_rows = max_rows
        self.ghost_rows_count = ghost_rows_count
        self.C = C
        self.solver = solver
        self.params = {
            "beta": beta,
            "test_size": test_size,
            "random_state": random_state,
            "max_rows": max_rows,
            "ghost_rows_count": ghost_rows_count,
            "C": C,
            "solver": solver,
        }

        self.model = None
        self.encoder = None
        self.metrics = {}

        self.df = self.df_to_rpfa_df(df)
        self._split()

    def print_params(self):
        output = "\n" + "="*60 + "\n"
        output += "RPFA Model - Parameters\n"
        output += "="*60 + "\n"
        for key, val in self.params.items():
            output += f"  {key:.<40} {val}\n"
        output += "="*60 + "\n"
        self._print_skill_sequences()
        print(output)

    def _print_skill_sequences(self):
        sequence_lengths = []
        for (_, _), group in self.df.groupby(["user_id", "skill_id"]):
            sequence_lengths.append(len(group))

        avg_length = np.mean(sequence_lengths)
        max_length = np.max(sequence_lengths)
        min_length = np.min(sequence_lengths)

        output = f"\nSkill Sequences:\n"
        output += f"  {'Average sequence length':.<40} {avg_length:.2f}\n"
        output += f"  {'Max sequence length':.<40} {max_length}\n"
        output += f"  {'Min sequence length':.<40} {min_length}\n"
        print(output)

    def df_to_rpfa_df(self, df):
        df_extracted = df.rename(columns={"topic_id": "skill_id"})[
            ["user_id", "skill_id", "correct"]
        ]
        df_extracted["order"] = (
            df_extracted.groupby(["user_id", "skill_id"])
            .cumcount() + 1
        )
        df_extracted["answer"] = df_extracted["correct"].astype(int)
        df_extracted = df_extracted[["user_id", "skill_id", "order", "answer"]]
        return df_extracted

    def _split(self):
        users = self.df["user_id"].unique()
        rng = np.random.default_rng(self.random_state)
        users = rng.permutation(users)

        cutoff = max(1, int(len(users) * (1 - self.test_size)))
        train_users = set(users[:cutoff])

        self.train_df = (
            self.df[self.df["user_id"].isin(train_users)]
            .reset_index(drop=True)
        )
        self.test_df = (
            self.df[~self.df["user_id"].isin(train_users)]
            .reset_index(drop=True)
        )

    def train(self):
        train = self.add_ghost_rows(self.train_df)
        train = self.compute_T(train)
        train = self.compute_R(train)
        #train = train[train["order"] > 0].reset_index(drop=True)

        X_train = train[["user_id", "skill_id", "T", "R"]]
        y_train = train["answer"]

        self.encoder = self._build_encoder()
        X_encoded = self.encoder.fit_transform(X_train)
        self.model = LogisticRegression(
            random_state=self.random_state,
            max_iter=5000,
            C=self.C,
            solver=self.solver,
        )

        self.model.fit(X_encoded, y_train)

    def add_ghost_rows(self, df):
        ghost_orders = list(range(-self.ghost_rows_count, 0))
        ghost_rows = [
            {"user_id": user, "skill_id": skill, "order": o, "answer": 0}
            for (user, skill), _ in df.groupby(["user_id", "skill_id"])
            for o in ghost_orders
        ]
        ghost_df = pd.DataFrame(ghost_rows)
        return pd.concat([ghost_df, df]).sort_values(
            ["user_id", "skill_id", "order"]
        ).reset_index(drop=True)

    def _build_encoder(self):
        return ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["user_id", "skill_id"],
                ),
                (
                    "num",
                    StandardScaler(),
                    ["T", "R"],
                ),
            ]
        )

    def compute_T(self, df):
        df = df.copy()
        df["T"] = df.groupby(["user_id", "skill_id"]).cumcount()
        return df

    def compute_R(self, df):
        R_values = []

        for (_, _), group in df.groupby(["user_id", "skill_id"]):
            history = []

            for answer in group["answer"]:
                if len(history) == 0:
                    R_values.append(0)
                else:
                    weights = self.beta ** np.arange(len(history)-1, -1, -1)
                    R_values.append(
                        np.sum(weights * history) / np.sum(weights)
                    )

                history.append(answer)

        df = df.copy()
        df["R"] = R_values
        return df

    def evaluate(self):
        eval_df = self.add_ghost_rows(self.test_df)
        eval_df = self.compute_T(eval_df)
        eval_df = self.compute_R(eval_df)
        #eval_df = eval_df[eval_df["order"] > 0].reset_index(drop=True)

        X = eval_df[["user_id", "skill_id", "T", "R"]]
        y = eval_df["answer"]

        X_encoded = self.encoder.transform(X)

        y_pred_proba = self.model.predict_proba(X_encoded)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        self.metrics["auc"]      = roc_auc_score(y, y_pred_proba)
        self.metrics["accuracy"] = accuracy_score(y, y_pred)

        self._print_metrics()

        return {
            "model_name": "RPFA",
            "params":     self.params,
            "metrics":    self.metrics,
        }
    
    def _print_metrics(self):
        output = "\n" + "="*60 + "\n"
        output += "RPFA Model - Results\n"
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