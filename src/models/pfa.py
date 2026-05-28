import numpy as np
from matplotlib import pyplot as plt
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.formatters import format_df_pfa
from src.models.base import ModelBase
from src.types import ModelResult, PFAParameters
from src.visualization.models import model_parameters_to_string, model_result_to_string


class PFA(ModelBase[PFAParameters]):
    def __init__(self, parameters: PFAParameters | None = None) -> None:
        super().__init__(parameters or PFAParameters())
        self.model: LogisticRegression | None = None
        self.encoder: ColumnTransformer | None = None

    def print_parameters(self) -> None:
        print(model_parameters_to_string("PFA", self.params))

    def train(self, train_df: DataFrame) -> None:
        train_df = format_df_pfa(train_df)
        X_train = train_df[["user_id", "skill_id", "success_before", "failures_before"]]
        y_train = train_df["answer"]

        X_encoded = self._encode(X_train)

        self.model = LogisticRegression(
            random_state=self.params.random_state,
            max_iter=self.params.max_iter,
            C=self.params.C,
            solver=self.params.solver,
        )
        self.model.fit(X_encoded, y_train)


    def _encode(self, X: DataFrame) -> np.ndarray:
        if self.encoder is None:
            return self._fit_encode(X)
        return self.encoder.transform(X)  # type: ignore[no-any-return]

    def _fit_encode(self, X: DataFrame) -> np.ndarray:
        self.encoder = self._build_encoder()
        return self.encoder.fit_transform(X)  # type: ignore[no-any-return]


    def _build_encoder(self)-> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["user_id", "skill_id"]),
                ("num", StandardScaler(), ["success_before", "failures_before"]),
            ],
        )

    def evaluate(self, test_df: DataFrame) -> ModelResult:
        if self.model is None or self.encoder is None:
            raise RuntimeError("Call train() before evaluate().")
        eval_df = format_df_pfa(test_df)

        X = eval_df[["user_id", "skill_id", "success_before", "failures_before"]]
        y = eval_df["answer"]

        X_encoded = self.encoder.transform(X)

        y_pred_proba = self.model.predict_proba(X_encoded)[:, 1]
        y_pred = (y_pred_proba >= self.params.threshold).astype(int)
        auc = roc_auc_score(y, y_pred_proba)
        accuracy = accuracy_score(y, y_pred)
        result = ModelResult(
            model_name="PFA",
            auc=auc,
            accuracy=accuracy,
        )
        print(model_result_to_string(result))
        return result


    def interpretability(self) -> None:
        if self.model is None or self.encoder is None:
            raise RuntimeError("Call train() before interpretability().")

        coef = self.model.coef_[0]

        # Get the REAL transformed feature names
        feature_names = self.encoder.get_feature_names_out()

        # Map feature -> coefficient safely
        coef_map = dict(zip(feature_names, coef, strict=True))

        # Extract skill coefficients
        skill_items = {
            k.replace("cat__skill_id_", ""): v
            for k, v in coef_map.items()
            if "skill_id" in k
        }

        skill_names = np.array(list(skill_items.keys()))
        beta = np.array(list(skill_items.values()))

        # Numerical coefficients
        gamma = float(coef_map["num__success_before"])
        rho = float(coef_map["num__failures_before"])

        _, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Sort skills by difficulty
        order = np.argsort(beta)

        top_k = min(10, len(beta))

        hard_idx = order[:top_k]
        easy_idx = order[-top_k:]

        selected_idx = np.concatenate([hard_idx, easy_idx])

        axes[0].barh(
            skill_names[selected_idx],
            beta[selected_idx],
        )

        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set_title("β : Skill difficulty coefficients")
        axes[0].set_xlabel("Coefficient")

        # Success effect
        axes[1].bar(["γ"], [gamma])
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set_title("γ : Effect of previous successes")
        axes[1].set_ylabel("Coefficient")

        # Failure effect
        axes[2].bar(
            ["ρ"],
            [rho],
            color="#2ecc71" if rho >= 0 else "#e74c3c",
        )

        axes[2].axhline(0, color="black", linewidth=0.8)
        axes[2].set_title("ρ : Effect of previous failures")
        axes[2].set_ylabel("Coefficient")

        plt.tight_layout()
        plt.show()

        print("\n=== PFA Interpretation Summary ===")
        print(f"Easiest skill : {skill_names[np.argmax(beta)]} (β={beta.max():.3f})")
        print(f"Hardest skill : {skill_names[np.argmin(beta)]} (β={beta.min():.3f})")
        print(f"γ (successes) : {gamma:.4f}")
        print(f"ρ (failures)  : {rho:.4f}")
