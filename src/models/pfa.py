import numpy as np
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.formatters import format_df_pfa
from src.explainability.pfa_interptreter import PFAInterpreter
from src.models.base import ModelBase
from src.models.visualization import model_parameters_to_string, model_result_to_string
from src.types import ModelResult, PFAParameters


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

        interpreter = PFAInterpreter(self.model, self.encoder, self.params.model_name)
        interpreter.interpret()
