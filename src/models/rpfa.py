import numpy as np
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.formatters import format_df_rpfa
from src.explainability.pfa_interptreter import PFAInterpreter
from src.models.base import ModelBase
from src.models.visualization import model_parameters_to_string, model_result_to_string
from src.types import ModelResult, RPFAParameters


class RPFA(ModelBase[RPFAParameters]):
    def __init__(self, parameters: RPFAParameters | None = None) -> None:
        super().__init__(parameters or RPFAParameters())
        self.model: LogisticRegression | None = None
        self.encoder: ColumnTransformer | None = None

    def print_parameters(self)-> None:
        print(model_parameters_to_string("R-PFA", self.params))

    def train(self, train_df : DataFrame) -> None:
        train_df =  format_df_rpfa(train_df)
        train_df = self._compute_T(train_df)
        train_df = self._compute_R(train_df)

        X_train = train_df[["user_id", "skill_id", "T", "R"]]
        y_train = train_df["answer"]

        X_encoded = self._encode(X_train)
        self.model = self._build_model()
        self.model.fit(X_encoded, y_train)

    def _compute_T(self, df: DataFrame) -> DataFrame:
        df = df.copy()
        df["T"] = df.groupby(["user_id", "skill_id"]).cumcount()
        return df

    def _compute_R(self, df: DataFrame) -> DataFrame:
        R_values = []

        for (_, _), group in df.groupby(["user_id", "skill_id"]):
            history: list[float] = []

            for answer in group["answer"]:
                if len(history) == 0:
                    R_values.append(0)
                else:
                    weights = self.params.beta ** np.arange(len(history)-1, -1, -1)
                    R_values.append(
                        np.sum(weights * history) / np.sum(weights),
                    )

                history.append(answer)

        df = df.copy()
        df["R"] = R_values
        return df

    def _encode(self, X: DataFrame) -> np.ndarray:
        self.encoder = self._build_encoder()
        return self.encoder.fit_transform(X)  # type: ignore[no-any-return]

    def _build_encoder(self) -> ColumnTransformer:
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
            ],
        )


    def _build_model(self) -> LogisticRegression:
        return  LogisticRegression(
            random_state=self.params.random_state,
            max_iter=self.params.max_iter,
            C=self.params.C,
            solver=self.params.solver,
        )

    def evaluate(self, test_df: DataFrame) -> ModelResult:
        if self.model is None or self.encoder is None:
            raise RuntimeError("Call train() before evaluate().")
        eval_df = format_df_rpfa(test_df)
        eval_df = self._compute_T(eval_df)
        eval_df = self._compute_R(eval_df)

        x = eval_df[["user_id", "skill_id", "T", "R"]]
        y = eval_df["answer"]

        x_encoded = self.encoder.transform(x)

        y_pred_proba = self.model.predict_proba(x_encoded)[:, 1]
        y_pred = (y_pred_proba >= self.params.threshold).astype(int)
        auc = roc_auc_score(y, y_pred_proba)
        accuracy = accuracy_score(y, y_pred)
        result = ModelResult(
            model_name="R-PFA",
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
