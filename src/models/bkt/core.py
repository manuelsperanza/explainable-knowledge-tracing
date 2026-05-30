
import numpy as np
import pandas as pd
import sklearn.metrics._classification as _skl_clf
from matplotlib import pyplot as plt
from pandas import DataFrame
from sklearn.metrics import accuracy_score

from src.data.formatters import format_df_bkt
from src.models.base import ModelBase
from src.models.visualization import model_result_to_string
from src.types import BKTParameters, ModelResult

_orig_log_loss_internal = _skl_clf._log_loss # noqa: SLF001

def _safe_log_loss_internal(transformed_labels, y_pred, *args, **kwargs): # type: ignore[no-untyped-def] # noqa: ANN001, ANN002, ANN003, ANN202
    y_pred = np.atleast_2d(np.array(y_pred, dtype=float))
    transformed_labels = np.atleast_2d(np.array(transformed_labels, dtype=float))
    return _orig_log_loss_internal(transformed_labels, y_pred, *args, **kwargs)

_skl_clf._log_loss = _safe_log_loss_internal # noqa: SLF001

from pyBKT.models import Model  # noqa: E402


class BKT(ModelBase[BKTParameters]):
    def __init__(self, parameters: BKTParameters | None = None) -> None:
        super().__init__(parameters or BKTParameters())
        self.model = Model(seed=self.params.random_state)
        self.metrics: dict[str, float] = {}

    def train(self, train_df: DataFrame) -> None:
        data = format_df_bkt(train_df)
        self.model.fit(data=data)

    def evaluate(self, test_df: DataFrame) -> ModelResult:
        test_df = format_df_bkt(test_df)
        auc = self.model.evaluate(data=test_df, metric="auc")
        preds_df = self.model.predict(data=test_df).copy()
        preds_df = self.merge_predictions_with_labels(preds_df, test_df)
        accuracy = self.calculate_accuracy(preds_df)
        result = ModelResult(
            model_name="BKT",
            auc=auc,
            accuracy=accuracy,
        )
        print(model_result_to_string(result))
        return result

    def merge_predictions_with_labels(self, preds_df: DataFrame, test_df:DataFrame,
                                      ) -> DataFrame:
        return pd.concat([preds_df.reset_index(drop=True),
                    test_df[["correct"]].reset_index(drop=True)], axis=1)

    def calculate_accuracy(self, preds_df: pd.DataFrame) -> np.float64:
        try:
            pred_col = next(
                (col for col in preds_df.columns
                if col != "correct" and pd.api.types.is_numeric_dtype(preds_df[col])),
                None,
            )

            if pred_col and preds_df[pred_col].notna().any():
                mask = preds_df[pred_col].notna()
                preds = preds_df.loc[mask, pred_col].round().astype(int)
                actuals = preds_df.loc[mask, "correct"].astype(int)
                return np.float64(accuracy_score(actuals, preds))
            return np.float64("nan")

        except (ValueError, TypeError, KeyError):
            return np.float64("nan")

    def interpretability(self)-> None:
        df_params = self.model.params().reset_index()
        df_params.columns = ["skill", "param", "class", "value"]
        df_params = df_params[df_params["class"] == "default"]

        prior   = df_params[df_params["param"] == "prior"].set_index("skill")["value"]
        learns  = df_params[df_params["param"] == "learns"].set_index("skill")["value"]
        guesses = df_params[df_params["param"] == "guesses"].set_index("skill")["value"]
        slips   = df_params[df_params["param"] == "slips"].set_index("skill")["value"]

        _, axes = plt.subplots(2, 2, figsize=(16, 10))

        order = prior.sort_values()
        axes[0,0].barh(order.index[-10:], order.to_numpy()[-10:], color="#2ecc71",
                        label="easy")
        axes[0,0].barh(order.index[:10],  order.to_numpy()[:10],  color="#e74c3c",
                        label="hard")
        axes[0,0].set_title("P(L0) : Initial mastery probability")
        axes[0,0].legend()

        order = learns.sort_values()[-15:]
        axes[0,1].barh(order.index, order.values, color="#3498db")
        axes[0,1].set_title("P(T) : Learning rate\n(skills learned fastest)")

        order = guesses.sort_values()[-15:]
        axes[1,0].barh(order.index, order.values, color="#f39c12")
        axes[1,0].set_title("P(G) : Guess probability\n(skills most guessable)")

        order = slips.sort_values()[-15:]
        axes[1,1].barh(order.index, order.values, color="#e74c3c")
        axes[1,1].set_title("P(S) : Slip probability\n(skills most prone to "
                            "errors despite mastery)")

        plt.tight_layout()
        plt.show()

        print("\n=== BKT Interpretation Summary ===")
        print(f"\nHighest initial mastery : {prior.idxmax()} (P(L0)={prior.max():.3f})")
        print(f"Lowest initial mastery  : {prior.idxmin()} (P(L0)={prior.min():.3f})")
        print(f"Fastest learning rate   : {learns.idxmax()} (P(T)={learns.max():.3f})")
        print(f"Slowest learning rate   : {learns.idxmin()} (P(T)={learns.min():.3f})")
        print(f"Most guessable skill    : {guesses.idxmax()} (P(G)={guesses.max():.3f})")
        print(f"Most slip-prone skill   : {slips.idxmax()} (P(S)={slips.max():.3f})")
