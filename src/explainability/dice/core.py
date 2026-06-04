from __future__ import annotations

import contextlib
import io
import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import dice_ml
from IPython.display import display
from raiutils.exceptions import UserConfigValidationException

if TYPE_CHECKING:
    from dice_ml.counterfactual_explanations import CounterfactualExplanations
    from pandas import DataFrame

    from src.explainability.dice.wrapper import BaseDiceWrapper


class DiCE:
    _FEATURE_LABELS: ClassVar[dict[int, str]] = {}

    def __init__(self, dataframe: DataFrame, feature_names: list[str],
                 wrapper_model: BaseDiceWrapper[Any], method: str = "random") -> None:
        data = dice_ml.Data(
            dataframe=dataframe,
            continuous_features=feature_names,
            outcome_name="target",
        )
        model = dice_ml.Model(
            model=wrapper_model,
            backend="TF2",
        )

        self.exp = dice_ml.Dice(data, model, method=method)

    def _readable_col(self, col: str) -> str:
        _, feat_idx, t = col.split("_")
        return f"{self._FEATURE_LABELS.get(int(feat_idx), col)}_t{t}"

    def _generate(self, query_df: DataFrame, *, features_to_vary: list[str],
                  permitted_range: dict[str, list[float]],
                  **kwargs: object) -> CounterfactualExplanations | None:
        # Returns None instead of raising when DiCE finds no counterfactuals.
        # Silence DiCE's tqdm progress bar (stderr) and pandas' fragmentation
        # PerformanceWarning; DiCE's stdout "No Counterfactuals found" message
        # is kept.
        try:
            with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
                warnings.simplefilter("ignore")
                result: CounterfactualExplanations = self.exp.generate_counterfactuals(
                    query_df,
                    total_CFs=3,
                    desired_class="opposite",
                    features_to_vary=features_to_vary,
                    permitted_range=permitted_range,
                    posthoc_sparsity_param=None,
                    **kwargs,
                )
        except UserConfigValidationException:
            return None
        return result

    def visualize_diff(self, query_df: DataFrame,
                       cf: CounterfactualExplanations | None) -> None:
        if cf is None:
            print("No counterfactuals to visualize.")
            return

        cfs_df = cf.cf_examples_list[0].final_cfs_df
        if cfs_df is None or len(cfs_df) == 0:
            print("No counterfactuals found.")
            return

        changed = [
            c for c in query_df.columns
            if not (cfs_df[c].to_numpy() == query_df[c].to_numpy()[0]).all()
        ]
        if not changed:
            print("No features changed (model boundary may be too sharp).")
            return

        rename       = {c: self._readable_col(c) for c in changed}
        correct_cols = [c for c in changed if c.startswith("feature_0_")]

        # Original query
        q = query_df[changed].rename(columns=rename)
        q.insert(0, "outcome",
                 cf.cf_examples_list[0].test_instance_df["target"].to_numpy()[0])

        # Counterfactuals — round correct back to 0/1
        r = cfs_df[changed].copy().reset_index(drop=True)
        for c in correct_cols:
            r[c] = r[c].round().astype(int)
        r = r.rename(columns=rename)
        r.insert(0, "outcome", cfs_df["target"].to_numpy())

        print("Query (original):")
        display(q)  # type: ignore[no-untyped-call]
        print("Counterfactuals (changed columns only):")
        display(r)  # type: ignore[no-untyped-call]
