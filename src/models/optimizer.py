import contextlib
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import optuna
from optuna import Study
from optuna.samplers import TPESampler
from optuna.trial import Trial
from pandas import DataFrame

from src.config import RANDOM_STATE
from src.models.base import ModelBase
from src.types import ModelParameters

Metric = Literal["auc", "accuracy"]
Direction = Literal["maximize", "minimize"]

class ParamDist(ABC):
    @abstractmethod
    def suggest(self, trial: Trial, name: str) -> Any:  # noqa: ANN401
        ...

@dataclass
class FloatDist(ParamDist):
    low: float
    high: float
    log: bool = False
    step: float | None = None

    def suggest(self, trial: Trial, name: str) -> float:
        return trial.suggest_float(
            name, self.low, self.high, log=self.log, step=self.step,
        )


@dataclass
class IntDist(ParamDist):
    low: int
    high: int
    log: bool = False
    step: int = 1

    def suggest(self, trial: Trial, name: str) -> int:
        return trial.suggest_int(name, self.low, self.high, log=self.log, step=self.step)


@dataclass
class CategoricalDist(ParamDist):
    choices: list[Any]

    def suggest(self, trial: Trial, name: str) -> Any:  # noqa: ANN401
        return trial.suggest_categorical(name, self.choices)


SearchSpace = dict[str, ParamDist]

# "Round 2" spaces: the best values found are now the defaults in types.py, so
# these spaces keep the winning value in range and explore NEW, previously
# untried regions/choices around it. DKVMN is unchanged (not yet optimized).
DEFAULT_SEARCH_SPACES: dict[str, SearchSpace] = {
    "PFA": {
        # best C ~3.5e-3 landed mid-range -> tighten around it for finer search.
        "C": FloatDist(1e-4, 1e-2, log=True),
        # best newton-cholesky -> keep it, swap the losers for untried solvers.
        "solver": CategoricalDist(["newton-cholesky", "lbfgs", "newton-cg"]),
    },
    "RPFA": {
        # best beta ~0.877 landed mid-high -> refine around it.
        "beta": FloatDist(0.8, 0.95),
        # best C ~2.2e-3 -> tighten around it for finer search.
        "C": FloatDist(1e-4, 1e-2, log=True),
        # best ghost_rows_count 1 sat at the low end -> focus on the low region.
        "ghost_rows_count": IntDist(1, 5),
        # best liblinear -> keep it, swap the losers for untried solvers.
        "solver": CategoricalDist(["liblinear", "lbfgs", "newton-cg"]),
    },
    "LSTM": {
        # best lr ~2e-4 sat at the low end -> search lower.
        "learning_rate": FloatDist(1e-5, 1e-3, log=True),
        # best dropout ~0.03 (low), dropout_dense ~0.36 (high) -> split ranges.
        "dropout": FloatDist(0.0, 0.2),
        "dropout_dense": FloatDist(0.2, 0.5),
        # best emb_dim 64 was the largest -> explore larger.
        "emb_dim": CategoricalDist([64, 128, 256]),
        # best hidden sizes were the smallest (64) -> explore smaller.
        "hidden_size_1": CategoricalDist([16, 32, 64]),
        "hidden_size_2": CategoricalDist([16, 32, 64]),
        "n_layers": IntDist(1, 2),
    },
    "DKVMN": {
        "lr": FloatDist(1e-3, 1e-1, log=True),
        "momentum": FloatDist(0.5, 0.99),
        "gamma": FloatDist(0.3, 0.99),
        "memory_size": CategoricalDist([10, 20, 50]),
        "q_embed_dim": CategoricalDist([50, 100]),
        "qa_embed_dim": CategoricalDist([100, 200]),
        "final_fc_dim": CategoricalDist([50, 100]),
        "batch_size": CategoricalDist([32, 64]),
    },
}


@dataclass
class OptimizationResult:
    model_name: str
    metric: Metric
    best_value: float
    best_params: dict[str, Any]
    study: Study
    params_class: type[ModelParameters] = field(repr=False)

    def best_model_params(self) -> ModelParameters:
        return self.params_class(**self.best_params)


def _resolve_search_space(
    model_name: str, search_space: SearchSpace | None,
) -> SearchSpace:
    if search_space is not None:
        return search_space
    if model_name not in DEFAULT_SEARCH_SPACES:
        available = ", ".join(sorted(DEFAULT_SEARCH_SPACES))
        raise ValueError(
            f"No default search space for '{model_name}'. "
            f"Pass `search_space=` explicitly. Built-in spaces: {available}.",
        )
    return DEFAULT_SEARCH_SPACES[model_name]


def _format_result(result: OptimizationResult, n_trials: int) -> str:
    lines = [
        "",
        "=" * 60,
        f"{result.model_name} - Optuna Optimization",
        "=" * 60,
        f"  {'Trials':.<40} {n_trials}",
        f"  {'Best ' + result.metric:.<40} {result.best_value:.4f}",
        "-" * 60,
        "  Best parameters:",
    ]
    lines.extend(f"  {key:.<40} {val}" for key, val in result.best_params.items())
    lines.append("=" * 60)
    return "\n".join(lines)


def optimize_model(  # noqa: PLR0913
    model_class: type[ModelBase[Any]],
    params_class: type[ModelParameters],
    train_df: DataFrame,
    valid_df: DataFrame,
    search_space: SearchSpace | None = None,
    *,
    n_trials: int = 30,
    metric: Metric = "auc",
    direction: Direction = "maximize",
    base_params: dict[str, Any] | None = None,
    timeout: float | None = None,
    seed: int = RANDOM_STATE,
    verbose: bool = False,
) -> OptimizationResult:
    model_name = str(params_class.model_fields["model_name"].default)
    space = _resolve_search_space(model_name, search_space)
    base = base_params or {}

    def objective(trial: Trial) -> float:
        overrides = {name: dist.suggest(trial, name) for name, dist in space.items()}
        params = params_class(**{**base, **overrides})
        model = model_class(params)
        if verbose:
            model.train(train_df)
            result = model.evaluate(valid_df)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                model.train(train_df)
                result = model.evaluate(valid_df)
        return float(getattr(result, metric))

    optuna.logging.set_verbosity(
        optuna.logging.INFO if verbose else optuna.logging.WARNING,
    )
    study = optuna.create_study(direction=direction, sampler=TPESampler(seed=seed))
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=not verbose,
    )

    result = OptimizationResult(
        model_name=model_name,
        metric=metric,
        best_value=study.best_value,
        best_params={**base, **study.best_params},
        study=study,
        params_class=params_class,
    )
    print(_format_result(result, len(study.trials)))
    return result
