from __future__ import annotations

from typing import TYPE_CHECKING, Any

import shap

if TYPE_CHECKING:
    import numpy as np
    import tensorflow as tf


class SHAP:
    def __init__(self, model: tf.keras.Model[Any, Any],
                 background: list[np.ndarray]) -> None:
        self.explainer = shap.GradientExplainer(
           model,
           background,
        )

    def explain(self, samples: list[np.ndarray], nsamples: int = 200) -> list[np.ndarray]:
        out: list[np.ndarray] = self.explainer.shap_values(samples, nsamples=nsamples)
        return out
