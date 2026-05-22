import shap


class SHAP():
    def __init__(self, model, background):
        self.explainer = shap.GradientExplainer(
           model,
           background
        )

    def explain(self, samples, nsamples: int = 200):
        return self.explainer.shap_values(samples, nsamples=nsamples)