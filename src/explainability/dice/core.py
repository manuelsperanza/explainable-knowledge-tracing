import dice_ml


class DiCE:
    def __init__(self, dataframe, feature_names, wrapper_model):
        data = dice_ml.Data(
            dataframe=dataframe,
            continuous_features=feature_names,
            outcome_name="target",
        )
        model = dice_ml.Model(
            model=wrapper_model,
            backend="TF2",
        )

        self.exp = dice_ml.Dice(data, model)
