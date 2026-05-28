from abc import ABC, abstractmethod

from pandas import DataFrame

from src.types import ModelParameters, ModelResult
from src.visualization.models import model_parameters_to_string


class ModelBase[P: ModelParameters](ABC):
    def __init__(self, parameters: P) -> None:
        self.params: P = parameters

    def print_parameters(self) -> None:
        print(model_parameters_to_string(self.params.model_name, self.params))

    @abstractmethod
    def train(self, df: DataFrame) -> None:
        pass

    @abstractmethod
    def evaluate(self, df: DataFrame) -> ModelResult:
        pass
