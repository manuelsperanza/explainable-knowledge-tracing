from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.config import RANDOM_STATE


class ModelResult(BaseModel):
    model_name: str
    auc: float
    accuracy: float

class ModelParameters(BaseModel):
    model_name: str
    random_state: int = RANDOM_STATE

class BKTParameters(ModelParameters):
    model_name: str = "BKT"

class PFAParameters(ModelParameters):
    model_name: str = "PFA"
    C: float = 0.003499408105954633
    max_iter: int = 1000
    max_rows: int | None = None
    solver: str = "newton-cholesky"
    threshold: float = 0.5

class RPFAParameters(ModelParameters):
    model_name: str = "RPFA"
    beta: float = 0.8770099390941357
    C: float = 0.002198804379832163
    ghost_rows_count: int = 1
    max_iter: int = 5000
    max_rows: int | None = None
    solver: str = "liblinear"
    threshold: float = 0.5

class LSTMParameters(ModelParameters):
    model_name: str = "LSTM"
    activation_hidden: str = "relu"
    activation_output: str = "sigmoid"
    batch_size: int = 64
    dropout: float = 0.027620675107911885
    dropout_dense: float = 0.35901859685182286
    emb_dim: int = 64
    hidden_size_1: int = 64
    hidden_size_2: int = 64
    learning_rate: float = 0.0002003610914662354
    max_iter: int = 100
    max_sequence_len: int = 200
    n_layers: int = 1
    patience: int = 3
    verbose: int = 2
    threshold: float = 0.5

@dataclass
class LSTMInputs:
    correct_input: Any
    document_input: Any
    topic_input: Any
    difficulty_input: Any
    response_time_input: Any
    user_id_input: Any

    def as_list(self) -> list[Any]:
        return [
            self.correct_input,
            self.document_input,
            self.topic_input,
            self.difficulty_input,
            self.response_time_input,
            self.user_id_input,
        ]

class DKVMNParameters(ModelParameters):
    model_name: str = "DKVMN"
    batch_size: int = 16
    diff_embed_dim: int = 5
    gamma: float = 0.667
    final_fc_dim: int = 50
    gpu: int = 0
    lr: float = 0.09264094036510315
    max_iter: int = 100
    memory_size: int = 50
    momentum: float = 0.9304112924531683
    n_difficulty: int = 3
    n_question: int = 4240
    n_topic: int = 74
    patience: int = 5
    q_embed_dim: int = 100
    qa_embed_dim: int = 200
    seqlen: int = 200
    step_size: int = 20
    topic_embed_dim: int = 10
