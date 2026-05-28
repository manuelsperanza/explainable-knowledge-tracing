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
    C: float = 1.0
    max_iter: int = 1000
    max_rows: int | None = None
    solver: str = "saga"
    threshold: float = 0.5

class RPFAParameters(ModelParameters):
    model_name: str = "RPFA"
    beta: float = 0.7
    C: float = 1.0
    ghost_rows_count: int = 3
    max_iter: int = 5000
    max_rows: int | None = None
    solver: str = "lbfgs"
    threshold: float = 0.5

class LSTMParameters(ModelParameters):
    model_name: str = "LSTM"
    activation_hidden: str = "relu"
    activation_output: str = "sigmoid"
    batch_size: int = 64
    dropout: float = 0.122
    dropout_dense: float = 0.3
    emb_dim: int = 32
    hidden_size_1: int = 128
    hidden_size_2: int = 64
    learning_rate: float = 0.00485
    max_iter: int = 100
    max_sequence_len: int = 200
    n_layers: int = 2
    patience: int = 3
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
    batch_size: int = 32
    diff_embed_dim: int = 5
    gamma: float = 0.667
    final_fc_dim: int = 50
    gpu: int = 0
    lr: float = 0.01
    max_iter: int = 100
    memory_size: int = 20
    momentum: float = 0.9
    n_difficulty: int = 3
    n_question: int = 4240
    n_topic: int = 74
    patience: int = 5
    q_embed_dim: int = 50
    qa_embed_dim: int = 200
    seqlen: int = 200
    step_size: int = 20
    topic_embed_dim: int = 10
