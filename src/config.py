import os
import random

import absl.logging
import numpy as np
import torch

RANDOM_STATE = 17


def setup(seed: int = RANDOM_STATE) -> None:
    silence_tensorflow_logs()
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def silence_tensorflow_logs() -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # 0=all,1=no INFO,2=+WARN,3=+ERROR
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # drops the oneDNN custom-ops notice
    absl.logging.set_verbosity(absl.logging.ERROR)
