from pathlib import Path
from typing import Any

import numpy as np
import torch
from pandas import DataFrame
from sklearn.model_selection import train_test_split

from src.data.formatters import DKVMNFormatter
from src.models.base import ModelBase
from src.models.dkvmn.dkvmn_src.model import DKVMNModel
from src.models.dkvmn.dkvmn_src.run import run_epoch
from src.models.visualization import model_result_to_string
from src.types import DKVMNParameters, ModelResult


class DKVMN(ModelBase[DKVMNParameters]):
    def __init__(self, parameters: DKVMNParameters | None = None) -> None:
        super().__init__(parameters or DKVMNParameters())
        self.formatter = DKVMNFormatter(seq_len=self.params.seqlen)
        self.model: DKVMNModel | None = None
        self.device  = torch.device(
            f"cuda:{self.params.gpu}" if self.params.gpu >= 0
            and torch.cuda.is_available() else "cpu",
        )


    def train(self, train_df: DataFrame) -> None:
        dkvmn_data = self.formatter.format_df_dkvmn(train_df, train=True)
        meta = dkvmn_data["meta"]
        self.n_question   = meta["n_question"]
        self.n_topic      = meta["n_topic"]
        self.n_difficulty = meta["n_difficulty"]

        self.model = DKVMNModel(  # type: ignore[no-untyped-call]
            n_question=self.n_question,
            seqlen=self.params.seqlen,
            q_embed_dim=self.params.q_embed_dim,
            qa_embed_dim=self.params.qa_embed_dim,
            memory_size=self.params.memory_size,
            n_topic=self.n_topic,
            topic_embed_dim=self.params.topic_embed_dim,
            n_difficulty=self.n_difficulty,
            diff_embed_dim=self.params.diff_embed_dim,
            final_fc_dim=self.params.final_fc_dim,
        ).to(self.device)

        N = len(dkvmn_data["q_arr"])
        train_idx, valid_idx = train_test_split(
            range(N), test_size=0.2, random_state=self.params.random_state, shuffle=True,
        )

        def _get(key: str, idx: list[int]) -> Any:  # noqa: ANN401
            return dkvmn_data[key][list(idx)]

        self._train_q,  self._valid_q  = (_get("q_arr",  train_idx),
                                          _get("q_arr",  valid_idx))

        self._train_qa, self._valid_qa = (_get("qa_arr", train_idx),
                                          _get("qa_arr", valid_idx))

        self._train_t,  self._valid_t  = (_get("t_arr",  train_idx),
                                          _get("t_arr",  valid_idx))

        self._train_d,  self._valid_d  = (_get("d_arr",  train_idx),
                                          _get("d_arr",  valid_idx))

        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.params.lr, momentum=self.params.momentum,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.params.step_size, gamma=self.params.gamma,
        )

        best_auc, best_epoch = 0.0, 0
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, self.params.max_iter + 1):
            tr_loss, tr_acc, tr_auc = run_epoch(  # type: ignore[no-untyped-call]
                self.model,
                self._train_q, self._train_qa, self._train_t, self._train_d,
                optimizer, self.params.batch_size, self.device, is_train=True,
            )
            va_loss, va_acc, va_auc = run_epoch(  # type: ignore[no-untyped-call]
                self.model,
                self._valid_q, self._valid_qa, self._valid_t, self._valid_d,
                optimizer, self.params.batch_size, self.device, is_train=False,
            )
            scheduler.step()

            print(
                f"Epoch {epoch:3d} | "
                f"train loss {tr_loss:.4f} acc {tr_acc:.4f} auc {tr_auc:.4f} | "
                f"valid loss {va_loss:.4f} acc {va_acc:.4f} auc {va_auc:.4f}",
            )

            if va_auc > best_auc:
                best_auc   = va_auc
                best_epoch = epoch
                best_state = {k: v.cpu().clone()
                              for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
                print(f"  → New best model (epoch {epoch}, valid AUC {best_auc:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.params.patience:
                    print(f"  Early stopping at epoch {epoch} "
                          f"(no improvement for {self.params.patience} epochs)")
                    break

        if best_state is None:
            raise RuntimeError("Training ended with no improvement "
                               "— best_state was never set.")
        self.model.load_state_dict(best_state)
        self.model.to(self.device)

        print(f"\nTraining done. Best epoch: {best_epoch}, "
              f"best valid AUC: {best_auc:.4f}")


    def get_train_arrays(self) -> tuple[Any, Any, Any]:
        return self._train_qa, self._train_t, self._train_d

    def get_full_arrays(self) -> tuple[Any, Any, Any, Any]:
        return (
            np.concatenate([self._train_q,  self._valid_q],  axis=0),
            np.concatenate([self._train_qa, self._valid_qa], axis=0),
            np.concatenate([self._train_t,  self._valid_t],  axis=0),
            np.concatenate([self._train_d,  self._valid_d],  axis=0),
        )

    def evaluate(self, test_df:DataFrame) -> ModelResult:
        test_data = self.formatter.format_df_dkvmn(test_df)

        _, test_acc, test_auc = run_epoch(  # type: ignore[no-untyped-call]
            self.model,
            test_data["q_arr"], test_data["qa_arr"],
            test_data["t_arr"], test_data["d_arr"],
            None, self.params.batch_size, self.device, is_train=False,
        )

        result = ModelResult(
            model_name=self.params.model_name,
            auc=test_auc,
            accuracy=test_acc,
        )

        print(model_result_to_string(result))
        return result


    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "params":       self.params.model_dump(),
            "formatter":    self.formatter,
            "n_question":   self.n_question,
            "n_topic":      self.n_topic,
            "n_difficulty": self.n_difficulty,
            "state_dict":   self.model.state_dict(),
            # Cached splits are needed by the SHAP/DiCE explainers.
            "splits": {
                "train_q": self._train_q,   "valid_q": self._valid_q,
                "train_qa": self._train_qa, "valid_qa": self._valid_qa,
                "train_t": self._train_t,   "valid_t": self._valid_t,
                "train_d": self._train_d,   "valid_d": self._valid_d,
            },
        }
        torch.save(checkpoint, path)
        print(f"DKVMN model saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "DKVMN":
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        model = cls(DKVMNParameters(**checkpoint["params"]))
        model.formatter    = checkpoint["formatter"]
        model.n_question   = checkpoint["n_question"]
        model.n_topic      = checkpoint["n_topic"]
        model.n_difficulty = checkpoint["n_difficulty"]

        model.model = DKVMNModel(  # type: ignore[no-untyped-call]
            n_question=model.n_question,
            seqlen=model.params.seqlen,
            q_embed_dim=model.params.q_embed_dim,
            qa_embed_dim=model.params.qa_embed_dim,
            memory_size=model.params.memory_size,
            n_topic=model.n_topic,
            topic_embed_dim=model.params.topic_embed_dim,
            n_difficulty=model.n_difficulty,
            diff_embed_dim=model.params.diff_embed_dim,
            final_fc_dim=model.params.final_fc_dim,
        ).to(model.device)
        model.model.load_state_dict(checkpoint["state_dict"])
        model.model.eval()

        s = checkpoint["splits"]
        model._train_q,  model._valid_q  = s["train_q"],  s["valid_q"]
        model._train_qa, model._valid_qa = s["train_qa"], s["valid_qa"]
        model._train_t,  model._valid_t  = s["train_t"],  s["valid_t"]
        model._train_d,  model._valid_d  = s["train_d"],  s["valid_d"]

        print(f"DKVMN model loaded from {path}")
        return model
