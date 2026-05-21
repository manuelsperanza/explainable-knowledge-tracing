import os
import math
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .dkvmn_folder.load_data import DATA 
from .dkvmn_folder.model import DKVMNModel
from .dkvmn_folder.run import run_epoch
from ..data.format_data import format_df


class DKVMN_Model:
    def __init__(self,
                 n_question=4240,
                 n_topic=74,
                 n_difficulty=3,
                 seqlen=200,
                 q_embed_dim=50,
                 qa_embed_dim=200,
                 topic_embed_dim=10,
                 diff_embed_dim=5,
                 memory_size=20,
                 final_fc_dim=50,
                 lr=0.01,
                 momentum=0.9,
                 max_iter=100,
                 batch_size=32,
                 seed=1024,
                 gpu=-1):

        self.params = {
            'n_question':      n_question,
            'n_topic':         n_topic,
            'n_difficulty':    n_difficulty,
            'seqlen':          seqlen,
            'q_embed_dim':     q_embed_dim,
            'qa_embed_dim':    qa_embed_dim,
            'topic_embed_dim': topic_embed_dim,
            'diff_embed_dim':  diff_embed_dim,
            'memory_size':     memory_size,
            'final_fc_dim':    final_fc_dim,
            'lr':              lr,
            'momentum':        momentum,
            'max_iter':        max_iter,
            'batch_size':      batch_size,
            'seed':            seed,
            'gpu':             gpu,
        }
        self.metrics = {}
        self.model   = None
        self.device  = torch.device(
            f'cuda:{gpu}' if gpu >= 0 and torch.cuda.is_available() else 'cpu'
        )

    # ── public API ────────────────────────────────────────────────────────

    def print_params(self):
        out  = "\n" + "=" * 60 + "\n"
        out += "DKVMN Model - Parameters\n"
        out += "=" * 60 + "\n"
        for k, v in self.params.items():
            out += f"  {k:.<40} {v}\n"
        out += "=" * 60 + "\n"
        print(out)

    def train(self, df, save_dir: str = None):
        """
        df        : raw DataFrame (kt_preprocessed.csv format)
        save_dir  : where to save best_model.pt (optional)
        """
        p = self.params
        np.random.seed(p['seed'])
        torch.manual_seed(p['seed'])

        # ── Format data ───────────────────────────────────────────────────
        dkvmn_data = format_df(df, model_type="dkvmn")
        meta = dkvmn_data['meta']

        # Re-init model with actual vocab sizes from the data
        self.params['n_question']   = meta['n_question']
        self.params['n_topic']      = meta['n_topic']
        self.params['n_difficulty'] = meta['n_difficulty']
        p = self.params

        self.model = DKVMNModel(
            n_question=p['n_question'],
            seqlen=p['seqlen'],
            q_embed_dim=p['q_embed_dim'],
            qa_embed_dim=p['qa_embed_dim'],
            memory_size=p['memory_size'],
            n_topic=p['n_topic'],
            topic_embed_dim=p['topic_embed_dim'],
            n_difficulty=p['n_difficulty'],
            diff_embed_dim=p['diff_embed_dim'],
            final_fc_dim=p['final_fc_dim'],
        ).to(self.device)

        # ── Train / valid split (by sequence index, 80/20) ────────────────
        N = len(dkvmn_data['q_arr'])
        train_idx, valid_idx = train_test_split(
            range(N), test_size=0.2, random_state=p['seed'], shuffle=True
        )

        def _get(key, idx):
            return dkvmn_data[key][list(idx)]

        self._train_q,  self._valid_q  = _get('q_arr',  train_idx), _get('q_arr',  valid_idx)
        self._train_qa, self._valid_qa = _get('qa_arr', train_idx), _get('qa_arr', valid_idx)
        self._train_t,  self._valid_t  = _get('t_arr',  train_idx), _get('t_arr',  valid_idx)
        self._train_d,  self._valid_d  = _get('d_arr',  train_idx), _get('d_arr',  valid_idx)

        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=p['lr'], momentum=p['momentum']
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=20, gamma=0.667
        )

        best_auc, best_epoch = 0.0, 0
        best_state = None

        for epoch in range(1, p['max_iter'] + 1):
            tr_loss, tr_acc, tr_auc = run_epoch(
                self.model,
                self._train_q, self._train_qa, self._train_t, self._train_d,
                optimizer, p['batch_size'], self.device, is_train=True
            )
            va_loss, va_acc, va_auc = run_epoch(
                self.model,
                self._valid_q, self._valid_qa, self._valid_t, self._valid_d,
                optimizer, p['batch_size'], self.device, is_train=False
            )
            scheduler.step()

            print(
                f"Epoch {epoch:3d} | "
                f"train loss {tr_loss:.4f} acc {tr_acc:.4f} auc {tr_auc:.4f} | "
                f"valid loss {va_loss:.4f} acc {va_acc:.4f} auc {va_auc:.4f}"
            )

            if va_auc > best_auc:
                best_auc   = va_auc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                print(f"  → New best model (epoch {epoch}, valid AUC {best_auc:.4f})")

        # Restore best weights
        self.model.load_state_dict(best_state)
        self.model.to(self.device)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            torch.save(best_state, os.path.join(save_dir, 'best_model.pt'))
            print(f"  Model saved → {save_dir}/best_model.pt")

        print(f"\nTraining done. Best epoch: {best_epoch}, best valid AUC: {best_auc:.4f}")

    def evaluate(self):
        """Evaluate on the validation split used during training."""
        if self.model is None:
            raise RuntimeError("Call train() before evaluate().")

        # Dummy optimizer (not used for eval, run_epoch needs the arg)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.0)

        va_loss, va_acc, va_auc = run_epoch(
            self.model,
            self._valid_q, self._valid_qa, self._valid_t, self._valid_d,
            optimizer, self.params['batch_size'], self.device, is_train=False
        )

        self.metrics['auc']      = va_auc
        self.metrics['accuracy'] = va_acc
        self.metrics['loss']     = va_loss

        self._print_metrics()

        result = {
            'model_name': 'DKVMN',
            'params':     self.params,
            'metrics':    self.metrics,
        }
        return result

    def run(self, df, save_dir: str = None):
        """One-liner: print params → train → evaluate."""
        self.print_params()
        self.train(df, save_dir=save_dir)
        return self.evaluate()

    # ── printing ──────────────────────────────────────────────────────────

    def _print_metrics(self):
        out  = "\n" + "=" * 60 + "\n"
        out += "DKVMN Model - Results\n"
        out += "=" * 60 + "\n"
        out += "\nMetrics:\n"
        out += "-" * 60 + "\n"
        for k, v in self.metrics.items():
            if isinstance(v, float):
                out += f"  {k.upper():.<40} {v:.4f}\n"
            else:
                out += f"  {k.upper():.<40} {v}\n"
        out += "=" * 60 + "\n"
        print(out)

    def _print_copyable_result(self, result):
        import pprint
        out  = "\n" + "=" * 60 + "\n"
        out += "Copy and paste this into the last cell:\n"
        out += "=" * 60 + "\n"
        out += "dkvmn_results = "
        out += pprint.pformat(result)
        out += "\n" + "=" * 60 + "\n"
        print(out)