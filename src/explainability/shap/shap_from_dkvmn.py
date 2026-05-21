from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from src.explainability.shap.core import SHAP
from src.models.dkvmn import DKVMN_Model

MASK_VALUE = -1.0

# Human-readable names for each SHAP input slot.
_INPUT_KEYS = ['qa', 'topic', 'difficulty']


class SHAPFromDkvmn(SHAP):
    def __init__(self, model: DKVMN_Model, quick: bool = False):
        self._quick = quick
        self._model = model
        self._device = model.device

        # Store training data
        self._train_q = model._train_q
        self._train_qa = model._train_qa
        self._train_t = model._train_t
        self._train_d = model._train_d

        seq_len = model.params['seqlen']
        self._seq_len = seq_len

        # Create a wrapper model that outputs predictions at the last timestep
        self._shap_model = _DKVMNShapWrapper(model.model, seq_len)
        self._shap_model.to(self._device)
        self._shap_model.eval()

        n_bg = 10 if quick else 50
        background = self._make_inputs(slice(None, n_bg))

        # Convert background to torch tensors for SHAP
        background_torch = [torch.tensor(b, dtype=torch.float32) for b in background]
        super().__init__(self._shap_model, background_torch)

    def _make_inputs(self, sl):
        return [
            self._train_qa[sl].astype(np.float32),
            self._train_t[sl].astype(np.float32),
            self._train_d[sl].astype(np.float32),
        ]

    def explain(self):
        n_explain = 3 if self._quick else 10
        nsamples = 50 if self._quick else 200

        samples = self._make_inputs(slice(None, n_explain))
        # Create mask for non-padded timesteps (non-zero in first input)
        mask = samples[0] != 0

        # Convert to torch tensors
        samples_torch = [torch.tensor(s, dtype=torch.float32) for s in samples]

        shap_values = super().explain(samples_torch, nsamples=nsamples)

        # SHAP quirk: for multi-input Keras models it always stacks output
        # classes along a trailing axis → shape (..., n_outputs).
        # Our model has 1 output, so squeeze the trailing 1 off every array.
        shap_values = [sv.squeeze(-1) if sv.shape[-1] == 1 else sv
                       for sv in shap_values]

        # Zero padded timesteps on first input (qa)
        shap_values[0] *= mask
        return shap_values

    _CONT = {0: 'qa', 1: 'topic', 2: 'difficulty'}

    @staticmethod
    def _valid_range(sv_qa):
        col_used = (sv_qa != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_qa.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values):
        sv_qa = shap_values[0]              # (n_students, seq_len)
        n_students = sv_qa.shape[0]
        first_t, last_t = self._valid_range(sv_qa)
        span = last_t - first_t

        print("=" * 65)
        print("SHAP EXPLANATION — DKVMN Knowledge Tracing")
        print("=" * 65)
        print(f"\nStudents analysed : {n_students}")
        print(f"Active timesteps  : {first_t} – {last_t - 1}  ({span} steps)\n")
        print("Reading the values:")
        print("  SHAP > 0 → feature at that step INCREASED P(next correct)")
        print("  SHAP < 0 → feature at that step DECREASED P(next correct)")
        print("  SHAP = 0 → no influence (or padded / masked timestep)\n")

        print("─" * 65)
        print("FEATURE IMPORTANCE  (mean |SHAP| across students & timesteps)")
        print("─" * 65)
        imps = {
            name: float(np.abs(shap_values[idx][:, first_t:last_t]).mean())
            for idx, name in self._CONT.items()
        }
        max_imp = max(imps.values()) or 1.0
        for name, imp in sorted(imps.items(), key=lambda x: -x[1]):
            bar = "█" * max(1, round(imp / max_imp * 30))
            print(f"  {name:<20} {imp:.5f}  {bar}")

        print("\n" + "─" * 65)
        print("TEMPORAL IMPORTANCE  ('qa' feature, split into thirds)")
        print("─" * 65)
        avg_len = float((sv_qa != 0).sum(axis=1).mean())
        print(f"  Average non-padded length: {avg_len:.0f} steps")

        third = max(1, span // 3)
        buckets = [
            ("Early  ", first_t,          first_t + third),
            ("Middle ", first_t + third,   first_t + 2 * third),
            ("Recent ", first_t + 2*third, last_t),
        ]
        bucket_imps = [
            (label, float(np.abs(sv_qa[:, a:b]).mean()))
            for label, a, b in buckets
        ]
        max_b = max(v for _, v in bucket_imps) or 1.0
        for label, val in bucket_imps:
            bar = "█" * max(1, round(val / max_b * 30))
            print(f"  {label}  {val:.5f}  {bar}")

        print("\n" + "─" * 65)
        print("TOP INFLUENCE PER STUDENT  (feature: 'qa')")
        print("─" * 65)
        for s in range(n_students):
            row = sv_qa[s, first_t:last_t]
            if row.size == 0 or np.abs(row).max() == 0:
                print(f"  Student {s+1:2d}: no signal (fully padded?)")
                continue
            rel_idx = int(np.argmax(np.abs(row)))
            abs_idx = first_t + rel_idx
            val = float(row[rel_idx])
            arrow = "↑ pushed HIGHER" if val > 0 else "↓ pushed LOWER "
            print(f"  Student {s+1:2d}: step {abs_idx:3d}  SHAP={val:+.4f}  {arrow}")

        print("=" * 65 + "\n")

    def visualize(self, shap_values, input_idx: int = 0, zoom: bool = True):
        key = _INPUT_KEYS[input_idx] if input_idx < len(_INPUT_KEYS) else str(input_idx)
        sv = shap_values[input_idx].copy()

        if sv.ndim == 3:  # embedding: (B, T, emb_dim) → (B, T)
            sv = np.abs(sv).mean(axis=-1)

        first_t, last_t = self._valid_range(shap_values[0])
        if zoom:
            sv = sv[:, first_t:last_t]
            x_label = f'Timestep  (shown: {first_t}–{last_t - 1})'
        else:
            x_label = f'Timestep  (0–{self._seq_len - 1})'

        abs_max = np.abs(sv).max() or 1.0
        fig, ax = plt.subplots(figsize=(12, max(3, sv.shape[0] * 0.6)))
        im = ax.imshow(sv, aspect='auto', cmap='RdBu_r',
                       vmin=-abs_max, vmax=abs_max)
        plt.colorbar(im, ax=ax, label='SHAP value  (red=↑ correct, blue=↓ correct)')
        ax.set_xlabel(x_label)
        ax.set_ylabel('Student')
        ax.set_yticks(range(sv.shape[0]))
        ax.set_yticklabels([f'S{i+1}' for i in range(sv.shape[0])])
        ax.set_title(f'SHAP values — feature: {key}')
        plt.tight_layout()
        plt.show()


class _DKVMNShapWrapper(nn.Module):
    def __init__(self, dkvmn_model, seq_len):
        super().__init__()
        self.dkvmn = dkvmn_model
        self.seq_len = seq_len

    def forward(self, qa_data, topic_data, diff_data):
        qa_data = qa_data.long()
        topic_data = topic_data.long()
        diff_data = diff_data.long()

        preds = self.dkvmn(qa_data, qa_data, topic_data, diff_data)

        return preds[:, -1]