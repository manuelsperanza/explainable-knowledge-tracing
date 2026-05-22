from matplotlib import pyplot as plt
import numpy as np
import torch
import shap
from src.models.dkvmn import DKVMN_Model

_INPUT_KEYS = ['qa', 'topic', 'difficulty']


class SHAPFromDkvmn:
    """
    SHAP explanations for DKVMN using KernelExplainer (model-agnostic).

    Two key design choices vs a naive implementation
    ------------------------------------------------
    1. Full history preserved
       DKVMN is a memory model — earlier interactions build its knowledge state.
       For each student we keep their early history (positions 0..start-1) FIXED
       and only let SHAP vary the last ``last_n_steps`` real interactions.
       This gives the right answer to "given this student's history, which of
       their recent interactions mattered most?"

    2. Robust last-valid index
       We use the actual last non-zero position (numpy argmax on flipped mask)
       instead of (count-1), which breaks when KernelExplainer blends background
       and sample values and creates non-contiguous patterns.
    """

    def __init__(self, model: DKVMN_Model, quick: bool = False,
                 last_n_steps: int = 10):
        self._model_obj    = model
        self._device       = model.device
        self._n_question   = model.params['n_question']
        self._seq_len      = model.params['seqlen']
        self._last_n_steps = last_n_steps
        self._quick        = quick

        self._train_qa = model._train_qa   # (N, seqlen) int64, left-aligned
        self._train_t  = model._train_t
        self._train_d  = model._train_d

        # Background flat features — stored once, reused per student
        n_bg  = 10 if quick else 50
        n_exp = 3  if quick else 10
        # Use different sequences than the samples to avoid trivial zero SHAP values
        self._bg_flat = self._make_window_flat(slice(n_exp, n_exp + n_bg))

    # ── helpers ───────────────────────────────────────────────────────────

    def _last_real_t(self, qa_arr):
        """
        Index of the last non-padded timestep for each row.
        Original data is left-aligned so (nonzeros).sum()-1 works here.
        """
        lengths = (qa_arr != 0).sum(axis=1)
        return np.clip(lengths - 1, 0, self._seq_len - 1).astype(int)

    @staticmethod
    def _last_nonzero_idx(qa_full):
        """
        Actual index of the last non-zero element per row — robust to gaps.
        Uses argmax on the flipped mask (O(T) per row, fully vectorised).
        Returns (B,) int64 array; rows with all zeros get index 0.
        """
        nonzero = (qa_full != 0)                     # (B, T)  bool
        has_data = nonzero.any(axis=1)               # (B,)
        flipped_argmax = np.argmax(nonzero[:, ::-1], axis=1)   # (B,)
        T = qa_full.shape[1]
        return np.where(has_data, T - 1 - flipped_argmax, 0).astype(np.int64)

    def _make_window_flat(self, sl):
        """
        Flat matrix (n_rows, 3*N): last N real steps of each sequence,
        left-aligned inside the window (real data at 0..n_real-1).
        """
        N  = self._last_n_steps
        qa = self._train_qa[sl].copy()
        t  = self._train_t[sl].copy()
        d  = self._train_d[sl].copy()

        last_t = self._last_real_t(qa)
        n_rows = len(last_t)

        flat_qa = np.zeros((n_rows, N), dtype=np.float64)
        flat_t  = np.zeros_like(flat_qa)
        flat_d  = np.zeros_like(flat_qa)

        for i, lt in enumerate(last_t):
            start  = max(0, lt - N + 1)
            n_real = lt - start + 1
            flat_qa[i, :n_real] = qa[i, start: lt + 1]
            flat_t[i,  :n_real] = t[i,  start: lt + 1]
            flat_d[i,  :n_real] = d[i,  start: lt + 1]

        return np.concatenate([flat_qa, flat_t, flat_d], axis=1)

    def _make_predict_fn(self, qa_full_ctx, t_full_ctx, d_full_ctx, window_start):
        """
        Build a per-student predict function for KernelExplainer.

        The function takes a flat window (B, 3*N) and:
          - copies the student's early history (0..window_start-1) into every row
          - places the perturbed window at positions window_start..window_start+N-1
          - runs the full model
          - reads the prediction at the *actual* last non-zero position

        Parameters
        ----------
        qa_full_ctx, t_full_ctx, d_full_ctx : (seq_len,) int64
            The student's complete original sequence (used for context).
        window_start : int
            First index of the explained window in the original sequence.
        """
        N  = self._last_n_steps
        T  = self._seq_len
        nq = self._n_question
        dev = self._device
        model = self._model_obj.model

        def predict_fn(X_flat):
            B = len(X_flat)

            qa_win = np.round(X_flat[:, :N]).astype(np.int64).clip(0, None)
            t_win  = np.round(X_flat[:, N:2*N]).astype(np.int64).clip(0, None)
            d_win  = np.round(X_flat[:, 2*N:]).astype(np.int64).clip(0, None)

            # Start from the student's actual full sequence
            qa_full = np.tile(qa_full_ctx, (B, 1)).copy()  # (B, T)
            t_full  = np.tile(t_full_ctx,  (B, 1)).copy()
            d_full  = np.tile(d_full_ctx,  (B, 1)).copy()

            # Overwrite only the explained window with SHAP's perturbations
            end = min(window_start + N, T)
            n_win = end - window_start
            qa_full[:, window_start:end] = qa_win[:, :n_win]
            t_full[:,  window_start:end] = t_win[:, :n_win]
            d_full[:,  window_start:end] = d_win[:, :n_win]

            # Recover question indices: qa = q + correct * n_question
            q_full = np.where(qa_full > nq, qa_full - nq, qa_full)

            # Robust last-valid index (handles non-contiguous gaps from blending)
            last_valid_np = SHAPFromDkvmn._last_nonzero_idx(qa_full)

            with torch.no_grad():
                model.eval()
                preds = model(
                    torch.tensor(q_full,  dtype=torch.long, device=dev),
                    torch.tensor(qa_full, dtype=torch.long, device=dev),
                    torch.tensor(t_full,  dtype=torch.long, device=dev),
                    torch.tensor(d_full,  dtype=torch.long, device=dev),
                )                                           # (B, T)
                lv = torch.tensor(last_valid_np, dtype=torch.long, device=dev)
                result = preds.gather(1, lv.unsqueeze(1)).squeeze(1)

            return result.cpu().numpy().astype(np.float64)

        return predict_fn

    # ── public API ────────────────────────────────────────────────────────

    def explain(self):
        N        = self._last_n_steps
        n_exp    = 3   if self._quick else 10
        nsamples = 50  if self._quick else 200

        last_t_arr = self._last_real_t(self._train_qa[:n_exp])

        sv_qa = np.zeros((n_exp, self._seq_len), dtype=np.float64)
        sv_t  = np.zeros_like(sv_qa)
        sv_d  = np.zeros_like(sv_qa)

        for i in range(n_exp):
            lt     = last_t_arr[i]
            start  = max(0, lt - N + 1)
            n_real = lt - start + 1

            # Flat features for this student's explained window
            sample_flat = np.zeros((1, 3 * N), dtype=np.float64)
            sample_flat[0, :n_real]          = self._train_qa[i, start: lt + 1]
            sample_flat[0, N     :N + n_real] = self._train_t[i,  start: lt + 1]
            sample_flat[0, 2*N   :2*N+n_real] = self._train_d[i,  start: lt + 1]

            # Per-student predict function: keeps early history fixed
            predict_fn = self._make_predict_fn(
                self._train_qa[i].copy(),
                self._train_t[i].copy(),
                self._train_d[i].copy(),
                window_start=start,
            )

            print(f"  Student {i+1:2d}/{n_exp} — "
                  f"context {start} steps, window {n_real} steps …")
            exp_i  = shap.KernelExplainer(predict_fn, self._bg_flat)
            sv_i   = exp_i.shap_values(sample_flat, nsamples=nsamples)
            # sv_i : (1, 3*N)

            sv_qa[i, start: lt + 1] = sv_i[0, :n_real]
            sv_t[i,  start: lt + 1] = sv_i[0, N     :N + n_real]
            sv_d[i,  start: lt + 1] = sv_i[0, 2*N   :2*N + n_real]

        return [sv_qa, sv_t, sv_d]

    # ── display helpers (unchanged) ───────────────────────────────────────

    _CONT = {0: 'qa', 1: 'topic', 2: 'difficulty'}

    @staticmethod
    def _valid_range(sv_qa):
        col_used = (sv_qa != 0).any(axis=0)
        idx = np.where(col_used)[0]
        if len(idx) == 0:
            return 0, sv_qa.shape[1]
        return int(idx[0]), int(idx[-1]) + 1

    def summarize(self, shap_values):
        sv_qa = shap_values[0]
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
            ("Early  ", first_t,            first_t + third),
            ("Middle ", first_t + third,     first_t + 2 * third),
            ("Recent ", first_t + 2 * third, last_t),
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
