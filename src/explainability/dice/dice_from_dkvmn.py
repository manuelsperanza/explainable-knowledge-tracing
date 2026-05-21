import numpy as np
import pandas as pd
import torch
import dice_ml
from IPython.display import display

from src.explainability.dice.core import DiCE
from src.models.dkvmn import DKVMN_Model


def get_dice_data_from_dkvmn(model: DKVMN_Model):
    q_arr  = np.concatenate([model._train_q,  model._valid_q],  axis=0)
    qa_arr = np.concatenate([model._train_qa, model._valid_qa], axis=0)
    t_arr  = np.concatenate([model._train_t,  model._valid_t],  axis=0)
    d_arr  = np.concatenate([model._train_d,  model._valid_d],  axis=0)

    n_question = model.params['n_question']
    seqlen     = model.params['seqlen']

    correct_arr = np.where(
        q_arr > 0,
        (qa_arr - q_arr) // n_question,
        0,
    ).astype(np.int64).clip(0, 1)

    # Length of each sequence (number of non-padded steps)
    seq_lengths = (q_arr != 0).sum(axis=1)           # (N,)
    valid_mask  = seq_lengths > 0
    last_idx    = np.clip(seq_lengths - 1, 0, seqlen - 1)

    # Target = correctness at the last valid timestep
    targets = correct_arr[np.arange(len(q_arr)), last_idx]

    # Keep only sequences with at least one real interaction
    q_arr       = q_arr[valid_mask]
    t_arr       = t_arr[valid_mask]
    d_arr       = d_arr[valid_mask]
    correct_arr = correct_arr[valid_mask]
    targets     = targets[valid_mask]

    # Build flat feature matrix
    # Groups: correct | question | topic | difficulty
    parts = [
        correct_arr.astype(np.float64),  # feature_0
        q_arr.astype(np.float64),        # feature_1
        t_arr.astype(np.float64),        # feature_2
        d_arr.astype(np.float64),        # feature_3
    ]
    feature_names = [
        f"feature_{feat_idx}_{t}"
        for feat_idx in range(4)
        for t in range(seqlen)
    ]

    X_flat = np.concatenate(parts, axis=1)
    df = pd.DataFrame(X_flat, columns=feature_names)
    df['target'] = targets.astype(int)

    return df, feature_names


class DKVMNWrapper:
    def __init__(self, dkvmn_model, n_question: int, seqlen: int, device):
        self.model      = dkvmn_model
        self.n_question = n_question
        self.seqlen     = seqlen
        self.device     = device

    def _parse_flat(self, X):
        """Split flat input back into the four integer arrays."""
        X  = np.asarray(X, dtype=np.float64)
        T  = self.seqlen
        nq = self.n_question

        # Round floats to nearest integer; clip to valid ranges
        correct = np.round(X[:, 0*T:1*T]).astype(np.int64).clip(0, 1)
        q       = np.round(X[:, 1*T:2*T]).astype(np.int64).clip(0, nq)
        topic   = np.round(X[:, 2*T:3*T]).astype(np.int64).clip(0, None)
        diff    = np.round(X[:, 3*T:4*T]).astype(np.int64).clip(0, None)

        # Rebuild qa encoding
        qa = q + correct * nq

        return correct, q, qa, topic, diff

    def predict_proba(self, X):
        correct, q, qa, topic, diff = self._parse_flat(X)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(
                torch.tensor(q,     dtype=torch.long, device=self.device),
                torch.tensor(qa,    dtype=torch.long, device=self.device),
                torch.tensor(topic, dtype=torch.long, device=self.device),
                torch.tensor(diff,  dtype=torch.long, device=self.device),
            )                                                    # (B, T)
            preds_np = preds.cpu().numpy()

        # Use the last non-padded prediction (last step where q != 0)
        last_valid = np.clip((q != 0).sum(axis=1) - 1, 0, self.seqlen - 1)
        p1 = preds_np[np.arange(len(q)), last_valid]            # (B,)

        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class DiCEFromDkvmn(DiCE):
    _FEATURE_LABELS = {
        0: 'correct',
        1: 'question_id',
        2: 'topic_id',
        3: 'difficulty',
    }

    def __init__(self, model: DKVMN_Model):
        df, feature_names = get_dice_data_from_dkvmn(model)
        self.sequence_len = model.params['seqlen']
        self.n_question   = model.params['n_question']

        wrapper = DKVMNWrapper(
            model.model,
            model.params['n_question'],
            model.params['seqlen'],
            model.device,
        )

        data_obj  = dice_ml.Data(
            dataframe=df,
            continuous_features=feature_names,
            outcome_name='target',
        )
        model_obj = dice_ml.Model(model=wrapper, backend='sklearn')
        self.exp  = dice_ml.Dice(data_obj, model_obj)

        data_iface = self.exp.data_interface
        for col in data_iface.continuous_feature_names:
            data_iface.data_df[col] = data_iface.data_df[col].astype(np.float64)

    def _readable_col(self, col: str) -> str:
        _, feat_idx, t = col.split('_')
        return f"{self._FEATURE_LABELS.get(int(feat_idx), col)}_t{t}"

    def get_uncertain_query(self, n_candidates: int = 500):
        """
        Return the row whose predicted probability is closest to 0.5
        (i.e. the model is most uncertain about it) — easiest for DiCE to flip.
        Searches among the first `n_candidates` rows of the dataset.
        """
        df_sample = self.exp.data_interface.data_df.head(n_candidates)
        X = df_sample.drop(columns=["target"]).values
        proba = self.exp.model.model.predict_proba(X)[:, 1]
        best_idx = int(np.argmin(np.abs(proba - 0.5)))
        print(f"  Selected row {best_idx} — predicted prob = {proba[best_idx]:.3f}")
        return df_sample.iloc[best_idx : best_idx + 1].drop(columns=["target"])

    def explain(
        self,
        query_df,
        last_n_steps: int = 10,
        sample_size: int = 2000,
        limit_steps: int = 50,
    ):
        # Detect the actual last non-padded timestep from the question column.
        # DiCE must vary features inside the real sequence, not in the zero-padding
        # at the end — changing padding has zero effect on the prediction.
        q_cols = sorted(
            [c for c in query_df.columns if c.startswith("feature_1_")],
            key=lambda c: int(c.split("_")[-1]),
        )
        q_vals = query_df[q_cols].values[0]          # (seqlen,)
        nonzero_t = np.where(q_vals != 0)[0]
        if len(nonzero_t) == 0:
            raise ValueError("Query sequence has no real interactions (all padding).")

        last_valid_t = int(nonzero_t[-1])
        min_t        = max(0, last_valid_t - last_n_steps + 1)
        print(f"  Sequence length: {len(nonzero_t)} steps | "
              f"varying timesteps {min_t}–{last_valid_t}")

        features_to_vary = [
            c for c in query_df.columns
            if "feature_1_" not in c   # question_id — fixed
            and "feature_2_" not in c  # topic_id    — fixed
            and min_t <= int(c.split("_")[-1]) <= last_valid_t
        ]

        # Keep correct_* strictly binary (DiCE samples continuous values)
        permitted_range = {
            c: [0.0, 1.0]
            for c in features_to_vary
            if c.startswith("feature_0_")
        }

        return self.exp.generate_counterfactuals(
            query_df,
            total_CFs=3,
            desired_class="opposite",
            features_to_vary=features_to_vary,
            permitted_range=permitted_range,
            sample_size=sample_size,
            limit_steps_ls=limit_steps,
            posthoc_sparsity_param=None,
        )

    def visualize_diff(self, query_df, cf):
        cfs_df = cf.cf_examples_list[0].final_cfs_df
        if cfs_df is None or len(cfs_df) == 0:
            print("No counterfactuals found.")
            return

        changed = [
            c for c in query_df.columns
            if not (cfs_df[c].values == query_df[c].values[0]).all()
        ]
        if not changed:
            print("No features changed (model boundary may be too sharp).")
            return

        rename       = {c: self._readable_col(c) for c in changed}
        correct_cols = [c for c in changed if c.startswith("feature_0_")]

        # Original query
        q = query_df[changed].rename(columns=rename)
        q.insert(0, 'outcome',
                 cf.cf_examples_list[0].test_instance_df['target'].values[0])

        # Counterfactuals — round correct back to 0/1
        r = cfs_df[changed].copy().reset_index(drop=True)
        for c in correct_cols:
            r[c] = r[c].round().astype(int)
        r = r.rename(columns=rename)
        r.insert(0, 'outcome', cfs_df['target'].values)

        print("Query (original):")
        display(q)
        print("Counterfactuals (changed columns only):")
        display(r)
