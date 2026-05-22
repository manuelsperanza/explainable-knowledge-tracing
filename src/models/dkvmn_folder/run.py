import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score


def binary_entropy(target, pred):
    eps = 1e-10
    loss = target * np.log(np.maximum(eps, pred)) + \
           (1.0 - target) * np.log(np.maximum(eps, 1.0 - pred))
    return -np.mean(loss)


def run_epoch(model, q_arr, qa_arr, t_arr, d_arr,
              optimizer, batch_size, device, is_train):
    """
    q_arr / qa_arr / t_arr / d_arr : (N, seqlen) numpy int arrays
    Returns (loss, accuracy, auc)
    """
    model.train(is_train)
    N = len(q_arr)
    indices = np.arange(N)
    if is_train:
        np.random.shuffle(indices)

    pred_list, target_list = [], []

    for start in range(0, N, batch_size):
        idx = indices[start: start + batch_size]

        q_batch  = torch.LongTensor(q_arr[idx]).to(device)
        qa_batch = torch.LongTensor(qa_arr[idx]).to(device)
        t_batch  = torch.LongTensor(t_arr[idx]).to(device)
        d_batch  = torch.LongTensor(d_arr[idx]).to(device)

        pad_mask = (q_batch == 0)
        target   = ((qa_batch - 1) >= model.n_question).float()
        target[pad_mask] = -1.0

        with torch.set_grad_enabled(is_train):
            preds = model(q_batch, qa_batch, t_batch, d_batch)

            valid = ~pad_mask
            if valid.sum() == 0:
                continue

            p = preds[valid]
            t = target[valid]
            loss = nn.BCELoss()(p, t)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0)
            optimizer.step()

        pred_list.append(p.detach().cpu().numpy())
        target_list.append(t.detach().cpu().numpy())

    all_pred   = np.concatenate(pred_list)
    all_target = np.concatenate(target_list)

    bce = binary_entropy(all_target, all_pred)
    auc = roc_auc_score(all_target, all_pred)
    acc = accuracy_score(all_target, (all_pred > 0.5).astype(float))

    return bce, acc, auc
