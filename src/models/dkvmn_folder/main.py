import os
import numpy as np
import torch

from models.dkvmn_folder.load_data import DATA
from models.dkvmn_folder.model import DKVMNModel
from models.dkvmn_folder.run import run_epoch


def main():

    # Data
    n_question = 4240
    n_topic = 200
    n_difficulty = 5
    seqlen = 200

    # Model
    batch_size = 32
    q_embed_dim = 50
    qa_embed_dim = 200
    topic_embed_dim = 10
    diff_embed_dim = 5
    memory_size = 20
    final_fc_dim = 50

    # Training
    lr = 0.01
    momentum = 0.9
    max_iter = 100
    seed = 1024
    gpu = -1   # -1 = CPU

    # Paths
    data_dir = "../data"
    data_name = "kt_dataset_v2"
    save_dir = "../models/model_dkvmn_v2"

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        f"cuda:{gpu}"
        if gpu >= 0 and torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    # ─────────────────────────────────────────────────────────────
    # Data
    # ─────────────────────────────────────────────────────────────

    dat = DATA_V2(
        n_question=n_question,
        seqlen=seqlen
    )

    train_q, train_qa, train_t, train_d = dat.load_data(
        os.path.join(data_dir, data_name + "_train1.csv")
    )

    valid_q, valid_qa, valid_t, valid_d = dat.load_data(
        os.path.join(data_dir, data_name + "_valid1.csv")
    )

    print(f"Train: {train_q.shape}")
    print(f"Valid: {valid_q.shape}")


    model = DKVMNModel(
        n_question=n_question,
        seqlen=seqlen,
        q_embed_dim=q_embed_dim,
        qa_embed_dim=qa_embed_dim,
        memory_size=memory_size,
        n_topic=n_topic,
        topic_embed_dim=topic_embed_dim,
        n_difficulty=n_difficulty,
        diff_embed_dim=diff_embed_dim,
        final_fc_dim=final_fc_dim,
    ).to(device)


    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=20,
        gamma=0.667
    )

    os.makedirs(save_dir, exist_ok=True)

    best_auc = 0.0
    best_epoch = 0


    for epoch in range(1, max_iter + 1):

        tr_loss, tr_acc, tr_auc = run_epoch(
            model,
            train_q,
            train_qa,
            train_t,
            train_d,
            optimizer,
            batch_size,
            device,
            is_train=True
        )

        va_loss, va_acc, va_auc = run_epoch(
            model,
            valid_q,
            valid_qa,
            valid_t,
            valid_d,
            optimizer,
            batch_size,
            device,
            is_train=False
        )

        scheduler.step()

        print(
            f"Epoch {epoch:3d} | "
            f"train loss {tr_loss:.4f} "
            f"acc {tr_acc:.4f} "
            f"auc {tr_auc:.4f} | "
            f"valid loss {va_loss:.4f} "
            f"acc {va_acc:.4f} "
            f"auc {va_auc:.4f}"
        )

        # Save best model
        if va_auc > best_auc:

            best_auc = va_auc
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                os.path.join(save_dir, "best_model.pt")
            )

            print(
                f"  → Nouveau meilleur modèle sauvegardé "
                f"(epoch {epoch}, valid AUC {best_auc:.4f})"
            )

    print("\nTraining terminé")
    print(f"Best epoch: {best_epoch}")
    print(f"Best valid AUC: {best_auc:.4f}")


    test_path = os.path.join(
        data_dir,
        data_name + "_test.csv"
    )

    if os.path.exists(test_path):

        test_q, test_qa, test_t, test_d = dat.load_data(test_path)

        model.load_state_dict(
            torch.load(
                os.path.join(save_dir, "best_model.pt"),
                map_location=device
            )
        )

        te_loss, te_acc, te_auc = run_epoch(
            model,
            test_q,
            test_qa,
            test_t,
            test_d,
            optimizer,
            batch_size,
            device,
            is_train=False
        )

        print(
            f"Test | "
            f"loss {te_loss:.4f} "
            f"acc {te_acc:.4f} "
            f"auc {te_auc:.4f}"
        )


if __name__ == "__main__":
    main()