import argparse
import torch
from pathlib import Path
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from datetime import datetime
from sklearn.metrics import roc_auc_score, accuracy_score
import pandas as pd
from tqdm import tqdm

# === [Global metrics over all timesteps & samples] ===
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
import numpy as np
import pandas as pd
from pathlib import Path

# ---- local imports ----
# from preprocess.logs import parse_logs
from utils.extract_graph_samples import extract_graph_samples
from utils.graph_dataset import GraphMinuteDataset
from model.temporal_gnn import TemporalGNN
from utils.misc import collate_sequence

# ---------------- CONFIG ----------------
from configs import DATA_DIR, PROCESSED_DIR, CHECKPOINT_DIR, DRAIN_STATE_PATH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------------------------------

# --- add near your imports in main.py ---
from model.dynamic_gae import DynamicGraphAutoencoder

# --- add these new functions in main.py ---

# # ---------------- Main Controller ----------------
# def fit_drain_parser(data_root: Path = DATA_DIR, state_path: Path = DRAIN_STATE_PATH):
#     """Scans RE2*/RE3* folders, trains Drain cumulatively, saves final state."""
#     exp_dirs = [
#         p
#         for p in data_root.iterdir()
#         if p.is_dir() and p.name.startswith(("RE2", "RE3"))
#     ]
#     if not exp_dirs:
#         raise FileNotFoundError(f"No RE2* or RE3* directories found in {data_root}")

#     exp_dirs = sorted(exp_dirs)
#     print(f"Found DataSets: {[p.name for p in exp_dirs]}")
#     fault_dirs = [
#         p for fault_dir in exp_dirs for p in fault_dir.iterdir() if p.is_dir()
#     ]
#     fault_dirs = sorted(fault_dirs)
#     print(f"Found Experiments Groups: {[p.name for p in fault_dirs]}")

#     for fault_dir in tqdm(fault_dirs):
#         for run_dir in fault_dir.iterdir():
#             if not run_dir.is_dir():
#                 continue

#             log_path = run_dir / "logs.csv"
#             inject_path = run_dir / "inject_time.txt"

#             if not log_path.exists() or not inject_path.exists():
#                 print(f"⚠ Skipping {run_dir}, missing logs.csv or inject_time.txt")
#                 continue

#             try:
#                 df = pd.read_csv(log_path)
#                 df["datetime"] = pd.to_datetime(df["timestamp"])
#                 df = df.dropna(subset=["datetime", "message"])
#                 df["message"] = df["message"].astype(str)

#                 # with open(inject_path) as f:
#                 #     inject_time = float(open(inject_path).read().strip())
#                 #     inject_time = pd.to_datetime(inject_time, unit="s")
#                 # if pd.isna(inject_time):
#                 #     raise ValueError(f"Invalid inject_time.txt in {inject_path.parent}")

#                 # train_df = df[df["datetime"] < inject_time]
#                 print(
#                     f"→ Training Drain on {len(df)} pre-injection logs ({inject_path.parent})"
#                 )
#                 _ = parse_logs(df, state_path, True)
#             except Exception as e:
#                 print(f"✗ Error processing {run_dir}: {e}")

#     print("\n✅ All experiments processed. Final Drain state saved at:", state_path)


def run_preprocess():
    print("=== [1] PREPROCESSING RAW RCAEVAL DATA ===")
    extract_graph_samples(data_root=DATA_DIR, save_root=PROCESSED_DIR)
    print(f"✅ Finished preprocessing. Saved samples in {PROCESSED_DIR}")


def run_train(epochs=30, lr=1e-3, hidden=64, emb=32, step_subsample=None):
    print("=== [2] TRAINING Dynamic GAE (next-step reconstruction) ===")
    dataset_dir = PROCESSED_DIR / "RE3" / "RE3-TT"
    train_ds = GraphMinuteDataset(dataset_dir, split="Train")
    train_loader = DataLoader(
        train_ds, batch_size=4, shuffle=True, collate_fn=collate_sequence
    )

    # infer dims from first graph in the first sequence
    sample_seq = next(iter(train_loader))
    sample_last = sample_seq[-1]
    in_dim = sample_last.x.size(1)

    model = DynamicGraphAutoencoder(in_dim=in_dim, hidden_dim=hidden, emb_dim=emb).to(
        device
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_base = f"dgae_{timestamp}"

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for sequence in train_loader:
            sequence = [b.to(device) for b in sequence]
            seq_len = len(sequence)  # expected 31

            # Optionally subsample timesteps for speed (e.g., step_subsample=2 -> t=1,3,5,...)
            if step_subsample is None or step_subsample < 1:
                t_indices = range(1, seq_len)  # predict t using prefix [:t]
            else:
                t_indices = range(1, seq_len, step_subsample)

            loss_accum = 0.0
            n_terms = 0

            # Teacher forcing: predict step t from prefix [0..t-1]
            for t in t_indices:
                prefix = sequence[:t]  # input history up to t-1
                x_pred_t, _, _ = model(prefix)  # predicts graph at step t
                target_t = sequence[t]  # ground-truth batch for step t

                # Per-graph loss; use mean to get a scalar for this timestep
                loss_t, _, _ = model.reconstruction_loss(
                    x_pred_t, target_t, reduction="mean"
                )
                loss_accum += loss_t
                n_terms += 1

            if n_terms == 0:
                continue  # safety: should not happen

            loss = loss_accum / n_terms

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += float(loss.item())

        avg = total_loss / max(1, len(train_loader))
        print(f"[Epoch {epoch+1:03d}/{epochs}] Next-step Recon MSE: {avg:.6f}")

        ckpt_path = CHECKPOINT_DIR / f"{ckpt_base}_epoch{epoch+1}.pt"
        torch.save(
            {"epoch": epoch + 1, "model_state_dict": model.state_dict(), "loss": avg},
            ckpt_path,
        )
        print(f"💾 Saved checkpoint: {ckpt_path}")

    latest_path = CHECKPOINT_DIR / "dgae_latest.pt"
    torch.save(model.state_dict(), latest_path)
    print(f"✅ Final model saved to {latest_path}")


def run_eval(checkpoint_path=None, hidden=64, emb=32):
    print("=== [3] EVALUATING Dynamic GAE (reconstruction error) ===")

    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_DIR / "dgae_latest.pt"

    dataset_dir = PROCESSED_DIR / "RE3" / "RE3-TT"

    test_ds = GraphMinuteDataset(dataset_dir, split="Test")
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_sequence
    )

    # infer in_dim
    first_seq = next(iter(test_loader))
    in_dim = first_seq[-1].x.size(1)

    model = DynamicGraphAutoencoder(in_dim=in_dim, hidden_dim=hidden, emb_dim=emb).to(
        device
    )

    if checkpoint_path.exists():
        print(f"Loading weights from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.eval()

    # === [Per-timestep NEXT-STEP evaluation] ===
    THRESHOLD = 0.04

    scores, labels, preds = [], [], []

    with torch.no_grad():
        for sequence in test_loader:
            sequence = [b.to(device) for b in sequence]
            seq_len = len(sequence)  # expected 31

            timestep_errs = []

            # Predict step t using prefix [0 .. t-1]; start from t=1 (no history for t=0)
            for t in range(2, seq_len):
                prefix = sequence[:t]  # length t
                x_recon_next, _, _ = model(
                    prefix
                )  # predicts the NEXT step (i.e., step t)
                batch_t = sequence[t]  # ground-truth at step t

                # Get per-graph reconstruction error for this timestep
                _, _, graph_err = model.reconstruction_loss(
                    x_recon_next, batch_t, reduction="none"
                )
                err_t = float(graph_err.mean().detach().cpu().item())
                timestep_errs.append(err_t)

            # Labels for evaluated timesteps t=1..30:
            # normal if t<15, abnormal if t>=15  (i.e., t in [1..14] normal, [15..30] abnormal)
            y = [0 if t < 15 else 1 for t in range(2, seq_len)]
            p = [1 if e >= THRESHOLD else 0 for e in timestep_errs]

            scores.extend(timestep_errs)
            labels.extend(y)
            preds.extend(p)

    if len(set(labels)) > 1:
        auc = roc_auc_score(labels, scores)
    else:
        auc = float("nan")

    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    cm = confusion_matrix(labels, preds)

    print("=== [NEXT-STEP Evaluation @ fixed threshold = 0.07] ===")
    print(f"AUC (recon error): {auc:.4f}")
    print(f"Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
    print("Confusion Matrix [rows: true 0/1, cols: pred 0/1]:")
    print(cm)

    # === [Save detailed results to CSV] ===
    # Also store the timestep indices we evaluated (1..30) repeated per sample length
    # If you want exact t per row, you can accumulate them in a list during the loop.
    df = pd.DataFrame(
        {
            "score": scores,
            "label": labels,
            "pred@thr=0.07": preds,
            "thr": [THRESHOLD] * len(scores),
        }
    )
    out_path = Path("results_eval_dgae.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Saved results → {out_path}")

    # === [Save detailed results to CSV] ===
    df = pd.DataFrame(
        {
            "score": scores,
            "label": labels,
            "pred@thr=0.07": preds,
            "thr": [THRESHOLD] * len(scores),
        }
    )
    out_path = Path("results_eval_dgae.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Saved results → {out_path}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RCAEval Dynamic Graph Anomaly Detection"
    )
    parser.add_argument(
        "--mode",
        choices=["preprocess", "train", "eval", "fit_drain_parser"],
        default="eval",
        help="Which stage to run: preprocess | train | eval",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--emb", type=int, default=32)
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint for evaluation"
    )
    args = parser.parse_args()

    if args.mode == "preprocess":
        run_preprocess()
    elif args.mode == "train":
        run_train(epochs=args.epochs, lr=args.lr, hidden=args.hidden)
    elif args.mode == "eval":
        run_eval(
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            hidden=args.hidden,
        )
