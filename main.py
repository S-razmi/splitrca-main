import argparse
import torch
from pathlib import Path
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from datetime import datetime
from sklearn.metrics import roc_auc_score
import pandas as pd

# ---- local imports ----
from utils.extract_graph_samples import extract_graph_samples
from utils.graph_dataset import GraphMinuteDataset
from model.dyn_gae import DynamicGraphAutoencoder

# ---------------- CONFIG ----------------
from configs import DATA_PATH, PROCESSED_DIR, CHECKPOINT_DIR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------------------------------


def run_preprocess():
    print("=== [1] PREPROCESSING RAW RCAEVAL DATA ===")
    extract_graph_samples(data_root=DATA_PATH, save_root=PROCESSED_DIR)
    print(f"✅ Finished preprocessing. Saved samples in {PROCESSED_DIR}")


def run_train(epochs=20, lr=1e-3, hidden=64, emb=32):
    print("=== [2] TRAINING DYNAMIC GRAPH AUTOENCODER ===")

    train_ds = GraphMinuteDataset(PROCESSED_DIR, split="train")
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)

    model = DynamicGraphAutoencoder(in_dim=1, hidden_dim=hidden, emb_dim=emb).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    prev_z = None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_name = f"dgae_{timestamp}.pt"

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data in train_loader:
            data = data.to(device)
            z, x_hat = model(data.x, data.edge_index)
            recon_loss = F.mse_loss(x_hat, data.x)
            smooth_loss = 0 if prev_z is None else F.mse_loss(z, prev_z.detach())
            loss = recon_loss + 0.1 * smooth_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            prev_z = z.detach()

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}/{epochs}] Loss: {avg_loss:.6f}")

        ckpt_path = (
            CHECKPOINT_DIR / f"{checkpoint_name.replace('.pt', f'_epoch{epoch+1}.pt')}"
        )
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            },
            ckpt_path,
        )
        print(f"💾 Saved checkpoint: {ckpt_path}")

    latest_path = CHECKPOINT_DIR / "dgae_latest.pt"
    torch.save(model.state_dict(), latest_path)
    print(f"✅ Final model saved to {latest_path}")


def run_eval(checkpoint_path=None, hidden=64, emb=32):
    print("=== [3] EVALUATING MODEL ===")

    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_DIR / "dgae_latest.pt"

    test_ds = GraphMinuteDataset(PROCESSED_DIR, split="test")
    test_loader = DataLoader(test_ds, batch_size=1)

    model = DynamicGraphAutoencoder(in_dim=1, hidden_dim=hidden, emb_dim=emb).to(device)

    # load weights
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

    scores, labels = [], []
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            z, x_hat = model(data.x, data.edge_index)
            score = F.mse_loss(x_hat, data.x, reduction="mean").item()
            scores.append(score)
            labels.append(data.y.item())

    auc = roc_auc_score(labels, scores) if len(set(labels)) > 1 else 0.0
    print(f"AUC (Anomaly Detection): {auc:.4f}")
    df = pd.DataFrame({"score": scores, "label": labels})
    out_path = Path("results_eval.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Saved results → {out_path}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RCAEval Dynamic Graph Anomaly Detection"
    )
    parser.add_argument(
        "--mode",
        choices=["preprocess", "train", "eval"],
        default="preprocess",
        help="Which stage to run: preprocess | train | eval",
    )
    parser.add_argument("--epochs", type=int, default=20)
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
        run_train(epochs=args.epochs, lr=args.lr, hidden=args.hidden, emb=args.emb)
    elif args.mode == "eval":
        run_eval(
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            hidden=args.hidden,
            emb=args.emb,
        )
