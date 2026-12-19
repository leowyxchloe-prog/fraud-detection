"""Train the LSTM and keep the version with the best validation PR-AUC.

python3 src/lstm.py                      plain LSTM
python3 src/lstm.py --conv               Conv1D -> LSTM
python3 src/lstm.py --conv --attention   Conv1D -> LSTM -> attention

Light by default: runs on the CPU and trains on every fraud plus 10% of normal
purchases. Add --full to train on everything, or --gpu to use the GPU.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve

from dataset import NUMERIC, load_data
from sequences import Sequences

EPOCHS = 15
PATIENCE = 3
NORMAL_SHARE = 0.10      # share of normal purchases to train on
CPU_THREADS = 2          # low, to keep the laptop cool and usable
BATCH_SIZE = 1024
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


class FraudLSTM(nn.Module):
    def __init__(self, n_numeric, n_categories, conv=False, attention=False):
        super().__init__()
        self.embed = nn.Embedding(n_categories + 1, 8, padding_idx=0)
        size = n_numeric + 1 + 8

        # Looks at 3 neighbouring purchases at a time for short patterns.
        self.conv = nn.Conv1d(size, 32, kernel_size=3, padding=1) if conv else None
        self.lstm = nn.LSTM(32 if conv else size, 64, batch_first=True)

        # Scores how relevant each past purchase is to the current one.
        self.query = nn.Linear(64, 64, bias=False) if attention else None
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 if attention else 64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),      # raw score; the loss applies the sigmoid
        )

    def forward(self, X, category):
        real = X[:, :, -1] > 0                        # False = padding
        x = torch.cat([X, self.embed(category)], dim=2)
        if self.conv is not None:
            x = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(x)
        last = out[:, -1]                             # current purchase

        if self.query is not None:
            scores = (out @ self.query(last)[:, :, None]).squeeze(2) / 8  # sqrt(64)
            weights = scores.masked_fill(~real, -1e9).softmax(dim=1)
            summary = (weights[:, :, None] * out).sum(dim=1)
            last = torch.cat([last, summary], dim=1)
        return self.head(last).squeeze(1)


def predict(model, data, rows):
    model.eval()
    with torch.no_grad():
        scores = [torch.sigmoid(model(*data.batch(r)[:2])).cpu()
                  for r in rows.split(4096)]
    return torch.cat(scores).numpy()


def main(conv=False, attention=False, full=False, gpu=False):
    name = "lstm" + "_conv" * conv + "_attention" * attention
    model_path = MODEL_DIR / f"{name}.pt"
    torch.manual_seed(42)
    torch.set_num_threads(CPU_THREADS)
    device = "cpu"
    if gpu:
        device = ("mps" if torch.backends.mps.is_available()
                  else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {name} on {device}")

    df = load_data()
    data = Sequences(df, device)
    split = df["split"].to_numpy()
    train_rows = np.flatnonzero(split == "train")
    if not full:
        # Only the purchases being judged are sampled. Each one still sees
        # its card's complete history, and validation is never sampled.
        fraud = df["is_fraud"].to_numpy()[train_rows]
        keep = np.random.default_rng(42).random(len(train_rows)) < NORMAL_SHARE
        train_rows = train_rows[fraud | keep]
    print(f"Training on {len(train_rows):,} purchases")
    train_rows = torch.tensor(train_rows, device=device)
    val_rows = torch.tensor(np.flatnonzero(split == "val"), device=device)
    y_val = data.y[val_rows].cpu().numpy()

    model = FraudLSTM(len(NUMERIC), df["category"].nunique(),
                      conv, attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Fraud counts for more, but softened with a square root: using the full
    # ratio tends to make training unstable.
    fraud_rate = data.y[train_rows].mean()
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.sqrt((1 - fraud_rate) / fraud_rate))

    best, waited = -1.0, 0
    MODEL_DIR.mkdir(exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        shuffled = train_rows[torch.randperm(len(train_rows), device=device)]
        for rows in shuffled.split(BATCH_SIZE):
            X, category, y = data.batch(rows)
            optimizer.zero_grad()
            loss = loss_fn(model(X, category), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(rows)

        pr_auc = average_precision_score(y_val, predict(model, data, val_rows))
        print(f"epoch {epoch:2d}  loss {total / len(train_rows):.4f}  "
              f"val PR-AUC {pr_auc:.4f}", flush=True)

        if pr_auc > best:
            best, waited = pr_auc, 0
            torch.save(model.state_dict(), model_path)
        else:
            waited += 1
            if waited == PATIENCE:
                break

    model.load_state_dict(torch.load(model_path, map_location=device))
    precision, recall, _ = precision_recall_curve(
        y_val, predict(model, data, val_rows))
    print(f"\nBest validation PR-AUC:  {best:.4f}")
    print(f"Recall at 80% precision: {recall[precision >= 0.80].max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conv", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    main(args.conv, args.attention, args.full, args.gpu)
    