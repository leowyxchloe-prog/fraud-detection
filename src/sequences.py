"""Scaling and sequences for the LSTM."""
import numpy as np
import torch

NUMERIC = [
    "log_amt", "hour", "day_of_week", "age", "secs_since_last",
    "txn_count_1h", "txn_count_24h", "spend_24h", "amt_vs_30d_avg",
]

SEQ_LEN = 20

# Long-tailed columns: squash with log(1 + x) before scaling.
SKEWED = ["secs_since_last", "txn_count_1h", "txn_count_24h",
          "spend_24h", "amt_vs_30d_avg"]


def scale(df):
    """Fill gaps and scale, learning every number from the train rows only."""
    X = df[NUMERIC].astype("float64").copy()
    X[SKEWED] = np.log1p(X[SKEWED])

    is_train = df["split"] == "train"
    X = X.fillna(X[is_train].median())
    mean, std = X[is_train].mean(), X[is_train].std()
    return ((X - mean) / std).to_numpy("float32")


class Sequences:
    """Builds (batch, SEQ_LEN, features) windows on demand to save memory.

    Needs df sorted by customer_id, ts (load_data does this). Each window ends
    at the transaction being judged and only looks backwards, within one card.
    """

    def __init__(self, df, device="cpu"):
        customer = df["customer_id"].to_numpy()
        row = np.arange(len(df))
        is_first = np.r_[True, customer[1:] != customer[:-1]]
        first_row = np.maximum.accumulate(np.where(is_first, row, 0))

        self.first_row = torch.tensor(first_row, device=device)
        self.X = torch.tensor(scale(df), device=device)
        # 0 is reserved for padding, so real categories start at 1.
        self.category = torch.tensor(
            df["category"].cat.codes.to_numpy("int64") + 1, device=device)
        self.y = torch.tensor(df["is_fraud"].to_numpy("float32"), device=device)
        self.steps = torch.arange(SEQ_LEN - 1, -1, -1, device=device)

    def batch(self, rows):
        idx = rows[:, None] - self.steps              # oldest -> current
        real = idx >= self.first_row[rows][:, None]   # False = padding
        idx = idx.clamp(min=0)
        X = self.X[idx] * real[..., None]
        X = torch.cat([X, real[..., None].float()], dim=2)  # flag: real or padding
        return X, self.category[idx] * real, self.y[rows]