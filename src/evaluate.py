"""Final test on fraudTest.csv. Run once, after every modelling choice is made.

Each model's alert threshold is chosen on validation, then applied unchanged
to the test set. A weighted ensemble of the two is also tested, with its
weight chosen on validation. LightGBM and PyTorch run in separate processes because
loading both together can freeze on a Mac.
"""
import multiprocessing as mp
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from dataset import features, NUMERIC, load_data

TARGET_PRECISION = 0.80
LIGHTGBM_PATH = Path(__file__).resolve().parent.parent / "models" / "lightgbm.txt"


def load_split():
    df = load_data()
    split = df["split"].to_numpy()
    rows = [np.flatnonzero(split == s) for s in ["train", "val", "test"]]
    return df, df["is_fraud"].to_numpy().astype(int), rows


def lightgbm_scores():
    import lightgbm as lgb

    df, y, (train, val, test) = load_split()
    X = df[features]
    print("  training...", flush=True)
    model = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        min_child_samples=100, metric="None", random_state=42, verbose=-1)
    model.fit(X.iloc[train], y[train],
              eval_set=[(X.iloc[val], y[val])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    # Saved for the API, which uses it to explain each alert.
    model.booster_.save_model(LIGHTGBM_PATH)
    print("  scoring...", flush=True)
    return [model.predict_proba(X.iloc[rows])[:, 1] for rows in (val, test)]


def lstm_scores():
    import torch

    from lstm import MODEL_DIR, FraudLSTM, predict
    from sequences import Sequences

    torch.set_num_threads(2)
    df, _, (_, val, test) = load_split()
    model = FraudLSTM(len(NUMERIC), df["category"].nunique())
    model.load_state_dict(torch.load(MODEL_DIR / "lstm.pt", map_location="cpu"))
    data = Sequences(df)
    print("  scoring...", flush=True)
    return [predict(model, data, torch.tensor(rows)) for rows in (val, test)]


def run_alone(function):
    """Run in a fresh process, so the two libraries never meet."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(function).result()


def pick_threshold(y_val, scores):
    """Lowest threshold that still reaches the target precision."""
    precision, _, thresholds = precision_recall_curve(y_val, scores)
    return thresholds[precision[:-1] >= TARGET_PRECISION].min()


def combine(scores, weight):
    """Weighted average of the two models in log-odds.

    The LSTM trained on 10% of normal purchases, so its scores run higher.
    Log-odds turn that into a constant shift, which the threshold absorbs.
    """
    def logit(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))
    return weight * logit(scores["LightGBM"]) + (1 - weight) * logit(scores["LSTM"])


def report(name, y_val, val_scores, y_test, test_scores, amount):
    alert = test_scores >= pick_threshold(y_val, val_scores)
    fraud = y_test == 1
    caught = alert & fraud
    return {
        "model": name,
        "val_pr_auc": average_precision_score(y_val, val_scores),
        "test_pr_auc": average_precision_score(y_test, test_scores),
        "precision": caught.sum() / alert.sum(),
        "recall": caught.sum() / fraud.sum(),
        "alerts": alert.sum(),
        "missed_fraud": (fraud & ~alert).sum(),
        "fraud_value_caught": amount[caught].sum() / amount[fraud].sum(),
    }


def main():
    df, y, (_, val, test) = load_split()
    amount = np.expm1(df["log_amt"].to_numpy())[test]

    val_scores, test_scores = {}, {}
    for name, function in [("LightGBM", lightgbm_scores), ("LSTM", lstm_scores)]:
        print(name, flush=True)
        start = time.time()
        val_scores[name], test_scores[name] = run_alone(function)
        print(f"  done in {time.time() - start:.0f}s", flush=True)

    # Choose the ensemble weight on validation only.
    weights = np.round(np.arange(0, 1.01, 0.1), 1)
    val_pr_auc = [average_precision_score(y[val], combine(val_scores, w))
                  for w in weights]
    best = weights[int(np.argmax(val_pr_auc))]
    print(f"Ensemble: {best:.0%} LightGBM, {1 - best:.0%} LSTM "
          "(chosen on validation)", flush=True)
    val_scores["Ensemble"] = combine(val_scores, best)
    test_scores["Ensemble"] = combine(test_scores, best)

    results = [report(name, y[val], val_scores[name], y[test],
                      test_scores[name], amount)
               for name in ["LightGBM", "LSTM", "Ensemble"]]
    print()
    print(pd.DataFrame(results).round(4).set_index("model").T.to_string())


if __name__ == "__main__":
    main()