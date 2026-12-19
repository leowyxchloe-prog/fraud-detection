"""Score the test period and save the results for the dashboard.

Trains LightGBM, loads the saved LSTM and combines them into the ensemble,
with its weight and every threshold chosen on validation. Saves:
  ml.model_runs       one row per model, with its test results and PR curve
  ml.predictions      the ensemble's score for each test purchase
  ml.dashboard        the view the dashboard reads
  data/dashboard.pkl  a copy, so the dashboard also works with Docker closed
Needs the database:  docker compose up -d --wait
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sqlalchemy import create_engine, text

from evaluate import (average_precision_score, combine, lightgbm_scores,
                      load_split, lstm_scores, pick_threshold, report, run_alone)

MODELS = ["LightGBM", "LSTM", "Ensemble"]
EXPORT = Path(__file__).resolve().parent.parent / "data" / "dashboard.pkl"

DASHBOARD_VIEW = """
CREATE OR REPLACE VIEW ml.dashboard AS
SELECT t.trans_num, t.customer_id, t.ts, t.amt, m.category,
       f.hour, f.txn_count_24h, f.amt_vs_30d_avg,
       p.score, p.flagged, t.is_fraud
FROM ml.predictions p
JOIN core.transactions t USING (trans_num)
JOIN core.merchants m USING (merchant_id)
JOIN features.txn_features f USING (trans_num)
WHERE p.run_id = (SELECT MAX(run_id) FROM ml.predictions)
"""

COMPARISON_QUERY = """
SELECT DISTINCT ON (model) model, threshold, params, metrics
FROM ml.model_runs
WHERE metrics IS NOT NULL
ORDER BY model, run_id DESC
"""


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def pr_curve(y, scores, points=300):
    """A few hundred points of the precision-recall curve, for the chart."""
    precision, recall, _ = precision_recall_curve(y, scores)
    keep = np.unique(np.linspace(0, len(recall) - 1, points).astype(int))
    return {"recall": recall[keep].round(4).tolist(),
            "precision": precision[keep].round(4).tolist()}


def main():
    engine = create_engine(os.getenv(
        "DATABASE_URL", "postgresql+psycopg://postgres:dev@localhost:5432/fraud"))

    df, y, (_, val, test) = load_split()
    # The saved copy has no transaction IDs, so fetch them in the same order.
    ids = pd.read_sql(text("""
        SELECT trans_num, customer_id, is_fraud FROM features.model_input
        ORDER BY customer_id, ts, trans_num"""), engine)
    same = (len(ids) == len(df)
            and (ids["customer_id"].to_numpy() == df["customer_id"].to_numpy()).all()
            and (ids["is_fraud"].to_numpy() == df["is_fraud"].to_numpy()).all())
    if not same:
        raise SystemExit("data/model_input.pkl is out of date. "
                         "Run python3 src/dataset.py first.")

    val_scores, test_scores = {}, {}
    for name, function in [("LightGBM", lightgbm_scores), ("LSTM", lstm_scores)]:
        print(name, flush=True)
        val_scores[name], test_scores[name] = run_alone(function)

    weights = np.round(np.arange(0, 1.01, 0.1), 1)
    weight = float(weights[int(np.argmax(
        [average_precision_score(y[val], combine(val_scores, w)) for w in weights]))])
    print(f"Ensemble: {weight:.0%} LightGBM, {1 - weight:.0%} LSTM", flush=True)
    # Turned back into 0-1 scores; the order, and so every result, is unchanged.
    val_scores["Ensemble"] = sigmoid(combine(val_scores, weight))
    test_scores["Ensemble"] = sigmoid(combine(test_scores, weight))

    amount = np.expm1(df["log_amt"].to_numpy())[test]
    frauds = int(y[test].sum())
    runs = []
    for name in MODELS:
        result = report(name, y[val], val_scores[name], y[test],
                        test_scores[name], amount)
        metrics = {k: float(v) for k, v in result.items() if k != "model"}
        metrics["false_alarms"] = metrics["alerts"] - (frauds - metrics["missed_fraud"])
        metrics["curve"] = pr_curve(y[test], test_scores[name])
        params = {"lightgbm_weight": weight} if name == "Ensemble" else {}
        threshold = float(pick_threshold(y[val], val_scores[name]))
        runs.append((name, threshold, params, metrics))

    print("Saving to PostgreSQL...", flush=True)
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE ml.model_runs ADD COLUMN IF NOT EXISTS metrics JSONB"))
        for name, threshold, params, metrics in runs:
            run_id = conn.execute(text("""
                INSERT INTO ml.model_runs (model, params, pr_auc, threshold, metrics)
                VALUES (:model, CAST(:params AS jsonb), :pr_auc, :threshold,
                        CAST(:metrics AS jsonb))
                RETURNING run_id"""),
                {"model": name, "params": json.dumps(params),
                 "pr_auc": metrics["test_pr_auc"], "threshold": threshold,
                 "metrics": json.dumps(metrics)}).scalar_one()

        # run_id and threshold are now the ensemble's, the last one saved.
        scores = test_scores["Ensemble"]
        rows = zip([run_id] * len(test), ids["trans_num"].to_numpy()[test].tolist(),
                   scores.tolist(), (scores >= threshold).tolist())
        cursor = conn.connection.driver_connection.cursor()
        with cursor.copy("COPY ml.predictions (run_id, trans_num, score, flagged) "
                         "FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        conn.execute(text(DASHBOARD_VIEW))

    dashboard = pd.read_sql(text("SELECT * FROM ml.dashboard"), engine)
    comparison = pd.read_sql(text(COMPARISON_QUERY), engine)
    pd.to_pickle({"threshold": threshold, "data": dashboard,
                  "comparison": comparison}, EXPORT)

    print()
    print(pd.DataFrame({name: m for name, _, _, m in runs})
          .drop("curve").astype(float).round(4).to_string())
    print(f"\nSaved run {run_id} (ensemble), ml.dashboard and {EXPORT.name}")


if __name__ == "__main__":
    main()