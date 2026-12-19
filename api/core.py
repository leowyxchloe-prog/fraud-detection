"""Database, model and SHAP explanations, shared by the API and the agent."""
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "lightgbm.txt"))
engine = create_engine(
    os.getenv("DATABASE_URL",
              "postgresql+psycopg://postgres:dev@localhost:5432/fraud"),
    pool_pre_ping=True)

# Must match FEATURES in src/dataset.py, in the same order.
NUMERIC = ["log_amt", "hour", "day_of_week", "age", "secs_since_last",
           "txn_count_1h", "txn_count_24h", "spend_24h", "amt_vs_30d_avg"]
FEATURES = NUMERIC + ["category"]
LABELS = {
    "log_amt": "Amount",
    "hour": "Hour of day",
    "day_of_week": "Day of week (0 = Sunday)",
    "age": "Cardholder age",
    "secs_since_last": "Time since the card's last purchase",
    "txn_count_1h": "Purchases in the last hour",
    "txn_count_24h": "Purchases in the last 24 hours",
    "spend_24h": "Spend in the last 24 hours",
    "amt_vs_30d_avg": "Amount vs the card's 30-day average",
    "category": "Merchant category",
}

state = {}


class NotFound(Exception):
    pass


def load_model():
    if MODEL_PATH.exists():
        state["model"] = lgb.Booster(model_file=str(MODEL_PATH))
    return state.get("model")


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def display(feature, value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "none (first purchase or no recent history)"
    if feature == "log_amt":
        return f"${np.expm1(value):,.2f}"
    if feature == "spend_24h":
        return f"${value:,.2f}"
    if feature == "amt_vs_30d_avg":
        return f"{value:.1f}x"
    if feature == "secs_since_last":
        return f"{value / 3600:,.1f} hours"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def explain(trans_num, top=5):
    """Scores and the top SHAP reasons for one purchase."""
    model = state.get("model")
    if model is None:
        raise RuntimeError(f"No model at {MODEL_PATH}. Run src/score.py.")

    query = text(f"""
        SELECT i.category, {", ".join(f"i.{c}" for c in NUMERIC)},
               d.score AS ensemble_score,
               (SELECT params->>'lightgbm_weight' FROM ml.model_runs
                WHERE run_id = (SELECT MAX(run_id) FROM ml.predictions)) AS weight,
               (SELECT threshold FROM ml.model_runs
                WHERE run_id = (SELECT MAX(run_id) FROM ml.predictions)) AS threshold,
               (SELECT threshold FROM ml.model_runs WHERE model = 'LightGBM'
                ORDER BY run_id DESC LIMIT 1) AS lightgbm_threshold,
               (SELECT threshold FROM ml.model_runs WHERE model = 'LSTM'
                ORDER BY run_id DESC LIMIT 1) AS lstm_threshold
        FROM features.model_input i
        LEFT JOIN ml.dashboard d USING (trans_num)
        WHERE i.trans_num = :trans_num""")
    with engine.connect() as conn:
        row = conn.execute(query, {"trans_num": trans_num}).mappings().first()
    if row is None:
        raise NotFound(f"No purchase with trans_num {trans_num}")

    X = pd.DataFrame([{c: row[c] for c in NUMERIC}], dtype="float64")
    X["category"] = pd.Categorical([row["category"]],
                                   categories=model.pandas_categorical[0])

    # LightGBM computes SHAP values itself: one per feature, plus the base
    # value. They are in log-odds and add up to the model's raw score.
    *per_feature, base = model.predict(X, pred_contrib=True)[0]
    order = np.argsort(-np.abs(per_feature))[:top]
    lightgbm_score = float(model.predict(X)[0])

    # The ensemble is w*logit(LightGBM) + (1-w)*logit(LSTM), so the LSTM's
    # score can be worked back out without loading PyTorch.
    lstm_score = None
    ensemble, weight = row["ensemble_score"], row["weight"]
    if ensemble is not None and weight is not None and float(weight) < 1:
        w = float(weight)
        lstm_logit = (logit(ensemble) - w * logit(lightgbm_score)) / (1 - w)
        lstm_score = float(1 / (1 + np.exp(-lstm_logit)))

    return {
        "trans_num": trans_num,
        "ensemble_score": ensemble,
        "lightgbm_score": lightgbm_score,
        "lstm_score": lstm_score,
        # Each model has its own threshold, chosen on validation: their
        # scores are on different scales, so one threshold can't fit all.
        "threshold": row["threshold"],
        "lightgbm_threshold": row["lightgbm_threshold"],
        "lstm_threshold": row["lstm_threshold"],
        "base_value": float(base),
        "reasons": [{"feature": FEATURES[i], "label": LABELS[FEATURES[i]],
                     "value": display(FEATURES[i], X.iloc[0][FEATURES[i]]),
                     "contribution": round(float(per_feature[i]), 4)}
                    for i in order],
        "note": ("Contributions are SHAP values in log-odds for the LightGBM "
                 "part of the ensemble. Positive values push towards fraud."),
    }
