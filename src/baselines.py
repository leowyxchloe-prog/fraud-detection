import time
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve

from dataset import features, load_data

df = load_data()
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]

X_train, y_train = train[features], train["is_fraud"].astype(int)
X_val, y_val = val[features], val["is_fraud"].astype(int)


def train_lightgbm():
    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        metric="None",
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_train, y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def train_xgboost():
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def recall_at_precision(y, scores, target=0.80):
    precision, recall, _ = precision_recall_curve(y, scores)
    return recall[precision >= target].max()


results = []
for name, train_model in [("LightGBM", train_lightgbm), ("XGBoost", train_xgboost)]:
    start = time.time()
    model = train_model()
    scores = model.predict_proba(X_val)[:, 1]
    results.append({
        "model": name,
        "pr_auc": average_precision_score(y_val, scores),
        "recall_at_80_precision": recall_at_precision(y_val, scores),
        "seconds": time.time() - start,
    })

print(f"Fraud rate (random guessing): {y_val.mean():.4f}")
print(pd.DataFrame(results).round(4).to_string(index=False))