# split , scaling and seqyences

import pandas as pd 
import time 
from sqlalchemy import create_engine, text
from pathlib import Path
import os

NUMERIC = [
    "log_amt", "hour", "day_of_week", "age", "secs_since_last",
    "txn_count_1h", "txn_count_24h", "spend_24h", "amt_vs_30d_avg",
]
features = NUMERIC + ["category"]

CACHE = Path(__file__).resolve().parent.parent / "data" / "model_input.pkl"

def read_database():
    engine = create_engine(os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:dev@localhost:5432/fraud",
    ))
    query = text(f"""
        SELECT customer_id, ts, source_file, is_fraud, category,
               {", ".join(NUMERIC)}
        FROM features.model_input
        ORDER BY customer_id, ts, trans_num
    """)

    # Read in pieces and shrink each one, so memory use stays low.
    small = {col: "float32" for col in NUMERIC} | {"customer_id": "int32"}
    with engine.connect().execution_options(stream_results=True) as conn:
        df = pd.concat(
            (chunk.astype(small) for chunk in
             pd.read_sql(query, conn, chunksize=50_000)),
            ignore_index=True,
        )

    df["split"] = "train"
    df.loc[(df["source_file"] == "train") & (df["ts"] >= "2020-04-01"), "split"] = "val"
    df.loc[df["source_file"] == "test", "split"] = "test"
    for col in ["category", "split"]:
        df[col] = df[col].astype("category")
    return df.drop(columns="source_file")


def load_data(refresh=False):
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    df = read_database()
    CACHE.parent.mkdir(exist_ok=True)
    df.to_pickle(CACHE)
    return df


if __name__ == "__main__":
    df = load_data(refresh=True)
    by_split = df.groupby("split", observed=True)
    print(by_split["is_fraud"].agg(["count", "mean"]))
    print(by_split["ts"].agg(["min", "max"]))