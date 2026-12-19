"""Fraud detection dashboard.  Run:  streamlit run app.py

Reads the ml.dashboard view from PostgreSQL, or data/dashboard.pkl when the
database is off. Create both with:  python3 src/score.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fraud detection", layout="wide")

EXPORT = Path(__file__).resolve().parent / "data" / "dashboard.pkl"
API_URL = os.getenv("API_URL", "http://localhost:8000")
# Colours chosen to read well on the black background in .streamlit/config.toml
BLUE, ORANGE, AQUA, GREY = "#338ced", "#e76624", "#00a888", "#6b6b6b"
BACKGROUND, FONT = "#000000", "Times New Roman, Times, serif"
MODEL_COLORS = {"LightGBM": BLUE, "LSTM": ORANGE, "Ensemble": AQUA}
OUTCOME_COLORS = {"Fraud caught": BLUE, "Fraud missed": ORANGE,
                  "False alarm": AQUA, "Normal": GREY}


# ---------- data ----------

@st.cache_data(show_spinner="Loading scores...")
def load():
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(
            os.getenv("DATABASE_URL",
                      "postgresql+psycopg://postgres:dev@localhost:5432/fraud"),
            connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            df = pd.read_sql(text("SELECT * FROM ml.dashboard"), conn)
            threshold = conn.execute(text("""
                SELECT threshold FROM ml.model_runs
                WHERE run_id = (SELECT MAX(run_id) FROM ml.predictions)""")).scalar_one()
            comparison = pd.read_sql(text("""
                SELECT DISTINCT ON (model) model, threshold, params, metrics
                FROM ml.model_runs WHERE metrics IS NOT NULL
                ORDER BY model, run_id DESC"""), conn)
        source = "PostgreSQL"
        if df.empty:
            raise ValueError("ml.dashboard is empty")
    except Exception:
        if not EXPORT.exists():
            raise FileNotFoundError("No scores yet. Run: python3 src/score.py")
        saved = pd.read_pickle(EXPORT)
        df, threshold, source = saved["data"], saved["threshold"], "saved file"
        comparison = saved.get("comparison", pd.DataFrame())

    df["amt"] = df["amt"].astype(float)
    df["ts"] = pd.to_datetime(df["ts"])
    df["is_fraud"] = df["is_fraud"].astype(bool)
    df = df.sort_values("ts", ignore_index=True)
    return df, float(threshold), source, comparison


def outcome(df, threshold):
    alert = df["score"].to_numpy() >= threshold
    fraud = df["is_fraud"].to_numpy()
    return np.select([alert & fraud, ~alert & fraud, alert & ~fraud],
                     ["Fraud caught", "Fraud missed", "False alarm"], "Normal")


def stat(col, label, value, note=None):
    col.metric(label, value)
    if note:
        col.caption(note)


def money(x):
    return f"${x:,.0f}"


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08, x=0, title=None),
                      plot_bgcolor="rgba(0,0,0,0)", hovermode="closest",
                      font_family=FONT, hoverlabel_font_family=FONT)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
    return fig


try:
    df, model_threshold, source, comparison = load()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.sidebar.title("Fraud detection")
page = st.sidebar.radio("Page", ["Overview", "Model comparison",
                                 "Fraud patterns", "Alerts"])
st.sidebar.caption(
    f"Ensemble (LightGBM + LSTM) scores for {len(df):,} test purchases, "
    f"{df['ts'].min():%d %b %Y} to {df['ts'].max():%d %b %Y}. "
    f"Simulated Sparkov data. Read from {source}.")


# ---------- overview ----------

def overview():
    st.header("How many frauds does the model catch?")
    left, right = st.columns([2, 1])
    threshold = left.slider(
        "Alert when the fraud score is at least", 0.01, 0.99,
        round(model_threshold, 2), 0.01,
        help=f"The model's chosen threshold is {model_threshold:.3f}, "
             "picked on validation data for 80% precision.")
    review_cost = right.number_input(
        "Cost to review one alert ($, your assumption)", 0.0, 100.0, 5.0, 1.0)

    status = outcome(df, threshold)
    counts = pd.Series(status).value_counts()
    caught, missed = counts.get("Fraud caught", 0), counts.get("Fraud missed", 0)
    false_alarms = counts.get("False alarm", 0)
    alerts, frauds = caught + false_alarms, caught + missed
    fraud_value = df.loc[df["is_fraud"], "amt"].sum()
    caught_value = df.loc[status == "Fraud caught", "amt"].sum()

    cols = st.columns(5)
    stat(cols[0], "Frauds caught", f"{caught:,}",
         f"{caught / frauds:.1%} of {frauds:,} frauds (recall)")
    stat(cols[1], "Frauds missed", f"{missed:,}")
    stat(cols[2], "False alarms", f"{false_alarms:,}",
         f"{caught / max(alerts, 1):.1%} of alerts are fraud (precision)")
    stat(cols[3], "Fraud value caught", money(caught_value),
         f"{caught_value / fraud_value:.1%} of {money(fraud_value)}")
    stat(cols[4], "Net saving", money(caught_value - alerts * review_cost),
         f"fraud caught minus {alerts:,} reviews")

    # Precision and recall for every threshold, from sorted scores.
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    order = np.argsort(-df["score"].to_numpy())
    sorted_scores = df["score"].to_numpy()[order]
    cum_fraud = np.cumsum(df["is_fraud"].to_numpy()[order])
    n_alerts = np.searchsorted(-sorted_scores, -grid, side="right")
    hits = np.where(n_alerts > 0, cum_fraud[np.maximum(n_alerts - 1, 0)], 0)
    curve = pd.DataFrame({
        "threshold": grid,
        "Recall": hits / frauds,
        "Precision": np.where(n_alerts > 0, hits / np.maximum(n_alerts, 1), np.nan),
    }).melt("threshold", var_name="measure", value_name="value")

    a, b = st.columns(2)
    a.subheader("Raising the threshold trades caught fraud for fewer alarms")
    fig = px.line(curve, x="threshold", y="value", color="measure",
                  color_discrete_map={"Recall": BLUE, "Precision": ORANGE},
                  labels={"threshold": "Alert threshold", "value": ""})
    fig.update_traces(line_width=2)
    fig.add_vline(x=threshold, line_dash="dot", line_color=GREY)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    a.plotly_chart(style(fig), width="stretch")

    b.subheader("Alerts per week")
    weekly = (pd.DataFrame({"week": df["ts"].dt.to_period("W").dt.start_time,
                            "outcome": status})
              .query("outcome != 'Normal'")
              .value_counts().rename("count").reset_index())
    fig = px.bar(weekly, x="week", y="count", color="outcome",
                 color_discrete_map=OUTCOME_COLORS,
                 category_orders={"outcome": list(OUTCOME_COLORS)},
                 labels={"week": "", "count": "Purchases"})
    fig.update_traces(marker_line_width=1, marker_line_color=BACKGROUND)
    b.plotly_chart(style(fig), width="stretch")


# ---------- model comparison ----------

def model_comparison():
    st.header("Which model catches the most fraud?")
    if comparison.empty:
        st.info("No comparison saved yet. Run: python3 src/score.py")
        return
    runs = {row["model"]: row for _, row in comparison.iterrows()}
    names = [name for name in MODEL_COLORS if name in runs]
    metrics = {name: runs[name]["metrics"] for name in names}
    weight = runs.get("Ensemble", {}).get("params", {}).get("lightgbm_weight")

    note = (f"Each model was tested once on {len(df):,} unseen purchases, with "
            "its alert threshold chosen on validation data for 80% precision.")
    if weight is not None:
        note += (f" The ensemble mixes {weight:.0%} LightGBM and {1 - weight:.0%} "
                 "LSTM, a weight also chosen on validation. It was tested after "
                 "the main comparison, as an extra experiment.")
    st.caption(note)

    rows = {
        "Test PR-AUC": lambda m: f"{m['test_pr_auc']:.3f}",
        "Validation PR-AUC": lambda m: f"{m['val_pr_auc']:.3f}",
        "Recall (fraud caught)": lambda m: f"{m['recall']:.1%}",
        "Precision (alerts that are fraud)": lambda m: f"{m['precision']:.1%}",
        "Frauds missed": lambda m: f"{m['missed_fraud']:,.0f}",
        "False alarms": lambda m: f"{m['false_alarms']:,.0f}",
        "Fraud value caught": lambda m: f"{m['fraud_value_caught']:.1%}",
    }
    st.dataframe(pd.DataFrame({name: [f(metrics[name]) for f in rows.values()]
                               for name in names}, index=list(rows)),
                 width="stretch")

    a, b = st.columns(2)
    best = max(names, key=lambda n: metrics[n]["test_pr_auc"])
    a.subheader(f"{best} has the highest test PR-AUC "
                f"({metrics[best]['test_pr_auc']:.3f})")
    curves = pd.concat([
        pd.DataFrame(metrics[name]["curve"]).assign(model=name) for name in names])
    fig = px.line(curves, x="recall", y="precision", color="model",
                  color_discrete_map=MODEL_COLORS,
                  labels={"recall": "Recall (share of fraud caught)",
                          "precision": "Precision", "model": ""})
    fig.update_traces(line_width=2)
    for name in names:
        fig.add_trace(go.Scatter(
            x=[metrics[name]["recall"]], y=[metrics[name]["precision"]],
            mode="markers", showlegend=False, name=f"{name} threshold",
            marker=dict(size=10, color=MODEL_COLORS[name],
                        line=dict(width=2, color=BACKGROUND))))
    fig.update_xaxes(tickformat=".0%", range=[0.5, 1.01])
    fig.update_yaxes(tickformat=".0%", range=[0.5, 1.01])
    a.plotly_chart(style(fig), width="stretch")
    a.caption("Test data. Axes start at 50%. Dots mark each model's threshold.")

    fewest = min(names, key=lambda n: metrics[n]["missed_fraud"])
    b.subheader(f"{fewest} misses the fewest frauds "
                f"({metrics[fewest]['missed_fraud']:,.0f})")
    mistakes = pd.DataFrame([
        {"model": name, "mistake": label, "count": metrics[name][key]}
        for name in names
        for label, key in [("Frauds missed", "missed_fraud"),
                           ("False alarms", "false_alarms")]])
    fig = px.bar(mistakes, x="mistake", y="count", color="model", barmode="group",
                 color_discrete_map=MODEL_COLORS, text_auto=",.0f",
                 labels={"mistake": "", "count": "Purchases", "model": ""})
    fig.update_traces(marker_line_width=2, marker_line_color=BACKGROUND,
                      textposition="outside")
    b.plotly_chart(style(fig), width="stretch")


# ---------- fraud patterns ----------

def patterns():
    st.header("How does fraud happen?")
    st.caption("Confirmed fraud in the test period. The data is simulated, so "
               "these patterns describe the simulator, not real criminals.")
    fraud = df[df["is_fraud"]]
    a, b = st.columns(2)

    by_hour = df.groupby("hour")["is_fraud"].mean().mul(100).reset_index()
    peak = by_hour.loc[by_hour["is_fraud"].idxmax()]
    a.subheader(f"Fraud is most likely at {int(peak['hour']):02d}:00 "
                f"({peak['is_fraud']:.1f}% of purchases)")
    fig = px.bar(by_hour, x="hour", y="is_fraud", color_discrete_sequence=[BLUE],
                 labels={"hour": "Hour of day", "is_fraud": "Fraud rate (%)"})
    a.plotly_chart(style(fig), width="stretch")

    by_category = (df.groupby("category")
                   .agg(rate=("is_fraud", "mean"),
                        lost=("amt", lambda s: s[df.loc[s.index, "is_fraud"]].sum()))
                   .sort_values("lost").reset_index())
    top = by_category.iloc[-1]
    b.subheader(f"Most money is lost in {top['category']} ({money(top['lost'])})")
    fig = px.bar(by_category, x="lost", y="category", orientation="h",
                 color_discrete_sequence=[BLUE],
                 custom_data=by_category[["rate"]].mul(100),
                 labels={"lost": "Fraud value ($)", "category": ""})
    fig.update_traces(hovertemplate="%{y}<br>Lost: $%{x:,.0f}"
                                    "<br>Fraud rate: %{customdata[0]:.2f}%")
    b.plotly_chart(style(fig, 380), width="stretch")

    c, d = st.columns(2)
    c.subheader(f"Typical fraud is {money(fraud['amt'].median())}, "
                f"against {money(df.loc[~df['is_fraud'], 'amt'].median())} normally")
    amounts = df.assign(kind=np.where(df["is_fraud"], "Fraud", "Normal"))
    fig = px.histogram(amounts, x=np.log10(amounts["amt"]), color="kind",
                       histnorm="percent", barmode="overlay", nbins=60,
                       color_discrete_map={"Fraud": BLUE, "Normal": GREY},
                       labels={"x": "Amount ($, log scale)", "kind": ""})
    ticks = [1, 10, 100, 1000, 10000]
    fig.update_xaxes(tickvals=np.log10(ticks), ticktext=[f"${t:,}" for t in ticks])
    fig.update_yaxes(title="Share of purchases (%)")
    c.plotly_chart(style(fig), width="stretch")

    cards = fraud["customer_id"].value_counts().head(20).index
    card = d.selectbox("What an attack looks like: pick a card", cards)
    card_history(d, card, fraud[fraud["customer_id"] == card]["ts"].min(), days=10)


def card_history(where, card, centre, days=7, highlight=None):
    rows = df[(df["customer_id"] == card)
              & df["ts"].between(centre - pd.Timedelta(days=days),
                                 centre + pd.Timedelta(days=days))]
    rows = rows.assign(outcome=outcome(rows, model_threshold))
    fig = px.scatter(rows, x="ts", y="amt", color="outcome",
                     color_discrete_map=OUTCOME_COLORS,
                     category_orders={"outcome": list(OUTCOME_COLORS)},
                     hover_data={"category": True, "score": ":.3f"},
                     labels={"ts": "", "amt": "Amount ($)"})
    fig.update_traces(marker=dict(size=9, line=dict(width=2, color=BACKGROUND)))
    if highlight is not None:
        fig.add_trace(go.Scatter(
            x=[highlight["ts"]], y=[highlight["amt"]], mode="markers",
            name="Selected", hoverinfo="skip",
            marker=dict(size=18, color="rgba(0,0,0,0)",
                        line=dict(width=2, color="#efefef"))))
    where.plotly_chart(style(fig), width="stretch")


# ---------- alerts ----------

def api(method, path, timeout=10, **kwargs):
    """Call the FastAPI service. Returns (result, error message)."""
    import requests
    try:
        response = requests.request(method, f"{API_URL}{path}",
                                    timeout=timeout, **kwargs)
    except requests.RequestException:
        return None, (f"The API isn't reachable at {API_URL}. "
                      "Start it with: uvicorn api.main:app")
    if response.ok:
        return response.json(), None
    try:
        return None, response.json().get("detail", response.text)
    except ValueError:
        return None, response.text


def show_note(note):
    st.markdown(f"**Recommendation: {note['recommendation']}** "
                f"({note['confidence']} confidence)")
    st.write(note["summary"])
    a, b = st.columns(2)
    a.markdown("**Points towards fraud**")
    a.markdown("\n".join(f"- {item}" for item in note["evidence"]) or "None")
    b.markdown("**Points towards a genuine purchase**")
    b.markdown("\n".join(f"- {item}" for item in note["counter_evidence"])
               or "None")
    if note["unverified_numbers"]:
        st.warning("These numbers in the note don't match the facts it was "
                   f"given, so check them: {', '.join(note['unverified_numbers'])}")
    st.caption(f"Written by {note['model']} on {note['created_at'][:16].replace('T', ' ')} UTC. "
               "The agent only recommends; the decision is the analyst's.")


def investigate(trans_num):
    st.subheader("Investigate this alert")
    explanation, error = api("GET", f"/alerts/{trans_num}/explain")
    if error:
        st.info(error)
        return

    cols = st.columns(3)
    flags = set()
    for col, label, name in [(cols[0], "Ensemble score", "ensemble"),
                             (cols[1], "LightGBM score", "lightgbm"),
                             (cols[2], "LSTM score", "lstm")]:
        value = explanation[f"{name}_score"]
        threshold = explanation["threshold" if name == "ensemble"
                                else f"{name}_threshold"]
        if value is None:
            continue
        if threshold is None:
            stat(col, label, f"{value:.3f}")
            continue
        above = value >= threshold
        if name != "ensemble":
            flags.add(above)
        stat(col, label, f"{value:.3f}",
             f"{'above' if above else 'below'} its alert threshold of {threshold:.3f}")
    if len(flags) > 1:
        st.warning("The two models disagree about this purchase, so treat the "
                   "LightGBM reasons below with care: they don't explain the "
                   "LSTM's part.")

    st.markdown("**Why LightGBM scored it this way**")
    st.dataframe(pd.DataFrame({
        "Feature": [r["label"] for r in explanation["reasons"]],
        "Value": [r["value"] for r in explanation["reasons"]],
        "Effect": ["Towards fraud" if r["contribution"] > 0 else "Away from fraud"
                   for r in explanation["reasons"]],
        "Strength (log-odds)": [abs(r["contribution"]) for r in explanation["reasons"]],
    }), hide_index=True, width="stretch",
        column_config={"Strength (log-odds)": st.column_config.NumberColumn(format="%.2f")})

    note, _ = api("GET", f"/alerts/{trans_num}/case-note")
    label = "Rewrite case note" if note else "Write case note with Claude"
    if st.button(label, help="Uses Claude API credits"):
        with st.spinner("Checking the card's history and writing the note..."):
            note, error = api("POST", f"/alerts/{trans_num}/case-note",
                              params={"refresh": "true"}, timeout=90)
        if error:
            st.error(error)
    if not note:
        return
    show_note(note)

    choices = {"Confirmed fraud": "confirmed_fraud", "Legitimate": "legitimate",
               "Needs more information": "needs_more_information"}
    saved = {v: k for k, v in choices.items()}.get(note["analyst_decision"])
    a, b = st.columns([3, 1])
    decision = a.radio("Analyst decision", list(choices), horizontal=True,
                       index=list(choices).index(saved) if saved else None)
    if b.button("Save decision", disabled=decision is None):
        _, error = api("POST", f"/alerts/{trans_num}/decision",
                       json={"decision": choices[decision]})
        if error:
            st.error(error)
        else:
            st.success(f"Saved: {decision}")

def alerts():
    st.header("Alerts to review")
    st.caption("Flagged at the model's threshold, riskiest first "
               "(fraud score × amount). Select a row to see the card's history.")
    flagged = (df[df["score"] >= model_threshold]
               .assign(priority=lambda d: d["score"] * d["amt"])
               .sort_values("priority", ascending=False).head(300)
               .reset_index(drop=True))
    table = pd.DataFrame({
        "Time": flagged["ts"], "Card": flagged["customer_id"],
        "Category": flagged["category"], "Amount": flagged["amt"],
        "Fraud score": flagged["score"],
        "× usual amount": flagged["amt_vs_30d_avg"],
        "Purchases in 24h": flagged["txn_count_24h"],
        "Confirmed fraud": flagged["is_fraud"],
    })
    event = st.dataframe(
        table, hide_index=True, height=320, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "Amount": st.column_config.NumberColumn(format="$%.2f"),
            "Fraud score": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                           format="%.3f"),
            "× usual amount": st.column_config.NumberColumn(format="%.1f"),
        })
    selected = event.selection.rows
    chosen = flagged.iloc[selected[0] if selected else 0]
    st.subheader(f"Card {chosen['customer_id']}: a week either side of the "
                 f"{money(chosen['amt'])} {chosen['category']} purchase")
    card_history(st, chosen["customer_id"], chosen["ts"], highlight=chosen)
    investigate(chosen["trans_num"])


{"Overview": overview, "Model comparison": model_comparison,
 "Fraud patterns": patterns,
 "Alerts": alerts}[page]()
