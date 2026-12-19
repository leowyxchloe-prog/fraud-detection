"""Fraud case investigator: a LangGraph agent that writes a case note.

The database and the model do all the checking; Claude only writes. The
note's numbers are then checked against the facts it was given.

  load_case -> check_history -> (models disagree or little history?)
                                  yes -> extend_history -> write_note
                                  no  ----------------> write_note
            -> verify_numbers -> END
"""
import json
import os
import re
from typing import Literal, TypedDict

from pydantic import BaseModel, Field
from sqlalchemy import text

from .core import NotFound, engine, explain

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
SHORT_DAYS, LONG_DAYS = 30, 180

ACTIONS = ["Block card and contact cardholder",
           "Contact cardholder to verify",
           "Clear as likely legitimate"]


class CaseNote(BaseModel):
    summary: str = Field(description="Two or three sentences on what happened "
                                     "and how suspicious it looks.")
    evidence: list[str] = Field(description="Facts that point towards fraud.")
    counter_evidence: list[str] = Field(description="Facts that point "
                                                    "towards a genuine purchase.")
    recommendation: Literal[tuple(ACTIONS)]
    confidence: Literal["low", "medium", "high"]


class CaseState(TypedDict, total=False):
    trans_num: str
    customer_id: int
    ts: object
    facts: dict
    note: dict
    unverified_numbers: list[str]


PROMPT = """You are a fraud analyst writing a case note about one card purchase
that a fraud model flagged. Use ONLY the facts in the JSON below. Do not invent
numbers, merchants, locations or history. Round money to whole dollars or
cents as given, and copy other numbers exactly.

Points to cover:
- What makes this purchase unusual for this card, and what looks normal.
- The scores. The ensemble combines LightGBM and an LSTM, each with its own
  alert threshold, and the LightGBM reasons explain only LightGBM's part. If
  "models_disagree" is true, say which model drove the alert.
- A recommendation from the allowed list, and your confidence.

You do not know whether this purchase was really fraud, so do not claim to.

FACTS:
{facts}"""


def make_llm():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env.")
    from langchain_anthropic import ChatAnthropic
    llm = ChatAnthropic(model=CLAUDE_MODEL, max_tokens=1500)
    return (llm.with_structured_output(CaseNote, method="json_schema")
            .with_retry(stop_after_attempt=2))


# ---------- tools: fixed, parameterised SQL ----------

def purchase(trans_num):
    query = text("""
        SELECT t.customer_id, t.ts, t.amt::float AS amt, m.category,
               f.txn_count_1h, f.txn_count_24h, f.spend_24h, f.amt_vs_30d_avg,
               f.secs_since_last
        FROM core.transactions t
        JOIN core.merchants m USING (merchant_id)
        JOIN features.txn_features f USING (trans_num)
        WHERE t.trans_num = :trans_num""")
    with engine.connect() as conn:
        row = conn.execute(query, {"trans_num": trans_num}).mappings().first()
    if row is None:
        raise NotFound(f"No purchase with trans_num {trans_num}")
    return dict(row)


def card_history(customer_id, before, days, category):
    """Summary of the card's purchases in the `days` before this one.

    Past fraud labels are left out: in practice they arrive weeks later.
    """
    query = text("""
        SELECT COUNT(*)                                        AS purchases,
               ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.amt)::numeric, 2)
                                                               AS median_amount,
               MAX(t.amt)::float                               AS largest_amount,
               COUNT(*) FILTER (WHERE t.amt >= 1000)           AS purchases_over_1000,
               COUNT(*) FILTER (WHERE m.category = :category)  AS same_category,
               COUNT(DISTINCT m.category)                      AS categories_used,
               MAX(t.ts) FILTER (WHERE m.category = :category) AS last_same_category
        FROM core.transactions t
        JOIN core.merchants m USING (merchant_id)
        WHERE t.customer_id = :customer_id
          AND t.ts < :before
          AND t.ts >= :before - make_interval(days => :days)""")
    with engine.connect() as conn:
        row = dict(conn.execute(query, {
            "customer_id": customer_id, "before": before, "days": days,
            "category": category}).mappings().one())
    row["median_amount"] = (float(row["median_amount"])
                            if row["median_amount"] is not None else None)
    row["last_same_category"] = (str(row["last_same_category"])
                                 if row["last_same_category"] else None)
    return {"days": days, **row}


# ---------- graph nodes ----------

def load_case(state: CaseState):
    p = purchase(state["trans_num"])
    e = explain(state["trans_num"])
    threshold = e["threshold"] or 0.5
    flags = {name: e[f"{name}_score"] >= e[f"{name}_threshold"]
             for name in ("lightgbm", "lstm")
             if e[f"{name}_score"] is not None and e[f"{name}_threshold"] is not None}
    facts = {
        "purchase": {
            "time": str(p["ts"]), "amount": round(p["amt"], 2),
            "category": p["category"],
            "purchases_in_last_1h": p["txn_count_1h"],
            "purchases_in_last_24h": p["txn_count_24h"],
            "spend_in_last_24h": round(p["spend_24h"], 2),
            "times_card_30_day_average": (round(p["amt_vs_30d_avg"], 1)
                                          if p["amt_vs_30d_avg"] is not None else None),
            "hours_since_last_purchase": (round(p["secs_since_last"] / 3600, 1)
                                          if p["secs_since_last"] is not None else None),
        },
        "scores": {
            "ensemble": round(e["ensemble_score"], 3) if e["ensemble_score"] else None,
            "alert_threshold": round(threshold, 3),
            "lightgbm": round(e["lightgbm_score"], 3),
            "lightgbm_threshold": (round(e["lightgbm_threshold"], 3)
                                   if e["lightgbm_threshold"] is not None else None),
            "lstm": round(e["lstm_score"], 3) if e["lstm_score"] is not None else None,
            "lstm_threshold": (round(e["lstm_threshold"], 3)
                               if e["lstm_threshold"] is not None else None),
            "models_disagree": len(set(flags.values())) > 1,
        },
        "lightgbm_reasons": [{k: r[k] for k in ("label", "value", "contribution")}
                             for r in e["reasons"]],
    }
    return {"facts": facts, "customer_id": p["customer_id"], "ts": p["ts"]}


def check_history(state: CaseState, days=SHORT_DAYS):
    p = state["facts"]["purchase"]
    history = card_history(state["customer_id"], state["ts"], days, p["category"])
    if history["median_amount"]:
        history["amount_vs_median"] = round(p["amount"] / history["median_amount"], 1)
    return {"facts": {**state["facts"], "history": history}}


def needs_more_history(state: CaseState):
    facts = state["facts"]
    if facts["scores"]["models_disagree"] or facts["history"]["purchases"] < 10:
        return "extend_history"
    return "write_note"


def extend_history(state: CaseState):
    return check_history(state, days=LONG_DAYS)


def write_note(state: CaseState):
    llm = make_llm()
    note = llm.invoke(PROMPT.format(facts=json.dumps(state["facts"], indent=2)))
    return {"note": note.model_dump()}


NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers_in(value):
    return [float(m.replace(",", "")) for m in NUMBER.findall(str(value))
            if m.replace(",", "").replace(".", "").replace("-", "")]


def verify_numbers(state: CaseState):
    """List any number in the note that isn't in the facts."""
    known = numbers_in(json.dumps(state["facts"]))
    known += [k * 100 for k in known if abs(k) <= 1]       # 0.817 -> 81.7%
    text_parts = [state["note"]["summary"], *state["note"]["evidence"],
                  *state["note"]["counter_evidence"]]
    unverified = []
    for part in text_parts:
        for n in numbers_in(part):
            if not any(abs(n - k) <= max(0.51, abs(k) * 0.01) for k in known):
                unverified.append(f"{n:g}")
    return {"unverified_numbers": sorted(set(unverified))}


def build_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(CaseState)
    graph.add_node("load_case", load_case)
    graph.add_node("check_history", check_history)
    graph.add_node("extend_history", extend_history)
    graph.add_node("write_note", write_note)
    graph.add_node("verify_numbers", verify_numbers)
    graph.add_edge(START, "load_case")
    graph.add_edge("load_case", "check_history")
    graph.add_conditional_edges("check_history", needs_more_history,
                                ["extend_history", "write_note"])
    graph.add_edge("extend_history", "write_note")
    graph.add_edge("write_note", "verify_numbers")
    graph.add_edge("verify_numbers", END)
    return graph.compile()


def investigate(trans_num):
    result = build_graph().invoke({"trans_num": trans_num})
    return {"note": result["note"], "facts": result["facts"],
            "unverified_numbers": result["unverified_numbers"]}
