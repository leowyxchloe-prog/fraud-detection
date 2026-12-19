"""Fraud detection API.

Run locally:  uvicorn api.main:app --reload
Then open http://localhost:8000/docs to try each endpoint.
"""
import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import text

from . import core
from .agent import investigate

CASE_NOTES_TABLE = """
CREATE TABLE IF NOT EXISTS ml.case_notes (
  trans_num          TEXT PRIMARY KEY,
  note               JSONB NOT NULL,
  facts              JSONB NOT NULL,
  unverified_numbers JSONB NOT NULL,
  model              TEXT NOT NULL,
  created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  analyst_decision   TEXT,
  decided_at         TIMESTAMPTZ
)"""


@asynccontextmanager
async def lifespan(app):
    core.load_model()
    try:
        with core.engine.begin() as conn:
            conn.execute(text(CASE_NOTES_TABLE))
    except Exception:
        pass        # /health reports a database problem
    yield


app = FastAPI(title="Fraud detection API", lifespan=lifespan)


class Health(BaseModel):
    database: str
    model_loaded: bool


class Alert(BaseModel):
    trans_num: str
    customer_id: int
    ts: datetime
    amt: float
    category: str
    score: float
    is_fraud: bool


class Reason(BaseModel):
    feature: str
    label: str
    value: str
    contribution: float


class Explanation(BaseModel):
    trans_num: str
    ensemble_score: float | None
    lightgbm_score: float
    lstm_score: float | None
    threshold: float | None
    lightgbm_threshold: float | None
    lstm_threshold: float | None
    base_value: float
    reasons: list[Reason]
    note: str


class CaseNoteResponse(BaseModel):
    trans_num: str
    summary: str
    evidence: list[str]
    counter_evidence: list[str]
    recommendation: str
    confidence: str
    unverified_numbers: list[str]
    facts: dict
    model: str
    created_at: datetime
    analyst_decision: str | None
    cached: bool


class Decision(BaseModel):
    decision: Literal["confirmed_fraud", "legitimate", "needs_more_information"]


@app.get("/health", response_model=Health)
def health():
    try:
        with core.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        database = "ok"
    except Exception as error:
        database = f"error: {type(error).__name__}"
    return {"database": database, "model_loaded": "model" in core.state}


@app.get("/alerts", response_model=list[Alert])
def alerts(limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Flagged test purchases, riskiest first (ensemble score × amount)."""
    query = text("""
        SELECT trans_num, customer_id, ts, amt::float AS amt, category,
               score, is_fraud
        FROM ml.dashboard
        WHERE flagged
        ORDER BY score * amt DESC
        LIMIT :limit OFFSET :offset""")
    with core.engine.connect() as conn:
        rows = conn.execute(query, {"limit": limit, "offset": offset}).mappings()
        return [dict(row) for row in rows]


@app.get("/alerts/{trans_num}/explain", response_model=Explanation)
def explain(trans_num: str, top: int = Query(5, ge=1, le=10)):
    """Each model's score, and why LightGBM scored it as it did (SHAP)."""
    try:
        return core.explain(trans_num, top)
    except core.NotFound as error:
        raise HTTPException(404, str(error))
    except RuntimeError as error:
        raise HTTPException(503, str(error))


def saved_note(trans_num):
    with core.engine.connect() as conn:
        return conn.execute(text(
            "SELECT * FROM ml.case_notes WHERE trans_num = :t"),
            {"t": trans_num}).mappings().first()


def to_response(row, cached):
    return {"trans_num": row["trans_num"], **row["note"],
            "unverified_numbers": row["unverified_numbers"],
            "facts": row["facts"], "model": row["model"],
            "created_at": row["created_at"],
            "analyst_decision": row["analyst_decision"], "cached": cached}


@app.get("/alerts/{trans_num}/case-note", response_model=CaseNoteResponse)
def get_case_note(trans_num: str):
    """The saved case note, if one has been written. Uses no API credits."""
    row = saved_note(trans_num)
    if row is None:
        raise HTTPException(404, "No case note yet.")
    return to_response(row, cached=True)


@app.post("/alerts/{trans_num}/case-note", response_model=CaseNoteResponse)
def case_note(trans_num: str, refresh: bool = False):
    """Investigate an alert and write a case note with Claude.

    Notes are saved, so asking again returns the saved note unless
    refresh=true. Each new note uses Claude API credits.
    """
    if not refresh and (row := saved_note(trans_num)):
        return to_response(row, cached=True)
    try:
        result = investigate(trans_num)
    except core.NotFound as error:
        raise HTTPException(404, str(error))
    except RuntimeError as error:
        raise HTTPException(503, str(error))
    except Exception as error:
        # Most often the Claude call: wrong model name, key or credits.
        raise HTTPException(502, f"Writing the note failed. "
                                 f"{type(error).__name__}: {error}")

    from .agent import CLAUDE_MODEL
    with core.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO ml.case_notes (trans_num, note, facts, unverified_numbers, model)
            VALUES (:t, CAST(:note AS jsonb), CAST(:facts AS jsonb),
                    CAST(:unverified AS jsonb), :model)
            ON CONFLICT (trans_num) DO UPDATE SET
              note = EXCLUDED.note, facts = EXCLUDED.facts,
              unverified_numbers = EXCLUDED.unverified_numbers,
              model = EXCLUDED.model, created_at = now(),
              analyst_decision = NULL, decided_at = NULL"""),
            {"t": trans_num, "note": json.dumps(result["note"]),
             "facts": json.dumps(result["facts"], default=str),
             "unverified": json.dumps(result["unverified_numbers"]),
             "model": CLAUDE_MODEL})
    return to_response(saved_note(trans_num), cached=False)


@app.post("/alerts/{trans_num}/decision", response_model=CaseNoteResponse)
def decision(trans_num: str, body: Decision):
    """Record the analyst's decision. The agent only recommends."""
    with core.engine.begin() as conn:
        updated = conn.execute(text("""
            UPDATE ml.case_notes SET analyst_decision = :d, decided_at = now()
            WHERE trans_num = :t"""), {"d": body.decision, "t": trans_num}).rowcount
    if not updated:
        raise HTTPException(404, "Write a case note before recording a decision.")
    return to_response(saved_note(trans_num), cached=True)
