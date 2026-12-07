"""Part D task 5: Retention Copilot. Run: python copilot.py  (needs outputs/ from Parts B and C, plus chromadb for retrieval)"""
import json
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import rag
from features import FEATURES, NUM, build_features
from llm_client import call_llm

DB = "data/tataplay.db"
POLICY_FILES = set(rag.load_policies())
MODEL = joblib.load("outputs/churn_model.joblib")
PRIORITY = pd.read_csv("outputs/retention_priority.csv")
SEGMENTS = pd.read_csv("outputs/segments.csv").set_index("subscriber_id").segment_name
SYSTEM = ("RETENTION BRIEF. You write a retention brief for one subscriber. Reply with one JSON object only, with the keys "
          "subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context provided.")


class RetentionBrief(BaseModel):
    """Validated retention brief for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def sql_facts(con, sid):
    """Read tenure_months and the number of failed recharges (2025-10-01 to 2026-03-31) from SQLite with SQL."""
    q = """SELECT s.tenure_months,
                  (SELECT COUNT(*) FROM recharges r WHERE r.subscriber_id = s.subscriber_id AND r.status = 'failed'
                   AND r.recharge_date BETWEEN '2025-10-01' AND '2026-03-31') AS n_failed
           FROM subscribers s WHERE s.subscriber_id = ?"""
    tenure, n_failed = con.execute(q, (sid,)).fetchone()
    return int(tenure), int(n_failed)


def feature_row(con, sid):
    """Full feature row for re-scoring, built with features.build_features from the database (None -> NaN)."""
    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=[sid]).replace({None: np.nan})
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=[sid])
    X = build_features(sub, rech)[FEATURES].copy()
    X[NUM] = X[NUM].astype(float)
    return X


def expected_action(band, n_failed, tenure):
    """The rule stated in the retention policy: which offer this subscriber should get."""
    if band != "High":
        return "No retention offer applies"
    if n_failed >= 3:
        return "auto-renew setup call"
    return "loyalty discount of 15 percent" if tenure >= 12 else "free add-on pack for 2 months"


def check(brief, sid, band):
    """Consistency checks: same subscriber_id and risk_band as sent, and a real policy file as source."""
    if brief.subscriber_id != sid:
        raise ValueError(f"subscriber_id {brief.subscriber_id} does not match {sid}")
    if brief.risk_band != band:
        raise ValueError(f"risk_band {brief.risk_band} does not match {band}")
    if brief.policy_source not in POLICY_FILES:
        raise ValueError(f"policy_source {brief.policy_source} is not a policy file")


def build_brief(subscriber_id, max_retries=2):
    """Build and validate the retention brief for one subscriber; returns a dict with the facts, the brief and the status."""
    con = sqlite3.connect(DB)
    tenure, n_failed = sql_facts(con, subscriber_id)
    X = feature_row(con, subscriber_id)
    assert int(X.n_failed_6m.iloc[0]) == n_failed, "SQL and features.py disagree on failed recharges"
    prob_file = float(PRIORITY.set_index("subscriber_id").churn_probability[subscriber_id])
    prob_now = float(MODEL.predict_proba(X)[0, 1])
    assert abs(prob_file - prob_now) < 5e-5, f"{subscriber_id}: file {prob_file:.4f} vs rescored {prob_now:.4f}"
    con.close()
    band = risk_band(prob_file)
    segment = SEGMENTS[subscriber_id]
    chunks = rag.retrieve(f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges", 3)
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    raw, brief, status, error = call_llm(msgs), None, "invalid", None
    for attempt in range(max_retries + 1):
        try:
            brief = parser.parse(raw); check(brief, subscriber_id, band); status = "valid"; break
        except Exception as e:
            brief, error = None, str(e)
            if attempt == max_retries:
                break
            msgs = msgs + [{"role": "assistant", "content": raw}, {"role": "user", "content": "VALIDATION ERROR: " + error}]
            raw = call_llm(msgs)
    rule = expected_action(band, n_failed, tenure)
    return {"subscriber_id": subscriber_id,
            "facts": {"churn_probability": round(prob_file, 4), "risk_band": band, "tenure_months": tenure,
                      "failed_recharges_6m": n_failed, "segment": segment},
            "brief": brief.model_dump() if brief else None, "status": status, "error": error,
            "rule_expected": rule, "follows_rule": bool(brief and rule.lower() in brief.recommended_action.lower()
                                                        and brief.policy_source == "retention_offers_policy.txt")}


if __name__ == "__main__":
    results = [build_brief(s) for s in PRIORITY.subscriber_id]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    valid = [r for r in results if r["status"] == "valid"]
    print("valid briefs:", len(valid), "/", len(results), "| follow the rule:", sum(r["follows_rule"] for r in results))
    print("per risk_band:", dict(Counter(r["facts"]["risk_band"] for r in results)))
    print("per recommended_action:", dict(Counter(r["brief"]["recommended_action"] for r in valid)))
    print("\nsubscriber | prob | band | tenure | failed | action")
    for r in results:
        fa = r["facts"]
        print(f"{r['subscriber_id']} | {fa['churn_probability']} | {fa['risk_band']} | {fa['tenure_months']} | {fa['failed_recharges_6m']} | {r['brief']['recommended_action'] if r['brief'] else None}")
