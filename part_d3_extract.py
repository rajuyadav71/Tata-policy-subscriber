"""Part D task 3: validated structured extraction with retry and graceful failure. Run: python part_d3_extract.py"""
import json
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm, STATS, reset_stats

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def to_messages(prompt_value):
    """Convert a LangChain prompt value to API messages."""
    return [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]


def run_llm(prompt_value):
    """Call the model with the messages of a prompt value."""
    return call_llm(to_messages(prompt_value))


# ---- what Pydantic does with three hand-made inputs
print("== Pydantic demos")
ok = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
print("urgency '3' ->", repr(ok.urgency), type(ok.urgency).__name__)
for label, kw in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                  ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(**kw)
    except ValidationError as e:
        err = e.errors()[0]; print(label, "-> field", err["loc"][0], "| error type", err["type"])

parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract the ticket fields and reply with one JSON object only.\n{format_instructions}"),
    ("human", "{ticket}")]).partial(format_instructions=parser.get_format_instructions())
generate = prompt | run_llm          # prompt -> function; the parser is applied next (kept separate so the raw reply can be reused)


def first_failure_kind(raw, ticket_text):
    """Classify why a first reply failed: invalid JSON (chatty / unreadable) or a schema break (urgency / category)."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return "not JSON: unreadable ticket" if ticket_text.strip() in ("", "...") else "not JSON: chatty prose"
    if isinstance(obj, dict) and not 1 <= obj.get("urgency", 1) <= 5:
        return "valid JSON, urgency out of range"
    return "valid JSON, category outside list"


def process(ticket_text, max_retries=2):
    """Extract one ticket: parse, and on failure retry up to 2 times feeding the error back. Never raises."""
    raw = generate.invoke({"ticket": ticket_text})
    msgs = to_messages(prompt.invoke({"ticket": ticket_text}))
    kind = None
    for attempt in range(max_retries + 1):
        try:
            return "valid" if attempt == 0 else "valid_after_retry", attempt + 1, parser.parse(raw), kind
        except Exception as e:                      # OutputParserException in current releases
            if attempt == 0:
                kind = first_failure_kind(raw, ticket_text)
            if attempt == max_retries:
                break
            msgs = msgs + [{"role": "assistant", "content": raw},
                           {"role": "user", "content": "VALIDATION ERROR: " + str(e)}]
            raw = call_llm(msgs)
    return "manual_review", max_retries + 1, None, kind


tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset(); reset_stats()
rows, kinds = [], Counter()
for _, t in tickets.iterrows():
    status, attempts, rec, kind = process(t.text)
    if kind: kinds[kind] += 1
    rows.append({"ticket_id": t.ticket_id, "status": status, "attempts": attempts,
                 "record": json.loads(rec.model_dump_json()) if rec else None})
with open("outputs/ticket_extractions.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
status_counts = Counter(r["status"] for r in rows)
print("\n== outcomes", dict(status_counts))
print("first-attempt failures:", sum(kinds.values()), dict(kinds))
print("rate limits recovered:", STATS["rate_limited_recovered"], "| posts:", mock_llm._state["calls"])
recs = [r["record"] for r in rows if r["record"]]
print("valid records:", len(recs), "| wants_refund true:", sum(r["wants_refund"] for r in recs),
      "| null subscriber_id:", sum(r["subscriber_id"] is None for r in recs))
