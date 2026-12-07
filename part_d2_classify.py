"""Part D task 2: few-shot ticket classification. Run: python part_d2_classify.py"""
import pandas as pd
import mock_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm, STATS, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def run_llm(prompt_value):
    """Turn a LangChain prompt value into API messages (system/human/ai -> system/user/assistant) and call the model."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(msgs)


WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support triage assistant for a satellite TV subscription company. "
          "Your task is to classify each customer ticket into exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")
shots = pd.read_csv("data/raw/few_shot_examples.csv")
FEW = STRONG + "\n\n" + "\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots.text, shots.label))


def make_chain(system_text):
    """Build prompt | run_llm | StrOutputParser for one system prompt (the human message is the ticket text)."""
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")), ("human", "{ticket}")])
    return prompt | run_llm | StrOutputParser()


tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets.text.str.strip() != "..."].reset_index(drop=True)
print("readable tickets:", len(tickets))
result = tickets[["ticket_id", "true_category"]].copy()
for name, sysmsg, col in [("weak", WEAK, "weak"), ("zero-shot", STRONG, "zero_shot"), ("few-shot", FEW, "few_shot")]:
    mock_llm.reset(); reset_stats()
    chain = make_chain(sysmsg)
    out = [chain.invoke({"ticket": t}).strip() for t in tickets.text]
    result[col] = out
    valid = sum(o in LABELS for o in out); correct = sum(o == t for o, t in zip(out, tickets.true_category))
    print(f"{name}: valid {valid}/146 | correct {correct} ({correct/146*100:.2f}%) | rate limits recovered {STATS['rate_limited_recovered']}")
result[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv("outputs/ticket_classification.csv", index=False)
wrong = result[result.few_shot != result.true_category].merge(tickets[["ticket_id", "text"]], on="ticket_id")
print("\nfew-shot errors:", len(wrong))
for _, r in wrong.iterrows():
    print(f"{r.ticket_id} true={r.true_category} predicted={r.few_shot} | {r.text}")
