"""Part D task 4: retrieval-augmented policy assistant. Run: python part_d4_rag.py  (needs chromadb; downloads the MiniLM model)"""
import re
import pandas as pd
import mock_llm
from llm_client import call_llm
import rag

FALLBACK = "I don't have enough information to answer that."
ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
ans_q, un_q = ev[ev.expected_file != ""], ev[ev.expected_file == ""]
norm = lambda s: " ".join(s.split()).lower()

# (a) chunking
pol = rag.load_policies()
counts = {f: len(rag.chunk_text(t)) for f, t in pol.items()}
print("(a) chunks per file:", counts, "| total", sum(counts.values()))

# (b) embed and store
col = rag.build_collection(400, 60, "policies_400")
print("(b) embedder:", rag.EMBEDDER, "| chunks stored:", col.count())


def evaluate(collection, label):
    """Retrieval metrics for the 12 answerable and 4 unanswerable questions; returns the per-question top-3 lists."""
    tops = {q: rag.retrieve(q, 3, collection) for q in ev.question}
    hit3 = sum(r.expected_file in [c["source"] for c in tops[r.question]] for r in ans_q.itertuples())
    hit1 = sum(r.expected_file == tops[r.question][0]["source"] for r in ans_q.itertuples())
    fact3 = sum(norm(r.expected_fact) in norm(" ".join(c["text"] for c in tops[r.question])) for r in ans_q.itertuples())
    a = [tops[q][0]["similarity"] for q in ans_q.question]; u = [tops[q][0]["similarity"] for q in un_q.question]
    print(f"[{label}] correct file in top 3: {hit3}/12 | top-1 file correct: {hit1}/12 | expected fact in top-3 chunks: {fact3}/12")
    print(f"[{label}] answerable top-1 similarity {min(a):.3f} to {max(a):.3f} (mean {sum(a)/len(a):.3f}) | unanswerable: {[round(x, 3) for x in u]}")
    return tops, min(a), max(u)


# (c) evaluation + keyword baseline
tops, lo_ans, hi_un = evaluate(col, "400/60")
files = sorted(pol)
fwords = {f: set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP for f, t in pol.items()}
kw_ok = 0
for r in ans_q.itertuples():
    qw = set(re.findall(r"[a-z]+", r.question.lower())) - mock_llm.STOP
    best = max(files, key=lambda f: (len(qw & fwords[f]), -files.index(f)))   # ties -> alphabetically first
    kw_ok += best == r.expected_file
print("(c) keyword baseline top-1 correct:", kw_ok, "/ 12")

# (d) calibrate and ground
THRESH = round((lo_ans + hi_un) / 2, 3)
print(f"(d) lowest answerable {lo_ans:.3f}, highest unanswerable {hi_un:.3f}, window {lo_ans - hi_un:.3f}, threshold {THRESH}")
GROUNDED = ("POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."


def answer(question, collection=None, threshold=None):
    """Grounded answer: reject below the similarity threshold without calling the model, else answer from the 3 chunks."""
    top = rag.retrieve(question, 3, collection)
    if threshold is not None and top[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": [], "similarity": top[0]["similarity"]}
    ctx = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in top)
    user = f"CONTEXT:\n{ctx}\nQUESTION:\n{question}"
    text = call_llm([{"role": "system", "content": GROUNDED}, {"role": "user", "content": user}])
    return {"answer": text, "sources": [c["source"] for c in top], "similarity": top[0]["similarity"]}


def run_all(collection, threshold, label):
    """Run all 16 questions grounded (with threshold) and ungrounded; print and return the result rows."""
    mock_llm.reset(); g = {q: answer(q, collection, threshold) for q in ev.question}
    mock_llm.reset(); u = {q: call_llm([{"role": "system", "content": UNGROUNDED}, {"role": "user", "content": q}]) for q in ev.question}
    ok = sum(norm(r.expected_fact) in norm(g[r.question]["answer"]) for r in ans_q.itertuples())
    fb = sum(g[q]["answer"] == FALLBACK for q in un_q.question)
    print(f"[{label}] grounded answers containing the expected fact: {ok}/12 | unanswerable given the fallback: {fb}/4 | distinct ungrounded answers: {len(set(u.values()))}")
    return g, u


g, u = run_all(col, THRESH, "400/60")
pd.DataFrame([{"question": r.question, "expected_file": r.expected_file, "top1_source": tops[r.question][0]["source"],
               "top1_similarity": round(tops[r.question][0]["similarity"], 4),
               "hit_at_3": r.expected_file in [c["source"] for c in tops[r.question]] if r.expected_file else "",
               "grounded_answer": g[r.question]["answer"], "ungrounded_answer": u[r.question]} for r in ev.itertuples()]
             ).to_csv("outputs/rag_eval.csv", index=False)
print("example grounded answers (note: a chunk boundary can leave stray line breaks):")
for r in list(ans_q.itertuples())[:3]:
    print(" -", r.question, "->", repr(g[r.question]["answer"]))

# (e) chunk size matters
col2 = rag.build_collection(200, 30, "policies_200")
print("(e) chunks with size=200, overlap=30:", col2.count())
tops2, lo2, hi2 = evaluate(col2, "200/30")
run_all(col2, round((lo2 + hi2) / 2, 3), "200/30, own threshold")
run_all(col2, None, "200/30, no threshold")
