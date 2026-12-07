"""Part D task 1 demonstrations for llm_client.call_llm. Run: python part_d1_client_demo.py"""
import mock_llm
from llm_client import call_llm, LLMError, STATS, reset_stats

H = {"Authorization": "Bearer x", "Content-Type": "application/json"}
P = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}

mock_llm.reset(); print("(a) no Authorization header ->", mock_llm.post(mock_llm.URL, headers={}, json=P).status_code)
mock_llm.reset(); print("(a) wrong URL ->", mock_llm.post("https://example.com/x", headers=H, json=P).status_code)
for label, kw in [("no key", {"api_key": ""}), ("wrong url", {"url": "https://example.com/x"})]:
    mock_llm.reset()
    try: call_llm([{"role": "user", "content": "hi"}], **kw)
    except LLMError as e: print("    call_llm", label, "->", str(e)[:40])

mock_llm.reset(); reset_stats()
r = mock_llm.post(mock_llm.URL, headers=H, json={**P, "max_tokens": 3})
print("(b) finish_reason with max_tokens=3 ->", r.json()["choices"][0]["finish_reason"], "| text:", r.json()["choices"][0]["message"]["content"])
mock_llm.reset(); call_llm(P["messages"], max_tokens=3); print("    call_llm length_truncations:", STATS["length_truncations"])

mock_llm.reset()
print("(c) alone ->", call_llm([{"role": "user", "content": "What is my name?"}]))
msgs = [{"role": "user", "content": "My name is Asha."}, {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}]
print("(c) with earlier turn ->", call_llm(msgs))

mock_llm.reset(); reset_stats()
for _ in range(30): call_llm([{"role": "user", "content": "hello"}])
print("(d) 30 calls: rate limits recovered", STATS["rate_limited_recovered"], "| total posts", mock_llm._state["calls"])
