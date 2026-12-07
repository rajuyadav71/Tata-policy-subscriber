"""Reliable client for a chat-completion API. Uses the offline mock by default; set LLM_MODE=live for a real endpoint."""
import os
import time

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
STATS = {"rate_limited_recovered": 0, "length_truncations": 0}   # simple counters read by the demos


class LLMError(Exception):
    """Raised for non-retryable API errors (400, 401, 404), unknown statuses and exhausted retries."""


def reset_stats():
    """Zero the counters in STATS (rate limits recovered, replies cut off by max_tokens)."""
    STATS["rate_limited_recovered"] = 0
    STATS["length_truncations"] = 0


def _send(url, headers, payload):
    """Send one request: requests.post when LLM_MODE=live, otherwise mock_llm.post."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Call the chat API and return the reply text (only on HTTP 200).

    Retries on 429 only (up to 3 retries, waiting BASE_DELAY * 2**n seconds before retry n).
    Raises LLMError at once for 400, 401 and 404. Notes when finish_reason is "length".
    Live mode (LLM_MODE=live) reads the key from the OPENROUTER_API_KEY environment variable.
    """
    live = os.environ.get("LLM_MODE", "").lower() == "live"
    if url is None:
        url = LIVE_URL if live else mock_llm.URL
    if api_key is None:
        api_key = os.environ.get("OPENROUTER_API_KEY", "") if live else "mock-key"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    for n in range(MAX_RETRIES + 1):
        resp = _send(url, headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length_truncations"] += 1
                print("note: reply was cut off by max_tokens (finish_reason = length)")
            return choice["message"]["content"]
        if code == 429:
            if n == MAX_RETRIES:
                raise LLMError("rate limited (429) and out of retries")
            time.sleep(BASE_DELAY * 2 ** n)
            STATS["rate_limited_recovered"] += 1
            continue
        if code in (400, 401, 404):
            raise LLMError(f"API error {code}: {resp.text}")
        raise LLMError(f"unexpected status {code}: {resp.text}")
    raise LLMError("unreachable")
