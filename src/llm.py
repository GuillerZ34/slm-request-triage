"""Minimal OpenRouter client (OpenAI-compatible chat completions)."""
import time

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(prompt: str, api_key: str, model: str, retries: int = 5, temperature: float = 0.9) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(1, retries + 1):
        r = requests.post(URL, headers=headers, json=body, timeout=120)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        return r.json()["choices"][0]["message"]["content"]
    raise RuntimeError("Rate limited too many times")
