"""Groq-hosted judge that replaces app.evaluation.metrics._call_judge at runtime.

Call install() once before scoring. metrics.py itself is not modified.
"""
import json
import os
import time

import httpx

from app.evaluation import metrics

MODEL = "openai/gpt-oss-120b"
URL = "https://api.groq.com/openai/v1/chat/completions"
MIN_SECONDS_BETWEEN_CALLS = 7  # stays under 10 requests per minute
MAX_WAIT_SECONDS = 120         # a longer wait means a daily limit

usage = {"calls": 0, "tokens": 0}
_last_call = 0.0


# These inherit from BaseException so that an "except Exception" inside the
# metrics cannot silently turn a failed call into a score.
class DailyLimitReached(BaseException):
    pass


class JudgeError(BaseException):
    pass


def call_judge(prompt: str, model: str = MODEL) -> dict:
    """Same shape as the original. The model argument is ignored on purpose."""
    global _last_call
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise JudgeError("GROQ_API_KEY is not set in this terminal.")

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": metrics._JSON_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "reasoning_effort": "medium",
    }

    last_error = ""
    for _ in range(4):
        time.sleep(max(0.0, MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)))
        _last_call = time.time()
        try:
            response = httpx.post(
                URL,
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=90,
            )
        except httpx.HTTPError as error:
            last_error = str(error)
            continue

        if response.status_code == 429:
            wait = float(response.headers.get("retry-after", 60))
            if wait > MAX_WAIT_SECONDS:
                raise DailyLimitReached(response.text)
            last_error = response.text
            time.sleep(wait + 1)
            continue

        if response.status_code != 200:
            last_error = f"{response.status_code}: {response.text}"
            continue

        data = response.json()
        usage["calls"] += 1
        usage["tokens"] += data.get("usage", {}).get("total_tokens", 0)
        try:
            return json.loads(data["choices"][0]["message"]["content"])
        except json.JSONDecodeError as error:
            last_error = f"Bad JSON from judge: {error}"

    raise JudgeError(last_error)


def install() -> None:
    metrics._call_judge = call_judge