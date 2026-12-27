"""Answer generator that runs on Groq.

Inherits the existing prompt, JSON validation and single retry, and
replaces only the model call.
"""
import os
import time

import httpx

from app.generation.ollama_generator import _SYSTEM_PROMPT, OllamaGenerator
from groq_judge import MAX_WAIT_SECONDS, URL, DailyLimitReached, JudgeError

MODEL = "qwen/qwen3.8-27b"
MIN_SECONDS_BETWEEN_CALLS = 7  # stays under 10 requests per minute


class GroqGenerator(OllamaGenerator):
    def __init__(self, model: str = MODEL):
        super().__init__(model=model)
        self.usage = {"calls": 0, "tokens": 0}
        self._last_call = 0.0

    def _call_model(self, user_prompt: str, error_feedback: str | None = None) -> str:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise JudgeError("GROQ_API_KEY is not set in this terminal.")

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        if error_feedback:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response was invalid: {error_feedback}. "
                        "Respond again with ONLY a valid JSON object matching the required shape."
                    ),
                }
            )

        body = {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "reasoning_effort": "none",
            "reasoning_format": "hidden",
        }

        last_error = ""
        for _ in range(4):
            time.sleep(max(0.0, MIN_SECONDS_BETWEEN_CALLS - (time.time() - self._last_call)))
            self._last_call = time.time()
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
            self.usage["calls"] += 1
            self.usage["tokens"] += data.get("usage", {}).get("total_tokens", 0)
            return data["choices"][0]["message"]["content"]

        raise JudgeError(last_error)