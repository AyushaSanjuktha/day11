"""LLM ticket classifier: call -> validate with Pydantic -> retry -> fallback."""
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from dotenv import load_dotenv
from pydantic import ValidationError

from .schema import TicketPriority

load_dotenv()

FALLBACK_LABEL = "Medium"  # most common class, used only if every attempt fails


@dataclass
class BackendResponse:
    text: str
    input_tokens: int
    output_tokens: int


class Backend(Protocol):
    def generate(self, system_prompt: str, user_message: str) -> BackendResponse: ...


@dataclass
class Result:
    priority: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int
    fallback: bool
    error: str = ""


class GeminiBackend:
    """Thin wrapper over the google-genai SDK. The API key comes from the environment."""

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout_s: float = 30.0):
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key or key == "your_api_key_here":
            raise RuntimeError("Set GEMINI_API_KEY in your .env file.")
        self._types = types
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),  # milliseconds
        )

    def generate(self, system_prompt: str, user_message: str) -> BackendResponse:
        config = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=TicketPriority,
        )
        resp = self.client.models.generate_content(
            model=self.model, contents=user_message, config=config
        )
        usage = resp.usage_metadata
        in_tok = (usage.prompt_token_count or 0) if usage else 0
        # Thinking tokens (if the model uses them) are billed as output tokens.
        out_tok = ((usage.candidates_token_count or 0) +
                   (usage.thoughts_token_count or 0)) if usage else 0
        return BackendResponse(resp.text or "", in_tok, out_tok)


class KeywordBackend:
    """Offline fake used by --dry-run. It guesses from keywords and needs no API key."""

    def generate(self, system_prompt: str, user_message: str) -> BackendResponse:
        t = user_message.lower()
        if any(w in t for w in ("down", "outage", "500", "data loss", "breach", "every user")):
            label = "Critical"
        elif any(w in t for w in ("fails", "cannot", "wrong", "blocked", "error")):
            label = "High"
        elif any(w in t for w in ("colour", "color", "font", "typo", "dark mode", "link")):
            label = "Low"
        else:
            label = "Medium"
        return BackendResponse(json.dumps({"priority": label}),
                               len(system_prompt + user_message) // 4, 8)


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


class LLMClassifier:
    def __init__(self, backend: Backend, system_prompt: str, max_retries: int = 2,
                 backoff_s: float = 2.0, sleep_fn: Callable[[float], None] = time.sleep):
        self.backend = backend
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.sleep = sleep_fn

    def classify(self, ticket_text: str) -> Result:
        start = time.perf_counter()
        base_message = f"<ticket>\n{ticket_text}\n</ticket>"
        message = base_message
        in_tok = out_tok = 0
        last_error = ""

        for attempt in range(1, self.max_retries + 2):
            try:
                resp = self.backend.generate(self.system_prompt, message)
                in_tok += resp.input_tokens
                out_tok += resp.output_tokens
                parsed = TicketPriority.model_validate_json(resp.text)
                return Result(parsed.priority, in_tok, out_tok,
                              time.perf_counter() - start, attempt, False)
            except ValidationError as exc:
                # Retry pattern: send the validation error back to the model.
                last_error = f"validation: {exc.errors()[0]['msg']}"
                message = (f"{base_message}\n\nYour previous answer was invalid "
                           f"({last_error}). Return only JSON like "
                           f'{{"priority": "Low|Medium|High|Critical"}}.')
            except Exception as exc:  # API error, timeout, rate limit
                last_error = f"api: {type(exc).__name__}: {exc}"[:300]
                self.sleep(self.backoff_s * attempt)

        return Result(FALLBACK_LABEL, in_tok, out_tok, time.perf_counter() - start,
                      self.max_retries + 1, True, last_error)
