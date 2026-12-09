"""Claude client with a record-and-replay cache, so evals rerun without an API key.

Every request is hashed (model, system prompt, messages, settings, sample index) and the
response text is stored in data/llm_cache/<namespace>.jsonl, which is committed.

The current Claude API has no temperature setting: every call is an independent sample.
N candidates are therefore N calls with different sample indexes, cached separately.

Modes (env SQLRM_LLM_MODE):
  auto    use the cache; call the API only on a cache miss, and only if a key is set (default)
  replay  cache only; a miss raises CacheMiss. This is how reviewers rerun the evals.
  live    always call the API and overwrite the cached entry
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from .config import LLM_CACHE_DIR, ROOT

load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "claude-haiku-5-5"
# How to ask each model to answer without thinking first (see the Claude "effort" docs):
# Haiku accepts "disabled", Sonnet 5.5 uses "between_tools", and Opus 5.5 always thinks.
NO_THINKING = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}
# Published list prices per million tokens, used only for the cost report.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


class CacheMiss(RuntimeError):
    pass


_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _shared_client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            # A hung connection otherwise blocks for the SDK default of 10 minutes.
            _CLIENT = anthropic.Anthropic(max_retries=6, timeout=anthropic.Timeout(60.0, connect=10.0))
        return _CLIENT


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached: bool
    seconds: float
    model: str

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1e6


class ClaudeClient:
    def __init__(self, namespace: str, model: str = DEFAULT_MODEL, mode: str | None = None):
        self.namespace, self.model = namespace, model
        self.mode = mode or os.environ.get("SQLRM_LLM_MODE", "auto")
        self.path = LLM_CACHE_DIR / f"{namespace}.jsonl"
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec
        # One client per process, created here rather than lazily inside worker threads:
        # creating it from several threads at once left requests waiting forever for a reply.
        self._client = _shared_client() if self.mode != "replay" and self.has_key else None

    @property
    def has_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").startswith("sk-"))

    def _api(self):
        if self._client is None:
            self._client = _shared_client()
        return self._client

    def key(self, system: str, user: str, sample: int, max_tokens: int, effort: str) -> str:
        payload = json.dumps([self.model, system, user, sample, max_tokens, effort], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def complete(self, system: str, user: str, *, sample: int = 0, max_tokens: int = 1024,
                 effort: str = "low") -> LLMResponse:
        k = self.key(system, user, sample, max_tokens, effort)
        if self.mode != "live" and k in self._cache:
            rec = self._cache[k]
            return LLMResponse(rec["text"], rec["input_tokens"], rec["output_tokens"], True, 0.0, rec["model"])
        if self.mode == "replay" or not self.has_key:
            raise CacheMiss(f"No cached response in {self.path.name} and "
                            f"{'replay mode is on' if self.mode == 'replay' else 'ANTHROPIC_API_KEY is not set'}.")
        start = time.time()
        params = dict(model=self.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}], output_config={"effort": effort})
        if self.model in NO_THINKING:
            params["thinking"] = NO_THINKING[self.model]
        msg = self._api().messages.create(**params)
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        rec = {"key": k, "model": self.model, "sample": sample, "user": user[:300], "text": text,
               "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
        with self._lock:
            self._cache[k] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return LLMResponse(text, rec["input_tokens"], rec["output_tokens"], False, time.time() - start, self.model)


def extract_sql(text: str) -> str:
    """The SQL inside a ```sql block, or the whole reply if there is no block."""
    import re

    blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    sql = (blocks[-1] if blocks else text).strip()
    return sql.rstrip(";").strip()
