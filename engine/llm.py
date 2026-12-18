"""Provider client: OpenAI-compatible chat calls with per-step accounting and a replay cache.

Every call returns a CallRecord: step name, model, input/output/reasoning tokens, cost,
HTTP latency of the successful attempt, and time spent waiting on rate limits (reported
separately so free-tier throttling does not pollute latency numbers).

Responses are cached on disk (results/cache/*.jsonl, keyed by a hash of the full request).
A cached call is replayed with its original usage and latency and flagged replayed=True, so
the committed eval output can be re-scored by anyone without a key and without spending.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent.parent
CACHE_DIR = ROOT / "results" / "cache"

# USD per 1M tokens (input, output). Source: https://console.groq.com/docs/models, read
# 2026-12-18. Groq bills cached input tokens at 50% (console.groq.com/docs/prompt-caching).
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}
CACHED_INPUT_DISCOUNT = 0.5
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"


class BudgetExhausted(RuntimeError):
    """The provider's daily quota is used up. Partial results are cached; rerun later."""


@dataclass
class CallRecord:
    step: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    latency_s: float = 0.0
    wait_s: float = 0.0
    replayed: bool = False
    cost_usd: float = 0.0
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def cost(model: str, inp: int, out: int, cached: int = 0) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return ((inp - cached) * pin + cached * pin * CACHED_INPUT_DISCOUNT + out * pout) / 1e6


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r"\s*([A-Z_]+)\s*=\s*(.*)\s*$", line)
            if m and m.group(2) and not os.environ.get(m.group(1)):
                os.environ[m.group(1)] = m.group(2).strip().strip('"')


class Cache:
    def __init__(self, namespace: str):
        self.path = CACHE_DIR / f"{namespace}.jsonl"
        self.data: dict[str, dict] = {}
        self.lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.data[row["key"]] = row

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, row: dict) -> None:
        with self.lock:
            row = {"key": key, **row}
            self.data[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


class LLM:
    """chat(step, model, messages, **params) -> (text, CallRecord)."""

    def __init__(self, namespace: str = "gen", offline: bool = False, max_wait_s: float = 180.0):
        _load_env()
        self.cache = Cache(namespace)
        self.offline = offline or os.environ.get("LLM_OFFLINE") == "1"
        self.max_wait_s = max_wait_s
        self._client = None
        self._last_call: dict[str, list[float]] = {}

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
            base = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
            self._client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=120)
        return self._client

    @staticmethod
    def key(model: str, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _pace(self, model: str, rpm: int = 10) -> float:
        """Client-side pacing to the free tier's 10 requests/minute; returns seconds waited."""
        now = time.time()
        recent = [t for t in self._last_call.get(model, []) if now - t < 60]
        waited = 0.0
        if len(recent) >= rpm:
            waited = 60 - (now - recent[0]) + 0.2
            time.sleep(waited)
        self._last_call[model] = recent + [time.time()]
        return waited

    def chat(self, step: str, model: str, messages: list[dict], **params) -> tuple[str, CallRecord]:
        k = self.key(model, messages, params)
        hit = self.cache.get(k)
        if hit:
            rec = CallRecord(**{**hit["record"], "step": step, "replayed": True})
            return hit["text"], rec
        if self.offline:
            raise BudgetExhausted(f"offline mode and no cached response for step={step}")

        waited = 0.0
        for attempt in range(8):
            waited += self._pace(model)
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(model=model, messages=messages, **params)
                latency = time.perf_counter() - t0
                break
            except Exception as e:  # rate limits: honour retry-after, give up on daily quota
                status = getattr(e, "status_code", None)
                retry_after = 0.0
                hdrs = getattr(getattr(e, "response", None), "headers", {}) or {}
                try:
                    retry_after = float(hdrs.get("retry-after", 0))
                except ValueError:
                    pass
                msg = str(e)
                if status == 429 or "rate_limit" in msg:
                    if retry_after > self.max_wait_s or "per day" in msg or "(RPD)" in msg or "(TPD)" in msg:
                        raise BudgetExhausted(msg[:300]) from e
                    sleep = max(retry_after, 2.0 * (attempt + 1))
                    time.sleep(sleep)
                    waited += sleep
                    continue
                if status and status >= 500 and attempt < 3:
                    time.sleep(3)
                    waited += 3
                    continue
                raise
        else:
            raise BudgetExhausted("rate limited too many times")

        u = resp.usage
        details = getattr(u, "completion_tokens_details", None)
        pdetails = getattr(u, "prompt_tokens_details", None)
        reasoning = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        cached = (getattr(pdetails, "cached_tokens", 0) or 0) if pdetails else 0
        rec = CallRecord(
            step=step, model=model, input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens,
            reasoning_tokens=reasoning, cached_input_tokens=cached, latency_s=round(latency, 4),
            wait_s=round(waited, 2), cost_usd=cost(model, u.prompt_tokens, u.completion_tokens, cached),
        )
        text = (resp.choices[0].message.content or "").strip()
        self.cache.put(k, {"text": text, "record": rec.as_dict(), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return text, rec


@dataclass
class Trace:
    """Per-message step log: deterministic steps record time only, model steps their calls."""
    steps: list[dict] = field(default_factory=list)

    def local(self, name: str, seconds: float) -> None:
        self.steps.append({"step": name, "calls": 0, "latency_s": round(seconds, 5)})

    def call(self, rec: CallRecord) -> None:
        self.steps.append({"calls": 1, **rec.as_dict()})

    @property
    def provider_calls(self) -> int:
        return sum(s["calls"] for s in self.steps)

    @property
    def latency_s(self) -> float:
        return round(sum(s["latency_s"] for s in self.steps), 4)


def parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None
