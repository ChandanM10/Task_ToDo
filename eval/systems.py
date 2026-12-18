"""The two systems under test, behind one interface: run(record) -> output dict.

The baseline is run *unchanged*: baseline.handle_message with a Provider subclass that
routes calls through engine.llm (same cache, rate limiting and accounting as the engine)
and tags each call with the step it belongs to, which baseline.py itself cannot do.
"""
from __future__ import annotations

import time

import baseline
from engine.llm import LLM, Trace

_BASELINE_STEPS = [
    ("You are a data extraction assistant", "extract"),
    ("What language is this message", "language_detect"),
    ("You are a helpful customer support", "reply"),
    ("Rewrite the reply", "shorten"),
    ("Translate the reply", "translate"),
]


class _InstrumentedProvider(baseline.Provider):
    def __init__(self, llm: LLM, model: str):  # noqa: D401 - deliberately skips Provider.__init__
        self.mock, self.name, self.model, self.llm = False, "groq", model, llm
        self.trace = Trace()

    def complete(self, prompt: str, usage: baseline.Usage, temperature: float = 0.7) -> str:
        step = next((s for p, s in _BASELINE_STEPS if prompt.startswith(p)), "unknown")
        # same request shape as baseline.Provider.complete for OpenAI-compatible APIs
        text, rec = self.llm.chat(step, self.model, [{"role": "user", "content": prompt}], temperature=temperature)
        usage.add(rec.input_tokens + rec.output_tokens)
        self.trace.call(rec)
        return text


class BaselineSystem:
    name = "baseline"

    def __init__(self, model: str, llm: LLM):
        self.model = model
        self.provider = _InstrumentedProvider(llm, model)
        self.kb = baseline.load_kb()

    def run(self, rec: dict) -> dict:
        self.provider.trace = Trace()
        conv = baseline.Conversation(history=list(rec.get("history") or []))
        t0 = time.perf_counter()
        out = baseline.handle_message(self.provider, self.kb, conv, rec["message"])
        wall = time.perf_counter() - t0
        trace = self.provider.trace
        model_time = sum(s.get("latency_s", 0) + s.get("wait_s", 0) for s in trace.steps)
        trace.local("local_code", max(0.0, wall - model_time))
        context = baseline.retrieve(rec["message"], self.kb)  # deterministic: what the reply step saw
        fields = {k: (v if v not in ("", "null", "None") else None) for k, v in out["lead_fields"].items()}
        return {
            "reply": out["reply"],
            "status": None,
            "lead_fields": fields,
            "retrieved": out["retrieved"],
            "context": "\n\n".join(context),
            "detected_language": out["detected_language"],
            "steps": trace.steps,
            "provider_calls": trace.provider_calls,
            "latency_s": trace.latency_s,
            "wait_s": round(sum(s.get("wait_s", 0) for s in trace.steps), 2),
        }


class EngineSystem:
    name = "engine"

    def __init__(self, model: str, llm: LLM):
        from engine.engine import Engine

        self.model = model
        self.engine = Engine(llm=llm, model=model)

    def run(self, rec: dict) -> dict:
        return self.engine.handle(rec["message"], rec.get("history") or [])


def make_system(name: str, model: str, llm: LLM):
    return {"baseline": BaselineSystem, "engine": EngineSystem}[name](model, llm)
