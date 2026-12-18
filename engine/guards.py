"""Deterministic output checks. No model involved.

numeric_support: every number in a reply must come from the context, the customer's own
words, or simple arithmetic on context numbers (8,500 + 500 surcharge = 9,000; 15% off
5,200 = 4,420). This is the honesty requirement made mechanical: an invented price or
discount cannot pass. Numbers below 10 are exempt (list counts, "2 sessions", "3 branches"
are written in words in the KB and carry little risk).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .text import numbers

PROFILE = json.loads((Path(__file__).parent.parent / "business_profile.json").read_text(encoding="utf-8"))
_PROFILE_NUMBERS = numbers(json.dumps(PROFILE)) | {"9801122334", "14512300", "4512300", "1"}


def _f(v: str) -> float:
    return float(v)


@lru_cache(maxsize=256)
def _closure(ctx: frozenset[str]) -> frozenset[str]:
    vals = [_f(v) for v in ctx if len(v) < 9]
    out = set(ctx)
    pcts = [v for v in vals if 0 < v <= 100]
    for i, a in enumerate(vals):
        for j, b in enumerate(vals):
            if i != j:
                out.add(_fmt(a + b))
                if a > b:
                    out.add(_fmt(a - b))
            if 2 <= b <= 12 and a >= 100:  # per-month figure times a plan length
                out.add(_fmt(a * b))
        for p in pcts:
            out.add(_fmt(a * p / 100))
            out.add(_fmt(a * (100 - p) / 100))
    return frozenset(out)


def _fmt(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-6 else f"{x:.2f}".rstrip("0").rstrip(".")


def unsupported_numbers(reply: str, context: str, customer_text: str = "", strict: bool = False) -> list[str]:
    """strict=True: no arithmetic closure; every number must appear literally (label audit)."""
    allowed = numbers(context) | numbers(customer_text) | _PROFILE_NUMBERS
    closure = allowed if strict else _closure(frozenset(allowed))
    return sorted(n for n in numbers(reply) if _f(n) >= 10 and n not in closure)
