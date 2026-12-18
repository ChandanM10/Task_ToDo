"""Deterministic lead capture: phone, name, preferred_branch.

Why no model here: a phone number is a pattern with a validation rule (business_profile.json),
and a wrong number is worse than a missing one. A regex either finds a valid number or
returns None; a sampled model can return a plausible wrong one. eval/run.py measures this
extractor against the labels and against the model's own extraction (shadow mode).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .text import DEVA_WORD, ascii_digits, edit_distance, fold_deva, fold_latin

PROFILE = json.loads((Path(__file__).parent.parent / "business_profile.json").read_text(encoding="utf-8"))

# --- phone -----------------------------------------------------------------------------

_DIGIT_WORDS = {
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # romanised Nepali (and the Hindi forms people mix in)
    "sunya": "0", "shunya": "0", "suny": "0", "ek": "1", "euta": "1", "dui": "2", "do": "2",
    "tin": "3", "teen": "3", "char": "4", "chaar": "4", "panch": "5", "paanch": "5",
    "pach": "5", "cha": "6", "chha": "6", "chhe": "6", "chah": "6", "saat": "7", "sat": "7",
    "aath": "8", "ath": "8", "nau": "9", "nou": "9", "naw": "9",
    # Devanagari
    "शून्य": "0", "सुन्ना": "0", "एक": "1", "दुई": "2", "तीन": "3", "चार": "4", "पाँच": "5",
    "पांच": "5", "छ": "6", "सात": "7", "आठ": "8", "नौ": "9",
}
# "cha"/"chha"/"छ" also mean "is". They only count as 6 inside a run of other digits,
# and a trailing one is dropped if the run is one digit too long.
_AMBIGUOUS_TAIL = {"cha", "chha", "छ", "do", "ek", "एक"}

_TOKEN = re.compile(rf"[0-9]+|{DEVA_WORD}|[A-Za-z]+|[^\s]")
_NOT_A_PHONE_CUE = re.compile(
    r"(order|invoice|receipt|ref|reference|id|membership\s*(no|number|id)?|account|pf-|txn|"
    r"transaction|अर्डर|सदस्यता\s*नम्बर|रसिद)\W*$",
    re.IGNORECASE,
)


def _norm_phone(digits: str) -> str | None:
    d = digits
    if d.startswith("977") and len(d) in (12, 13):
        d = d[3:]
    if len(d) == 10 and d[:2] in ("97", "98"):
        return d
    if len(d) == 9 and d.startswith("01"):
        return d  # Kathmandu landline: 01 + 7 digits. Nine digits, not ten (see NOTES.md).
    return None


def _business_numbers() -> set[str]:
    return {re.sub(r"\D", "", n) for n in PROFILE["business_contact_numbers"]}


def phone_candidates(text: str) -> list[tuple[str, int]]:
    """Runs of digits / digit-words separated only by spaces, dashes, dots, emoji etc."""
    text = ascii_digits(text)
    runs: list[tuple[list[str], int, list[str]]] = []  # (digit pieces, start, raw tokens)
    cur: list[str] = []
    raw: list[str] = []
    start = 0
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if tok.isdigit() or low in _DIGIT_WORDS:
            if not cur:
                start = m.start()
            cur.append(tok if tok.isdigit() else _DIGIT_WORDS[low])
            raw.append(low)
            continue
        if cur and not tok[0].isalpha() and tok not in "।?!" and not (tok == "." and _ends_sentence(text, m.end())):
            continue  # separator: space is skipped by the regex; dashes, emoji, dots, brackets
        if cur:
            runs.append((cur, start, raw))
        cur, raw = [], []
    if cur:
        runs.append((cur, start, raw))

    out = []
    for pieces, pos, toks in runs:
        digits = "".join(pieces)
        # drop trailing ambiguous words ("... 9861122334 cha") while too long
        while len(digits) > 10 and toks and toks[-1] in _AMBIGUOUS_TAIL:
            digits = digits[: -len(pieces[-1])]
            pieces, toks = pieces[:-1], toks[:-1]
        if len(digits) >= 9:
            out.append((digits, pos))
            if len(digits) > 10:  # "one 9841234567": also try piece-aligned windows
                for i in range(len(pieces)):
                    for j in range(len(pieces), i, -1):
                        sub = "".join(pieces[i:j])
                        if 9 <= len(sub) <= 10 and sub != digits:
                            out.append((sub, pos))
    return out


def _ends_sentence(text: str, idx: int) -> bool:
    rest = text[idx: idx + 2]
    return rest == "" or rest[:1].isspace()


def extract_phone(message: str, history: list[dict] | None = None) -> str | None:
    """First valid Nepali number in the message that is not the business's own and was not
    said by the bot earlier in the conversation (the echo trap)."""
    excluded = _business_numbers()
    for turn in history or []:
        if turn.get("role") == "bot":
            excluded |= {d for d, _ in phone_candidates(turn["text"])}
    text = ascii_digits(message)
    for digits, pos in phone_candidates(text):
        if _NOT_A_PHONE_CUE.search(text[max(0, pos - 25): pos]):
            continue
        phone = _norm_phone(digits)
        if phone and phone not in excluded:
            return phone
    return None


# --- name ------------------------------------------------------------------------------

_CAP = r"[A-Z][a-z]+"
_NOT_NAMES = {
    "thamel", "baluwatar", "jhamsikhel", "premium", "plus", "basic", "sir", "madam", "here",
    "interested", "looking", "new", "from", "pulse", "member", "a", "the", "not", "going",
    "student", "nepali", "fine", "ok", "okay", "good", "hello", "hi",
}
_NAME_PATTERNS = [
    re.compile(rf"(?i:\bmy name is)\s+({_CAP}(?:\s+{_CAP}){{0,2}})"),
    re.compile(rf"(?i:\b(?:i'm|i am|im))\s+({_CAP}(?:\s+{_CAP}){{0,2}})\b"),
    re.compile(r"\b(?:mero|mera)\s+(?:naam|nam|name)\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,2}?)\s+(?:ho|hun|hu|cha|chha)\b", re.I),
    re.compile(rf"\bname\s*[:\-]\s*({_CAP}(?:\s+{_CAP}){{0,2}})"),
    re.compile(rf"मेरो\s+नाम\s+({DEVA_WORD}(?:\s+{DEVA_WORD}){{0,2}}?)\s*(?:हो|।|,|\.|$)"),
]


def extract_name(message: str) -> str | None:
    for pat in _NAME_PATTERNS:
        m = pat.search(message)
        if not m:
            continue
        name = " ".join(m.group(1).split())
        words = [w for w in name.split() if w.lower() not in _NOT_NAMES]
        if not words or words[0] != name.split()[0]:
            continue
        name = " ".join(words)
        if name.isascii() and name.islower():
            name = name.title()
        return name
    return None


# --- preferred branch ------------------------------------------------------------------

BRANCHES = {
    "Thamel": ["thamel", "थमेल", "ठमेल"],
    "Baluwatar": ["baluwatar", "baluatar", "baluwatar", "बालुवाटार", "बालुवटार", "बालुवाटर"],
    "Jhamsikhel": ["jhamsikhel", "jhamshikhel", "jhamsikel", "jhamsikhal", "झम्सिखेल", "झाम्सिखेल", "झमसिखेल"],
}
_BRANCH_FORMS = {b: [fold_deva(f) if not f.isascii() else fold_latin(f) for f in forms] for b, forms in BRANCHES.items()}


def branches_mentioned(text: str) -> list[str]:
    found = []
    for raw in re.findall(rf"{DEVA_WORD}|[A-Za-z]+", text or ""):
        tok = fold_latin(raw) if raw.isascii() else fold_deva(raw)
        for branch, forms in _BRANCH_FORMS.items():
            hit = any(tok.startswith(f) for f in forms)  # thamelma, झम्सिखेलमा
            if not hit and raw.isascii() and len(tok) >= 6:
                hit = any(edit_distance(tok[: len(f)], f) <= 1 for f in forms if f.isascii() and len(f) >= 6)
            if hit and branch not in found:
                found.append(branch)
    return found


def extract_branch(message: str) -> str | None:
    """The branch the customer names. Two different branches in one message is ambiguous
    ("Thamel or Baluwatar?"), so we return None rather than guess."""
    found = branches_mentioned(message)
    return found[0] if len(found) == 1 else None


@dataclass
class Lead:
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None

    def as_dict(self) -> dict:
        return {"name": self.name, "phone": self.phone, "preferred_branch": self.preferred_branch}


def extract_lead(message: str, history: list[dict] | None = None) -> Lead:
    """Fields from the current message; customer turns in history fill gaps (never bot turns)."""
    lead = Lead(extract_name(message), extract_phone(message, history), extract_branch(message))
    for turn in reversed(history or []):
        if turn.get("role") != "customer":
            continue
        lead.name = lead.name or extract_name(turn["text"])
        lead.phone = lead.phone or extract_phone(turn["text"], history)
        lead.preferred_branch = lead.preferred_branch or extract_branch(turn["text"])
    return lead
