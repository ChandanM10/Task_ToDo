"""Retrieval: BM25 over English KB chunks, with a bilingual index and concept expansion.

Design (numbers in NOTES.md / results/retrieval_eval.md):
- Retrieval units are the English documents; 04-membership-pricing.md (3,155 chars of tables)
  is split at its '## ' sections so a pricing question gets the one table it needs.
- Each Nepali document (*-ne.md) is a translation of an English one. It is added to the
  *index text* of its English pair, never sent as context: the English chunks hold every
  fact (eval/audit_labels.py checks this), and Devanagari costs ~1.6x the tokens.
- Query and index both go through the same analyser: script-aware tokens, romanised
  spelling folding, Nepali postposition stripping, and concept expansion (lexicon.py).
No model call, no embedding call: 0 provider calls per message.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .lexicon import LEXICON as _RAW_LEXICON
from .text import DEVA_WORD, ascii_digits, fold_deva, fold_latin, skeleton

KB_DIR = Path(__file__).parent.parent / "kb"

NE_PAIR = {
    "05-mulya-suchi-ne.md": "04-membership-pricing.md",
    "06-samaya-ne.md": "03-opening-hours.md",
    "08-nishulka-parikshan-ne.md": "07-free-trial.md",
    "12-vyaktigat-prashikshan-ne.md": "11-personal-training.md",
    "14-bhuktani-ne.md": "13-payment-methods.md",
    "17-rad-ra-firta-ne.md": "16-cancellation-refund.md",
    "23-mahila-samaya-ne.md": "22-women-only-hours.md",
}
# Long documents are split into groups of '## ' sections. A price modifier stays in the same
# chunk as the prices it modifies: splitting "Branch surcharge" from "Plan comparison" let a
# Jhamsikhel Premium question retrieve the surcharge without the base price (found on c028).
SECTION_GROUPS = {
    "04-membership-pricing.md": {
        "plans": ["Plan comparison", "Branch surcharge"],
        "fees-and-discounts": ["One-time and short-term", "Discounts"],
    },
}
# Lines of the Nepali pair that belong with each group (05 keeps the surcharge and the
# no-instalment lines under its discounts heading).
_NE_LINE_ROUTES = {"plans": ["झम्सिखेल शाखामा प्रिमियम", "किस्ता", "प्रिमियम |", "बेसिक |", "प्लस |", "भ्याट"]}
SPLIT_OVER_CHARS = 1500


def family(doc_id: str) -> str:
    """The English document a KB file belongs to (Nepali files map to their English pair)."""
    name = doc_id.split("#")[0]
    return NE_PAIR.get(name, name)


_STOP = set(
    "the a an is are was be to of in on at for and or do does did can could i you we your our my me "
    "it this that there have has with what which how when where who will would should please any "
    "much many about from by as if hi hello sir ok "
    "cha ho ma ko ki ra pani ni ke k mero tapai tapain hajur hamro lai le na ani yo tyo kun kati "
    "garna garne garnu huncha hunu chu bata samma dekhi milcha milne".split()
) | {fold_deva(w) for w in "छ हो मा को का की ले लाई र पनि के कति कुन म मेरो तपाईं तपाई हामी यो त्यो गर्न गर्ने हुन्छ मिल्छ छन् छैन".split()}

_DEVA_SUFFIXES = sorted(["मा", "को", "का", "की", "ले", "लाई", "बाट", "सम्म", "देखि", "हरू", "हरु", "मै", "मा नै"], key=len, reverse=True)
_LATIN_SUFFIXES = ["ma", "ko", "le", "lai", "bata", "samma", "haru"]
_TOKEN = re.compile(rf"[0-9]+|{DEVA_WORD}|[A-Za-z][A-Za-z\-]*")


def _stem_en(w: str) -> str:
    if w.endswith("sses") or w.endswith("ches") or w.endswith("shes") or w.endswith("xes"):
        return w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _key(form: str) -> str:
    return " ".join(fold_latin(_stem_en(w.lower())) if w.isascii() else w for w in form.split())


LEXICON: dict[str, list[str]] = {}
for _k, _v in _RAW_LEXICON.items():
    LEXICON.setdefault(_key(_k), [])
    LEXICON[_key(_k)] += [t for t in _v if t not in LEXICON[_key(_k)]]


def _variants(raw: str) -> list[str]:
    """Folded form of a token plus its form with a Nepali postposition stripped."""
    if raw.isascii():
        w = fold_latin(_stem_en(raw.lower()))
        out = [w]
        for suf in _LATIN_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                out.append(w[: -len(suf)])
        return out
    w = fold_deva(raw)
    out = [w]
    for suf in _DEVA_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            out.append(w[: -len(suf)])
            break
    return out


def analyze(text: str) -> list[str]:
    raw = _TOKEN.findall(ascii_digits(text))
    out: list[str] = []
    for i, tok in enumerate(raw):
        for part in tok.split("-") if tok.isascii() else [tok]:
            if not part:
                continue
            vs = _variants(part)
            expanded = False
            for v in vs:
                if v in LEXICON:
                    out += [_stem_en(t) for t in LEXICON[v]]
                    expanded = True
                    break
            base = vs[-1] if len(vs) > 1 and not expanded else vs[0]
            if base not in _STOP and not (base.isascii() and len(base) < 2):
                out.append(fold_latin(base) if base.isascii() else base)
                # loanword skeleton: English words (len>=4) and unexpanded Devanagari words
                if (part.isascii() and len(part) >= 4) or (not part.isascii() and not expanded):
                    sk = skeleton(base if not part.isascii() else part)
                    if len(sk) >= 3:
                        out.append("~" + sk)
        if i + 1 < len(raw):  # two-word forms: "ghar bata", "सबै शाखा"
            pair = f"{_variants(tok)[0]} {_variants(raw[i + 1])[0]}"
            if pair in LEXICON:
                out += [_stem_en(t) for t in LEXICON[pair]]
    # expansions are English words: fold them like index words
    return [fold_latin(t) if t.isascii() else t for t in out]


@dataclass
class Chunk:
    id: str
    doc: str
    text: str  # what the model sees
    index_text: str  # what retrieval matches against (English + paired Nepali)


def _sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^## ", text)
    head = parts[0]
    out = [("_intro", head)]
    for p in parts[1:]:
        title, _, body = p.partition("\n")
        out.append((title.strip(), "## " + p))
    return out


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted(kb_dir.glob("*.md"))}
    ne_for = {en: ne for ne, en in NE_PAIR.items()}
    chunks: list[Chunk] = []
    for name, text in docs.items():
        if name in NE_PAIR:
            continue
        ne_text = docs.get(ne_for.get(name, ""), "")
        if len(text) <= SPLIT_OVER_CHARS or name not in SECTION_GROUPS:
            chunks.append(Chunk(name, name, text.strip(), text + "\n" + ne_text))
            continue
        secs = dict(_sections(text))
        intro = secs.pop("_intro").strip()
        ne_lines = [l for l in ne_text.splitlines() if l.strip() and not l.startswith("#")]
        for slug, titles in SECTION_GROUPS[name].items():
            body = "\n\n".join(secs[t].strip() for t in titles)
            keys = _NE_LINE_ROUTES.get(slug)
            if keys is not None:
                paired = [l for l in ne_lines if any(k in l for k in keys)]
            else:
                routed = {l for l in ne_lines for ks in _NE_LINE_ROUTES.values() if any(k in l for k in ks)}
                paired = [l for l in ne_lines if l not in routed]
            chunk_text = f"{intro}\n\n{body}"
            chunks.append(Chunk(f"{name}#{slug}", name, chunk_text, chunk_text + "\n" + "\n".join(paired)))
    return chunks


class Index:
    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.2, b: float = 0.75):
        self.chunks = chunks or load_chunks()
        self.k1, self.b = k1, b
        self.tf = [Counter(analyze(c.index_text)) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for tf in self.tf for t in tf)
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> list[tuple[float, Chunk]]:
        q = Counter(analyze(query))
        out = []
        for c, tf, ln in zip(self.chunks, self.tf, self.len):
            s = 0.0
            for term, qn in q.items():
                f = tf.get(term)
                if f:
                    s += qn * self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append((s, c))
        out.sort(key=lambda x: -x[0])
        return out

    def search(self, query: str, k: int = 4, per_doc: int = 2) -> list[Chunk]:
        """Top-k chunks with score > 0, at most `per_doc` from one document so a broad pricing
        question cannot crowd out the second document it needs."""
        out, seen = [], Counter()
        for s, c in self.scores(query):
            if s <= 0 or len(out) == k:
                break
            if seen[c.doc] < per_doc:
                out.append(c)
                seen[c.doc] += 1
        return out
