"""Deterministic text utilities: digits, script, language mode, romanised-Nepali folding.

Nothing in here calls a model. Each function is measured against the labels in
eval/ (script detection, language mode) so we know what it costs us not to use one.
"""
from __future__ import annotations

import re
import unicodedata

DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Devanagari letters and marks, excluding the danda (U+0964/5) and the digits (U+0966-096F).
DEVA_WORD = r"[\u0900-\u0963\u0970-\u097F]+"
_DEVA_LETTER = re.compile(r"[\u0900-\u0963\u0970-\u097F]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
TOKEN_RE = re.compile(rf"[0-9]+|{DEVA_WORD}|[A-Za-z]+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def ascii_digits(text: str) -> str:
    return nfc(text).translate(DEVA_DIGITS)


def devanagari_share(text: str) -> float:
    """Share of letters that are Devanagari (0..1); 0 when there are no letters."""
    d = len(_DEVA_LETTER.findall(text or ""))
    l = len(_LATIN_LETTER.findall(text or ""))
    return d / (d + l) if d + l else 0.0


def dominant_script(text: str) -> str:
    """'devanagari' or 'latin' by letter count. Used to score the reply script."""
    return "devanagari" if devanagari_share(text) >= 0.5 else "latin"


# Common romanised-Nepali function words and verb endings. Used only to tell romanised
# Nepali from English when the text is in Latin letters. Deliberately excludes words that
# are also common English ("do", "ma" is kept because English rarely uses it).
RN_MARKERS = {
    "cha", "chha", "chaina", "chhaina", "ho", "hoina", "ma", "ko", "ki", "ra", "pani", "ni",
    "kati", "kaha", "kahile", "kasari", "kina", "kun", "ke", "k", "mero", "tapai", "tapain",
    "hajur", "hamro", "garna", "garne", "garnu", "garchu", "milcha", "milchha", "milne",
    "parcha", "parchha", "parne", "huncha", "hunchha", "hudaina", "khulcha", "khulchha",
    "baje", "samma", "dekhi", "bata", "lai", "le", "haru", "chahanchu", "chahincha", "dinus",
    "dinu", "naam", "nam", "sakchu", "sakincha", "thik", "dhanyabad", "dhanyabaad", "huna",
    "aaune", "aune", "jana", "liyeko", "chu", "chhu", "hunu", "bhayo", "bhane", "bhaneko",
    "chalauna", "tirna", "tirne", "sanga", "kura", "na", "ani", "aaja", "bholi", "sachho",
    "sacho", "yo", "tyo", "ghar", "mahina", "barsa", "sakha", "shakha", "kaile", "ekdam",
    "aaitabar", "aitabar", "sombar", "mangalbar", "budhabar", "bihibar", "sukrabar", "sanibar",
}
EN_MARKERS = {
    "the", "is", "are", "you", "your", "what", "which", "how", "do", "does", "can", "i",
    "my", "a", "an", "of", "for", "to", "and", "have", "there", "please", "me", "it", "at",
    "in", "on", "if", "will", "with", "this", "that", "much", "any", "when", "where",
}


def lang_mode(text: str) -> str:
    """Predict the eval's lang_mode: en | ne_deva | ne_latin | mixed."""
    share = devanagari_share(text)
    if share >= 0.85:
        return "ne_deva"
    if share >= 0.15:
        return "mixed"
    toks = [t.lower() for t in re.findall(r"[A-Za-z]+", text or "")]
    rn = sum(t in RN_MARKERS for t in toks)
    en = sum(t in EN_MARKERS for t in toks)
    return "ne_latin" if (rn >= 2 and rn >= en) or (rn >= 1 and en == 0) else "en"


def is_romanised_nepali(text: str) -> bool:
    return lang_mode(text) == "ne_latin"


def reply_target(text: str) -> str:
    """The language/script the reply should be written in: en | ne_deva | ne_latin."""
    mode = lang_mode(text)
    if mode == "mixed":
        return "ne_deva" if devanagari_share(text) >= 0.5 else "ne_latin"
    return mode


# --- romanised-Nepali spelling folding -------------------------------------------------
# Customers spell the same word many ways: chha/cha/chaa, khulcha/khulchha, sakha/shakha,
# aaitabar/aitabar. Folding both the query and the index the same way makes them meet.
_FOLDS = [("chh", "ch"), ("sh", "s"), ("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "w")]


def fold_latin(token: str) -> str:
    t = token.lower()
    for a, b in _FOLDS:
        t = t.replace(a, b)
    t = re.sub(r"(.)\1+", r"\1", t)  # collapse doubled letters: thamell -> thamel
    return t


def fold_deva(token: str) -> str:
    # chandrabindu -> anusvara, drop nukta; spelling of ङ्ग/ंग varies (मङ्गलबार/मंगलबार)
    t = nfc(token).replace("ँ", "ं").replace("़", "")
    return t.replace("ङ्ग", "ंग").replace("ङ्", "ं")


def tokens(text: str) -> list[str]:
    """Lower-cased, folded tokens (digits kept)."""
    out = []
    for tok in TOKEN_RE.findall(ascii_digits(text)):
        if tok[0].isascii():
            out.append(fold_latin(tok) if tok.isalpha() else tok)
        else:
            out.append(fold_deva(tok))
    return out


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_NUM = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    """All numbers in a text, normalised: Devanagari digits, thousands commas, leading zeros."""
    out = set()
    for m in _NUM.findall(ascii_digits(text)):
        v = m.replace(",", "")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        v = v.lstrip("0") or "0"
        out.add(v)
    return out


# --- loanword matching across scripts --------------------------------------------------
# Customers write English loanwords in Devanagari (रूफटप rooftop, फ्रिज freeze, पार्किङ्ग
# parking). Reducing both scripts to a consonant skeleton lets them meet without a dictionary.
_DEVA_SKEL = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "ng", "च": "c", "छ": "c", "ज": "j", "झ": "j",
    "ञ": "n", "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d",
    "ध": "d", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m", "र": "r", "ल": "l",
    "व": "b", "श": "s", "ष": "s", "स": "s", "ं": "n", "ँ": "n",
}


def skeleton(word: str) -> str:
    """Consonant skeleton shared by English and Devanagari spellings of the same word."""
    if word.isascii():
        w = word.lower().replace("ph", "f").replace("ck", "k").replace("qu", "k").replace("x", "ks")
        w = w.replace("ch", "C").replace("c", "k").replace("C", "c").replace("z", "j").replace("w", "b").replace("v", "b")
        w = re.sub(r"[^a-z]", "", w).replace("h", "")
        w = re.sub(r"[aeiouy]", "", w)
    else:
        w = "".join(_DEVA_SKEL.get(ch, "") for ch in word)
    return re.sub(r"(.)\1+", r"\1", w)
