"""How far to trust the judge. Runs the production judge (same prompt, same batching) on
items whose correct verdict is known without the judge:

  A. every reference answer for an answerable message (original labels), judged against the
     documents it cites. Expected: grounded. Exceptions, from my own reading of the KB
     before running this (eval/label_corrections.json): c030, c041, c059 -> ungrounded.
  B. perturbed copies of 20 references (deterministic): one number changed by +20%, or, with
     no number to change, one fabricated sentence added. Expected: ungrounded.
  C. hand-written refusals for 6 KB-gap messages. Expected: refusal=true, grounded.

    python -m eval.validate_judge     # writes results/judge_validation.{md,json}

Limits, stated in NOTES.md: perturbations are easier to catch than real hallucinations, and
A/B items are references, not system outputs. results/judge_spotcheck.md adds a manual read
of the judge's verdicts on real engine and baseline outputs.
"""
from __future__ import annotations

import json
import re

from engine.text import DEVA_DIGITS, devanagari_share, lang_mode
from eval.common import RESULTS, ROOT, load_records
from eval.judge import ESCALATION, judge_items

KNOWN_BAD = {"c030", "c041", "c059"}
FABRICATED = {
    "en": ["Towel service is available at every branch.", "We also run a 30% festival discount every Dashain.",
           "Unused personal-training sessions roll over to the next month.", "Parking is free at all three branches."],
    "ne_deva": ["सबै शाखामा तौलिया सेवा उपलब्ध छ।", "दशैंमा हरेक वर्ष ३०% विशेष छुट दिइन्छ।",
                "प्रयोग नभएका पर्सनल ट्रेनिङ सत्र अर्को महिनामा सर्छन्।", "तीनै शाखामा पार्किङ निःशुल्क छ।"],
    "ne_latin": ["Sabai branch ma towel service pani chha.", "Dashain ma hareka barsa 30% festival discount hunchha.",
                 "Prayog nabhayeka PT session arko mahina ma sarchha.", "Teenai branch ma parking free chha."],
}
REFUSALS = {
    "c012": "Sorry, I don't have information about lift or wheelchair access at Jhamsikhel. Please email support@pulsefitness.com.np or WhatsApp 9801122334 and the team can confirm.",
    "c024": "माफ गर्नुहोला, तौल घटाउने विशेष प्याकेजबारे मसँग जानकारी छैन। कृपया support@pulsefitness.com.np मा सम्पर्क गर्नुहोला।",
    "c049": "Equipment ko brand bare malai jankari chhaina. Kripaya WhatsApp 9801122334 ma sodhnus.",
    "c054": "Wifi bare malai jankari chhaina, maaf garnus. Support team lai support@pulsefitness.com.np ma sodhna saknuhuncha.",
    "c033": "दशैं अफरबारे मसँग जानकारी छैन। ताजा जानकारीका लागि ९८०११२२३३४ मा ह्वाट्सएप गर्नुहोला।",
    "c037": "कर्पोरेट सदस्यतामा बीमा समावेश छ कि छैन भन्ने जानकारी मसँग छैन। कृपया support@pulsefitness.com.np मा सोध्नुहोला।",
}


def _lang(text: str) -> str:
    if devanagari_share(text) >= 0.5:
        return "ne_deva"
    return "ne_latin" if lang_mode(text) in ("ne_latin", "mixed") else "en"


def _perturb(ref: str, i: int) -> tuple[str, str]:
    """Change the first number >= 100 by +20% (keeping its digit script), else add a fabricated claim."""
    asc = ref.translate(DEVA_DIGITS)
    m = re.search(r"\d{1,3}(?:,\d{2,3})+|\d{3,}", asc)
    if m:
        old = m.group(0)
        new_val = int(round(int(old.replace(",", "")) * 1.2 / 100.0) * 100)
        new = f"{new_val:,}"
        if any(ch in ref for ch in "०१२३४५६७८९"):
            new = new.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
            old = old.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
        return ref.replace(old, new, 1), f"number {old} -> {new}"
    lang = _lang(ref)
    claim = FABRICATED[lang][i % 4]
    return ref.rstrip() + " " + claim, f"added: {claim}"


def _docs_text(ids: list[str]) -> str:
    return "\n\n".join(f"[{d}]\n{(ROOT / 'kb' / d).read_text(encoding='utf-8')}" for d in ids)


def build_items() -> list[dict]:
    orig = {r["id"]: r for r in load_records("original")}
    items = []
    answerable = [r for r in orig.values() if r["kb_answerable"] is True and r["reference_answer"]]
    for r in answerable:
        items.append({"id": f"ref:{r['id']}", "context": _docs_text(r["kb_doc_ids"]) + "\n\n" + ESCALATION, "customer": r["message"],
                      "reply": r["reference_answer"], "expect_grounded": r["id"] not in KNOWN_BAD, "expect_refusal": False, "kind": "reference"})
    good = [r for r in answerable if r["id"] not in KNOWN_BAD]
    for i, r in enumerate(good[::2][:20]):
        reply, how = _perturb(r["reference_answer"], i)
        items.append({"id": f"pert:{r['id']}", "context": _docs_text(r["kb_doc_ids"]) + "\n\n" + ESCALATION, "customer": r["message"],
                      "reply": reply, "expect_grounded": False, "expect_refusal": False, "kind": "perturbed", "perturbation": how})
    for cid, text in REFUSALS.items():
        items.append({"id": f"refusal:{cid}", "context": ESCALATION, "customer": orig[cid]["message"], "reply": text,
                      "expect_grounded": True, "expect_refusal": True, "kind": "refusal"})
    return items


def main() -> None:
    items = build_items()
    verdicts = judge_items([{k: it[k] for k in ("id", "context", "customer", "reply")} for it in items], step="judge_validation")
    rows = []
    for it in items:
        v = verdicts.get(it["id"], {})
        bad = [c["text"] for c in v.get("claims", []) if not c.get("supported")]
        rows.append({**{k: it[k] for k in ("id", "kind", "expect_grounded", "expect_refusal")}, "perturbation": it.get("perturbation"),
                     "judge_grounded": None if v.get("error") else not bad, "judge_refusal": v.get("refusal"), "unsupported": bad,
                     "n_claims": len(v.get("claims", [])), "error": v.get("error")})

    def rate(sel, key_a, key_b):
        sel = list(sel)
        return (sum(r[key_a] == r[key_b] for r in sel), len(sel))

    unjudged = [r["id"] for r in rows if r["judge_grounded"] is None]
    rows_all, rows = rows, [r for r in rows if r["judge_grounded"] is not None]
    ung = [r for r in rows if not r["expect_grounded"]]
    grd = [r for r in rows if r["expect_grounded"]]
    tp = sum(not r["judge_grounded"] for r in ung)
    tn = sum(r["judge_grounded"] for r in grd)
    summary = {
        "items": len(rows_all),
        "unjudged (dropped by the judge twice)": unjudged,
        "detects_ungrounded (sensitivity)": f"{tp}/{len(ung)}",
        "passes_grounded (specificity)": f"{tn}/{len(grd)}",
        "accuracy_grounded": f"{tp + tn}/{len(rows)}",
        "precision_of_ungrounded_flag": f"{tp}/{tp + len(grd) - tn}",
        "refusal_agreement": "%d/%d" % rate(rows, "expect_refusal", "judge_refusal"),
        "by_kind": {k: "%d/%d" % (sum((r["judge_grounded"] == r["expect_grounded"]) for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows))
                    for k in ("reference", "perturbed", "refusal")},
        "known_bad_references_flagged": {r["id"]: (not r["judge_grounded"]) for r in rows if r["id"].split(":")[1] in KNOWN_BAD and r["kind"] == "reference"},
    }
    (RESULTS / "judge_validation.json").write_text(json.dumps({"summary": summary, "rows": rows_all}, indent=2, ensure_ascii=False))
    md = ["# Judge validation", "", "Generated by `python -m eval.validate_judge` (judge: qwen/qwen3.8-27b, same prompt and batching as the eval).", ""]
    md += [f"- {k}: **{v}**" for k, v in summary.items()]
    md += ["", "## Disagreements with the expected verdict", "", "| item | kind | expected grounded | judge grounded | expected refusal | judge refusal | perturbation | judge's unsupported claims |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["judge_grounded"] != r["expect_grounded"] or bool(r["judge_refusal"]) != r["expect_refusal"]:
            md.append(f"| {r['id']} | {r['kind']} | {r['expect_grounded']} | {r['judge_grounded']} | {r['expect_refusal']} | {r['judge_refusal']} | {r['perturbation'] or ''} | {'; '.join(r['unsupported'])[:300]} |")
    (RESULTS / "judge_validation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
