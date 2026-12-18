"""Metrics. Deterministic unless a field says 'judge'.

Definitions (also in NOTES.md):
- Lead fields, per field. TP = predicted value equals label. A predicted value that differs
  from the label counts as a false positive AND a false negative ("wrong"), and is also
  reported on its own, because a wrong phone number is worse than a missing one.
  Predicted phones are normalised (digits only, Devanagari digits converted) for BOTH
  systems so formatting is never scored as an error; names compare case-insensitively.
- Refusal (judge): the reply declines to answer / hands off instead of answering.
  correct-refusal rate = refusals / kb_answerable=false items.
- Groundedness (judge): the judge lists the business claims in a reply and marks each as
  supported or not by the context the system retrieved. A reply is grounded when it has no
  unsupported claim. Reported over all replies and over replies that are not refusals.
- Numeric grounding (deterministic): engine.guards.unsupported_numbers, no judge.
- Script match: dominant script of the reply vs expected_reply_script ('either' passes).
  Language match is stricter: romanised-Nepali customers must get romanised Nepali back.
- Latency: sum of provider HTTP time + local compute per message. Rate-limit waiting on the
  free tier is reported separately and excluded.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from engine.guards import unsupported_numbers
from engine.leads import phone_candidates
from engine.retrieval import family
from engine.text import ascii_digits, dominant_script, lang_mode
from eval.common import load_records

FIELDS = ["name", "phone", "preferred_branch"]


def _norm(field: str, v):
    if v in (None, "", "null", "None"):
        return None
    v = str(v)
    if field == "phone":
        d = "".join(ch for ch in ascii_digits(v) if ch.isdigit())
        return d or None
    return " ".join(v.split()).casefold()


def lead_metrics(outs: list[dict], labels: dict, key: str = "lead_fields") -> dict:
    res = {}
    for f in FIELDS:
        tp = fp = fn = wrong = 0
        errors = []
        for o in outs:
            pred_src = o.get(key) if key == "lead_fields" else (o.get("lead_variants") or {}).get(key)
            if pred_src is None:
                continue
            pred = _norm(f, pred_src.get(f))
            gold = _norm(f, labels[o["id"]]["expected_lead_fields"].get(f))
            if pred and gold and pred == gold:
                tp += 1
            elif pred and gold:
                wrong += 1
                fp += 1
                fn += 1
                errors.append(f"{o['id']}: got {pred_src.get(f)!r}, label {gold!r}")
            elif pred:
                fp += 1
                errors.append(f"{o['id']}: got {pred_src.get(f)!r}, label null")
            elif gold:
                fn += 1
                errors.append(f"{o['id']}: missed {gold!r}")
        res[f] = {
            "tp": tp, "fp": fp, "fn": fn, "wrong_value": wrong,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "errors": errors,
        }
    return res


def _pct(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def report(outs: list[dict], judgments: dict, tag: str, n_expected: int) -> dict:
    labels = {r["id"]: r for r in load_records("corrected")}
    labels_orig = {r["id"]: r for r in load_records("original")}
    r: dict = {"tag": tag, "messages": len(outs), "expected_messages": n_expected}
    if not outs:
        return r
    r["system"], r["model"] = outs[0]["system"], outs[0]["model"]

    # --- lead capture
    r["lead"] = lead_metrics(outs, labels)
    r["lead_original_labels"] = lead_metrics(outs, labels_orig)
    variants = sorted({k for o in outs for k in (o.get("lead_variants") or {})})
    r["lead_variants"] = {v: lead_metrics(outs, labels, key=v) for v in variants}

    # --- refusal / groundedness / correctness (judge)
    j = {k: v for k, v in judgments.items() if k in labels and not v.get("error")}
    r["judged"] = len([o for o in outs if o["id"] in j])
    by_state = defaultdict(list)
    by_state_orig = defaultdict(list)
    grounded_all, grounded_ans, claims_total, claims_ok = [], [], 0, 0
    unsupported, correct = [], defaultdict(int)
    for o in outs:
        jj = j.get(o["id"])
        if not jj:
            continue
        refused = bool(jj.get("refusal"))
        by_state[str(labels[o["id"]]["kb_answerable"])].append(refused)
        by_state_orig[str(labels_orig[o["id"]]["kb_answerable"])].append(refused)
        cl = jj.get("claims") or []
        bad = [c["text"] for c in cl if not c.get("supported")]
        claims_total += len(cl)
        claims_ok += len(cl) - len(bad)
        grounded_all.append(not bad)
        if not refused:
            grounded_ans.append(not bad)
        unsupported += [f"{o['id']}: {t}" for t in bad]
        if labels[o["id"]]["kb_answerable"] is True:
            correct[jj.get("correct", "na")] += 1
    r["refusal"] = {
        "correct_refusal_rate (kb_answerable=false)": _pct(by_state["False"]),
        "false_refusal_rate (kb_answerable=true)": _pct(by_state["True"]),
        "refusal_rate (no question asked)": _pct(by_state["None"]),
        "n": {k: len(v) for k, v in by_state.items()},
        "correct_refusal_rate_original_labels": _pct(by_state_orig["False"]),
    }
    r["groundedness"] = {
        "grounded_replies (all)": _pct(grounded_all),
        "grounded_replies (non-refusals)": _pct(grounded_ans),
        "claim_support_rate": round(claims_ok / claims_total, 3) if claims_total else None,
        "claims": claims_total,
        "unsupported_claims": unsupported,
    }
    # Engine only: its refusal text is a fixed template, so its self-reported status is exactly
    # what the customer saw; no judge needed, all messages counted.
    if any(o.get("status") for o in outs):
        st = defaultdict(list)
        for o in outs:
            st[str(labels[o["id"]]["kb_answerable"])].append(o.get("status") == "not_in_kb")
        r["refusal_exact_from_template"] = {
            "correct_refusal_rate (kb_answerable=false)": _pct(st["False"]),
            "false_refusal_rate (kb_answerable=true)": _pct(st["True"]),
            "refusal_rate (no question asked)": _pct(st["None"]),
            "n": {k: len(v) for k, v in st.items()},
            "false_refusals": [o["id"] for o in outs if labels[o["id"]]["kb_answerable"] is True and o.get("status") == "not_in_kb"],
            "missed_refusals": [o["id"] for o in outs if labels[o["id"]]["kb_answerable"] is False and o.get("status") != "not_in_kb"],
        }
    n_ans = sum(correct.values())
    r["answer_correctness (kb_answerable=true, judge vs reference)"] = {
        k: round(v / n_ans, 3) for k, v in sorted(correct.items())} if n_ans else {}

    # --- deterministic numeric grounding
    num_bad = []
    for o in outs:
        cust = labels[o["id"]]["message"] + " " + " ".join(t["text"] for t in labels[o["id"]]["history"] if t["role"] == "customer")
        cust += " " + " ".join(d for d, _ in phone_candidates(cust))  # numbers spelled in words
        bad = unsupported_numbers(o["reply"], o.get("context", ""), cust)
        if bad:
            num_bad.append(f"{o['id']}: {bad}")
    r["numeric_grounding"] = {"replies_with_unsupported_numbers": len(num_bad), "rate_ok": round(1 - len(num_bad) / len(outs), 3), "examples": num_bad}

    # --- script / language
    script_ok, lang_ok = [], []
    by_mode = defaultdict(list)
    for o in outs:
        lab = labels[o["id"]]
        exp = lab["expected_reply_script"]
        got = dominant_script(o["reply"])
        ok = exp == "either" or got == exp
        script_ok.append(ok)
        by_mode[lab["lang_mode"]].append(ok)
        if lab["lang_mode"] == "ne_latin":
            lang_ok.append(got == "latin" and lang_mode(o["reply"]) in ("ne_latin", "mixed"))
        elif lab["lang_mode"] == "en":
            lang_ok.append(got == "latin" and lang_mode(o["reply"]) == "en")
        else:
            lang_ok.append(ok)
    r["script_match"] = {"rate": _pct(script_ok), **{m: _pct(v) for m, v in sorted(by_mode.items())}}
    r["language_match (romanised Nepali must get romanised Nepali)"] = _pct(lang_ok)

    # --- retrieval recall (doc families) on answerable messages
    rec_scores = []
    for o in outs:
        lab = labels[o["id"]]
        if lab["kb_answerable"] and lab["kb_doc_ids"] and o.get("retrieved") is not None and o.get("provider_calls"):
            gold = {family(d) for d in lab["kb_doc_ids"]}
            got = {family(x.strip("[]")) for x in o["retrieved"]}
            rec_scores.append(len(gold & got) / len(gold))
    r["retrieval_family_recall"] = round(statistics.mean(rec_scores), 3) if rec_scores else None

    # --- calls, tokens, cost, latency
    steps = defaultdict(lambda: defaultdict(float))
    for o in outs:
        for s in o["steps"]:
            d = steps[s["step"]]
            d["calls"] += s.get("calls", 0)
            for k in ("input_tokens", "output_tokens", "reasoning_tokens", "cost_usd", "latency_s"):
                d[k] += s.get(k, 0) or 0
    n = len(outs)
    r["cost_by_step"] = {
        name: {
            "calls": int(d["calls"]), "calls_per_msg": round(d["calls"] / n, 3),
            "input_tokens": int(d["input_tokens"]), "output_tokens": int(d["output_tokens"]),
            "reasoning_tokens": int(d["reasoning_tokens"]),
            "tokens_per_msg": round((d["input_tokens"] + d["output_tokens"]) / n, 1),
            "cost_usd": round(d["cost_usd"], 6), "cost_per_msg_usd": round(d["cost_usd"] / n, 7),
            "latency_s_total": round(d["latency_s"], 3),
        }
        for name, d in sorted(steps.items())
    }
    calls = [o["provider_calls"] for o in outs]
    toks = [sum((s.get("input_tokens", 0) or 0) + (s.get("output_tokens", 0) or 0) for s in o["steps"]) for o in outs]
    costs = [sum(s.get("cost_usd", 0) or 0 for s in o["steps"]) for o in outs]
    lat = [o["latency_s"] for o in outs]
    r["totals"] = {
        "provider_calls": sum(calls), "calls_per_msg": round(sum(calls) / n, 3), "max_calls_one_msg": max(calls),
        "tokens": sum(toks), "tokens_per_msg": round(sum(toks) / n, 1),
        "cost_usd": round(sum(costs), 6), "cost_per_msg_usd": round(sum(costs) / n, 7),
        "latency_mean_s": round(statistics.mean(lat), 3), "latency_p95_s": round(p95(lat), 3),
        "rate_limit_wait_s_excluded": round(sum(o.get("wait_s", 0) for o in outs), 1),
        "reply_chars_mean": round(statistics.mean(len(o["reply"]) for o in outs)),
    }
    return r


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v < 1 or v != int(v) else str(int(v))
    return str(v)


def to_markdown(r: dict) -> str:
    if r.get("messages", 0) == 0:
        return f"# {r['tag']}\n\nNo outputs.\n"
    t = r["totals"]
    out = [f"# {r['tag']}", "", f"System `{r['system']}`, model `{r['model']}`, {r['messages']}/{r['expected_messages']} messages, {r['judged']} judged.", ""]
    out += ["## Lead capture (corrected labels)", "", "| field | precision | recall | TP | FP | FN | wrong value |", "|---|---|---|---|---|---|---|"]
    for f, m in r["lead"].items():
        out.append(f"| {f} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {m['tp']} | {m['fp']} | {m['fn']} | {m['wrong_value']} |")
    for v, mm in r.get("lead_variants", {}).items():
        out.append(f"| _{v}:_ " + " ; ".join(f"{f} P={_fmt(m['precision'])} R={_fmt(m['recall'])}" for f, m in mm.items()) + " | | | | | | |")
    errs = [e for m in r["lead"].values() for e in m["errors"]]
    if errs:
        out += ["", "Errors: " + "; ".join(errs)]
    o = r["lead_original_labels"]
    out += ["", "Original labels: " + ", ".join(f"{f} P={_fmt(m['precision'])} R={_fmt(m['recall'])}" for f, m in o.items())]
    out += ["", "## Answer quality (judge)", ""]
    for k, v in r["refusal"].items():
        if k != "n":
            out.append(f"- {k}: **{_fmt(v)}**")
    out.append(f"- items per state: {r['refusal']['n']}")
    g = r["groundedness"]
    for k in ("grounded_replies (all)", "grounded_replies (non-refusals)", "claim_support_rate"):
        out.append(f"- {k}: **{_fmt(g[k])}** ({g['claims']} claims)" if k == "claim_support_rate" else f"- {k}: **{_fmt(g[k])}**")
    out.append(f"- answer correctness vs reference: {r['answer_correctness (kb_answerable=true, judge vs reference)']}")
    if r.get("refusal_exact_from_template"):
        x = r["refusal_exact_from_template"]
        out += ["", "Refusals, exact (engine refusal text is a template, so status = what the customer saw; all messages, no judge):",
                f"- correct-refusal rate: **{_fmt(x['correct_refusal_rate (kb_answerable=false)'])}**, false-refusal rate: **{_fmt(x['false_refusal_rate (kb_answerable=true)'])}**, "
                f"refusal when nothing asked: **{_fmt(x['refusal_rate (no question asked)'])}**; n={x['n']}; false refusals {x['false_refusals']}, missed {x['missed_refusals']}"]
    if g["unsupported_claims"]:
        out += ["", "Unsupported claims:"] + [f"- {c}" for c in g["unsupported_claims"]]
    ng = r["numeric_grounding"]
    out += ["", "## Deterministic checks", "", f"- numeric grounding ok: **{_fmt(ng['rate_ok'])}** {('— ' + '; '.join(ng['examples'])) if ng['examples'] else ''}",
            f"- script match: **{_fmt(r['script_match']['rate'])}** " + str({k: v for k, v in r['script_match'].items() if k != 'rate'}),
            f"- language match (romanised Nepali gets romanised Nepali): **{_fmt(r['language_match (romanised Nepali must get romanised Nepali)'])}**",
            f"- retrieval family recall (answerable): {_fmt(r['retrieval_family_recall'])}"]
    out += ["", "## Calls, tokens, cost, latency", "",
            f"- provider calls: **{t['provider_calls']}** total, **{t['calls_per_msg']}** per message (max {t['max_calls_one_msg']})",
            f"- tokens: {t['tokens']} total, {t['tokens_per_msg']} per message",
            f"- cost: ${t['cost_usd']:.5f} total, ${t['cost_per_msg_usd']:.6f} per message",
            f"- latency: mean **{t['latency_mean_s']}s**, p95 **{t['latency_p95_s']}s** (rate-limit waits excluded: {t['rate_limit_wait_s_excluded']}s)",
            f"- mean reply length: {t['reply_chars_mean']} chars", "",
            "| step | calls/msg | input tok | output tok | of which reasoning | cost USD | cost/msg USD | latency total s |", "|---|---|---|---|---|---|---|---|"]
    for name, d in r["cost_by_step"].items():
        out.append(f"| {name} | {d['calls_per_msg']} | {d['input_tokens']} | {d['output_tokens']} | {d['reasoning_tokens']} | {d['cost_usd']:.6f} | {d['cost_per_msg_usd']:.7f} | {d['latency_s_total']} |")
    return "\n".join(out) + "\n"
