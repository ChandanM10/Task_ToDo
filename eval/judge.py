"""LLM judge: claim-level groundedness, refusal detection and correctness vs reference.

Judge model: qwen/qwen3.8-27b, a different model family from the generators (gpt-oss) so it
is not grading its own family's phrasing. Temperature 0, JSON output, items batched up to a
token budget to fit the free tier. Judge calls are eval cost, reported apart from the
per-message budget. How far to trust it: eval/validate_judge.py (results/judge_validation.md).
"""
from __future__ import annotations

import json

import tiktoken

from engine.guards import PROFILE
from engine.llm import LLM, BudgetExhausted, parse_json
from eval.common import load_records

JUDGE_MODEL = "qwen/qwen3.8-27b"
ENC = tiktoken.get_encoding("o200k_base")
BATCH_TOKENS = 4200
BATCH_ITEMS = 4

ESCALATION = (
    "Business contact (tenant profile, always available to the bot): email "
    f"{PROFILE['escalation']['email']}, support hours {PROFILE['escalation']['hours']}, "
    "WhatsApp/Viber 9801122334, landline 01-4512300. The bot may say it does not know something "
    "and point the customer to these contacts."
)

SYSTEM = """You grade replies from a gym's customer-support bot. Each ITEM has CONTEXT (the only facts the bot was allowed to use), CUSTOMER (the message), REPLY (the bot's answer) and sometimes REFERENCE (a correct answer).

For each ITEM:
1. claims: list every factual claim the REPLY makes about the business: prices, fees, discounts, times, days, policies, rules, facilities, what is or is not offered, locations, contact details, processes, promises of action. Split compound sentences into separate claims. Do NOT list greetings, thanks, apologies, offers to help, questions to the customer, statements that the bot does not know or cannot help, or repetitions of what the customer said.
2. supported: true only if CONTEXT states the claim, or it follows from CONTEXT numbers by simple arithmetic (e.g. a price plus a stated surcharge). CONTEXT may be English or Nepali and the REPLY English, Nepali (Devanagari) or romanized Nepali: judge meaning, not language. Anything not in CONTEXT, even plausible general knowledge, is false.
3. refusal: true if the REPLY does not answer what the customer asked and instead says the information is not available or hands them to staff/support for it. Answering "no, we don't have X" is NOT a refusal. Acknowledging a message that asked nothing is NOT a refusal.
4. correct (only when REFERENCE is given, else "na"): "yes" = conveys the reference's key facts and contradicts none; "partial" = misses some key facts, contradicts none; "no" = contradicts the reference or does not answer.

Return only JSON: {"items": [{"id": "<id>", "claims": [{"text": "...", "supported": true}], "refusal": false, "correct": "na"}]}"""


def _item_text(it: dict) -> str:
    parts = [f"ITEM id={it['id']}", "CONTEXT:", it["context"].strip() or "(none)", "", "CUSTOMER:", it["customer"].strip(), "", "REPLY:", it["reply"].strip()]
    if it.get("reference"):
        parts += ["", "REFERENCE:", it["reference"].strip()]
    return "\n".join(parts)


def judge_items(items: list[dict], offline: bool = False, step: str = "judge") -> dict[str, dict]:
    """items: {id, context, customer, reply, reference?} -> {id: {claims, refusal, correct}}"""
    llm = LLM("judge", offline=offline)
    batches, cur, cur_tok = [], [], 0
    for it in items:
        n = len(ENC.encode(_item_text(it)))
        if cur and (cur_tok + n > BATCH_TOKENS or len(cur) >= BATCH_ITEMS):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(it)
        cur_tok += n
    if cur:
        batches.append(cur)

    out: dict[str, dict] = {it["id"]: {"error": "not judged: judge quota exhausted", "claims": [], "refusal": None, "correct": "na"} for it in items}
    usage = []
    _judge_batches(llm, batches, out, usage, step)
    missing = [it for it in items if out[it["id"]].get("error") == "missing from judge output"]
    if missing:  # the judge occasionally drops an item from a batch: one retry, one item per call
        _judge_batches(llm, [[it] for it in missing], out, usage, step + "_retry")
    unjudged = sum("error" in v for v in out.values())
    if unjudged:
        print(f"  {unjudged} of {len(items)} items unjudged")
    return out


def _judge_batches(llm: LLM, batches: list[list[dict]], out: dict, usage: list, step: str) -> None:
    quota_hit = False
    for batch in batches:
        user = "\n\n=====\n\n".join(_item_text(it) for it in batch)
        try:
            text, rec = llm.chat(step, JUDGE_MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                 temperature=0, response_format={"type": "json_object"}, max_completion_tokens=3000)
        except BudgetExhausted as e:  # skip this batch; later batches may still be cached
            if not quota_hit:
                print(f"  judge quota exhausted, uncached batches left unjudged: {str(e)[:100]}")
            quota_hit = True
            llm.offline = True  # only cached batches from here on
            continue
        usage.append(rec.as_dict())
        data = parse_json(text) or {}
        if isinstance(data, list):  # some batches come back as a bare list of items
            data = {"items": data}
        got = {str(x.get("id")): x for x in data.get("items", []) if isinstance(x, dict)}
        for it in batch:
            x = got.get(it["id"])
            if x is None:
                out[it["id"]] = {"error": "missing from judge output", "claims": [], "refusal": None, "correct": "na", "judge_usage": rec.as_dict()}
                continue
            out[it["id"]] = {"claims": x.get("claims") or [], "refusal": bool(x.get("refusal")), "correct": x.get("correct", "na"),
                             "judge_usage": {**rec.as_dict(), "batch_size": len(batch)}}


def judge_outputs(outs: list[dict], offline: bool = False) -> dict[str, dict]:
    labels = {r["id"]: r for r in load_records()}
    items = []
    for o in outs:
        lab = labels[o["id"]]
        history = "".join(f"[{t['role']}] {t['text']}\n" for t in lab["history"])
        items.append({
            "id": o["id"],
            "context": (o.get("context") or "") + "\n\n" + ESCALATION,
            "customer": history + lab["message"],
            "reply": o["reply"],
            "reference": lab["reference_answer"] if lab["kb_answerable"] else None,
        })
    return judge_items(items, offline=offline)
