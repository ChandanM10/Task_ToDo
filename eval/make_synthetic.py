"""One-off: generate held-out customer queries from KB chunks, to test retrieval on text the
lexicon was not written against. Indexing-time cost, outside the per-message budget; rerun
whenever the KB changes (it is per tenant, minutes of work, ~6 calls for this KB).

    python -m eval.make_synthetic          # round 1 -> eval/synthetic_queries.jsonl
    python -m eval.make_synthetic 2        # round 2 -> eval/synthetic_queries_v2.jsonl

Round 1 was used for error analysis (it drove the loanword-skeleton fix in retrieval), so it
is no longer held out. Round 2 was generated after that fix and never used for tuning.
"""
from __future__ import annotations

import json
import sys

from engine.llm import LLM, parse_json
from engine.retrieval import Index
from eval.common import ROOT, write_jsonl

MODEL = "openai/gpt-oss-120b"
PROMPT = """You write realistic customer messages for testing a Nepali gym's support search.
For EACH document below write 4 short questions a customer might send whose answer is in that document:
1. romanized Nepali (Nepali typed in Latin letters, casual, e.g. "kati parcha", "milcha ki nai")
2. romanized Nepali with sloppy or unusual spelling (e.g. chha/cha/xa, khulxa, kaati, shakha/sakha)
3. Nepali in Devanagari
4. code-switched: Nepali and English words mixed in one sentence, any script
Do not copy phrases from the document; ask the way a customer would.
Return only JSON: {"queries": [{"doc": "<doc id>", "lang_mode": "ne_latin" | "ne_latin_sloppy" | "ne_deva" | "mixed", "query": "..."}]}

"""


ROUND2 = "\nThis is a second batch: ask about different details of each document than the most obvious one.\n"


def main() -> None:
    rnd = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    llm = LLM("synthetic")
    chunks = Index().chunks
    rows, spent = [], []
    for i in range(0, len(chunks), 4):
        batch = chunks[i: i + 4]
        docs = "\n\n".join(f"### DOCUMENT id={c.id}\n{c.text}" for c in batch)
        text, rec = llm.chat("synthetic_queries", MODEL, [{"role": "user", "content": PROMPT + (ROUND2 if rnd == 2 else "") + docs}],
                             temperature=0.7, response_format={"type": "json_object"}, reasoning_effort="low",
                             max_completion_tokens=3000)
        spent.append(rec.as_dict())
        ids = {c.id for c in batch}
        for q in (parse_json(text) or {}).get("queries", []):
            if isinstance(q, dict) and q.get("doc") in ids and q.get("query"):
                rows.append({"doc": q["doc"], "lang_mode": q.get("lang_mode", "?"), "query": q["query"]})
    name = "synthetic_queries.jsonl" if rnd == 1 else f"synthetic_queries_v{rnd}.jsonl"
    write_jsonl(ROOT / "eval" / name, rows)
    cost = sum(s["cost_usd"] for s in spent)
    print(f"{len(rows)} queries from {len(chunks)} chunks; {len(spent)} calls, "
          f"{sum(s['input_tokens'] + s['output_tokens'] for s in spent)} tokens, ${cost:.4f}")
    (ROOT / "results" / f"synthetic_generation_cost_round{rnd}.json").write_text(json.dumps({"calls": len(spent), "usd": cost, "records": spent}, indent=2))


if __name__ == "__main__":
    main()
