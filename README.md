# Pulse Fitness Nepal: a multilingual support bot on a budget

My submission for the AI engineer take-home. The bot answers customer questions from a
25-document knowledge base and captures leads (name, phone, preferred branch). Customers write in
English, Nepali in Devanagari and romanised Nepali, often mixed in one message. It replaces
`baseline.py`, which made 4 to 5 model calls per message.

**Start with [NOTES.md](NOTES.md)**: the decisions, what runs without a model and the numbers that
justify it, the errors I found in the labelled data, and the limits.

## Results

Both systems were measured with the same harness. The head-to-head uses the same 16 messages and
the same model (gpt-oss-20b); the last column is the production setup (gpt-oss-120b) on all 60.
Full tables: [results/COMPARISON.md](results/COMPARISON.md).

| | baseline | engine, 20b | engine, 120b, all 60 |
|---|---|---|---|
| model calls per message | 4.44 | **0.75** | 0.90 |
| cost per 1,000 messages | $1.07 | **$0.22** | $0.51 |
| latency p95 | 7.2 s | **1.2 s** | 1.6 s |
| lead precision / recall, every field | phone P 0.80 | **1.00 / 1.00** | **1.00 / 1.00** |
| unanswerable questions refused / answerable ones refused | 60% / 14% | **100% / 0%** | **100% / 0%** |
| replies grounded in the knowledge base (validated judge) | 63% | 88% | 92% |
| reply in the customer's script | 69% | **100%** | **100%** |

## How it works

Each message gets at most one model call:

1. **Understand** (code): language and script, lead fields, and whether a question was asked.
   Phones are read from Devanagari digits, number words and separators; the business's own
   numbers are rejected.
2. **Nothing asked?** A templated acknowledgement; no model call.
3. **Retrieve** (code): BM25 over the knowledge base, with romanised-spelling folding, a
   Nepali–English lexicon and loanword matching.
4. **Answer**: one JSON call, `{status, reply}`, grounded in the retrieved sections only.
5. **Guard** (code): numbers must come from the context and the script must match, with one retry.
   When the model says `not_in_kb`, the customer gets a fixed refusal, never improvised text.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
make demo                               # the bot on 8 test-set messages, no key needed
python demo.py "sauna thamel ma cha?"   # your own message: a live call, needs a key
make eval                               # the whole evaluation, one command
make test                               # 43 unit tests for the deterministic steps
```

`make eval` runs the label audit, retrieval eval, judge validation, the three runs, the
comparison and the judge spot-check. It replays recorded provider responses from
`results/cache/`, so it is free and needs no key; it only calls the provider for something not
recorded (after a prompt change, say). `make eval-offline` never calls it. For live calls,
`cp .env.example .env` and add a Groq key.

## What's where

```
engine/        the bot: text.py (language), leads.py, retrieval.py + lexicon.py, guards.py, llm.py, engine.py
eval/          the harness: run.py, metrics.py, judge.py, validate_judge.py, audit_labels.py,
               retrieval_eval.py, spotcheck.py, compare.py, label_corrections.json
results/       committed eval output: COMPARISON.md, runs/<system>__<model>__<set>/,
               judge_validation.md, judge_spotcheck.md, label_audit.md, retrieval_eval.md, cache/
tests/         unit tests, written from cases outside the eval set
demo.py        try the bot
baseline.py, conversations.jsonl, kb/, business_profile.json   provided with the task, unchanged
```
