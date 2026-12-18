# NOTES

**Run it:** `make eval`: label audit, retrieval eval, judge validation, 3 runs, `results/COMPARISON.md`,
judge spot-check. It replays provider responses from `results/cache/` (free, no key);
`make eval-offline` never calls the provider; `make test` runs 43 unit tests. The harness and baseline run were committed before the engine.

## Result: same harness; same 16 messages and model (gpt-oss-20b); then the production config on all 60

| | baseline 20b | engine 20b | engine 120b, all 60 |
|---|---|---|---|
| provider calls / message (max) | 4.44 (5) | **0.75** (1) | 0.90 (1) |
| cost per 1,000 messages | $1.07 | **$0.22** | $0.51 |
| latency mean / p95 | 4.1 / 7.2 s | **0.54 / 1.18 s** | 0.83 / 1.61 s |
| lead P / R, every field | phone P 0.8 | **1 / 1** | **1 / 1** |
| correct refusal / false refusal / refused a non-question | 0.60 / 0.14 / 0.25 | **1 / 0 / 0** | 14/14, 0/40, 0/6 |
| grounded replies, judge (after my manual check) | 0.63 (0.56) | 0.88 (1.00) | 0.92 (0.97), 39 judged |
| script / strict language match | 0.69 / 0.69 | **1 / 1** | 60/60 |

## Decisions

1. **At most one model call per message.** Understand (code), then a template if nothing was asked,
   BM25 retrieval (code), one JSON call `{status, reply}`, and a guard (code, one retry allowed).
   On `not_in_kb` the customer gets a **fixed refusal template**, never model text.
2. **gpt-oss-120b, reasoning_effort=low.** On the same 16 messages it costs 2× the 20b ($0.44 vs $0.22 per 1k)
   for claim support 0.97 vs 0.90, and 2/4 answers fully correct vs 0/7. Too few to be sure; both are far cheaper than the baseline.

## What I deliberately did not use a model for

| step | instead | result | the model version |
|---|---|---|---|
| lead extraction | regex, digit words (3 scripts), profile phone rules, reject business numbers, echoes, order ids; branch gazetteer | P = R = 1.0, all fields | baseline LLM phone P 0.8 (took `1234567890`); 120b in the same call (logged, unused): name R 0.67, branch R 0.31 |
| language / script | Devanagari share + romanised-Nepali marker words | 60/60 | baseline: 1 call/msg, still 31% wrong script |
| retrieval | BM25 + Nepali docs folded in, spelling folding, postpositions, 87-group EN/NE lexicon, consonant skeletons (सौना ≈ sauna) | recall@4 0.97 (ne_deva 1.0, ne_latin 1.0); held-out 0.98 (ne_deva 0.91) | baseline keyword overlap@5: 0.73 (ne_deva 0.50); held-out 0.82 (0.43) |
| non-questions (6/60) | template | 0 calls, 0 refusals | baseline refused 25% |
| refusal wording | template on `not_in_kb` | 14/14, 0/40 false | baseline invented a phone, email, website |
| shorten + translate | dropped; the one call answers in the target script | script 60/60 | 1.44 calls/msg, **53% of baseline cost** |
| numbers | guard: in context/customer text or arithmetic of them | numeric grounding 1.0 | fired 0/66 calls; passes 3.4% of random prices: insurance |

Held-out = 83 synthetic queries made after the lexicon froze, never tuned on. No embeddings tried: the claim is
"recall ≥ 0.9 in every language at 0 calls", not "beats embeddings".

## Can you trust the numbers

- **The judge** (qwen3.8-27b, another family) checks each claim against the *retrieved* context, the message and
  the profile. Validated on 41 references, 19 perturbed references and 6 refusals: **66/66**, incl. the bad references below.
- **On real outputs** I read all 27 flagged claims and 25 random passed ones: 20/27 flags right (the 7 wrong were the
  bot echoing the customer's own details), 24/25 passes right (`results/judge_spotcheck.md`).
- **No judge** for leads, exact refusals, script, numbers, calls, per-step tokens and cost (Groq list price, 2026-12-18).

## Errors in the labelled data

Found by `eval/audit_labels.py` (rules over all labels, after my extractor disagreed with c009) and, independently, judge
validation. The harness applies `eval/label_corrections.json`; reports also show original-label numbers.
- **c009** "Order id 7781920334" is labelled as a phone. It is an order id, and 77 is not a mobile prefix → null.
- **c030** "days left on PF-20481" is labelled answerable with "42 days" and no doc. It is account-specific → unanswerable.
- **c041** says Plus is NPR 4,500; the KB says 5,200. Since 4,500 = 3,500 + 1,000, a lenient arithmetic check misses it.
- **c059** closes all of Dashain; the KB closes the first day only, with Sunday hours for the rest. Minor: c016 cites doc 24 for a fee that is in doc 04.

## Requirements I think are wrong

- "Normalise phones to 10 digits" contradicts the profile: Kathmandu landlines are 01 + 7 = 9 digits. I keep 9.
- "Script match" passes an English reply to romanised Nepali (both Latin), so I also report strict language match.
- Groundedness alone rewards refusing everything; report it next to false refusals and correctness.
- Doc-level recall hides section misses (c028 got the pricing doc, not its plan table): I added section labels.

## Limits of this evaluation

- **Free tier** (100 requests, 200K tokens per model per day): the baseline needs ~270 calls for all 60, so it ran
  on 16 chosen to over-sample hard cases (7 answerable, 5 not, 4 no question); one message = 6 points. The judge ran
  out of tokens: 39/60 of the full run judged, the rest shown as unjudged. `make eval` resumes once the quota resets.
- The baseline as written gave 2/16 empty replies (gpt-oss spent the shorten step's 2,048 tokens reasoning).
- **Fixed after seeing the eval set:** c028, c024, c001, c044. First pass: 0.029 false refusals, 0.875 grounded
  (`report_first_pass.md`). Language and intent rules were tuned on these 60 too; held-out evidence is the synthetic set and unit tests.

## Where it breaks

- **Terse answers:** the judge marks 19/26 answers "partial". They are correct but drop conditions (sauna is
  Premium-only; PT packages). I had no quota left to test a prompt fix.
- **Names need a cue** ("my name is", "mero naam … ho"): "This is Ram Shrestha" gives none.
- **The guard only checks numbers:** c031 dropped "weekdays"; only the judge caught it.
- **The lexicon is hand-written:** weakest slice is held-out Devanagari (0.91). A KB change means re-checking it and
  regenerating synthetic queries (one-off, outside the budget: 12 calls, ≈ $0.008).

## With another week

A/B a "keep the conditions" prompt; fix Devanagari branch spellings in code (3/12 misspelt). Full baseline and
judging on a paid tier, 3 seeds. Hybrid retrieval; lexicon from EN/NE doc pairs; give the judge the lead.
