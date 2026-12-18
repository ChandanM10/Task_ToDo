# engine__gpt-oss-20b__subset16

System `engine`, model `openai/gpt-oss-20b`, 16/16 messages, 16 judged.

## Lead capture (corrected labels)

| field | precision | recall | TP | FP | FN | wrong value |
|---|---|---|---|---|---|---|
| name | 1 | 1 | 2 | 0 | 0 | 0 |
| phone | 1 | 1 | 4 | 0 | 0 | 0 |
| preferred_branch | 1 | 1 | 5 | 0 | 0 | 0 |
| _deterministic:_ name P=1 R=1 ; phone P=1 R=1 ; preferred_branch P=1 R=1 | | | | | | |
| _llm_shadow:_ name P=– R=– ; phone P=1 R=1 ; preferred_branch P=1 R=0.5 | | | | | | |

Original labels: name P=1 R=1, phone P=1 R=0.8, preferred_branch P=1 R=1

## Answer quality (judge)

- correct_refusal_rate (kb_answerable=false): **1**
- false_refusal_rate (kb_answerable=true): **0**
- refusal_rate (no question asked): **0**
- correct_refusal_rate_original_labels: **1**
- items per state: {'True': 7, 'False': 5, 'None': 4}
- grounded_replies (all): **0.875**
- grounded_replies (non-refusals): **0.818**
- claim_support_rate: **0.902** (41 claims)
- answer correctness vs reference: {'partial': 1.0}

Refusals, exact (engine refusal text is a template, so status = what the customer saw; all messages, no judge):
- correct-refusal rate: **1**, false-refusal rate: **0**, refusal when nothing asked: **0**; n={'True': 7, 'False': 5, 'None': 4}; false refusals [], missed []

Unsupported claims:
- c022: The customer's name is Suman Thapa.
- c022: The customer's phone number is 9841234567.
- c022: The bot has noted the phone number.
- c050: Tapai ko number 9841234567 note gare

## Deterministic checks

- numeric grounding ok: **1** 
- script match: **1** {'en': 1.0, 'mixed': 1.0, 'ne_deva': 1.0, 'ne_latin': 1.0}
- language match (romanised Nepali gets romanised Nepali): **1**
- retrieval family recall (answerable): 1

## Calls, tokens, cost, latency

- provider calls: **12** total, **0.75** per message (max 1)
- tokens: 19718 total, 1232.4 per message
- cost: $0.00350 total, $0.000219 per message
- latency: mean **0.541s**, p95 **1.178s** (rate-limit waits excluded: 65.0s)
- mean reply length: 131 chars

| step | calls/msg | input tok | output tok | of which reasoning | cost USD | cost/msg USD | latency total s |
|---|---|---|---|---|---|---|---|
| generate | 0.75 | 18595 | 1123 | 265 | 0.003500 | 0.0002188 | 8.632 |
| guard | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.015 |
| retrieve | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.002 |
| template | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.0 |
| understand | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.005 |
