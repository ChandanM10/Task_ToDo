# engine__gpt-oss-120b__all60

System `engine`, model `openai/gpt-oss-120b`, 60/60 messages, 39 judged.

## Lead capture (corrected labels)

| field | precision | recall | TP | FP | FN | wrong value |
|---|---|---|---|---|---|---|
| name | 1 | 1 | 7 | 0 | 0 | 0 |
| phone | 1 | 1 | 7 | 0 | 0 | 0 |
| preferred_branch | 1 | 1 | 14 | 0 | 0 | 0 |
| _deterministic:_ name P=1 R=1 ; phone P=1 R=1 ; preferred_branch P=1 R=1 | | | | | | |
| _llm_shadow:_ name P=1 R=0.667 ; phone P=1 R=1 ; preferred_branch P=1 R=0.308 | | | | | | |

Original labels: name P=1 R=1, phone P=1 R=0.875, preferred_branch P=1 R=1

## Answer quality (judge)

- correct_refusal_rate (kb_answerable=false): **1**
- false_refusal_rate (kb_answerable=true): **0**
- refusal_rate (no question asked): **0**
- correct_refusal_rate_original_labels: **1**
- items per state: {'True': 26, 'False': 10, 'None': 3}
- grounded_replies (all): **0.923**
- grounded_replies (non-refusals): **0.897**
- claim_support_rate: **0.977** (129 claims)
- answer correctness vs reference: {'partial': 0.731, 'yes': 0.269}

Refusals, exact (engine refusal text is a template, so status = what the customer saw; all messages, no judge):
- correct-refusal rate: **1**, false-refusal rate: **0**, refusal when nothing asked: **0**; n={'True': 40, 'False': 14, 'None': 6}; false refusals [], missed []

Unsupported claims:
- c010: The customer's phone number is 9841223344
- c022: The bot has noted the customer's phone number as 9841234567
- c031: जिम फ्लोर प्रयोग हप्ताको १०:००-१६:०० बीचको अफ-पीक समयमा मात्र गर्न सकिन्छ

## Deterministic checks

- numeric grounding ok: **1** 
- script match: **1** {'en': 1.0, 'mixed': 1.0, 'ne_deva': 1.0, 'ne_latin': 1.0}
- language match (romanised Nepali gets romanised Nepali): **1**
- retrieval family recall (answerable): 0.975

## Calls, tokens, cost, latency

- provider calls: **54** total, **0.9** per message (max 1)
- tokens: 89880 total, 1498.0 per message
- cost: $0.03084 total, $0.000514 per message
- latency: mean **0.83s**, p95 **1.613s** (rate-limit waits excluded: 484.9s)
- mean reply length: 143 chars

| step | calls/msg | input tok | output tok | of which reasoning | cost USD | cost/msg USD | latency total s |
|---|---|---|---|---|---|---|---|
| generate | 0.9 | 83323 | 6557 | 2525 | 0.030843 | 0.0005140 | 49.767 |
| guard | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.04 |
| retrieve | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.006 |
| template | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.0 |
| understand | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.014 |
