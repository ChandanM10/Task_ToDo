# engine__gpt-oss-120b__all60

System `engine`, model `openai/gpt-oss-120b`, 60/60 messages, 48 judged.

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
- false_refusal_rate (kb_answerable=true): **0.029**
- refusal_rate (no question asked): **0**
- correct_refusal_rate_original_labels: **1**
- items per state: {'True': 34, 'False': 10, 'None': 4}
- grounded_replies (all): **0.875**
- grounded_replies (non-refusals): **0.865**
- claim_support_rate: **0.961** (153 claims)
- answer correctness vs reference: {'no': 0.059, 'partial': 0.706, 'yes': 0.235}

Unsupported claims:
- c001: The bot does not have the information about the monthly membership price.
- c010: The customer's phone number is 9841223344
- c022: The bot has noted the customer's phone number as 9841234567
- c031: जिम फ्लोर प्रयोग हप्ताको १०:००-१६:०० बीचको अफ-पीक समयमा मात्र गर्न सकिन्छ
- c043: Tapai ko number 9812345678 note gare
- c044: Aaitabar Thamel branch 05:00 bhandaa 21:30 samma khulcha

## Deterministic checks

- numeric grounding ok: **1** 
- script match: **1** {'en': 1.0, 'mixed': 1.0, 'ne_deva': 1.0, 'ne_latin': 1.0}
- language match (romanised Nepali gets romanised Nepali): **1**
- retrieval family recall (answerable): 0.975

## Calls, tokens, cost, latency

- provider calls: **54** total, **0.9** per message (max 1)
- tokens: 89552 total, 1492.5 per message
- cost: $0.03079 total, $0.000513 per message
- latency: mean **0.799s**, p95 **1.555s** (rate-limit waits excluded: 509.0s)
- mean reply length: 142 chars

| step | calls/msg | input tok | output tok | of which reasoning | cost USD | cost/msg USD | latency total s |
|---|---|---|---|---|---|---|---|
| generate | 0.9 | 83075 | 6477 | 2463 | 0.030788 | 0.0005131 | 47.862 |
| guard | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.055 |
| retrieve | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.006 |
| template | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.0 |
| understand | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.013 |
