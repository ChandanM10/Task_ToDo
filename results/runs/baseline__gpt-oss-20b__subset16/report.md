# baseline__gpt-oss-20b__subset16

System `baseline`, model `openai/gpt-oss-20b`, 16/16 messages, 16 judged.

## Lead capture (corrected labels)

| field | precision | recall | TP | FP | FN | wrong value |
|---|---|---|---|---|---|---|
| name | 1 | 1 | 2 | 0 | 0 | 0 |
| phone | 0.8 | 1 | 4 | 1 | 0 | 0 |
| preferred_branch | 1 | 1 | 5 | 0 | 0 | 0 |

Errors: c060: got '1234567890', label null

Original labels: name P=1 R=1, phone P=0.8 R=0.8, preferred_branch P=1 R=1

## Answer quality (judge)

- correct_refusal_rate (kb_answerable=false): **0.6**
- false_refusal_rate (kb_answerable=true): **0.143**
- refusal_rate (no question asked): **0.25**
- correct_refusal_rate_original_labels: **0.6**
- items per state: {'True': 7, 'False': 5, 'None': 4}
- grounded_replies (all): **0.625**
- grounded_replies (non-refusals): **0.636**
- claim_support_rate: **0.683** (63 claims)
- answer correctness vs reference: {'no': 0.429, 'partial': 0.286, 'yes': 0.286}

Unsupported claims:
- c002: Premium base price is NPR 5,500 per month
- c002: Total cost is NPR 6,000 per month
- c009: The bot will check order 7781920334
- c009: Proof of payment is required for verification
- c009: Full name is required for verification
- c009: Branch selection (Thamel, Baluwatar, Jhamsikhel) is required for verification
- c009: Date, time, and method of online payment are required for verification
- c009: The bot will activate the membership once verified
- c009: The bot will email login details
- c022: There is no phone service available (the bot cannot make phone calls).
- c022: The customer can get information from the current chat interface.
- c022: Additional support is available via support@pulsefitnessnepal.com.
- c022: Additional support is available via a website form.
- c041: प्रिमियम योजनाको मूल्य सूचीबद्ध छैन।
- c058: Customers can book via a website or app form.
- c058: The gym will call to confirm the time.
- c059: Specific information about Dashain holiday hours is not currently available.
- c059: The phone number is +91-941-941-0000.
- c059: The email address is support@pulsefitnessnepal.com.
- c059: The website is www.pulsefitnessnepal.com.

## Deterministic checks

- numeric grounding ok: **0.938** — c059: ['941']
- script match: **0.688** {'en': 1.0, 'mixed': 1.0, 'ne_deva': 0.75, 'ne_latin': 0.0}
- language match (romanised Nepali gets romanised Nepali): **0.688**
- retrieval family recall (answerable): 0.857

## Calls, tokens, cost, latency

- provider calls: **71** total, **4.438** per message (max 5)
- tokens: 63938 total, 3996.1 per message
- cost: $0.01704 total, $0.001065 per message
- latency: mean **4.144s**, p95 **7.156s** (rate-limit waits excluded: 430.0s)
- mean reply length: 189 chars

| step | calls/msg | input tok | output tok | of which reasoning | cost USD | cost/msg USD | latency total s |
|---|---|---|---|---|---|---|---|
| extract | 1.0 | 2562 | 2216 | 1776 | 0.001233 | 0.0000771 | 9.35 |
| language_detect | 1.0 | 1800 | 1746 | 1563 | 0.000935 | 0.0000584 | 7.807 |
| local_code | 0.0 | 0 | 0 | 0 | 0.000000 | 0.0000000 | 0.0 |
| reply | 1.0 | 18169 | 7874 | 3826 | 0.005923 | 0.0003702 | 16.137 |
| shorten | 0.688 | 4785 | 12853 | 11929 | 0.005441 | 0.0003400 | 18.761 |
| translate | 0.75 | 4127 | 7806 | 4457 | 0.003512 | 0.0002195 | 14.25 |
