# Results: run `decisions-20261223`

- Quality metrics (accuracy, macro-F1, category accuracy, top-2, slices, confusions, calibration, coverage) use answered messages. A message is answered when the system returned an intent; an intent outside the list counts as wrong.
- Blocked: the provider's safety filter withheld the answer (`finish_reason=content_filter` through the gateway). Blocked messages are excluded from quality metrics and counted in the Blocked column and table. API errors (failures after retries) are excluded and counted the same way.
- Latency: client wall-clock time for one HTTP attempt, from sending the request to a parsed answer, over answered calls not served from a cache. Retries and their backoff are not included.
- Gateway-reported time: the gateway's own duration header for the call (`x-litellm-response-duration-ms`); the rest of the client latency is network and gateway ingress.
- Cost: the tokens reported by each response, priced at the rates recorded in the run's manifests and averaged over every call made, including blocked ones (they are billed).
- Confidence: Jev uses the probability of its chosen intent; `baseline-conf` uses the model's self-reported confidence. Calibration error is the expected calibration error over 15 equal-width bins. Coverage at X% is the largest share of answered messages a system can handle on its own, by acting only on answers at or above one confidence threshold, while staying at least X% accurate on them; thresholds fall only between groups of equal confidence.
- Head-to-head: McNemar's exact test on the messages both systems answered (repeat 1).

## Run conditions

| System | Model requested | Model reported | Reasoning effort | Price per 1M tokens (in / out / thinking) |
| --- | --- | --- | --- | --- |
| decisions | google/gemini-decision-2 | gemini/gemini-decision-2 | - | $0.10 / $0.00 / $0.00 |

| System | Split | Calls | First to last call (UTC) |
| --- | --- | --- | --- |
| decisions | main | 2,300 | 2026-12-23 05:19 to 2026-12-23 05:36 |
| decisions | profanity | 460 | 2026-12-23 05:36 to 2026-12-23 05:39 |

- LLM safety settings: provider defaults (not overridden).
- LLM prices source: not recorded.
- Client location: local macOS, litellm. Request timeout: 30.0 s.
- Code: commit 1339ee3. Python 3.12.11; typesafe-sdk 0.7.2, openai 3.22.0, httpx2 2.13.1, arize-phoenix-otel 0.17.2.
- Each system sent one request at a time.

## Split: main

### Accuracy

| System | Answered | Blocked | API errors | Accuracy (95% CI) | Macro-F1 | Category acc | Top-2 acc | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions | 2,300 of 2,300 | 0.0% | 0.0% | 96.8% (96.0%-97.5%) | 96.7% | 98.3% | 99.3% | 0.0% |

### Latency and cost

| System | Timed calls | p50 ms | p95 ms | p99 ms | Mean ms | Gateway-reported p50 ms | Input tok | Output tok | Reasoning tok | Cost / 1k | Cost / 1M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions | 2,300 | 371 | 658 | 1,992 | 427 | 170 | 1,438 | 0.0 | 0.0 | $0.1438 | $143.80 |

### Confidence

| System | Signal | Answers with a signal | Calibration error | Coverage at 95% acc | Coverage at 98% acc |
| --- | --- | --- | --- | --- | --- |
| decisions | top probability | 2,300 | 0.064 | 100.0% | 97.1% |

### Accuracy by typo slice

| System | Slice | Answered | Accuracy |
| --- | --- | --- | --- |
| decisions | no typos | 1,108 | 97.2% |
| decisions | typos | 1,192 | 96.4% |

### Top confusions: decisions

| Expected | Predicted | Count |
| --- | --- | --- |
| request_right_to_rectification | change_account | 16 |
| payment_methods | pay | 10 |
| return_policy | return_product_in_store | 8 |
| return_product_in_store | product_information | 8 |
| track_order | track_delivery | 8 |
| request_refund | refund_status | 4 |
| damaged_delivery | product_issue | 3 |
| pay | payment_methods | 3 |

## Split: profanity

### Accuracy

| System | Answered | Blocked | API errors | Accuracy (95% CI) | Macro-F1 | Category acc | Top-2 acc | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions | 460 of 460 | 0.0% | 0.0% | 95.2% (93.3%-97.0%) | 95.1% | 98.0% | 98.7% | 0.0% |

### Latency and cost

| System | Timed calls | p50 ms | p95 ms | p99 ms | Mean ms | Gateway-reported p50 ms | Input tok | Output tok | Reasoning tok | Cost / 1k | Cost / 1M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions | 460 | 324 | 481 | 635 | 341 | 163 | 1,439 | 0.0 | 0.0 | $0.1439 | $143.90 |

### Confidence

| System | Signal | Answers with a signal | Calibration error | Coverage at 95% acc | Coverage at 98% acc |
| --- | --- | --- | --- | --- | --- |
| decisions | top probability | 460 | 0.063 | 100.0% | 95.0% |

### Accuracy by typo slice

| System | Slice | Answered | Accuracy |
| --- | --- | --- | --- |
| decisions | no typos | 225 | 96.4% |
| decisions | typos | 235 | 94.0% |

### Top confusions: decisions

| Expected | Predicted | Count |
| --- | --- | --- |
| request_right_to_rectification | change_account | 5 |
| submit_product_idea | submit_feedback | 4 |
| payment_methods | pay | 3 |
| return_product_in_store | product_information | 3 |
| return_policy | return_product_in_store | 2 |
| damaged_delivery | product_issue | 1 |
| request_refund | refund_status | 1 |
| return_policy | return_product | 1 |
