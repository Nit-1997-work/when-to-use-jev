# Results: run `decisions-20261223`

- Ranking quality uses answered searches that have at least one Exact candidate. Gains follow the KDD Cup 2022 values: Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0. NDCG@k is the ranking's discounted gain over the top k divided by the best possible for that search. The gentle column uses Exact 1, Substitute 0.5, Complement 0.1, Irrelevant 0.
- Exact@1: the top product is an Exact match. Usable@1: Exact or Substitute. MRR: 1 / position of the first Exact product. `random` (the presented order) is the floor.
- An unusable answer (`invalid_output`) counts as answered and is ranked in presented order. Blocked searches (the provider's safety filter) and API errors are excluded and counted separately.
- Abstention: a system abstains by its own flag (Gemini listwise; label systems when no candidate is labeled Exact) or when its confidence that some candidate is Exact falls below the frozen threshold in data/rerank/thresholds.yaml (Jev systems).
- Latency: client wall-clock time for one search, from sending the request to a parsed ranking; for per-candidate systems, the whole parallel fan-out. One clean attempt; retries and backoff are not included. Cost: summed tokens priced at the rates recorded in the run's manifests.

## Run conditions

| System | Model requested | Model reported | Reasoning effort | Price per 1M tokens (in / out / thinking) |
| --- | --- | --- | --- | --- |
| decisions-score | google/gemini-decision-2 | gemini/gemini-decision-2 | - | $0.10 / $0.00 / $0.00 |
| decisions-pred-batch | google/gemini-decision-2 | gemini/gemini-decision-2 | - | $0.10 / $0.00 / $0.00 |
| decisions-pred-pair | google/gemini-decision-2 | gemini/gemini-decision-2 | - | $0.10 / $0.00 / $0.00 |
| decisions-choice | google/gemini-decision-2 | gemini/gemini-decision-2 | - | $0.10 / $0.00 / $0.00 |

| System | Split | Searches | First to last call (UTC) |
| --- | --- | --- | --- |
| decisions-score | main | 1,000 | 2026-12-23 05:47 to 2026-12-23 05:58 |
| decisions-score | nomatch | 300 | 2026-12-23 05:58 to 2026-12-23 06:01 |
| decisions-score | consistency | 300 | 2026-12-23 06:03 to 2026-12-23 06:07 |
| decisions-score | reversed | 100 | 2026-12-23 06:01 to 2026-12-23 06:02 |
| decisions-pred-batch | main | 1,000 | 2026-12-23 05:47 to 2026-12-23 05:55 |
| decisions-pred-batch | nomatch | 300 | 2026-12-23 05:55 to 2026-12-23 05:57 |
| decisions-pred-batch | consistency | 300 | 2026-12-23 05:58 to 2026-12-23 06:01 |
| decisions-pred-batch | reversed | 100 | 2026-12-23 05:57 to 2026-12-23 05:58 |
| decisions-pred-pair | main | 1,000 | 2026-12-23 05:59 to 2026-12-23 06:11 |
| decisions-pred-pair | nomatch | 300 | 2026-12-23 06:12 to 2026-12-23 06:14 |
| decisions-pred-pair | consistency | 300 | 2026-12-23 06:15 to 2026-12-23 06:19 |
| decisions-pred-pair | reversed | 100 | 2026-12-23 06:14 to 2026-12-23 06:15 |
| decisions-choice | main | 1,000 | 2026-12-23 05:47 to 2026-12-23 05:53 |
| decisions-choice | nomatch | 300 | 2026-12-23 05:53 to 2026-12-23 05:56 |
| decisions-choice | consistency | 300 | 2026-12-23 05:57 to 2026-12-23 05:59 |
| decisions-choice | reversed | 100 | 2026-12-23 05:56 to 2026-12-23 05:57 |

- LLM safety settings: provider defaults (not overridden).
- LLM prices source: not recorded.
- Client location: local macOS, litellm. Request timeout: 30.0 s.
- Code: commit eebab42. Python 3.12.11; typesafe-sdk 0.7.2, openai 3.22.0, httpx2 2.13.1, arize-phoenix-otel 0.17.2.
- Label definitions: data/rerank/labels.yaml, SHA-256 7b99d837...
- Abstention thresholds: data/rerank/thresholds.yaml, SHA-256 56881a6c....
- Each system re-ranked one search at a time. The systems' runs overlapped in time (see the windows above), so they shared the client machine and network.

## Split: main

### Ranking quality

| System | Searches | NDCG@3 (95% CI) | Exact@1 (95% CI) | Usable@1 | MRR | NDCG@10 | NDCG@3 gentle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 1,000 | 0.808 (0.792-0.825) | 82.8% (80.5%-85.2%) | 95.2% | 0.887 | 0.818 | 0.871 |
| decisions-pred-batch | 1,000 | 0.806 (0.788-0.822) | 82.0% (79.7%-84.5%) | 95.3% | 0.883 | 0.821 | 0.869 |
| decisions-pred-pair | 1,000 | 0.792 (0.775-0.810) | 80.5% (78.1%-82.9%) | 94.3% | 0.876 | 0.811 | 0.858 |
| decisions-choice | 1,000 | 0.804 (0.786-0.820) | 81.1% (78.6%-83.5%) | 93.6% | 0.881 | 0.816 | 0.863 |

### Ranking quality by slice

| System | Slice | Searches | NDCG@3 | Exact@1 |
| --- | --- | --- | --- | --- |
| decisions-score | all | 1,000 | 0.808 | 82.8% |
| decisions-score | general | 829 | 0.801 | 82.0% |
| decisions-score | grocery | 171 | 0.843 | 86.5% |
| decisions-score | hard (3 or fewer Exact) | 218 | 0.653 | 63.8% |
| decisions-score | negations | 81 | 0.754 | 80.2% |
| decisions-pred-batch | all | 1,000 | 0.806 | 82.0% |
| decisions-pred-batch | general | 829 | 0.799 | 81.3% |
| decisions-pred-batch | grocery | 171 | 0.837 | 85.4% |
| decisions-pred-batch | hard (3 or fewer Exact) | 218 | 0.646 | 63.3% |
| decisions-pred-batch | negations | 81 | 0.715 | 72.8% |
| decisions-pred-pair | all | 1,000 | 0.792 | 80.5% |
| decisions-pred-pair | general | 829 | 0.788 | 80.5% |
| decisions-pred-pair | grocery | 171 | 0.809 | 80.7% |
| decisions-pred-pair | hard (3 or fewer Exact) | 218 | 0.641 | 63.3% |
| decisions-pred-pair | negations | 81 | 0.749 | 82.7% |
| decisions-choice | all | 1,000 | 0.804 | 81.1% |
| decisions-choice | general | 829 | 0.798 | 80.3% |
| decisions-choice | grocery | 171 | 0.829 | 84.8% |
| decisions-choice | hard (3 or fewer Exact) | 218 | 0.658 | 63.3% |
| decisions-choice | negations | 81 | 0.732 | 77.8% |

### Latency and cost

| System | Timed searches | Calls / search | p50 ms | p95 ms | p99 ms | Mean ms | Input tok | Output tok | Reasoning tok | Cost / 1k searches | Cost / 1M searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 1,000 | 1.0 | 582 | 1,052 | 1,956 | 654 | 9,650 | 0.0 | 0.0 | $0.9650 | $964.95 |
| decisions-pred-batch | 1,000 | 1.0 | 406 | 822 | 1,275 | 470 | 4,600 | 0.0 | 0.0 | $0.4600 | $460.05 |
| decisions-pred-pair | 1,000 | 20.8 | 522 | 1,687 | 4,389 | 754 | 5,223 | 0.0 | 0.0 | $0.5223 | $522.31 |
| decisions-choice | 1,000 | 1.0 | 321 | 609 | 1,242 | 368 | 1,265 | 0.0 | 0.0 | $0.1265 | $126.49 |

### Reliability

| System | Answered | Blocked | API errors | Invalid | Invented ids | Duplicate ids | Missing ids | Blocked calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 1,000 of 1,000 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-batch | 1,000 of 1,000 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-pair | 1,000 of 1,000 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-choice | 1,000 of 1,000 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |

## Split: nomatch

### Latency and cost

| System | Timed searches | Calls / search | p50 ms | p95 ms | p99 ms | Mean ms | Input tok | Output tok | Reasoning tok | Cost / 1k searches | Cost / 1M searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 300 | 1.0 | 493 | 1,132 | 2,329 | 589 | 5,583 | 0.0 | 0.0 | $0.5583 | $558.33 |
| decisions-pred-batch | 300 | 1.0 | 346 | 678 | 872 | 395 | 2,668 | 0.0 | 0.0 | $0.2668 | $266.81 |
| decisions-pred-pair | 300 | 12.0 | 422 | 712 | 1,074 | 453 | 3,022 | 0.0 | 0.0 | $0.3022 | $302.24 |
| decisions-choice | 299 | 1.0 | 336 | 782 | 1,751 | 393 | 798 | 0.0 | 0.0 | $0.0796 | $79.57 |

### Reliability

| System | Answered | Blocked | API errors | Invalid | Invented ids | Duplicate ids | Missing ids | Blocked calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 300 of 300 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-batch | 300 of 300 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-pair | 300 of 300 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-choice | 299 of 300 | 0.0% | 0.3% | 0.0% | 0 | 0 | 0 | 0 |

## Split: consistency

### Ranking quality

| System | Searches | NDCG@3 (95% CI) | Exact@1 (95% CI) | Usable@1 | MRR | NDCG@10 | NDCG@3 gentle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 | 0.801 (0.746-0.854) | 81.0% (73.0%-88.0%) | 96.0% | 0.868 | 0.829 | 0.878 |
| decisions-pred-batch | 100 | 0.809 (0.756-0.858) | 80.0% (72.0%-87.0%) | 94.0% | 0.869 | 0.828 | 0.878 |
| decisions-pred-pair | 100 | 0.800 (0.750-0.847) | 81.0% (73.0%-88.0%) | 96.0% | 0.880 | 0.830 | 0.872 |
| decisions-choice | 100 | 0.792 (0.741-0.838) | 81.0% (74.0%-88.0%) | 93.0% | 0.877 | 0.825 | 0.863 |

### Latency and cost

| System | Timed searches | Calls / search | p50 ms | p95 ms | p99 ms | Mean ms | Input tok | Output tok | Reasoning tok | Cost / 1k searches | Cost / 1M searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 | 1.0 | 576 | 1,006 | 1,689 | 671 | 9,156 | 0.0 | 0.0 | $0.9156 | $915.57 |
| decisions-pred-batch | 100 | 1.0 | 364 | 670 | 1,019 | 418 | 4,381 | 0.0 | 0.0 | $0.4381 | $438.08 |
| decisions-pred-pair | 100 | 19.6 | 467 | 879 | 1,257 | 578 | 4,965 | 0.0 | 0.0 | $0.4965 | $496.54 |
| decisions-choice | 100 | 1.0 | 315 | 517 | 603 | 332 | 1,234 | 0.0 | 0.0 | $0.1234 | $123.36 |

### Reliability

| System | Answered | Blocked | API errors | Invalid | Invented ids | Duplicate ids | Missing ids | Blocked calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-batch | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-pair | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-choice | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |

## Split: reversed

### Ranking quality

| System | Searches | NDCG@3 (95% CI) | Exact@1 (95% CI) | Usable@1 | MRR | NDCG@10 | NDCG@3 gentle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 | 0.816 (0.760-0.871) | 84.0% (77.0%-91.0%) | 97.0% | 0.886 | 0.837 | 0.886 |
| decisions-pred-batch | 100 | 0.811 (0.754-0.864) | 82.0% (74.0%-89.0%) | 96.0% | 0.875 | 0.836 | 0.885 |
| decisions-pred-pair | 100 | 0.800 (0.750-0.847) | 81.0% (73.0%-88.0%) | 96.0% | 0.880 | 0.830 | 0.872 |
| decisions-choice | 100 | 0.802 (0.747-0.852) | 79.0% (71.0%-87.0%) | 93.0% | 0.870 | 0.826 | 0.871 |

### Latency and cost

| System | Timed searches | Calls / search | p50 ms | p95 ms | p99 ms | Mean ms | Input tok | Output tok | Reasoning tok | Cost / 1k searches | Cost / 1M searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 | 1.0 | 582 | 1,191 | 1,240 | 651 | 9,156 | 0.0 | 0.0 | $0.9156 | $915.57 |
| decisions-pred-batch | 100 | 1.0 | 366 | 575 | 649 | 393 | 4,381 | 0.0 | 0.0 | $0.4381 | $438.08 |
| decisions-pred-pair | 100 | 19.6 | 473 | 822 | 1,179 | 532 | 4,965 | 0.0 | 0.0 | $0.4965 | $496.54 |
| decisions-choice | 100 | 1.0 | 319 | 540 | 633 | 340 | 1,234 | 0.0 | 0.0 | $0.1234 | $123.36 |

### Reliability

| System | Answered | Blocked | API errors | Invalid | Invented ids | Duplicate ids | Missing ids | Blocked calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-batch | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-pred-pair | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |
| decisions-choice | 100 of 100 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 |

## Abstention: does the system notice when nothing matches?

| System | Splits | Threshold | Should abstain | Precision | Recall | F1 | False abstentions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decisions-score | main + nomatch | 0.662 | 300 of 1,300 | 46.6% | 65.7% | 54.5% | 22.6% |
| decisions-pred-batch | main + nomatch | 0.970 | 300 of 1,300 | 33.2% | 89.7% | 48.4% | 54.2% |
| decisions-pred-pair | main + nomatch | 0.959 | 300 of 1,300 | 36.0% | 85.0% | 50.6% | 45.3% |
| decisions-choice | main + nomatch | 0.925 | 299 of 1,299 | 41.5% | 79.6% | 54.6% | 33.5% |

## Label quality (systems that label each candidate)

| System | Candidates | Accuracy | Macro-F1 | Exact labeled Substitute | Substitute labeled Exact |
| --- | --- | --- | --- | --- | --- |
| decisions-score | 24,708 | 60.7% | 57.8% | 38.3% | 13.6% |

Confusion, decisions-score (rows: gold label; columns: predicted):

|  | E | S | C | I |
| --- | --- | --- | --- | --- |
| gold E | 5416 | 4010 | 283 | 759 |
| gold S | 1244 | 6495 | 150 | 1240 |
| gold C | 103 | 185 | 565 | 226 |
| gold I | 256 | 1040 | 213 | 2523 |

## Consistency

| System | Same #1 across repeats | Kendall's tau across repeats | Same #1 when order is reversed |
| --- | --- | --- | --- |
| decisions-score | 100.0% | 1.000 | 68.0% |
| decisions-pred-batch | 100.0% | 1.000 | 61.0% |
| decisions-pred-pair | 100.0% | 1.000 | 99.0% |
| decisions-choice | 100.0% | 1.000 | 67.0% |

## Calibration of Jev's P(exact)

| System | Candidates | Calibration error of P(exact) |
| --- | --- | --- |
| decisions-score | 24,708 | 0.153 |
| decisions-pred-batch | 24,708 | 0.167 |
| decisions-pred-pair | 24,708 | 0.167 |
