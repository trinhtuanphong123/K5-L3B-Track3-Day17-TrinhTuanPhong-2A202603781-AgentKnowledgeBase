# Benchmark results

25 questions · generator = MODEL_STRONG (`openai/gpt-4.1-mini`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.4 / 1.6 · fast 0.15 / 0.6

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 42% | 0% | 2.49 | 1.0 | 52 / 46 | 0.0001 | 0 |
| flat | 96% | 93% | 2.68 | 1.0 | 1000 / 85 | 0.0005 | 0 |
| agentic | 98% | 92% | 4.71 | 2.4 | 1984 / 117 | 0.0006 | 0 |
| wiki | 80% | 73% | 2.30 | 1.0 | 1749 / 79 | 0.0008 | 0 |
| graph | 92% | 77% | 2.24 | 1.0 | 2701 / 88 | 0.0012 | 0 |
| hybrid | 98% | 96% | 2.56 | 1.0 | 2880 / 90 | 0.0013 | 0 |
| global | 66% | 61% | 14.28 | 6.8 | 3358 / 176 | 0.0007 | 0 |
| global_hybrid | 98% | 93% | 15.14 | 7.0 | 4244 / 213 | 0.0011 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid | global | global_hybrid |
|---|---|---|---|---|---|---|---|---|
| aggregation (n=2) | 25% | 75% | 100% | 75% | 75% | 100% | 25% | 75% |
| conflict (n=1) | 0% | 50% | 50% | 100% | 50% | 50% | 100% | 100% |
| cross_component (n=3) | 83% | 100% | 100% | 100% | 83% | 100% | 50% | 100% |
| multi_hop (n=4) | 62% | 100% | 100% | 88% | 100% | 100% | 88% | 100% |
| single_hop (n=13) | 38% | 100% | 100% | 69% | 96% | 100% | 62% | 100% |
| unanswerable (n=2) | 0% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 122 | 193075 / 42970 | 655.5 | 0.0954 |
| graph | 100 | 109495 / 69926 | 1002.6 | 0.1557 |
| global | 77 | 82025 / 30758 | 455.1 | 0.082 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid | global | global_hybrid |
|---|---|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q02 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q04 | single_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q05 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 |
| q09 | cross_component | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q10 | cross_component | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.0 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 1.0 | 1.0 |
| q12 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 0.5 | 1.0 | 0.5 | 1.0 |
| q14 | cross_component | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.0 | 1.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q16 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| q17 | multi_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q18 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q19 | single_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q22 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 |
| q23 | multi_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 |
| q24 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
