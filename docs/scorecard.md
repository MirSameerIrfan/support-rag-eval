# Baseline scorecard

These are tuning set results, used for choosing settings. The published numbers will come from the final test set, which hasn't been run.

## Answers, graded by hand

| | Score | Likely range | Answers |
| --- | --- | --- | --- |
| Fully correct | 77% | 59% to 88% | 23 of 30 |
| Partly correct, something important missing | 20% | 10% to 37% | 6 of 30 |
| Incorrect | 3% | 1% to 17% | 1 of 30 |
| Admits it when the articles have no answer | 70% | 48% to 85% | 14 of 20 |

## Search, over all answerable questions

| | Score | Likely range | Questions |
| --- | --- | --- | --- |
| A needed article in the top 5 | 59% | 52% to 66% | 118 of 200 |
| A needed article in the top 10 | 80% | 74% to 85% | 160 of 200 |
| Every needed article in the top 10 | 74% | 67% to 79% | 147 of 200 |

## Speed and cost

- Typical answer (p50): 4.8 seconds. Slow answer (p95): 7.2 seconds.
- List price: $8 per 1,000 answers.
- Google's support score averages 0.68, but it doesn't reliably separate good answers from bad ones.

## Notes

- Correctness comes from 30 questions picked at random, in the same search-result mix as all 200.
- Five of the 20 refusal answers come from an earlier run with the same settings.
- The automatic judges haven't passed their test yet: see `eval/results/grader_test.json`.
