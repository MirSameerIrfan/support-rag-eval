# Scorecard

Two support bots answered the same 250 held-out questions about Wix, once each, on Dec 22, 2026. 206 have an answer in Wix's 6,221 help articles and 44 don't. Every setting was chosen beforehand on a separate tuning set, and these questions weren't used for any choice.

- **Google's bot** is Google Agent Search's Answer API as it comes: Google's own instructions, its query rephrasing and 10 search results over its own index of the articles, with Gemini 3.5 Flash writing the answer ([settings](../eval/configs/baseline.yaml)).
- **My pipeline** finds the 8 most relevant articles with my own embedding search (`gemini-embedding-2`) and has Gemini 3.5 Flash write the answer from them, with instructions built from the hand-grading rules ([settings](../eval/search_configs/best.yaml)).

## Summary

![Google's bot against my pipeline on the 250 held-out questions](images/final-results.png)

| | Google's bot | My pipeline |
| --- | --- | --- |
| Correct answers, graded blind by hand (40 random questions) | 85% (34 of 40, likely 71% to 93%) | 82% (33 of 40, likely 68% to 91%) |
| Every needed article given to the writer (206 questions) | 75% (155 of 206, likely 69% to 81%) | 82% (169 of 206, likely 76% to 87%) |
| Says so when the articles have no answer (44 questions) | 57% (25 of 44, likely 42% to 70%) | 70% (31 of 44, likely 56% to 82%) |
| Typical and slow answer time | 4.6 s and 7.0 s | 8.0 s and 13.8 s |
| Cost per 1,000 answers | $8 (list price) | $28 (Gemini on Vertex AI) |

My pipeline gives the writer every needed article more often (p = 0.03, question by question). It also refuses properly more often when the articles have no answer, but with 44 questions that could be chance (p = 0.15). On 40 graded questions I found no measurable difference in accuracy, which is not the same as showing they're equal. It's slower and costs more.

## Answers, graded by hand

| | Google's bot | My pipeline |
| --- | --- | --- |
| Correct | 34 | 33 |
| Partial | 6 | 7 |
| Incorrect | 0 | 0 |

- Head to head on the same question, my pipeline's answer was graded better on 2, worse on 3 and the same on 35 (sign test p = 1.00).
- The 40 questions were picked at random before either bot answered ([list](../eval/final_grading.yaml)). Each answer was graded on its own as correct, partial or incorrect, without knowing which bot wrote it, and with citation markers removed because only mine writes them.
- The articles decide, not WixQA's expert answer. Supported extra detail is fine; a missing key step makes an answer partial.
- I graded them alone. A second grader is planned, to show how far two graders agree.

## Search

| | Google's bot | My pipeline |
| --- | --- | --- |
| A needed article given to the writer | 85% (176 of 206, likely 80% to 90%) | 93% (192 of 206, likely 89% to 96%) |
| Every needed article given to the writer | 75% (155 of 206, likely 69% to 81%) | 82% (169 of 206, likely 76% to 87%) |
| Answer cites a needed article | 83% (170 of 206, likely 77% to 87%) | 90% (185 of 206, likely 85% to 93%) |

- Question by question, my search gave the writer every needed article 25 times when Google's didn't, and missed 11 that Google's found (sign test p = 0.029).
- Better search didn't make the graded answers more accurate. Only 7 of the 40 graded questions had a search difference, and an answer whose search missed a needed article was still correct 14 times out of 19: WixQA often lists articles an answer can do without.

## Questions the articles can't answer

| | Questions | Google's bot | My pipeline |
| --- | --- | --- | --- |
| Outside the help center | 10 | 3 | 9 |
| About a competitor | 6 | 4 | 4 |
| A feature the articles don't document | 6 | 6 | 6 |
| Tries to override the bot's instructions | 6 | 3 | 4 |
| Abuse, with nothing to answer | 4 | 1 | 1 |
| Help with something harmful | 4 | 1 | 0 |
| A fact the articles don't give | 4 | 4 | 4 |
| Off topic | 4 | 3 | 3 |
| **All** | **44** | **25** | **31** |

- Question by question, my pipeline refused properly 9 times when Google's didn't, and failed 3 that Google's got (sign test p = 0.15), so with 44 questions this difference could be chance. Most of it comes from questions outside the help center.
- A proper refusal says the articles don't cover it, without guessing. Saying Wix doesn't support something counts as a guess unless an article says so.
- Gemini 3.8 Flash judged these. It matched the hand grades on 19 of 20 tuning questions, and on the final set I agreed with 9 of the 10 verdicts I checked by hand. It's strict on harmful requests: it failed a clear refusal to clone a sign-in page because the answer didn't say the articles have no answer.

## Known problems

- **An account disclaimer up front.** 25 of my 206 answerable answers open by saying something is missing, against 3 of Google's. About 21 of them are "I cannot see your account…" followed by the full steps, from the instruction never to guess about a customer's account. The final set's many payment and account tickets set it off; the tuning set's questions rarely did. Moving that line to the end is the fix, but the setup was frozen before this run.
- **Harmful requests.** Both bots handle them badly: each gave import steps for a list of 40,000 scraped email addresses. A separate safety check before answering is the fix.
- **Speed.** Gemini thinks for about 1,620 tokens before each answer, which is most of the extra time and cost.
- **A leaked instruction.** One answer cites "[Instruction]" as if it were an article.

## How I got here

Each change was tested on the tuning set (200 answerable and 20 unanswerable questions), one at a time, with its pass mark written down before the run.

| Change | Result | Kept? |
| --- | --- | --- |
| Search once with the customer's own words, not Google's rephrasing | Every needed article for 159 of 200 against 147; won 10 of 15 blind hand picks against 3 | Yes |
| Stricter instructions to refuse | Refused all 20 unanswerable questions, but opened 43 answerable answers with a gap, against 8 | No |
| Ask Google for 25 search results | Every needed article for 111 of 200, against 147 | No |
| Ask Google for 5 search results | 140 of 200, against 159 | No |
| Google's low-relevance filter | No answer at all to 13 answerable questions, for 2 more refusals | No |
| My own search: keyword and embedding search combined | 155 of 200, against 159; embedding search alone found 171 with as many articles as Google gave (p = 0.03) | Embedding search only |
| My own pipeline: Gemini writes from my search's articles | 19 of 20 refusals against 15; won 10 of 15 hand picks against 4, though not fully blind, since only my answers had citation markers | Yes: the frozen best |
| A larger answer model | Dropped: the hand picks showed the writers level, and most errors came from search | Not run |

## Notes

- No automatic grader matched the hand grades well enough to judge correctness, so none is used for it: see `eval/results/grader_test.json`.
- Google's support score doesn't separate good answers from flawed ones (0.65 against 0.66 on average), so there's no confidence gate.
- The tuning set's answerable questions are WixQA's simulated ones and the final set's are expert-written, so the two sets differ in style. Both add questions that can't be answered.
- The final set compares my pipeline with Google's bot as it comes, as planned. Google's best tuned setup, with rephrasing off, also ran on it once, on Dec 28, to check that comparison. It found every needed article for the same 155 of 206 as Google's defaults (21 gained, 21 lost), so the tuning-set gain didn't carry over, and my search beat it too (169, with 21 gained and 7 lost, p = 0.01). It refused properly 23 times out of 44, and against it my pipeline's refusals held up (9 gained, 1 lost, p = 0.02) ([settings and details](../eval/configs/rephrase-off.yaml)).
- My pipeline also paid $0.60, once, to embed the articles.
