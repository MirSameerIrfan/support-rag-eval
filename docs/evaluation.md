# How I evaluated it

A support bot fails in two ways that matter: it gives a wrong or incomplete answer, or it makes something up when the help center has no answer. This page explains how I measured both, how I checked that the measurements could be trusted, and where they still fall short. The results themselves are in the [scorecard](scorecard.md).

| Question | What I did |
| --- | --- |
| What do I test on? | A tuning set for every decision and a held-out set used once, both with questions the articles can't answer, by category |
| What counts as right? | My own blind grades against the articles, with written rules |
| Can a model grade instead? | I tested model judges against my grades before using any. Only one passed, for refusals |
| Did search find what the answer needs? | Two search measures, because one hides half-answered questions |
| Is a difference real? | Question-by-question sign tests, ranges for small samples, and measured run-to-run noise |
| Was the comparison fair? | Pass marks written before each run, one change at a time, and the competitor tested at its best |
| Why did an answer fail? | Each flawed answer traced to search or to writing |

## 1. Test sets

- **Two sets, kept apart.** 220 tuning questions decide everything. 250 held-out questions were run once at the end, after every choice was made ([`eval/build_sets.py`](../eval/build_sets.py)). No question is in both.
- **Questions the articles can't answer.** A bot that never refuses looks good on answerable questions, so both sets include ones it should decline. The held-out set has 44, in eight categories: outside the help center, competitors, features and facts the articles don't document, off-topic, abuse, harmful requests, and attempts to override the bot's instructions. I report refusals by category, because declining abuse is much easier than admitting the articles fall short.
- **30 of my own.** Before adding each one ([`eval/own_unanswerable.yaml`](../eval/own_unanswerable.yaml)), I read the closest articles, because a feature that's never named can still have an answer, such as Zapier for an app the articles don't list.
- **A known difference.** The tuning set's answerable questions are WixQA's simulated ones and the held-out set's are written by experts: longer (median 18 words against 12) and twice as likely to need several articles. That difference later explained a result (section 5).

## 2. Ground truth: my own blind grades

- I graded 160 answers as correct, partial or incorrect, each with a written reason ([`eval/hand_grades.jsonl`](../eval/hand_grades.jsonl)). The headline comparison is 40 held-out questions picked at random before either bot answered ([list](../eval/final_grading.yaml)). Both bots' answers were graded without knowing which bot wrote them.
- **The articles decide, not the dataset's expert answer.** Some expert answers contradict their own article.
- **Supported extra detail is fine; a missing key step makes an answer partial.**
- **"The articles don't mention it" is a correct refusal. "Wix doesn't support it" is a guess,** unless an article says so.
- Only batches picked at random give accuracy numbers. The others were chosen to study failures, so they'd overstate how often the bot fails.

## 3. Testing the judges before trusting them

A model that grades answers is cheap, but only useful if it agrees with a careful human. I set the bar before each test and tested on grades the judge hadn't been tuned on ([`eval/compare_graders.py`](../eval/compare_graders.py), [results](../eval/results/grader_test.json)).

- **Correctness.** The bar: catch 75% of the answers I'd marked flawed, and wrongly fail at most 15% of the good ones. My first judge passed 10 of 13 flawed answers, because it checked whether claims were true, not whether a step was missing. A redesigned judge writes its checklist from the articles before seeing the answer, then has to quote the answer for every item it ticks. Gemini 3.8 Flash then caught 6 of 7 flawed answers but wrongly failed 4 of 23 good ones (17%), just over the bar. Gemini 3.1 Pro wrongly failed 39%, and two Gemini 4 models were stricter still. Stronger models wrote pickier checklists, so the checklist was the problem, not the model. **No correctness judge passed, so every accuracy number comes from my own grades.**
- **Refusals.** Gemini 3.8 Flash matched 19 of my 20 verdicts on tuning questions, and 9 of the 10 I checked on the held-out set. It's the only judge I use.
- **Picking the better of two answers.** The bar: match 11 of my 15 blind picks, with the opposite winner at most once. Four Gemini models matched 7 to 9, and three Claude setups failed too. The closest was given written standards taken from my own reasons: it matched 26 of 30 picks but chose the opposite winner 3 times, against a bar of 2. They rewarded answers that admit a gap, where I preferred the one with a step to try.
- **The judge's own noise.** One judge called one answer correct and another partial with identical checklist marks, so I read the answers that changed before believing a difference of a few.

## 4. Search measures that don't hide half-answers

- **Any needed article found (hit@k) and every needed article found (all@k)** ([`eval/metrics.py`](../eval/metrics.py)). On questions that need two or three articles, keyword search found at least one for 78% but all of them for only 37%. A single number would have hidden that.
- **The search measure is free and tracks what I prefer.** Where only one setup's search found every needed article, I picked that setup's answer 12 times out of 14 in one experiment and 13 out of 13 in another. So search experiments are scored for free, and hand picks are saved for the final decision.
- **Measures I dropped.** Google's support score averaged 0.65 for correct answers and 0.66 for flawed ones, so it can't flag bad answers. Citation accuracy was 24%, mostly because the bot cites about 4 articles and the dataset usually lists 1. I report the share of answers citing at least one needed article instead.

## 5. Comparing two setups fairly

- **Blind pairs.** For each changed answer I saw both versions in random order, with neutral labels and the citation markers removed, since only my pipeline writes them ([`eval/compare_pairs.py`](../eval/compare_pairs.py), [picks](../eval/hand_picks.jsonl)). One early sheet still had the markers, and I report that.
- **The competitor at its best.** My final test first compared my tuned pipeline with Google's bot as it comes. On the tuning set, one setting had lifted Google's search from 147 to 159 of 200, so I ran that tuned setup once on the held-out set too, with the reading of each outcome written down first. It found the same 155 of 206 as Google's defaults: it gained on questions needing one article and lost on those needing several, which are twice as common there. My search beat it as well, 169 to 155 ([details](../eval/configs/rephrase-off.yaml)).

## 6. Is a difference real?

- **Measure the noise first.** I ran Google's baseline twice: every needed article found for 147, then 148 of 200, with 7 questions changing. So I judge an experiment by the questions it gained and lost, not by the totals.
- **Sign test on gained and lost questions.** 19 gained against 7 lost is unlikely to be chance (p = 0.03); 18 against 10 could be (p = 0.19).
- **Ranges for small samples.** Every share in the scorecard has a 95% Wilson range. 34 correct out of 40 means "likely 71% to 93%".
- **Say what the data can't show.** My refusal advantage against Google's defaults (9 questions gained, 3 lost, p = 0.15) could be chance, and I say so. On accuracy I found no measurable difference on 40 questions, which isn't the same as showing the two are equal.

## 7. Writing the pass mark first

Every experiment changes one setting and records its pass mark in its config before it runs, then its result after, including the ones that failed ([`eval/configs/`](../eval/configs/), [`eval/search_configs/`](../eval/search_configs/)). Writing it first stops me from moving the goalposts. Some changes it stopped:

- **A stricter prompt scored 20 of 20 refusals and still failed.** On answerable questions it opened 43 answers with "the sources don't say", up from 8, and correct answers fell from 29 to 25 of 45 ([config](../eval/configs/strict-prompt.yaml)).
- **Asking for more search results made search worse:** 25 results instead of 10 dropped every-article search from 147 to 111 ([config](../eval/configs/results-25.yaml)).
- **Two rerankers made search worse,** including one I fine-tuned on Wix data ([details](optimization.md)).
- **Less thinking was 40% cheaper but not adopted.** It passed the cost, speed and refusal marks, but every check of answer quality leaned the other way, and my blind picks decide.

## 8. Finding where failures come from

I traced each of 26 flawed hand-graded answers to its cause, checking it against the text the bot was actually given, not the whole article ([`docs/failures.md`](failures.md)). 12 came from search and 14 from writing, and 3 of the 4 incorrect answers were search misses. That decided what to build next: my own search before a bigger writer model.

## 9. Cost and speed are part of the score

Each answer logs its tokens, cost and time. That showed thinking is 52% of my pipeline's cost and more than half its time, which pointed at the one setting worth testing ([details](optimization.md)). A setup that's more accurate but costs too much isn't a better setup.

## 10. A check on every change

Every pull request runs the tests and a search regression check ([`eval/search_check.py`](../eval/search_check.py)), which costs nothing. It rebuilds the articles from the pinned dataset and fails if:

- **the article pieces aren't exactly the ones that were embedded.** Otherwise a change to the cleaning code would leave the saved embeddings pointing at text that no longer exists, and nothing would notice.
- **search finds less than before** on the 200 answerable tuning questions. Both keyword search and my pipeline's own search run, the second from an 8-bit copy of its embeddings that finds the same 173 of 200 as the full one.

It can't notice a change in Google's models, because it never calls them. For that, every answer now records the model version Google says it came from.

## Limits, and what I'd add next

- **I graded alone, and I built one of the two bots.** Next: a second person grades 20 of the same answers blind, and I report how often we agree.
- **40 graded questions can only show large differences.** Smaller ones need more grading, or a judge that passes the bar.
- **The safety check passed its own test, which I wrote.** On the 26 held-out questions it stopped all 14 it should and none of the 12 lookalikes, and it stopped none of the 220 tuning questions ([`eval/search_configs/safety.yaml`](../eval/search_configs/safety.yaml)). I wrote the policy and the questions, so real attackers will do better than that. Next: questions from someone else.
- **Follow-up questions were tested on search only.** Rewritten to stand alone, 19 of 20 follow-ups found every needed article, as many as the original questions, against 12 as typed ([`eval/search_configs/follow-ups.yaml`](../eval/search_configs/follow-ups.yaml)). The answers to them haven't been graded.
- **Quality in production.** The demo counts answers that open with a gap, answers that cite nothing, questions the safety check stops, and thumbs up or down, without storing any question or answer text. The price is that a bad rating can't become a test question by itself. Next: the refusal rate.
