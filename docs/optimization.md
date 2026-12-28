# Making my pipeline cheaper and faster

My pipeline costs $28 per 1,000 answers and takes 8.0 s typically. Google's bot costs $8 and takes 4.6 s. Accuracy came out level, so the extra cost and time only pay for better search and better refusals. This note works out where the money and time go, and which changes could close the gap without losing what my pipeline does better.

What I've tested so far, on the tuning set:

- **Less thinking is cheaper.** Turning Gemini's thinking down from MEDIUM to LOW made answers 40% cheaper ($24 to $15 per 1,000 on the same 80 questions) and almost twice as fast: 3.6 s typical against 6.5 s, and Google's 3.9 s on those questions. Refusals held. The catch is care: the answers got shorter, and every judge I tried and a fact check preferred the default (section 1). It's also still about twice Google's $8.
- **Reranking made search worse,** both with Google's ranking model and with an open-source one I fine-tuned on Wix data (sections 2b and 2c).

The estimates in each section come from my own run logs and Google's published prices, and each test's result follows its estimate.

## Where the money and time go now

These numbers come from the 250 answers my pipeline gave on the final test set (`eval/runs/best_final_1.jsonl`, run on Dec 22, 2026).

| Per answer | Average | Typical (median) | Slow (90th percentile) |
| --- | --- | --- | --- |
| Input tokens: instructions, 8 articles, question | 5,216 | 5,151 | 7,412 |
| Thinking tokens | 1,620 | 1,540 | 2,430 |
| Answer tokens | 604 | 585 | 1,028 |
| Cost | $0.0278 | $0.0274 | $0.0400 |
| Time, total | 8.5 s | 8.0 s | 12.7 s |
| Time to embed the question | 0.23 s | 0.19 s | 0.27 s |

Gemini 3.5 Flash charges $1.50 per million input tokens and $9.00 per million output tokens, and thinking is billed as output ([Vertex AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)). On the averages above, that splits the cost like this:

- **Thinking: $0.0146, 52%.** The model thinks for 1,620 tokens before writing a 604-token answer. Thinking is 73% of what it generates.
- **Reading the articles: $0.0078, 28%.**
- **Writing the answer: $0.0054, 20%.**
- **Embedding the question and searching: well under $0.0001.** The question is a few dozen tokens, embedding text costs about $0.20 per million tokens ([pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)), and the search itself is a matrix product on the server's own CPU.

For time, I fitted writing time against the tokens Gemini generated, across the 250 answers. It comes out at 1.7 s plus 3.0 ms per generated token (about 336 tokens a second; R² = 0.70). Input size made no difference: each extra 1,000 input tokens changed the time by −0.03 s. So:

- **Thinking drives both cost and time.** 1,620 thinking tokens take about 4.8 s, more than half of a typical answer.
- **Shorter input saves money but not time.**

The code never sets a thinking level, so Gemini 3.5 Flash uses its default, MEDIUM ([thinking docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking)).

## What Google's bot costs

$8 per 1,000 answers at list price: a Search Enterprise Edition query at $4.00 per 1,000, plus Advanced Generative Answers at $4.00 per 1,000 ([Agent Search pricing](https://cloud.google.com/generative-ai-app-builder/pricing)). Its index cost about $90 to $100 to build with the layout parser, and index storage is billed separately. My embeddings cost $0.60, once. Counting those one-off costs, my pipeline is cheaper in total for the first few thousand answers, but its cost per answer is what matters at scale.

## The options

Estimates assume the answer itself stays the same length, and use the time model above.

| Change | Cost per 1,000 | Typical time | What it risks |
| --- | --- | --- | --- |
| Now (thinking MEDIUM, 8 articles) | $28 | about 8 s | |
| Thinking LOW, if it halves thinking | about $20 | about 6 s | Some answer quality |
| Thinking MINIMAL, if thinking nearly stops | about $13 | about 4 s | Refusals and multi-step answers |
| Thinking MINIMAL and 5 articles | about $10 | about 4 s | Search loses its lead (see 2) |
| Gemini 3.5 Flash-Lite, little thinking | about $3 | unknown | Much weaker writer |
| Flex pricing, same tokens | about $14 | slower and less certain | Not for live answers |

### 1. Turn thinking down (most promising)

Gemini 3.5 Flash supports four thinking levels: MINIMAL, LOW, MEDIUM (its default) and HIGH. Google describes LOW as using "fewer thinking tokens for faster responses" and MINIMAL as using "the fewest possible tokens" ([thinking docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking)). It's one setting in `GenerateContentConfig`. The thinking budget used by older models is deprecated for Gemini 3 and later.

How many tokens each level saves for these questions isn't published, so it has to be measured. If MINIMAL nearly removes thinking, an answer costs about $0.013 and takes about 4 s. That's still above Google's $8, but faster than its 4.6 s.

The risk is quality. Thinking may be part of why my pipeline refuses better (70% against 57%). Refusals and long multi-step answers are where to look.

**Tested (E8, Dec 26): thinking LOW.** On the same 80 tuning questions as `best`:

| | `best` (MEDIUM) | LOW |
|---|---|---|
| Cost per answer | $0.0244 | $0.0147 |
| Thinking tokens per answer | 1,398 | 463 |
| Answer tokens per answer | 495 | 352 |
| Typical / slow time | 6.5 s / 10.7 s | 3.6 s / 5.9 s |
| Proper refusals (of 20) | 19 | 19 |
| Answers opening with a gap (of 60) | 6 | 3 |
| Answers citing an expected article (of 60) | 47 | 43 |

Cost and speed came in as hoped: 40% cheaper, and faster than Google's bot on these questions. Refusals held. But the answers got shorter and a little less careful. Two strong models, judging blind, preferred `best` 5 and 6 times out of 15 and LOW never. Neither agrees with my own picks well enough to count as a verdict, but they agree with each other. A third judge, given standards written from my own reasons on an earlier sheet, matched 26 of my 30 other blind picks, the closest any judge has come, but still picked the opposite winner 3 times, one more than my bar allows. It preferred `best` 7 times and LOW never. A check of two flagged answers against the articles found `best` more accurate on both. One LOW answer offers 301 redirects to send a domain to a page, which the article it cites says isn't possible. The other goes straight to changing the billing cycle without saying that no article gives a way to add one month. My own blind picks decide; until then LOW isn't adopted, and MINIMAL, which thinks even less, isn't worth testing.

### 2. Give the writer fewer articles (ruled out)

Reading articles is 28% of the cost. Five articles instead of 8 would save about $3 per 1,000 answers, and no time. But better search is what my pipeline does well, and it needs the 8. On the 200 answerable tuning questions, searching costs nothing, so I checked:

| Articles given to the writer | Every needed article found | At least one found |
| --- | --- | --- |
| 3 | 141 | 154 |
| 5 | 151 | 163 |
| 6 | 162 | 170 |
| 8 (now) | 173 | 178 |
| 10 | 175 | 180 |

Google's search found every needed article for 159 (147 with its default rephrasing). With 5 articles my pipeline would fall below it, and with 6 it would barely lead. So I'm keeping 8.

### 2b. Rerank, then give fewer articles (tested, made search worse)

A reranker is a second model that reads the question together with each candidate passage and scores how well it answers it. The hope was that it would put the needed articles first, so 5 articles would do instead of 8. I tested Google's ranking model on all the pieces of my search's top 30 articles, for the 200 answerable tuning questions ($0.21 in all, 0.15 s a call).

It made search worse at every depth. Every needed article was in the top 8 for 161 questions against 173 without it (9 gained, 21 lost, p = 0.04), and in the top 5 for 143, well short of the 170 I set as the bar. The needed articles were scored, just lower: the ranker most often preferred a near-twin about another product, such as Bookings refunds for a question about refunds through Wix Payments. Even if it had worked, the saving was small: about $0.002 an answer, 6%, because the ranking call costs $0.001 and input is only 28% of the cost.

### 2c. Fine-tune an open-source reranker on Wix data (tested, worse still)

Google's ranker can't be trained, so I tried an open-source one, BAAI's bge-reranker-base, and fine-tuned it for 35 minutes on an AWS GPU machine (about $0.45). The training data was WixQA's 6,221 machine-written questions, each with its own article as the right answer and the near-identical articles my search ranks just below it as wrong answers.

On held-out questions of the same kind, training worked: the right piece came first for 95.5%, up from 87%. On the real tuning questions it got worse: every needed article in the top 8 for 130 of 200, against 143 before training and 173 for my search alone. Two lessons. The machine-written questions are easier and differently worded than real ones. And the "wrong answers" were often right too: for a question about a refund on a domain, it learned to push "Canceling Your Domain" below "Refund Policy for Wix Domains", but real customers need both.

My embedding search ranks a needed article first for 95 of 200 questions; no reranker I tried got above 79. For this help center, the search stays as it is.

### 3. A cheaper model

Gemini 3.5 Flash-Lite costs $0.30 per million input tokens and $2.50 per million output tokens, against $1.50 and $9.00 ([pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)). With little thinking, that's about $3 per 1,000 answers, cheaper than Google's bot. But it's a smaller model, and answer quality is the open question. Its speed isn't published, so I can't estimate its time.

Gemini 3.6, 3.7 and 3.8 Flash have introductory prices of $0.75 and $3.75 until December 31, 2026. From January 1, 2027 they cost $1.50 and $7.50, only a little below 3.5 Flash's output price. Newer models also thought longer when I tested them as graders, so switching to one is unlikely to save much.

### 4. Flex and batch prices, for evaluation runs only

Gemini 3.5 Flash costs half as much on Flex or Batch: $0.75 input and $4.50 output ([pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)). Those suit work that can wait, not a live chat. They could halve what evaluation runs cost, including the runs needed to test these options.

### 5. What won't help

- **Caching.** Gemini discounts repeated input by 90%, but only for a shared prefix of at least 4,096 tokens ([context caching](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview)). The only part every request shares is the instructions, about 200 words. The articles change with each question.
- **Faster search.** It already takes about 0.5 s including the embedding.
- **Shorter answers.** In blind picks, I preferred answers with complete steps, so cutting the answer would trade quality for 20% of the cost.

### 6. Feeling faster without being faster

- **Stream the answer,** so words appear as they're written. With thinking on, nothing shows until the thinking ends. With little thinking, the first words could appear in about 2 s.
- **Create the Gemini client at startup.** That only helps the first answer after a restart, by about 0.35 s.

## How to test it fairly

The final test set has been used once, as planned, so it can't be used again to confirm a change. My plan:

1. **One change per experiment, starting from `best`,** with the pass mark written before running. First thinking LOW, then MINIMAL. Keep 8 articles.
2. **The same 80 tuning questions as E7** (20 unanswerable and 60 answerable), so each experiment compares directly with `best`'s logged answers. Search doesn't change, so search metrics carry over.
3. **Measure:** cost and time per answer; proper refusals of the 20 unanswerable questions (the Flash refusal judge, which matched 19 of my 20 verdicts); answers opening with a gap; and about 15 blind pairs I pick by hand against `best`. At the estimates above, each experiment costs $1 to $2.
4. **If one passes,** check it on questions neither setup has seen, such as a sample of WixQA's machine-written questions or new ones I write, graded blind by hand. Otherwise, report it as tested on the tuning set only.

## Sources

- [Vertex AI generative AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing): Gemini 3.5 Flash, 3.5 Flash-Lite, 3.6 to 3.8 Flash, Flex and Batch prices, embedding prices
- [Thinking (Vertex AI docs)](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking): thinking levels, the MEDIUM default for 3.5 Flash, billing for thinking tokens
- [Gemini 3.5 Flash model card](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-5-flash): limits and supported features
- [Context caching overview](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview): implicit caching, its discount and minimum size
- [Agent Search pricing](https://cloud.google.com/generative-ai-app-builder/pricing): what Google's bot costs per query
- My own logs: `eval/runs/best_final_1.jsonl` (250 final-set answers) and `eval/runs/embedding-answer_tune_1.jsonl` (80 tuning answers), plus the search's rankings for the 200 answerable tuning questions (free to recompute with the saved question embeddings)
