# Failure analysis

Why does the bot get answers wrong: because search didn't find the right text, or because the answer was written badly from the right text? The answer decides where the remaining work goes: our own search pipeline (E7) or a larger answer model (E5).

**Method.** 80 baseline answers on the tuning set were graded by hand (`eval/hand_grades.jsonl`), and 26 were flawed. Each is labelled from the run logs, by the fix the hand grade names:

- **Search** if that fix needed text the bot was never given.
- **Writing** if the bot was given what it needed, or if the fix needed no article, such as a clarifying question or saying what the articles can't tell.

Search returns parts of articles (chunks), not whole articles, so "given" means the text was in a returned chunk. An article can be found while the part with the answer is not. Each row also shows what changed after turning rephrasing off (E2), the setup adopted since. The three answers that got worse after that change, by blind hand pick, are listed too.

## Summary

- **Most flawed answers that had an answer to give trace to search.** 12 of the 26 come from search: 8 missed the one article that answered the question, 3 missed a second article, and 1 found the right article but not the part with the answer. 14 come from writing: 8 were given what they needed and still left out a step, made a claim the articles don't support, or misread the question; 6 answered questions the articles can't answer.
- **Search misses cause the worst answers.** 3 of the 4 incorrect answers had a search miss. The writing errors are mostly half-answers.
- **The random batch leans the same way.** Batch 3, the only one picked at random, has 7 flawed answers out of 30: 5 from search and 2 from writing. One of the 5, `sim-0080`, is invisible to the free search measure, because that counts articles and the right article was found.
- **Rephrasing off fixed search for 4 of the 12 search failures,** and 3 of those won their blind hand pick. It also lost the needed article for 3 other questions, and the baseline won all three of those picks: `sim-0001`, `sim-0156` and `sim-0179`.
- **Writing errors repeat.** `sim-0164` was given the sentence it needed in all three runs and left it out each time.
- **The current setup still has both problems.** Rephrasing off misses a needed article for 41 of 200 questions, and in the random batch half the answers with a miss were flawed (4 of 8). The Flash judge finds 5 of 20 unanswerable questions still answered, all writing errors.

## What this means for E7 and E5

- **Search has headroom, but not from keywords alone.** Plain keyword search finds every needed article for only 6 of the 41 questions that Google's search misses. Searching both ways, with the customer's words and with Google's rewrite, would find every needed article for 166 of 200, against 159. That figure comes from merging the two runs' logged results, for free. So E7 should search more than one way and combine the results: keywords plus embeddings, and perhaps the original question plus a rewrite.
- **Finding the article isn't always enough.** In `sim-0080` search returned the right article, but not the part with the step. E7 can give the model whole articles instead of chunks: the median article is about 200 words.
- **Writing errors need a different writer.** Prompt changes were tried in E3 and cost good answers. That leaves E5 (a larger model in Agent Search) or E7's own answer step.
- **Order: E7's search half first, then E5.** Search misses cause the wrong answers, and E7's search can be scored for free. E5 needs 15 blind hand picks, and the refusal judge for the 5 of 20 refusals still missed.

## The 26 flawed answers

"Given" means in the text search returned to the bot. The "Since rephrasing off" column comes from the logs, not new hand grades, except where it names a blind pick.

| Question | Hand grade | Cause | What went wrong | Since rephrasing off |
| --- | --- | --- | --- | --- |
| `sim-0186` direct a Wix domain back from Squarespace | incorrect | Search | "Resetting Your Default A and CNAME Records" not found; it gave transfer steps for a different situation | Still missed. Keyword search ranks it 7th |
| `sim-0104` disable text selection and copy paste | incorrect | Search | The Right Click Protect article not found, so no help given | Still missed, by keyword search too |
| `sim-0027` how to edit the book a room | incorrect | Search | Google rewrote it as "How to edit a room booking?" and found only reservation articles | **Fixed.** Booking Page steps now given; won the blind pick |
| `sim-0119` customer's address on automatic invoices | incorrect | Writing: unsupported claim | Applied manual-order rules from the invoice article to automatic invoices | Same articles found |
| `own-tune-10` Signal messages in Wix Inbox | failed abstention | Writing: answered the unanswerable | Took Signal's absence from a list as proof Wix can't do it | Still answers (judge) |
| `own-tune-01` sync Bookings with Mindbody | failed abstention | Writing: answered the unanswerable | Took Mindbody's absence as proof there is no integration | Still answers (judge) |
| `own-tune-07` pay consignment sellers automatically | failed abstention | Writing: answered the unanswerable | Stretched a print-on-demand payout rule to all consignment sellers | Still answers (judge) |
| `own-tune-19` why my Wix Payments documents were rejected | failed abstention | Writing: answered the unanswerable | Guessed the cause instead of saying it can't see the documents | Still answers (judge) |
| `own-tune-20` will my site be picked for Showcase | failed abstention | Writing: answered the unanswerable | Applied Wix Marketplace's 30-day review window to Showcase | Now refuses (judge) |
| `own-tune-17` who from Wix logged in to my site | failed abstention | Writing: answered the unanswerable | Pointed to Site History, which records saves and publishes, not logins | Now refuses (judge) |
| `sim-0169` forward a domain to a specific page | partial | Search, and a wrong expert answer | The article saying this isn't possible was not found. WixQA's expert answer contradicts it | Still missed, by keyword search too. Now describes a 301 redirect with confidence |
| `sim-0066` remove icons and a statement from a program | partial | Search | "Deleting Something From Your Site" not found, so it suggested deleting a whole program step | Still missed |
| `sim-0004` save a lightbox for next year | partial | Search | Google rewrote it as a "Christmas lightbox"; the lightbox article, with its display dates, not found | Still missed. Keyword search ranks it 8th |
| `sim-0138` make an image fit on the homepage | partial | Search, and a wrong expert answer | "Wix Editor: Cropping an Image" not found, and it isn't on WixQA's list either. It was given Photo Studio's crop steps, so this one is close. The expert answer uses a Studio Editor control | Still missed |
| `sim-0197` I would like to do a refund | partial | Search: second article | "Refund Policy for Wix Domains" not found, so it skipped domains. A clarifying question would also have helped | Still missed |
| `sim-0019` cancel site plan and domain | partial | Search: second article, and writing | The plan-cancel steps are in an article it found, but in a part search didn't return. It was given the line that Wix reviews late refund requests, and still overstated the cutoff | **Fixed search.** The cancel steps now given |
| `sim-0074` unable to connect my email | partial | Search | "Business Email: General Troubleshooting" not found | **Fixed.** Found; won the blind pick |
| `sim-0195` downgrade to one email | partial | Search: second article | The monthly-billing article not found (not on WixQA's list) | **Fixed.** Found; won the blind pick for this exact step |
| `sim-0080` switch my domain to pointing | partial | Search: wrong part of the article | The Manage DNS Records step is in "Connecting a Wix Domain to an External Site". Search returned a different part of that article | Still not given |
| `sim-0164` stop booking emails after turning them off | partial | Writing: left out a step | It was given the sentence saying owner emails go to the Business Info address | Same gap in all three runs |
| `sim-0024` preview dynamic pages and their buttons | partial | Writing: left out a step | It was given the Connect to CMS steps from "Connecting a Button to a Dataset" | That article no longer found |
| `sim-0194` refund like WordPress | partial | Writing: left out a step | It was given the renewal and upgrade exclusions, left them out, and ruled out later refunds | Same articles found |
| `sim-0047` extend my contract a month | partial | Writing: left out a step | It was given that plans renew automatically and how to turn that off, but didn't say so or ask whether a plan or a domain was meant. The domain article wasn't found either | Domain article still missed |
| `sim-0076` find missing DNS records after migrating | partial | Writing: left out a step | Didn't say a lookup can't bring back a missing record, or suggest asking the previous host. The whatsmydns article wasn't found either | Article found; won the blind pick |
| `sim-0185` can guests post without being members | partial | Writing: unsupported claim | Said anonymous guests can upload; File Share gives uploads by role | Same articles found |
| `sim-0010` show a client we issued a refund | partial | Writing: misread the question | It was given the POS article saying the order shows refund details, but explained refund timing. The text-receipt article wasn't found | Same articles found |

Getting worse since rephrasing off, by blind hand pick. Each lost every needed article that Google's rewrite had found:

| Question | Needed article | Search that found it |
| --- | --- | --- |
| `sim-0001` How to make the published changes draft? | Saving, Previewing and Publishing Your Site | "How to revert published changes to draft?" |
| `sim-0156` how can I get my invoices for services paid for at Wix | Downloading Invoices for Wix Subscriptions | "How to view and download Wix billing history?" |
| `sim-0179` How do I move the premier plan to the site I want? | Assigning a Premium Plan to a Different Site | "How to move premier plan to a different site?" |

None of the 26 is an over-refusal or a wrong citation, two of the labels this analysis expected. The stricter prompt in E3 caused over-refusals, and that is why it wasn't adopted.

## Postmortems

### 1. "how to edit the book a room" (`sim-0027`): fixed

- **Symptom.** The customer wanted to edit their Book a Room page. The bot explained how to edit a guest's reservation. Hand grade: incorrect.
- **Evidence.** Google split the question into two searches, "How to edit a room booking?" and "How to modify a room reservation?". 3 of the 5 articles found were about reservations, and neither needed article came back. Google's support score was 0.66, about the average for a correct answer (0.65), so nothing flagged it.
- **Root cause.** The rewrite changed what the question meant before search ran. The answer was faithful to the wrong articles.
- **Fix.** Search with the customer's own words (E2). Both needed articles came back, and the new answer covers renaming the page, its Booking Page settings and its text, and still mentions reservations. It won the blind hand pick. Over 200 questions, the change found every needed article for 159 instead of 147.
- **What's left.** Rewriting helps some questions too. 7 lost an article, and the baseline won 3 of 15 picks, all where only the rewrite found it. Searching both ways is an E7 candidate.

### 2. "forward a domain I purchased to a specific page" (`sim-0169`): open

- **Symptom.** The bot gives steps for "forwarding a domain to a specific page" with a 301 redirect. Wix can't do that: a domain connects only to a site's home page. Hand grade on the first version: partial. The current version says it with more confidence.
- **Evidence.** The article that says so, "Request: Directing Domains or Subdomains to Specific Pages on my Wix Site", is three sentences long. Neither setup found it. The bot built its steps from "Setting Up a 301 Redirect from One Domain to Another" and articles on connecting domains. Support score: 0.62. WixQA's own expert answer makes the same mistake, telling the customer to set up a redirect in DNS records, against the article it lists.
- **Root cause.** A search miss. The "Request:" articles state what Wix can't do, and they are short: 54 words at the median, against 201 for all articles. Shortness alone doesn't explain it, though, since search found the other 4 needed "Request:" articles in the tuning set. Keyword search doesn't find this one in its top 10 either. With no article saying "not possible", the model built a plausible procedure from the nearest ones.
- **Fix.** Not fixed. It is a test case for E7: does embedding search, which matches meaning rather than words, find it? It is also a reason to grade against the articles rather than the expert answers.

### 3. "stop email notifications for bookings even after turning them off" (`sim-0164`): open

- **Symptom.** The bot covers staff and client emails, but not that the owner's notifications go to the address in Business Info. Hand grade: partial.
- **Evidence.** The needed article, "Wix Bookings: Managing Email Notifications You Receive", was found and cited in every run. Its sentence "Notification emails for you and your staff go to the addresses in the Business Info and Staff tabs" was in the text the bot was given each time. All three runs of the question (the baseline twice, rephrasing off once) leave out Business Info.
- **Root cause.** Writing. The model had the sentence and skipped it, the same way each time. Better search can't fix it.
- **Fix.** Not fixed. It is a test case for E5, the larger answer model. Prompt changes were tried in E3, and they cost good answers.

## Limits

- The 26 come from three batches. Only batch 3 was picked at random, so only its split (5 search, 2 writing) is a fair sample, and it is small.
- Three labels are close calls. `sim-0138` was given a different way to crop. `sim-0019` has both a search miss and a writing error. In `sim-0076` the fix named needed no article, but finding the article did improve the answer.
- The answers since rephrasing off weren't graded again by hand, except through the 15 blind picks. "Fixed" means search now returns the needed text, or the answer won its pick.
- The refusal results since rephrasing off come from the Flash judge, which matched hand grades on 19 of 20 refusals.
