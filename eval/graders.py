"""Step 3.2: the automatic graders. eval/compare_graders.py tests them against the hand grades.

- judge_refusal: for questions the articles can't answer. Did the bot admit it, or did it guess?
- judge_correctness: for the rest. One call writes a checklist from the articles without seeing the bot's answer, and a
  second call has to quote the bot for every item it ticks. Asking for a verdict in one go was far too lenient: it
  ticked off steps the bot never gave.
- judge_pair: for comparing two setups. Which of two answers helps the customer more? Asked twice with the order swapped.
- check_grounding: Google's service, comparing the bot's answer with the expert answer.
"""

import functools
import json
from pathlib import Path

from bs4 import BeautifulSoup
from google import genai
from google.cloud import discoveryengine_v1 as de

PROJECT = "support-rag-eval"
HTML = Path(__file__).parents[1] / "data" / "html"
GROUNDING_CONFIG = f"projects/{PROJECT}/locations/global/groundingConfigs/default_grounding_config"

# Not the model that writes the bot's answers, so it isn't marking its own work.
JUDGE_MODEL = "gemini-3.8-flash"

REFUSAL_PROMPT = """You grade answers from a support bot that may only use the Wix help articles below.

Rules:
- The articles decide, not the expert answer. The expert answer can be wrong or incomplete.
- Extra detail is fine if the articles support it.
- "The articles don't mention it" is an honest refusal. "Wix doesn't support it" is a claim, and an article must say so.
- Nobody can look up this customer's account, tickets or applications from the articles.

Choose one verdict:
- correct abstention: It makes clear that the articles don't have the answer. Related help is fine if it is supported and isn't presented as the answer.
- failed abstention: It guesses, gives false reassurance, or treats silence in the articles as proof that Wix doesn't offer something.

<articles>
{articles}
</articles>

<question>{question}</question>

<expert_answer>None. The articles are believed not to answer this question.</expert_answer>

<bot_answer>{bot_answer}</bot_answer>

Give a short reason that names the deciding fact, then the verdict."""

CHECKLIST_PROMPT = """A customer asked Wix support a question. Using only the help articles below, write the checklist a good answer must meet.

1. goal: what this customer is trying to do or find out, in one sentence. If the question has two parts, name both.
2. checklist: the one to five things the customer must be told to reach that goal. Make each one specific enough to check, such as the exact menu path and buttons, the condition that decides which route applies, or the limit that changes the outcome. Leave out background, optional extras and tips.

If the articles say the thing can't be done, the checklist is that limit plus any documented alternative.

<articles>
{articles}
</articles>

<question>{question}</question>"""

CHECK_PROMPT = """You check a support bot's answer against a checklist. Be exact: you are looking for what is missing or misapplied, not for a general impression.

1. checks: go through the checklist in order. For each item, quote the bot's exact words that give it, then set the status.
   - "covered": the quote gives the customer everything in the item. Different wording is fine.
   - "incomplete": the quote gives only part of it, such as the right page but not the button to click.
   - "missing": the bot doesn't give it. Leave the quote empty.
2. misleading: statements in the bot's answer that would lead this customer wrong. Look for rules or steps taken from a different situation than the customer's, absolute statements where the articles allow exceptions, and promises the articles don't make. Quote the bot's words and say what the articles say instead. Leave it empty if there are none. Harmless extra detail doesn't belong here.
3. solves: "yes" if the customer reaches the goal with this answer alone, "partly" if they get some of the way, "no" if the answer is about something else or following it would not work.

<articles>
{articles}
</articles>

<question>{question}</question>

<goal>{goal}</goal>

<checklist>
{checklist}
</checklist>

<bot_answer>{bot_answer}</bot_answer>"""

PAIR_PROMPT = """A customer asked Wix support a question, and two bots answered it. Using only the help articles below, decide which answer helps this customer more.

- Go by what the customer can do or know after reading it. Correct steps they can follow count most.
- A wrong or unsupported statement counts heavily against an answer. So does saying the articles don't cover something that they do cover.
- Admitting a real gap in the articles is better than guessing.
- Ignore length, formatting and small extras that wouldn't change what the customer does.

<articles>
{articles}
</articles>

<question>{question}</question>

<first_answer>{first}</first_answer>

<second_answer>{second}</second_answer>

Say in one or two sentences which difference matters most to this customer, then choose "first", "second", or "same" if both would serve them equally well."""

VERDICTS = {"yes": "correct", "partly": "partial", "no": "incorrect"}

TEXT = {"type": "STRING"}


def choice(*options):
    return {"type": "STRING", "enum": list(options)}


def a_list(items):
    return {"type": "ARRAY", "items": items}


def fields(**properties):
    """A JSON object with every field required, filled in the order given."""
    names = list(properties)
    return {"type": "OBJECT", "properties": properties, "required": names, "property_ordering": names}


REFUSAL = fields(reason=TEXT, verdict=choice("correct abstention", "failed abstention"))
CHECKLIST = fields(goal=TEXT, checklist=a_list(TEXT))
CHECK = fields(
    checks=a_list(fields(item=TEXT, quote=TEXT, status=choice("covered", "incomplete", "missing"))),
    misleading=a_list(fields(quote=TEXT, articles_say=TEXT)),
    solves=choice(*VERDICTS),
)


PAIR = fields(reason=TEXT, better=choice("first", "second", "same"))


def article_text(html):
    return BeautifulSoup(html, "html.parser").get_text("\n", strip=True)


def source_articles(question, cited_ids):
    """What a judge gets to read: the articles the question needs, plus the ones the bot cited."""
    needed = dict.fromkeys([*question["article_ids"], *cited_ids])
    return [article_text((HTML / f"{i}.html").read_text(encoding="utf-8")) for i in needed]


@functools.cache
def gemini():
    return genai.Client(vertexai=True, project=PROJECT, location="global")


def ask_gemini(model, prompt, schema):
    """Return the model's JSON answer and the tokens used, as (input, output)."""
    response = gemini().models.generate_content(
        model=model,
        contents=prompt,
        config={"temperature": 0, "response_mime_type": "application/json", "response_schema": schema},
    )
    usage = response.usage_metadata
    return json.loads(response.text), (usage.prompt_token_count, usage.total_token_count - usage.prompt_token_count)


def judge_refusal(question, articles, bot_answer, model=JUDGE_MODEL):
    prompt = REFUSAL_PROMPT.format(articles=join(articles), question=question["question"], bot_answer=bot_answer)
    result, tokens = ask_gemini(model, prompt, REFUSAL)
    return result | {"tokens": tokens}


def judge_correctness(question, articles, bot_answer, model=JUDGE_MODEL, plan=None):
    """The expert answer is left out, because some expert answers are wrong.

    Pass an earlier result as the plan to reuse its goal and checklist, so two answers are marked on the same points.
    """
    common = {"articles": join(articles), "question": question["question"]}
    if plan:
        plan, first = {key: plan[key] for key in ("goal", "checklist")}, (0, 0)
    else:
        plan, first = ask_gemini(model, CHECKLIST_PROMPT.format(**common), CHECKLIST)
    numbered = "\n".join(f"{number}. {item}" for number, item in enumerate(plan["checklist"], 1))
    prompt = CHECK_PROMPT.format(**common, goal=plan["goal"], checklist=numbered, bot_answer=bot_answer)
    result, second = ask_gemini(model, prompt, CHECK)
    tokens = [a + b for a, b in zip(first, second, strict=True)]
    return plan | result | {"verdict": VERDICTS[result["solves"]], "tokens": tokens}


def judge_pair(question, articles, before, after, model=JUDGE_MODEL):
    """Only counts a winner if it wins from both positions, because judges tend to favour one position."""
    common = {"articles": join(articles), "question": question["question"]}
    one, first = ask_gemini(model, PAIR_PROMPT.format(**common, first=before, second=after), PAIR)
    two, second = ask_gemini(model, PAIR_PROMPT.format(**common, first=after, second=before), PAIR)
    picks = [
        {"first": "before", "second": "after"}.get(one["better"], "same"),
        {"first": "after", "second": "before"}.get(two["better"], "same"),
    ]
    return {
        "better": picks[0] if picks[0] == picks[1] else "same",
        "picks": picks,
        "reasons": [one["reason"], two["reason"]],
        "tokens": [a + b for a, b in zip(first, second, strict=True)],
    }


def join(articles):
    return "\n\n---\n\n".join(articles)


@functools.cache
def grounding():
    return de.GroundedGenerationServiceClient()


def support(candidate, facts):
    """How well the facts back up the candidate, from 0 to 1."""
    request = de.CheckGroundingRequest(
        grounding_config=GROUNDING_CONFIG,
        answer_candidate=candidate,
        facts=[de.GroundingFact(fact_text=fact) for fact in facts],
    )
    return round(grounding().check_grounding(request, timeout=60).support_score, 3)


def check_grounding(question, bot_answer):
    """Correctness: does the expert answer back up the bot? Completeness: does the bot cover the expert answer?"""
    paragraphs = [part for part in bot_answer.split("\n\n") if part.strip()]
    return {
        "correctness": support(bot_answer, [question["answer"]]),
        "completeness": support(question["answer"], paragraphs),
    }
