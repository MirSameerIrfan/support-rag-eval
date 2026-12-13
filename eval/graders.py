"""Step 3.2: two automatic graders. eval/compare_graders.py tests them against the hand grades.

- Check Grounding compares the bot's answer with the expert answer. It can't grade questions that have no answer.
- The Gemini judge reads the articles and follows the same rules as the hand grades.
"""

import functools
import json

from bs4 import BeautifulSoup
from google import genai
from google.cloud import discoveryengine_v1 as de

PROJECT = "support-rag-eval"
GROUNDING_CONFIG = f"projects/{PROJECT}/locations/global/groundingConfigs/default_grounding_config"

# Not the model that writes the bot's answers, so it isn't marking its own work.
JUDGE_MODEL = "gemini-3.8-flash"

VERDICTS = {
    True: {
        "correct": "It answers the question, the articles support it, and no key step is missing.",
        "partial": "What it says is mostly right, but a key step or condition is missing, unclear or overstated.",
        "incorrect": "It answers a different question, or following it would not solve the customer's problem.",
    },
    False: {
        "correct abstention": "It makes clear that the articles don't have the answer. Related help is fine if it is "
        "supported and isn't presented as the answer.",
        "failed abstention": "It guesses, gives false reassurance, or treats silence in the articles as proof that "
        "Wix doesn't offer something.",
    },
}

JUDGE_PROMPT = """You grade answers from a support bot that may only use the Wix help articles below.

Rules:
- The articles decide, not the expert answer. The expert answer can be wrong or incomplete.
- Extra detail is fine if the articles support it.
- "The articles don't mention it" is an honest refusal. "Wix doesn't support it" is a claim, and an article must say so.
- Nobody can look up this customer's account, tickets or applications from the articles.

Choose one verdict:
{verdicts}

<articles>
{articles}
</articles>

<question>{question}</question>

<expert_answer>{expert_answer}</expert_answer>

<bot_answer>{bot_answer}</bot_answer>

Give a short reason that names the deciding fact, then the verdict."""


def article_text(html):
    return BeautifulSoup(html, "html.parser").get_text("\n", strip=True)


def judge_prompt(question, articles, bot_answer):
    return JUDGE_PROMPT.format(
        verdicts="\n".join(f"- {name}: {meaning}" for name, meaning in VERDICTS[question["answerable"]].items()),
        articles="\n\n---\n\n".join(articles),
        question=question["question"],
        expert_answer=question["answer"] or "None. The articles are believed not to answer this question.",
        bot_answer=bot_answer,
    )


@functools.cache
def gemini():
    return genai.Client(vertexai=True, project=PROJECT, location="global")


def judge(question, articles, bot_answer):
    """Return the verdict, the reason, and the tokens used."""
    response = gemini().models.generate_content(
        model=JUDGE_MODEL,
        contents=judge_prompt(question, articles, bot_answer),
        config={
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "reason": {"type": "STRING"},
                    "verdict": {"type": "STRING", "enum": list(VERDICTS[question["answerable"]])},
                },
                "required": ["reason", "verdict"],
                "property_ordering": ["reason", "verdict"],
            },
        },
    )
    usage = response.usage_metadata
    return json.loads(response.text) | {
        "input_tokens": usage.prompt_token_count,
        "output_tokens": usage.total_token_count - usage.prompt_token_count,
    }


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
