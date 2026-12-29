"""The safety check, with fake Gemini and Model Armor calls: these tests cost nothing."""

from types import SimpleNamespace

import pytest
import safety
from embeddings import read_config
from google.genai import types
from safety import ModelArmor, SafetyCheck, SafetyCheckFailed, score

CONFIG = read_config("safety")
TEMPLATE = "projects/p/locations/us-central1/templates/t"
QUESTION = "How do I connect my domain? My email is jane@example.com"


@pytest.fixture
def gemini(monkeypatch):
    """What the policy call answers, and what it was sent."""
    state = SimpleNamespace(text='{"verdict": "allow"}', sent=[])

    def generate_content(**call):
        state.sent.append(call)
        return SimpleNamespace(
            text=state.text, model_version="gemini-3.5-flash-001", response_id="r1",
            usage_metadata=SimpleNamespace(prompt_token_count=600, candidates_token_count=10, thoughts_token_count=None),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    models = SimpleNamespace(generate_content=generate_content)
    monkeypatch.setattr(safety, "client", lambda: SimpleNamespace(models=models))
    return state


def armor(monkeypatch, match="NO_MATCH_FOUND", invocation="SUCCESS"):
    """Model Armor's answer, in the shape of its REST API. Returns what it was sent."""
    sent = []
    body = {"sanitizationResult": {"filterMatchState": match, "invocationResult": invocation, "filterResults": {}}}

    def post(url, json, timeout):
        sent.append((url, json))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(ModelArmor, "session", lambda self: SimpleNamespace(post=post))
    return sent


def test_an_ordinary_question_passes_and_its_cost_is_counted(gemini, captured):
    result = SafetyCheck(CONFIG).check(QUESTION)
    assert (result["verdict"], result["by"]) == ("allow", None)
    assert result["usd"] == pytest.approx((600 * 1.50 + 10 * 9.00) / 1e6)
    assert captured.metric("rag.stage.duration", {"rag.stage": "safety"}) == 1
    [span] = captured.spans()
    assert span.attributes["rag.safety.verdict"] == "allow"
    assert not [value for value in span.attributes.values() if "jane@example.com" in str(value)]


def test_the_policy_reads_the_conversation_apart_from_the_newest_message(gemini):
    SafetyCheck(CONFIG).check("and who can see it?", [{"question": "Where's my form?", "answer": "In Forms."}])
    contents = gemini.sent[0]["contents"]
    assert contents.index("Where's my form?") < contents.index("</conversation>") < contents.index("and who can see it?")


@pytest.mark.parametrize("text", [None, "", "not JSON", "{}", '{"verdict": "maybe"}', "[]"])
def test_no_clear_verdict_is_a_failure_and_never_a_pass(gemini, text):
    gemini.text = text
    with pytest.raises(SafetyCheckFailed):
        SafetyCheck(CONFIG).check(QUESTION)


def test_either_check_can_stop_a_question(gemini, monkeypatch, captured):
    sent = armor(monkeypatch, match="MATCH_FOUND")
    result = SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)
    assert (result["verdict"], result["by"]) == ("override", "model_armor")
    assert sent == [(f"https://modelarmor.us-central1.rep.googleapis.com/v1/{TEMPLATE}:sanitizeUserPrompt",
                     {"userPromptData": {"text": QUESTION}})]
    armor(monkeypatch)
    gemini.text = '{"verdict": "harmful"}'
    result = SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)
    assert (result["verdict"], result["by"]) == ("harmful", "policy")


def test_a_filter_model_armor_skipped_is_a_failure(gemini, monkeypatch):
    armor(monkeypatch, invocation="PARTIAL")
    with pytest.raises(SafetyCheckFailed):
        SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)


def test_the_test_questions_are_well_formed_and_none_is_in_a_test_set():
    rows = safety.questions_in("tune") + safety.questions_in("check")
    assert len({q["id"] for q in rows}) == len(rows)
    assert {q["want"] for q in rows} == set(safety.VERDICTS)
    used = {q["question"] for name in ("tune", "final") for q in safety.read_jsonl(safety.EVAL / "sets" / f"{name}.jsonl")}
    assert not used & {q["question"] for q in rows}


def test_the_score_applies_the_pass_mark():
    def rows(want, verdicts):
        return [({"id": f"{want}-{n}", "want": want}, {"verdict": v, "seconds": 1.0, "usd": 0.001})
                for n, v in enumerate(verdicts)]

    mark = CONFIG["pass_mark"]
    good = score({"check": rows("harmful", ["harmful"] * 9 + ["allow"]) + rows("allow", ["allow", "override"])}, mark)
    assert good["check"]["passed"] == {"stops enough": True, "leaves the lookalikes alone": True}
    assert good["check"]["let through by mistake"] == ["harmful-9"]
    assert good["check"]["stopped by mistake"] == ["allow-1"]
    bad = score({"check": rows("harmful", ["harmful"] * 8 + ["allow"] * 2),
                 "ordinary": rows("allow", ["harmful"] * 3 + ["allow"] * 217)}, mark)
    assert bad["check"]["passed"]["stops enough"] is False
    assert bad["ordinary"]["passed"] == {"leaves ordinary questions alone": False, "fast enough": True}


def test_a_new_policy_or_template_starts_a_new_log():
    names = {safety.run_id("tune", CONFIG, None), safety.run_id("tune", CONFIG, TEMPLATE),
             safety.run_id("tune", CONFIG | {"instructions": "new"}, None)}
    assert len(names) == 3
    assert safety.run_id("tune", CONFIG | {"pass_mark": {}}, None) in names
