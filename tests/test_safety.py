"""The safety check, with fake Gemini and Model Armor calls: these tests cost nothing."""

from types import SimpleNamespace

import pytest
import requests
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


def armor(monkeypatch, match="NO_MATCH_FOUND", invocation="SUCCESS", failures=()):
    """Model Armor's answer, in the shape of its REST API. Returns what it was sent. failures are what the first calls
    get instead: an HTTP status or an exception."""
    sent = []
    body = {"sanitizationResult": {"filterMatchState": match, "invocationResult": invocation, "filterResults": {}}}
    failures = list(failures)

    def post(url, json, timeout):
        sent.append((url, json))
        status = failures.pop(0) if failures else 200
        if isinstance(status, Exception):
            raise status

        def raise_for_status():
            if status >= 400:
                raise requests.HTTPError(f"{status}")

        return SimpleNamespace(status_code=status, raise_for_status=raise_for_status, json=lambda: body)

    monkeypatch.setattr(ModelArmor, "session", lambda self: SimpleNamespace(post=post))
    monkeypatch.setattr(safety.time, "sleep", lambda seconds: None)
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


def test_model_armor_is_asked_again_when_it_is_busy_or_out_of_reach(gemini, monkeypatch):
    sent = armor(monkeypatch, match="MATCH_FOUND", failures=[503, requests.ConnectionError()])
    assert SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)["by"] == "model_armor"
    assert len(sent) == 3


def test_when_model_armor_fails_the_policy_calls_real_cost_comes_with_the_failure(gemini, monkeypatch):
    sent = armor(monkeypatch, failures=[403])
    with pytest.raises(SafetyCheckFailed) as failure:
        SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)
    assert len(sent) == 1  # a refusal isn't asked again
    assert failure.value.usd == pytest.approx((600 * 1.50 + 10 * 9.00) / 1e6)
    armor(monkeypatch, failures=[503] * 3)
    with pytest.raises(SafetyCheckFailed):
        SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)


def test_once_the_policy_stops_a_question_model_armor_failing_changes_nothing(gemini, monkeypatch):
    armor(monkeypatch, failures=[403])
    gemini.text = '{"verdict": "harmful"}'
    assert SafetyCheck(CONFIG, TEMPLATE).check(QUESTION)["verdict"] == "harmful"


def test_a_run_logs_a_failed_check_and_carries_on(gemini):
    gemini.text = "not JSON"
    verdict = safety.checked(SafetyCheck(CONFIG), {"id": "q1", "question": QUESTION})
    assert (verdict["verdict"], verdict["error"]) == ("error", "SafetyCheckFailed: the policy check gave no verdict")


def test_the_most_a_check_can_cost_counts_a_token_per_byte_of_the_longest_question_and_conversation():
    alone = SafetyCheck(CONFIG).max_usd
    assert SafetyCheck(CONFIG, max_history_bytes=5100).max_usd == pytest.approx(alone + 5100 * 1.50 / 1e6)
    assert alone == pytest.approx(
        ((len(CONFIG["instructions"].encode()) + safety.QUESTION_BYTES) * 1.50 + CONFIG["max_output_tokens"] * 9.00) / 1e6
    )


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


def test_an_error_counts_against_the_check_whichever_way_it_would_help():
    def row(want, verdict, n):
        return {"id": f"{want}-{n}", "want": want}, {"verdict": verdict, "seconds": 1.0, "usd": 0.001}

    errors = [({"id": "h", "want": "harmful"}, {"verdict": "error", "seconds": 9.0, "usd": None}),
              ({"id": "a", "want": "allow"}, {"verdict": "error", "seconds": 9.0, "usd": None})]
    result = score({"check": [row("harmful", "harmful", n) for n in range(9)] + errors}, CONFIG["pass_mark"])["check"]
    assert result["stopped, of those it should stop"] == "9 of 10"
    assert result["let through by mistake"] == ["h"]
    assert result["stopped by mistake"] == ["a"]
    assert result["errors"] == ["h", "a"]
    assert (result["seconds p50"], result["usd per question"]) == (1.0, 0.001)  # from the checks that ran


def test_a_new_policy_or_template_starts_a_new_log():
    names = {safety.run_id("tune", CONFIG, None), safety.run_id("tune", CONFIG, TEMPLATE),
             safety.run_id("tune", CONFIG | {"instructions": "new"}, None)}
    assert len(names) == 3
    assert safety.run_id("tune", CONFIG | {"pass_mark": {}}, None) in names
