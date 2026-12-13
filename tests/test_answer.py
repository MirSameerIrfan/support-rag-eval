import json

import answer
import pytest
from answer import build_request, load_config, to_record
from google.api_core.exceptions import ResourceExhausted


def reference(article_id):
    document = f"projects/1/locations/global/dataStores/wix-kb-500/branches/0/documents/{article_id}"
    return {"chunkInfo": {"documentMetadata": {"document": document, "title": f"Title of {article_id}"}}}


def response(**answer):
    empty = {
        "answerText": "",
        "state": "SUCCEEDED",
        "answerSkippedReasons": [],
        "citations": [],
        "groundingSupports": [],
        "references": [],
        "steps": [],
    }
    return {"answer": empty | answer}


def test_claims_are_cut_by_bytes_and_citations_count_from_zero():
    first, second = "Click “Publish” – done.", "Then refresh."
    cut = len(f"{first} ".encode())
    record = to_record(
        response(
            answerText=f"{first} {second}",
            groundingScore=0.8,
            references=[reference("a"), reference("a"), reference("b"), reference("c")],
            citations=[{"startIndex": "0", "endIndex": str(cut - 1), "sources": [{"referenceId": "2"}]}],
            groundingSupports=[
                {
                    "startIndex": "0",
                    "endIndex": str(cut - 1),
                    "groundingScore": 0.9,
                    "sources": [{"referenceId": "0"}, {"referenceId": "1"}],
                },
                {"startIndex": str(cut), "endIndex": str(cut + len(second)), "sources": []},
            ],
        )
    )
    assert record["claims"] == [
        {"text": first, "support_score": 0.9, "article_ids": ["a"]},
        {"text": second, "support_score": None, "article_ids": []},
    ]
    assert record["cited_ids"] == ["b"]


def test_second_search_is_not_ranked_below_the_whole_first_search():
    def search(query, *article_ids):
        results = [{"document": f"branches/0/documents/{i}"} for i in article_ids]
        return {"searchAction": {"query": query}, "observation": {"searchResults": results}}

    record = to_record(response(steps=[{"actions": [search(" one", "a", "a", "b"), search("two", "c", "b")]}]))
    assert record["searches"] == ["one", "two"]
    assert record["retrieved_ids"] == ["a", "c", "b"]


def test_skipped_answer_still_gives_a_record():
    record = to_record(response(answerText="No answer found.", answerSkippedReasons=["NO_RELEVANT_CONTENT"]))
    assert record["skipped_reasons"] == ["NO_RELEVANT_CONTENT"]
    assert record["support_score"] is None
    assert record["cited_ids"] == []


def test_baseline_settings_reach_the_request():
    request = build_request("hi", **load_config("baseline"))
    generation = request.answer_generation_spec
    assert generation.model_spec.model_version == "gemini-3.5-flash/answer_gen/v1"
    # Unset would let Google choose, so it has to be sent as an explicit "off".
    assert "ignore_low_relevant_content" in generation
    assert generation.ignore_low_relevant_content is False


def test_misspelled_setting_fails():
    with pytest.raises(TypeError):
        build_request("hi", **load_config("baseline"), rephrased=True)


def test_failed_call_is_logged_apart_from_answers(tmp_path, monkeypatch):
    class BusyClient:
        def answer_query(self, request, timeout):
            raise ResourceExhausted("too many requests")

    monkeypatch.setattr(answer, "RUNS", tmp_path)
    monkeypatch.setattr(answer, "client", BusyClient)
    with pytest.raises(ResourceExhausted):
        answer.ask("hi", load_config("baseline"), "run", "q1")
    assert not (tmp_path / "run.jsonl").exists()
    call = json.loads((tmp_path / "run.errors.jsonl").read_text(encoding="utf-8"))
    assert call["question_id"] == "q1"
    assert "too many requests" in call["error"]
