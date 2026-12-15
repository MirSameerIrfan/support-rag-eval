import re

import graders
from compare_pairs import agreement, read_picks, write_sheet


def test_a_winner_has_to_win_from_both_positions(monkeypatch):
    choices = iter(["second", "first", "first", "first"])
    monkeypatch.setattr(graders, "ask_gemini", lambda *_: ({"reason": "", "better": next(choices)}, (10, 1)))
    question = {"question": "How do I cancel?"}
    assert graders.judge_pair(question, ["article"], "OLD", "NEW")["better"] == "after"
    assert graders.judge_pair(question, ["article"], "OLD", "NEW")["better"] == "same"


def test_picks_are_read_back_as_before_or_after(tmp_path):
    questions = [{"id": f"sim-{n}", "question": f"Question {n}?"} for n in range(4)]
    before, after = ({q["id"]: {"answer": f"## {name}\\n**bold**"} for q in questions} for name in ("OLD", "NEW"))
    path = tmp_path / "sheet.md"
    write_sheet(path, questions, before, after)
    assert read_picks(path) == {}
    text = path.read_text()
    for question, pick in zip(questions, ["A", "b", "same", ""], strict=True):
        start = text.index(f"`{question['id']}`")
        text = text[:start] + re.sub(r"(A, B or same\):\*\*) ", rf"\1 {pick}", text[start:], count=1)
    path.write_text(text)
    picks = read_picks(path)
    first_shown = "before" if text.index("OLD") < text.index("NEW") else "after"
    assert picks["sim-0"] == first_shown
    assert picks["sim-1"] in ("before", "after")
    assert picks["sim-2"] == "same"
    assert "sim-3" not in picks


def test_agreement_counts_opposite_winners_apart():
    hand = {"a": "before", "b": "after", "c": "same"}
    judge = {"a": "before", "b": "before", "c": "after", "d": "same"}
    assert agreement(hand, judge) == {"pairs": 3, "matched": 1, "opposite winner": 1}
