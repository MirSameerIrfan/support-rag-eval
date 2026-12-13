import json
from collections import Counter
from pathlib import Path

import pytest

SETS = Path(__file__).parents[1] / "eval" / "sets"


@pytest.mark.parametrize(
    ("name", "answerable", "own_questions"),
    [("tune", 200, 20), ("final", 206, 10)],
)
def test_set_has_the_planned_mix(name, answerable, own_questions):
    rows = [json.loads(line) for line in (SETS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(row["answerable"] for row in rows) == answerable
    assert Counter(row["source"] for row in rows)["own"] == own_questions
