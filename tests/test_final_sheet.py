from final_sheet import better, read_sheet, score, without_markers

KEY = {"answers": {"sim-1": {"A": "best", "B": "baseline"}, "sim-2": {"A": "baseline", "B": "best"}}, "refusals": {}}

SHEET = """# Part 1: answers

## 1. first question

`sim-1`

### Answer A

> text

**Grade A (correct, partial or incorrect):** Correct

**Why:** it has every step

### Answer B

> text

**Grade B (correct, partial or incorrect):** partial.

**Why:** misses the second step

---

## 2. second question

`sim-2`

### Answer A

**Grade A (correct, partial or incorrect):** incorrect

**Why:** 

### Answer B

**Grade B (correct, partial or incorrect):** 

**Why:** 

---

# Part 2: refusal verdicts

## R1. q

**Agree with the judge (yes or no):** Yes

---

## R2. q

**Agree with the judge (yes or no):** 
"""


def test_markers_are_taken_out():
    assert without_markers("Go to Settings [2]. Then save [1, 3].") == "Go to Settings. Then save."


def test_the_sheet_is_read_back_by_side():
    grades, agree = read_sheet(SHEET, KEY)
    assert grades == {
        "sim-1": {"best": ("correct", "it has every step"), "baseline": ("partial", "misses the second step")},
        "sim-2": {"baseline": ("incorrect", "")},
    }
    assert agree == ["yes", ""]


def test_only_complete_pairs_are_scored():
    grades, agree = read_sheet(SHEET, KEY)
    result = score(grades, agree)
    assert result["pairs graded"] == 1
    assert result["best against baseline"]["better"] == 1
    assert result["refusal verdicts you agreed with"] == "1 of 1"


def test_better_orders_the_verdicts():
    assert better("correct", "partial") == 1
    assert better("incorrect", "partial") == -1
    assert better("partial", "partial") == 0
