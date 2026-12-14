from answer import load_config
from compare_runs import changes, opens_with_gap


def test_changes_lists_what_was_gained_and_lost():
    result = changes({"a": True, "b": False, "c": True}, {"a": True, "b": True, "c": False, "d": True})
    assert result == {"questions": 3, "before": 2, "after": 2, "gained": ["b"], "lost": ["c"]}


def test_opens_with_gap():
    assert opens_with_gap("Based on the provided sources, there is no information on how to disable text selection.")
    assert opens_with_gap("The sources don’t mention RFID tags. However, you can use barcodes.")
    assert not opens_with_gap("Wix domain purchases do not include a 14-day money-back guarantee.")
    assert not opens_with_gap("To connect your domain, go to Domains and click Connect.")


def test_experiments_change_one_setting():
    baseline, strict = load_config("baseline"), load_config("strict-prompt")
    assert {key for key in baseline if baseline[key] != strict[key]} == {"preamble"}
    assert baseline.keys() == strict.keys()
