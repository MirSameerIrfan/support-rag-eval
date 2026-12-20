from answer import EVAL, load_config, starting_point
from compare_runs import changes, opens_with_gap, share_covered


def test_changes_lists_what_was_gained_and_lost():
    result = changes({"a": True, "b": False, "c": True}, {"a": True, "b": True, "c": False, "d": True})
    assert result == {"questions": 3, "before": 2, "after": 2, "gained": ["b"], "lost": ["c"]}


def test_opens_with_gap():
    assert opens_with_gap("Based on the provided sources, there is no information on how to disable text selection.")
    assert opens_with_gap("The sources don’t mention RFID tags. However, you can use barcodes.")
    assert not opens_with_gap("Wix domain purchases do not include a 14-day money-back guarantee.")
    assert not opens_with_gap("To connect your domain, go to Domains and click Connect.")


def test_share_covered_counts_items_not_answers():
    results = [{"checks": [{"status": "covered"}]}, {"checks": [{"status": "missing"}, {"status": "incomplete"}]}]
    assert share_covered(results) == 0.333
    assert share_covered([]) is None


def test_experiments_change_one_setting_of_their_starting_point():
    names = {path.stem for path in (EVAL / "configs").glob("*.yaml")} - {"baseline", "best"}
    assert names
    for name in names:
        config, start = load_config(name), load_config(starting_point(name))
        assert config.keys() == start.keys(), name
        assert sum(config[key] != start[key] for key in start) == 1, name
