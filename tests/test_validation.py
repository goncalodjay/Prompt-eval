from conftest import SCHEMA

from src.validation import compare_expected, validate_instance


def test_schema_validation_reports_path_and_message():
    assert validate_instance(SCHEMA, {"title": None, "count": 2}) == []

    errors = validate_instance(SCHEMA, {"title": "t", "count": "two", "extra": 1})

    by_path = {e["path"]: e for e in errors}
    assert by_path["$.count"]["rule"] == "type"
    assert "extra" in by_path["$"]["message"]


def test_comparison_normalizes_only_trim_and_numbers():
    accuracy, mismatches = compare_expected(
        {"s": "abc", "n": 1, "z": None}, {"s": "  abc ", "n": 1.0, "z": None}
    )
    assert (accuracy, mismatches) == (1.0, [])
    assert compare_expected({"s": "abc"}, {"s": "ABC"})[0] == 0.0


def test_bool_is_not_a_number():
    assert compare_expected({"a": 1}, {"a": True})[0] == 0.0
    assert compare_expected({"a": False}, {"a": 0})[0] == 0.0
    assert compare_expected({"a": True}, {"a": True})[0] == 1.0


def test_nested_objects_and_arrays():
    expected = {"o": {"x": 1, "y": 2}, "l": [{"k": "a"}, {"k": "b"}]}
    actual = {"o": {"x": 1}, "l": [{"k": "a"}, {"k": "z"}, {"k": "extra"}]}

    accuracy, mismatches = compare_expected(expected, actual)

    assert accuracy == 2 / 5
    assert {m["path"]: m["problem"] for m in mismatches} == {
        "$.o.y": "missing",
        "$.l[1].k": "different",
        "$.l[2]": "unexpected",
    }


def test_structure_mismatch_missing_vs_null_and_empty_containers():
    assert compare_expected({"o": {"x": 1, "y": 2}}, {"o": None})[0] == 0.0
    assert compare_expected({"a": None}, {})[0] == 0.0
    assert compare_expected({"l": []}, {"l": []})[0] == 1.0
    assert compare_expected({"l": []}, {"l": {}})[0] == 0.0
    assert compare_expected({}, {})[0] == 1.0
