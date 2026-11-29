import pytest
from conftest import verdict

from src.judge import JUDGE_TOOL_SCHEMA, parse_verdict
from src.reporter import aggregate


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"fields": []},
        {"fields": None},
        verdict("title"),  # "count" not scored
        {"fields": [{"field": "title"}, {"field": "count"}]},  # no scores
    ],
)
def test_incomplete_verdict_is_a_judge_failure(payload):
    result = parse_verdict(payload, ["title", "count"])
    assert not result.ok
    assert result.faithfulness_avg is None


def test_complete_verdict_keeps_zero_scores():
    result = parse_verdict(verdict("title", "count", score=0.0), ["title", "count"])
    assert result.ok
    assert result.faithfulness_avg == 0.0


def _record(label, status, accuracy=None, score=None):
    return {
        "model_id": label,
        "model_label": label,
        "status": status,
        "accuracy": accuracy,
        "faithfulness_avg": score,
        "relevance_avg": score,
        "extraction_input_tokens": 10,
        "judge_input_tokens": 7,
    }


def test_real_zero_ranks_above_missing():
    ranked = aggregate(
        [_record("a-missing", "extraction_failed"), _record("z-zero", "ok", score=0.0)]
    )
    assert [a.model_label for a in ranked] == ["z-zero", "a-missing"]


def test_judge_failure_never_ranks_below_a_judged_zero():
    ranked = aggregate(
        [_record("zero", "ok", score=0.0), _record("unjudged", "judge_failed")]
    )
    assert {a.model_label: a.rank for a in ranked} == {"zero": 1, "unjudged": 1}


def test_judge_scores_are_ignored_for_all_models_while_incomplete():
    ranked = aggregate(
        [
            _record("high", "ok", accuracy=0.5, score=1.0),
            _record("accurate", "ok", accuracy=0.9, score=0.1),
            _record("unjudged", "judge_failed", accuracy=0.7),
        ]
    )
    assert [a.model_label for a in ranked] == ["accurate", "unjudged", "high"]


@pytest.mark.parametrize("bad", [1.5, -0.1, "0.9", True, None, float("nan")])
def test_invalid_scores_are_judge_failures_without_clamping(bad):
    payload = verdict("title", "count")
    payload["fields"][1]["relevance"] = bad
    result = parse_verdict(payload, ["title", "count"], {"title", "count"})
    assert not result.ok
    assert result.relevance_avg is None
    assert result.error_code == "InvalidScore (fields: count)"


def test_judge_schema_declares_score_bounds():
    properties = JUDGE_TOOL_SCHEMA["properties"]["fields"]["items"]["properties"]
    for name in ("faithfulness", "relevance"):
        assert (properties[name]["minimum"], properties[name]["maximum"]) == (0, 1)


def test_failures_cannot_win_and_accuracy_precedes_faithfulness():
    ranked = aggregate(
        [
            _record("flaky", "ok", accuracy=1.0, score=1.0),
            _record("flaky", "extraction_failed"),
            _record("accurate", "ok", accuracy=0.9, score=0.1),
            _record("accurate", "ok", accuracy=0.9, score=0.1),
            _record("fluent", "ok", accuracy=0.0, score=1.0),
            _record("fluent", "ok", accuracy=0.0, score=1.0),
        ]
    )
    assert [a.model_label for a in ranked] == ["accurate", "fluent", "flaky"]


def test_rates_and_token_totals():
    (agg,) = aggregate(
        [
            _record("m", "ok", score=1.0),
            _record("m", "judge_failed"),
            _record("m", "schema_invalid", accuracy=0.5),
            _record("m", "extraction_failed"),
        ]
    )
    row = agg.to_row()
    assert row["success_rate"] == 0.5
    assert row["schema_valid_rate"] == round(2 / 3, 4)
    assert row["accuracy_avg"] == 0.5
    assert row["cells_schema_invalid"] == 1
    assert (row["extraction_input_tokens"], row["judge_input_tokens"]) == (40, 28)
