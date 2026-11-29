"""Regression tests for run robustness, retries, logging and configuration."""

import csv
import json
import threading
import time

import pytest
from botocore.exceptions import (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)
from conftest import ROOT, FakeBedrock, client_error, verdict

import main as cli
import src.runner as runner
from src.bedrock import converse
from src.config import ConfigError, RunConfig, load_config
from src.run_state import latest_records
from src.task import TaskError, load_task


@pytest.fixture
def run(task_dir, config_path):
    def _run(client, *extra):
        argv = ["--task", str(task_dir), "--config", str(config_path), "--run-id", "r1"]
        return cli.main(argv + list(extra), client=client)

    return _run


@pytest.fixture
def run_dir(tmp_path):
    return tmp_path / "out" / "demo" / "r1"


def _edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def _metadata(run_dir):
    return json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))


def _records(run_dir):
    return latest_records(run_dir / "results.jsonl")


def _summary(run_dir):
    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as fh:
        return {row["model_label"]: row for row in csv.DictReader(fh)}


def _extraction_calls(client):
    return [r for r in client.requests if r["modelId"] != "vendor.judge"]


def _run_config(retries=3, backoff=0.0):
    return RunConfig(
        concurrency=1, max_retries=retries, base_backoff_seconds=backoff, resume=True
    )


# --------------------------------------------------------------------------- #
# Early stop
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "error, status, code",
    [(KeyboardInterrupt(), "interrupted", 130), (OSError("disk SECRET"), "failed", 4)],
)
def test_early_stop_cancels_queue_and_keeps_in_flight_results(
    run, run_dir, config_path, monkeypatch, capsys, error, status, code
):
    _edit(config_path, "concurrency: 2", "concurrency: 1")
    calls = []

    def slow_after_first(request):
        calls.append(1)
        if len(calls) > 1:
            time.sleep(0.5)  # still in flight when the first cell is reported
        return {"title": "Alpha", "count": 1}

    def broken_log(*args):
        raise error

    monkeypatch.setattr(cli, "format_cell", broken_log)
    client = FakeBedrock(extract=slow_after_first)

    assert run(client) == code

    assert len(_extraction_calls(client)) == 2  # the other two never started
    assert len(client.requests) == 3  # no judge call for the in-flight cell
    records = _records(run_dir)
    assert sorted(r["status"] for r in records.values()) == ["judge_failed", "ok"]
    meta = _metadata(run_dir)
    assert meta["status"] == status
    assert meta["cells_recorded"] == 2
    assert "SECRET" not in capsys.readouterr().err
    assert "SECRET" not in (run_dir / "run.log").read_text(encoding="utf-8")

    monkeypatch.undo()
    resumed = FakeBedrock()
    assert run(resumed) == 0
    assert len(_extraction_calls(resumed)) == 2
    assert _metadata(run_dir)["cells_by_status"] == {"ok": 4}


def test_checkpoint_write_error_marks_run_failed(run, run_dir, monkeypatch):
    def broken_append(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(runner, "append_record", broken_append)

    assert run(FakeBedrock()) == 4
    assert _metadata(run_dir)["status"] == "failed"


def test_stop_prevents_retries():
    stop = threading.Event()
    calls = []

    class Client:
        def converse(self, **request):
            calls.append(1)
            stop.set()
            raise client_error("ThrottlingException")

    result = converse(Client(), {}, _run_config(retries=5, backoff=30.0), stop)

    assert (len(calls), result.attempts) == (1, 1)


# --------------------------------------------------------------------------- #
# Resume, accuracy, truncation, ranking warning
# --------------------------------------------------------------------------- #
def test_judge_retry_reuses_extraction_and_never_blames_the_model(run, run_dir):
    def judge_error(request):
        return client_error("ValidationException")

    def forbidden(request):
        raise AssertionError("extraction must not run again")

    assert run(FakeBedrock(judge=judge_error)) == 1
    before = _records(run_dir)["a.md||vendor.good"]

    for judge, status in ((judge_error, "judge_failed"), (None, "ok")):
        client = FakeBedrock(extract=forbidden, judge=judge)
        run(client)
        assert _extraction_calls(client) == []
        after = _records(run_dir)["a.md||vendor.good"]
        assert after["status"] == status
        assert after["extraction"] == before["extraction"]
        assert after["extraction_input_tokens"] == 10
        assert after["accuracy"] == 1.0
        assert after["extraction_reused"] is True


def test_failed_extraction_counts_as_zero_accuracy(run, run_dir):
    def extract(request):
        if request["modelId"] == "us.vendor.bad":
            return client_error("ValidationException")
        return {"title": "Alpha", "count": 1}

    assert run(FakeBedrock(extract=extract)) == 0

    records = _records(run_dir)
    assert records["a.md||us.vendor.bad"]["accuracy"] == 0.0
    assert records["b.md||us.vendor.bad"]["accuracy"] is None  # no expected answer
    assert _summary(run_dir)["Bad"]["accuracy_avg"] == "0.0"


class _Truncating(FakeBedrock):
    def converse(self, **request):
        response = super().converse(**request)
        if request["modelId"] == "us.vendor.bad":
            response["stopReason"] = "max_tokens"
        return response


def test_max_tokens_is_a_model_failure(run, run_dir):
    client = _Truncating()

    assert run(client) == 0

    record = _records(run_dir)["a.md||us.vendor.bad"]
    assert record["status"] == "truncated"
    assert record["accuracy"] == 1.0
    assert len(client.requests) - len(_extraction_calls(client)) == 2
    row = _summary(run_dir)["Bad"]
    assert (row["success_rate"], row["cells_truncated"]) == ("0.0", "2")
    assert "stop=max_tokens" in (run_dir / "run.log").read_text(encoding="utf-8")


def test_incomplete_ranking_warning(run, run_dir):
    judged = []

    def judge(request):
        judged.append(1)
        return verdict() if len(judged) == 1 else verdict("title", "count")

    assert run(FakeBedrock(judge=judge)) == 0

    assert "ranking is INCOMPLETE" in (run_dir / "run.log").read_text(encoding="utf-8")
    assert _metadata(run_dir)["ranking_incomplete"] is True


# --------------------------------------------------------------------------- #
# Retries
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "error",
    [
        ReadTimeoutError(endpoint_url="https://x"),
        ConnectTimeoutError(endpoint_url="https://x"),
        EndpointConnectionError(endpoint_url="https://x"),
        ConnectionClosedError(endpoint_url="https://x"),
        client_error("ModelErrorException"),
    ],
)
def test_transient_errors_are_retried(error):
    outcomes = [error, {"ok": True}]

    class Client:
        def converse(self, **request):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    result = converse(Client(), {}, _run_config())

    assert (result.response, result.attempts) == ({"ok": True}, 2)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def test_logs_never_contain_document_derived_text(run, run_dir, task_dir, capsys):
    schema = {
        "type": "object",
        "properties": {
            "tags": {"type": "object", "additionalProperties": {"type": "integer"}}
        },
    }
    (task_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (task_dir / "expected" / "a.json").unlink()

    def extract(request):
        text = request["messages"][0]["content"][0]["text"]
        first_doc = "SECRET-A" in text
        if request["modelId"] == "us.vendor.bad":
            if first_doc:
                return {"tags": {"SECRET-KEY": "SECRET-VALUE"}}
            return RuntimeError("SECRET-EXCEPTION")
        if first_doc:
            return {"tags": {}, "SECRET-EXTRA": 1}
        error = client_error("ValidationException")
        error.response["Error"]["Message"] = "SECRET-SERVICE"
        return error

    assert run(FakeBedrock(extract=extract, judge=lambda req: verdict("tags"))) == 1

    captured = capsys.readouterr()
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    for output in (log, captured.out, captured.err):
        assert "SECRET" not in output
    assert "$.tags.<key> violates 'type'" in log
    assert "extract: ValidationException" in log
    assert "extract: RuntimeError" in log
    assert "UnscoredFields (fields: 1 undeclared)" in log
    full = (run_dir / "results.jsonl").read_text(encoding="utf-8")
    for detail in ("SECRET-SERVICE", "SECRET-EXCEPTION", "SECRET-EXTRA"):
        assert detail in full


def test_invalid_expected_answer_message_hides_values(task_dir):
    (task_dir / "expected" / "a.json").write_text(
        '{"title": "t", "count": "SECRET"}', encoding="utf-8"
    )
    with pytest.raises(TaskError) as info:
        load_task(task_dir)
    assert "SECRET" not in str(info.value)


# --------------------------------------------------------------------------- #
# Schema robustness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "$ref": "#"},
        {
            "type": "object",
            "allOf": [{"$ref": "#/$defs/a"}],
            "$defs": {"a": {"$ref": "#/$defs/a"}},
        },
        {
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/a"}},
            "$defs": {
                "a": {"anyOf": [{"$ref": "#/$defs/b"}]},
                "b": {"$ref": "#/$defs/a"},
            },
        },
        {"type": "object", "properties": {"x": {"$ref": "other.json#/a"}}},
        {"type": "object", "properties": {"x": {"$ref": "#missing-anchor"}}},
        {"type": "object", "properties": {"x": {"$dynamicRef": "#x"}}},
    ],
)
def test_dry_run_rejects_schemas_that_break_validation(run, task_dir, schema):
    (task_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    assert run(FakeBedrock(), "--dry-run") == 2


def test_data_bound_recursion_and_ref_like_values_are_allowed(task_dir):
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": ["string", "null"], "examples": [{"$ref": "not-a-ref"}]},
            "count": {"type": ["integer", "null"]},
            "child": {"$ref": "#"},
        },
    }
    (task_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    load_task(task_dir)


def test_validator_crash_keeps_extraction_and_tokens(run, run_dir, monkeypatch):
    def explode(*args):
        raise RecursionError("too deep")

    monkeypatch.setattr(runner, "validate_instance", explode)

    assert run(FakeBedrock()) == 1

    record = _records(run_dir)["a.md||vendor.good"]
    assert record["status"] == "schema_invalid"
    assert record["extraction"] == {"title": "Alpha", "count": 1}
    assert record["extraction_input_tokens"] == 10
    assert record["schema_errors"][0]["rule"] == "RecursionError"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_unset_sampling_params_are_omitted(run):
    client = FakeBedrock()
    assert run(client) == 0
    for request in client.requests:
        assert request["inferenceConfig"].keys() == {"maxTokens"}


def test_set_sampling_params_are_sent(run, config_path):
    _edit(
        config_path,
        "max_tokens: 100",
        "max_tokens: 100\n  temperature: 0.0\n  top_p: null",
    )
    client = FakeBedrock()
    assert run(client) == 0
    assert _extraction_calls(client)[0]["inferenceConfig"] == {
        "maxTokens": 100,
        "temperature": 0.0,
    }


def test_shipped_config_leaves_judge_sampling_unset():
    judge = load_config(ROOT / "config.yaml").judge
    assert (judge.temperature, judge.top_p) == (None, None)


@pytest.mark.parametrize("value", ["'false'", "0", "null", "sometimes"])
def test_non_boolean_resume_is_rejected(config_path, value):
    _edit(config_path, "max_retries: 3", f"max_retries: 3\n  resume: {value}")
    with pytest.raises(ConfigError, match="run.resume"):
        load_config(config_path)


def test_readme_documents_gitignore_limits():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "`--docs-dir` folder or" in readme


# --------------------------------------------------------------------------- #
# Exit codes and authentication
# --------------------------------------------------------------------------- #
def test_exit_code_when_no_cell_succeeds(run):
    assert run(FakeBedrock(extract=lambda req: client_error("ValidationException"))) == 1


@pytest.mark.parametrize(
    "error", [NoCredentialsError(), client_error("ExpiredTokenException")]
)
def test_credential_errors_abort_the_run(run, run_dir, config_path, error):
    _edit(config_path, "concurrency: 2", "concurrency: 1")

    def slow_error(request):
        time.sleep(0.2)
        return error

    client = FakeBedrock(extract=slow_error)

    assert run(client) == 4

    assert len(client.requests) < 4
    assert _metadata(run_dir)["status"] == "failed"


def test_one_model_without_access_does_not_abort(run, run_dir):
    def extract(request):
        if request["modelId"] == "us.vendor.bad":
            return client_error("AccessDeniedException")
        return {"title": "Alpha", "count": 1}

    assert run(FakeBedrock(extract=extract)) == 0
    assert _metadata(run_dir)["cells_by_status"] == {"ok": 2, "extraction_failed": 2}


def test_resume_of_one_denied_model_does_not_cancel_pending_judging(run, run_dir):
    def extract(request):
        if request["modelId"] == "us.vendor.bad":
            return client_error("AccessDeniedException")
        return {"title": "Alpha", "count": 1}

    assert run(FakeBedrock(extract=extract, judge=lambda req: verdict())) == 1

    assert run(FakeBedrock(extract=extract)) == 0
    assert _metadata(run_dir)["cells_by_status"] == {"ok": 2, "extraction_failed": 2}


def test_deeply_nested_output_is_persisted(run, run_dir, task_dir):
    schema = {"type": "object", "properties": {"child": {"$ref": "#"}}}
    (task_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (task_dir / "expected" / "a.json").unlink()
    nested: dict = {}
    for _ in range(450):
        nested = {"child": nested}

    run(FakeBedrock(extract=lambda req: nested, judge=lambda req: verdict("child")))

    records = _records(run_dir)
    assert len(records) == 4
    assert all(r["extraction"] and r["extraction_input_tokens"] for r in records.values())
    assert _metadata(run_dir)["status"] == "completed"


@pytest.mark.parametrize("target", ["extract", "judge"])
def test_access_denied_for_everything_aborts(run, run_dir, target):
    handler = {target: lambda req: client_error("AccessDeniedException")}

    assert run(FakeBedrock(**handler)) == 4
    assert _metadata(run_dir)["status"] == "failed"
