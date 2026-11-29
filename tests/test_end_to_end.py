"""End-to-end runs through the CLI with a fake Bedrock client (no network)."""

import csv
import json

import pytest
from conftest import FakeBedrock, client_error, verdict

import main as cli
from src.run_state import latest_records, terminate_last_line


@pytest.fixture
def run(task_dir, config_path):
    def _run(client, *extra, run_id="r1"):
        argv = ["--task", str(task_dir), "--config", str(config_path), "--run-id", run_id]
        return cli.main(argv + list(extra), client=client)

    return _run


@pytest.fixture
def run_dir(tmp_path):
    return tmp_path / "out" / "demo" / "r1"


def _summary(run_dir):
    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as fh:
        return {row["model_label"]: row for row in csv.DictReader(fh)}


def _metadata(run_dir):
    return json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))


def _bad_model_is_invalid(request):
    if request["modelId"] == "us.vendor.bad":
        return {"title": "Alpha", "count": "SECRET-VALUE"}
    return {"title": "Alpha", "count": 1}


def test_full_run_outputs(run, run_dir, capsys):
    client = FakeBedrock(extract=_bad_model_is_invalid)

    assert run(client) == 0

    rows = _summary(run_dir)
    assert rows["Good"]["rank"] == "1"
    assert rows["Good"]["success_rate"] == "1.0"
    assert rows["Bad"]["success_rate"] == "0.0"
    assert rows["Bad"]["cells_schema_invalid"] == "2"
    assert rows["Bad"]["accuracy_avg"] == "0.5"  # computed although schema-invalid
    assert rows["Bad"]["judge_input_tokens"] == "0"

    # Schema-invalid extractions never reach the judge.
    judge_calls = [r for r in client.requests if r["modelId"] == "vendor.judge"]
    assert len(judge_calls) == 2
    judge_text = judge_calls[0]["messages"][0]["content"][0]["text"]
    for part in ("Extract.", "{document}", '"additionalProperties"', "SECRET-"):
        assert part in judge_text

    records = latest_records(run_dir / "results.jsonl")
    ok = records["a.md||vendor.good"]
    assert ok["accuracy"] == 1.0
    assert ok["extraction_time_ms"] is not None
    assert ok["extraction_total_time_ms"] >= ok["extraction_time_ms"]
    assert records["b.md||vendor.good"]["accuracy"] is None

    log = (run_dir / "run.log").read_text(encoding="utf-8")
    console = capsys.readouterr().out
    assert 'doc=a.md model="Good" id=vendor.good status=ok schema=valid accuracy=1.00' in log
    assert "extract: in=10 out=5" in log
    assert 'judge:   model="Judge"' in log
    assert "$.count violates 'type'" in log
    assert "SECRET" not in log and "SECRET" not in console
    assert log.strip() in console

    for name in ("system.md", "user.md", "schema.json"):
        assert (run_dir / "snapshot" / name).is_file()
    meta = _metadata(run_dir)
    assert meta["cells_total"] == meta["cells_recorded"] == 4
    assert meta["cells_by_status"] == {"ok": 2, "schema_invalid": 2}


def test_retries_are_counted(run, run_dir):
    seen: set[str] = set()

    def throttled_once(request):
        if request["modelId"] not in seen:
            seen.add(request["modelId"])
            return client_error("ThrottlingException")
        return {"title": "Alpha", "count": 1}

    assert run(FakeBedrock(extract=throttled_once), "--limit", "1") == 0
    attempts = [
        r["extraction_attempts"] for r in latest_records(run_dir / "results.jsonl").values()
    ]
    assert attempts == [2, 2]


def test_judge_failure_does_not_lower_success(run, run_dir):
    assert run(FakeBedrock(judge=lambda req: verdict())) == 1  # no cell is ok
    row = _summary(run_dir)["Good"]
    assert row["cells_judge_failed"] == "2"
    assert row["success_rate"] == row["schema_valid_rate"] == "1.0"
    assert row["faithfulness_avg"] == ""


def test_resume_retries_non_ok_dedupes_and_survives_truncation(run, run_dir):
    def first_extract(request):
        if request["modelId"] == "us.vendor.bad":
            return client_error("AccessDeniedException")
        return {"title": "Alpha", "count": 1}

    judged: list[int] = []

    def first_judge(request):
        judged.append(1)
        return verdict() if len(judged) == 1 else verdict("title", "count")

    assert run(FakeBedrock(extract=first_extract, judge=first_judge)) == 0
    assert _metadata(run_dir)["cells_by_status"] == {
        "ok": 1,
        "judge_failed": 1,
        "extraction_failed": 2,
    }

    # Simulate a crash in the middle of a write, inside a multi-byte character.
    jsonl = run_dir / "results.jsonl"
    with jsonl.open("ab") as fh:
        fh.write(b'{"cell_id": "a.md||vendor.good", "status": "\xc3')

    second = FakeBedrock()
    assert run(second) == 0

    # Two failed extractions are redone; the judge_failed cell is only re-judged.
    assert len([r for r in second.requests if r["modelId"] != "vendor.judge"]) == 2
    assert len([r for r in second.requests if r["modelId"] == "vendor.judge"]) == 3
    assert len(latest_records(jsonl)) == 4
    meta = _metadata(run_dir)
    assert meta["cells_by_status"] == {"ok": 4}
    assert meta["cells_total"] == meta["cells_recorded"] == 4
    assert meta["cells_evaluated_last_invocation"] == 3
    rows = _summary(run_dir)
    assert {r["cells_total"] for r in rows.values()} == {"2"}
    assert {r["cells_ok"] for r in rows.values()} == {"2"}

    third = FakeBedrock()
    assert run(third) == 0
    assert third.requests == []
    assert _metadata(run_dir)["cells_by_status"] == {"ok": 4}


def test_terminate_last_line(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_bytes(b'{"cell_id": "x"}\n{"cell')
    terminate_last_line(path)
    terminate_last_line(path)
    assert path.read_bytes().endswith(b'{"cell\n')
    assert list(latest_records(path)) == ["x"]


@pytest.mark.parametrize(
    "file",
    ["system.md", "user.md", "schema.json", "docs/a.md", "expected/a.json"],
)
def test_resume_refused_when_inputs_change(run, task_dir, capsys, file):
    assert run(FakeBedrock()) == 0
    path = task_dir / file
    if file == "schema.json":
        schema = json.loads(path.read_text(encoding="utf-8"))
        schema["title"] = "changed"
        path.write_text(json.dumps(schema), encoding="utf-8")
    elif file.startswith("expected"):
        path.write_text('{"title": "Other", "count": 1}', encoding="utf-8")
    else:
        path.write_text(path.read_text(encoding="utf-8") + " changed", encoding="utf-8")

    client = FakeBedrock()
    assert run(client) == 3
    assert client.requests == []
    assert "resume error" in capsys.readouterr().err


@pytest.mark.parametrize(
    "old, new",
    [
        ("max_tokens: 100", "max_tokens: 200"),
        ("id: vendor.judge", "id: vendor.other-judge"),
    ],
)
def test_resume_refused_when_settings_change(run, config_path, old, new):
    assert run(FakeBedrock()) == 0
    text = config_path.read_text(encoding="utf-8")
    assert old in text
    config_path.write_text(text.replace(old, new), encoding="utf-8")
    assert run(FakeBedrock()) == 3


def test_resume_reuses_docs_dir_and_limit(run, run_dir, tmp_path):
    other = tmp_path / "other-docs"
    other.mkdir()
    (other / "x.md").write_text("x", encoding="utf-8")
    (other / "y.md").write_text("y", encoding="utf-8")
    assert run(FakeBedrock(), "--docs-dir", str(other), "--limit", "1") == 0

    client = FakeBedrock()
    assert run(client) == 0

    assert client.requests == []
    meta = _metadata(run_dir)
    assert meta["docs_dir"] == str(other.resolve())
    assert (meta["limit"], meta["documents"], meta["cells_total"]) == (1, ["x.md"], 2)


def test_metadata_is_written_at_start(run, run_dir):
    seen = []

    def inspect(request):
        seen.append(_metadata(run_dir)["status"])
        return {"title": "Alpha", "count": 1}

    assert run(FakeBedrock(extract=inspect)) == 0
    assert set(seen) == {"running"}


def test_dry_run_calls_nothing_and_writes_nothing(run, tmp_path, monkeypatch, capsys):
    import boto3

    def forbidden(*args, **kwargs):
        raise AssertionError("dry run must not create an AWS session")

    monkeypatch.setattr(boto3, "Session", forbidden)
    client = FakeBedrock()

    assert run(client, "--dry-run") == 0

    assert client.requests == []
    assert not (tmp_path / "out").exists()
    assert "2 docs x 2 models = 4 cells" in capsys.readouterr().out
