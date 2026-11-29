# prompt-eval

Compare how several Bedrock models perform an extraction task. The engine is
domain-agnostic: each client or use case is a **task folder** with its own
prompts, schema and documents. Everything runs on local files; the only AWS
service used is Bedrock.

## Quick start

Tested with Python 3.13 (the pinned PyYAML has no wheel for 3.14).

```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py --task tasks/example --dry-run   # validate, no calls, no credentials
python main.py --task tasks/example             # real run (Bedrock calls cost money)
```

AWS credentials come from the standard chain; set `aws.profile` in `config.yaml`
to use a specific profile.

| Option | Meaning |
|--------|---------|
| `--task DIR` | Task folder (required) |
| `--config FILE` | Engine config, default `config.yaml` |
| `--docs-dir DIR` | Read documents from `DIR` instead of `<task>/docs` |
| `--limit N` | Only the first N documents (sorted by name) |
| `--run-id ID` | Name a run, or resume it |
| `--dry-run` | Validate config and task files, print the matrix size |

| Exit code | Meaning |
|-----------|---------|
| 0 | Run completed with at least one `ok` cell (or dry run passed) |
| 1 | Run completed but no cell is `ok` |
| 2 | Invalid config, task or documents |
| 3 | Resume refused |
| 4 | Run failed: credential error, access denied to the judge or to every model, disk error |
| 130 | Interrupted |

`temperature` and `top_p` are optional in `inference_params` and `judge`; unset
values are not sent. The judge leaves them unset because Claude Opus 4.7 and
later reject sampling parameters.

## Add a new client

1. Copy `tasks/example/` to `tasks/<client>/` (git ignores it, so client data
   stays local).

   **Only `tasks/<client>/` and `out/` are gitignored.** A `--docs-dir` folder or
   a custom `output.local_dir` inside the repo is not: keep them outside the repo
   or add them to `.gitignore` before committing.
2. Write `system.md` and `user.md`. `user.md` must contain `{document}`; other
   braces are left as they are.
3. Write `schema.json`: the JSON Schema of the extraction (root `"type": "object"`,
   only local `$ref`). Recommended: every field required but nullable, and
   `"additionalProperties": false`.
4. Put UTF-8 text documents in `docs/*.md` (subfolders are included).
5. Optional: add correct answers as `expected/<doc-name>.json`
   (`docs/a/b.md` matches `expected/a/b.json`). They must satisfy the schema.
6. Run with `--dry-run`, then try `--limit 1` before the full matrix.

## Layout

```
config.yaml            engine only: aws, models, inference_params, judge, run, output
tasks/<name>/
  system.md  user.md  schema.json
  docs/*.md
  expected/*.json      optional
out/<name>/<run-id>/
  results.jsonl        one record per evaluated cell (full audit trail)
  summary.csv          one ranked row per model
  run.log              same cell log as the console
  run-metadata.json    settings, fingerprint, cell counts
  snapshot/            system.md, user.md, schema.json used by the run
```

`results.jsonl`, `summary.csv` and `run-metadata.json` can contain document data.
Console output and `run.log` show only error codes, exception types and
schema-declared field names; full error detail stays in `results.jsonl` (and in
`run-metadata.json` for run-level failures). File names are logged.

## Architecture

```
 config.yaml      tasks/<name>/
      |                |
   config.py    task.py + loader.py
      \________________/
              |
          main.py ---------> run_state.py (fingerprint, metadata, checkpoint)
              |
          runner.py   for each (document x model):
              |
              v
   extractor.py  --Converse, forced tool-->  Bedrock (model under test)
              |
   validation.py  schema check + expected comparison
              |   schema invalid? stop here
              v
   judge.py      --Converse, forced tool-->  Bedrock (judge)
              |
              v
   results.jsonl --> reporter.py --> summary.csv + run.log
```

`bedrock.py` holds the client and the shared retry/timing logic.

## Cell status

| Status | Meaning | Counts against the model |
|--------|---------|--------------------------|
| `ok` | Valid extraction, judged | no |
| `extraction_failed` | Call failed or no tool call returned | yes |
| `truncated` | Model stopped at `max_tokens`; not judged | yes |
| `schema_invalid` | Extraction violates the schema; not judged | yes |
| `judge_failed` | Judge call failed or did not score every field | no |

## Metrics (`summary.csv`)

| Column | Definition |
|--------|------------|
| `success_rate` | (`ok` + `judge_failed`) / all cells |
| `schema_valid_rate` | (`ok` + `judge_failed`) / (`ok` + `judge_failed` + `schema_invalid`) |
| `accuracy_avg` | Mean accuracy over all cells with an expected answer. No extraction counts as 0; schema-invalid and truncated extractions are compared as returned. Empty if no expected answers |
| `faithfulness_avg` | Judge: values (or nulls) supported by the document; `ok` cells only |
| `relevance_avg` | Judge: values match what the instructions ask for; `ok` cells only |
| `cells_*` | Cell counts per status |
| `extraction_latency_p50_ms` | Median time of successful extraction attempts |
| `extraction_*_tokens`, `judge_*_tokens` | Token totals of the reported records |

**Accuracy** compares leaf by leaf: matched leaves / total leaves. Objects match
by key, arrays by position (order matters); missing and extra entries count as
errors. The only normalization is trimming strings and comparing int/float
numerically (`1 == 1.0`; booleans are not numbers). Case, accents and date
formats must match, so state the expected format in the prompt.

**Judge** scores every top-level schema property (and any extra extracted key),
so omissions are visible. A missing, non-numeric or out-of-range (outside 0-1)
score, or a truncated verdict, makes the cell `judge_failed`. Scores are model
judgments, not ground truth.

**Schema** problems that would break validation (invalid schema, unresolvable or
non-local `$ref`, endless `$ref` loops, `$dynamicRef`, nested `$id`) are rejected
by `--dry-run`. Recursion through `properties` or `items` is allowed.

## Ranking

Models are sorted by, in order:

1. `success_rate`
2. `accuracy_avg`
3. `faithfulness_avg`
4. `relevance_avg`

Higher is better; a missing value ranks below a real `0.0`. Reliability comes
first, so a model cannot win because its failed cells are left out of the
quality averages. Tied models share a rank and are listed by label.

**Incomplete ranking:** while any cell is `judge_failed`, faithfulness and
relevance are not used for ranking (only steps 1 and 2), so a judge failure never
puts a model below another. A warning is printed; resume the run to fix it.

## Resume

Re-run with the same `--task` and `--run-id`.

- `ok` cells are skipped.
- `judge_failed` cells are only judged again, using the stored extraction.
- All other cells are extracted again.
- Reports use only the latest record of each cell. Token totals therefore
  exclude superseded attempts and are not a billing total.
- `--docs-dir` and `--limit` are stored and reused when omitted.
- A truncated last line in `results.jsonl` is ignored and does not corrupt the
  next record.
- Resume is **refused** if any of these changed: prompts, schema, selected
  documents or their content, their expected answers, region, inference
  parameters, judge model/parameters, or the built-in judge prompt. Start a new
  run id instead.
- Models may be added or removed: new ones are evaluated, removed ones are left
  out of the summary (their records stay in `results.jsonl`).
- `run.resume: false` re-extracts and re-judges every cell (same refusal rules).
  It must be `true` or `false`.

**Early stop:** on Ctrl+C, a write error or a run-wide auth error, queued cells
are cancelled, no new call starts, in-flight results are saved where possible and
the metadata status becomes `interrupted` or `failed`. Waiting for in-flight
calls can take a while. `summary.csv` is not rewritten, so ignore an older one
until a resume completes.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Tests use a fake Bedrock client and never touch the network.
