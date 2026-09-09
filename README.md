# prompt-eval

Evaluate a single extraction prompt across many Bedrock models over a set of
JSON documents in S3, then score every extraction with an LLM judge
(faithfulness + relevance, no ground truth required).

## What it does

```
S3 (JSON docs)                Bedrock Converse                 Bedrock Converse
     │                        (forced tool schema)             (judge, forced schema)
     ▼                                ▼                                 ▼
 loader.py  ──►  runner.py  ──►  extractor.py  ──►  judge.py  ──►  results.jsonl
                    │                                                   │
                    └────────────────  reporter.py  ────────────────────┘
                                           │
                              summary.csv + run-metadata.json
                                           │
                                        S3 upload
```

For every `(document × model)` cell:
1. **Extract** — the model is invoked via the Converse API and *forced*
   (`toolChoice`) to fill in your extraction tool schema, so all models return
   the same JSON shape.
2. **Judge** — a single fixed strong model scores the extraction per field:
   - **faithfulness** (0–1): is the value supported by the source document?
   - **relevance** (0–1): is the value present in the source and sensible?
   - plus a cited **evidence** span per field, so verdicts are auditable.
3. **Record** — the cell is appended to `results.jsonl` (a resumable checkpoint).

Finally, the reporter aggregates per model into a ranked `summary.csv` and
uploads the raw JSONL + CSV + metadata to S3.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```

AWS credentials come from the standard chain (env vars, SSO profile, instance
role). Set `aws.profile` in `config.yaml` to use a specific profile.

## Configure

Edit `config.yaml`:
- `input` / `output` — your S3 buckets and prefixes.
- `prompt.system` and `prompt.user_template` — paste your real prompt.
  Use `{document}` in the user template where the document body should go.
- `extraction_tool.input_schema` — paste your real JSON Schema (the fields you
  extract). This is the tool all models are forced to call.
- `models` — the models under test (verified ACTIVE in your account).
- `judge` — the scoring model (default: Claude Opus 5).
- `run` — concurrency, retries, and `resume`.

## Run

Validate config and preview the matrix without calling AWS:

```bash
python main.py --config config.yaml --dry-run
```

Full run (uploads to S3):

```bash
python main.py --config config.yaml
```

Run but keep results local only:

```bash
python main.py --config config.yaml --no-upload
```

Resume an interrupted run (reuse its id; finished cells are skipped):

```bash
python main.py --config config.yaml --run-id 2026-09-02T17-00-00Z
```

## Output

```
out/<run-id>/
├── results.jsonl        # one line per (doc × model): extraction, scores, tokens, latency, errors
├── summary.csv          # one row per model, ranked by faithfulness then relevance
└── run-metadata.json    # config snapshot for the run
```

The CSV is what you open to pick the winner. The JSONL is the full audit trail
for any cell you want to inspect (including the judge's per-field evidence).

## Notes on methodology

- The judge is an LLM, so scores are *judgments*, not absolute truth. Keeping a
  single strong fixed judge (ideally a different family from the models under
  test) reduces self-preference bias.
- Faithfulness is scored per field with a required evidence quote, which makes
  hallucinated values easy to spot rather than hidden behind a single number.
- 20 docs × ~10 models = ~200 cells × 2 calls = ~400 Bedrock calls. Concurrency
  and retry/backoff are tuned conservatively to avoid throttling.
