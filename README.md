# promptcheck

Golden-case **regression tests for LLM prompts**. Write prompt templates with `{{ placeholders }}`, list input/expected-behaviour cases in a JSON suite, run them through a provider, and check the outputs with assertions. Save a baseline and `promptcheck` tells you exactly what changed: new regressions, fixed cases, and outputs that silently drifted.

Offline-first: the built-in `mock` provider needs no API key, so prompt suites can run in CI and unit tests. Real runs go through any OpenAI-compatible `/chat/completions` endpoint. Zero third-party dependencies, Python 3.10+.

```
$ python -m promptcheck run examples/cases.json
promptcheck: support-replies
provider: mock (gpt-4o-mini)

PASS  refund-in-window  (0 ms)
PASS  digital-no-refund  (0 ms)
PASS  lost-parcel  (0 ms)

3/3 passed, 0 failed, avg 0 ms, estimated cost $0.000119
```

A failing run looks like this:

```
$ python -m promptcheck run cases.json
promptcheck: ticket-summary
provider: mock

PASS  refund-window  (0 ms)
FAIL  must-mention-order  (0 ms)
      contains: expected output to contain '#B-77'

1/2 passed, 1 failed, avg 0 ms
```

## Features

- **Prompt templates** - `{{ message }}` or nested `{{ user.name }}` placeholders, rendered per case; a missing variable fails only that case.
- **Assertions without a model in the loop** - substring, regex, exact match, prefix/suffix, length limits, JSON validity and a built-in JSON Schema subset.
- **Pluggable providers** - `mock` (deterministic, offline), `openai` (any OpenAI-compatible chat completions API).
- **Baseline diffing** - snapshot a passing run, then flag regressions (`passed -> failed`), fixes, drifted outputs and added/removed cases.
- **Reports** - plain text, Markdown, or JSON; write them to a file for CI artefacts.
- **CI friendly** - exit code `0` all green, `1` failures or regressions, `2` bad suite/config.

## Installation

```bash
# run from a checkout
python -m promptcheck --help
python -m promptcheck run examples/cases.json

# or install (provides the `promptcheck` command)
pip install -e .
promptcheck run examples/cases.json
```

## Quick start

1. Write a prompt template, e.g. `prompt.txt`:

   ```
   Reply to the customer using ONLY the policy below. Return JSON with
   "intent" and "reply".

   Customer message: {{ message }}
   ```

2. Write a suite next to it. Paths in `"prompt"` are relative to the suite file:

   ```json
   {
     "name": "support-replies",
     "prompt": "prompt.txt",
     "provider": "mock",
     "model": "gpt-4o-mini",
     "pricing": {"input_per_mtok": 0.15, "output_per_mtok": 0.6},
     "cases": [
       {
         "id": "refund-in-window",
         "vars": {"message": "My book arrived 3 days ago, can I get a refund?"},
         "mock_output": "{\"intent\": \"refund\", \"reply\": \"Yes - within 14 days.\"}",
         "assert": [
           {"type": "json_valid", "schema": {"type": "object", "required": ["intent", "reply"]}},
           {"type": "regex", "value": "14 days"}
         ]
       }
     ]
   }
   ```

   `mock_output` is only used by the `mock` provider. Switch `"provider": "openai"` (or pass `--provider openai`) and the same case is sent to a real model.

3. Run it:

   ```bash
   python -m promptcheck run cases.json
   python -m promptcheck run cases.json --provider openai --model gpt-4o-mini
   ```

## Suite reference

| Field | Required | Meaning |
| --- | --- | --- |
| `prompt` | yes | Path to the prompt template, relative to the suite file. |
| `cases` | yes | Non-empty list of cases; every case needs a unique `id`. |
| `name` | no | Suite name for reports (default: the suite file stem). |
| `provider` | no | Default provider: `mock` or `openai` (default `mock`). |
| `model` | no | Model name forwarded to the provider. |
| `temperature` | no | Sampling temperature (default `0`). |
| `mock_response` | no | Suite-level fallback output for the `mock` provider. |
| `pricing` | no | `{"input_per_mtok": x, "output_per_mtok": y}` to estimate cost in USD. |
| case `vars` | no | Values for the `{{ placeholders }}` (object). |
| case `mock_output` | no | Output returned for this case by the `mock` provider. |
| case `assert` | no | List of assertions; all must pass for the case to pass. |

### Assertions

| `type` | Extra field | Passes when |
| --- | --- | --- |
| `contains` | `value` | output contains the substring |
| `not_contains` | `value` | output does not contain the substring |
| `regex` | `value` | Python regex matches anywhere (multiline flags) |
| `not_regex` | `value` | regex does not match |
| `equals` | `value` | output equals the value, ignoring surrounding whitespace |
| `starts_with` / `ends_with` | `value` | output (stripped) starts / ends with the value |
| `min_chars` / `max_chars` | `value` | output length is at least / at most the value |
| `json_valid` | `schema` (optional) | output parses as JSON and, if given, matches the schema |
| `json_schema` | `schema` | output parses as JSON and matches the schema |

The JSON Schema subset covers `type` (string or list), `enum`, `const`, `required`, `properties`, `additionalProperties` (bool or schema), `items`, `minItems`, `maxItems`, `minimum`, `maximum`, `minLength`, `maxLength`, `pattern`. Unknown keywords are ignored.

### Providers

- **`mock`** - never touches the network. Output resolution: `mock_output` of the case, else the suite's `mock_response`, else `[mock:<hash of the rendered prompt>]`.
- **`openai`** - `POST {OPENAI_BASE_URL}/chat/completions` with a single user message (the rendered prompt). Configure with `OPENAI_API_KEY` (required) and `OPENAI_BASE_URL` (default `https://api.openai.com/v1`). Usage numbers from the response feed the cost estimate; without them `promptcheck` falls back to a ~4-chars-per-token estimate.

## CLI reference

```
promptcheck run SUITE [--provider mock|openai] [--model NAME] [--temperature F]
                      [--jobs N] [--retries N] [--backoff SEC]
                      [--cache [FILE]] [--no-cache]
                      [--baseline FILE] [--save-baseline] [--compare-baseline]
                      [--report text|markdown|json] [-o FILE]
```

| Option | Description |
| --- | --- |
| `--provider` | `mock` or `openai`; defaults to the suite's `provider` (or `mock`). |
| `--model` | Overrides the suite's `model`. |
| `--temperature` | Overrides the suite's `temperature`. |
| `--jobs N` | Run N cases concurrently on a thread pool (default: 1, sequential). Results always come back in case order. |
| `--retries N` | Retry transient provider failures up to N extra times (default: 3). Only 429 / 5xx / network errors are retried. |
| `--backoff SEC` | Base retry backoff in seconds; grows as `backoff * 2**(n-1)` with jitter, capped at 8s. |
| `--cache [FILE]` | Cache provider responses to FILE (default: `.promptcheck/cache.json`). Keyed by provider, model, temperature and the rendered prompt. |
| `--no-cache` | Disable the response cache. |
| `--baseline FILE` | Baseline location (default: `.promptcheck/baseline.json`). |
| `--save-baseline` | Write the current run to the baseline file after the run. |
| `--compare-baseline` | Compare the run with the baseline before reporting; fails when a case regressed. |
| `--report` | `text` (default), `markdown`, or `json`. |
| `-o, --output` | Write the report to a file instead of stdout. |

### Concurrency, retries and the cache

- **Concurrency.** `--jobs 8` turns a 100-case suite from minutes into seconds. The
  provider must be thread-safe (the built-in ones are). One failing case never
  aborts the others; its error is recorded on that case.
- **Retries.** A 429, a 5xx or a connection error is retried with exponential
  backoff. 400/401/403 are *not* retried — the request itself is wrong. The
  result's `attempts` (and `retries`) tells you how many tries it took.
- **Cache.** With `--cache` a second run of the same suite costs zero tokens.
  The cache is re-checked against the assertions on every run, so a cached
  output can never hide a failing assertion. Delete the file or pass
  `--no-cache` to force fresh calls.

### Baseline workflow

```bash
# 1. record the reviewed behaviour
promptcheck run cases.json --save-baseline

# 2. after editing the prompt, check for regressions (and update in one go)
promptcheck run cases.json --compare-baseline
promptcheck run cases.json --compare-baseline --save-baseline
```

`--compare-baseline` classifies each case:

| Category | Meaning |
| --- | --- |
| **regression** | passed in the baseline, fails now (always fails the run) |
| **fixed** | failed in the baseline, passes now |
| **changed output** | passes in both runs, but the output text differs |
| **new / removed case** | present only in the current run / only in the baseline |

## Library use

```python
from promptcheck import MockProvider, compare_baseline, load_baseline, load_suite, run_suite, save_baseline, render_markdown

suite = load_suite("cases.json")
run = run_suite(suite, MockProvider(suite.mock_response))
print(run.passed_count, "/", run.total, "passed")

save_baseline(".promptcheck/baseline.json", run)
diff = compare_baseline(load_baseline(".promptcheck/baseline.json"), run)
print(render_markdown(run, diff))
```

Lower-level pieces are importable too: `render()`, `evaluate()`, `evaluate_all()`, `validate()` (JSON Schema subset), `OpenAICompatibleProvider`.

## Limitations

- Chat completions only: one user message per case, no tool calling, system message, streaming, retries or parallelism.
- Baseline files store full case outputs in plain text - review before committing outputs that contain sensitive data.
- Cost figures are estimates: exact when the provider reports token usage, otherwise based on character counts.
- Regex assertions use Python's `re` syntax.

## Project layout

```
promptcheck/
  template.py         {{ variable }} rendering
  assertions.py       assertion handlers
  jsonschema_lite.py  JSON Schema subset validator
  providers.py        mock + OpenAI-compatible providers
  runner.py           suite loading and execution
  baseline.py         snapshots and regression diffing
  report.py           text / Markdown / JSON reports
  cli.py              argument parsing and the `promptcheck` entry point
examples/             runnable offline suite (prompt.txt + cases.json)
tests/                unit tests + end-to-end CLI tests
```

## Development

```bash
python -m unittest discover -s tests -v
```

## License

MIT
