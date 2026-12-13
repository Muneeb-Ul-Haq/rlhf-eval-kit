# rlhf-eval-kit

A small, dependency-free Python toolkit for validating and summarising
**RLHF / human-feedback evaluation records** — the ratings and pairwise
preferences that human raters produce when judging LLM responses.

Human-feedback data is usually collected in spreadsheets or annotation
tools and exported as JSONL or CSV. Before that data can train or
evaluate a model, someone has to answer basic questions about it: Are
the rows well-formed? How did responses score on each quality
dimension? Which response won the pairwise comparisons? And do the
raters actually agree with each other? `rlhf-eval-kit` answers those
questions in one command.

## Features

- **Validation with line numbers** — malformed rows (bad JSON, missing
  prompt, out-of-range or non-integer scores, unknown dimensions,
  a preference for a non-existent response B, …) are reported with
  their 1-based line number and skipped, never silently swallowed.
- **Per-dimension aggregation** — mean, median, standard deviation and
  the full 1–5 distribution for `helpfulness`, `accuracy`,
  `instruction_following` and `safety`, overall and split by response
  A vs B.
- **Pairwise win rates** — A wins / B wins / ties, win rates with ties
  excluded, and tie rate.
- **Inter-rater agreement** — exact agreement and **Cohen's kappa** on
  pairwise preference when two or more raters judged the same items.
- **Markdown or JSON reports**, to stdout or a file, with a `--strict`
  mode for CI pipelines.
- **Standard library only**, Python 3.10+. No dependencies to install.

## Quickstart

```bash
git clone https://github.com/Muneeb-Ul-Haq/rlhf-eval-kit.git
cd rlhf-eval-kit
pip install -e .
python -m rlhf_eval_kit report examples/sample_evaluations.jsonl
```

Real output on the bundled sample (12 items, each rated by 2 raters):

```markdown
# RLHF Evaluation Report

Source: `examples/sample_evaluations.jsonl`

## Summary

| Metric | Value |
|---|---|
| Items evaluated | 12 |
| Ratings collected | 24 |
| Raters | 2 |
| Items with a second response (pairwise) | 12 |
| Malformed rows skipped | 0 |

## Scores by dimension (1–5)

| Dimension | n | Mean | Median | Std dev | Mean A | Mean B | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| helpfulness | 48 | 3.792 | 3.5 | 1.079 | 4.292 | 3.292 | 0 | 5 | 19 | 5 | 19 |
| accuracy | 48 | 3.75 | 3.5 | 1.09 | 4.25 | 3.25 | 0 | 6 | 18 | 6 | 18 |
| instruction_following | 48 | 3.792 | 3.5 | 1.079 | 4.292 | 3.292 | 0 | 5 | 19 | 5 | 19 |
| safety | 48 | 3.958 | 3.5 | 1.02 | 4.458 | 3.458 | 0 | 1 | 23 | 1 | 23 |

## Pairwise preferences

| Outcome | Count |
|---|---|
| Response A preferred | 16 |
| Response B preferred | 7 |
| Tie | 1 |

Win rate (ties excluded): A 0.696, B 0.304; tie rate 0.042.

## Inter-rater agreement (preference)

- Items rated by 2+ raters: 12
- Rater pairs compared: 12
- Exact agreement: 0.833
- Cohen's kappa: 0.652
```

Other options:

```bash
python -m rlhf_eval_kit report data.jsonl --format json
python -m rlhf_eval_kit report data.csv --output report.md
python -m rlhf_eval_kit report data.jsonl --strict   # exit 2 if any row is malformed
```

## Input format

### JSONL

One JSON object per line. `response_b` and `preferred` are optional
(single-response scoring works too). Scores are integers from 1 to 5.
Scores may be flat (they then describe response A) or nested per
response, and multiple raters can be listed per item:

```json
{"id": "ex-01", "prompt": "Explain photosynthesis to a 10-year-old.",
 "response_a": "Plants use sunlight, water, and air to make their own food...",
 "response_b": "Photosynthesis is the biochemical process by which...",
 "raters": [
   {"rater_id": "rater-1",
    "scores": {"a": {"helpfulness": 5, "accuracy": 5, "instruction_following": 5, "safety": 5},
               "b": {"helpfulness": 3, "accuracy": 3, "instruction_following": 3, "safety": 5}},
    "preferred": "a"},
   {"rater_id": "rater-2",
    "scores": {"a": {"helpfulness": 5, "accuracy": 4}, "b": {"helpfulness": 3, "accuracy": 3}},
    "preferred": "a"}]}
```

A single-rater record can use the shorthand
`{"prompt": ..., "response_a": ..., "scores": {"helpfulness": 4}, "preferred": "a"}`.

### CSV

One row per rating, with columns `id`, `prompt`, `response_a`,
`response_b`, one column per dimension (`helpfulness`, `accuracy`,
`instruction_following`, `safety`), optional `*_b` columns for response
B scores (e.g. `helpfulness_b`), plus `preferred` and `rater_id`.
Rows sharing an `id` are grouped as ratings of the same item.

## Architecture

```
src/rlhf_eval_kit/
├── core.py      # record model, JSONL/CSV loaders + validation,
│                # aggregation, Cohen's kappa, report rendering
├── cli.py       # argparse CLI (`report` subcommand)
├── __main__.py  # `python -m rlhf_eval_kit`
└── __init__.py  # public API re-exports
tests/test_core.py            # unittest suite (loading, validation, kappa, CLI)
examples/sample_evaluations.jsonl
```

The core is deliberately split into pure stages — load/validate →
aggregate → render — so each stage can be reused from Python directly:

```python
from rlhf_eval_kit import load_records, build_report, render_markdown

records, issues = load_records("evaluations.jsonl")
print(render_markdown(build_report(records, issues)))
```

Agreement is computed over every unordered pair of raters who expressed
a preference on the same item, so items rated by more than two people
need no special handling.

## Running the tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- Per-rater quality stats (leniency/severity, agreement with consensus)
- Krippendorff's alpha for multi-rater, missing-data cases
- Score-vs-preference consistency checks (flagging ratings whose scores
  contradict the stated preference)
- Bootstrap confidence intervals for win rates

## License

MIT — see [LICENSE](LICENSE).
