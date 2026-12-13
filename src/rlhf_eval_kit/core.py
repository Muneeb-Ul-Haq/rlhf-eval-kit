"""Core loading, validation, and aggregation logic for rlhf-eval-kit.

The toolkit works with human evaluation records for LLM responses, as
produced in RLHF / human-feedback workflows.  Each record contains a
prompt, one or two candidate responses, per-dimension Likert scores
(1-5), and optionally a pairwise preference.

Two input shapes are supported:

* JSONL -- one JSON object per line.  Scores may be given directly
  (``"scores": {...}``) for a single rater, or as a list of raters
  (``"raters": [{"rater_id": ..., "scores": {...}, "preferred": "a"}]``)
  when several people rated the same item.
* CSV -- one row per rating, with columns ``id``, ``prompt``,
  ``response_a``, ``response_b``, one column per score dimension,
  ``preferred`` and ``rater_id``.  Rows sharing an ``id`` are treated
  as ratings of the same item by different raters.

Malformed rows never abort a load: they are collected as
:class:`ValidationIssue` objects carrying the 1-based line number so a
data manager can fix the source file.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

DIMENSIONS = ("helpfulness", "accuracy", "instruction_following", "safety")
PREFERENCES = ("a", "b", "tie")
SCORE_MIN, SCORE_MAX = 1, 5


@dataclass
class Rating:
    """One rater's judgement of one item.

    ``scores_by_response`` maps "a"/"b" to per-dimension scores.  A flat
    ``scores`` object in the input is treated as scoring response A (the
    only response in single-response records).
    """

    rater_id: str
    scores_by_response: dict[str, dict[str, int]] = field(default_factory=dict)
    preferred: Optional[str] = None

    @property
    def scores(self) -> dict[str, int]:
        return self.scores_by_response.get("a", {})


@dataclass
class Record:
    """One evaluated item (a prompt and its candidate response(s))."""

    item_id: str
    prompt: str
    response_a: str
    response_b: Optional[str] = None
    ratings: list[Rating] = field(default_factory=list)
    line: int = 0


@dataclass
class ValidationIssue:
    line: int
    message: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"line {self.line}: {self.message}"


class RecordError(ValueError):
    """Raised internally when a single row is malformed."""


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _require_text(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RecordError(f"'{key}' is required and must be a non-empty string")
    return value.strip()


def _parse_dimension_scores(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RecordError("'scores' must be an object mapping dimension to score")
    scores: dict[str, int] = {}
    for dim, value in raw.items():
        if dim not in DIMENSIONS:
            raise RecordError(
                f"unknown score dimension '{dim}' (expected one of {', '.join(DIMENSIONS)})"
            )
        if isinstance(value, bool) or not isinstance(value, int):
            raise RecordError(f"score for '{dim}' must be an integer, got {value!r}")
        if not SCORE_MIN <= value <= SCORE_MAX:
            raise RecordError(
                f"score for '{dim}' must be between {SCORE_MIN} and {SCORE_MAX}, got {value}"
            )
        scores[dim] = value
    return scores


def _parse_scores(raw: Any, has_b: bool) -> dict[str, dict[str, int]]:
    """Accept flat scores (response A) or nested {"a": {...}, "b": {...}}."""
    if raw is None:
        return {}
    if isinstance(raw, dict) and raw and set(raw) <= {"a", "b"}:
        if "b" in raw and not has_b:
            raise RecordError("'scores' contains response 'b' but there is no response_b")
        return {k: _parse_dimension_scores(v) for k, v in raw.items()}
    flat = _parse_dimension_scores(raw)
    return {"a": flat} if flat else {}


def _parse_preference(raw: Any, has_b: bool) -> Optional[str]:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or raw.lower() not in PREFERENCES:
        raise RecordError(f"'preferred' must be one of {PREFERENCES}, got {raw!r}")
    pref = raw.lower()
    if pref in ("b", "tie") and not has_b:
        raise RecordError(f"'preferred' is '{pref}' but there is no response_b")
    return pref


def _parse_rating(raw: Any, has_b: bool, default_id: str) -> Rating:
    if not isinstance(raw, dict):
        raise RecordError("each rater entry must be an object")
    rater_id = raw.get("rater_id") or default_id
    if not isinstance(rater_id, str):
        raise RecordError("'rater_id' must be a string")
    return Rating(
        rater_id=rater_id,
        scores_by_response=_parse_scores(raw.get("scores"), has_b),
        preferred=_parse_preference(raw.get("preferred"), has_b),
    )


def parse_record(obj: Any, line: int) -> Record:
    """Validate one decoded JSON object and return a :class:`Record`."""
    if not isinstance(obj, dict):
        raise RecordError("record must be a JSON object")
    prompt = _require_text(obj, "prompt")
    response_a = _require_text(obj, "response_a")
    response_b = obj.get("response_b")
    if response_b is not None:
        if not isinstance(response_b, str) or not response_b.strip():
            raise RecordError("'response_b' must be a non-empty string when present")
        response_b = response_b.strip()
    item_id = obj.get("id")
    if item_id is None:
        item_id = f"item-{line}"
    elif not isinstance(item_id, (str, int)):
        raise RecordError("'id' must be a string or integer")

    ratings: list[Rating] = []
    if "raters" in obj and obj["raters"] is not None:
        if not isinstance(obj["raters"], list) or not obj["raters"]:
            raise RecordError("'raters' must be a non-empty list")
        for i, raw in enumerate(obj["raters"], start=1):
            ratings.append(_parse_rating(raw, bool(response_b), f"rater-{i}"))
    else:
        ratings.append(
            Rating(
                rater_id=str(obj.get("rater_id") or "rater-1"),
                scores_by_response=_parse_scores(obj.get("scores"), bool(response_b)),
                preferred=_parse_preference(obj.get("preferred"), bool(response_b)),
            )
        )
    if not any(r.scores_by_response or r.preferred for r in ratings):
        raise RecordError("record has neither scores nor a preference")
    return Record(
        item_id=str(item_id),
        prompt=prompt,
        response_a=response_a,
        response_b=response_b,
        ratings=ratings,
        line=line,
    )


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> tuple[list[Record], list[ValidationIssue]]:
    records: list[Record] = []
    issues: list[ValidationIssue] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                issues.append(ValidationIssue(lineno, f"invalid JSON: {exc.msg}"))
                continue
            try:
                records.append(parse_record(obj, lineno))
            except RecordError as exc:
                issues.append(ValidationIssue(lineno, str(exc)))
    return records, issues


def load_csv(path: str | Path) -> tuple[list[Record], list[ValidationIssue]]:
    records_by_id: dict[str, Record] = {}
    order: list[str] = []
    issues: list[ValidationIssue] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return [], [ValidationIssue(1, "CSV file has no header row")]
        missing = [c for c in ("prompt", "response_a") if c not in reader.fieldnames]
        if missing:
            return [], [ValidationIssue(1, f"CSV is missing required column(s): {', '.join(missing)}")]
        for row in reader:
            lineno = reader.line_num
            try:
                record = _record_from_csv_row(row, lineno)
            except RecordError as exc:
                issues.append(ValidationIssue(lineno, str(exc)))
                continue
            existing = records_by_id.get(record.item_id)
            if existing is None:
                records_by_id[record.item_id] = record
                order.append(record.item_id)
            else:
                if existing.prompt != record.prompt or existing.response_a != record.response_a:
                    issues.append(
                        ValidationIssue(
                            lineno,
                            f"id '{record.item_id}' reappears with a different prompt/response_a",
                        )
                    )
                    continue
                existing.ratings.extend(record.ratings)
    return [records_by_id[i] for i in order], issues


def _record_from_csv_row(row: dict[str, Optional[str]], lineno: int) -> Record:
    obj: dict[str, Any] = {
        "id": (row.get("id") or "").strip() or None,
        "prompt": (row.get("prompt") or "").strip(),
        "response_a": (row.get("response_a") or "").strip(),
        "response_b": (row.get("response_b") or "").strip() or None,
        "preferred": (row.get("preferred") or "").strip() or None,
        "rater_id": (row.get("rater_id") or "").strip() or None,
    }
    def _cells(suffix: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for dim in DIMENSIONS:
            cell = (row.get(dim + suffix) or "").strip()
            if cell == "":
                continue
            try:
                out[dim] = int(cell)
            except ValueError:
                raise RecordError(
                    f"score for '{dim}{suffix}' must be an integer, got {cell!r}"
                ) from None
        return out

    scores_a, scores_b = _cells(""), _cells("_b")
    obj["scores"] = {"a": scores_a, "b": scores_b} if scores_b else scores_a
    return parse_record(obj, lineno)


def load_records(path: str | Path) -> tuple[list[Record], list[ValidationIssue]]:
    """Load records from a ``.jsonl`` or ``.csv`` file (by extension)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".jsonl", ".ndjson", ".json"):
        return load_jsonl(path)
    if suffix == ".csv":
        return load_csv(path)
    raise ValueError(f"unsupported file extension '{suffix}' (expected .jsonl or .csv)")


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def dimension_stats(records: Sequence[Record]) -> dict[str, dict[str, Any]]:
    """Mean, median, stdev and 1-5 distribution per score dimension."""
    values: dict[str, list[int]] = defaultdict(list)
    for record in records:
        for rating in record.ratings:
            for per_dim in rating.scores_by_response.values():
                for dim, score in per_dim.items():
                    values[dim].append(score)
    stats: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        vals = values.get(dim, [])
        if not vals:
            stats[dim] = {"count": 0, "mean": None, "median": None, "stdev": None,
                          "distribution": {str(s): 0 for s in range(SCORE_MIN, SCORE_MAX + 1)}}
            continue
        dist = Counter(vals)
        stats[dim] = {
            "count": len(vals),
            "mean": round(statistics.fmean(vals), 3),
            "median": statistics.median(vals),
            "stdev": round(statistics.pstdev(vals), 3) if len(vals) > 1 else 0.0,
            "distribution": {str(s): dist.get(s, 0) for s in range(SCORE_MIN, SCORE_MAX + 1)},
        }
    return stats


def dimension_means_by_response(records: Sequence[Record]) -> dict[str, dict[str, Optional[float]]]:
    """Mean score per dimension for response A vs response B."""
    values: dict[str, dict[str, list[int]]] = {r: defaultdict(list) for r in ("a", "b")}
    for record in records:
        for rating in record.ratings:
            for resp, per_dim in rating.scores_by_response.items():
                for dim, score in per_dim.items():
                    values[resp][dim].append(score)
    return {
        resp: {
            dim: (round(statistics.fmean(values[resp][dim]), 3) if values[resp][dim] else None)
            for dim in DIMENSIONS
        }
        for resp in ("a", "b")
    }


def preference_stats(records: Sequence[Record]) -> dict[str, Any]:
    """Pairwise preference counts and win rates (ties excluded from win rate)."""
    counts = Counter(
        rating.preferred
        for record in records
        for rating in record.ratings
        if rating.preferred is not None
    )
    decisive = counts["a"] + counts["b"]
    total = decisive + counts["tie"]
    return {
        "a_wins": counts["a"],
        "b_wins": counts["b"],
        "ties": counts["tie"],
        "total": total,
        "win_rate_a": round(counts["a"] / decisive, 3) if decisive else None,
        "win_rate_b": round(counts["b"] / decisive, 3) if decisive else None,
        "tie_rate": round(counts["tie"] / total, 3) if total else None,
    }


def cohens_kappa(pairs: Iterable[tuple[str, str]]) -> Optional[float]:
    """Cohen's kappa for paired categorical judgements.

    Returns ``None`` when there are no pairs.  When both raters used a
    single identical category throughout (expected agreement = 1), kappa
    is defined here as 1.0, matching perfect observed agreement.
    """
    pairs = list(pairs)
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    first = Counter(a for a, _ in pairs)
    second = Counter(b for _, b in pairs)
    categories = set(first) | set(second)
    expected = sum((first[c] / n) * (second[c] / n) for c in categories)
    if expected == 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 3)


def agreement_stats(records: Sequence[Record]) -> dict[str, Any]:
    """Inter-rater agreement on pairwise preference.

    Every unordered pair of raters who both expressed a preference on the
    same item contributes one paired judgement, so items rated by more
    than two people are handled without special cases.
    """
    pairs: list[tuple[str, str]] = []
    items_with_multiple = 0
    for record in records:
        prefs = [r.preferred for r in record.ratings if r.preferred is not None]
        if len(prefs) >= 2:
            items_with_multiple += 1
            pairs.extend(combinations(prefs, 2))
    exact = (
        round(sum(1 for a, b in pairs if a == b) / len(pairs), 3) if pairs else None
    )
    return {
        "items_with_multiple_raters": items_with_multiple,
        "rater_pairs": len(pairs),
        "exact_agreement": exact,
        "cohens_kappa": cohens_kappa(pairs),
    }


def build_report(records: Sequence[Record], issues: Sequence[ValidationIssue]) -> dict[str, Any]:
    """Assemble the full report as a plain (JSON-serialisable) dict."""
    raters = {r.rater_id for rec in records for r in rec.ratings}
    return {
        "summary": {
            "items": len(records),
            "ratings": sum(len(rec.ratings) for rec in records),
            "raters": len(raters),
            "items_with_response_b": sum(1 for rec in records if rec.response_b),
            "malformed_rows": len(issues),
        },
        "dimensions": dimension_stats(records),
        "dimension_means_by_response": dimension_means_by_response(records),
        "preferences": preference_stats(records),
        "agreement": agreement_stats(records),
        "validation_issues": [{"line": i.line, "message": i.message} for i in issues],
    }


def _fmt(value: Any) -> str:
    return "—" if value is None else str(value)


def render_markdown(report: dict[str, Any], source: str = "") -> str:
    s = report["summary"]
    lines = ["# RLHF Evaluation Report", ""]
    if source:
        lines += [f"Source: `{source}`", ""]
    lines += [
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Items evaluated | {s['items']} |",
        f"| Ratings collected | {s['ratings']} |",
        f"| Raters | {s['raters']} |",
        f"| Items with a second response (pairwise) | {s['items_with_response_b']} |",
        f"| Malformed rows skipped | {s['malformed_rows']} |",
        "",
        "## Scores by dimension (1–5)",
        "",
        "| Dimension | n | Mean | Median | Std dev | Mean A | Mean B | 1 | 2 | 3 | 4 | 5 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dim in DIMENSIONS:
        d = report["dimensions"][dim]
        dist = d["distribution"]
        by_resp = report.get("dimension_means_by_response", {})
        lines.append(
            f"| {dim} | {d['count']} | {_fmt(d['mean'])} | {_fmt(d['median'])} | "
            f"{_fmt(d['stdev'])} | {_fmt(by_resp.get('a', {}).get(dim))} | "
            f"{_fmt(by_resp.get('b', {}).get(dim))} | {dist['1']} | {dist['2']} | "
            f"{dist['3']} | {dist['4']} | {dist['5']} |"
        )
    p = report["preferences"]
    lines += [
        "",
        "## Pairwise preferences",
        "",
        "| Outcome | Count |",
        "|---|---|",
        f"| Response A preferred | {p['a_wins']} |",
        f"| Response B preferred | {p['b_wins']} |",
        f"| Tie | {p['ties']} |",
        "",
        f"Win rate (ties excluded): A {_fmt(p['win_rate_a'])}, B {_fmt(p['win_rate_b'])}; "
        f"tie rate {_fmt(p['tie_rate'])}.",
        "",
        "## Inter-rater agreement (preference)",
        "",
    ]
    a = report["agreement"]
    if a["rater_pairs"]:
        lines += [
            f"- Items rated by 2+ raters: {a['items_with_multiple_raters']}",
            f"- Rater pairs compared: {a['rater_pairs']}",
            f"- Exact agreement: {_fmt(a['exact_agreement'])}",
            f"- Cohen's kappa: {_fmt(a['cohens_kappa'])}",
        ]
    else:
        lines.append("Not enough multi-rater items to measure agreement.")
    if report["validation_issues"]:
        lines += ["", "## Validation issues", ""]
        lines += [
            f"- line {i['line']}: {i['message']}" for i in report["validation_issues"]
        ]
    lines.append("")
    return "\n".join(lines)
