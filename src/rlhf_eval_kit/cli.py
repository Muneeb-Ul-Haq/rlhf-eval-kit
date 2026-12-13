"""Command-line interface: ``python -m rlhf_eval_kit report <file>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import build_report, load_records, render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlhf-eval-kit",
        description="Validate and summarise RLHF / human-feedback evaluation records.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="Produce a summary report for an evaluation file")
    report.add_argument("path", help="Path to a .jsonl or .csv evaluation file")
    report.add_argument(
        "--format", choices=("markdown", "json"), default="markdown",
        help="Output format (default: markdown)",
    )
    report.add_argument("--output", "-o", help="Write the report to this file instead of stdout")
    report.add_argument(
        "--strict", action="store_true",
        help="Exit with status 2 if any rows are malformed",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        path = Path(args.path)
        if not path.is_file():
            print(f"error: file not found: {path}", file=sys.stderr)
            return 1
        try:
            records, issues = load_records(path)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        report = build_report(records, issues)
        output = (
            json.dumps(report, indent=2)
            if args.format == "json"
            else render_markdown(report, source=str(path))
        )
        if args.output:
            Path(args.output).write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
        if issues:
            print(
                f"warning: {len(issues)} malformed row(s) skipped "
                "(see validation issues in the report)",
                file=sys.stderr,
            )
            if args.strict:
                return 2
        return 0
    return 1  # pragma: no cover - argparse enforces the subcommand


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
