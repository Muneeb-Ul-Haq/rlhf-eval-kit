"""Tests for rlhf_eval_kit.core and the CLI. Run: python -m unittest discover -s tests"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlhf_eval_kit.cli import main  # noqa: E402
from rlhf_eval_kit.core import (  # noqa: E402
    build_report,
    cohens_kappa,
    dimension_means_by_response,
    dimension_stats,
    load_csv,
    load_jsonl,
    load_records,
    preference_stats,
    render_markdown,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_evaluations.jsonl"


def write_tmp(test: unittest.TestCase, name: str, content: str) -> Path:
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    path = Path(tmp.name) / name
    path.write_text(content, encoding="utf-8")
    return path


def record_line(**overrides) -> str:
    base = {
        "id": "t1",
        "prompt": "Say hello",
        "response_a": "Hello!",
        "response_b": "Hi there.",
        "scores": {"helpfulness": 5, "accuracy": 4},
        "preferred": "a",
    }
    base.update(overrides)
    return json.dumps(base)


class TestLoading(unittest.TestCase):
    def test_sample_file_loads_cleanly(self):
        records, issues = load_records(SAMPLE)
        self.assertEqual(issues, [])
        self.assertGreaterEqual(len(records), 10)
        self.assertTrue(all(len(r.ratings) == 2 for r in records))

    def test_flat_scores_are_response_a(self):
        path = write_tmp(self, "x.jsonl", record_line() + "\n")
        records, issues = load_jsonl(path)
        self.assertEqual(issues, [])
        self.assertEqual(records[0].ratings[0].scores["helpfulness"], 5)

    def test_nested_scores_per_response(self):
        line = record_line(scores={"a": {"helpfulness": 5}, "b": {"helpfulness": 2}})
        records, _ = load_jsonl(write_tmp(self, "x.jsonl", line + "\n"))
        means = dimension_means_by_response(records)
        self.assertEqual(means["a"]["helpfulness"], 5.0)
        self.assertEqual(means["b"]["helpfulness"], 2.0)

    def test_malformed_rows_reported_with_line_numbers(self):
        content = "\n".join([
            record_line(),
            "{not json",
            record_line(id="t2", prompt=""),
            record_line(id="t3", scores={"helpfulness": 9}),
            record_line(id="t4", scores={"fluency": 3}),
            record_line(id="t5", preferred="c"),
            "",
        ])
        records, issues = load_jsonl(write_tmp(self, "x.jsonl", content))
        self.assertEqual(len(records), 1)
        self.assertEqual([i.line for i in issues], [2, 3, 4, 5, 6])

    def test_preference_b_without_response_b_is_invalid(self):
        line = record_line(response_b=None, preferred="b")
        records, issues = load_jsonl(write_tmp(self, "x.jsonl", line + "\n"))
        self.assertEqual(records, [])
        self.assertIn("response_b", issues[0].message)

    def test_boolean_score_rejected(self):
        line = record_line(scores={"helpfulness": True})
        _, issues = load_jsonl(write_tmp(self, "x.jsonl", line + "\n"))
        self.assertEqual(len(issues), 1)

    def test_record_without_scores_or_preference_rejected(self):
        line = record_line(scores={}, preferred=None)
        _, issues = load_jsonl(write_tmp(self, "x.jsonl", line + "\n"))
        self.assertEqual(len(issues), 1)

    def test_csv_grouping_and_b_scores(self):
        content = (
            "id,prompt,response_a,response_b,helpfulness,helpfulness_b,preferred,rater_id\n"
            "c1,Q?,A,B,5,2,a,r1\n"
            "c1,Q?,A,B,4,3,a,r2\n"
            "c2,Q2?,A2,,3,,,\n"
            "c3,Q3?,A3,B3,notanint,,a,r1\n"
        )
        records, issues = load_csv(write_tmp(self, "x.csv", content))
        self.assertEqual([r.item_id for r in records], ["c1", "c2"])
        self.assertEqual(len(records[0].ratings), 2)
        self.assertEqual([i.line for i in issues], [5])
        means = dimension_means_by_response(records)
        self.assertEqual(means["b"]["helpfulness"], 2.5)

    def test_csv_missing_columns(self):
        records, issues = load_csv(write_tmp(self, "x.csv", "foo,bar\n1,2\n"))
        self.assertEqual(records, [])
        self.assertIn("missing", issues[0].message)

    def test_unsupported_extension(self):
        with self.assertRaises(ValueError):
            load_records("data.parquet")


class TestAggregation(unittest.TestCase):
    def setUp(self):
        self.records, _ = load_records(SAMPLE)
        self.report = build_report(self.records, [])

    def test_dimension_stats(self):
        stats = dimension_stats(self.records)
        for dim in ("helpfulness", "accuracy", "instruction_following", "safety"):
            self.assertEqual(stats[dim]["count"], 48)  # 12 items x 2 raters x 2 responses
            self.assertEqual(sum(stats[dim]["distribution"].values()), 48)
            self.assertTrue(1 <= stats[dim]["mean"] <= 5)

    def test_preference_win_rates(self):
        prefs = preference_stats(self.records)
        self.assertEqual(prefs["a_wins"] + prefs["b_wins"] + prefs["ties"], 24)
        self.assertAlmostEqual(prefs["win_rate_a"] + prefs["win_rate_b"], 1.0, places=3)

    def test_agreement_on_sample(self):
        agreement = self.report["agreement"]
        self.assertEqual(agreement["items_with_multiple_raters"], 12)
        self.assertEqual(agreement["rater_pairs"], 12)
        self.assertTrue(0 < agreement["cohens_kappa"] <= 1)

    def test_markdown_report_renders(self):
        md = render_markdown(self.report, source="sample.jsonl")
        self.assertIn("# RLHF Evaluation Report", md)
        self.assertIn("Cohen's kappa", md)
        self.assertIn("helpfulness", md)


class TestKappa(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertEqual(cohens_kappa([("a", "a"), ("b", "b"), ("tie", "tie")]), 1.0)

    def test_single_category_perfect(self):
        self.assertEqual(cohens_kappa([("a", "a")] * 5), 1.0)

    def test_chance_agreement_is_zero(self):
        pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
        self.assertEqual(cohens_kappa(pairs), 0.0)

    def test_known_value(self):
        # 8/10 agree; marginals 6a/4b for both raters -> pe=0.52, kappa=0.583
        pairs = [("a", "a")] * 5 + [("b", "b")] * 3 + [("a", "b"), ("b", "a")]
        self.assertEqual(cohens_kappa(pairs), 0.583)

    def test_no_pairs(self):
        self.assertIsNone(cohens_kappa([]))


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_report_markdown(self):
        code, out, _ = self.run_cli(["report", str(SAMPLE)])
        self.assertEqual(code, 0)
        self.assertIn("RLHF Evaluation Report", out)

    def test_report_json(self):
        code, out, _ = self.run_cli(["report", str(SAMPLE), "--format", "json"])
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["summary"]["items"], 12)

    def test_missing_file(self):
        code, _, err = self.run_cli(["report", "does-not-exist.jsonl"])
        self.assertEqual(code, 1)
        self.assertIn("not found", err)

    def test_strict_mode_exit_code(self):
        path = write_tmp(self, "bad.jsonl", "{oops\n")
        code, _, _ = self.run_cli(["report", str(path)])
        self.assertEqual(code, 0)
        code, _, _ = self.run_cli(["report", str(path), "--strict"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
