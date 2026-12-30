import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topklens.cli import main
from tests.test_index import _tiny_params, _write_index

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.index_dir = os.path.join(self.tmp.name, "idx")
        os.makedirs(self.index_dir)
        _write_index(
            self.index_dir,
            [1.5, 2.5, 4.0, 0.5],
            [0, 2, 1, 2],
            [0, 2, 3, 4],
            {"a": 0, "b": 1, "c": 2},
            _tiny_params(),
        )
        self.queries_path = os.path.join(self.tmp.name, "queries.json")
        with open(self.queries_path, "w", encoding="utf-8") as fh:
            json.dump({"k": 2, "queries": [["a"], ["b", "c"], ["zzz"]]}, fh)

    def test_audit_table_exit_zero(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["audit", "--index", self.index_dir, "--queries", self.queries_path])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("boundary cut", text)
        self.assertIn("k-th score tie", text)
        self.assertIn("docs=3", text)

    def test_audit_json_contains_audits_and_top_ids(self):
        out_path = os.path.join(self.tmp.name, "out.json")
        with redirect_stdout(io.StringIO()):
            code = main(
                ["audit", "--index", self.index_dir, "--queries", self.queries_path, "--json", "--out", out_path]
            )
        self.assertEqual(code, 0)
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["summary"]["queries"], 3)
        self.assertEqual(payload["summary"]["k"], 2)
        first = payload["queries"][0]
        self.assertEqual(first["top_doc_ids"], [2, 0])
        self.assertFalse(first["audit"]["boundary_tie"])
        self.assertEqual(first["audit"]["threshold"], 1.5)
        self.assertEqual(first["audit"]["tie_group_size"], 1)
        # OOV-only query still returns k zero-scored docs, deterministically
        third = payload["queries"][2]
        self.assertEqual(third["top_doc_ids"], [0, 1])
        self.assertEqual(third["audit"]["zero_slots"], 2)

    def test_bad_index_path_exits_two(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["audit", "--index", os.path.join(self.tmp.name, "nope"), "--queries", self.queries_path])
        self.assertEqual(code, 2)
        self.assertIn("error", err.getvalue())

    @unittest.skipUnless(
        os.path.isfile(os.path.join(REPO_ROOT, "examples", "sample_index", "params.index.json")),
        "sample index not generated (run scripts/oracle_upstream.py with the upstream venv)",
    )
    def test_sample_index_audit_matches_oracle_first_query(self):
        oracle_path = os.path.join(REPO_ROOT, "results", "oracle_upstream.json")
        if not os.path.isfile(oracle_path):
            self.skipTest("oracle json missing")
        with open(oracle_path, "r", encoding="utf-8") as fh:
            oracle = json.load(fh)
        out_path = os.path.join(self.tmp.name, "sample.json")
        with redirect_stdout(io.StringIO()):
            code = main(
                [
                    "audit",
                    "--index",
                    os.path.join(REPO_ROOT, "examples", "sample_index"),
                    "--queries",
                    os.path.join(REPO_ROOT, "examples", "queries.json"),
                    "--json",
                    "--out",
                    out_path,
                ]
            )
        self.assertEqual(code, 0)
        with open(out_path, "r", encoding="utf-8") as fh:
            mine = json.load(fh)
        first = mine["queries"][0]
        self.assertEqual(first["top_doc_ids"], oracle["canonical_first_query"]["doc_ids"])
        self.assertEqual(first["top_scores"], oracle["canonical_first_query"]["scores"])
        self.assertEqual(mine["summary"]["boundary_tie_queries"], oracle["tie_stats"]["cut_boundary_queries"])


if __name__ == "__main__":
    unittest.main()
