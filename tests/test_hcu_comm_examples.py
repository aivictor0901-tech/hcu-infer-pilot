"""Check the two communication paths and knowledge retrieval offline."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
LOOP = SKILLS / "hcu-comm-agent-loop"
KB = SKILLS / "hcu-comm-knowledge"


def cli(script, *args, cwd=None, expected=0):
    p = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), *args],
                       cwd=cwd, encoding="utf-8", capture_output=True, timeout=30)
    if p.returncode != expected:
        raise AssertionError((script, args, p.stdout[:100], p.stderr[:600]))
    if not expected:
        return json.loads(p.stdout)


class ExamplesTest(unittest.TestCase):
    def test_knowledge_records_match_the_tasks(self):
        tasks = {"cp-gather": {"allgather"}, "moe-quant": {"dispatch", "combine"}}
        for task, ops in tasks.items():
            items = cli(KB / "scripts/query.py", "--json", "--task", task, "--examples")
            self.assertTrue(items)
            self.assertTrue(all(ops.intersection(r["ops"]) for r in items))
            for item in items:
                self.assertTrue(item["url"].startswith("https://"))
                self.assertTrue(item["observe"])

    def test_combine_case_scope(self):
        query = KB / "scripts/query.py"
        args = ["--json", "--op", "combine", "--route", "single"]
        cases = cli(query, *args, "--arch", "gfx936", "X3")
        self.assertTrue(any(r["kind"] == "历史实测" for r in cases))
        self.assertFalse(cli(query, *args, "--arch", "gfx938", "X3"))
        self.assertTrue(cli(query, *args, "--arch", "gfx938", "--examples", "compact"))
        self.assertFalse(cli(query, "--json", "--op", "combine", "--route", "ib", "X3"))

    def test_proposals_are_independent_of_suggestions(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "observation.json"
            for op in ["cp-gather", "moe-quant", "my_new_send_reduce"]:
                case = dict(arch="gfx936", hosts=2, op=op, hypotheses=["defer to consumer"])
                path.write_text(json.dumps(case), encoding="utf-8")
                plan = cli(LOOP/"scripts/plan_experiment.py", str(path))
                self.assertTrue(plan["suggestions_only"])
                self.assertEqual(plan["hypotheses"], case["hypotheses"])
                self.assertEqual(plan["route"], "unknown")
                self.assertTrue(cli(KB/"scripts/query.py", *plan["knowledge_args"], "--json"))

    def test_cost_accounts_for_sources_duplicates_and_hidden_tail(self):
        tool = LOOP/"scripts/route_cost.py"
        sample = cli(tool, "--demo")
        self.assertEqual(sample["payload_bytes"]["cross_host_by_host"]["int8_row"], 5124)
        self.assertEqual(sample["payload_bytes"]["cross_host_by_rank"]["int8_row"], 10248)
        self.assertEqual(cli(tool, "--demo", "--hidden", "4097")["row_bytes"]["int8_256"], 4165)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "token.json"
            data = cli(LOOP/"scripts/check_moe.py", "--example")
            data["tokens"][0]["routes"][0]["expert"] = 3
            path.write_text(json.dumps(data), encoding="utf-8")
            rows = cli(tool, str(path))["rows"]
            self.assertEqual(rows, {"remote_slots": 2, "by_rank": 1})
            data["tokens"][0]["routes"][0]["expert"] = -1
            path.write_text(json.dumps(data), encoding="utf-8")
            cli(tool, str(path), expected=2)

    def test_compact_routes_preserve_sources_slots_and_padding(self):
        probe = LOOP / "scripts/probe_alternatives.py"
        sample = cli(probe, "compact")
        self.assertEqual([t["rows"] for t in sample["tokens"]], [[2, -1, 5], [0, -1, -1]])
        tokens = [{"source": 2, "token": i, "routes": [7]} for i in (11, 17)]
        segment = dict(source=2, expert=7, start=4, tokens=[17, 11])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.json"
            def run(items, segments, status=0):
                path.write_text(json.dumps(dict(tokens=items, segments=segments)), encoding="utf8")
                return cli(probe, "compact", "--case", str(path), expected=status)
            result = run(tokens, [segment])
            self.assertEqual([t["rows"] for t in result["tokens"]], [[5], [4]])
            run(tokens, [dict(segment, tokens=[11])], 2)
            run(tokens[:1], [segment], 2)
            run(tokens, [dict(segment, tokens=[11, 11])], 2)
            run(tokens, [dict(segment, tokens=[i]) for i in (11, 17)], 2)
            run([dict(tokens[0], routes=[7, 7])], [dict(segment, tokens=[11])], 2)

    def test_no_gather_and_new_codec(self):
        tool = LOOP/"scripts/probe_alternatives.py"
        for layout in ("rank_major", "interleave"):
            sample = cli(tool, "sparse", "--layout", layout)
            self.assertTrue(sample["mapping_equal"])
            self.assertEqual(sample["result"][1], sample["result"][2])
            self.assertEqual(cli(tool, "sparse", "--wanted")["result"], [])
            cli(tool, "sparse", "--wanted", "99", expected=2)
        for vals in (["0"], ["-7", "0", "7"], ["-1", "-0.5", "1", "0.3"]):
            report = cli(tool, "codec", "--values", *vals)["codecs"]
            self.assertTrue(report["int4"]["codes_equal"])
            self.assertEqual(report["int4"]["bytes_including_scale"], 4+(len(vals)+1)//2)
            self.assertEqual(report["int8"]["bytes_including_scale"], 4+len(vals))
        cli(tool, "codec", "--values", "nan", expected=2)

    def test_large_pull_uses_a_valid_grid(self):
        g = cli(LOOP/"scripts/bench_cp.py", "--dry-run", "--rows", "131072", "--cols", "5120")
        q = g["block_words"]
        self.assertEqual(q % 4, 0)
        self.assertLessEqual((g["input_bytes_per_rank"] // 4 + q - 1) // q, 65535)

    def test_real_error_is_detected_without_assuming_a_specific_tolerance(self):
        with tempfile.TemporaryDirectory() as t:
            x = Path(t)/"candidate.json"
            x.write_text(json.dumps({"outputs":[
                {"source":0, "token":0, "values":[0]*5},
                {"source":2, "token":0, "values":[0]*5}]}), encoding="utf8")
            args = ["--demo", "--candidate", str(x)]
            script = LOOP/"scripts/check_moe.py"
            self.assertEqual(cli(script, *args)["status"], "report")
            cli(script, *args, "--atol", "0", expected=1)


if __name__ == "__main__":
    unittest.main()
