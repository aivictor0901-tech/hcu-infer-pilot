"""Offline numeric tests for the optional HCU MoE communication reference."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/hcu-comm-agent-loop/scripts/check_moe.py"
spec = importlib.util.spec_from_file_location("hcu_check_moe", SCRIPT)
moe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(moe)


class MoeReferenceTests(unittest.TestCase):
    def test_nearest_even_dispatch_and_away_combine(self):
        values = [127.0, 0.5, -0.5, 1.5, -1.5]
        self.assertEqual(moe.encode(values, 5, dispatch=True), ([127, 0, 0, 2, -2], [1.0]))
        self.assertEqual(moe.encode(values, 5), ([127, 1, -1, 2, -2], [1.0]))
        self.assertEqual(moe.bf16(1 + 1/256), 1.0)
        self.assertEqual(moe.bf16(1 + 3/256), 1 + 2/128)

    def test_rank_aggregation_zero_groups_and_tail(self):
        r = moe.reference(moe.example(), 2)
        self.assertEqual(r["status"], "reference")
        rows = r["reference"]
        # Two routes to expert 0 produce a single row, expert 3 is on rank 1.
        self.assertEqual([p["rank"] for p in rows["partials"]], [0, 1])
        self.assertEqual(rows["partials"][0]["q"], [127, 1, -127, 32, 0])
        self.assertEqual(rows["partials"][1]["scales"][:2], [moe.f32(1e-20)] * 2)
        self.assertEqual(rows["partials"][1]["q"][-1], 127)
        self.assertEqual(rows["outputs"][0]["values"], [127, 1, -1, moe.bf16(32/127), 1])
        # A different source also has token 0 and no routes.
        self.assertEqual(rows["outputs"][1]["values"], [0] * 5)
        self.assertEqual(rows["dispatch"][1]["q"], [0] * 5)
        whole = moe.reference(moe.example(), "row")
        self.assertEqual(whole["combine_max_abs_vs_bf16_partials"], 0.25)
        self.assertLess(r["combine_max_abs_vs_bf16_partials"], 0.25)

    def test_pinned_width_and_scale_count(self):
        values = [1] * 5120
        case = dict(world_size=8, experts_per_rank=2, tokens=[
            dict(source=1, token=7, activation=values,
                 routes=[dict(expert=15, weight=0.25, down=values)])])
        for group, n in [(256, 20), ("row", 1)]:
            r = moe.reference(case, group)["reference"]
            self.assertEqual(r["partials"][0]["rank"], 7)
            self.assertEqual(len(r["partials"][0]["scales"]), n)
            self.assertEqual(r["outputs"][0]["values"], [0.25] * len(values))

    def test_fused_epilogue(self):
        case = moe.example()
        case["routed_scale"] = 0.5
        with self.assertRaises(ValueError):
            moe.reference(case)
        for t in case["tokens"]:
            t["shared"] = [1] * 5
        r = moe.reference(case, "row")["reference"]
        self.assertEqual(r["outputs"][0]["values"], [64.5, 1.5, 0.5, 1, 1.5])
        self.assertEqual(r["outputs"][1]["values"], [1] * 5)

    def test_malformed_inputs(self):
        for bad in [-1, 6, True, 1.5]:
            case = moe.example()
            case["tokens"][0]["routes"][0]["expert"] = bad
            with self.assertRaises(ValueError):
                moe.reference(case)
        for bad in [False, math.nan, math.inf, -math.inf]:
            case = moe.example()
            case["tokens"][0]["routes"][1]["weight"] = bad
            with self.assertRaises(ValueError):
                moe.reference(case)
        case = moe.example()
        case["tokens"][1]["source"] = 0
        with self.assertRaises(ValueError):
            moe.reference(case)
        for group in [0, -1, True, 2.5]:
            with self.assertRaises(ValueError):
                moe.reference(moe.example(), group)

    def test_compare_requires_specific_evidence(self):
        report = moe.reference(moe.example(), "row")
        candidate = {"outputs": copy.deepcopy(report["reference"]["outputs"])}
        candidate["outputs"].reverse()
        self.assertEqual(moe.compare(report, candidate)["status"], "report")
        result = moe.compare(report, candidate, atol=0)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["checked"], ["outputs"])
        candidate["outputs"][1]["values"][0] -= 1.0
        self.assertEqual(moe.compare(report, candidate, rtol=0.01)["status"], "pass")
        self.assertEqual(moe.compare(report, candidate, atol=0.1)["status"], "fail")
        candidate["outputs"][1]["values"][0] = math.nan
        with self.assertRaises(ValueError):
            moe.compare(report, candidate, atol=1)
        candidate = {"dispatch": copy.deepcopy(report["reference"]["dispatch"])}
        candidate["dispatch"][0]["q"][0] = -1
        self.assertEqual(moe.compare(report, candidate, atol=1)["status"], "fail")
        candidate["dispatch"][0]["source"] = 2
        with self.assertRaises(ValueError):
            moe.compare(report, candidate, atol=0)

    def test_cli_dump_example_and_check(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", str(SCRIPT), *args],
                                  capture_output=True, encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder) / "case.json"
            case.write_text(run("--example").stdout, encoding="utf-8")
            r = json.loads(run(case, "--group-size", "row").stdout)
            observed = Path(folder) / "candidate.json"
            rows = r["reference"]["outputs"]
            observed.write_text(json.dumps({"outputs": rows}), encoding="utf-8")
            self.assertEqual(run(case, "--candidate", observed, "--atol", "0").returncode, 0)
            rows[0]["values"][0] = 0
            observed.write_text(json.dumps({"outputs": rows}), encoding="utf-8")
            self.assertEqual(run(case, "--candidate", observed, "--atol", "0").returncode, 1)
            self.assertEqual(run(case, "--group-size", "0").returncode, 2)


if __name__ == "__main__":
    unittest.main()
