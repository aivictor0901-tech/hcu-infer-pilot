from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills" / "hcu-comm-agent-loop" / "scripts" / "compare_runs.py"
)
spec = importlib.util.spec_from_file_location("compare_hcu_comm_runs", SCRIPT)
assert spec and spec.loader
runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runs)


def sample(n=7):
    return {
        "arch": "gfx936",
        "route": "single",
        "case": "AllGather 4 MiB interleaved",
        "world_size": 2,
        "baseline_us": [[100, 10] for _ in range(n)],
        "candidate_us": [[10, 80] for _ in range(n)],
        "correct": True,
    }


class CompareRunsTest(unittest.TestCase):
    def test_slowest_rank_can_change_and_scales_are_distinct(self):
        data = sample()
        data.update(arch="gfx938", route="hylink")
        result = runs.compare(data)
        self.assertEqual(result["status"], "keep")
        self.assertEqual(result["scope"], "operator_case_only")
        self.assertEqual(result["wins"], 7)
        self.assertEqual(result["baseline_us"], {"p50": 100, "p95": 100})
        self.assertEqual(result["candidate_us"], {"p50": 80, "p95": 80})
        self.assertEqual(result["p50_change_pct"], -20)
        self.assertEqual(result["p50_speedup"], 1.25)
        self.assertEqual(result["paired_median_ci95_us"], [-20, -20])

    def test_quantiles_use_rank_maxima_and_paired_differences(self):
        data = sample()
        data["baseline_us"] = [[10, 3], [3, 20], [100, 3], [3, 200]]
        data["candidate_us"] = [[9, 3], [3, 19], [190, 3], [3, 90]]
        result = runs.compare(data)
        self.assertEqual(result["baseline_us"]["p50"], 60)
        self.assertAlmostEqual(result["baseline_us"]["p95"], 185)
        self.assertEqual(result["candidate_us"]["p50"], 54.5)
        self.assertEqual(result["paired_median_delta_us"], -1)
        self.assertEqual(result["wins"], 3)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result, runs.compare(data))

    def test_bootstrap_pairs_rounds_before_resampling(self):
        data = sample()
        data["baseline_us"] = [[10**i + 10, 1] for i in range(1, 8)]
        data["candidate_us"] = [[1, 10**i + 7] for i in range(1, 8)]
        self.assertEqual(runs.compare(data)["paired_median_ci95_us"], [-3, -3])

    def test_retest_uncertain_gain_or_slow_tail(self):
        data = sample()
        data["candidate_us"] = [[1, x] for x in (80, 80, 80, 80, 100, 100, 100)]
        result = runs.compare(data)
        self.assertEqual(result["status"], "retest")
        self.assertEqual(result["ties"], 3)
        self.assertGreaterEqual(result["paired_median_ci95_us"][1], 0)
        data = sample(20)
        data["candidate_us"][-1] = [1000, 1]
        result = runs.compare(data)
        self.assertEqual(result["status"], "retest")
        self.assertEqual(result["reason"], "p95_regression")

    def test_reject_numerical_error_and_stable_regression(self):
        self.assertEqual(runs.compare(dict(sample(1), correct=False))["status"], "reject")
        self.assertEqual(runs.compare(dict(sample(), correct=None))["status"], "retest")
        data = sample()
        data["candidate_us"], data["baseline_us"] = data["baseline_us"], data["candidate_us"]
        self.assertEqual(runs.compare(data)["status"], "reject")

    def test_single_run_and_configurable_pair_minimum(self):
        self.assertEqual(runs.compare(sample(1), min_pairs=2)["status"], "retest")
        self.assertEqual(runs.compare(sample(5))["status"], "retest")
        self.assertEqual(runs.compare(sample(5), min_pairs=5)["status"], "keep")
        for limit in (1, -2, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                runs.compare(sample(), min_pairs=limit)

    def test_route_labels_preserved(self):
        for route in ("single", "ib", "rdma", "hylink", "mixed", "unknown", "new_transport"):
            with self.subTest(route=route):
                self.assertEqual(runs.compare(dict(sample(1), route=route))["route"], route)

    def test_invalid_or_missing_data_never_count_as_zero(self):
        for field, bad_values in {
            "arch": ["unknown", None],
            "route": [" ", 1, None],
            "world_size": [True, 0, -1, 2.0],
            "case": [" ", 1],
            "correct": [1, 0, "true"],
            "baseline_us": [None, [], [1], [[1]], [[1, 3, 4]], [[1, 3]] * 6],
            "candidate_us": [[[x, 1]] * 7 for x in (0, -1, math.nan, math.inf, True, None, "1")],
        }.items():
            for value in bad_values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    runs.compare({**sample(), field: value})
        incomplete = sample()
        incomplete.pop("correct")
        for case in (incomplete, dict(sample(), baseline_ms=[]), []):
            with self.assertRaises(ValueError):
                runs.compare(case)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.json"
            cmd = [sys.executable, "-B", str(SCRIPT), str(path), "--min-pairs", "5"]
            path.write_text(json.dumps(sample(5)), encoding="utf-8-sig")
            p = subprocess.run(cmd, cwd=tmp, capture_output=True, check=True)
            self.assertEqual(json.loads(p.stdout)["status"], "keep")
            path.write_text('{"arch":"gfx938",' + json.dumps(sample())[1:], encoding="utf-8")
            p = subprocess.run(cmd, cwd=tmp, capture_output=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn(b"duplicate JSON key", p.stderr)
            self.assertFalse(p.stdout)


if __name__ == "__main__":
    unittest.main()
