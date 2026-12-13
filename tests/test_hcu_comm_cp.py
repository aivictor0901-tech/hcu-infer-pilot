"""Offline geometry and rank-order checks for the optional LightOp CP harness."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "hcu-comm-agent-loop" /
          "scripts" / "bench_cp.py")
spec = importlib.util.spec_from_file_location("bench_cp", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class CpHarnessTest(unittest.TestCase):
    def dry(self, *args, expected=0):
        p = subprocess.run([sys.executable, "-I", "-B", "-S", str(SCRIPT), "--dry-run", *args],
                           env={**os.environ, "WORLD_SIZE": "999"},
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, expected, p.stderr)
        if not expected:
            return json.loads(p.stdout)

    def test_row_mapping(self):
        for world in [2, 4, 8, 16]:
            for rows in [1, 5, 257]:
                source = [[(rank, i) for i in range(rows)] for rank in range(world)]
                for interleave in [False, True]:
                    order = zip(*source) if interleave else source
                    reference = [pair for group in order for pair in group]
                    observed = [bench.source_row(i, world, rows, interleave)
                                for i in range(rows * world)]
                    self.assertEqual(reference, observed)

    def test_dry_run_has_no_timings(self):
        g = self.dry()
        self.assertTrue(g["dry_run"])
        self.assertEqual(g["input_bytes_per_rank"], 4 << 20)
        self.assertEqual(g["output_to_rank_row"]["8"], [0, 1])
        self.assertNotIn("correct", g)
        self.assertNotIn("candidate_us", g)
        self.assertEqual(self.dry("--rows", "8192")["input_bytes_per_rank"], 8 << 20)

    def test_alignment_and_group_sizes(self):
        self.dry("--rows", "2", "--cols", "3", "--layout", "rank_major")
        self.dry("--rows", "2", "--cols", "3", expected=2)
        self.dry("--rows", "257", "--cols", "6", "--world-size", "2")
        self.dry("--world-size", "16", expected=2)
        self.dry("--world-size", "0", expected=2)
        self.dry("--iters", "0", expected=2)
        self.dry("--route", "ib", expected=2)
        dual = ("--nodes", "2", "--world-size", "16")
        self.assertEqual(self.dry(*dual)["route"], "unknown")
        self.assertEqual(self.dry(*dual, "--route", "hylink")["local_size"], 8)
        self.dry(*dual, "--route", "single", expected=2)
        self.dry(*dual, "--rows", "8", "--cols", "6", expected=2)
        self.dry(*dual, "--rows", "8", "--cols", "6", "--layout", "rank_major")

    def test_topology_control_and_consistent_arguments(self):
        members = [dict(host=i // 4, boot=str(i // 4), local_rank=i % 4,
                        local_world=4, case="same") for i in range(8)]
        bench.verify_group(members, 4)
        for field, value in [("case", "different"), ("local_rank", 0), ("host", 0),
                             ("local_world", 8), ("boot", "0")]:
            invalid = members[:-1] + [{**members[-1], field: value}]
            with self.assertRaises(ValueError):
                bench.verify_group(invalid, 4)


if __name__ == "__main__":
    unittest.main()
