"""Offline coverage, no torch, IPC or GPU required."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "skills/hcu-comm-agent-loop/scripts/bench_combine.py"
spec = importlib.util.spec_from_file_location("hcu_comm_bench_combine", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchCombineTest(unittest.TestCase):
    def cli(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--dry-run", *args],
                                    cwd=tmp, capture_output=True, text=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            return result

    def test_layout_sizes(self):
        result = self.cli("--tokens", "4096")
        self.assertEqual(result.returncode, 0, result.stderr)
        details = json.loads(result.stdout)
        self.assertIs(details["hardware_tested"], False)
        self.assertEqual(details["ipc_payload_capacity_bytes_per_rank"],
                         [8 * 4096 * size for size in (5200, 5124)])
        self.assertEqual(details["first_token_ids"], [0, 1, 2, 6, 10, 14])

    def test_inverse_unique_with_uneven_tokens(self):
        slots = [set() for _ in range(8)]
        for origin in range(8):
            for t in range(17):
                experts = [bench.expert_id(origin, t, s) for s in range(6)]
                self.assertEqual(len(set(experts)), 6)
                self.assertEqual(len({e // 2 for e in experts}), 5)
                for slot, expert in enumerate(experts):
                    slots[expert // 2].add(t * 6 + slot)
        self.assertEqual(slots, [set(range(17 * 6)) for _ in range(8)])

    def test_invalid_options(self):
        for opt, val in (("--tokens", "0"), ("--tokens", "65536"), ("--rounds", "0"),
                         ("--iters", "-1"), ("--rtol", "nan"), ("--max-quant-error", "inf")):
            with self.subTest(opt=opt, value=val):
                self.assertEqual(self.cli(opt, val).returncode, 2)

    def test_implementation_and_precision_are_separate(self):
        passing = {"reference_ok": True, "max_quant_error": 0.25}
        mismatch = {"reference_ok": False, "max_quant_error": None}
        self.assertIsNone(bench.verdict([passing], None))
        self.assertIs(bench.verdict([passing], 0.25), True)
        self.assertIs(bench.verdict([passing], 0.2), False)
        self.assertIs(bench.verdict([passing, mismatch], 10), False)


if __name__ == "__main__":
    unittest.main()
