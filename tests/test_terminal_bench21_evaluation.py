"""Synthetic fixtures only: no historical benchmark records or model requests."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/agent-dataset-evaluation/terminal-bench21-evaluation"
sys.path.insert(0, str(SKILL / "scripts"))
import common
import preflight
import runner
import summarize


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "run"
        self.run.mkdir()
        self.cfg = json.loads((SKILL / "assets/evaluation.example.json").read_text(encoding="utf-8"))
        self.cfg["mode"] = "reuse"
        self.cfg["dataset"]["revision"] = "a" * 40
        self.cfg["dataset"]["expected_tasks"] = 3
        self.cfg["runtime"]["harbor_version"] = "0.0.0-synthetic"
        self.cfg["agent"].update(version="0.0.0-synthetic", model="synthetic/model")
        self.cfg["method"] = {"model_revision": "synthetic-model", "sampling": "synthetic-settings", "output_budget": "synthetic-budget"}
        self.manifest = {"revision": "a" * 40, "fingerprint": "synthetic-dataset",
                         "config_fingerprint": common.digest(self.cfg),
                         "tasks": [{"name": x, "images": ["synthetic-image"], "environment": {"memory_mb": 1024},
                                    "agent": {"timeout_sec": 30}, "verifier": {"timeout_sec": 10}}
                                   for x in ["task-a", "task-b", "task-c"]]}

    def trial(self, name, task, reward=None, finished=True, exception=None):
        path = self.run / "jobs/evaluation" / name
        path.mkdir(parents=True)
        common.write_json(path / "result.json", {
            "task_name": task, "finished_at": "synthetic-terminal-time" if finished else None,
            "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "exception_info": exception})
        return path

    def test_raw_reward_wins_without_review_deduction_or_missing_rewrite(self):
        path = self.trial("trial-a", "task-a", 1, exception={"exception_type": "AgentExit", "exception_message": "exit 137; cause unknown"})
        before = (path / "result.json").read_bytes()
        self.trial("trial-b", "task-b", 0)
        self.trial("trial-c", "task-c")
        data = summarize.write_summary(self.run, self.cfg, self.manifest)
        self.assertTrue(data["complete"])
        self.assertEqual(data["final_success_rate"], 1 / 3)
        self.assertEqual(data["finished_without_reward"], 1)
        self.assertIsNone(data["trials"][2]["raw_reward"])
        self.assertEqual((path / "result.json").read_bytes(), before)

    def test_json_preferred_over_text_and_original_result_kept(self):
        path = self.trial("trial-a", "task-a", 0)
        (path / "verifier").mkdir()
        common.write_json(path / "verifier/reward.json", {"reward": 1, "another_metric": 0})
        (path / "verifier/reward.txt").write_text("0", encoding="utf-8")
        row = summarize.collect_trials(path.parent, "reward")[0]
        self.assertEqual(row["reward"], 1)
        self.assertEqual(row["harbor_rewards"], {"reward": 0})
        self.assertIn("reward_file_and_result_disagree", row["issues"])

    def test_invalid_json_does_not_fall_back_to_passing_text(self):
        path = self.trial("trial-a", "task-a", 1)
        (path / "verifier").mkdir()
        (path / "verifier/reward.json").write_text("{", encoding="utf-8")
        (path / "verifier/reward.txt").write_text("1", encoding="utf-8")
        self.assertIsNone(summarize.collect_trials(path.parent, "reward")[0]["reward"])

    def test_partial_run_never_has_final_score(self):
        self.trial("trial-a", "task-a", 1)
        self.trial("trial-b", "task-b", finished=False)
        data = summarize.summary(self.run, self.cfg, self.manifest)
        self.assertFalse(data["complete"])
        self.assertIsNone(data["final_success_rate"])
        self.assertEqual(data["not_finished_attempts"], 2)

    def test_unknown_or_duplicate_attempt_blocks_final_score(self):
        for i, name in enumerate(["task-a", "task-b", "task-c", "task-a"]):
            self.trial(f"trial-{i}", name, 1)
        data = summarize.summary(self.run, self.cfg, self.manifest)
        self.assertIsNone(data["final_success_rate"])
        self.assertTrue(data["issues"])

    def test_five_attempts_are_averaged_instead_of_all_or_best(self):
        self.cfg["attempts"] = 5
        self.manifest["tasks"] = self.manifest["tasks"][:1]
        for i, reward in enumerate([1, 0, 1, 0, 1]):
            self.trial(f"trial-{i}", "task-a", reward)
        data = summarize.summary(self.run, self.cfg, self.manifest)
        self.assertEqual(data["final_success_rate"], 0.6)
        self.assertEqual(data["tasks"][0]["success_rate"], 0.6)

    def test_non_binary_and_non_numeric_rewards_are_not_successes(self):
        for i, reward in enumerate([0.9, True, float("nan")]):
            self.trial(f"trial-{i}", f"task-{chr(97+i)}", reward)
        data = summarize.summary(self.run, self.cfg, self.manifest)
        self.assertIsNone(data["final_success_rate"])
        self.assertEqual(data["passed"], 0)

    def test_corrupt_result_keeps_attempt_visible(self):
        path = self.trial("trial-a", "task-a")
        (path / "result.json").write_text("[", encoding="utf-8")
        common.write_json(path / "config.json", {"task": {"path": "/synthetic/task-a"}})
        row = summarize.collect_trials(path.parent, "reward")[0]
        self.assertEqual(row["task"], "task-a")
        self.assertIsNone(row["reward"])
        self.assertFalse(row["finished"])

    def test_configuration_rejects_resource_and_timeout_override(self):
        for group, field in [("agent", "override_timeout_sec"), ("dataset", "memory_mb"), (None, "timeout_multiplier")]:
            cfg = deepcopy(self.cfg)
            target = cfg[group] if group else cfg
            target[field] = 999
            path = self.run / "bad.json"
            common.write_json(path, cfg)
            with self.assertRaises(common.EvaluationError):
                common.load_config(path)

    def test_generated_job_preserves_original_resource_and_timeout_contract(self):
        def validation(argv, **kwargs):
            obj = json.loads(kwargs["input"])
            # Native Harbor omits empty env dictionaries when serializing.
            if obj["environment"].get("env") == {}:
                obj["environment"].pop("env")
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(obj), stderr="")
        for fields in [["n_concurrent_trials", "retry"], ["orchestrator"]]:
            with patch.object(common, "runtime_fields", return_value=fields), patch.object(common.subprocess, "run", side_effect=validation):
                data = common.job_config(self.cfg, self.run)
            self.assertEqual(data["timeout_multiplier"], 1)
            self.assertNotIn("override_memory_mb", data["environment"])
            self.assertNotIn("override_timeout_sec", data["agents"][0])
            retry = data.get("retry") or data["orchestrator"]["retry"]
            self.assertEqual(retry["max_retries"], 0)
            self.assertEqual(data["agents"][0]["env"]["ANTHROPIC_API_KEY"], "${TB21_API_KEY}")

    def test_silently_ignored_native_fields_fail_before_launch(self):
        def ignored(argv, **kwargs):
            obj = json.loads(kwargs["input"])
            obj["agents"][0].pop("env")
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(obj), stderr="")
        with patch.object(common, "runtime_fields", return_value=["n_concurrent_trials", "retry"]), patch.object(common.subprocess, "run", side_effect=ignored):
            with self.assertRaises(common.EvaluationError):
                common.job_config(self.cfg, self.run)

    def test_duplicate_launch_reservation_never_dispatches_again(self):
        common.write_json(self.run / "launch.json", {"status": "reserved"})
        with patch.object(runner, "verify_inputs"), patch.object(runner, "require_preflight", return_value={}), patch.object(runner.subprocess, "Popen") as popen:
            with self.assertRaises(common.EvaluationError):
                runner.launch(self.run, self.cfg, self.manifest)
        popen.assert_not_called()

    def test_failed_preflight_never_dispatches(self):
        common.write_json(self.run / "preflight.json", {"passed": False})
        with patch.object(runner, "verify_inputs"), patch.object(runner.subprocess, "Popen") as popen:
            with self.assertRaises(common.EvaluationError):
                runner.launch(self.run, self.cfg, self.manifest)
        popen.assert_not_called()

    def test_foreground_process_records_exit_and_reserves_run_permanently(self):
        script = self.run.parent / "synthetic-runtime.py"
        script.write_text("print('synthetic Harbor process')\n", encoding="utf-8")
        with patch.object(runner, "verify_inputs"), patch.object(runner, "require_preflight", return_value={}), patch.object(runner, "harbor_command", return_value=[sys.executable, str(script)]):
            state = runner.launch(self.run, self.cfg, self.manifest)
            self.assertEqual(state["exit_code"], 0)
            self.assertEqual(state["status"], "exited")
            self.assertIn("synthetic Harbor process", (self.run / "harbor.log").read_text())
            with self.assertRaises(common.EvaluationError):
                runner.launch(self.run, self.cfg, self.manifest)

    def test_changed_image_invalidates_passing_preflight(self):
        import socket
        report = {"passed": True, "host": socket.gethostname(), "config_fingerprint": common.digest(self.cfg),
                  "dataset_fingerprint": self.manifest["fingerprint"], "environment_fingerprint": "synthetic-env",
                  "images": {"synthetic-image": "sha256:before"}}
        common.write_json(self.run / "preflight.json", report)
        with patch.object(preflight, "environment_fingerprint", return_value="synthetic-env"), patch.object(preflight, "image_inventory", return_value={"synthetic-image": "sha256:after"}):
            with self.assertRaises(common.EvaluationError):
                preflight.require_preflight(self.run, self.cfg, self.manifest)

    def test_changed_endpoint_invalidates_passing_preflight(self):
        import socket
        report = {"passed": True, "host": socket.gethostname(), "config_fingerprint": common.digest(self.cfg),
                  "dataset_fingerprint": self.manifest["fingerprint"], "environment_fingerprint": "old-endpoint-hash"}
        common.write_json(self.run / "preflight.json", report)
        with patch.object(preflight, "environment_fingerprint", return_value="new-endpoint-hash"):
            with self.assertRaises(common.EvaluationError):
                preflight.require_preflight(self.run, self.cfg, self.manifest)

    def test_reuse_does_not_pull_start_or_run_dependency_probes(self):
        self.cfg["probes"] = [{"name": "must-not-run", "scope": "host", "argv": ["synthetic-install"]}]
        def external(argv, timeout=60):
            return {"ok": True, "output": json.dumps({}) if argv[1] == "info" else "synthetic"}
        with patch.object(preflight, "verify_inputs"), patch.object(preflight, "runtime_fields"), patch.object(preflight, "command", side_effect=external) as cmd, patch.object(preflight, "resources", return_value={"ok": True}), patch.object(preflight, "image_inventory", return_value={"synthetic-image": "sha256:synthetic"}), patch.object(preflight, "docker_probe") as probe, patch.dict(os.environ, {"TB21_API_KEY": "synthetic-key", "TB21_BASE_URL": "https://synthetic.example"}):
            report = preflight.preflight(self.run, self.cfg, self.manifest)
        probe.assert_not_called()
        self.assertTrue(report["passed"])
        self.assertIn("end_to_end_smoke", report["skipped"])
        self.assertFalse(any("pull" in call.args[0] or "synthetic-install" in call.args[0] for call in cmd.call_args_list))

    def test_full_mode_without_dependency_coverage_fails(self):
        self.cfg["mode"] = "full"
        with patch.object(preflight, "verify_inputs"), patch.object(preflight, "runtime_fields"), patch.object(preflight, "command", return_value={"ok": True, "output": "{}"}), patch.object(preflight, "resources", return_value={"ok": True}), patch.object(preflight, "image_inventory", return_value={"synthetic-image": "sha256:synthetic"}), patch.object(preflight, "docker_probe", return_value={"ok": True}), patch.dict(os.environ, {"TB21_API_KEY": "synthetic-key", "TB21_BASE_URL": "https://synthetic.example"}):
            report = preflight.preflight(self.run, self.cfg, self.manifest)
        self.assertFalse(report["passed"])

    def test_missing_image_blocks_reuse(self):
        with patch.object(preflight, "verify_inputs"), patch.object(preflight, "runtime_fields"), patch.object(preflight, "command", return_value={"ok": True, "output": "{}"}), patch.object(preflight, "resources", return_value={"ok": True}), patch.object(preflight, "image_inventory", return_value={"synthetic-image": None}), patch.dict(os.environ, {"TB21_API_KEY": "synthetic-key", "TB21_BASE_URL": "https://synthetic.example"}):
            self.assertFalse(preflight.preflight(self.run, self.cfg, self.manifest)["passed"])

    def test_export_hashes_and_raw_opt_in(self):
        self.trial("trial-a", "task-a", 1)
        summarize.write_summary(self.run, self.cfg, self.manifest)
        target = self.run.parent / "report.tar.gz"
        summarize.export(self.run, target)
        with tarfile.open(target) as archive:
            names = archive.getnames()
            self.assertFalse(any(x.startswith("jobs/") for x in names))
            for line in archive.extractfile("SHA256SUMS").read().decode().splitlines():
                expected, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(), expected)
        with self.assertRaises(FileExistsError):
            summarize.export(self.run, target)
        raw = self.run.parent / "private.tar.gz"
        summarize.export(self.run, raw, include_raw=True)
        with tarfile.open(raw) as archive:
            self.assertIn("jobs/evaluation/trial-a/result.json", archive.getnames())

    def test_repo_location_and_changed_inputs_rejected(self):
        with self.assertRaises(common.EvaluationError):
            common.check_run_location(ROOT / "synthetic-results")
        cfg = deepcopy(self.cfg)
        cfg["concurrency"] = 99
        with self.assertRaises(common.EvaluationError):
            common.verify_inputs(self.run, cfg, self.manifest)

    def test_nested_skill_installs_with_flat_name_in_isolated_dry_run(self):
        bash = os.environ.get("TB21_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        fake = self.run.parent / "installer-fixture"
        fake.mkdir()
        source = (ROOT / "install_all_skills.sh").read_text(encoding="utf-8")
        (fake / "install_all_skills.sh").write_text(source, encoding="utf-8", newline="\n")
        (fake / "README.md").write_text("synthetic fixture", encoding="utf-8")
        paths = set(re.findall(r'\|\$\{REPO_ROOT\}/([^"\n]+)', source))
        humanize = fake / "skills/lightop-skills/humanize"
        paths |= {"skills/lightop-skills/humanize/skills/" + name for name in
                  ["ask-codex", "ask-gemini", "humanize", "humanize-gen-plan", "humanize-refine-plan", "humanize-rlcr", "humanize-kernel-agent-loop", "ncu-report"]}
        for path in paths:
            directory = fake / path
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "SKILL.md").write_text("synthetic", encoding="utf-8")
        for name in ["scripts", "hooks", "prompt-template", "templates", "config", "agents"]:
            (humanize / name).mkdir(exist_ok=True)
        target = self.run.parent / "installed"
        result = subprocess.run([bash, str(fake / "install_all_skills.sh"), "--repo-root", str(fake),
                                 "--dry-run", "--copy", "--codex-skills-dir", str(target)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        line = next(x for x in result.stdout.splitlines() if "copy " in x and "terminal-bench21-evaluation" in x)
        self.assertIn("skills/agent-dataset-evaluation/terminal-bench21-evaluation", line)
        self.assertIn("installed/terminal-bench21-evaluation", line.replace("\\", "/"))
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
