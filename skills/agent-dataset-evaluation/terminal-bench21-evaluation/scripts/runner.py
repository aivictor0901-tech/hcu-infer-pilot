"""Foreground execution with a permanent per-run launch reservation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import uuid

from common import (EvaluationError, check_run_location, dataset_manifest, digest,
                    harbor_command, job_config, now, read_json, verify_inputs, write_json)
from preflight import require_preflight


def initialize(cfg, run):
    run = check_run_location(run)
    manifest = dataset_manifest(cfg)
    manifest["config_fingerprint"] = digest(cfg)
    native = job_config(cfg, run)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "evaluation.json", cfg)
    write_json(run / "dataset-manifest.json", manifest)
    write_json(run / "harbor-job.json", native)
    return {"run_dir": str(run), "task_count": len(manifest["tasks"]),
            "expected_attempts": len(manifest["tasks"]) * cfg["attempts"]}


def smoke(run, cfg, manifest):
    if cfg["mode"] != "full":
        raise EvaluationError("Reuse mode skips preparation; start a new full-mode run to run smoke")
    if (run / "launch.json").exists():
        raise EvaluationError("Formal run already launched")
    evidence = require_preflight(run, cfg, manifest)
    verify_inputs(run, cfg, manifest)
    suffix = uuid.uuid4().hex
    dataset = run / "smoke-tasks" / suffix
    task = dataset / "synthetic-write-file"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    nonce = uuid.uuid4().hex
    image = manifest["tasks"][0]["images"][0]
    # These limits belong ONLY to our synthetic task. Formal dataset files are never edited.
    (task / "task.toml").write_text(
        '[agent]\ntimeout_sec = 180\n[verifier]\ntimeout_sec = 60\n'
        '[environment]\ncpus = 1\nmemory_mb = 2048\nstorage_mb = 1024\n'
        f'docker_image = {json.dumps(image)}\n', encoding="utf-8")
    (task / "environment/Dockerfile").write_text(f"FROM {image}\n", encoding="utf-8")
    (task / "instruction.md").write_text(
        f"Use your terminal tool to write exactly {nonce} followed by a newline to /tmp/tb21-smoke.txt.\n",
        encoding="utf-8")
    (task / "tests/test.sh").write_text(
        '#!/bin/sh\nmkdir -p /logs/verifier\n'
        f'if [ "$(cat /tmp/tb21-smoke.txt 2>/dev/null)" = "{nonce}" ]; then\n'
        '  echo 1 > /logs/verifier/reward.txt\nelse\n  echo 0 > /logs/verifier/reward.txt\nfi\n', encoding="utf-8")
    name = "smoke-" + suffix
    path = run / (name + ".json")
    write_json(path, job_config(cfg, run, dataset, name, attempts=1))
    log = run / (name + ".log")
    with log.open("wb") as stream:
        result = subprocess.run(harbor_command(cfg, "run", "--config", str(path)), stdout=stream, stderr=subprocess.STDOUT)
    from summarize import collect_trials
    rows = collect_trials(run / "jobs" / name, "reward")
    passed = result.returncode == 0 and len(rows) == 1 and rows[0]["reward"] == 1 and rows[0]["finished"]
    report = {"created_at": now(), "passed": passed, "job": name,
              "preflight_fingerprint": digest(evidence), "log": log.name}
    write_json(run / "smoke.json", report)
    return report


def launch(run, cfg, manifest):
    verify_inputs(run, cfg, manifest)
    evidence = require_preflight(run, cfg, manifest)
    if cfg["mode"] == "full":
        test = read_json(run / "smoke.json")
        if not test["passed"] or test["preflight_fingerprint"] != digest(evidence):
            raise EvaluationError("A passing end-to-end smoke for the current preflight is required")
    if (run / "jobs/evaluation").exists():
        raise EvaluationError("Existing formal job; inspect it instead of launching again")
    try:
        fd = os.open(run / "launch.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise EvaluationError("Launch already reserved; no duplicate dispatch or automatic retry") from None
    state = {"started_at": now(), "status": "reserved", "config_fingerprint": digest(cfg)}
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(state, stream)
    # Foreground on purpose: run inside tmux/systemd on the dedicated evaluation host.
    with (run / "harbor.log").open("ab") as log:
        try:
            child = subprocess.Popen(harbor_command(cfg, "run", "--config", str(run / "harbor-job.json")),
                                     stdout=log, stderr=subprocess.STDOUT)
            state.update(status="running", pid=child.pid)
            write_json(run / "launch.json", state)
            code = child.wait()
            state.update(status="exited", exit_code=code, finished_at=now())
        except BaseException:
            # Do not erase reservation or assume a detached child/container stopped.
            state.update(status="interrupted_inspect_processes")
            write_json(run / "launch.json", state)
            raise
    write_json(run / "launch.json", state)
    return state
