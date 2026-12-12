"""Shared, standard-library-only helpers. Run with Python 3.12+."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from datetime import datetime, timezone


class EvaluationError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def redact(text):
    text = str(text)
    # Also cover credentials embedded in otherwise non-sensitive proxy env names.
    for key, value in os.environ.items():
        if value and len(value) >= 4 and (re.search(r"KEY|TOKEN|SECRET|PASSWORD|PROXY", key, re.I)):
            text = text.replace(value, "[REDACTED]")
    text = re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@", r"\1[REDACTED]@", text)
    return text


def command(argv, timeout=60, env=None):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, env=env)
        return {"ok": result.returncode == 0, "returncode": result.returncode,
                "output": redact(result.stdout + result.stderr)[-16000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "returncode": None, "output": redact(exc)}


def must(argv, timeout=60):
    result = command(argv, timeout)
    if not result["ok"]:
        raise EvaluationError(result["output"])
    return result["output"].strip()


def only_keys(obj, keys, label):
    if not isinstance(obj, dict) or set(obj) - set(keys):
        raise EvaluationError(f"Unknown fields or non-object at {label}; resource/timeout overrides are unsupported")


def load_config(path):
    cfg = read_json(path)
    only_keys(cfg, ["mode", "dataset", "runtime", "agent", "attempts", "concurrency",
                    "reward_metric", "network_env", "method", "probes"], "config")
    only_keys(cfg["dataset"], ["path", "revision", "expected_tasks"], "dataset")
    only_keys(cfg["runtime"], ["python", "harbor_version"], "runtime")
    only_keys(cfg["agent"], ["name", "version", "model", "reasoning_effort", "env"], "agent")
    if cfg["mode"] not in ("full", "reuse") or cfg["agent"]["name"] != "claude-code":
        raise EvaluationError("Supported modes: full/reuse; supported Agent: claude-code")
    for value in [cfg["attempts"], cfg["concurrency"], cfg["dataset"]["expected_tasks"]]:
        if type(value) is not int or value < 1:
            raise EvaluationError("Attempts, concurrency and expected_tasks must be positive integers")
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["dataset"]["revision"]):
        raise EvaluationError("Use a full immutable Git revision; export Hub releases to a pinned checkout first")
    for value in [cfg["runtime"]["harbor_version"], cfg["agent"]["version"], cfg["agent"]["model"]]:
        if not value or "REPLACE_" in value or value in ("latest", "main"):
            raise EvaluationError("Pin Harbor, Agent and model before creating a run")
    if cfg["agent"]["reasoning_effort"] not in ("low", "medium", "high", "xhigh", "max"):
        raise EvaluationError("Unsupported reasoning_effort")
    if not cfg.get("method"):
        raise EvaluationError("Record model/gateway versions, sampling and output budget in method")
    for key in ("model_revision", "sampling", "output_budget"):
        value = cfg["method"].get(key)
        if not isinstance(value, str) or not value.strip() or value.startswith(("REPLACE_", "RECORD_")):
            raise EvaluationError(f"Record the actual {key} in method; do not leave template placeholders")
    if not isinstance(cfg["agent"]["env"], dict) or not isinstance(cfg["network_env"], list):
        raise EvaluationError("agent.env must be an object and network_env a list")
    for name in [*cfg["agent"]["env"], *cfg["agent"]["env"].values(), *cfg["network_env"]]:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise EvaluationError("Environment mappings contain variable names, never literal values")
    if not {"ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"} <= cfg["agent"]["env"].keys():
        raise EvaluationError("Configure the Claude Code endpoint and API key env names")
    for probe in cfg["probes"]:
        only_keys(probe, ["name", "scope", "image", "argv", "timeout_sec"], "probe")
        if probe["scope"] not in ("host", "container") or not probe.get("argv"):
            raise EvaluationError("Each probe needs scope and an argv list")
        if not isinstance(probe["argv"], list) or not all(isinstance(x, str) for x in probe["argv"]):
            raise EvaluationError("Probe argv must be a string array")
    return cfg


def check_run_location(path):
    path = Path(path).expanduser().resolve()
    skill = Path(__file__).resolve().parents[1]
    protected = next((p for p in skill.parents if (p / ".git").exists()), skill)
    if path == protected or protected in path.parents:
        raise EvaluationError("Keep run data outside the skill repository")
    return path


def dataset_manifest(cfg):
    root = Path(cfg["dataset"]["path"]).expanduser().resolve()
    revision = must(["git", "-C", str(root), "rev-parse", "HEAD"])
    if revision != cfg["dataset"]["revision"]:
        raise EvaluationError("Dataset HEAD differs from pinned revision")
    if must(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all", "--", "."]):
        raise EvaluationError("Dataset has modified/untracked task files")
    tasks = []
    for task in sorted(root.iterdir()):
        if not task.is_dir() or task.name.startswith("."):
            continue
        required = [task / "task.toml", task / "instruction.md", task / "tests/test.sh"]
        if not all(p.is_file() for p in required):
            raise EvaluationError(f"Incomplete task: {task.name}")
        data = tomllib.loads(required[0].read_text(encoding="utf-8"))
        env = data.get("environment", {})
        verifier = data.get("verifier", {})
        images = [env.get("docker_image")]
        if verifier.get("environment", {}).get("docker_image"):
            images.append(verifier["environment"]["docker_image"])
        if not all(images):
            raise EvaluationError(f"{task.name}: helper requires prebuilt Docker images; use a version-specific adapter for builds")
        files = {}
        for file in sorted(task.rglob("*")):
            if file.is_symlink():
                raise EvaluationError(f"Unresolved task symlink: {file}")
            if file.is_file():
                files[file.relative_to(task).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
        tasks.append({"name": task.name, "files": files, "images": images,
                      "environment": env, "agent": data.get("agent", {}), "verifier": verifier})
    if len(tasks) != cfg["dataset"]["expected_tasks"]:
        raise EvaluationError(f"Expected {cfg['dataset']['expected_tasks']} tasks, found {len(tasks)}")
    return {"revision": revision, "tasks": tasks, "fingerprint": digest(tasks)}


def runtime_fields(cfg):
    code = ("import json,importlib.metadata; from harbor.models.job.config import JobConfig; "
            "print(json.dumps({'version':importlib.metadata.version('harbor'),"
            "'fields':list(JobConfig.model_fields)}))")
    data = json.loads(must([cfg["runtime"]["python"], "-c", code]))
    if data["version"] != cfg["runtime"]["harbor_version"]:
        raise EvaluationError("Installed Harbor version differs from configuration")
    return data["fields"]


def job_config(cfg, run, dataset_path=None, job_name="evaluation", attempts=None):
    # Schema shape is selected from the pinned installed Harbor, not guessed from latest docs.
    fields = runtime_fields(cfg)
    agent = cfg["agent"]
    data = {"job_name": job_name, "jobs_dir": str(run / "jobs"),
            "n_attempts": attempts if attempts is not None else cfg["attempts"],
            "timeout_multiplier": 1.0,
            "environment": {"type": "docker"},
            "agents": [{"name": agent["name"], "model_name": agent["model"],
                        "kwargs": {"version": agent["version"], "reasoning_effort": agent["reasoning_effort"]},
                        "env": {key: "${" + value + "}" for key, value in agent["env"].items()}}],
            "datasets": [{"path": str(dataset_path or Path(cfg["dataset"]["path"]).resolve())}]}
    if cfg["network_env"]:
        data["environment"]["env"] = {key: "${" + key + "}" for key in cfg["network_env"]}
    scheduling = {"n_concurrent_trials": 1 if dataset_path else cfg["concurrency"],
                  "retry": {"max_retries": 0}}
    if "n_concurrent_trials" in fields and "retry" in fields:
        data.update(scheduling)
    elif "orchestrator" in fields:
        data["orchestrator"] = {"type": "local", **scheduling}
    else:
        raise EvaluationError("Unsupported Harbor scheduling schema; adapt explicitly")
    code = ("import json,sys; from harbor.models.job.config import JobConfig; "
            "raw=json.load(sys.stdin); obj=JobConfig.model_validate(raw); "
            "print(json.dumps(obj.model_dump(mode='json'))) ")
    result = subprocess.run([cfg["runtime"]["python"], "-c", code], input=json.dumps(data),
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise EvaluationError("Harbor config rejected: " + redact(result.stderr))
    normalized = json.loads(result.stdout)
    # A Pydantic model can silently ignore unknown fields. Verify all requested fields survived.
    def retained(want, got):
        if isinstance(want, dict):
            return isinstance(got, dict) and all(k in got and retained(v, got[k]) for k, v in want.items())
        if isinstance(want, list):
            return isinstance(got, list) and len(want) == len(got) and all(retained(a, b) for a, b in zip(want, got))
        return want == got
    if not retained(data, normalized):
        raise EvaluationError("Pinned Harbor ignored/changed required fields; adapt before running")
    return data


def harbor_command(cfg, *args):
    return [cfg["runtime"]["python"], "-m", "harbor.cli.main", *args]


def load_run(run):
    run = Path(run).resolve()
    return run, load_config(run / "evaluation.json"), read_json(run / "dataset-manifest.json")


def verify_inputs(run, cfg, manifest):
    if digest(cfg) != manifest["config_fingerprint"]:
        raise EvaluationError("Configuration changed since init; create a new run")
    if dataset_manifest(cfg)["fingerprint"] != manifest["fingerprint"]:
        raise EvaluationError("Dataset changed since init")
    native = job_config(cfg, run)
    if native != read_json(run / "harbor-job.json"):
        raise EvaluationError("Run configuration changed since init; create a new run")
