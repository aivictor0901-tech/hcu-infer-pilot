"""Read raw rewards without modifying Harbor artifacts or applying review deductions."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

from common import EvaluationError, now, read_json, redact, write_json


def optional_json(path):
    try:
        return read_json(path), None
    except FileNotFoundError:
        return {}, None
    except (ValueError, OSError) as exc:
        return {}, redact(exc)


def number(value):
    # NaN, infinity, bool, strings and arbitrary reward objects are not successful attempts.
    return value if type(value) in (int, float) and math.isfinite(value) else None


def collect_trials(job, metric):
    job = Path(job)
    rows = []
    if not job.exists():
        return rows
    for trial in sorted(job.iterdir()):
        if not trial.is_dir() or not any((trial / p).exists() for p in ("result.json", "config.json", "verifier", "agent")):
            continue
        result, result_error = optional_json(trial / "result.json")
        config, config_error = optional_json(trial / "config.json")
        if not isinstance(result, dict):
            result, result_error = {}, "invalid_result_structure"
        if not isinstance(config, dict):
            config, config_error = {}, "invalid_trial_config_structure"
        issues = [x for x in [result_error, config_error] if x]
        task_path = config.get("task", {}).get("path") or result.get("config", {}).get("task", {}).get("path")
        name = result.get("task_name") or (Path(task_path).name if task_path else None)
        rewards = (result.get("verifier_result") or {}).get("rewards")
        raw, source = rewards, "result.json:verifier_result.rewards"
        json_path, text_path = trial / "verifier/reward.json", trial / "verifier/reward.txt"
        reward = None
        if json_path.exists():
            raw, error = optional_json(json_path)
            source = "verifier/reward.json"
            if error:
                issues.append("invalid_reward_json: " + error)
                raw = None
            elif isinstance(raw, dict):
                reward = number(raw.get(metric))
        elif text_path.exists():
            source = "verifier/reward.txt"
            raw = text_path.read_text(encoding="utf-8").strip()
            try:
                reward = number(float(raw))
            except ValueError:
                issues.append("invalid_reward_text")
        elif isinstance(raw, dict):
            reward = number(raw.get(metric))
        if reward is None:
            issues.append("missing_or_invalid_reward")
        elif reward not in (0, 1):
            issues.append("non_binary_reward: select the correct metric/schema before reporting TB success rate")
        if isinstance(rewards, dict) and reward is not None and number(rewards.get(metric)) != reward:
            issues.append("reward_file_and_result_disagree")
        exception = result.get("exception_info") or {}
        if exception:
            issues.append(exception.get("exception_type", "trial_exception"))
        rows.append({"task": name, "trial": trial.name, "finished": bool(result.get("finished_at")),
                     "raw_reward": raw, "reward": reward, "reward_source": source,
                     "harbor_rewards": rewards, "harbor_reward_valid": result.get("reward_valid"),
                     "exception_type": exception.get("exception_type"),
                     "exception_message": redact(exception.get("exception_message", "")),
                     "issues": issues})
    return rows


def summary(run, cfg, manifest):
    job = run / "jobs/evaluation"
    rows = collect_trials(job, cfg["reward_metric"])
    aliases = {}
    for task in manifest["tasks"]:
        aliases[task["name"]] = task["name"]
        # Newer task schemas can namespace task.name while the directory stays short.
        aliases["terminal-bench/" + task["name"]] = task["name"]
    for row in rows:
        row["task"] = aliases.get(row["task"], row["task"])
    names = {task["name"] for task in manifest["tasks"]}
    counts = Counter(row["task"] for row in rows)
    finished = sum(row["finished"] for row in rows)
    expected = len(names) * cfg["attempts"]
    issues = []
    if set(counts) - names:
        issues.append("Unknown task names; inspect artifacts/schema")
    if any(counts[name] > cfg["attempts"] for name in names):
        issues.append("Extra attempts detected; no best-of selection or silent deletion")
    binary = all(row["reward"] is None or row["reward"] in (0, 1) for row in rows)
    if not binary:
        issues.append("Non-binary rewards; success rate withheld")
    complete = not issues and finished == expected and all(counts[name] == cfg["attempts"] for name in names)
    passed = sum(row["finished"] and row["reward"] == 1 for row in rows)
    missing = sum(row["finished"] and row["reward"] is None for row in rows)
    launch, _ = optional_json(run / "launch.json")
    per_task = []
    for name in sorted(names):
        attempts = [row for row in rows if row["task"] == name]
        task_passed = sum(row["finished"] and row["reward"] == 1 for row in attempts)
        task_finished = sum(row["finished"] for row in attempts)
        per_task.append({"task": name, "observed_attempts": len(attempts), "finished_attempts": task_finished,
                         "passed": task_passed, "expected_attempts": cfg["attempts"],
                         "success_rate": task_passed / cfg["attempts"] if task_finished == len(attempts) == cfg["attempts"] and binary else None})
    data = {"generated_at": now(), "mode": cfg["mode"], "complete": complete,
            "expected_attempts": expected, "observed_attempts": len(rows), "finished_attempts": finished,
            "not_finished_attempts": max(0, expected - finished), "passed": passed,
            "finished_without_reward": missing, "finished_with_zero": sum(row["finished"] and row["reward"] == 0 for row in rows),
            "final_success_rate": passed / expected if complete else None,
            "score_policy": "Raw verifier reward=1 passes. Missing-reward terminal attempts remain null and contribute no success. No review deductions.",
            "launch": launch, "issues": issues, "tasks": per_task, "trials": rows}
    return data


def render_markdown(data, cfg, manifest):
    rate = data["final_success_rate"]
    result = f"{data['passed']}/{data['expected_attempts']} = {rate:.2%}" if rate is not None else "未结束或结果结构需检查；不发布最终整集得分"
    lines = ["# Terminal-Bench 2.1 评测报告", "", f"得分：{result}",
             f"完成：{data['finished_attempts']}/{data['expected_attempts']}；通过：{data['passed']}；"
             f"原始零分：{data['finished_with_zero']}；完成但缺失 reward：{data['finished_without_reward']}。", "",
             f"准备模式：{'A．完整准备' if cfg['mode'] == 'full' else 'B．复用现有环境，跳过准备'}。",
             "环境异常单列，原始 verifier 结果保留；缺失 reward 不改写为原始零分。", "",
             "## 方法", "", f"- 数据集 revision：`{manifest['revision']}`；内容 SHA256：`{manifest['fingerprint']}`",
             f"- 题数：{len(manifest['tasks'])}；每题尝试：{cfg['attempts']}；并发：{cfg['concurrency']}",
             f"- Harbor：`{cfg['runtime']['harbor_version']}`；Agent：`{cfg['agent']['name']} {cfg['agent']['version']}`",
             f"- 模型：`{cfg['agent']['model']}`；reasoning_effort：`{cfg['agent']['reasoning_effort']}`",
             "- CPU、内存、存储、超时和 verifier：继承固定版本的原始任务配置；无覆盖、无自动重试。",
             "- 具体资源见 dataset-manifest.json，网络/镜像/准备证据见 preflight.json；合成 smoke 不计分。",
             "- 单轮为内部评测；是否符合官方榜单要求需另行核对，未自动上传。", "",
             "```json", json.dumps(cfg["method"], indent=2, ensure_ascii=False), "```", ""]
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines.extend(["## 逐题得分", "", "| Task | 完成/计划 | 通过次数 | 通过率 |", "| --- | --- | --- | --- |"])
    for task in data["tasks"]:
        task_rate = f"{task['success_rate']:.2%}" if task["success_rate"] is not None else "pending"
        lines.append(f"| {cell(task['task'])} | {task['finished_attempts']}/{task['expected_attempts']} | {task['passed']} | {task_rate} |")
    lines.extend(["", "## 逐次得分", "", "| Task | Trial | 原始 reward | 状态/异常 |", "| --- | --- | --- | --- |"])
    for row in data["trials"]:
        lines.append(f"| {cell(row['task'])} | {cell(row['trial'])} | {row['reward'] if row['reward'] is not None else 'null'} | "
                     f"{cell(', '.join(row['issues']) or ('finished' if row['finished'] else 'running'))} |")
    lines.extend(["", "## 环境与执行异常", "", "这里只列观测，不据此追加扣分。137 需结合 cgroup/kernel/container 证据判断。", ""])
    for issue in data["issues"]:
        lines.append("- " + issue)
    for row in data["trials"]:
        if row["issues"]:
            lines.append(f"- {cell(row['trial'])}: {cell(', '.join(row['issues']))}; {cell(row['exception_message'])}")
    return redact("\n".join(lines) + "\n")


def write_summary(run, cfg, manifest):
    data = summary(run, cfg, manifest)
    # Only generated reports are redacted; source reward/result/log files are never rewritten.
    data = json.loads(redact(json.dumps(data, ensure_ascii=False)))
    write_json(run / "summary.json", data)
    (run / "report.md").write_text(render_markdown(data, cfg, manifest), encoding="utf-8")
    with (run / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "trial", "finished", "reward", "raw_reward", "reward_source", "issues"])
        for row in data["trials"]:
            writer.writerow([row["task"], row["trial"], row["finished"], row["reward"],
                             json.dumps(row["raw_reward"], ensure_ascii=False), row["reward_source"], "; ".join(row["issues"])])
    return data


def export(run, output, include_raw=False):
    output = Path(output).resolve()
    if output == run or run in output.parents:
        raise EvaluationError("Export outside run directory to avoid archiving the archive")
    fixed = ["evaluation.json", "dataset-manifest.json", "harbor-job.json", "preflight.json",
             "smoke.json", "launch.json", "summary.json", "report.md", "scores.csv"]
    files = [run / name for name in fixed if (run / name).is_file()]
    if include_raw:
        files.extend(p for p in run.rglob("*") if p.is_file() and p not in files)
    for path in files:
        if path.is_symlink() or run not in path.resolve().parents:
            raise EvaluationError("Refusing symlink/outside-run export")
    hashes = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(run).as_posix()}\n" for p in sorted(files))
    # Never overwrite an earlier bundle. Original evidence is local and may contain secrets.
    with output.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for path in sorted(files):
                archive.add(path, arcname=path.relative_to(run).as_posix(), recursive=False)
            blob = hashes.encode()
            info = tarfile.TarInfo("SHA256SUMS")
            info.size = len(blob)
            archive.addfile(info, io.BytesIO(blob))
    return {"archive": str(output), "files": len(files), "raw_included": include_raw,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
