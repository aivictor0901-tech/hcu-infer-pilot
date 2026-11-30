"""Readiness evidence; full mode may pull images, reuse mode never does."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import socket
import uuid

from common import (EvaluationError, command, digest, now, read_json,
                    runtime_fields, verify_inputs, write_json)


def image_inventory(images):
    inventory = {}
    for image in images:
        result = command(["docker", "image", "inspect", "--format", "{{.Id}}", image])
        inventory[image] = result["output"].strip() if result["ok"] else None
    return inventory


def environment_fingerprint(cfg):
    # Hash values to invalidate readiness when endpoint/proxy/output settings change; never persist values.
    names = set(cfg["network_env"]) | set(cfg["agent"]["env"].values())
    names |= {key for key in os.environ if key.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))}
    for probe in cfg["probes"]:
        for arg in probe["argv"]:
            names.update(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", arg))
    return digest({key: os.environ.get(key) for key in sorted(names)})


def resources(cfg, manifest, docker):
    memory = []
    cpus = []
    for task in manifest["tasks"]:
        env, ver = task["environment"], task["verifier"]
        # Separate verification can need another sandbox; use a conservative capacity bound.
        separate = ver.get("environment_mode") == "separate" or "environment" in ver
        venv = ver.get("environment", {})
        memory.append(env.get("memory_mb", 0) + (venv.get("memory_mb", env.get("memory_mb", 0)) if separate else 0))
        cpus.append(env.get("cpus", 0))
    peak = sum(sorted(memory, reverse=True)[:cfg["concurrency"]])
    capacity = docker.get("MemTotal", 0) / (1024 * 1024)
    available = capacity
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = min(available, int(line.split()[1]) / 1024)
    disk_path = Path(docker.get("DockerRootDir", "/"))
    if not disk_path.exists():
        raise EvaluationError("Docker data path is not local; run preflight on the evaluation host")
    free_disk_mb = shutil.disk_usage(disk_path).free / (1024 * 1024)
    return {"ok": peak > 0 and available >= peak and free_disk_mb > 0,
            "task_memory_upper_bound_mb": peak, "host_available_memory_mb": int(available),
            "docker_memory_mb": int(capacity), "docker_free_disk_mb": int(free_disk_mb),
            "task_cpu_upper_bound": sum(sorted(cpus, reverse=True)[:cfg["concurrency"]]),
            "docker_cpus": docker.get("NCPU"),
            "note": "Capacity snapshot, not a guarantee against per-task OOM. Reserve host headroom and check disk/inodes separately."}


def docker_probe(image, argv, cfg, timeout):
    name = "tb21-preflight-" + uuid.uuid4().hex
    args = ["docker", "run", "--rm", "--name", name]
    for key in cfg["network_env"]:
        args.extend(["-e", key])
    args.extend(["--entrypoint", argv[0], image, *argv[1:]])
    try:
        return command(args, timeout)
    finally:
        # docker-client timeout does not necessarily kill the container. Remove only this probe.
        command(["docker", "rm", "-f", name], 30)


def preflight(run, cfg, manifest):
    if (run / "launch.json").exists():
        raise EvaluationError("Do not change readiness evidence after formal launch")
    verify_inputs(run, cfg, manifest)
    checks = []
    def add(name, result):
        checks.append({"name": name, **result})
    runtime_fields(cfg)
    missing = [name for name in set(cfg["agent"]["env"].values()) | set(cfg["network_env"])
               if not os.environ.get(name)]
    add("required_environment", {"ok": not missing, "missing_variable_names": missing})
    info = command(["docker", "info", "--format", "{{json .}}"])
    add("docker", info)
    add("docker_compose", command(["docker", "compose", "version"]))
    images = sorted({image for task in manifest["tasks"] for image in task["images"]})
    if info["ok"]:
        import json
        docker = json.loads(info["output"])
        add("capacity", resources(cfg, manifest, docker))
        if cfg["mode"] == "full":
            for image in images:
                # Retain an existing local image. Record its content ID rather than refreshing mutable tags.
                if not image_inventory([image])[image]:
                    add("pull:" + image, command(["docker", "pull", image], 900))
                add("start:" + image, docker_probe(image, ["/bin/sh", "-c", "true"], cfg, 60))
    inventory = image_inventory(images)
    add("images_present", {"ok": all(inventory.values()), "missing": [k for k, v in inventory.items() if not v]})
    if cfg["mode"] == "full":
        covered = set()
        host_probe = False
        for probe in cfg["probes"]:
            # Probe definitions are trusted operator input, not commands extracted from task instructions.
            argv = [os.path.expandvars(x) for x in probe["argv"]]
            unresolved = re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", " ".join(argv))
            if unresolved:
                add(probe["name"], {"ok": False, "missing_variable_names": unresolved})
                continue
            timeout = probe.get("timeout_sec", 120)
            if probe["scope"] == "host":
                host_probe = True
                add(probe["name"], command(argv, timeout))
            else:
                selected = images if probe.get("image") == "*" else [probe.get("image")]
                if any(image not in images for image in selected):
                    raise EvaluationError("Container probe must select a task image or '*'")
                for image in selected:
                    covered.add(image)
                    add(probe["name"] + ":" + image, docker_probe(image, argv, cfg, timeout))
        add("dependency_probe_coverage", {"ok": host_probe and covered == set(images),
                                         "missing_container_images": sorted(set(images) - covered),
                                         "host_probe_configured": host_probe})
    report = {"created_at": now(), "host": socket.gethostname(), "mode": cfg["mode"],
              "config_fingerprint": digest(cfg), "dataset_fingerprint": manifest["fingerprint"],
              "environment_fingerprint": environment_fingerprint(cfg), "images": inventory,
              "checks": checks, "passed": all(c["ok"] for c in checks),
              "skipped": [] if cfg["mode"] == "full" else
              ["installation", "image_pull", "image_start", "host_and_container_dependency_probes", "end_to_end_smoke"]}
    write_json(run / "preflight.json", report)
    return report


def require_preflight(run, cfg, manifest):
    report = read_json(run / "preflight.json")
    if not report["passed"] or report["config_fingerprint"] != digest(cfg):
        raise EvaluationError("Preflight failed or config changed; rerun preflight")
    if report["dataset_fingerprint"] != manifest["fingerprint"] or report["host"] != socket.gethostname():
        raise EvaluationError("Dataset or evaluation host changed; rerun preflight")
    if report["environment_fingerprint"] != environment_fingerprint(cfg):
        raise EvaluationError("Endpoint, credentials or environment settings changed; rerun preflight")
    if report["images"] != image_inventory(report["images"]):
        raise EvaluationError("Task image IDs changed/disappeared; rerun preflight")
    return report
