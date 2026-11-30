#!/usr/bin/env python3
"""TB2.1 workflow helpers. No benchmark results are bundled with this skill."""
from __future__ import annotations

import argparse
import json
import sys

from common import EvaluationError, load_config, load_run, redact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init", help="Freeze a pinned dataset/config in a NEW outside-repo run directory")
    init.add_argument("--config", required=True)
    init.add_argument("--run-dir", required=True)
    for action in ("preflight", "smoke", "run", "status", "summarize", "export"):
        sub = commands.add_parser(action)
        sub.add_argument("--run-dir", required=True)
        if action == "export":
            sub.add_argument("--output", required=True)
            sub.add_argument("--include-raw", action="store_true", help="Include unmodified sensitive logs/evidence; local use, inspect before sharing")
    args = parser.parse_args()
    if args.action == "init":
        from runner import initialize
        result = initialize(load_config(args.config), args.run_dir)
    else:
        run, cfg, manifest = load_run(args.run_dir)
        if args.action == "preflight":
            from preflight import preflight
            result = preflight(run, cfg, manifest)
        elif args.action == "smoke":
            from runner import smoke
            result = smoke(run, cfg, manifest)
        elif args.action == "run":
            from runner import launch
            result = launch(run, cfg, manifest)
        else:
            from summarize import export, summary, write_summary
            if args.action == "status":
                result = summary(run, cfg, manifest)
            else:
                result = write_summary(run, cfg, manifest)
                if args.action == "export":
                    result = export(run, args.output, args.include_raw)
    print(redact(json.dumps(result, indent=2, ensure_ascii=False)))
    if result.get("passed") is False or result.get("exit_code", 0) != 0:
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EvaluationError, OSError, ValueError, KeyError) as exc:
        print("tb21: " + redact(exc), file=sys.stderr)
        sys.exit(2)
