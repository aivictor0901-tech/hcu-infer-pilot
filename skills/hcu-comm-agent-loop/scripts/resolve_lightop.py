"""Locate installed or checked-out LightOp guidance without executing it."""
import argparse
import json
import os
from pathlib import Path
import re

SKILL = Path(__file__).resolve().parents[1]
NAMES = ("lightop-skill", "lightop-kernel-agent-loop", "lightop-kernel-knowledge",
         "dcu-profiler-report")
SPECIAL = ("lightop-skills/docs/lightop-skills.zh-CN.md",
           "lightop-skills/knowledge/SKILL.md",
           "lightop-skills/humanize/skills/humanize-kernel-agent-loop/SKILL.md",
           "lightop-skills/humanize/skills/ncu-report/SKILL.md")


def resolve(roots):
    seen = set()
    for root in roots:
        root = Path(root).expanduser()
        for parent in (root, root / "skills", root / ".agents" / "skills"):
            candidates = [parent / name / "SKILL.md" for name in NAMES]
            candidates += [parent / rel for rel in SPECIAL]
            if parent.name == "lightop-skills":
                candidates += [parent.parent / rel for rel in SPECIAL]
            if parent.name in NAMES:
                candidates.append(parent / "SKILL.md")
            for item in candidates:
                if not item.is_file() or item.resolve() in seen:
                    continue
                seen.add(item.resolve())
                text = item.read_text(encoding="utf-8-sig")
                name = re.search(r"^name:\s*(\S+)", text, re.M)
                declared = name.group(1).strip("'\"") if name else None
                runtime = (declared in ("humanize-kernel-agent-loop", "ncu-report") or
                           "humanize" in item.resolve().parts or
                           "setup-rlcr-loop.sh" in text)
                yield {"name": declared or item.name, "path": str(item.resolve()),
                       "via": str(item), "usage": "reference_only" if runtime else "read_guidance"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, action="append",
                   help="Skills directory, checkout or skill folder. Repeatable. Replaces default search.")
    args = p.parse_args()
    roots = args.root or [
        Path.cwd() / ".agents" / "skills",
        Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "skills",
        Path.home() / ".agents" / "skills", Path.cwd() / "skills", SKILL.parent]
    matches = list(resolve(roots))
    print(json.dumps({"guides": matches,
                      "fallback": "references/lightop-integration.md"}, indent=2))


if __name__ == "__main__":
    main()
