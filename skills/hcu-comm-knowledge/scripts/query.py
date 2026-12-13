"""Search the bundled communication index. No downloads, device calls or dependencies."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ARCH = ("gfx936", "gfx938")
ROUTES = ("single", "ib", "rdma", "hylink", "mixed", "unknown")
OPS = ("allgather", "reducescatter", "allreduce", "embedding", "dispatch", "combine")
CORE = Path(__file__).resolve().parents[1] / "assets" / "knowledge.json"


def read(path, origin):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError("expected a JSON list")
    for row in records:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in
                ("area", "title", "kind", "note", "url", "locator")):
            raise ValueError("invalid record fields")
        for key in ("arch", "routes", "ops"):
            if key == "arch" or key in row:
                values = row.get(key)
                if (not isinstance(values, list) or not values
                        or any(not isinstance(v, str) or not v.strip() for v in values)
                        or (key == "arch" and any(v not in ARCH for v in values))):
                    raise ValueError("invalid " + key + " tag")
        words = re.findall(r"gfx[0-9a-f]{3,4}\b", json.dumps(row, ensure_ascii=False).lower())
        if set(words) - set(ARCH):
            raise ValueError("unsupported architecture")
        if row["kind"] == "历史实测" and len(row["arch"]) != 1:
            raise ValueError("historical measurements need one architecture")
        yield {**row, "origin": origin}


TASKS = {"cp-gather": {"allgather"}, "moe-quant": {"dispatch", "combine"}}


def select(records, arch=None, route=None, op=None, terms=(), task=None, examples=False):
    hits = []
    for row in records:
        if task and not TASKS[task].intersection(row.get("ops", ())):
            continue
        if examples and not row.get("example"):
            continue
        if arch and arch not in row["arch"]:
            continue
        if row["kind"] == "历史实测" and ((route and "routes" not in row) or (op and "ops" not in row)):
            continue
        if route and "routes" in row and route not in row["routes"]:
            continue
        if op and "ops" in row and op not in row["ops"]:
            continue
        text = " ".join(row[k] for k in ("area", "title", "note", "kind", "locator", "url")).casefold()
        text += " " + " ".join(str(x) for x in (
            row.get("example", ""), row.get("observe", ""),
            *row.get("ops", []), *row.get("routes", []))).casefold()
        if not all(word.casefold() in text for word in terms):
            continue
        score = (4 if op and "ops" in row else 0) + (3 if route and "routes" in row else 0)
        score += 1 if arch and len(row["arch"]) == 1 else 0
        if task and row.get("example"):
            score += 2
        hits.append((score, row))
    return [r for _, r in sorted(hits, key=lambda pair: -pair[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCH)
    parser.add_argument("--route", help="any route label, including " + ", ".join(ROUTES))
    parser.add_argument("--op", help="any operation label, including " + ", ".join(OPS))
    parser.add_argument("--task", choices=TASKS, help="entry points for common jobs")
    parser.add_argument("--examples", action="store_true", help="show records with offline examples")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--local", action="store_true", help="add HCU_COMM_LOCAL_INDEX if available")
    parser.add_argument("keywords", nargs="*")
    args = parser.parse_args()
    try:
        records = list(read(CORE, "内置"))
        if args.local:
            path = os.environ.get("HCU_COMM_LOCAL_INDEX")
            if path and Path(path).is_file():
                records += list(read(Path(path), "本地"))
            else:
                print("未找到本地补充索引，使用内置资料。", file=sys.stderr)
        rows = select(records, args.arch, args.route, args.op, args.keywords, args.task, args.examples)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    for r in rows:
        print(f"[{','.join(r['arch'])} | {r['origin']} | {r['kind']}] {r['title']}")
        print("  " + r["note"] + " " + r["locator"])
        if r.get("example"):
            print("  运行目录 hcu-comm-agent-loop  |  " + r["example"])
            print("  观察  " + r.get("observe", ""))
        print("  " + r["url"])
    print(f"共 {len(rows)} 条。具体路径优先，通用参考靠后。")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
