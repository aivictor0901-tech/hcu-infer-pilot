"""Compare logical MoE payloads for a routing snapshot, independently of the implementation."""
import argparse
from collections import Counter
import json
from pathlib import Path


def positive(n, field):
    if type(n) is not int or n <= 0:
        raise ValueError(f"positive integer required for {field}")
    return n


def estimate(case, width=None, groups=("row", 256), hosts=None):
    """Accept a check_moe case or compact routes. Every tokens entry is one logical row."""
    if not isinstance(case, dict):
        raise ValueError("expected object")
    world = positive(case.get("world_size"), "world_size")
    experts = positive(case.get("experts_per_rank"), "experts_per_rank")
    tokens = case.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("need a nonempty tokens list")
    if width is None:
        width = case.get("hidden")
    if width is None and isinstance(tokens[0], dict):
        data = tokens[0].get("activation")
        if isinstance(data, list):
            width = len(data)
    positive(width, "hidden")
    if hosts is None:
        hosts = case.get("rank_hosts")
    if hosts is not None:
        if (not isinstance(hosts, list) or len(hosts) != world
                or not all(type(h) in (str, int) and str(h).strip() for h in hosts)):
            raise ValueError("rank_hosts requires one host ID per rank")
    counts = Counter()
    rank_pairs = Counter()
    unique = set()
    for token in tokens:
        if not isinstance(token, dict) or not isinstance(token.get("routes"), list):
            raise ValueError("each token needs routes")
        src, index = token.get("source"), token.get("token")
        if type(src) is not int or not 0 <= src < world or type(index) is not int or index < 0:
            raise ValueError("invalid source or token")
        if (src, index) in unique:
            raise ValueError("ambiguous source/token ID")
        unique.add((src, index))
        owners = set()
        for item in token["routes"]:
            e = item.get("expert") if isinstance(item, dict) else item
            if type(e) is not int or not 0 <= e < world * experts:
                raise ValueError("expert ID out of range; strip invalid padding first")
            dest = e // experts
            counts["all_slots"] += 1
            if dest != src:
                counts["remote_slots"] += 1
                owners.add(dest)
        for dest in owners:
            rank_pairs[src, dest] += 1
        counts["by_rank"] += len(owners)
        if hosts is not None:
            other = [r for r in owners if hosts[r] != hosts[src]]
            counts["cross_host_by_rank"] += len(other)
            counts["cross_host_by_host"] += len({hosts[d] for d in other})

    sizes = {"bf16": width * 2}
    for g in groups:
        n = width if g == "row" else positive(g, "group")
        sizes[f"int8_{g}"] = width + 4 * ((width+n-1)//n)
    measures = ["remote_slots", "by_rank"]
    if hosts is not None:
        measures.extend(["cross_host_by_rank", "cross_host_by_host"])
    return {
        "scope": "potential_logical_bytes_per_direction_not_measured_link_traffic",
        "hidden": width, "tokens": len(tokens), "all_slots": counts["all_slots"],
        "row_bytes": sizes,
        "rows": {k: counts[k] for k in measures},
        "payload_bytes": {k: {name: size*counts[k] for name, size in sizes.items()}
                          for k in measures},
        "source_to_owner_rows": {f"{a}->{b}": n for (a, b), n in sorted(rank_pairs.items())},
        "assumptions": [
            "Contiguous ownership. Each slot counts once before local reduction.",
            "One partial per token and destination rank or host after reduction.",
            "Traffic within the same rank excluded. Network routes may differ.",
            "Excludes indices, alignment, padding, local redistribution and synchronization.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="synthetic four-rank, two-host route")
    p.add_argument("input", type=Path, nargs="?", help="check_moe case or compact source/token/expert lists")
    p.add_argument("--hidden", type=int, help="model a different hidden width")
    p.add_argument("--groups", default="row,256", help="comma-separated widths and/or row")
    p.add_argument("--rank-hosts", help="comma-separated host IDs ordered by rank")
    args = p.parse_args()
    try:
        groups = ["row" if v.strip() == "row" else int(v) for v in args.groups.split(",")]
        hosts = [h.strip() for h in args.rank_hosts.split(",")] if args.rank_hosts is not None else None
        if args.demo == (args.input is not None):
            p.error("choose --demo or provide a JSON file")
        case = ({"world_size": 4, "experts_per_rank": 2, "hidden": 5120,
                 "rank_hosts": ["A", "A", "B", "B"],
                 "tokens": [{"source": 0, "token": 0, "routes": [0, 2, 4, 6]}]}
                if args.demo else json.loads(args.input.read_text(encoding="utf-8-sig")))
        result = estimate(case, args.hidden, groups, hosts)
        result["synthetic_demo"] = args.demo
        print(json.dumps(result, indent=2))
    except (ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
