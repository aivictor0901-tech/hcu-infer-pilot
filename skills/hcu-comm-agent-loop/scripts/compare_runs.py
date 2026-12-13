#!/usr/bin/env python3
"""Compare paired full-operator latencies for one communication workload."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

ARCHES = ("gfx936", "gfx938")
ROUTES = ("single", "ib", "rdma", "hylink", "mixed", "unknown")
FIELDS = {"arch", "route", "case", "world_size", "baseline_us", "candidate_us", "correct"}
MIN_PAIRS = 7
SEED = 936938
RESAMPLES = 5000


def _unique_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _slowest(rows, field: str, size: int) -> list[float]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{field} must contain at least one round")
    maxima = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != size:
            raise ValueError(f"{field}[{index}] needs exactly {size} ranks in rank order")
        for rank, value in enumerate(row):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field}[{index}][{rank}] needs positive finite microseconds")
        maxima.append(float(max(row)))
    return maxima


def _quantile(ordered: list[float], p: float) -> float:
    """Linearly interpolate at zero-based index (n - 1) * p."""
    pos = (len(ordered) - 1) * p
    lo, hi = ordered[math.floor(pos)], ordered[math.ceil(pos)]
    if lo == hi:
        return lo
    frac = pos - math.floor(pos)
    return lo * (1 - frac) + hi * frac


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"p50": _quantile(ordered, 0.50), "p95": _quantile(ordered, 0.95)}


def _paired_ci(deltas: list[float]) -> list[float]:
    # Resample round pairs as units. Never resample ranks or two arms independently.
    rng = random.Random(SEED)
    medians = sorted(
        _quantile(sorted(rng.choices(deltas, k=len(deltas))), 0.5)
        for _ in range(RESAMPLES)
    )
    return [_quantile(medians, p) for p in (0.025, 0.975)]


def compare(data: dict, min_pairs: int = MIN_PAIRS) -> dict:
    if type(min_pairs) is not int or min_pairs < 2:
        raise ValueError("min_pairs must be an integer of at least 2")
    if not isinstance(data, dict) or data.keys() != FIELDS:
        raise ValueError("expected a JSON object with exactly: " + ", ".join(sorted(FIELDS)))
    if data["arch"] not in ARCHES or not isinstance(data["route"], str) or not data["route"].strip():
        raise ValueError(f"arch must be one of {ARCHES} and route a nonempty label")
    if not isinstance(data["case"], str) or not data["case"].strip():
        raise ValueError("case must identify a single workload")
    size = data["world_size"]
    correct = data["correct"]
    if type(size) is not int or size < 1:
        raise ValueError("world_size must be a positive integer")
    if correct is not None and type(correct) is not bool:
        raise ValueError("correct must be true, false or null")

    base = _slowest(data["baseline_us"], "baseline_us", size)
    cand = _slowest(data["candidate_us"], "candidate_us", size)
    count = len(base)
    if len(cand) != count:
        raise ValueError("baseline_us and candidate_us must have equal paired round counts")
    before, after = _summary(base), _summary(cand)
    deltas = [c - b for b, c in zip(base, cand)]
    ci = _paired_ci(deltas)
    wins = sum(d < 0 for d in deltas)
    losses = sum(d > 0 for d in deltas)
    speedup = before["p50"] / after["p50"]
    change = {p: (after[p] - before[p]) / before[p] * 100 for p in before}
    if not all(math.isfinite(x) for x in (*change.values(), speedup)) or speedup <= 0:
        raise ValueError("latencies out of range for finite comparisons")

    if correct is False:
        status, reason = "reject", "correctness_failed"
    elif count < min_pairs:
        status, reason = "retest", "too_few_pairs"
    elif losses * 2 > count and ci[0] > 0 and after["p50"] > before["p50"]:
        status, reason = "reject", "paired_regression"
    elif correct is None:
        status, reason = "retest", "correctness_unverified"
    elif wins * 2 <= count or ci[1] >= 0 or after["p50"] >= before["p50"]:
        status, reason = "retest", "gain_not_established"
    elif after["p95"] > before["p95"]:
        status, reason = "retest", "p95_regression"
    else:
        status, reason = "keep", "paired_improvement"

    return {
        **{key: data[key] for key in ("arch", "route", "case", "world_size", "correct")},
        "scope": "operator_case_only",
        "advisory_only": True,
        "status": status,
        "reason": reason,
        "rounds": count,
        "wins": wins,
        "losses": losses,
        "ties": count - wins - losses,
        "baseline_us": before,
        "candidate_us": after,
        "p50_change_pct": change["p50"],
        "p95_change_pct": change["p95"],
        "p50_speedup": speedup,
        "paired_median_delta_us": _quantile(sorted(deltas), 0.5),
        "paired_median_ci95_us": ci,
        "method": {
            "quantiles": "linear interpolation at (n-1)*p over per-round rank maxima",
            "delta": "candidate - baseline within each round, negative is faster",
            "change_pct": "100 * (candidate quantile - baseline quantile) / baseline quantile",
            "p50_speedup": "baseline p50 / candidate p50",
            "ci95": "percentile bootstrap of paired median delta, independent round pairs assumed",
            "resamples": RESAMPLES,
            "seed": SEED,
            "min_pairs": min_pairs,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""Required JSON fields:
  arch               {' | '.join(ARCHES)}
  route              nonempty label, e.g. {' | '.join(ROUTES)}
  case               one nonempty workload identifier
  world_size         number of ranks in every row
  baseline_us        rows of positive finite per-rank timings, one row per round
  candidate_us       paired rows in the same round and rank order
  correct            true, false, or null (unverified)

Use matching devices, workload, stream timing boundaries and rank order.
Alternate the order of baseline and candidate after warmup. Exclude profiling.
A keep decision needs correct output, the requested pair count, majority wins,
a negative paired-median 95% upper bound, lower p50 and no higher p95.
This decision covers only the measured operator case. Verify service gains separately.""",
    )
    parser.add_argument("input", type=Path, help="paired UTF-8 JSON file")
    parser.add_argument("--min-pairs", type=int, default=MIN_PAIRS,
                        help="minimum pairs for timing decisions (default: %(default)s, minimum: 2)")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
        print(json.dumps(compare(data, args.min_pairs), allow_nan=False, indent=2))
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
