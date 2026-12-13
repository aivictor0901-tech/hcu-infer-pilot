#!/usr/bin/env python3
"""Offline MoE numeric reference for small dumps. Does not invoke kernels or simulate transport.

Dispatch uses generic symmetric INT8, nearest-even, max(abs(x))/127 floored at 1e-20.
Verify the actual upstream quantizer separately. Expert down rows are inputs, not
inferred from Dispatch. Combine follows HYGON-AI/lightop@902e1d7, in
csrc/kernels/communication/moe_int8_combine.cu: weighted rank-local FP32 partials
in slot order, BF16 round-to-nearest-even, absmax INT8 with ties away from zero,
then rank-order FP32 reduction and optional BF16 epilogue. CPU float64 product
plus add rounded to FP32 approximates device fmaf. Division models the reference
rounding rule, not the device reciprocal fast path. This is not bitwise HCU proof.
Small/irregular groups are design experiments. The pinned implementation uses EP8,
256-wide groups with no tail, or an explicit per-token mode for width 5120.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected finite numeric value")
    return float(x)


def f32(x):
    return number(struct.unpack("<f", struct.pack("<f", number(x)))[0])


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", number(x)))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return number(struct.unpack("<f", struct.pack("<I", rounded))[0])


def index(x, stop=None):
    if type(x) is not int or x < 0 or (stop is not None and x >= stop):
        raise ValueError(f"invalid index or count: {x!r}")
    return x


def fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise ValueError(f"expected {required} and optional {optional}")


def vector(values, width, cast):
    if not isinstance(values, list) or not values or (width is not None and len(values) != width):
        raise ValueError("missing row or inconsistent hidden width")
    return [cast(x) for x in values]


def encode(values, group, *, dispatch=False):
    codes, scales = [], []
    for start in range(0, len(values), group):
        tile = values[start:start + group]
        scale = f32(max(max(map(abs, tile)) / 127, 1e-20))
        scales.append(scale)
        for x in tile:
            ratio = f32(abs(x) / scale)
            level = round(ratio) if dispatch else math.floor(f32(ratio + 0.5))
            codes.append((-1 if x < 0 else 1) * min(127, level))
    return codes, scales


def add_product(row, values, weight):
    for i, x in enumerate(values):
        row[i] = f32(row[i] + x * weight)


def finish(row, shared, factor):
    if shared is None:
        return list(map(bf16, row))
    return [bf16(bf16(f32(bf16(x) * factor)) + y) for x, y in zip(row, shared)]


def row_id(item, world):
    return index(item["source"], world), index(item["token"])


def reference(case, group_size=256):
    fields(case, ("world_size", "experts_per_rank", "tokens"), ("routed_scale",))
    world, experts = index(case["world_size"]), index(case["experts_per_rank"])
    if not world or not experts or not isinstance(case["tokens"], list) or not case["tokens"]:
        raise ValueError("need positive world_size, experts_per_rank and at least one token")
    if group_size != "row" and not index(group_size):
        raise ValueError("group size must be positive")
    factor = f32(case.get("routed_scale", 1))
    result = dict(dispatch=[], partials=[], outputs=[])
    width, seen = None, set()
    max_error = 0.0
    for t in case["tokens"]:
        fields(t, ("source", "token", "activation", "routes"), ("shared",))
        key = row_id(t, world)
        if key in seen or not isinstance(t["routes"], list):
            raise ValueError("ambiguous token identifier or invalid routes list")
        seen.add(key)
        ident = dict(source=key[0], token=key[1])
        x = vector(t["activation"], width, f32)
        width = len(x)
        group = width if group_size == "row" else group_size
        q, scales = encode(x, width, dispatch=True)
        result["dispatch"].append(dict(**ident, q=q, scale=scales[0]))
        accum = {}
        for route in t["routes"]:
            fields(route, ("expert", "weight", "down"))
            rank = index(route["expert"], world * experts) // experts
            down = vector(route["down"], width, bf16)
            # Retain each route slot, even when its expert or rank repeats.
            if rank not in accum:
                accum[rank] = [0.0] * width
            add_product(accum[rank], down, f32(route["weight"]))
        reduced, unquantized = [0.0] * width, [0.0] * width
        for rank, local in sorted(accum.items()):
            partial = list(map(bf16, local))
            q, scales = encode(partial, group)
            result["partials"].append(dict(**ident, rank=rank, q=q, scales=scales))
            for i, code in enumerate(q):
                reduced[i] = f32(reduced[i] + code * scales[i // group])
            add_product(unquantized, partial, 1.0)
        shared = vector(t["shared"], width, bf16) if "shared" in t else None
        if shared is None and factor != 1:
            raise ValueError("routed_scale requires shared for the pinned fused epilogue")
        values = finish(reduced, shared, factor)
        raw = finish(unquantized, shared, factor)
        max_error = max(max_error, max(abs(a - b) for a, b in zip(values, raw)))
        result["outputs"].append(dict(**ident, values=values))
    return {"reference": result, "group_size": group_size,
            "combine_max_abs_vs_bf16_partials": max_error,
            "scope": "cpu_numeric_only_no_device_transport_or_gemm",
            "status": "reference", "checked": []}


def compare(report, candidate, atol=None, rtol=None):
    fields(candidate, (), ("dispatch", "outputs"))
    if not candidate:
        raise ValueError("candidate needs dispatch or outputs")
    judge = atol is not None or rtol is not None
    atol = 0.0 if atol is None else number(atol)
    rtol = 0.0 if rtol is None else number(rtol)
    if min(atol, rtol) < 0:
        raise ValueError("negative tolerance")
    passed = True
    errors = {}
    for stage, rows in candidate.items():
        ref = {row_id(t, None): t for t in report["reference"][stage]}
        if not isinstance(rows, list) or len(rows) != len(ref):
            raise ValueError("candidate token count mismatch")
        mismatched_codes, peak = 0, 0.0
        for item in rows:
            keys = ("q", "scale") if stage == "dispatch" else ("values",)
            fields(item, ("source", "token") + keys)
            expected = ref.pop(row_id(item, None), None)
            if expected is None:
                raise ValueError("duplicate or unknown candidate source/token")
            if stage == "dispatch":
                q = vector(item["q"], len(expected["q"]), lambda x: x)
                if any(type(v) is not int or abs(v) > 127 for v in q):
                    raise ValueError("expected symmetric INT8 codes")
                mismatched_codes += sum(a != b for a, b in zip(q, expected["q"]))
                actual, target = [number(item["scale"])], [expected["scale"]]
                if actual[0] <= 0:
                    raise ValueError("expected positive dispatch scale")
            else:
                target = expected["values"]
                actual = vector(item["values"], len(target), number)
            for x, y in zip(actual, target):
                err = number(abs(x-y))
                peak = max(peak, err)
                if err > number(atol + rtol * abs(y)):
                    passed = False
        if stage == "dispatch":
            passed &= not mismatched_codes
            errors[stage] = dict(code_mismatches=mismatched_codes, max_abs_scale=peak)
        else:
            errors[stage] = dict(max_abs=peak)
    return {**report, "status": ("pass" if passed else "fail") if judge else "report",
            "checked": sorted(errors), "errors": errors,
            "tolerances": {"atol": atol, "rtol": rtol} if judge else None}


def example():
    return {"world_size": 3, "experts_per_rank": 2, "tokens": [
        {"source": 0, "token": 0, "activation": [0, 0.5, -1, 2, 0],
         "routes": [{"expert": 0, "weight": 0.5, "down": [254, 1, -1, 0, 0]},
                    {"expert": 0, "weight": 0.25, "down": [0, 2, -2, 1, 0]},
                    {"expert": 3, "weight": 0.25, "down": [0, 0, 0, 0, 4]}]},
        {"source": 2, "token": 0, "activation": [0] * 5, "routes": []}]}


def unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key")
    return record


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Tokens use source rank, token number and contiguous expert IDs. Omit padding slots. "
               "Candidate JSON may contain outputs or dispatch or both, matching reference fields. "
               "Dispatch codes must match exactly. Floating errors use atol + rtol*abs(reference). "
               "Without explicit tolerance, comparison is informational. Exit 1 mismatch, 2 bad input.")
    parser.add_argument("case", type=Path, nargs="?")
    parser.add_argument("--demo", action="store_true", help="run the tiny synthetic case")
    parser.add_argument("--example", action="store_true", help="emit a case, not results")
    parser.add_argument("--group-size", default="256", help="row or positive integer for Combine")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    args = parser.parse_args()
    if args.example and not args.demo and all(v is None for v in (args.case, args.candidate, args.atol, args.rtol)):
        print(json.dumps(example(), indent=2))
        return 0
    if args.demo == (args.case is not None) or args.example:
        parser.error("choose a case, --demo, or --example alone")
    if not args.candidate and (args.atol is not None or args.rtol is not None):
        parser.error("tolerances require --candidate")
    try:
        group = "row" if args.group_size == "row" else int(args.group_size)
        report = reference(example() if args.demo else load(args.case), group)
        report["synthetic_demo"] = args.demo
        if args.candidate:
            report = compare(report, load(args.candidate), args.atol, args.rtol)
        print(json.dumps(report, allow_nan=False, indent=2))
        return int(report["status"] == "fail")
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
