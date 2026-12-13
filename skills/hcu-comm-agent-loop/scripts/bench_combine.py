#!/usr/bin/env python3
"""Optional LightOp EP8 Combine example. This is a synthetic operator test.

python bench_combine.py --tokens 4096 --dry-run
timeout 300s torchrun --standalone --nproc-per-node 8 bench_combine.py --output paired.json

Use a job timeout on hardware: a process-group timeout cannot interrupt a stuck GPU kernel.
The two IPC buffers live for the worker lifetime, so run as a standalone process group.
API: HYGON-AI/lightop 902e1d7, python/lightop/communication/moe_int8_combine.py
and test/ci_tests/test_communication.py. This tool targets these existing specializations
only. Other algorithms, shapes and routing distributions can use independent harnesses.
"""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import socket
import threading

WORLD, WIDTH, EXPERTS = 8, 5120, 2
OFFSETS = (0, 0, 1, 3, 5, 7)
WEIGHTS = (0.25, 0.25, 0.125, 0.125, 0.125, 0.125)
TOPK = len(OFFSETS)
LAYOUTS = ("group256", "row5120")


def expert_id(origin, token, slot):
    return ((origin + token + OFFSETS[slot]) % WORLD) * EXPERTS + (slot == 1)


def plan(tokens):
    # The destination is a permutation of origins per (token, slot), periodic in WORLD.
    for token in range(min(tokens, WORLD)):
        for slot in range(TOPK):
            owners = {expert_id(o, token, slot) // EXPERTS for o in range(WORLD)}
            if owners != set(range(WORLD)):
                raise ValueError("ambiguous inverse mapping")
        for origin in range(WORLD):
            ids = [expert_id(origin, token, s) for s in range(TOPK)]
            if len(set(ids)) != TOPK or len({e // EXPERTS for e in ids}) != 5:
                raise ValueError("invalid synthetic routes")
    return dict(workload="synthetic EP8 INT8 Combine + reuse barrier", tokens_per_rank=tokens,
                hidden=WIDTH, topk=TOPK, active_ranks_per_token=5, down_rows_per_rank=tokens * TOPK,
                first_token_ids=[expert_id(0, 0, s) for s in range(TOPK)],
                ipc_payload_capacity_bytes_per_rank=[WORLD * tokens * (WIDTH + 4 * n) for n in (20, 1)])


def fixture(torch, device, rank, tokens):
    # Each expert card needs exactly tokens * TOPK rows, addressed by token * TOPK + slot.
    dtype = torch.bfloat16
    col = torch.arange(WIDTH, dtype=torch.int32, device=device)
    token = torch.arange(tokens, dtype=torch.int32, device=device)
    slots = torch.arange(TOPK, dtype=torch.int32, device=device)
    origins = torch.arange(WORLD, dtype=torch.int32, device=device)
    offset = torch.tensor(OFFSETS, dtype=torch.int32, device=device)
    owners = (origins[:, None, None] + token[None, :, None] + offset) % WORLD
    ids = (owners[rank] * EXPERTS + (slots == 1).int()).contiguous()
    inverse = torch.where(owners == rank, token[:, None] * TOPK + slots, -1).contiguous()
    weights = torch.tensor(WEIGHTS, device=device, dtype=torch.float32).expand_as(inverse).contiguous()
    down = torch.empty((tokens, TOPK, WIDTH), dtype=dtype, device=device)
    shared = torch.full((tokens, WIDTH), 0.25, device=device, dtype=dtype)
    refs = [torch.empty_like(shared) for _ in range(3)]
    gain = torch.tensor([1, 2, 4, 8], dtype=torch.int32, device=device)[(col // 256 % 4).long()]

    # Exact power-of-two scales and distinct group ranges. Reconstruct receive-side
    # expert values from the global route, independently of the local inverse table.
    for start in range(0, tokens, 128):
        part = slice(start, start + 128)
        t = token[part, None]
        sums = [torch.zeros_like(shared[part], dtype=torch.float32) for _ in refs]

        def values(owner, slot):
            x = (13 * t + 17 * slot + 7 * owner + col) % 63 - 31
            return (torch.where(col % 256 == 0, 127, x) * gain).to(dtype)

        for slot in range(TOPK):
            down[part, slot] = values(rank, slot)
        for group in ((0, 1), (2,), (3,), (4,), (5,)):
            partial = sum(values((rank + t + OFFSETS[k]) % WORLD, k).float() * WEIGHTS[k]
                          for k in group).to(dtype).float()
            sums[2] += partial
            for i, width in enumerate((256, WIDTH)):
                x = partial.view(len(t), -1, width)
                scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-20)
                q = torch.floor(x.abs() / scale + 0.5).clamp_max(127) * x.sign()
                sums[i] += (q * scale).view(-1, WIDTH)
        for ref, acc in zip(refs, sums):
            routed = (acc.to(dtype).float() * 0.5).to(dtype)
            ref[part] = (routed.float() + shared[part].float()).to(dtype)
    return (inverse, weights, down.view(-1, WIDTH), ids), shared, refs


def verdict(checks, limit):
    if not all(row["reference_ok"] for row in checks):
        return False
    if limit is None:
        return None
    return all(row["max_quant_error"] <= limit for row in checks)


def run(args, meta):
    import torch
    import torch.distributed as dist

    if any(int(os.environ.get(k, 0)) != WORLD for k in ("LOCAL_WORLD_SIZE", "WORLD_SIZE")):
        raise RuntimeError("this LightOp example needs torchrun with one host and eight workers")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    import lightop
    from lightop.communication import MoeInt8Combine
    timeout = timedelta(seconds=args.timeout)
    dist.init_process_group("nccl", timeout=timeout)
    try:
        ctrl = dist.new_group(backend="gloo", timeout=timeout)

        def collect(value):
            out = [None] * WORLD
            dist.all_gather_object(out, value, group=ctrl)
            return out

        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        config = (arch, socket.gethostname(), str(torch.__version__),
                  getattr(lightop, "__version__", None), vars(args))
        configs = collect((rank, config))
        if arch not in ("gfx936", "gfx938") or configs != list(enumerate([config] * WORLD)):
            raise RuntimeError("check architecture, host, local/global rank order and matching arguments")
        metrics_file = Path(str(args.output) + ".metrics.json")
        ready = rank != 0 or (args.output.parent.is_dir() and
                              not args.output.exists() and not metrics_file.exists())
        if not all(collect(ready)):
            raise RuntimeError("provide a fresh --output under an existing directory")
        inputs, shared, refs = fixture(torch, device, rank, args.tokens)
        result = torch.empty_like(shared)
        implementations = [MoeInt8Combine(dist.group.WORLD, args.tokens, WIDTH, device,
                                          control_group=ctrl, per_token=use_row)
                           for use_row in (False, True)]
        if any(v != [20, 1] for v in collect([op.tiles for op in implementations])):
            raise RuntimeError("installed LightOp did not select the expected scale layouts")

        def invoke(index):
            op = implementations[index]
            op.combine(*inputs, result, local_experts=EXPERTS, topk=TOPK,
                       shared_output=shared, routed_scaling_factor=0.5)
            op.barrier()  # All readers must finish before any rank writes the same IPC slot.

        def check(index):
            finite = bool(torch.isfinite(result).all().item())
            if not finite:
                return dict(reference_ok=False, max_reference_error=None, max_quant_error=None)
            return dict(reference_ok=torch.allclose(result, refs[index], atol=args.atol, rtol=args.rtol),
                        max_reference_error=(result.float() - refs[index].float()).abs().amax().item(),
                        max_quant_error=(result.float() - refs[2].float()).abs().amax().item())

        def qualify():
            checks = []
            for i in (0, 1):
                result.fill_(float("nan"))
                invoke(i)
                checks.append(check(i))
            return collect(checks)

        before = qualify()
        if not all(check["reference_ok"] for pair in before for check in pair):
            raise RuntimeError(f"reference mismatch before timing: {before}")
        for _ in range(args.warmup):
            invoke(0)
            invoke(1)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        series = [[], []]
        for r in range(args.rounds):
            for i in (r % 2, 1 - r % 2):
                torch.cuda.synchronize(device)
                dist.barrier(group=ctrl)
                start.record()
                for _ in range(args.iters):
                    invoke(i)
                end.record()
                end.synchronize()
                elapsed = collect(start.elapsed_time(end) * 1000 / args.iters)
                if not all(math.isfinite(us) and us > 0 for us in elapsed):
                    raise RuntimeError("invalid timing")
                series[i].append(elapsed)
        # This synthetic quantizer and the BF16 epilogue are odd under
        # simultaneous negation. A stale peer payload now changes the answer.
        inputs[2].neg_()
        shared.neg_()
        for ref in refs:
            ref.neg_()
        after = qualify()
        correct = verdict([v for pair in before + after for v in pair], args.max_quant_error)
        if rank == 0:
            paired = dict(arch=arch, route="single", world_size=WORLD, correct=correct,
                          case=f"synthetic EP8 H5120 top6 N{args.tokens} group256 vs row5120 + reuse barrier",
                          baseline_us=series[0], candidate_us=series[1])
            details = dict(**meta, layouts=LAYOUTS, checks_before=before, checks_after=after,
                           reference="synthetic BF16 post-epilogue, no model evaluation",
                           atol=args.atol, rtol=args.rtol, max_quant_error_limit=args.max_quant_error,
                           correct=correct, warmup=args.warmup, calls_per_round=args.iters, arch=arch,
                           torch=torch.__version__, hip=torch.version.hip, api=MoeInt8Combine.__module__)
            with args.output.open("x", encoding="utf-8") as stream:
                print(json.dumps(paired, indent=2, allow_nan=False), file=stream)
            with metrics_file.open("x", encoding="utf-8") as stream:
                print(json.dumps(details, indent=2, allow_nan=False), file=stream)
            print(json.dumps(dict(output=str(args.output), correct=correct, synthetic=True)))
        if correct is False:
            raise RuntimeError("reference or quantization criterion failed")
    finally:
        dist.destroy_process_group()


def abort():
    os.write(2, b"Combine worker timeout, aborting for group teardown.\n")
    os._exit(124)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="validate only the synthetic route plan")
    parser.add_argument("--tokens", type=int, default=128, help="tokens per rank")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--job-timeout", type=int, default=300, help="worker watchdog in seconds")
    parser.add_argument("--timeout", type=int, default=120, help="process group timeout in seconds")
    parser.add_argument("--atol", type=float, default=0., help="same-layout implementation absolute tolerance")
    parser.add_argument("--rtol", type=float, default=0., help="same-layout implementation relative tolerance")
    parser.add_argument("--max-quant-error", type=float,
                        help="maximum absolute deviation of either layout from unquantized reference; "
                             "if omitted, passing implementation checks still yields correct=null")
    parser.add_argument("--output", type=Path, default=Path("paired.json"), help="new paired JSON path")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 65535 or min(args.rounds, args.iters, args.timeout, args.job_timeout) <= 0 or args.warmup < 0:
        parser.error("use 1..65535 tokens, positive timing counts and timeout, and nonnegative warmup")
    for tol in (args.atol, args.rtol, args.max_quant_error):
        if tol is not None and (not math.isfinite(tol) or tol < 0):
            parser.error("tolerances must be finite and nonnegative")
    meta = plan(args.tokens)
    if args.dry_run:
        print(json.dumps(dict(**meta, dry_run=True, hardware_tested=False), indent=2))
    else:
        watchdog = threading.Timer(args.job_timeout, abort)
        watchdog.daemon = True
        watchdog.start()
        run(args, meta)
        watchdog.cancel()


if __name__ == "__main__":
    main()
