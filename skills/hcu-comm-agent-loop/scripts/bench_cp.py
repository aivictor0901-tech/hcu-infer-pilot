#!/usr/bin/env python3
"""Compare equal-shard BF16 AllGather paths on one or two HCU hosts.

Run with torchrun, one rank per visible device. API reference: HYGON-AI/lightop
902e1d7, python/lightop/communication/{ipc_peer_buffer,multinode_all_gather}.py.
Device work is never launched by --dry-run.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import threading


def source_row(index, world, rows, interleave):
    """Return (logical rank, local row) for one final output row."""
    if interleave:
        row, rank = divmod(index, world)
        return rank, row
    return divmod(index, rows)


def geometry(a, world):
    local, extra = divmod(world, a.nodes)
    if extra or local not in ((2, 4, 8) if a.nodes == 1 else (4, 8)):
        raise ValueError("expected 2/4/8 ranks on one host or 4/8 ranks per host on two hosts")
    if min(a.rows, a.cols, a.rounds, a.iters, a.timeout) < 1 or a.warmup < 0:
        raise ValueError("positive dimensions, rounds, iters, timeout and nonnegative warmup required")
    if a.world_size is not None and a.world_size != world:
        raise ValueError("--world-size differs from torchrun WORLD_SIZE")
    if a.nodes == 1 and a.route not in (None, "single"):
        raise ValueError("single-host operation must use route single")
    if a.nodes == 2 and a.route == "single":
        raise ValueError("two hosts require a cross-host route or unknown")
    interleave = a.layout == "interleave"
    payload = a.rows * a.cols * 2
    align = 4 if a.nodes == 1 else 16
    if payload % align or (interleave and (2 * a.cols) % align):
        raise ValueError(f"this LightOp API needs {align}-byte shards and aligned interleaved rows")
    if a.nodes == 2 and payload * world >= 2**31:
        raise ValueError("multinode LightOp output exceeds int32 byte indexing")
    # The pinned IPC pull kernel uses grid.y for tiles. Grow the tile past
    # the default launch geometry while retaining a vector-aligned body.
    tile = max(2048, ((payload + 16 * 65535 - 1) // (16 * 65535)) * 4)
    if a.nodes == 1 and tile > 2**31 - 1:
        raise ValueError("payload exceeds this implementation's tile addressing")
    indices = sorted({0, 1, world - 1, world, a.rows - 1, a.rows, world * a.rows - 1})
    return dict(world_size=world, local_size=local, input_bytes_per_rank=payload,
                block_words=tile if a.nodes == 1 else None,
                output_bytes_per_rank=world * payload, layout=a.layout,
                route=a.route or ("single" if a.nodes == 1 else "unknown"),
                output_to_rank_row={str(i): source_row(i, world, a.rows, interleave)
                                    for i in indices if i < world * a.rows})


def verify_group(members, local_size):
    """Avoid crossing machines with host-local IPC or disagreeing on collectives."""
    if any(m["case"] != members[0]["case"] for m in members):
        raise ValueError("rank arguments, architecture or library versions disagree")
    if any(m["local_rank"] != i % local_size or m["local_world"] != local_size
           for i, m in enumerate(members)):
        raise ValueError("torchrun must assign contiguous ranks and matching local world sizes")
    for field in ("host", "boot"):
        values = [m[field] for m in members]
        if field == "boot" and None in values:
            continue
        first = values[::local_size]
        if len(set(first)) != len(first) or any(
            value != first[i // local_size] for i, value in enumerate(values)
        ):
            raise ValueError(f"{field} IDs conflict with --nodes or contiguous host blocks")


def measure(a, g, torch, dist, control, device, arch):
    from lightop.communication import IpcPeerBuffer

    rank, world = dist.get_rank(), g["world_size"]
    interleave = a.layout == "interleave"
    shard = torch.empty((a.rows, a.cols), device=device, dtype=torch.bfloat16)
    reference = shard.new_empty((world * a.rows, a.cols))
    flat = torch.empty_like(reference) if interleave else reference
    actual = torch.empty_like(reference)
    size = g["input_bytes_per_rank"]

    def exchange(value):
        values = [None] * world
        dist.all_gather_object(values, value, group=control)
        return values

    def baseline():
        dist.all_gather_into_tensor(flat, shard)
        if interleave:
            reference.view(a.rows, world, a.cols).copy_(
                flat.view(world, a.rows, a.cols).transpose(0, 1))

    if a.nodes == 1:
        peer = IpcPeerBuffer(dist.group.WORLD, size, device, control,
                             peer_sync=True, double_buffer=True)
        inp, out = (t.flatten().view(torch.int32) for t in (shard, actual))

        def candidate():
            peer.all_gather(out, inp, block=g["block_words"],
                            row_words=a.cols // 2 if interleave else 0)
    else:
        from lightop.communication import MultinodeAllGather

        if not all(exchange(MultinodeAllGather.is_available())):
            raise RuntimeError("all workers need a LightOp build with RCCL")
        peer = MultinodeAllGather(control, device, size)

        def candidate():
            peer.all_gather(actual, shard, interleave=interleave)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rng = torch.Generator(device=device).manual_seed(7459 + rank)

    def refresh():
        shard.copy_(torch.randint(-127, 128, shard.shape, generator=rng,
                                  device=device, dtype=torch.int32))
        # A missing write must not accidentally compare equal on a reused buffer.
        actual.fill_(float("nan"))
        reference.fill_(float("inf"))

    def timed(fn):
        torch.cuda.synchronize()
        dist.barrier(group=control)
        start.record()
        for _ in range(a.iters):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000.0 / a.iters

    def check():
        same = torch.equal(actual.view(torch.int16), reference.view(torch.int16))
        failed = [i for i, ok in enumerate(exchange(same)) if not ok]
        if failed:
            raise RuntimeError(f"bitwise mismatch on ranks {failed}, discard timings")

    # Vary inputs across wraps before timing. Keep the correctness comparison
    # on device until all writes have been submitted.
    ok = torch.ones((), dtype=torch.bool, device=device)
    for _ in range(5):
        refresh()
        baseline()
        candidate()
        ok.logical_and_(actual.view(torch.int16).eq(reference.view(torch.int16)).all())
    if not all(exchange(ok.item())):
        raise RuntimeError("double-buffer reuse check failed, discard timings")
    for _ in range(a.warmup):
        baseline()
        candidate()

    result = dict(arch=arch, route=g["route"], world_size=world,
                  case=f"BF16 {a.rows}x{a.cols} {a.layout} {a.nodes} host(s), {a.iters} calls",
                  baseline_us=[], candidate_us=[], correct=True)
    pair = [("baseline_us", baseline), ("candidate_us", candidate)]
    for step in range(a.rounds):
        refresh()
        times = {key: timed(fn) for key, fn in (pair if step % 2 == 0 else reversed(pair))}
        check()
        by_rank = exchange(times)
        for key, _ in pair:
            result[key].append([r[key] for r in by_rank])
    torch.cuda.synchronize()
    dist.barrier(group=control)
    if a.nodes == 2:
        peer.close()
    return result


def execute(a, g):
    import torch
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")).split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        raise ValueError("expected an HCU gfx936 or gfx938 worker")
    timeout = timedelta(seconds=a.timeout)
    dist.init_process_group("nccl", timeout=timeout, device_id=device)
    control = dist.new_group(backend="gloo", timeout=timeout)
    import lightop

    boot = Path("/proc/sys/kernel/random/boot_id")
    member = dict(host=socket.gethostname(), local_rank=local,
                  boot=boot.read_text().strip() if boot.is_file() else None,
                  local_world=int(os.environ["LOCAL_WORLD_SIZE"]),
                  case=(arch, str(torch.__version__), getattr(lightop, "__version__", None),
                        a.nodes, a.rows, a.cols, a.layout, g["route"], a.rounds, a.iters, a.warmup))
    members = [None] * dist.get_world_size()
    dist.all_gather_object(members, member, group=control)
    verify_group(members, g["local_size"])
    ready = [None] * dist.get_world_size()
    new = dist.get_rank() != 0 or a.output is None or (
        a.output.parent.is_dir() and not a.output.exists())
    dist.all_gather_object(ready, new, group=control)
    if not all(ready):
        raise RuntimeError("provide a fresh --output under an existing directory")
    result = measure(a, g, torch, dist, control, device, arch)
    if dist.get_rank() == 0:
        encoded = json.dumps(result, indent=2, allow_nan=False)
        if a.output:
            with a.output.open("x", encoding="utf-8") as f:
                f.write(encoded + "\n")
        else:
            print(encoded)
    dist.barrier(group=control)
    dist.destroy_process_group()


def abort():
    os.write(2, b"CP benchmark timeout. Aborting this worker for torchrun group teardown.\n")
    os._exit(124)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="check geometry only, no performance data")
    p.add_argument("--world-size", type=int, help="dry-run default 8, live checks torchrun WORLD_SIZE")
    p.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    p.add_argument("--route", choices=("single", "ib", "rdma", "hylink", "mixed", "unknown"),
                   help="annotate observed data path only, does not select the transport")
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--cols", type=int, default=512)
    p.add_argument("--layout", choices=("rank_major", "interleave"), default="interleave")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--timeout", type=int, default=300, help="whole-worker timeout in seconds")
    p.add_argument("--output", type=Path, help="new file for compare_runs.py; default stdout")
    a = p.parse_args()
    if not a.dry_run and not all(k in os.environ for k in
                                 ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE")):
        p.error("use torchrun or pass --dry-run")
    try:
        world = (8 if a.world_size is None else a.world_size) if a.dry_run else int(os.environ["WORLD_SIZE"])
        g = geometry(a, world)
    except ValueError as exc:
        p.error(str(exc))
    if a.dry_run:
        print(json.dumps({"dry_run": True, **g}, indent=2))
        return
    # Process-group timeouts do not cover a spinning custom HIP kernel.
    watchdog = threading.Timer(a.timeout, abort)
    watchdog.daemon = True
    watchdog.start()
    execute(a, g)
    watchdog.cancel()


if __name__ == "__main__":
    main()
