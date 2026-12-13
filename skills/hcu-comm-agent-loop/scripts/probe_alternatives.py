"""Two CPU thought experiments. No kernels, links, throughput claims or model evaluation."""
import argparse
import json
import math
import struct


def gather_probe(lengths, wanted, layout, consumer, row_bytes):
    """Can this consumer see the same rows without materializing all shards?"""
    if (not lengths or min(lengths) < 0 or not 0 <= consumer < len(lengths)
            or min(row_bytes, sum(lengths)) <= 0 or layout not in ("rank_major", "interleave")):
        raise ValueError("invalid shard lengths, consumer, row bytes or layout")
    if any(i < 0 or i >= sum(lengths) for i in wanted):
        raise ValueError("row out of range")
    # Build a labelled oracle by sorting rank-local IDs. Encode valid rows only.
    dense = [(r, i) for r, n in enumerate(lengths) for i in range(n)]
    if layout == "interleave":
        dense.sort(key=lambda cell: (cell[1], cell[0]))

    def locate(index):
        if layout == "rank_major":
            for rank, n in enumerate(lengths):
                if index < n:
                    return rank, index
                index -= n
        else:
            # Find the row whose exclusive prefix first exceeds the requested position.
            lo, hi = 0, max(lengths)
            while lo < hi:
                mid = (lo + hi) // 2
                if sum(min(n, mid + 1) for n in lengths) > index:
                    hi = mid
                else:
                    lo = mid + 1
            offset = index - sum(min(n, lo) for n in lengths)
            return [r for r, n in enumerate(lengths) if n > lo][offset], lo
        raise ValueError("unknown index")

    # Only unique requested IDs need fetching. Restore duplicates and order locally.
    cache = {i: locate(i) for i in set(wanted)}
    actual = [cache[i] for i in wanted]
    if actual != [dense[i] for i in wanted]:
        raise ValueError("position mismatch")
    return dict(scope="cpu_row_ids_one_consumer_only", mapping_equal=True,
                result=actual, remote_dense_bytes=(len(dense)-lengths[consumer])*row_bytes,
                unique_requested_remote_bytes=sum(r != consumer for r, _ in cache.values())*row_bytes,
                excludes="row-index traffic, other consumers, physical links, attention and timing")


def codec_probe(values):
    """Compare one FP32 scale per row, signed symmetric ranges, ties to even."""
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("provide at least one finite value")
    reports = {}
    for bits in (4, 8):
        upper = (1 << (bits - 1)) - 1
        scale = max(max(map(abs, values)) / upper, 1e-20)
        scale = struct.unpack("<f", struct.pack("<f", scale))[0]
        codes = [max(-upper, min(upper, round(x / scale))) for x in values]
        mask, sign = (1 << bits)-1, 1 << (bits-1)
        payload = bytearray((bits*len(values) + 7)//8)
        for pos, code in enumerate(codes):
            payload[pos*bits//8] |= (code & mask) << (pos*bits % 8)
        restored = []
        for pos in range(len(values)):
            u = (payload[pos*bits//8] >> (pos*bits % 8)) & mask
            restored.append(u - (1 << bits) if u & sign else u)
        if restored != codes:
            raise ValueError("packing mismatch")
        errors = [abs(x - q * scale) for x, q in zip(values, restored)]
        reports[f"int{bits}"] = dict(payload_hex=payload.hex(), scale=scale,
                                      bytes_including_scale=len(payload)+4,
                                      max_abs_error=max(errors), codes_equal=True)
    return dict(scope="cpu_single_row_example_only", codecs=reports,
                excludes="alignment, communication, routed accumulation, GEMM and model quality")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    cp = sub.add_parser("sparse")
    cp.add_argument("--lengths", type=int, nargs="+", default=[3, 1, 0, 2])
    cp.add_argument("--wanted", type=int, nargs="*", default=[5, 1, 1, 0])
    cp.add_argument("--consumer", type=int, default=0)
    cp.add_argument("--layout", choices=("rank_major", "interleave"), default="interleave")
    cp.add_argument("--row-bytes", type=int, default=1024)
    moe = sub.add_parser("codec")
    moe.add_argument("--values", type=float, nargs="+", default=[-2., -0.25, 0., 0.125, 1.])
    a = p.parse_args()
    try:
        answer = (gather_probe(a.lengths, a.wanted, a.layout, a.consumer, a.row_bytes)
                  if a.task == "sparse" else codec_probe(a.values))
        print(json.dumps(answer, allow_nan=False, indent=2))
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
