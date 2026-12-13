#!/usr/bin/env python3
"""Summarize LightOp kernel durations by TP rank. Times are microseconds, not wall time."""
import argparse
import gzip
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

# A copy/barrier can serve several operations. Never charge it to a specific CP/EP call.
CURRENT = {
    'ipc_copy_kernel', 'ipc_barrier_kernel', 'ipc_all_gather_pull_kernel',
    'vocab_embedding_scatter_kernel', 'multinode_all_gather_pull_kernel',
    'moe_int8_combine_send_groupwise_kernel', 'moe_int8_combine_send_per_token_kernel',
    'moe_int8_combine_receive_kernel',
}
LEGACY = {
    'copy_words': 'ipc_copy_kernel',
    'prefill_peer_epoch_kernel': 'ipc_barrier_kernel',
    'pull_words': 'ipc_all_gather_pull_kernel',
    'scatter_vocab_words': 'vocab_embedding_scatter_kernel',
    'send_int8_partials': 'moe_int8_combine_send_groupwise_kernel',
    'send_int8_partials_row': 'moe_int8_combine_send_per_token_kernel',
    'receive_int8_partials': 'moe_int8_combine_receive_kernel',
    'receive_int8_partials_row': 'moe_int8_combine_receive_kernel',
}
NAME = re.compile(r'^(?:void\s+)?(?:lightop::(communication|row_combine)::'
                  r'(?:\(anonymous namespace\)::)?)?(\w+)(?=\s*[<(]|$)')
TP = re.compile(r'(?<![a-zA-Z0-9])(?:tp|rank)[ _:=\-]?(\d+)(?!\d|[-_]\d)', re.I)


def identify(name):
    match = NAME.match(name.strip())
    if not match:
        return None
    namespace, stem = match.groups()
    if stem in CURRENT and namespace in (None, 'communication'):
        return stem
    # Legacy names are generic. Only accept the namespaces seen in the historical traces.
    if stem in LEGACY and namespace == ('row_combine' if stem.endswith('_row') else 'communication'):
        return stem
    return None


def events(stream):
    """Decode one object at a time, including when the JSON is on a single line."""
    data, pos = '', 0
    decoder = json.JSONDecoder()
    separator = re.compile(r'[\s,]*')
    while True:
        more = stream.read(256 * 1024)
        if not more:
            raise ValueError('Missing traceEvents')
        data += more
        start = re.search(r'^\s*\[|"traceEvents"\s*:\s*\[', data)
        if start:
            pos = start.end()
            break
        if len(data) > 8 * 1024 * 1024:
            raise ValueError('No traceEvents array in first 8 MiB')
    while True:
        pos = separator.match(data, pos).end()
        if pos < len(data) and data[pos] == ']':
            return
        try:
            event, pos = decoder.raw_decode(data, pos)
        except json.JSONDecodeError:
            more = stream.read(256 * 1024)
            if not more or len(data) - pos > 16 * 1024 * 1024:
                raise ValueError('Truncated, malformed or oversized trace event')
            data, pos = data[pos:] + more, 0
            continue
        if isinstance(event, dict):
            yield event


def scan(raw, name, groups):
    path = PurePosixPath(name)
    group = groups[str(path.parent)]
    file_rank = TP.search(path.name)
    raw = gzip.GzipFile(fileobj=raw) if name.endswith('.gz') else raw
    with io.TextIOWrapper(raw, encoding='utf-8-sig') as stream:
        for e in events(stream):
            if e.get('ph') != 'X' or e.get('cat') not in ('kernel', 'gpu_kernel'):
                continue
            label = TP.search(str(e.get('pid', '')))
            if file_rank and label and int(file_rank[1]) != int(label[1]):
                raise ValueError('Conflicting PID and filename ranks in ' + name)
            rank = int((file_rank or label)[1]) if file_rank or label else -1
            bucket = group[rank]
            bucket['gpu_events'] += 1
            symbol = identify(e.get('name', ''))
            if not symbol:
                continue
            dur = float(e['dur'])
            if not math.isfinite(dur) or dur < 0:
                raise ValueError('Invalid kernel duration in ' + name)
            key = LEGACY.get(symbol, symbol)
            values = bucket['symbols'].setdefault(key, {'count': 0, 'sum_us': 0., 'max_us': 0., 'stems': Counter()})
            values['count'] += 1
            values['sum_us'] += dur
            values['max_us'] = max(values['max_us'], dur)
            values['stems'][symbol] += 1
        # Consume trailing metadata to check gzip/zip CRCs without loading it all.
        while stream.read(256 * 1024):
            pass


def report(ranks, expected, required):
    present = set(ranks) - {-1}
    seen = {s for b in ranks.values() for s in b['symbols']}
    by_symbol = {}
    for key in sorted(seen | required):
        hits = {r: ranks[r]['symbols'][key] for r in sorted(present) if key in ranks[r]['symbols']}
        peak = max((hit['max_us'] for hit in hits.values()), default=None)
        tied = [r for r, hit in hits.items() if hit['max_us'] == peak]
        by_symbol[key] = dict(missing_ranks=sorted(expected - set(hits)),
                              count=sum(v['count'] for v in hits.values()),
                              slowest_rank=tied[0] if len(tied) == 1 else None,
                              slowest_ranks=tied, max_us=peak)
    for bucket in ranks.values():
        for value in bucket['symbols'].values():
            value['sum_us'] = round(value['sum_us'], 6)
    complete = set(ranks) == expected and all(not by_symbol[s]['missing_ranks'] for s in required)
    return dict(coverage_ok=complete, observed_ranks=sorted(present),
                missing_ranks=sorted(expected - present), unexpected_ranks=sorted(present - expected),
                unassigned_gpu_events=ranks.get(-1, {}).get('gpu_events', 0),
                by_symbol=by_symbol, by_rank={str(r): ranks[r] for r in sorted(ranks)})


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog='Use one capture per ZIP folder. '
        'Ranks come from TP-0/rank0 filenames or TP00 PID labels. Unknown ranks are -1. '
        'No step alignment, critical-path inference or throughput estimates.')
    p.add_argument('trace', type=Path, help='Chrome .json, .json.gz or ZIP containing *.trace.json[.gz]')
    p.add_argument('--expected-ranks', type=int, default=8, help='TP ranks numbered 0..N-1')
    p.add_argument('--require-symbol', choices=sorted(CURRENT), action='append', default=[],
                   help='Require this normalized kernel on every rank. Repeatable.')
    p.add_argument('--strict', action='store_true', help='Exit 2 on incomplete rank/required-symbol coverage')
    args = p.parse_args()
    if args.expected_ranks < 1:
        p.error('Expected rank count must be positive')
    groups = defaultdict(lambda: defaultdict(lambda: {'gpu_events': 0, 'symbols': {}}))
    if zipfile.is_zipfile(args.trace):
        with zipfile.ZipFile(args.trace) as archive:
            for info in archive.infolist():
                if info.filename.endswith(('.trace.json.gz', '.trace.json')):
                    with archive.open(info) as raw:
                        scan(raw, info.filename, groups)
    else:
        with args.trace.open('rb') as raw:
            scan(raw, args.trace.name, groups)
    if not groups:
        p.error('No *.trace.json[.gz] files found')
    summaries = {g: report(ranks, set(range(args.expected_ranks)), set(args.require_symbol))
                 for g, ranks in groups.items()}
    output = dict(unit='us', expected_ranks=args.expected_ranks, required_symbols=args.require_symbol,
                  scope='GPU kernel events only. Shared copies/barriers unassigned to operations. '
                        'Durations can overlap. No critical path. Maxima only cover observed, '
                        'assigned ranks. slowest_rank is null on a tie or no matches.',
                  groups=summaries)
    json.dump(output, sys.stdout, indent=2)
    print()
    return 2 if args.strict and not all(g['coverage_ok'] for g in summaries.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
