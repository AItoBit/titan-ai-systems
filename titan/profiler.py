"""Timing and resource models. Callers must supply hardware limits explicitly."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np


def time_call(fn, repeats=15, warmup=3, sync=lambda: None):
    if repeats < 1 or warmup < 0:
        raise ValueError("invalid repeat count")
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        sync()
        start = perf_counter_ns()
        fn()
        sync()
        samples.append((perf_counter_ns() - start) / 1000)
    return dict(
        median_us=median(samples),
        p95_us=float(np.quantile(samples, 0.95)),
        samples_us=samples,
    )


def tune(candidates, reference, sync=lambda: None, check=np.testing.assert_allclose):
    """Validate every candidate before timing. A mismatch fails the search."""
    results = {}
    for key, fn in candidates.items():
        check(fn(), reference)
        results[key] = time_call(fn, sync=sync)
    return min(results, key=lambda k: results[k]["median_us"]), results


def roofline(flops, traffic, seconds, peak_flops, bandwidth):
    if min(traffic, seconds, peak_flops, bandwidth) <= 0 or flops < 0:
        raise ValueError("invalid workload or device")
    compute = flops / peak_flops
    memory = traffic / bandwidth
    return dict(
        intensity=flops / traffic,
        limit="compute" if compute >= memory else "memory",
        bound_seconds=max(compute, memory),
        efficiency=max(compute, memory) / seconds,
        achieved_flops=flops / seconds,
        achieved_bytes_per_second=traffic / seconds,
    )


def occupancy(
    threads, registers, shared, *, max_threads, max_registers, max_shared, max_blocks
):
    """Upper bound. Ignores allocation granularity and partition constraints."""
    if (
        threads <= 0
        or threads % 32
        or min(registers, shared) < 0
        or min(max_threads, max_registers, max_shared, max_blocks) <= 0
    ):
        raise ValueError("invalid launch")
    blocks = min(max_threads // threads, max_blocks)
    if registers:
        blocks = min(blocks, max_registers // (threads * registers))
    if shared:
        blocks = min(blocks, max_shared // shared)
    return blocks * threads / max_threads


@dataclass(frozen=True)
class Op:
    name: str
    unit: str
    latency: int
    deps: tuple = ()


def schedule(ops, issue_width=1):
    """Cycle model with one pipelined port per unit and critical-path priority."""
    by_name = {op.name: op for op in ops}
    if (
        not ops
        or issue_width < 1
        or len(by_name) != len(ops)
        or any(op.latency < 1 for op in ops)
    ):
        raise ValueError("invalid machine or program")
    remaining = set(by_name)
    height = {}
    while remaining:
        for name in sorted(remaining):
            successors = [op.name for op in ops if name in op.deps]
            if all(s in height for s in successors):
                height[name] = by_name[name].latency + max(
                    (height[s] for s in successors), default=0
                )
                remaining.remove(name)
                break
        else:
            raise ValueError("cyclic graph")
    pending = set(by_name)
    finish = {}
    trace = []
    cycle = 0
    while pending:
        ready = [
            name
            for name in pending
            if all(finish.get(d, float("inf")) <= cycle for d in by_name[name].deps)
        ]
        ports = set()
        for name in sorted(ready, key=lambda s: (-height[s], s)):
            op = by_name[name]
            if op.unit in ports:
                continue
            ports.add(op.unit)
            finish[name] = cycle + op.latency
            pending.remove(name)
            trace.append((cycle, name, finish[name]))
            if len(ports) == issue_width:
                break
        if not ports and not any(t > cycle for t in finish.values()):
            raise ValueError("missing dependency")
        cycle += 1
    return trace, max(finish.values())
