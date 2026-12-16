"""Small executable architecture models with explicit timing assumptions."""

from collections import Counter, OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Instruction:
    unit: str
    dst: str
    src: tuple = ()
    addresses: tuple = ()


def simulate(warps, latencies, *, ports=1, cache_lines=32, miss_cycles=40):
    """Single SM, in-order warps, round-robin issue and one port per pipeline.

    Registers become readable at the start of their completion cycle. One load
    can coalesce a warp's accesses into several parallel 128-byte lines. An
    in-flight line shares its completion time with later requests.
    """
    if (
        not warps
        or min(ports, cache_lines, miss_cycles) < 1
        or any(n < 1 for n in latencies.values())
    ):
        raise ValueError("invalid machine")
    pc = [0] * len(warps)
    ready = [{} for _ in warps]
    cycle = cursor = 0
    trace = []
    cache = OrderedDict()
    counters = Counter()
    while any(i < len(w) for i, w in zip(pc, warps)):
        used = set()
        start = cursor
        for offset in range(len(warps)):
            wid = (start + offset) % len(warps)
            if pc[wid] == len(warps[wid]):
                continue
            ins = warps[wid][pc[wid]]
            if any(ready[wid].get(reg, 0) > cycle for reg in (*ins.src, ins.dst)):
                counters["dependency_stalls"] += 1
                continue
            if ins.unit in used:
                counters["port_stalls"] += 1
                continue
            end = cycle + latencies[ins.unit]
            if ins.unit == "ld":
                for line in sorted({a // 128 for a in ins.addresses}):
                    if line in cache:
                        end = max(end, cache[line])
                        counters["hits" if cache[line] <= cycle else "merged"] += 1
                        cache.move_to_end(line)
                    else:
                        counters["misses"] += 1
                        cache[line] = cycle + miss_cycles
                        end = max(end, cache[line])
                        if len(cache) > cache_lines:
                            cache.popitem(last=False)
            ready[wid][ins.dst] = end
            trace.append((cycle, wid, pc[wid], end))
            used.add(ins.unit)
            pc[wid] += 1
            cursor = (wid + 1) % len(warps)
            if len(used) == ports:
                break
        if not used:
            counters["idle_cycles"] += 1
        cycle += 1
    return dict(
        cycles=max((row[-1] for row in trace), default=0),
        trace=trace,
        events=dict(counters),
    )


@dataclass(frozen=True)
class Tile:
    opcode: str
    row: int
    col: int


def lower_matmul(m, k, n, side=16, sram_bytes=4096):
    """Instruction stream for a square output-stationary array with three SRAM tiles."""
    if min(m, k, n, side) < 1 or 3 * side * side * 4 > sram_bytes:
        raise ValueError("tile does not fit SRAM or empty problem")
    code = []
    for i in range(0, m, side):
        for j in range(0, n, side):
            code.append(Tile("clear", 0, 0))
            for p in range(0, k, side):
                code.extend(
                    (Tile("load_a", i, p), Tile("load_b", p, j), Tile("mma", 0, 0))
                )
            code.append(Tile("store", i, j))
    return code


def execute_matmul(a, b, side=16, sram_bytes=4096):
    """Execute the generated code with zero-padded edge DMA and FP32 accumulation."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible shapes")
    m, k = a.shape
    n = b.shape[1]
    code = lower_matmul(m, k, n, side, sram_bytes)
    left, right, acc = np.empty((3, side, side), dtype="f")
    result = np.empty((m, n), dtype="f")
    traffic = macs = 0
    for op in code:
        rows = slice(op.row, op.row + side)
        cols = slice(op.col, op.col + side)
        if op.opcode == "clear":
            acc.fill(0)
        elif op.opcode == "mma":
            acc += left @ right
            macs += side**3
        elif op.opcode == "store":
            target = result[rows, cols]
            target[:] = acc[: target.shape[0], : target.shape[1]]
            traffic += target.size * 4
        else:
            src, tile = (a, left) if op.opcode == "load_a" else (b, right)
            block = src[rows, cols]
            tile.fill(0)
            tile[: block.shape[0], : block.shape[1]] = block
            traffic += block.size * 4
    return result, dict(
        bytes=traffic, issued_macs=macs, useful_macs=m * n * k, instructions=len(code)
    )
