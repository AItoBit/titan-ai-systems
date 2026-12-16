import numpy as np
import pytest

from titan.profiler import Op, occupancy, roofline, schedule, tune
from titan.runtime import Arena, Replay


def test_arena_coalesces():
    pytest.importorskip("torch")
    a = Arena(1024)
    blocks = [a.allocate(43) for _ in range(4)]
    assert all(t.data_ptr() % 256 == 0 for _, t in blocks)
    with pytest.raises(MemoryError):
        a.allocate(1)
    for i in [3, 0, 2, 1]:
        a.release(blocks[i][0])
    assert a.free == [(0, 1024)]
    with pytest.raises(KeyError):
        a.release(blocks[0][0])
    with pytest.raises(ValueError):
        Replay(lambda x: x, a.storage)


def test_resource_bounds():
    roof = roofline(1e9, 1e9, 2, 1e11, 1e9)
    assert roof["limit"] == "memory" and roof["efficiency"] == 0.5
    assert (
        occupancy(
            256,
            32,
            8192,
            max_threads=2048,
            max_registers=65536,
            max_shared=32768,
            max_blocks=16,
        )
        == 0.5
    )


def test_scheduler_critical_path():
    ops = [
        Op("a", "ld", 4),
        Op("b", "ld", 1),
        Op("c", "mma", 3, ("a",)),
        Op("d", "add", 2, ("b",)),
    ]
    trace, end = schedule(ops, 2)
    assert trace[0][1] == "a" and end == 7
    with pytest.raises(ValueError):
        schedule([Op("a", "ld", 1, ("a",))])
    with pytest.raises(ValueError):
        schedule([Op("a", "ld", 1, ("b",))])


def test_autotuner_requires_parity():
    with pytest.raises(AssertionError):
        tune({"bad": lambda: np.zeros(1)}, np.ones(1))
    best, _ = tune({"good": lambda: np.ones(1)}, np.ones(1))
    assert best == "good"
