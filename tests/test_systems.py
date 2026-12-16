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


def test_cycle_model():
    from titan.architecture import Instruction, simulate

    w = [
        Instruction("ld", "r1", addresses=tuple(range(0, 128, 4))),
        Instruction("fma", "r2", ("r1", "r1")),
    ]
    result = simulate([w, w], {"ld": 3, "fma": 4}, ports=2, miss_cycles=10)
    assert result["cycles"] == 15
    assert result["events"]["merged"] == result["events"]["misses"] == 1
    assert result["trace"] == [
        (0, 0, 0, 10),
        (1, 1, 0, 10),
        (10, 0, 1, 14),
        (11, 1, 1, 15),
    ]


@pytest.mark.parametrize("shape", [(1, 1, 1), (32, 64, 16), (19, 35, 23)])
def test_array_backend(shape):
    from titan.architecture import execute_matmul

    m, k, n = shape
    g = np.random.default_rng(42)
    a, b = [g.standard_normal(s, dtype="f") for s in ((m, k), (k, n))]
    y, stats = execute_matmul(a, b)
    # Compare against a higher-precision dot. Tiling changes the addition
    # order, so a second FP32 GEMM is a platform-dependent reference.
    a64, b64 = a.astype("d"), b.astype("d")
    expected = a64 @ b64
    # At most 16 terms per tile, followed by one add per partial sum.
    # gamma_d * |A| @ |B| also handles cancellation near zero.
    depth = min(k, 16) + (k + 15) // 16
    u = np.finfo(np.float32).eps.item() / 2
    gamma = depth * u / (1 - depth * u)
    bound = gamma * (np.abs(a64) @ np.abs(b64))
    np.testing.assert_array_less(np.abs(y - expected), bound + np.finfo(float).tiny)
    assert stats["issued_macs"] >= stats["useful_macs"] == m * k * n
    with pytest.raises(ValueError):
        execute_matmul(a, b, sram_bytes=64)


def test_integer_tiles_are_exact():
    from titan.architecture import execute_matmul

    # Products and partial sums fit the exact integer range of FP32.
    rng = np.random.default_rng(35)
    a = rng.integers(-7, 8, size=(31, 65))
    b = rng.integers(-7, 8, size=(65, 33))
    expected = a @ b
    for side in (4, 8, 16):
        actual, _ = execute_matmul(a.astype("f"), b.astype("f"), side=side)
        np.testing.assert_array_equal(actual, expected)
