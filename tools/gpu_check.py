"""Real GPU checks and timing. Requires a CUDA PyTorch build, Triton and CuPy."""

import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from build_cuda import build

from titan.compiler import parse
from titan.profiler import time_call, tune
from titan.runtime import Arena, Replay


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("an NVIDIA GPU is required")
    torch.manual_seed(7)
    sm = int("".join(map(str, torch.cuda.get_device_capability())))
    artifact = build(sm)
    module = cp.RawModule(path=str(artifact.with_suffix(".cubin").resolve()))

    def launch(name, grid, threads, *args):
        cp.cuda.runtime.deviceSynchronize()
        module.get_function(name)(grid, (threads,), args)
        cp.cuda.runtime.deviceSynchronize()

    cp.random.seed(123)
    a = cp.random.standard_normal((64, 48)).astype(cp.float16)
    b = cp.random.standard_normal((48, 80)).astype(cp.float16)
    c = cp.empty((64, 80), dtype=cp.float32)
    launch("wmma_gemm", (5, 4), 32, a, b, c, np.int32(80), np.int32(48))
    cp.testing.assert_allclose(c, a.astype("f") @ b.astype("f"), atol=2e-4, rtol=1e-3)
    x = cp.random.standard_normal((23, 517), dtype=cp.float32)
    gamma = cp.random.standard_normal(517, dtype=cp.float32)
    y = cp.empty_like(x)
    launch("rmsnorm", (23,), 256, x, gamma, y, np.int32(517), np.float32(1e-5))
    cp.testing.assert_allclose(
        y, x * gamma / cp.sqrt((x * x).mean(1, keepdims=True) + 1e-5), atol=2e-5
    )
    q, k, v = [
        cp.random.standard_normal((n, 32), dtype=cp.float32) for n in (3, 24, 24)
    ]
    table = cp.asarray([2, 0, 1], dtype=cp.int32)
    out = cp.empty_like(q)
    order = (table[:, None] * 8 + cp.arange(8)).ravel()[:17]
    launch("paged_decode32", (3,), 32, q, k, v, table, out, np.int32(17), np.int32(8))
    scores = q @ k[order].T / np.sqrt(32.0)
    p = cp.exp(scores - scores.max(axis=1, keepdims=True))
    cp.testing.assert_allclose(
        out, (p / p.sum(axis=1, keepdims=True)) @ v[order], atol=3e-5
    )

    n = 1048579
    arena = Arena(5 * 1024 * 1024, device="cuda")
    handle, raw = arena.allocate(n * 4)
    dst = raw.view(torch.float32)
    arrays = [torch.randn(n, device="cuda") for _ in range(3)]
    prog = parse(Path("examples/residual.mt").read_text())
    kernel = prog.kernel()

    def fused(x, block):
        kernel[((n + block - 1) // block,)](
            x, arrays[1], arrays[2], dst, n, BLOCK=block
        )
        return dst

    def eager():
        return torch.relu(arrays[0] + arrays[2]) + arrays[1]

    best, times = tune(
        {t: lambda block=t: fused(arrays[0], block) for t in [64, 128, 256, 512]},
        eager(),
        torch.cuda.synchronize,
        torch.testing.assert_close,
    )
    replay = Replay(lambda x: fused(x, best), arrays[0])
    arrays[0].neg_()
    torch.testing.assert_close(replay(arrays[0]), eager())
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                best=best,
                triton=times,
                eager=time_call(eager, sync=torch.cuda.synchronize),
                graph_including_copies=time_call(
                    lambda: replay(arrays[0]), sync=torch.cuda.synchronize
                ),
            ),
            indent=2,
        )
    )
    torch.cuda.synchronize()
    del raw
    arena.release(handle)


if __name__ == "__main__":
    main()
