"""Portable CPU experiments. Run from the repository root with BLAS threads set to one."""

import json
import os
import platform
from pathlib import Path

import jax
import numpy as np
import torch
import torch.nn.functional as F

from titan.compiler import parse
from titan.inference import Engine
from titan.kernels import flash_attention, pack
from titan.profiler import Op, schedule, time_call, tune


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    result = {
        "environment": dict(
            python=platform.python_version(),
            machine=platform.machine(),
            numpy=np.__version__,
            torch=str(torch.__version__),
            jax=jax.__version__,
            jax_device=jax.default_backend(),
            openblas=os.getenv("OPENBLAS_NUM_THREADS"),
            seed=42,
        )
    }
    if Path("/proc/cpuinfo").exists():
        result["environment"]["cpu"] = next(
            (
                s.split(":")[-1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        )

    q, k, v = [rng.standard_normal((257, 4, 32), dtype="f") for _ in range(3)]
    inputs = [torch.from_numpy(a.transpose(1, 0, 2))[None] for a in (q, k, v)]

    def sdpa():
        return F.scaled_dot_product_attention(*inputs, is_causal=True)

    ref = sdpa()[0].transpose(0, 1).numpy()
    check = lambda x, y: np.testing.assert_allclose(x, y, atol=2e-6, rtol=1e-5)
    variants = {
        str(t): lambda tile=t: flash_attention(q, k, v, tile)
        for t in (32, 64, 128, 256)
    }
    best, timings = tune(variants, ref, check=check)
    result["attention"] = {
        "shape": list(q.shape),
        "torch_sdpa": time_call(sdpa),
        "tiles": timings,
        "winner": best,
        "max_abs_error": float(abs(ref - variants[best]()).max()),
    }

    program = parse(Path("examples/residual.mt").read_text())
    xs = [rng.standard_normal(1_048_579, dtype="f") for _ in range(3)]
    _, executable = program.xla(len(xs[0]))
    device = list(map(jax.device_put, xs))
    baseline = lambda: np.maximum(xs[0] + xs[2], 0) + xs[1]
    compiled = lambda: executable(*device).block_until_ready()
    check(compiled(), baseline())
    result["fusion"] = {
        "length": len(xs[0]),
        "numpy": time_call(baseline),
        "xla": time_call(compiled),
        "max_abs_error": float(abs(np.asarray(compiled()) - baseline()).max()),
    }

    prefix = list(range(65))
    cold = Engine(prefix_limit=0)
    warm = Engine()
    expected = cold.generate(prefix, 8)
    assert warm.generate(prefix, 8) == warm.generate(prefix, 8) == expected
    result["decode"] = {
        "prompt_tokens": 65,
        "generated_tokens": 8,
        "no_reuse": time_call(lambda: cold.generate(prefix, 8)),
        "reuse": time_call(lambda: warm.generate(prefix, 8)),
        "reused_tokens": 64,
    }
    matrix = rng.standard_normal((256, 256), dtype="f")
    result["quantization"] = {}
    for bits in (4, 8):
        packed = pack(matrix, bits)
        result["quantization"][bits] = dict(
            relative_l2=float(
                np.linalg.norm(matrix - packed.unpack()) / np.linalg.norm(matrix)
            ),
            bytes_with_scales=packed.scale.nbytes + packed.payload.nbytes,
            fp32_bytes=matrix.nbytes,
            encode=time_call(lambda: pack(matrix, bits)),
        )
    ops = [
        Op("load_a", "memory", 8),
        Op("load_b", "memory", 8),
        Op("bias", "alu", 1),
        Op("mma", "tensor", 4, ("load_a", "load_b")),
        Op("add", "alu", 2, ("mma", "bias")),
        Op("store", "memory", 2, ("add",)),
    ]
    trace, cycles = schedule(ops, 2)
    result["model"] = {"issue_width": 2, "trace": trace, "cycles": cycles}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
