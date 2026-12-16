"""Independent compile-only check based on the reset pattern reported at
https://github.com/triton-lang/triton/issues/13214. Run one target per process.
"""

import argparse

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def loop_dot(output, lhs, rhs, base, clear, trips):
    rows = tl.arange(0, 64)
    depth = tl.arange(0, 32)
    a = tl.load(lhs + rows[:, None] * 32 + depth[None, :])
    reset = clear != 0
    for _ in range(trips):
        b = tl.load(rhs + depth[:, None] * 64 + rows[None, :])
        acc = tl.full((64, 64), base, tl.float32)
        if reset:
            acc = tl.zeros((64, 64), tl.float32)
        acc += tl.dot(a, b)
        tl.store(output + rows[:, None] * 64 + rows[None, :], acc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sm", type=int, choices=(80, 90, 100))
    sm = parser.parse_args().sm
    signature = {
        "output": "*fp32",
        "lhs": "*fp16",
        "rhs": "*fp16",
        "base": "fp32",
        "clear": "i32",
        "trips": "i32",
    }
    source = ASTSource(loop_dot, signature=signature)
    artifact = triton.compile(
        source,
        target=GPUTarget("cuda", sm, 32),
        options={"num_warps": 4, "num_stages": 2},
    )
    print(
        f"Triton {triton.__version__}, SM{sm}, {len(artifact.asm['cubin'])} cubin bytes"
    )


if __name__ == "__main__":
    main()
