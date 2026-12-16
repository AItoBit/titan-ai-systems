"""Run generated Triton programs in the host interpreter, including masked tails."""

import os
from pathlib import Path

import numpy as np
import torch

from titan.compiler import parse


def main():
    if os.getenv("TRITON_INTERPRET") != "1":
        raise RuntimeError("run with TRITON_INTERPRET=1")
    torch.manual_seed(7)
    for source in sorted(Path("examples").glob("*.mt")):
        prog = parse(source.read_text())
        kernel = prog.kernel()
        for n in (1, 31, 128, 129, 1027):
            args = [torch.randn(n) for _ in prog.inputs]
            dest = torch.full((n + 16,), -999.0)
            kernel[((n + 127) // 128,)](*args, dest, n, BLOCK=128)
            ref = prog.evaluate(*(x.numpy() for x in args))
            np.testing.assert_allclose(dest[:n].numpy(), ref, rtol=1e-5, atol=2e-6)
            assert torch.all(dest[n:] == -999.0)
        print(source.name, "passed five lengths and tail guards")


if __name__ == "__main__":
    main()
