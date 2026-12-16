"""Compare Titan with the original llm_inference_engine PyTorch implementation."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from titan.kernels import online_attention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    path = parser.parse_args().reference
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "26acb7a9989b23831592beacda189b6d61888c5113284aba01a10813d0dd14ed"
    ):
        raise ValueError(
            "expected the pinned reference from AItoBit/llm_inference_engine"
        )
    spec = importlib.util.spec_from_file_location("paged_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    torch.manual_seed(7)
    q = torch.randn(3, 8, 1, 16)
    k, v = torch.randn(2, 7, 2, 4, 16)
    tables = torch.tensor([[3, 2, 0], [6, 2, 1], [5, 4, 2]])
    lengths = torch.tensor([1, 7, 12])
    expected = ref.paged_attention_reference(q, k, v, tables, lengths, 0.25).numpy()
    actual = []
    for i, length in enumerate(lengths.tolist()):
        pages = []
        for j in range(0, length, 4):
            block = tables[i, j // 4]
            pages.append(
                tuple(
                    x[block, :, : min(length - j, 4)].transpose(0, 1).numpy()
                    for x in (k, v)
                )
            )
        actual.append(
            online_attention(q[i].transpose(0, 1).numpy(), pages).transpose(1, 0, 2)
        )
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    print(
        json.dumps(
            dict(
                lengths=lengths.tolist(),
                max_abs_error=float(abs(np.stack(actual) - expected).max()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
