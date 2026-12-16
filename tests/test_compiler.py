from pathlib import Path

import numpy as np
import pytest

from titan.compiler import parse
from titan.inference import Engine, compiled_residual


def example(name):
    return Path(f"examples/{name}.mt").read_text()


@pytest.mark.parametrize("name", ["vector_add", "relu", "residual"])
def test_backend_parity(name, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("triton")
    p = parse(example(name))
    x = np.arange(1027, dtype="f") - 530
    inputs = [x, -x / 4, x * 2][: len(p.inputs)]
    expected = {
        "relu": np.maximum(x, 0),
        "vector_add": x - x / 4,
        "residual": np.maximum(x + x * 2, 0) - x / 4,
    }[name]
    np.testing.assert_array_equal(p.evaluate(*inputs), expected)
    mlir, fn = p.xla(len(x))
    assert "stablehlo." in mlir
    np.testing.assert_array_equal(fn(*inputs), expected)
    for sm in (80, 90):
        p.compile(tmp_path, sm)
        assert f".target sm_{sm}" in (tmp_path / f"{name}.ptx").read_text()
        assert (tmp_path / f"{name}.cubin").read_bytes()[:4] == b"\x7fELF"


def test_compiled_residual():
    pytest.importorskip("jax")
    engine = Engine(residual=compiled_residual(parse(example("vector_add"))))
    assert engine.generate([1, 2, 3], 12) == Engine().generate([1, 2, 3], 12)


def test_common_expression_and_unused_inputs():
    s = example("vector_add").replace("a + b", "(a + a) * (a + a)")
    p = parse(s)
    assert [n.op for n in p.nodes] == ["input", "add", "mul"]
    assert p.source().count("tl.load") == 1
    assert p.source().count("tl.store") == 1


@pytest.mark.parametrize(
    "bad", ["N + 1", "load(A + offset, N)", "bad(a)", "a / b", "a.__class__"]
)
def test_reject_unsupported(bad):
    with pytest.raises(ValueError):
        parse(example("vector_add").replace("a + b", bad))
