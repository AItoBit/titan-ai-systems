"""Small, closed MiniTriton dialect. No user source is evaluated or imported."""

import ast
import importlib.util
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple


@dataclass(frozen=True)
class Program:
    name: str
    inputs: tuple[str, ...]
    nodes: tuple[Node, ...]

    def evaluate(self, *arrays, xp=np):
        if len(arrays) != len(self.inputs) or len({x.shape for x in arrays}) != 1:
            raise ValueError("one equally shaped vector per input")
        if arrays[0].ndim != 1 or any(x.dtype != np.float32 for x in arrays):
            raise TypeError("expected f32 vectors")
        values = []
        for node in self.nodes:
            if node.op == "input":
                value = arrays[node.args[0]]
            elif node.op == "const":
                value = xp.float32(node.args[0])
            else:
                a, b = (values[i] for i in node.args)
                value = {
                    "add": xp.add,
                    "mul": xp.multiply,
                    "sub": xp.subtract,
                    "max": xp.maximum,
                }[node.op](a, b)
            values.append(value)
        return xp.broadcast_to(values[-1], arrays[0].shape)

    def xla(self, length):
        """Return a specialized StableHLO module and an executable for the JAX device."""
        import jax
        import jax.numpy as jnp

        if length < 1:
            raise ValueError("positive vector length required")
        sig = [jax.ShapeDtypeStruct((length,), jnp.float32)] * len(self.inputs)
        lowered = jax.jit(lambda *xs: self.evaluate(*xs, xp=jnp)).lower(*sig)
        module = lowered.compiler_ir(dialect="stablehlo")
        module.operation.verify()
        return str(module), lowered.compile()

    def source(self):
        params = [f"in{i}" for i in range(len(self.inputs))]
        lines = [
            "import triton",
            "import triton.language as tl",
            "",
            "@triton.jit",
            f"def fused({', '.join(params)}, out, n, BLOCK: tl.constexpr):",
            "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
            "    live = idx < n",
        ]
        for i, node in enumerate(self.nodes):
            if node.op == "input":
                expr = f"tl.load(in{node.args[0]} + idx, live, other=0.0)"
            elif node.op == "const":
                expr = repr(node.args[0])
            else:
                a, b = (f"v{j}" for j in node.args)
                if node.op == "max":
                    expr = f"tl.maximum({a}, {b}, propagate_nan=tl.PropagateNan.ALL)"
                else:
                    op = {"add": "+", "mul": "*", "sub": "-"}[node.op]
                    expr = f"{a} {op} {b}"
            lines.append(f"    v{i} = {expr}")
        lines.append(f"    tl.store(out + idx, v{len(self.nodes) - 1}, live)")
        return "\n".join(lines) + "\n"

    def kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.py"
            path.write_text(self.source())
            spec = importlib.util.spec_from_file_location("titan_generated", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.fused

    def compile(self, destination, sm=80, block=256):
        """Compile offline, including register allocation and assembly by ptxas."""
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        if block < 32 or block > 1024 or block & (block - 1):
            raise ValueError("BLOCK must be a power of two in [32,1024]")
        sig = {f"in{i}": "*fp32" for i in range(len(self.inputs))}
        sig.update(out="*fp32", n="i32", BLOCK="constexpr")
        src = ASTSource(fn=self.kernel(), signature=sig, constexprs={"BLOCK": block})
        artifact = triton.compile(
            src, target=GPUTarget("cuda", sm, 32), options={"num_warps": 4}
        )
        dest = Path(destination)
        dest.mkdir(exist_ok=True, parents=True)
        for key in ["ttir", "ttgir", "llir", "ptx", "cubin"]:
            data = artifact.asm[key]
            (dest / f"{self.name}.{key}").write_bytes(
                data if isinstance(data, bytes) else data.encode()
            )
        (dest / f"{self.name}.py").write_text(self.source())
        return artifact


def parse(source):
    """Parse masked one-dimensional maps with SSA bindings, CSE and dead code elimination."""
    lines = [
        x.strip()
        for x in source.splitlines()
        if x.strip() and not x.strip().startswith("#")
    ]
    if len(lines) < 6 or lines[0] != "@kernel":
        raise ValueError("expected one @kernel")
    header = re.fullmatch(r"def ([A-Za-z_]\w*)\((.*)\):", lines[1])
    if not header:
        raise ValueError("invalid signature")
    args = [x.strip() for x in header[2].split(",")]
    if (
        args[-1] != "N: i32"
        or len(args) < 3
        or any(not re.fullmatch(r"[a-zA-Z_]\w*: ptr<f32>", x) for x in args[:-1])
    ):
        raise ValueError("expected f32 input and output pointers followed by N: i32")
    names = [x.split(":")[0] for x in args[:-1]]
    reserved = {"N", "pid", "offset", "mask", "BLOCK"}
    if len(set(names)) != len(names) or set(names) & reserved:
        raise ValueError("pointer name collision")
    if ["".join(s.split()) for s in lines[2:5]] != [
        "pid=program_id(0)",
        "offset=pid*BLOCK+arange(0,BLOCK)",
        "mask=offset<N",
    ]:
        raise ValueError("only a contiguous guarded tile is supported")
    bindings = {}

    def expr(t):
        if isinstance(t, ast.Name) and t.id in bindings:
            return bindings[t.id]
        if isinstance(t, ast.BinOp) and type(t.op) in (ast.Add, ast.Sub, ast.Mult):
            op = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}[type(t.op)]
            return Node(op, (expr(t.left), expr(t.right)))
        if isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and not t.keywords:
            op = t.func.id
            if op == "load" and len(t.args) == 2 and ast.unparse(t.args[1]) == "mask":
                for i, p in enumerate(names[:-1]):
                    if ast.unparse(t.args[0]) == p + " + offset":
                        return Node("input", (i,))
            if (
                op == "constant"
                and len(t.args) == 1
                and isinstance(t.args[0], ast.Constant)
            ):
                n = t.args[0].value
                if (
                    type(n) in (int, float)
                    and math.isfinite(n)
                    and abs(n) <= np.finfo("f").max
                ):
                    return Node("const", (float(np.float32(n)),))
            if op == "max" and len(t.args) == 2:
                return Node("max", tuple(map(expr, t.args)))
        raise ValueError(f"unsupported expression: {ast.unparse(t)}")

    for line in lines[5:-1]:
        body = ast.parse(line).body
        if (
            len(body) != 1
            or not isinstance(body[0], ast.Assign)
            or len(body[0].targets) != 1
            or not isinstance(body[0].targets[0], ast.Name)
        ):
            raise ValueError("expected an SSA binding")
        key = body[0].targets[0].id
        if key in bindings or key in names or key in reserved:
            raise ValueError("redefinition of " + key)
        bindings[key] = expr(body[0].value)
    store = ast.parse(lines[-1], mode="eval").body
    if not (
        isinstance(store, ast.Call)
        and ast.unparse(store.func) == "store"
        and not store.keywords
        and len(store.args) == 3
        and ast.unparse(store.args[0]) == names[-1] + " + offset"
        and ast.unparse(store.args[2]) == "mask"
    ):
        raise ValueError("expected masked store to the last pointer")
    nodes = []
    ids = {}

    def visit(node):
        if node not in ids:
            args = (
                node.args
                if node.op in ("input", "const")
                else tuple(map(visit, node.args))
            )
            ids[node] = len(nodes)
            nodes.append(Node(node.op, args))
        return ids[node]

    visit(expr(store.args[1]))
    return Program(header[1], tuple(names[:-1]), tuple(nodes))
