"""Reproducible command line entry points."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compiler import parse
from .inference import Engine, checkpoint, compiled_residual


def main():
    parser = argparse.ArgumentParser(prog="titan")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile")
    compile_cmd.add_argument("source", type=Path)
    compile_cmd.add_argument("--out", type=Path, default=Path("build"))
    compile_cmd.add_argument("--sm", type=int, default=80)
    compile_cmd.add_argument("--block", type=int, default=256)
    run = commands.add_parser("generate")
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--prompt", nargs="+", type=int, default=[1, 2, 3, 4])
    run.add_argument("--count", type=int, default=8)
    run.add_argument("--bits", type=int, choices=(4, 8))
    run.add_argument(
        "--residual", type=Path, help="two-input MiniTriton map compiled with XLA"
    )
    args = parser.parse_args()
    if args.command == "compile":
        prog = parse(args.source.read_text())
        prog.compile(args.out, args.sm, args.block)
        hlo, fn = prog.xla(1027)
        (args.out / (prog.name + ".mlir")).write_text(hlo)
        rng = np.random.default_rng(42)
        xs = [rng.standard_normal(1027, dtype="f") for _ in prog.inputs]
        np.testing.assert_allclose(fn(*xs), prog.evaluate(*xs), atol=2e-6, rtol=1e-5)
        print(
            f"{prog.name}: {len(prog.nodes)} SSA nodes, sm_{args.sm} assembled, XLA parity passed"
        )
    else:
        source = checkpoint(args.checkpoint) if args.checkpoint else ()
        residual = (
            compiled_residual(parse(args.residual.read_text()))
            if args.residual
            else np.add
        )
        engine = Engine(*source, bits=args.bits, residual=residual)
        print(
            json.dumps(
                {
                    "weights": "checkpoint" if source else "seeded random",
                    "tokens": engine.generate(args.prompt, args.count),
                }
            )
        )


if __name__ == "__main__":
    main()
