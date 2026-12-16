# Titan AI Systems

An experimental compiler-driven inference stack. Run a small Llama decoder, inspect the lowering of a masked vector program, then check the result against independent implementations.

| Component | Entry point | What runs |
| --- | --- | --- |
| TitanCompiler | [Compiler](titan/compiler.py) | MiniTriton subset, SSA, fusion, Triton MLIR, LLVM IR, PTX and StableHLO |
| TitanInference | [Decoder](titan/inference.py) | Grouped attention, shared prefix pages, continuous batching and greedy draft verification |
| TitanKernels | [CUDA](cuda/kernels.cu) · [Reference](titan/kernels.py) | WMMA GEMM, paged decoding, RMSNorm, online attention and packed floating point |
| TitanDistributed | [Process split](titan/local.py) · [Collectives](titan/distributed.py) | KV transfer, sharded MLP, ring reduction and expert routing |
| TitanProfiler | [Measurements](titan/profiler.py) | Correctness-gated tuning, roofline, occupancy bounds and instruction scheduling |

## Run the reference engine

Use Python 3.12 on Linux. The default fixture has deterministic random weights. It generates token IDs to exercise the runtime.

```bash
python -m pip install -e '.[dev]'
python -m titan generate --prompt 1 7 11 2 --count 12
python -m titan.local
python -m pytest -q
```

## Run the full CPU and offline GPU checks

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,compiler,cuda]' transformers==4.57.3
python -m titan compile examples/residual.mt --sm 80
python -m titan generate --residual examples/vector_add.mt
python tools/build_cuda.py 80
python tools/check_llama.py
python -m pytest -q
python -m torch.distributed.run --standalone --nproc-per-node=2 -m titan.distributed
```

The GPU compiler tests assemble code offline. GPU performance and multi-GPU execution require separate hardware validation. See [the decoder comparison](results/llama.json), [local process run](results/processes.json) and assembler reports for [SM80](results/ptxas_sm80.txt) and [SM90](results/ptxas_sm90.txt).
