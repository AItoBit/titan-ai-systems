# Implementation map

The five components share data structures and test fixtures. Each row describes the current scope of a project idea. Hardware-dependent results are separated from models.

| # | Project | Implementation and evidence | Remaining work |
|---:|---|---|---|
| 1 | LLM inference | [Llama decoder](../titan/inference.py), [pretrained parity](../results/smollm2.json) | Long-context throughput and model coverage |
| 2 | MLIR, LLVM and PTX | [Artifact emission](../titan/compiler.py), offline SM80 and SM90 builds | Independent optimization passes and device validation |
| 3 | Triton-style compiler | [Parser and SSA](../titan/compiler.py), [host execution](../tools/interpret.py) | Reductions and multiaxis layouts |
| 4 | Distributed inference | [Two-rank integration](../titan/distributed.py) | Multi-node and full model sharding |
| 5 | FlashAttention | [Tiled online softmax](../titan/kernels.py), [SDPA comparison](../results/cpu.json) | Fused GPU prefill and backward |
| 6 | Tensor Core GEMM | [WMMA kernel](../cuda/kernels.cu), [assembly report](../results/ptxas_sm80.txt) | Edge tiles and device measurements |
| 7 | Paged attention | [Page pool](../titan/cache.py), [comparison](../results/paged.json) | Concurrent device allocation |
| 8 | GPU kernel fusion | [Single-store map fusion](../examples/residual.mt) | Cost model across reductions |
| 9 | Speculative decoding | [Greedy oracle](../titan/inference.py), [accept and reject tests](../tests/test_engine.py) | Batched verification and stochastic correction |
| 10 | FP8 and FP4 | [Row-scaled storage](../titan/kernels.py), [round-trip tests](../tests/test_engine.py) | Native quantized GEMM |
| 11 | XLA-style compilation | [Verified StableHLO and XLA execution](../titan/compiler.py) | Shape-polymorphic lowering |
| 12 | Autotuning | [Parity-gated search](../titan/profiler.py), [GPU harness](../tools/gpu_check.py) | GPU timing and cached selection |
| 13 | Split prefill and decode | [Separate processes](../titan/local.py), [KV transfer](../results/processes.json) | Overlap, cancellation and backpressure |
| 14 | Expert routing | [Top-k and scatter](../titan/kernels.py), [distributed experts](../titan/distributed.py) | Sparse all-to-all dispatch |
| 15 | GPU memory allocation | [Aligned best-fit arena](../titan/runtime.py), CPU-backed tests | Stream-ordered reclamation on GPU |
| 16 | CUDA Graphs | [Capture and replay wrapper](../titan/runtime.py) | Execute the GPU harness on supported hardware |
| 17 | Multi-GPU collectives | [Ring sum](../titan/distributed.py), two CPU ranks in CI | NCCL validation on two GPUs |
| 18 | Instruction scheduling | [Critical path and issue width](../titan/profiler.py) | Register pressure and ISA validation |
| 19 | GPU simulation | [Cycle-stepped SM model](../titan/architecture.py), [trace test](../tests/test_systems.py) | Calibration against real counters before any cycle-accuracy claim |
| 20 | Accelerator backend | [Array instruction lowering and emulator](../titan/architecture.py) | Physical accelerator target and runtime |

Related work includes [kernel-forge](https://github.com/AItoBit/kernel-forge), [mini-triton](https://github.com/AItoBit/mini-triton) and [llm_inference_engine](https://github.com/AItoBit/llm_inference_engine). The MiniTriton fixtures and paged reference provide direct compatibility checks. The CUDA kernels here are separate implementations.
