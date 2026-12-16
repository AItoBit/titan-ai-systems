# Following a token through Titan

Titan uses a small compiler and a reference decoder to test numerical contracts. It runs on CPU by default. Offline assembly, host interpretation and hardware execution are separate checks.

## Compiler boundary

The dialect accepts one masked, contiguous 1-D map over FP32 pointers. An explicit tile, bounds check and output store are required. The parser accepts a closed expression set. It rejects alternate masks, arbitrary Python calls and reassignments. Two fixtures match [MiniTriton's vector addition](https://github.com/AItoBit/mini-triton/blob/91ace712c4c6a598b548f3bdd5d602294137362a/examples/vector_add.mt) and [ReLU](https://github.com/AItoBit/mini-triton/blob/91ace712c4c6a598b548f3bdd5d602294137362a/examples/relu.mt).

A backward walk from the store emits a topological list of immutable SSA nodes. Structural equality merges repeated expressions. Dead bindings disappear. The GPU path writes a single Triton kernel. Triton and LLVM handle layout selection, lowering, and PTX generation. NVIDIA's assembler performs physical register allocation. The second path traces the same nodes with JAX, verifies the StableHLO module and invokes XLA. The decoder's optional residual callback specializes this path for each active batch size.

```mermaid
flowchart TD
    A["Masked MiniTriton map"] --> B["Validated expressions"]
    B --> C["Shared SSA graph"]
    C --> D["NumPy reference"]
    C --> E["JAX and StableHLO"]
    C --> F["Fused Triton program"]
    E --> G["XLA residual in decoder"]
    F --> H["Host interpreter"]
    F --> I["Triton MLIR and LLVM IR"]
    I --> J["PTX and cubin"]
```

The example residual program computes ReLU of the input plus bias, then adds a skip vector. The numerical tests use nonmultiples of the tile size. The interpreter checks sixteen untouched sentinel values beyond every output. Compiled GPU machine code still needs a device run.

## Runtime invariants

1. A scheduler tick consumes one token for every active request. Prompt tokens and generated tokens can share a projection batch. Completed requests release their page references. The next tick admits waiting requests.
2. KV pages are physical arrays indexed by logical block tables. A sequence owns its partial tail. Only complete pages enter the prefix index. Each live sequence and each retained prefix hold a reference. A zero reference count returns the page to the free list.
3. Prefix lookup leaves the final prompt token for recomputation so that the engine can produce logits without storing them in the index. The engine is scoped to one immutable model. Under capacity pressure it evicts retained prefixes, then raises an allocation error if live pages still occupy the pool.
4. For every KV tile, online attention updates a running maximum, denominator and weighted value sum. Each update rescales the previous sums to the new maximum. Only valid page rows participate. A poisoned-tail test checks that uninitialized rows cannot affect a result.
5. The draft verifier compares greedy proposals against target argmax, emits the corrected token on a mismatch and emits a bonus token after a fully accepted block. The present oracle verifies sequentially. It establishes greedy equivalence and does not accelerate the target.
6. Packed E2M1 and E4M3FN weights carry an FP32 scale per row. The decoder dequantizes for each projection. This measures storage and reconstruction error, with no low-precision matrix multiply speed claim.

## Distributed boundary

The local demonstration serializes the live prefix in logical order. Decode uses a different page size to test reblocking. The Gloo check moves KV from rank zero to rank one, verifies continuation logits against a fresh prefill, then compares a tensor-parallel SwiGLU projection and an expert-parallel mixture against dense results. Both endpoints must agree on prompt, model and geometry. This is a fixed protocol for trusted workers.

The ring implementation sends a full partial sum contribution on each hop. It uses more bandwidth than a reduce-scatter followed by all-gather. The NCCL option uses CUDA tensors for communication and distributed projections. The reference decoder that produces and consumes the KV payload stays on CPU.

## Device and model limits

The CUDA translation unit has three independent entry points. WMMA requires row-major FP16 matrices with dimensions divisible by sixteen and one warp per output tile. RMSNorm uses a fixed 256-thread block. The paged decode kernel uses one warp per query with head width 32, a shared page table and a positive sequence length.

The tensor arena is single-stream. The caller must wait for outstanding work and drop views before reusing a handle's storage. Graph replay requires stable shapes, devices and dtypes. The cycle model uses a scoreboard, round-robin warps, pipelined ports, 128-byte cache lines and configurable miss latency. It omits warp divergence, banks, interconnect contention and instruction-specific hardware behavior. The array backend targets an abstract output-stationary machine with three SRAM tiles. It has no vendor-specific TPU runtime.
