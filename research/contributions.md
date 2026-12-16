# Contributions and next investigations

## Submitted fixes

| Repository | Failure | Validation |
|---|---|---|
| [Triton #13274](https://github.com/triton-lang/triton/pull/13274) | The Proton viewer indexed missing byte counts when only width-specific FLOPs were recorded. | Reproduced the exception, then passed 23 viewer tests including two new cases. Hook download failed TLS verification. The pinned Ruff and YAPF checks ran separately. |
| [FlashAttention #3385](https://github.com/Dao-AILab/flash-attention/pull/3385) | Named tensor arguments accumulated gradients across timed backward calls. | Two failing tests passed after the change. Checked the profiler path separately on CPU. |

The links show the current review state. Submission and merge are distinct events.

## Candidate work

These reports were open in the 2026-12-16 sample. Search by issue number and by symptom again before starting. Neither an unassigned issue nor an empty search establishes exclusive ownership.

| Priority | Investigation | First useful result |
|---|---|---|
| 1 | [Triton #13214](https://github.com/triton-lang/triton/issues/13214) | Reduce the invariant accumulator reset to a compiler regression. Compare SM80, SM90 and SM100 IR before changing the affected pass. |
| 2 | [CUTLASS #4043](https://github.com/NVIDIA/cutlass/issues/4043) | Check whether runtime control flow can carry a dtype. Add a minimal diagnostic test for both branches and loops before proposing supported semantics. |
| 3 | [vLLM #73149](https://github.com/vllm-project/vllm/issues/73149) | Define the contract for top-k ties across sampler backends. Compare retained support and normalized probability mass with a fixed input. A different random sample alone is weak evidence. |
| 4 | [FlashAttention #3374](https://github.com/Dao-AILab/flash-attention/issues/3374) | Check the documented finite-padding requirement with maintainers before changing behavior. Compare zero-filled and poisoned tails on supported hardware. |

## Existing work worth avoiding as a duplicate

The searches found [JAX #43414](https://github.com/jax-ml/jax/pull/43414) for symbolic rfftfreq, [CUTLASS #4034](https://github.com/NVIDIA/cutlass/pull/4034) for missing dump directories, [TVM #21235](https://github.com/apache/tvm/pull/21235) for default pooling strides, [FlashAttention #3328](https://github.com/Dao-AILab/flash-attention/pull/3328) for optional causal buffers and [XLA #55468](https://github.com/openxla/xla/pull/55468) for fusion operand counting. An independent reproduction or missing edge case is more useful than a competing patch.

See the [sample and methodology](README.md) for all 15 repositories.
