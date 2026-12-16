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
| 1 | [TVM #21232](https://github.com/apache/tvm/issues/21232) | Reproduce the four-variable unpack failure on a GEMV reduction with extra loops. Test fallback to a valid schedule and preserve the supported four-loop fast path. Check for overlap with [#20330](https://github.com/apache/tvm/pull/20330), which targets a different spatial-extent assumption. |
| 2 | [FlashAttention #3374](https://github.com/Dao-AILab/flash-attention/issues/3374) | Check the documented finite-padding requirement with maintainers before changing behavior. Compare zero-filled and poisoned tails on SM100. Titan's portable test covers unused rows in its own implementation. It does not validate FA4. |

## Independent cross-target reproduction

[Triton #13214](https://github.com/triton-lang/triton/issues/13214) already has [a contributor working on the fix](https://github.com/triton-lang/triton/issues/13214#issuecomment-7596863771). The [standalone compiler probe](dot_reset.py) varies only the target for a dot accumulator reset by a loop-invariant condition. With Triton 3.9.0, SM80 and SM90 emitted cubins. SM100 failed in `TritonGPUOptimizeAccumulatorInit` with an assertion about comparing operations from different blocks. This is separate from the Proton PR. The probe intentionally exposes a compiler failure and is outside the green CI suite. No NVIDIA driver or device is needed.

```bash
TRITON_DEFAULT_FP_FUSION=1 python research/dot_reset.py 80
TRITON_DEFAULT_FP_FUSION=1 python research/dot_reset.py 90
TRITON_DEFAULT_FP_FUSION=1 python research/dot_reset.py 100
```

## Existing work worth avoiding as a duplicate

The [vLLM tie-handling discussion](https://github.com/vllm-project/vllm/issues/73149) already includes hardware benchmarks and volunteers. [CUTLASS #4042](https://github.com/NVIDIA/cutlass/pull/4042) covers the diagnostic requested in [#4043](https://github.com/NVIDIA/cutlass/issues/4043), despite using a placeholder instead of the issue number. Search by symptoms as well as by number.

The searches also found [JAX #43414](https://github.com/jax-ml/jax/pull/43414) for symbolic rfftfreq, [CUTLASS #4034](https://github.com/NVIDIA/cutlass/pull/4034) for missing dump directories, [TVM #21235](https://github.com/apache/tvm/pull/21235) for default pooling strides, [FlashAttention #3328](https://github.com/Dao-AILab/flash-attention/pull/3328) for optional causal buffers and [XLA #55468](https://github.com/openxla/xla/pull/55468) for fusion operand counting. An independent reproduction or missing edge case is more useful than a competing patch.

See the [sample and methodology](README.md) for all 15 repositories.
