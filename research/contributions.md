# Contributions and next investigations

## Submitted changes

| Repository | Failure | Validation |
|---|---|---|
| [Triton #13274](https://github.com/triton-lang/triton/pull/13274) | The Proton viewer indexed missing byte counts when only width-specific FLOPs were recorded. | Reproduced the exception, then passed 23 viewer tests including two new cases. Hook download failed TLS verification. The pinned Ruff and YAPF checks ran separately. |
| [FlashAttention #3385](https://github.com/Dao-AILab/flash-attention/pull/3385) | Named tensor arguments accumulated gradients across timed backward calls. | Two failing tests passed after the change. Checked the profiler path separately on CPU. |
| [Triton #13276](https://github.com/triton-lang/triton/pull/13276) | A blocking Matplotlib window could close before `perf_report` saved its plot. | Compared the displayed and saved pixels on the Agg backend. All 56 utility tests passed. The full hook download failed TLS verification. |
| [FlashAttention #3386](https://github.com/Dao-AILab/flash-attention/pull/3386) | An empty batch or a packed length mask containing only padding triggered a maximum reduction on zero elements. | Two failures before the fix. All three CPU tests passed, including a zero-gradient check and a mixed batch. |
| [TVM #21237](https://github.com/apache/tvm/pull/21237) | A broadcast spatial axis survived GEMV normalization and broke a four-loop unpack. | 51 DLight tests passed, including the new fallback regression. The PyTorch example compiled for SM80 without GPU execution. |
| [TVM #21238](https://github.com/apache/tvm/pull/21238) | CUDA graph capture incorrectly lifted a packed call with a data-dependent result shape. | All 13 CUDA graph rewrite tests passed on CPU after rebuilding the compiler. |
| [TVM #21239](https://github.com/apache/tvm/pull/21239) | The Relax importer could not lower ONNX CenterCropPad. | Six comparisons against ONNX Runtime and one rejection test passed. The wider padding run had 10 passes and two pre-existing skips. Target shapes must be constant. |
| [TVM #21240](https://github.com/apache/tvm/pull/21240) | The Relax importer rejected ONNX MelWeightMatrix even when all five inputs were constant. | Nine CPU tests passed, including three comparisons against ONNX Runtime. A broader run passed 177 tests and reproduced two existing floating-point Range failures on both branches. |
| [TVM #21241](https://github.com/apache/tvm/pull/21241) | Constant folding put a writable buffer in the constant pool. Repeated inference on identical input produced a different result each time. | Both regressions failed on the base commit. All 57 tests passed after the change. Six calls across two VMs returned 1 every time. |
| [FlashInfer #10943](https://github.com/flashinfer-ai/flashinfer/pull/10943) | A worker waiting for another process to build a kernel could report almost no build time. The log also omitted prebuilt loads and downloads. | Six tests failed before the change. All 134 tests passed after it. A two-process CPU check logged a 352 ms wait and reused the result without a second build. |

The links show the current review state. Submission and merge are distinct events.

## How I check a proposed fix

I compare recent merged changes to the failing code path, reproduce the symptom on the target branch, and add a regression that fails before the patch. I check competing work by both issue ID and symbol. These are examples of the decisions that changed the patches.

- [Triton #12361](https://github.com/triton-lang/triton/pull/12361) and [#13003](https://github.com/triton-lang/triton/pull/13003) use CPU benchmarks to check the reporting API. A file-existence assertion alone would miss the blank-image bug, so the new test compares pixels after the window closes.
- [FlashAttention #499](https://github.com/Dao-AILab/flash-attention/pull/499) defines the packed-length interface. [#3161](https://github.com/Dao-AILab/flash-attention/pull/3161) covers a separate empty-cache case. The unpadding test checks the initial cumulative offset, the maximum length, token selection and gradients without assuming anything about kernel dispatch.
- [TVM #20985](https://github.com/apache/tvm/pull/20985) and [#20122](https://github.com/apache/tvm/pull/20122) use schedule rejection for unsupported GEMV patterns. The new test checks both rejection and successful fallback.
- [TVM #20485](https://github.com/apache/tvm/pull/20485) and [#16691](https://github.com/apache/tvm/pull/16691) exercise CUDA graph planning at the IR level. A fixed input isolates the data-dependent output of `relax.run.nonzero`.
- [TVM #20152](https://github.com/apache/tvm/pull/20152) and [#20937](https://github.com/apache/tvm/pull/20937) show how the ONNX frontend handles versioned operators, axes and unsupported dynamic inputs. The [operator specification](https://onnx.ai/onnx/operators/onnx__CenterCropPad.html) sets the default to all axes. The tests include an odd crop and an odd pad in the same tensor.
- [TVM #20952](https://github.com/apache/tvm/pull/20952) checks DFT against ONNX Runtime. [#20937](https://github.com/apache/tvm/pull/20937) distinguishes constant and runtime inputs. The filter bank tests include a short transform where adjacent mel frequencies land in the same DFT bin.
- [TVM #16129](https://github.com/apache/tvm/pull/16129) identifies which input storage a call may reuse. [#18736](https://github.com/apache/tvm/pull/18736) checks the structure of folded calls. The new tests check both sides of the same call. Its writable input needs fresh storage on every invocation, while its read-only input can still be folded.
- [FlashInfer #6811](https://github.com/flashinfer-ai/flashinfer/pull/6811) introduced the timing log. [#6461](https://github.com/flashinfer-ai/flashinfer/pull/6461) and [#9851](https://github.com/flashinfer-ai/flashinfer/pull/9851) cover concurrent artifact downloads. The new tests check a wait with and without a peer cache hit, then check that the build summary reads older records and excludes waits.

The five TVM changes were tested on a local build of [3102b6a2](https://github.com/apache/tvm/commit/3102b6a2c33725669c0b13e76ea5cc926a10d287) with TIRx 0.1.0. All 16 new cases failed before the changes and passed afterwards. The full pre-commit bootstrap hit a TLS certificate error. Targeted Ruff, clang-format, ASF header, file type and whitespace checks passed.

## Candidate work

This report was open in the 2026-12-16 sample. Search by issue number and by symptom again before starting. Neither an unassigned issue nor an empty search establishes exclusive ownership.

| Priority | Investigation | First useful result |
|---|---|---|
| 1 | [FlashAttention #3374](https://github.com/Dao-AILab/flash-attention/issues/3374) | Check the documented finite-padding requirement with maintainers before changing behavior. Compare zero-filled and poisoned tails on SM100. Titan's portable test covers unused rows in its own implementation. It does not validate FA4. |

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
