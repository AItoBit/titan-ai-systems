import Std

/- Logical event timestamps, single outstanding transfer and inScope participants. Theorems expose required order constraints. They do not model vendor memory semantics or prove a device hang.
1 https://github.com/triton-lang/triton/issues/13258
5 https://github.com/NVIDIA/TensorRT-LLM/issues/22799
51 https://github.com/NVIDIA/cutlass/issues/4021
100 https://github.com/Dao-AILab/flash-attention/issues/3264
115 https://github.com/Dao-AILab/flash-attention/issues/3262
130 https://github.com/Dao-AILab/flash-attention/issues/3261
145 https://github.com/Dao-AILab/flash-attention/issues/3260
171 https://github.com/NVIDIA/cutlass/issues/3972
231 https://github.com/NVIDIA/cutlass/issues/3948
254 https://github.com/flashinfer-ai/flashinfer/issues/10709
331 https://github.com/triton-lang/triton/issues/12916
438 https://github.com/llvm/llvm-project/issues/251810
63 https://github.com/llvm/llvm-project/issues/252534
339 https://github.com/jax-ml/jax/issues/43073
260 https://github.com/NVIDIA/TensorRT-LLM/issues/19172
175 https://github.com/Dao-AILab/flash-attention/issues/3139
402 https://github.com/iree-org/iree/issues/25135
139 https://github.com/vllm-project/vllm/issues/74373
338 https://github.com/sgl-project/sglang/issues/56396
354 https://github.com/jax-ml/jax/issues/43071
516 https://github.com/NVIDIA/cutlass/issues/3541
-/
namespace Titan.Handoffs

inductive Phase where
  | idle | pending | ready
  deriving DecidableEq
inductive Action where
  | arrive | waitDone | consume

def transition : Phase → Action → Option Phase
  | .idle, .arrive => some .pending
  | .pending, .waitDone => some .ready
  | .ready, .consume => some .idle
  | _, _ => none

theorem nested_arrive : transition .pending .arrive = none := rfl
theorem missing_wait : transition .pending .consume = none := rfl
theorem cycle :
    ((transition .idle .arrive).bind (fun p => transition p .waitDone)).bind
      (fun p => transition p .consume) = some .idle := rfl

def complete (expected arrived : Nat) := arrived = expected
theorem divergent (active expected : Nat) (h : active < expected) :
    ¬ complete expected active := Nat.ne_of_lt h

theorem sentinel (sent released : Nat) (h : released = sent) :
    ¬ complete (sent+1) released := by unfold complete; omega

def inScope (cluster : Bool) (a b : Nat) := cluster = true ∨ a = b
theorem cross_cta (a b : Nat) (h : a ≠ b) : ¬ inScope false a b := by
  simp [inScope,h]

def handoff (done fence useAt release : Nat) :=
  done ≤ fence ∧ fence < useAt ∧ useAt < release
theorem lifetime (d f u r : Nat) (h : handoff d f u r) : d < r := by
  unfold handoff at h
  omega
theorem absent_fence : (0 : Nat) < 3 ∧ ¬ handoff 0 2 1 3 := by
  unfold handoff
  decide

def overlaps (a b c d : Nat) := a < d ∧ c < b
theorem no_reuse (start finish next stop : Nat) (order : finish ≤ next) :
    ¬ overlaps start finish next stop := by unfold overlaps; omega

def valid (captured current : Nat) := captured = current
theorem stale (version : Nat) : ¬ valid version (version+1) := by
  unfold valid
  omega

theorem nibble_bytes (pairs : Nat) : (2 * pairs * 4 + 7) / 8 = pairs := by omega

end Titan.Handoffs
