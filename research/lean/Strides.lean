import Std

/- Model the 16-byte alignment condition for an independent auxiliary address and per-group strides. For views, KV pages and batches, characterize when a replacement stride preserves every offset. No claim about scheduler behavior.
66 https://github.com/NVIDIA/cutlass/issues/4016
81 https://github.com/NVIDIA/cutlass/issues/4014
336 https://github.com/NVIDIA/cutlass/issues/3866
214 https://github.com/vllm-project/vllm/issues/74002
449 https://github.com/flashinfer-ai/flashinfer/issues/10570
530 https://github.com/NVIDIA/cutlass/issues/3532
-/
namespace Titan.Strides

def aligned (n : Nat) := n % 16 = 0

theorem aligned_rows (base stride : Nat) :
    (∀ i : Nat, aligned (base + i * stride)) ↔ aligned base ∧ aligned stride := by
  constructor
  · intro h
    have h0 := h 0
    have h1 := h 1
    simp [aligned] at h0 h1 ⊢
    omega
  · rintro ⟨hb, hs⟩ i
    induction i with
    | zero => simpa using hb
    | succ i ih =>
      rw [Nat.succ_mul, ← Nat.add_assoc]
      unfold aligned at *
      omega

theorem independent_check (a b : Nat) (ha : aligned a) (hb : aligned b) :
    ∃ aux : Nat, aligned a ∧ aligned b ∧ ¬ aligned aux :=
  ⟨17, ha, hb, by unfold aligned; decide⟩

theorem rounded_stride (s : Nat) : s / 16 * 16 = s ↔ aligned s := by
  unfold aligned
  omega

def offset (i stride inner : Nat) := i * stride + inner

theorem substitute (actual assumed inner : Nat) :
    (∀ i, offset i actual inner = offset i assumed inner) ↔ actual = assumed := by
  constructor
  · intro h
    simpa [offset] using h 1
  · intro h i
    rw [h]

example : offset 1 2 0 ≠ offset 1 1 0 := by decide
example : offset 1 128 8 ≠ offset 1 (4 * 16) 8 := by decide

end Titan.Strides
