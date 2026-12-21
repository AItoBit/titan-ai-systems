import Std

/- Abstract functional dependencies. For tied scores, compare two deterministic first-choice policies. For repeated maximal entries, count valid selections. This excludes kernel-specific radix logic and RNG internals.
406 https://github.com/triton-lang/triton/issues/12766
306 https://github.com/NVIDIA/cutlass/issues/3880
319 https://github.com/vllm-project/vllm/issues/73786
469 https://github.com/vllm-project/vllm/issues/73149
537 https://github.com/flashinfer-ai/flashinfer/issues/10466
20 https://github.com/NVIDIA/TensorRT-LLM/issues/22745
247 https://github.com/ai-dynamo/dynamo/issues/19654
-/
namespace Titan.Determinism

theorem insufficient_key {A K V : Type} (key : A → K) (build : A → V)
    (x y : A) (same : key x = key y) (diff : build x ≠ build y) :
    ¬ ∃ lookup : K → V, ∀ a, lookup (key a) = build a := by
  rintro ⟨lookup, ok⟩
  apply diff
  rw [← ok x, ← ok y, same]

theorem duplicate_value (first last : Nat) :
    (if true then first else last) = (if false then first else last) ↔ first = last := by
  simp

def firstMax (a b : Nat) : Nat := if a ≥ b then 0 else 1
def lastMax (a b : Nat) : Nat := if a > b then 0 else 1

theorem tie_only (a b : Nat) : firstMax a b ≠ lastMax a b ↔ a = b := by
  unfold firstMax lastMax
  split <;> split <;> omega

theorem row_dependence (sample : Nat → Nat → Nat) (seed i j : Nat)
    (diff : sample seed i ≠ sample seed j) :
    ¬ ∃ result, ∀ row, sample seed row = result := by
  rintro ⟨r,h⟩
  exact diff ((h i).trans (h j).symm)

theorem tied_count (copies k : Nat) (h : k < copies) :
    min copies k = k := by omega

def requested (k : Option Nat) (available : Nat) := min (k.getD 0) available
theorem no_extras (available : Nat) : requested none available = 0 := by
  simp [requested]

end Titan.Determinism
