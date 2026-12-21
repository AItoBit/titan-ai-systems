import Std

/- Two-candidate dispatch specification. Costs are abstract measurements. Timing claims, architecture support and the validity of individual kernels require separate tests. Cache reuse presumes the full choice inputs are represented.
44 https://github.com/flashinfer-ai/flashinfer/issues/10906
68 https://github.com/sgl-project/sglang/issues/57965
146 https://github.com/NVIDIA/nccl/issues/2691
172 https://github.com/ai-dynamo/dynamo/issues/19841
224 https://github.com/flashinfer-ai/flashinfer/issues/10741
275 https://github.com/NVIDIA/TensorRT-LLM/issues/19067
344 https://github.com/flashinfer-ai/flashinfer/issues/10642
386 https://github.com/NVIDIA/nccl/issues/2293
440 https://github.com/NVIDIA/TensorRT-LLM/issues/17126
497 https://github.com/openxla/xla/issues/53619
131 https://github.com/NVIDIA/nccl/issues/2693
323 https://github.com/sgl-project/sglang/issues/56505
342 https://github.com/iree-org/iree/issues/25258
209 https://github.com/flashinfer-ai/flashinfer/issues/10768
-/
namespace Titan.DispatchChoice

def choose (a b : Nat) (safeA safeB : Bool) : Option Nat :=
  match safeA, safeB with
  | true, true => some (min a b)
  | true, false => some a
  | false, true => some b
  | false, false => none

theorem eligible (a b cost : Nat) (p q : Bool) (h : choose a b p q = some cost) :
    (p = true → cost ≤ a) ∧ (q = true → cost ≤ b) ∧
    ((p = true ∧ cost = a) ∨ (q = true ∧ cost = b)) := by
  cases p <;> cases q <;> simp [choose] at h ⊢ <;> omega

theorem unstable_budget (need lo hi : Nat) (a : lo < need) (b : need ≤ hi) :
    decide (need ≤ lo) ≠ decide (need ≤ hi) := by simp [Nat.not_le_of_lt a,b]

theorem same_key {K V : Type} (f : K → V) (x y : K) (h : x = y) :
    f x = f y := congrArg f h

def family (sm : Nat) := sm / 10
example : family 107 = family 100 ∧ (107 : Nat) ≠ 100 := by decide
example : family 120 = family 121 ∧ (121 : Nat) ≠ 120 := by decide

def visible (devices : List Nat) (i : Nat) := devices[i]?
example : visible [90,100] 0 ≠ visible [100,90] 0 := by decide

-- Same sequence count, different peak lengths.
example : ([1,1,1,1] : List Nat).length = [1,1,1,1024].length ∧
    ([1,1,1,1] : List Nat).sum ≠ [1,1,1,1024].sum := by decide

theorem chunk (isl budget : Nat) (h : budget < isl) : min isl budget < isl := by omega
theorem scaled_cost (bytes : Nat) (h : bytes > 0) : 11*bytes > 10*bytes := by omega
example : 16 % 16 = 0 ∧ 16 % 32 ≠ 0 := by decide

end Titan.DispatchChoice
