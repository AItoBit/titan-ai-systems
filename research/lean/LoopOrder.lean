import Std

/- Two-dimensional tiling witness and small countermodels for data flow. Prefixes assume constant sequence length. Causal support models only the transpose of a square mask, not the full gradient.
498 https://github.com/llvm/llvm-project/issues/251402
253 https://github.com/apache/tvm/issues/21122
512 https://github.com/openxla/xla/issues/53472
303 https://github.com/llvm/llvm-project/issues/252055
147 https://github.com/iree-org/iree/issues/25401
155 https://github.com/NVIDIA/TensorRT-LLM/issues/20375
560 https://github.com/jax-ml/jax/issues/42815
-/
namespace Titan.LoopOrder

def before (i j k l : Nat) := i < k ∨ (i = k ∧ j < l)

-- Dependence (0,2) -> (1,1) changes order under 2x2 tiling.
theorem reversal : before 0 2 1 1 ∧ before (1/2) (1/2) (0/2) (2/2) := by
  unfold before
  decide

theorem constant_distance : ¬ ((-1 : Int) < -1) ∧ (-1 : Int) < 0 := by decide

def privateLanes (a b : Nat) := (a, b)
def sharedSlot (_a b : Nat) := (b, b)

theorem lane_loss (a b : Nat) :
    privateLanes a b = sharedSlot a b ↔ a = b := by simp [privateLanes, sharedSlot]

theorem collision (f : Nat → Nat) (i j : Nat) (h : f i ≠ f j) :
    [f i, f j] ≠ [f i, f i] := by simp [Ne.symm h]

def sparse (xs : List Nat) := xs.filter (fun x => x != 0)
example : sparse [0,7,0,9] = [7,9] := by decide

theorem append_cost (history : Nat) (h : 1 < history) :
    history * 1 > 1 := by simpa using h

theorem batch_end (i len : Nat) :
    (i + 1) * len - i * len = len := by rw [Nat.succ_mul]; omega

def causal (q k : Nat) : Bool := decide (k ≤ q)
theorem backward_mask (k q : Nat) : causal q k = true ↔ q ≥ k := by
  simp [causal]
example : causal 1 0 ≠ causal 0 1 := by decide

end Titan.LoopOrder
