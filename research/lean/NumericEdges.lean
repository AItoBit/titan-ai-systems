import Std

/- Exact local oracles only. Inputs in the first subnormal interval are measured in quarter ulps. The comparator must permute both tagged inputs regardless of the NaN policy. The signed division test isolates the scalar specialization.
462 https://github.com/iree-org/iree/issues/25111
514 https://github.com/vllm-project/vllm/issues/73074
271 https://github.com/triton-lang/triton/issues/12969
511 https://github.com/triton-lang/triton/issues/12726
451 https://github.com/triton-lang/triton/issues/12763
376 https://github.com/triton-lang/triton/issues/12860
435 https://github.com/openxla/stablehlo/issues/2497
330 https://github.com/openxla/stablehlo/issues/2601
10 https://github.com/Dao-AILab/flash-attention/issues/3374
33 https://github.com/llvm/llvm-project/issues/252645
343 https://github.com/apache/tvm/issues/21044
122 https://github.com/openxla/xla/issues/54541
-/
namespace Titan.NumericEdges

def roundQuarter (x : Nat) := if x ≤ 2 then 0 else 1
-- 3*2^-26 for f16 and 3*2^-11 for e4m3 are 3/4 of one subnormal step.
theorem nearest_first (x : Nat) (h : x ≤ 4) :
    roundQuarter x = 1 ↔ 4 - x < x := by unfold roundQuarter; split <;> omega
example : roundQuarter 3 = 1 ∧ roundQuarter 2 = 0 := by decide

def flush (e : Int) := if e < -126 then none else some e
example : flush (-127) = none ∧ flush (-126) = some (-126) := by decide

def towardZero (n : Int) (d : Nat) : Int :=
  if n < 0 then -((-n) / (d : Int)) else n / (d : Int)
theorem signed_example : ((1:Int)-4) / 2 = -2 ∧ towardZero (1-4) 2 = -1 := by decide
theorem rtz_step (n : Int) : -3 ≤ n - 4 * towardZero n 4 ∧
    n - 4 * towardZero n 4 ≤ 3 := by
  unfold towardZero
  split <;> omega

def swapIf {α : Type} (b : Bool) (x y : α) := if b then [y,x] else [x,y]
theorem count_preserved (b : Bool) (x y : Option Int) :
    (swapIf b x y).Perm [x,y] := by
  cases b
  · exact List.Perm.refl _
  · exact List.Perm.swap _ _ _
example : swapIf true (some (7:Int)) none ≠ [none,none] := by decide

-- A padded row is removed before evaluating its value.
def masked (valid : Bool) (v : Option Int) := if valid then v else some 0
example : masked false none = some 0 := rfl
example : ([1,2] : List Nat).sum = 3 ∧ ([4] : List Nat).sum = 4 := by decide
example : (-3 : Int)^3 = -27 := by decide

theorem xor_regroup (a b c : Bool) :
    Bool.xor (Bool.xor a b) c = Bool.xor a (Bool.xor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

end Titan.NumericEdges
