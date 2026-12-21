import Std

/- Scalar specifications for reduction and ONNX conversion. Finite domains exclude NaNs. The RoiAlign comparison uses a two-sample grid with the average scaled by two. Row 298 covers extrema only.
75 https://github.com/openxla/stablehlo/issues/2919
298 https://github.com/apache/tvm/issues/21066
358 https://github.com/apache/tvm/issues/21043
388 https://github.com/apache/tvm/issues/21040
555 https://github.com/llvm/llvm-project/issues/251390
-/
namespace Titan.ReductionDomains

inductive Value where
  | negInf | finite (x : Int) | posInf
  deriving DecidableEq

open Value

def isInf (neg pos : Bool) : Value → Bool
  | negInf => neg
  | posInf => pos
  | finite _ => false

theorem flags (a b : Bool) :
    isInf a b = isInf true true ↔ a = true ∧ b = true := by
  constructor
  · intro h
    exact ⟨congrFun h negInf, congrFun h posInf⟩
  · rintro ⟨rfl,rfl⟩
    rfl

def lower : Value → Value → Value
  | negInf, _ | _, negInf => negInf
  | posInf, y => y
  | x, posInf => x
  | finite x, finite y => finite (min x y)

theorem identity (e : Value) : (∀ x, lower e x = x) ↔ e = posInf := by
  constructor
  · intro h
    have hu := h posInf
    cases e <;> exact hu
  · intro h
    subst e
    intro x
    cases x <;> rfl

theorem finite_only (bound x : Int) (h : x ≤ bound) : min bound x = x := by omega

theorem sample_grid (a b : Int) : 2 * max a b = a + b ↔ a = b := by omega

-- List concatenation is associative with identity [], but axis order matters.
theorem associative (a b c : List Nat) : (a ++ b) ++ c = a ++ (b ++ c) :=
  List.append_assoc a b c
example : ([0,1] ++ [2,3] : List Nat) ≠ [0,2] ++ [1,3] := by decide

end Titan.ReductionDomains
