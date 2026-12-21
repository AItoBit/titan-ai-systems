import Std

/- Gaussian integer arithmetic for convolution, fixed decimal units for the printed complex mean, and exact summation of ones. The fmod model verifies broadcast offsets and a signed integral example only.
137 https://github.com/openxla/xla/issues/54442
554 https://github.com/openxla/xla/issues/53427
42 https://github.com/iree-org/iree/issues/25454
133 https://github.com/apache/tvm/issues/21163
-/
namespace Titan.ExactTensorOracles

abbrev C := Int × Int
def times (x y : C) : C := (x.1*y.1 - x.2*y.2, x.1*y.2 + x.2*y.1)
def plus (x y : C) : C := (x.1+y.1,x.2+y.2)
def square (x y : C) := [times x x, plus (times x y) (times y x), times y y]

example : square (1,2) (3,-1) = [(-3,4),(10,10),(8,-6)] := by decide

def same (k x : C) : C := (k.1*x.1,k.1*x.2 + k.2*x.1)
theorem unit_kernel (x : C) : same (1,0) x = x := by simp [same]
theorem loop_then_call (x : C) :
    same (1,0) (same (1,0) (same (1,0) x)) = x := by simp [unit_kernel]

def dropImag (x : C) : C := (x.1,0)
theorem lossless (x : C) : dropImag x = x ↔ x.2 = 0 := by
  rcases x with ⟨a,b⟩
  simp [dropImag,eq_comm]

-- Decimal strings from the report scaled by 10^17.
example : (38443155013183655 : Int) - 38443154096603394 = 916580261 ∧
    (0 : Int) - (-18981878523296355) = 18981878523296355 := by decide

theorem ones (n : Nat) : (List.replicate n (1 : Nat)).sum = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [List.replicate_succ, ih, Nat.add_comm]

-- [2,1,4] and [1,3,1] map output index p to a pair of source offsets.
def sources (p : Nat) := (4*(p/12)+p%4, (p/4)%3)
theorem broadcast (p : Nat) (hp : p < 24) :
    (sources p).1 < 8 ∧ (sources p).2 < 3 ∧
    (sources p).1 / 4 * 12 + (sources p).2 * 4 + (sources p).1 % 4 = p := by
  simp only [sources]
  omega

example : Int.tmod (-7) 3 = -1 := by decide

end Titan.ExactTensorOracles
