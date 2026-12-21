import Std

/- Exact integer arithmetic. The TPU gap is measured in units of 2^-49. The variance example uses squared differences scaled by 10^8. No claim about runtime performance, rounding implementation or device instructions.
387 https://github.com/iree-org/iree/issues/25154
212 https://github.com/openxla/xla/issues/54232
103 https://github.com/apache/tvm/issues/21168
256 https://github.com/triton-lang/triton/issues/12970
373 https://github.com/apache/tvm/issues/21042
540 https://github.com/openxla/xla/issues/53455
-/
namespace Titan.DotContracts

structure Mat where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq

def mul (x y : Mat) : Mat :=
  ⟨x.a*y.a+x.b*y.c, x.a*y.b+x.b*y.d, x.c*y.a+x.d*y.c, x.c*y.b+x.d*y.d⟩
def add (x y : Mat) : Mat := ⟨x.a+y.a,x.b+y.b,x.c+y.c,x.d+y.d⟩
def batch0 := mul ⟨-6,5,3,7⟩ ⟨2,1,1,7⟩
def batch1 := mul ⟨0,2,8,4⟩ ⟨-4,5,3,-8⟩
theorem replay : batch0 = ⟨-7,29,13,52⟩ ∧ add batch0 batch1 = ⟨-1,13,-7,60⟩ := by
  decide

def dotUnits (n : Nat) := 2^49 + n*128
theorem missing_terms (n : Nat) : dotUnits n - 2^49 = n*128 := by
  unfold dotUnits
  omega
example : dotUnits (2^24) - 2^49 = 2^31 := by decide

def kOne (x w bias : Int) := x*w+bias
theorem bias_essential (x w b : Int) : kOne x w b = x*w ↔ b = 0 := by
  unfold kOne
  omega

def scaled (x w left right : Int) := (x*left)*(w*right)
example : scaled 2 3 4 5 = 120 ∧ scaled 2 3 1 1 = 6 := by decide

-- Four times the variance of two samples.
def var4 (x y : Int) := 2*(x*x+y*y) - (x+y)*(x+y)
example : var4 10000 10001 = 1 ∧ var4 10000 10010 = 100 := by decide

-- A product over the mixed u8/s8 endpoints.
example : (255 : Int) * (-128) = -32640 := by decide

end Titan.DotContracts
