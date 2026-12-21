import Std

/- Arithmetic model for MLIR 251401. Zero lower bound, positive stride.
   Count in unbounded naturals before checking the target width. -/
namespace Titan.LoopCounts

def trips (upper step : Nat) : Nat := (upper + step - 1) / step

theorem strideThree (u : Nat) :
    u ≤ trips u 3 * 3 ∧ trips u 3 * 3 < u + 3 := by
  unfold trips
  omega

-- The same i8 bits represent 200 unsigned and -56 signed.
def signedByte (u : Nat) : Int :=
  if u < 128 then (u : Int) else (u : Int) - 256

def signedCeilThree (x : Int) : Int := -((-x) / 3)

example : trips 200 3 = 67 ∧ signedCeilThree (signedByte 200) = -18 := by
  decide

def narrowProduct (m n : Nat) : Nat := (m * n) % 256

theorem exactWhenFits (m n : Nat) (h : m * n < 256) :
    narrowProduct m n = m * n := Nat.mod_eq_of_lt h

example : narrowProduct 16 16 = 0 ∧ 16 * 16 = 256 := by decide

end Titan.LoopCounts
