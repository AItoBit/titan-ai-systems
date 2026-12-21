import Std

/- Scalar integer model for XLA 55405. Decode both operands according to
   the same signedness as the minimum. Floating point is out of scope. -/
namespace Titan.ScanMin

def pick (a b : Int) : Int := if a < b then a else b

theorem correct (a b : Int) : pick a b = min a b := by
  unfold pick
  split <;> omega

theorem associative (a b c : Int) :
    pick (pick a b) c = pick a (pick b c) := by
  simp only [correct]
  omega

theorem swappedComparison (a b : Int) :
    (if b > a then a else b) = min a b := by
  exact correct a b

-- Reversing only the select arms is unsound.
example : (if (1 : Int) < 2 then 2 else 1) ≠ min (1 : Int) 2 := by decide

end Titan.ScanMin
