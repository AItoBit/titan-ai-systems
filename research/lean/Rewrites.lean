import Std

/- Each model isolates one rewrite. Floating-point tests use explicit sign and midpoint rules, not a full IEEE implementation. The unsigned example contrasts orderings at a loop bound. The mul24 witness concerns the low word only.
408 https://github.com/llvm/llvm-project/issues/251845
318 https://github.com/llvm/llvm-project/issues/252053
403 https://github.com/apache/tvm/issues/21039
393 https://github.com/llvm/llvm-project/issues/251851
316 https://github.com/triton-lang/triton/issues/12923
78 https://github.com/llvm/llvm-project/issues/252382
288 https://github.com/llvm/llvm-project/issues/252068
183 https://github.com/llvm/llvm-project/issues/252247
-/
namespace Titan.Rewrites

theorem or_self (n : Nat) (x : Fin n → Bool) :
    (fun i => x i || x i) = x := by
  funext i
  cases x i <;> rfl

def masked (a b : Nat) (ma mb : Bool) :=
  (if ma then a else 0) + (if mb then b else 0)
example : masked 3 4 true false ≠ masked 3 4 true true := by decide

theorem pool_stride_two (n : Nat) :
    (n + 1) / 2 = n / 2 + n % 2 := by omega

def lowWord (n : Nat) := n % 4294967296
example : lowWord 4294967297 = lowWord 1 ∧ (4294967297 : Nat) ≠ 1 := by decide
example : lowWord (65536 * 65536) = 0 := by decide

example : (0 : Nat) < 128 ∧ ¬ ((0 : Int) < -128) := by decide

-- Under round-to-nearest, a sum of opposite signed zeros is positive.
def zeroSumSign (negA negB : Bool) := negA && negB
example : zeroSumSign true false ≠ true := by decide

-- Indices of adjacent representable values in a uniform binade.
def nearestTie (lower : Nat) := if lower % 2 = 0 then lower else lower + 1
theorem even_tie (lower : Nat) : nearestTie lower % 2 = 0 := by
  unfold nearestTie
  split <;> omega
example : nearestTie 1 ≠ 1 := by decide

end Titan.Rewrites
