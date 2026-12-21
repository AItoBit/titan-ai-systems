import Std

/- For the diagonal 2 and off-diagonals -1, use zero boundary values at 0 and n+1. Prove uniqueness for every dimension over integers, hence for fixed-point vectors under a shared positive scale. No floating-point stability claim.
474 https://github.com/jax-ml/jax/issues/42986
-/
namespace Titan.Tridiagonal

def row (x : Nat → Int) (i : Nat) : Int :=
  2 * x (i+1) - x i - x (i+2)

theorem slope (x y : Nat → Int) (n : Nat)
    (left : x 0 = y 0) (same : ∀ i < n, row x i = row y i)
    (k : Nat) (hk : k ≤ n) :
    (x (k+1) - y (k+1)) - (x k - y k) = x 1 - y 1 := by
  induction k with
  | zero =>
    change x 1 - y 1 - (x 0 - y 0) = x 1 - y 1
    omega
  | succ k ih =>
    have step := same k (by omega)
    change x (k+2) - y (k+2) - (x (k+1) - y (k+1)) = x 1 - y 1
    unfold row at step
    have prev := ih (by omega)
    omega

theorem affine (x y : Nat → Int) (n : Nat)
    (left : x 0 = y 0) (same : ∀ i < n, row x i = row y i)
    (k : Nat) (hk : k ≤ n+1) :
    x k - y k = (k : Int) * (x 1 - y 1) := by
  induction k with
  | zero => simp [left]
  | succ k ih =>
    have d := slope x y n left same k (by omega)
    have prev := ih (by omega)
    rw [Int.natCast_succ, Int.add_mul, Int.one_mul]
    omega

theorem unique (n : Nat) (x y : Nat → Int)
    (left : x 0 = y 0) (right : x (n+1) = y (n+1))
    (same : ∀ i < n, row x i = row y i)
    (k : Nat) (hk : k ≤ n+1) : x k = y k := by
  have last := affine x y n left same (n+1) (by omega)
  rw [right, Int.sub_self] at last
  have first : x 1 - y 1 = 0 := by
    rcases Int.mul_eq_zero.mp last.symm with h | h
    · omega
    · exact h
  have result := affine x y n left same k hk
  rw [first, Int.mul_zero] at result
  omega

end Titan.Tridiagonal
