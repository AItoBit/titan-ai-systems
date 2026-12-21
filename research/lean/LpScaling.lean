import Std

/- Represent L1 by absolute magnitudes and L2 by squared magnitudes. Normalized contributions are rational pairs, with the L2 representation giving squared coordinates. A zero denominator returns none. No epsilon or floating-point approximation.
536 https://github.com/apache/tvm/issues/20969
-/
namespace Titan.LpScaling

def mass (sq : Bool) (x : Nat) := if sq then x*x else x
def total (sq : Bool) (xs : List Nat) := (xs.map (mass sq)).sum
def part (sq : Bool) (xs : List Nat) (x : Nat) :=
  if total sq xs = 0 then none else some (mass sq x,total sq xs)

theorem product (sq : Bool) (k x : Nat) :
    mass sq (k*x) = mass sq k * mass sq x := by
  cases sq <;> simp [mass, Nat.mul_assoc,Nat.mul_left_comm,Nat.mul_comm]

theorem scale (sq : Bool) (k : Nat) (xs : List Nat) :
    total sq (xs.map (fun x => k*x)) = mass sq k * total sq xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total,List.map_cons,List.sum_cons] at ih ⊢
    change mass sq (k*x) + total sq (xs.map (fun x => k*x)) =
      mass sq k * (mass sq x + total sq xs)
    rw [ih,product,Nat.mul_add]

theorem invariant (sq : Bool) (k x : Nat) (xs : List Nat)
    (pos : 0 < k) (nz : total sq xs ≠ 0) :
    ∃ a b, part sq (xs.map (fun y => k*y)) (k*x) = some (a,b) ∧
      0 < b ∧ a * total sq xs = mass sq x * b := by
  have hk : 0 < mass sq k := by
    cases sq
    · exact pos
    · exact Nat.mul_pos pos pos
  have h := Nat.mul_pos hk (Nat.pos_of_ne_zero nz)
  unfold part
  rw [scale,if_neg (Nat.ne_of_gt h),product]
  exact ⟨_,_,rfl,h,by simp [Nat.mul_assoc,Nat.mul_left_comm,Nat.mul_comm]⟩

example : part true [3,4] 3 = some (9,25) ∧ part false [3,4] 3 = some (3,7) := by decide
example : part true [0,0] 0 = none := by decide

end Titan.LpScaling
