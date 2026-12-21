import Std

/- Use exact numerator/denominator pairs on a strictly increasing integer frequency grid. Prove the peak, support, and complementary weights of adjacent filters. Conversion from Hertz to Mel is outside this model.
522 https://github.com/apache/tvm/issues/20970
-/
namespace Titan.FilterBank

def weight (l m r x : Nat) : Nat × Nat :=
  if x < l ∨ r < x then (0,1)
  else if x ≤ m then (x-l,m-l)
  else (r-x,r-m)

theorem bounded (l m r x : Nat) (a : l < m) (b : m < r) :
    0 < (weight l m r x).2 ∧ (weight l m r x).1 ≤ (weight l m r x).2 := by
  unfold weight
  split <;> try split
  all_goals omega

theorem peak (l m r x : Nat) (a : l < m) (b : m < r) :
    (weight l m r x).1 = (weight l m r x).2 ↔ x = m := by
  unfold weight
  split <;> try split
  all_goals omega

theorem support (l m r x : Nat) (a : l < m) (b : m < r) :
    0 < (weight l m r x).1 ↔ l < x ∧ x < r := by
  unfold weight
  split <;> try split
  all_goals omega

theorem overlap (a b c d x : Nat) (ab : a < b) (bc : b < c) (cd : c < d)
    (lo : b < x) (hi : x ≤ c) :
    weight a b c x = (c-x,c-b) ∧ weight b c d x = (x-b,c-b) ∧
    (c-x)+(x-b) = c-b := by
  unfold weight
  rw [if_neg (show ¬(x < a ∨ c < x) by omega), if_neg (show ¬x ≤ b by omega),
      if_neg (show ¬(x < b ∨ d < x) by omega), if_pos hi]
  exact ⟨rfl,rfl,by omega⟩

theorem bins (n k : Nat) : k < n/2 + 1 ↔ 2*k ≤ n := by omega

end Titan.FilterBank
