import Std

/- One inferred dimension with a known product of remaining extents. Check the 3 by 2 scale cast, data-dependent nonzero count and a functional donation oracle. Excludes GPU stream and alias analysis.
313 https://github.com/apache/tvm/issues/21055
138 https://github.com/llvm/llvm-project/issues/252334
433 https://github.com/apache/tvm/issues/21026
429 https://github.com/jax-ml/jax/issues/43064
-/
namespace Titan.ShapeInference

def inferExtent (elements known : Nat) : Option Nat :=
  if known = 0 then none
  else if elements % known = 0 then some (elements / known) else none

theorem correct (n k q : Nat) (h : 0 < k) :
    inferExtent n k = some q ↔ n = k*q := by
  unfold inferExtent
  rw [if_neg (Nat.ne_of_gt h)]
  constructor
  · intro ok
    split at ok
    · rename_i rem
      have eq := Nat.div_add_mod n k
      rw [rem,Nat.add_zero,Option.some.inj ok] at eq
      exact eq.symm
    · contradiction
  · intro eq
    subst n
    simp [Nat.mul_div_cancel_left _ h]

theorem ambiguous (n : Nat) : inferExtent n 0 = none := rfl

theorem scale_cast (p : Nat) (h : p < 6) :
    p / 2 < 3 ∧ p % 2 < 2 ∧ 2*(p/2)+p%2 = p := by omega

def count (xs : List Nat) := (xs.filter (fun x => x != 0)).length
theorem not_static : ¬ ∃ f : Nat → Nat, ∀ xs : List Nat, f xs.length = count xs := by
  rintro ⟨f,h⟩
  have a : f 2 = 0 := h [0,0]
  have b : f 2 = 2 := h [1,2]
  omega

def output (donated : Bool) (x : List Int) :=
  if donated then x.map (· + 4) else (x.map id).map (· + 4)
theorem donation (x : List Int) : output true x = output false x := by simp [output]

end Titan.ShapeInference
