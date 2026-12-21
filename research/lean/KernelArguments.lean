import Std

/- A bounded integer carries the signed Int32 range proof. An absent optional argument is distinct from a failed conversion. The backward pass must retain the original scale independently of the helper output.
430 https://github.com/Dao-AILab/flash-attention/issues/2653
460 https://github.com/Dao-AILab/flash-attention/issues/2651
-/
namespace Titan.KernelArguments

def fits (x : Int) := -2147483648 ≤ x ∧ x < 2147483648
abbrev Window := { x : Int // fits x }

def convert : Option Int → Option (Option Window)
  | none => some none
  | some x => if h : -2147483648 ≤ x ∧ x < 2147483648 then some (some ⟨x,h⟩) else none

theorem success (x : Int) : convert (some x) ≠ none ↔ fits x := by
  unfold fits
  simp only [convert]
  split <;> simp_all

theorem preserve (x : Option Int) (y : Option Window) (h : convert x = some y) :
    y.map Subtype.val = x := by
  cases x with
  | none => simp [convert] at h; subst y; rfl
  | some x =>
    simp only [convert] at h
    split at h
    · have eq := Option.some.inj h
      rw [← eq]
      rfl
    · contradiction

example : convert none = some none := rfl
example : convert (some 2147483648) = none := by decide

def backward {α : Type} (original : α) (helper : α × Option α) := (helper.1, original)
theorem dk {α : Type} (scale logValue : α) (opt : Option α) :
    (backward scale (logValue,opt)).2 = scale := rfl
theorem dropped {α : Type} (scale logValue : α) :
    (logValue, (none : Option α)).2 ≠ some (backward scale (logValue,none)).2 := by
  intro h
  cases h

end Titan.KernelArguments
