import Std

/- Pure indexed state transitions with an exclusive upper bound. Prove fuel sufficiency including empty ranges. No launch-count or performance claim.
270 https://github.com/openxla/stablehlo/issues/2664
-/
namespace Titan.BoundedScan

def run {α : Type} (f : Nat → α → α) (stop : Nat) : Nat → Nat → α → α
  | 0, _, x => x
  | fuel+1, i, x =>
    if i < stop then run f stop fuel (i+1) (f i x) else x

def expand {α : Type} (f : Nat → α → α) : Nat → Nat → α → α
  | 0, _, x => x
  | n+1, i, x => expand f n (i+1) (f i x)

theorem correct {α : Type} (f : Nat → α → α) (stop fuel i : Nat) (x : α)
    (enough : stop ≤ i + fuel) :
    run f stop fuel i x = expand f (stop-i) i x := by
  induction fuel generalizing i x with
  | zero =>
    rw [show stop-i = 0 by omega]
    rfl
  | succ k ih =>
    rw [run]
    split
    · rw [show stop-i = (stop-(i+1))+1 by omega, expand]
      exact ih (i+1) (f i x) (by omega)
    · rw [show stop-i = 0 by omega]
      rfl

example : run (fun i a => 10*a+i) 5 10 2 0 = 234 := by decide

end Titan.BoundedScan
