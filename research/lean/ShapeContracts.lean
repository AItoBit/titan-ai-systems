import Std

/- Use optional extents to separate unknown dimensions from concrete counts. Model shape compatibility, element conservation and rank after reducing distinct axes. Paired reports are listed separately by CSV row.
163 https://github.com/apache/tvm/issues/21151
192 https://github.com/iree-org/iree/issues/25317
193 https://github.com/apache/tvm/issues/21127
227 https://github.com/openxla/xla/issues/54216
257 https://github.com/openxla/xla/issues/54214
302 https://github.com/openxla/xla/issues/54210
332 https://github.com/openxla/xla/issues/54208
135 https://github.com/openxla/stablehlo/issues/2831
-/
namespace Titan.ShapeContracts

inductive Axis where
  | fixed (n : Nat)
  | dynamic (bound : Option Nat)

def resolve : Axis → Option Nat → Option Nat
  | .fixed n, none => some n
  | .fixed _, some _ => none
  | .dynamic _, none => none
  | .dynamic none, some n => some n
  | .dynamic (some b), some n => if n ≤ b then some n else none

theorem reject_static (n k : Nat) : resolve (.fixed n) (some k) = none := rfl
theorem bounded (b k : Nat) :
    resolve (.dynamic (some b)) (some k) = some k ↔ k ≤ b := by
  simp [resolve]

def bytes (a : Axis) (size : Option Nat) (width : Nat) :=
  (resolve a size).map (fun n => n * width)

theorem unresolved (w : Nat) : bytes (.dynamic none) none w = none := rfl

theorem reshape (r c k : Nat) : r * (c * k) = (r * c) * k :=
  (Nat.mul_assoc r c k).symm

theorem dynamic_rows (c : Nat) (hc : 0 < c) :
    ¬ ∃ fixedSize : Nat, ∀ r : Nat, r * c = fixedSize := by
  rintro ⟨s,h⟩
  have a := h 0
  have b := h 1
  simp at a b
  omega

def reducedRank (rank axes : Nat) (keep : Bool) :=
  if keep then rank else rank - axes

theorem reduce_all (rank : Nat) : reducedRank rank rank true = rank ∧
    reducedRank rank rank false = 0 := by simp [reducedRank]

example : reducedRank 3 2 false ≠ reducedRank 3 1 false := by decide

end Titan.ShapeContracts
