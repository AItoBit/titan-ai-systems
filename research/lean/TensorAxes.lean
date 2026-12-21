import Std

/- Single-axis semantics. Insertion accepts the end position. Access requires an existing axis. Scalar conditions are constant across lanes. The rank-two layout test requires distinct in-range axes. These are specification lemmas only.
36 https://github.com/NVIDIA/cutlass/issues/4031
58 https://github.com/apache/tvm/issues/21178
76 https://github.com/triton-lang/triton/issues/13218
132 https://github.com/iree-org/iree/issues/25406
167 https://github.com/openxla/xla/issues/54321
197 https://github.com/openxla/xla/issues/54319
208 https://github.com/apache/tvm/issues/21125
182 https://github.com/openxla/xla/issues/54320
-/
namespace Titan.TensorAxes

theorem insertion (rank : Nat) (k : Int) :
    (0 ≤ k ∧ k < (rank : Int) + 1) ↔ (0 ≤ k ∧ k ≤ (rank : Int)) := by omega

theorem access (rank : Nat) (k : Int) :
    (0 ≤ k ∧ k < (rank : Int)) ↔ ∃ i : Fin rank, (i.val : Int) = k := by
  constructor
  · intro h
    exact ⟨⟨k.toNat, by omega⟩, Int.toNat_of_nonneg h.1⟩
  · rintro ⟨i, rfl⟩
    omega

theorem first_exists (n : Nat) : Nonempty (Fin n) ↔ 0 < n := by
  constructor
  · rintro ⟨i⟩
    exact Nat.zero_lt_of_lt i.isLt
  · exact fun h => ⟨⟨0,h⟩⟩

theorem singleton_stride (i : Fin 1) (s : Nat) : i.val * s = i.val * 0 := by
  have h : i.val = 0 := by omega
  rw [h, Nat.zero_mul, Nat.zero_mul]

theorem broadcast (src dst i : Nat) (ok : src = 1 ∨ src = dst) (hi : i < dst) :
    (if src = 1 then 0 else i) < src := by
  split <;> omega

theorem select_lanes {α : Type} (b : Bool) (x y : Nat → α) :
    (fun i => if b then x i else y i) = (if b then x else y) := by
  cases b <;> rfl

theorem layout (a b : Nat) :
    (a < 2 ∧ b < 2 ∧ a ≠ b) ↔ (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 0) := by omega

end Titan.TensorAxes
