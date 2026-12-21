import Std

/- Row-major address model and examples with synthetic tile sizes. Distinguishes shape changes from element reordering, and unused workers from numerical errors. Does not benchmark the reported backends.
25 https://github.com/Dao-AILab/flash-attention/issues/3348
92 https://github.com/openxla/xla/issues/55010
111 https://github.com/NVIDIA/cutlass/issues/4011
372 https://github.com/iree-org/iree/issues/25191
241 https://github.com/triton-lang/triton/issues/12974
117 https://github.com/iree-org/iree/issues/25414
237 https://github.com/iree-org/iree/issues/25303
-/
namespace Titan.TileLayouts

def transpose {α : Type} (x : Nat → Nat → α) := fun i j => x j i

theorem involution {α : Type} (x : Nat → Nat → α) :
    transpose (transpose x) = x := rfl

theorem head_shape (q heads : Nat) :
    (q, heads) = (heads, q) ↔ q = heads := by
  constructor
  · intro h
    exact congrArg Prod.fst h
  · intro h
    rw [h]

def address (cols row col : Nat) := row * cols + col

example : address 3 0 1 ≠ address 2 1 0 := by decide

def tiles (m n : Nat) := ((m + 127) / 128) * ((n + 63) / 64)
example : tiles 128 64 = 1 ∧ tiles 64 128 = 2 := by decide

theorem swap_size (m n : Nat) : m * n = n * m := Nat.mul_comm m n

def active (work workers : Nat) := min work workers
theorem idle (work workers : Nat) (h : work < workers) :
    0 < workers - active work workers := by unfold active; omega

-- Stride-two sampling is not a contiguous vector load.
theorem stride_two (i : Nat) : 2 * (i + 1) ≠ 2 * i + 1 := by omega

end Titan.TileLayouts
