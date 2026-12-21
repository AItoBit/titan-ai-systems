import Std

/- Count contributions to a column under a 16-of-32 mask, derive the closed form of the boolean loop, and partition the K dimension at a 64-wide tile boundary. These are exact oracles for the reported shapes, not a diagnosis of a backend.
24 https://github.com/jax-ml/jax/issues/43459
54 https://github.com/jax-ml/jax/issues/43277
126 https://github.com/NVIDIA/cutlass/issues/4009
-/
namespace Titan.LaneCoverage

def accepted (rows : Nat) := (rows / 32)*16 + min (rows % 32) 16

theorem increment (r : Nat) :
    accepted (r+1) = accepted r + (if r % 32 < 16 then 1 else 0) := by
  unfold accepted
  split <;> omega

def count : Nat → Nat
  | 0 => 0
  | r+1 => count r + (if r % 32 < 16 then 1 else 0)

theorem count_exact (r : Nat) : count r = accepted r := by
  induction r with
  | zero => rfl
  | succ r ih => rw [count, ih, increment]

example : count 4096 = 2048 := by rw [count_exact]; decide

def carry : Nat → Bool → Bool
  | 0, b => b
  | n+1, b => !(carry n b)

theorem parity (n : Nat) (b : Bool) :
    carry n b = if n % 2 = 0 then b else !b := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [carry, ih]
    by_cases h : n % 2 = 0
    · have h' : (n+1) % 2 ≠ 0 := by omega
      simp [h,h']
    · have h' : (n+1) % 2 = 0 := by omega
      simp [h,h']

def output (r : Nat) (v : Int) := if carry (r+1) (decide (v > 0)) then v else 0

theorem even_row (r : Nat) (v : Int) (h : r % 2 = 0) :
    output r v = min v 0 := by
  have hn : (r+1) % 2 ≠ 0 := by omega
  simp [output,parity,hn]
  split <;> omega

theorem odd_row (r : Nat) (v : Int) (h : r % 2 = 1) :
    output r v = max v 0 := by
  have hn : (r+1) % 2 = 0 := by omega
  simp [output,parity,hn]
  split <;> omega

theorem tail (k j : Nat) :
    64 * (k / 64) + j < k ↔ j < k % 64 := by omega
example : (1368 : Nat) / 64 = 21 ∧ 1368 % 64 = 24 ∧ (1368+63)/64 = 22 := by decide

end Titan.LaneCoverage
